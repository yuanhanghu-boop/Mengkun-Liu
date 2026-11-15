"""PTC 台架数据的分析：R(T) 标定、电压偏置下的 I–V、小台阶响应、串联电阻下的跳变。

数据文件的格式见 reports/wp2_bench_test_plan.md。这里的函数只处理数组，读文件在
scripts/analyze_bench.py 里。synthetic_dataset 生成的是模型数据，只用来演示和测试分析流程。
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, curve_fit

from .lumped import PTCThermistor

CANDIDATE_RESISTORS = (47.0, 68.0, 82.0, 100.0, 150.0, 220.0, 270.0, 330.0, 390.0, 470.0, 560.0)   # Ω，常见的标称值
SPARSE_BELOW = 4      # 电流峰到 2 倍峰值电压之间的 I–V 点数少于它，就认为负阻段没有分辨清楚


def fit_rt(T, R, R_max=1e6):
    """由小功率下的 R(T) 标定数据拟合 R = R25·(1 + exp(a·(T − T_ref)))，再与 R_max 并联（同 PTCThermistor.R）。

    返回 (R25, T_ref, a)。
    """
    T, R = np.asarray(T, float), np.asarray(R, float)

    def law(t, lr25, t_ref, a):                                  # ln R
        lr = lr25 + np.logaddexp(0.0, a * (t - t_ref))           # 不饱和的那一项
        return lr - np.log1p(np.exp(lr) / R_max)

    k = np.argmin(abs(R - 2 * R.min()))
    p, _ = curve_fit(law, T, np.log(R), p0=[np.log(R.min()), T[k], 0.1])
    return float(np.exp(p[0])), float(p[1]), float(p[2])


def negative_slope(V, I):
    """由实测的电压偏置 I–V 求负阻段 |dV/dI| 的最小值。返回 (|dV/dI| 最小值, 该处的器件电压, n)。

    n 是电流峰到 2 倍峰值电压之间的点数，用来衡量这一段测得够不够密。对相邻 w 个点做直线拟合（I 对 V）取
    斜率，n ≥ 6 时 w = 5，否则 w = 3。窗口里曲线是弯的，所以结果偏大：模型数据上每 0.5 V 一个点时偏大约 4%。
    n < 4（SPARSE_BELOW）时曲线没有分辨清楚，得到的只是 |dV/dI| 最小值的上限。没有负阻段时前两项是 None。
    """
    V, I = np.asarray(V, float), np.asarray(I, float)
    k = int(np.argmax(I))
    n = int(np.sum((V > V[k]) & (V <= 2 * V[k])))
    w = 5 if n >= 6 else 3
    g = [np.polyfit(V[i:i + w], I[i:i + w], 1)[0] for i in range(k, len(V) - w + 1)]      # 各窗口的 dI/dV
    if not g or min(g) >= 0:
        return None, None, n
    i = int(np.argmin(g))
    return float(-1 / g[i]), float(np.mean(V[k + i:k + i + w])), n


def analyze_iv(V, I, ptc, T_amb):
    """电压偏置下的稳态 I–V（V 是热敏电阻两端电压，按电源电压从小到大）。

    每个点由 R = V/I 反推温度，再拟合散热 P = V·I = K·(T − T_amb)^m。m = 1 是耗散常数不变；
    自然对流下 m 约 1.25。进入回路增益和时间常数的是微分热导 G_d = dP/dT = m·P/(T − T_amb)，
    不是平均值 P/(T − T_amb)。结果里的 G 是平均热导（过原点直线的斜率），只作参考。
    回路增益给出两种：模型值 P·(dR/dT)/(R·G_d)，以及由 I–V 斜率直接得到的 (Z − R)/(Z + R)，Z = dV/dI。
    后者写成 (1 − R·g)/(1 + R·g)，g = dI/dV，电流峰处（g = 0）不发散。
    """
    V, I = np.asarray(V, float), np.asarray(I, float)
    R, P = V / I, V * I
    use = (R > 1.2 * ptc.R25) & (R < 0.5 * ptc.R_max)        # 转变以下 R 几乎不随 T 变，接近 R_max 时也一样，反推的温度不可靠
    T = np.full_like(R, np.nan)
    T[use] = ptc.temperature(R[use])
    dT = T[use] - T_amb
    G = float(np.sum(P[use] * dT) / np.sum(dT**2))
    m, lnK = np.polyfit(np.log(dT), np.log(P[use]), 1)
    G_d = np.where(use, m * P / np.where(use, T - T_amb, 1.0), np.nan)
    loop_model = np.where(use, P * ptc.dR_dT(np.where(use, T, ptc.T_ref)) / (R * np.where(use, G_d, 1.0)), 0.0)
    g = np.gradient(I, V)
    z_min, V_z, n_near = negative_slope(V, I)
    return {"V": V, "I": I, "R": R, "P": P, "T": T, "used": use, "G": G, "exponent": float(m), "K": float(np.exp(lnK)),
            "G_d": G_d, "loop_gain_model": loop_model, "loop_gain_iv": (1 - R * g) / (1 + R * g),
            "I_peak": float(I.max()), "V_at_I_peak": float(V[np.argmax(I)]),
            "min_dVdI": z_min, "V_at_min_dVdI": V_z, "n_near_peak": n_near, "sparse": n_near < SPARSE_BELOW}


def fit_step(t, y, V=None):
    """台阶响应的单指数拟合 y = y_inf + (y0 − y_inf)·exp(−(t − t0)/τ)。返回 (τ, y0, y_inf, t0)。

    记录里可以有台阶之前的行：拟合从台阶之后的极值点（离末段中位数最远的点）开始，之前的行丢掉。
    给了同时记录的电源电压 V 时，先丢掉电源电压到达终值之前的行（电压是慢慢调过去的情形）。
    τ 限制为正；初值取面积 ∫(y − y_inf)dt/(y0 − y_inf)，对噪声不敏感。拟合在归一化的量上做。
    """
    t, y = np.asarray(t, float), np.asarray(y, float)
    if len(y) < 8:
        raise ValueError("记录不足 8 行")
    tail = lambda x: np.median(x[-len(x) // 5:])                 # 末段 20% 的中位数
    k = 0
    if V is not None:
        V = np.asarray(V, float)
        step = abs(tail(V) - V[0])
        if step > 5e-3 * abs(tail(V)):                           # 记录里确实有台阶
            off = np.where(abs(V - tail(V)) > 0.1 * step)[0]
            k = min(off[-1] + 1, len(y) - 4)
    y_end = tail(y)
    k += int(np.argmax(abs(y[k:] - y_end)))
    k = min(k, len(y) - 4)
    x, z = t[k:] - t[k], (y[k:] - y_end) / (y[k] - y_end)
    tau0 = np.clip(np.sum(0.5 * (z[1:] + z[:-1]) * np.diff(x)), x[1], x[-1])
    p, _ = curve_fit(lambda x, tau, z0, zi: zi + (z0 - zi) * np.exp(-x / tau), x, z, p0=[tau0, 1.0, 0.0],
                     bounds=([1e-6 * x[-1], -np.inf, -np.inf], np.inf))
    return float(p[0]), float(y_end + p[1] * (y[k] - y_end)), float(y_end + p[2] * (y[k] - y_end)), float(t[k])


def natural_time_constant(tau_eff, R, loop_gain, R_L):
    """由实测的 τ_eff 反推 τ = C/G（β = 0）：τ = τ_eff·(1 + r + (1 − r)·ℒ)/(1 + r)，r = R_L/R。"""
    r = R_L / R
    return tau_eff * (1 + r + (1 - r) * loop_gain) / (1 + r)


def dissipation(ptc, dT, K=None, m=1.0):
    """散热功率 P = K·ΔT^m。不给 K 时是恒定的耗散常数：P = ptc.G·ΔT。"""
    return (ptc.G if K is None else K) * dT**m


def model_iv(ptc, T_amb, K=None, m=1.0, n=20000):
    """模型的稳态 I–V，以温度为参数：P = K·ΔT^m，I = √(P/R)，V = I·R。返回 (T, V, I)。"""
    T = np.linspace(T_amb + 0.01, ptc.t_scan_max, n)
    R = ptc.R(T)
    I = np.sqrt(dissipation(ptc, T - T_amb, K, m) / R)
    return T, I * R, I


def stable_state(ptc, T_amb, V_s, R_L, branch="low", K=None, m=1.0, n=4000):
    """给定电源电压的稳定稳态 (T, I)。双稳时 branch 选低温支（'low'）或高温支（'high'）。

    PTC 的电阻不随电流变，I = V_s/(R_L + R(T))；净加热功率 I²R − K·ΔT^m 由正变负的零点是稳定的。
    """
    T = np.linspace(T_amb, ptc.t_scan_max, n)
    net = lambda T: V_s**2 * ptc.R(T) / (R_L + ptc.R(T)) ** 2 - dissipation(ptc, T - T_amb, K, m)
    g = net(T)
    k = np.where((g[:-1] > 0) & (g[1:] <= 0))[0]
    i = k[0] if branch == "low" else k[-1]
    T0 = brentq(net, T[i], T[i + 1])
    return T0, V_s / (R_L + ptc.R(T0))


def _first_maximum(V_s, smooth, rel_drop=0.01):
    """序列 V_s（沿 I–V 曲线的电源电压）先升、再降、再升时，返回 (极大值, 其后的极小值)；单调时返回 None。

    下降超过极大值的 rel_drop 才算数（小于它的回滞在台架上也看不出来）。smooth 为真时先做 3 点中值滤波。
    极小值落在最后一个点上（曲线没有测到谷底）时第二项是 None。
    """
    sm = np.array([np.median(V_s[max(k - 1, 0):k + 2]) for k in range(len(V_s))]) if smooth else V_s
    drop = np.maximum.accumulate(sm)[:-1] - np.minimum.accumulate(sm[::-1])[::-1][1:]
    k = np.where(drop > rel_drop * np.maximum.accumulate(sm)[:-1])[0]
    if not len(k):
        return None
    j = k[0] + 1 + int(np.argmin(sm[k[0] + 1:]))                 # 谷底
    i = int(np.argmax(sm[:j]))                                   # 谷底之前的极大值：升压时在这里跳变
    return float(V_s[max(i - 1, 0):i + 2].max()), (float(V_s[j - 1:j + 2].min()) if j < len(sm) - 1 else None)


def load_line_jump(ptc, T_amb, R_series, n=20000, K=None, m=1.0):
    """串联电阻 R_series 时，电源电压升到多少会跳变（低温支消失）。不会跳变时返回 None。

    沿模型的稳态曲线（model_iv，散热 P = K·ΔT^m）：电源电压 V_s = I·(R + R_series)。V_s 随温度的第一个
    极大值就是跳变点，此处负载线与 I–V 曲线相切：|dV/dI| = R_series；其后的极小值是降压时跳回的电压
    （V_return）。V_s 单调（R_series 小于负阻段 |dV/dI| 的最小值）时不跳变。
    """
    T, V, I = model_iv(ptc, T_amb, K, m, n)
    V_s = V + I * R_series
    d = np.diff(V_s)
    k = np.where((d[:-1] > 0) & (d[1:] <= 0))[0]
    if not len(k):
        return None
    i = k[0] + 1
    j = i + int(np.argmin(V_s[i:]))
    return {"V_supply": float(V_s[i]), "I": float(I[i]), "V_device": float(V[i]), "T": float(T[i]),
            "V_return": float(V_s[j]) if j < n - 1 else None}


def jump_from_iv(V, I, R_series):
    """直接由实测的电压偏置 I–V 预测串联电阻 R_series 下的跳变，不依赖 R(T) 和散热的模型。

    沿 I–V 曲线，电源电压是 V + I·R_series；它的第一个极大值是升压时的跳变点，其后的极小值是降压时跳回
    的电压。返回 {"V_supply", "V_return"}；没有极大值（不跳变）时返回 None。电流峰附近的点够密
    （negative_slope 的 n ≥ SPARSE_BELOW）时先做 3 点中值滤波；点太稀时不滤波，这时返回的跳变电压偏低，
    而返回 None 也不能说明不跳变（曲线没有分辨清楚）。
    """
    V, I = np.asarray(V, float), np.asarray(I, float)
    found = _first_maximum(V + I * R_series, smooth=negative_slope(V, I)[2] >= SPARSE_BELOW)
    return {"V_supply": found[0], "V_return": found[1]} if found else None


def resistor_table(V, I, candidates=CANDIDATE_RESISTORS, V_limit=30.0):
    """由实测的电压偏置 I–V，对每个候选的串联电阻给出：与 |dV/dI| 最小值之比、预测的跳变和跳回电压、用途。

    用途（role）："no_jump"：不超过 |dV/dI| 最小值的 0.6 倍，适合做"不跳变"的对照；"jump"：1.5–2 倍，
    并且跳变电压低于电源上限 V_limit，适合演示跳变；其余为空。
    """
    z = negative_slope(V, I)[0]
    rows = []
    for R in candidates:
        j, ratio = jump_from_iv(V, I, R), (R / z if z else None)
        role = "" if ratio is None else "no_jump" if ratio <= 0.6 and j is None else \
            "jump" if 1.5 <= ratio <= 2.0 and j and j["V_supply"] < V_limit else ""
        rows.append({"R": float(R), "ratio": ratio, "jump_V": j["V_supply"] if j else None,
                     "return_V": j["V_return"] if j else None, "role": role})
    return rows


def synthetic_dataset(ptc, T_amb, R_sense, R_series, rng, noise=2e-3):
    """按模型生成一套台架数据（带相对噪声 noise）。这是模型数据，不是测量数据。

    R_series 是一个或几个串联电阻。返回字典：rt (T, R)；iv 和 iv_down (V_s, V, I)（电压偏置，升压和降压）；
    steps [(V_s, t, I), …]（前 10 s 是台阶之前的读数）；sweeps [{"name", "R_series", "up", "down"}, …]
    （串 R_series，逐级升压再降压的稳态点）。
    """
    jit = lambda x: np.asarray(x) * (1 + noise * rng.standard_normal(np.shape(x)))

    def sweep(V_set, R_L, branch):
        pts = [stable_state(ptc, T_amb, v, R_L, branch) for v in V_set]
        I = np.array([p[1] for p in pts])
        return V_set, jit(I * ptc.R(np.array([p[0] for p in pts]))), jit(I)

    T_cal = np.arange(T_amb, ptc.T_ref + 30.01, 5.0)
    V_set = np.r_[np.arange(0.5, 12.0, 0.5), np.arange(12.0, 30.01, 1.0)]
    steps = []
    for v in (8.0, 14.0, 22.0):
        T0, I0 = stable_state(ptc, T_amb, v, R_sense)
        t, _, I = ptc.simulate(T0, 4 * ptc.tau, T_amb, 1.03 * v, R_sense, n=240)
        n0 = int(round(10.0 / t[1]))                                 # 台阶之前 10 s 的读数
        steps.append((v, t[1] * np.arange(n0 + len(t)), jit(np.r_[np.full(n0, I0), I])))
    V_sw = np.arange(2.0, 30.01, 0.5)
    sweeps = [{"name": f"iv_series_{R:g}ohm.csv", "R_series": float(R), "up": sweep(V_sw, R, "low"),
               "down": sweep(V_sw[::-1], R, "high")} for R in np.atleast_1d(R_series)]
    return {"rt": (T_cal, jit(ptc.R(T_cal))), "iv": sweep(V_set, R_sense, "low"), "iv_down": sweep(V_set[::-1], R_sense, "high"),
            "steps": steps, "sweeps": sweeps}


def demo_dataset(bn, seed=0):
    """按 params/default.yaml 的 bench 段（字典 bn）生成演示用的模型数据：一个会跳变和一个不跳变的串联电阻。

    返回 (生成数据用的 PTCThermistor, T_amb, R_sense, data)。
    """
    truth = PTCThermistor(R25=float(bn["R25"]), T_ref=float(bn["T_ref"]), a=float(bn["a"]), G=float(bn["G"]),
                          C=float(bn["G"]) * float(bn["tau"]), R_max=float(bn["R_max"]))
    T_amb, R_sense = float(bn["ambient"]), float(bn["sense_resistance"])
    R_series = [float(bn["series_resistance"]), float(bn["series_resistance_no_jump"])]
    return truth, T_amb, R_sense, synthetic_dataset(truth, T_amb, R_sense, R_series, np.random.default_rng(seed))


def _sweeps(data, R_series=None):
    """串联电阻扫描的列表。旧格式（data["cb"] 加一个 R_series）当作只有一次升压扫描。"""
    if "cb" in data:
        return [{"name": "iv_current_bias.csv", "R_series": R_series, "up": data["cb"]}, *data.get("sweeps", [])]
    return data.get("sweeps", [])


def analyze_sweep(sw, iv, model=None):
    """一次串联电阻扫描。sw = {"name", "R_series", "up": (V_s, V, I), "down": 可选}；iv 是 analyze_iv 的结果。

    只升压、步长 1 V 的扫描分不清跳变和连续的陡变（dV/dV_s = |Z|/(|Z| − R_s) 可以很大），所以器件电压变化
    最大的一步只当作"最陡的一步"报告。判定为跳变（jump 为 True）的依据：有降压扫描时，看升、降两遍的器件
    电压是否分开（回滞）；没有降压扫描时，看由实测 I–V 的预测。I–V 太稀又没有降压扫描时 jump 为 None（判断不了）。
    model 是由拟合的模型预测跳变的函数（串联电阻 → load_line_jump 的结果），可选。返回 (结果字典, 警告列表)。
    """
    Vs, Vd, Id = (np.asarray(x, float) for x in sw["up"])
    R_data = float(np.median((Vs - Vd) / Id))
    R_s, warn = float(sw.get("R_series") or R_data), []
    if abs(R_data / R_s - 1) > 0.05:
        warn.append(f"{sw['name']}：登记的串联电阻是 {R_s:g} Ω，但由数据 (V_supply − V_device)/I 的中位数是 {R_data:.1f} Ω，"
                    "相差超过 5%；先核对文件和登记的阻值，下面的预测是按登记值算的")
    j = int(np.argmax(np.diff(Vd)))
    pred, pred_model = jump_from_iv(iv["V"], iv["I"], R_s), (model(R_s) if model else None)
    hyst = None
    if sw.get("down") is not None:
        Vs2, Vd2, _ = (np.asarray(x, float) for x in sw["down"])
        o = np.argsort(Vs2)
        apart = (Vs >= Vs2.min()) & (Vs <= Vs2.max()) & (np.interp(Vs, Vs2[o], Vd2[o]) > 1.2 * Vd)   # 降压时还留在高阻支
        hyst = [float(Vs[apart].min()), float(Vs[apart].max())] if apart.any() else []
    if hyst is not None:
        jump, basis = bool(hyst), "down_sweep"
        if jump != bool(pred) and not iv["sparse"]:
            warn.append(f"{sw['name']}：降压扫描{'有' if jump else '没有'}回滞，但由实测 I–V 预测{'会' if pred else '不'}跳变"
                        + ("" if jump else "；回滞可能小于扫描的步长，在预测的跳变电压附近把步长减到 0.25 V 再测"))
    elif pred:
        jump, basis = True, "iv_prediction"
    else:
        jump, basis = (None, "iv_too_sparse") if iv["sparse"] else (False, "iv_prediction")
    out = {"name": sw["name"], "R_series": R_s, "R_series_from_data": R_data,
           "ratio_to_min_dVdI": R_s / iv["min_dVdI"] if iv["min_dVdI"] else None,
           "I_max": float(Id.max()), "I_peak_voltage_bias": iv["I_peak"],
           "steepest_step_between_V": [float(Vs[j]), float(Vs[j + 1])], "steepest_step_device_V": [float(Vd[j]), float(Vd[j + 1])],
           "jump": jump, "jump_basis": basis, "jump_between_V": [float(Vs[j]), float(Vs[j + 1])] if jump else None,
           "hysteresis_between_V": hyst,
           "predicted_jump_V": pred["V_supply"] if pred else None, "predicted_return_V": pred["V_return"] if pred else None,
           "predicted_jump_V_model": pred_model["V_supply"] if pred_model else None,
           "predicted_return_V_model": pred_model["V_return"] if pred_model else None}
    return out, warn


def analyze(data, T_amb, R_sense, R_max=1e6, R_series=None, V_limit=30.0, candidates=CANDIDATE_RESISTORS):
    """完整的分析流程。data 的结构同 synthetic_dataset 的返回值。返回 (拟合出的 PTCThermistor, 结果字典)。

    台阶可以带第 4 项（与电流同时记录的电源电压）。结果里的 warnings 是要给使用者看的提示（中文句子）；
    不可信的台阶标 valid = False，不进入 τ 和 C 的平均。fit.G 是平均热导；基于模型的预测用拟合出的
    幂律 P = K·ΔT^m（结果里的 K 和 exponent）。
    """
    R25, T_ref, a = fit_rt(*data["rt"], R_max=R_max)
    ptc = PTCThermistor(R25=R25, T_ref=T_ref, a=a, G=1.0, C=1.0, R_max=R_max)
    o = np.argsort(np.asarray(data["iv"][0], float), kind="stable")
    Vs, V, I = (np.asarray(x, float)[o] for x in data["iv"])
    iv = analyze_iv(V, I, ptc, T_amb)
    iv["V_supply"], ptc.G, warn = Vs, iv["G"], []
    R_data = float(np.median((Vs - V) / I))
    if abs(R_data / R_sense - 1) > 0.05:
        warn.append(f"电压偏置 I–V：登记的取样电阻是 {R_sense:g} Ω，但由数据 (V_supply − V_device)/I 的中位数是 {R_data:.2f} Ω，"
                    "相差超过 5%。回路里若还有别的电阻（电流表内阻、引线），sense_resistance 应填回路的总电阻")
    if np.nanmax(iv["T"]) > np.max(data["rt"][0]) + 2.0:
        warn.append(f"I–V 上反推出的最高温度是 {np.nanmax(iv['T']) - 273.15:.0f} °C，超出 R(T) 标定的最高温度 "
                    f"{np.max(data['rt'][0]) - 273.15:.0f} °C：这一段的温度是按拟合式外推的，把标定延伸到更高的温度")
    if iv["sparse"]:
        warn.append(f"电压偏置 I–V 在电流峰到 2 倍峰值电压之间只有 {iv['n_near_peak']} 个点（少于 {SPARSE_BELOW} 个）：|dV/dI| 的最小值只是上限，"
                    "跳变的预测不可靠；在这一段每 0.5 V 补测一个点")
    up_down = None
    if "iv_down" in data:
        Vs2, _, I2 = (np.asarray(x, float) for x in data["iv_down"])
        o2, both = np.argsort(Vs2), (Vs >= np.min(Vs2)) & (Vs <= np.max(Vs2))
        up_down = float(np.max(abs(np.interp(Vs[both], Vs2[o2], I2[o2]) / I[both] - 1)))
        if up_down > 0.05:
            warn.append(f"电压偏置 I–V 升压和降压两遍的电流最大相差 {up_down * 100:.1f}%（超过 5%）：没有等稳定，或者元件本身有回滞")
    u, steps = iv["used"], []
    for V_s, t, I_t, *V_log in data.get("steps", []):
        s = {"V_s": float(V_s), "valid": False}
        steps.append(s)
        try:
            tau_eff, I0, I_inf, t0 = fit_step(t, I_t, *V_log)
        except (RuntimeError, ValueError) as err:
            warn.append(f"台阶 {V_s:g} V：指数拟合失败（{err}），不计入平均")
            continue
        after = np.asarray(t) >= t0
        fitted = I_inf + (I0 - I_inf) * np.exp(-(np.asarray(t)[after] - t0) / tau_eff)
        s.update({"tau_eff": tau_eff, "I0": I0, "I_inf": I_inf, "t0": t0,
                  "noise_to_step": float(np.std(np.asarray(I_t)[after] - fitted) / abs(I0 - I_inf))})
        if s["noise_to_step"] > 0.1:
            warn.append(f"台阶 {V_s:g} V：拟合残差的方均根是台阶幅度的 {s['noise_to_step'] * 100:.0f}%（超过 10%），"
                        "τ_eff 的误差可达 20% 以上；提高电流读数的精度，或同一工作点多测几次取平均")
        if not np.median(np.diff(t)) < tau_eff < (t[-1] - t0) / 3:                  # 也挡住 τ_eff ≤ 0
            warn.append(f"台阶 {V_s:g} V：拟合出的 τ_eff = {tau_eff:.3g} s 不可信（应大于采样间隔、小于台阶之后记录长度 "
                        f"{t[-1] - t0:.3g} s 的三分之一），不计入平均")
            continue
        lo, hi = Vs[u][Vs[u] <= V_s], Vs[u][Vs[u] >= V_s]
        if not len(lo) or not len(hi):
            warn.append(f"台阶 {V_s:g} V 不在 I–V 可用的电源电压范围（{Vs[u].min():g}–{Vs[u].max():g} V）内，不计入平均")
            continue
        if hi.min() - lo.max() > 2.0:
            warn.append(f"台阶 {V_s:g} V：I–V 在它两侧最近的点是 {lo.max():g} V 和 {hi.min():g} V，相隔超过 2 V，插值出的工作点可能不准")
        at = lambda q: float(np.interp(V_s, Vs[u], q[u]))            # 台阶前的工作点：把 I–V 表按电源电压插值
        s.update({"loop_gain": at(iv["loop_gain_model"]), "R": at(iv["R"])})
        s["tau"] = float(natural_time_constant(tau_eff, s["R"], s["loop_gain"], R_sense))
        s["C"] = s["tau"] * at(iv["G_d"])                            # τ = C/G_d
        s["valid"] = s["tau"] > 0
        if not s["valid"]:
            warn.append(f"台阶 {V_s:g} V：反推出的 τ = {s['tau']:.3g} s 不是正数（负载电阻大于器件电阻？），不计入平均")
    good = [s for s in steps if s["valid"]]
    out = {"R25": R25, "T_ref": T_ref, "a": a, "G": iv["G"], "exponent": iv["exponent"], "K": iv["K"], "iv": iv, "steps": steps,
           "tau": float(np.mean([s["tau"] for s in good])) if good else None,
           "C": float(np.mean([s["C"] for s in good])) if good else None,
           "min_dVdI": iv["min_dVdI"], "V_at_min_dVdI": iv["V_at_min_dVdI"], "sense_resistance_from_data": R_data,
           "iv_up_down_max_diff": up_down, "supply_limit": float(V_limit),
           "resistor_table": resistor_table(V, I, candidates, V_limit), "sweeps": []}
    if good:
        ptc.C = out["C"]
    for sw in _sweeps(data, R_series):
        res, w = analyze_sweep(sw, iv, lambda R: load_line_jump(ptc, T_amb, R, K=iv["K"], m=iv["exponent"]))
        out["sweeps"].append(res)
        warn += w
    out["warnings"] = warn
    return ptc, out


def plot_analysis(data, fit, res, T_amb, R_sense, path, title, note="", color="k"):
    """四联图：R(T) 标定、I–V、回路增益、台阶响应。"""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    ax = axes[0, 0]
    Tc, Rc = data["rt"]
    Tg = np.linspace(Tc[0], Tc[-1], 200)
    ax.semilogy(Tc - 273.15, Rc, "ko", ms=4, label="calibration points")
    ax.semilogy(Tg - 273.15, fit.R(Tg), "C0", label=f"fit: R25 {res['R25']:.1f} Ω, T_ref {res['T_ref'] - 273.15:.1f} °C, a {res['a']:.3f}/K")
    ax.set(xlabel="temperature (°C)", ylabel="resistance (Ω)", title="(a) Low-power R(T) calibration")
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    iv = res["iv"]
    V, I = iv["V"], iv["I"]
    _, Vg, Ig = model_iv(fit, T_amb, iv["K"], iv["exponent"])
    sel = (Vg >= V.min()) & (Vg <= V.max())
    ax.plot(V, I * 1e3, "C0o", ms=4, label=f"voltage bias (sense resistor {R_sense:g} Ω)")
    ax.plot(Vg[sel], Ig[sel] * 1e3, "C0-", lw=1, label=f"fitted model: R(T) and P = K·ΔT^{iv['exponent']:.2f}")
    if iv["min_dVdI"]:
        ax.axvline(iv["V_at_min_dVdI"], color="0.5", ls=":", lw=0.8, label=f"min |dV/dI| = {iv['min_dVdI']:.0f} Ω (from the measured I–V)")
    for k, (sw, r) in enumerate(zip(_sweeps(data), res["sweeps"])):
        c = ("C3", "C2", "C4", "C5", "C6")[k % 5]
        verdict = {True: "jump", False: "no jump", None: "undecided"}[r["jump"]]
        ax.plot(sw["up"][1], np.asarray(sw["up"][2]) * 1e3, "s-", color=c, ms=4, mfc="none", lw=0.6,
                label=f"series {r['R_series']:g} Ω, supply stepped up ({verdict})")
        if sw.get("down") is not None:
            ax.plot(sw["down"][1], np.asarray(sw["down"][2]) * 1e3, "v--", color=c, ms=3, lw=0.6,
                    label=f"series {r['R_series']:g} Ω, stepped down")
    ax.set(xlabel="voltage across the thermistor (V)", ylabel="current (mA)",
           title="(b) I–V under voltage bias, and sweeps with a series resistor")
    ax.legend(fontsize=7)
    ax = axes[1, 0]
    ax.plot(V, iv["loop_gain_model"], "C0-", label=f"from fitted R(T) and dP/dT (P ∝ ΔT^{iv['exponent']:.2f})")
    ok = np.abs(iv["loop_gain_iv"]) < 50
    ax.plot(V[ok], iv["loop_gain_iv"][ok], "C1o", ms=4, label="from the I–V slope: (Z − R)/(Z + R)")
    ax.axhline(1.0, color="k", ls=":", lw=0.8)
    ax.set(xlabel="voltage across the thermistor (V)", ylabel="loop gain", title="(c) Loop gain, two ways")
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    for k, ((V_s, t, I_t, *_), s) in enumerate(zip(data["steps"], res["steps"])):
        if "tau_eff" not in s:
            continue
        x, c = np.asarray(t) - s["t0"], f"C{k % 10}"
        ax.plot(x, (np.asarray(I_t) - s["I_inf"]) / (s["I0"] - s["I_inf"]), ".", color=c, ms=3)
        label = (f"{V_s:g} V: τ_eff {s['tau_eff']:.1f} s, loop gain {s['loop_gain']:.1f} → τ {s['tau']:.1f} s" if s["valid"]
                 else f"{V_s:g} V: fit rejected (τ_eff {s['tau_eff']:.3g} s)")
        ax.plot(x[x >= 0], np.exp(-x[x >= 0] / s["tau_eff"]), color=c, lw=1, ls="-" if s["valid"] else "--", label=label)
    ax.set(xlabel="time after the step (s); rows recorded before it are at negative times",
           ylabel="normalised current change", title="(d) Step response" + (f"; {note}" if note else ""))
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)
    for a in axes.flat:
        a.grid(alpha=0.3)
    fig.suptitle(title, fontsize=12, color=color)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)

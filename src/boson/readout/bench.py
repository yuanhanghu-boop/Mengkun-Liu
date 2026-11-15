"""PTC 台架数据的分析：R(T) 标定、电压偏置下的 I–V、小台阶响应、恒流下的跳变。

数据文件的格式见 reports/wp2_bench_test_plan.md。这里的函数只处理数组，读文件在
scripts/analyze_bench.py 里。synthetic_dataset 生成的是模型数据，只用来演示和测试分析流程。
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

from .lumped import PTCThermistor


def fit_rt(T, R, R_max=1e6):
    """由小功率下的 R(T) 标定数据拟合 R = R25·(1 + exp(a·(T − T_ref)))。返回 (R25, T_ref, a)。"""
    T, R = np.asarray(T, float), np.asarray(R, float)
    law = lambda t, lr25, t_ref, a: lr25 + np.logaddexp(0.0, a * (t - t_ref))      # ln R
    k = np.argmin(abs(R - 2 * R.min()))
    p, _ = curve_fit(law, T, np.log(R), p0=[np.log(R.min()), T[k], 0.1])
    return float(np.exp(p[0])), float(p[1]), float(p[2])


def analyze_iv(V, I, ptc, T_amb):
    """电压偏置下的稳态 I–V（V 是热敏电阻两端电压）。

    每个点由 R = V/I 反推温度，再拟合散热 P = V·I = K·(T − T_amb)^m。m = 1 是耗散常数不变；
    自然对流下 m 约 1.25。进入回路增益和时间常数的是微分热导 G_d = dP/dT = m·P/(T − T_amb)，
    不是平均值 P/(T − T_amb)。结果里的 G 是平均热导（过原点直线的斜率），只作参考。
    回路增益给出两种：模型值 P·(dR/dT)/(R·G_d)，以及由 I–V 斜率直接得到的 (Z − R)/(Z + R)，Z = dV/dI。
    """
    V, I = np.asarray(V, float), np.asarray(I, float)
    R, P = V / I, V * I
    use = R > 1.2 * ptc.R25                                  # 转变以下 R 几乎不随 T 变，反推的温度不可靠
    T = np.full_like(R, np.nan)
    T[use] = ptc.temperature(R[use])
    dT = T[use] - T_amb
    G = float(np.sum(P[use] * dT) / np.sum(dT**2))
    m, lnK = np.polyfit(np.log(dT), np.log(P[use]), 1)
    G_d = np.where(use, m * P / np.where(use, T - T_amb, 1.0), np.nan)
    loop_model = np.where(use, P * ptc.dR_dT(np.where(use, T, ptc.T_ref)) / (R * np.where(use, G_d, 1.0)), 0.0)
    Z = np.gradient(V, I)
    return {"R": R, "P": P, "T": T, "used": use, "G": G, "exponent": float(m), "K": float(np.exp(lnK)), "G_d": G_d,
            "loop_gain_model": loop_model,
            "loop_gain_iv": (Z - R) / (Z + R), "I_peak": float(I.max()), "V_at_I_peak": float(V[np.argmax(I)])}


def fit_step(t, y):
    """单指数拟合 y = y_inf + (y0 − y_inf)·exp(−t/τ)。返回 (τ, y0, y_inf)。"""
    t, y = np.asarray(t, float) - t[0], np.asarray(y, float)
    f = lambda tt, tau, y0, yi: yi + (y0 - yi) * np.exp(-tt / tau)
    k = np.argmin(abs(y - (y[-1] + (y[0] - y[-1]) / np.e)))
    p, _ = curve_fit(f, t, y, p0=[max(t[k], t[1]), y[0], y[-1]])
    return float(p[0]), float(p[1]), float(p[2])


def natural_time_constant(tau_eff, R, loop_gain, R_L):
    """由实测的 τ_eff 反推 τ = C/G（β = 0）：τ = τ_eff·(1 + r + (1 − r)·ℒ)/(1 + r)，r = R_L/R。"""
    r = R_L / R
    return tau_eff * (1 + r + (1 - r) * loop_gain) / (1 + r)


def stable_state(ptc, T_amb, V_s, R_L, branch="low"):
    """给定电源电压的稳定稳态 (T, I)。双稳时 branch 选低温支（'low'）或高温支（'high'）。"""
    st = [s for s in ptc.steady_states(T_amb, V_s, R_L) if s[2]]
    T, I, _ = st[0] if branch == "low" else st[-1]
    return T, I


def load_line_jump(ptc, T_amb, R_series, n=20000):
    """串联电阻 R_series 时，电源电压升到多少会跳变（低温支消失）。不会跳变时返回 None。

    沿稳态曲线以温度为参数：P = G·(T − T_amb)，I = √(P/R)，电源电压 V_s = I·(R + R_series)。
    V_s 随温度的第一个极大值就是跳变点，此处负载线与 I–V 曲线相切：|dV/dI| = R_series。
    V_s 单调（R_series 小于负阻段 |dV/dI| 的最小值）时不跳变。
    """
    T = np.linspace(T_amb + 0.01, ptc.t_scan_max, n)
    R = ptc.R(T)
    I = np.sqrt(ptc.G * (T - T_amb) / R)
    V_s = I * (R + R_series)
    d = np.diff(V_s)
    k = np.where((d[:-1] > 0) & (d[1:] <= 0))[0]
    if not len(k):
        return None
    i = k[0] + 1
    return {"V_supply": float(V_s[i]), "I": float(I[i]), "V_device": float(I[i] * R[i]), "T": float(T[i])}


def jump_from_iv(V, I, R_series):
    """直接由实测的电压偏置 I–V 预测串联电阻 R_series 下的跳变电源电压，不依赖 R(T) 和散热的模型。

    沿 I–V 曲线，电源电压是 V + I·R_series；它的第一个极大值就是跳变点。曲线先做 3 点中值滤波。
    没有极大值（不跳变）时返回 None。
    """
    V, I = np.asarray(V, float), np.asarray(I, float)
    V_s = V + I * R_series
    sm = np.array([np.median(V_s[max(k - 1, 0):k + 2]) for k in range(len(V_s))])
    for k in range(1, len(sm) - 2):
        if sm[k] >= sm[k - 1] and sm[k + 1] < sm[k] and sm[k + 2] < sm[k]:
            return float(V_s[max(k - 1, 0):k + 2].max())
    return None


def synthetic_dataset(ptc, T_amb, R_sense, R_series, rng, noise=2e-3):
    """按模型生成一套台架数据（带相对噪声 noise）。这是模型数据，不是测量数据。

    返回字典：rt (T, R)；iv (V_s, V, I)；steps [(V_s, t, I), …]；cb (V_s, V, I)（串 R_series，逐级升压）。
    """
    jit = lambda x: np.asarray(x) * (1 + noise * rng.standard_normal(np.shape(x)))
    T_cal = np.arange(T_amb, ptc.T_ref + 30.01, 5.0)
    rt = (T_cal, jit(ptc.R(T_cal)))
    V_set = np.r_[np.arange(0.5, 4.0, 0.5), np.arange(4.0, 30.01, 1.0)]
    pts = [stable_state(ptc, T_amb, v, R_sense) for v in V_set]
    I_iv = np.array([p[1] for p in pts])
    V_iv = np.array([p[1] * ptc.R(p[0]) for p in pts])
    steps = []
    for v in (8.0, 14.0, 22.0):
        T0, _ = stable_state(ptc, T_amb, v, R_sense)
        t, _, I = ptc.simulate(T0, 4 * ptc.tau, T_amb, 1.03 * v, R_sense, n=240)
        steps.append((v, t, jit(I)))
    # 串较大的电阻，电源电压逐级升高；负载线与 I–V 曲线相切后跳到高阻态
    V_cb, T_prev, V_dev, I_cb = np.arange(2.0, 30.01, 1.0), T_amb, [], []
    for v in V_cb:
        _, T_run, I_run = ptc.simulate(T_prev, 12 * ptc.tau, T_amb, v, R_series, n=60)
        T_prev = T_run[-1]
        I_cb.append(I_run[-1]); V_dev.append(I_run[-1] * ptc.R(T_prev))
    return {"rt": rt, "iv": (V_set, jit(V_iv), jit(I_iv)), "steps": steps, "cb": (V_cb, jit(V_dev), jit(I_cb))}


def analyze(data, T_amb, R_sense, R_max=1e6, R_series=None):
    """完整的分析流程。data 的结构同 synthetic_dataset 的返回值。返回 (拟合出的 PTCThermistor, 结果字典)。

    R_series 是跳变实验里串联的电阻；给了它就用拟合出的模型预测跳变的电源电压，与实测对照。
    """
    R25, T_ref, a = fit_rt(*data["rt"], R_max=R_max)
    ptc = PTCThermistor(R25=R25, T_ref=T_ref, a=a, G=1.0, C=1.0, R_max=R_max)
    _, V, I = data["iv"]
    iv = analyze_iv(V, I, ptc, T_amb)
    ptc.G = iv["G"]
    steps = []
    for V_s, t, I_t in data.get("steps", []):
        tau_eff, I0, I_inf = fit_step(t, I_t)
        k = np.argmin(abs(np.asarray(data["iv"][0]) - V_s))         # 台阶前的工作点：I–V 表里电源电压相同的那一行
        tau = natural_time_constant(tau_eff, iv["R"][k], iv["loop_gain_model"][k], R_sense)
        steps.append({"V_s": float(V_s), "tau_eff": tau_eff, "loop_gain": float(iv["loop_gain_model"][k]),
                      "R": float(iv["R"][k]), "tau": float(tau), "C": float(tau * iv["G_d"][k])})   # τ = C/G_d
    if steps:
        ptc.C = float(np.mean([s["C"] for s in steps]))
    out = {"R25": R25, "T_ref": T_ref, "a": a, "G": iv["G"], "exponent": iv["exponent"], "iv": iv, "steps": steps,
           "tau": float(np.mean([s["tau"] for s in steps])) if steps else None,
           "C": float(np.mean([s["C"] for s in steps])) if steps else None}
    if "cb" in data:                                                  # 串大电阻：器件电压突增的那一步就是跳变
        Vs_cb, V_cb, I_cb = (np.asarray(x, float) for x in data["cb"])
        j = int(np.argmax(np.diff(V_cb)))
        pred = load_line_jump(ptc, T_amb, R_series) if R_series else None
        out["current_bias"] = {"I_max": float(np.max(I_cb)), "I_peak_voltage_bias": iv["I_peak"],
                               "jump_between_V": [float(Vs_cb[j]), float(Vs_cb[j + 1])],
                               "predicted_jump_V": jump_from_iv(V, I, R_series) if R_series else None,   # 由实测 I–V
                               "predicted_jump_V_model": pred["V_supply"] if pred else None}             # 由拟合的模型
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
    _, V, I = data["iv"]
    pts = [stable_state(fit, T_amb, v, R_sense) for v in np.linspace(data["iv"][0].min(), data["iv"][0].max(), 120)]
    Ig = np.array([q[1] for q in pts])
    ax.plot(V, I * 1e3, "C0o", ms=4, label=f"voltage bias (sense resistor {R_sense:g} Ω)")
    ax.plot(Ig * fit.R(np.array([q[0] for q in pts])), Ig * 1e3, "C0-", lw=1, label="fitted model")
    if "cb" in data:
        ax.plot(data["cb"][1], data["cb"][2] * 1e3, "C3s", ms=4, mfc="none", label="large series resistor, stepping the supply up")
    ax.set(xlabel="voltage across the thermistor (V)", ylabel="current (mA)",
           title="(b) I–V: smooth under voltage bias, jump with a large series resistor")
    ax.legend(fontsize=8)
    ax = axes[1, 0]
    iv = res["iv"]
    ax.plot(V, iv["loop_gain_model"], "C0-", label=f"from fitted R(T) and dP/dT (P ∝ ΔT^{iv['exponent']:.2f})")
    ok = np.abs(iv["loop_gain_iv"]) < 50
    ax.plot(V[ok], iv["loop_gain_iv"][ok], "C1o", ms=4, label="from the I–V slope: (Z − R)/(Z + R)")
    ax.axhline(1.0, color="k", ls=":", lw=0.8)
    ax.set(xlabel="voltage across the thermistor (V)", ylabel="loop gain", title="(c) Loop gain, two ways")
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    for (V_s, t, I_t), s, c in zip(data["steps"], res["steps"], ("C0", "C1", "C2")):
        y = (I_t - I_t[-1]) / (I_t[0] - I_t[-1])
        ax.plot(t, y, c + ".", ms=3)
        ax.plot(t, np.exp(-t / s["tau_eff"]), c, lw=1, label=f"{V_s:g} V: τ_eff {s['tau_eff']:.1f} s, loop gain {s['loop_gain']:.1f} → τ {s['tau']:.1f} s")
    ax.set(xlabel="time after a small voltage step (s)", ylabel="normalised current change",
           title="(d) Step response" + (f"; {note}" if note else ""))
    ax.legend(fontsize=8)
    for a in axes.flat:
        a.grid(alpha=0.3)
    fig.suptitle(title, fontsize=12, color=color)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)

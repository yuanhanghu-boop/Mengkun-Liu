"""WP2（M5）：PTC 热敏电阻模型和台架数据分析流程（用模型生成的数据检验）。"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from boson.readout import bench
from boson.readout.lumped import PTCThermistor

T_AMB, R_SENSE, R_SERIES = 298.15, 10.0, 270.0
SPARSE_GRID = np.array([1.0, 3.0, 5.0, 8.0, 12.0, 16.0, 22.0, 30.0])


@pytest.fixture(scope="module")
def ptc():
    return PTCThermistor(R25=50.0, T_ref=353.15, a=0.15, G=8e-3, C=0.24, R_max=1e5)


@pytest.fixture(scope="module")
def clean(ptc):
    """无噪声的模型数据：串 270 Ω（跳变）和 150 Ω（不跳变，但接近临界）。"""
    return bench.synthetic_dataset(ptc, T_AMB, R_SENSE, [R_SERIES, 150.0], np.random.default_rng(0), noise=0.0)


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("analyze_bench", Path(__file__).resolve().parents[1] / "scripts" / "analyze_bench.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def step_record(ptc, V0, R_L, pre=10.0, ramp=0.0, frac=0.03, K=None, m=1.0, t_end=120.0, dt=0.5):
    """测试自带的积分器，不经过 PTCThermistor.simulate：C·dT/dt = V_s(t)²·R/(R_L + R)² − K·ΔT^m。

    电源电压在 pre 秒时升高 frac（ramp > 0 时在 ramp 秒内线性升完）。返回 (t, I, V_s)。
    """
    K = ptc.G if K is None else K
    V = lambda t: V0 * (1 + frac * (np.clip((t - pre) / ramp, 0.0, 1.0) if ramp else float(t >= pre)))
    heat = lambda T, v: v**2 * ptc.R(T) / (R_L + ptc.R(T)) ** 2 - K * (T - T_AMB) ** m
    T0 = brentq(heat, T_AMB + 1.0, ptc.T_ref + 100.0, args=(V0,))
    t = np.arange(0.0, pre + t_end + dt / 2, dt)
    sol = solve_ivp(lambda t, y: [heat(y[0], V(t)) / ptc.C], (0.0, t[-1]), [T0], t_eval=t, rtol=1e-8, atol=1e-12, max_step=dt / 2)
    V_t = np.array([V(x) for x in t])
    return t, V_t / (R_L + ptc.R(sol.y[0])), V_t


def test_ptc_law(ptc):
    assert np.isclose(ptc.R(ptc.T_ref), 2 * ptc.R25, rtol=2e-3, atol=0)              # 参考温度处电阻是最小值的 2 倍
    T = np.array([340.0, 355.0, 370.0])
    assert np.allclose(ptc.temperature(ptc.R(T)), T, atol=0)
    h = 1e-4
    assert np.allclose(ptc.dR_dT(T), (ptc.R(T + h) - ptc.R(T - h)) / (2 * h), rtol=1e-6, atol=0)


def test_fit_rt_includes_saturation():
    """标定点进入 R_max 的饱和区时，拟合仍还原 a 和 T_ref（不含 R_max 的拟合式会把 a 低估 17%）。"""
    steep = PTCThermistor(R25=50.0, T_ref=353.15, a=0.30, G=8e-3, C=0.24, R_max=1e5)
    T = np.arange(T_AMB, steep.T_ref + 30.01, 5.0)
    R25, T_ref, a = bench.fit_rt(T, steep.R(T), R_max=steep.R_max)
    assert np.allclose([R25, T_ref, a], [steep.R25, steep.T_ref, steep.a], rtol=1e-6, atol=0)


def test_voltage_bias_single_state_current_bias_bistable(ptc):
    """电压偏置：任何电源电压下只有一个稳态；串大电阻：有一段电压范围出现两个稳定态。"""
    for V in (5.0, 12.0, 25.0):
        assert len(ptc.steady_states(T_AMB, V, R_SENSE)) == 1
    stable = [[s[:2] for s in ptc.steady_states(T_AMB, V, R_SERIES) if s[2]] for V in (15.0, 24.5, 29.0)]
    assert [len(st) for st in stable] == [1, 2, 1]
    for V, st in zip((15.0, 24.5, 29.0), stable):                                  # bench 里快的那个解法与 lumped 的一致
        assert np.allclose(bench.stable_state(ptc, T_AMB, V, R_SERIES, "low"), st[0], rtol=1e-9, atol=0)
        assert np.allclose(bench.stable_state(ptc, T_AMB, V, R_SERIES, "high"), st[-1], rtol=1e-9, atol=0)
    # 负载线判据：串联电阻小于负阻段 |dV/dI| 的最小值（这组参数 160 Ω）就不跳变
    assert bench.load_line_jump(ptc, T_AMB, 150.0) is None
    jump = bench.load_line_jump(ptc, T_AMB, R_SERIES)
    assert np.isclose(jump["V_supply"], 25.5, atol=0.1) and np.isclose(jump["V_return"], 23.5, atol=0.1)
    T, I = jump["T"], jump["I"]
    L = ptc.loop_gain(T, I)
    assert np.isclose(ptc.R(T) * (L + 1) / (L - 1), R_SERIES, rtol=0.01, atol=0)   # 相切：|dV/dI| = R_series
    # 跳回的电压：再低一点，高温支就不存在了
    assert sum(s[2] for s in ptc.steady_states(T_AMB, jump["V_return"] + 0.05, R_SERIES)) == 2
    assert sum(s[2] for s in ptc.steady_states(T_AMB, jump["V_return"] - 0.05, R_SERIES)) == 1


def test_natural_time_constant_against_heat_balance(ptc):
    """反推公式对照另一条独立的式子：把热平衡方程直接线性化，1/τ_eff = (G − ∂P_J/∂T)/C，
    P_J = V_s²·R/(R_L + R)²，∂P_J/∂T = V_s²·R'·(R_L − R)/(R_L + R)³。负载电阻取器件电阻的 0.3 倍。"""
    T0 = 365.0
    R, dR = ptc.R(T0), ptc.dR_dT(T0)
    R_L = 0.3 * R
    I0 = np.sqrt(ptc.G * (T0 - T_AMB) / R)
    V_s = I0 * (R + R_L)
    tau_eff = ptc.C / (ptc.G - V_s**2 * dR * (R_L - R) / (R_L + R) ** 3)
    loop_gain = I0**2 * dR / ptc.G
    assert loop_gain > 5 and tau_eff < ptc.tau / 3
    assert np.isclose(bench.natural_time_constant(tau_eff, R, loop_gain, R_L), ptc.tau, rtol=1e-9, atol=0)


def test_step_time_constant_matches_tes_formula(ptc):
    """小台阶的指数拟合 = τ·(1 + r)/(1 + r + (1 − r)·ℒ)。"""
    T0, I0 = bench.stable_state(ptc, T_AMB, 14.0, R_SENSE)
    t, _, I = ptc.simulate(T0, 4 * ptc.tau, T_AMB, 14.0 * 1.002, R_SENSE, n=400)
    tau_fit, y0, y_inf, t0 = bench.fit_step(t, I)
    assert ptc.loop_gain(T0, I0) > 5 and t0 == 0.0
    assert np.isclose(tau_fit, ptc.tau_eff(T0, I0, R_SENSE), rtol=0.02, atol=0)
    assert np.isclose(y0, I[0], rtol=1e-4, atol=0) and np.isclose(y_inf, I[-1], rtol=1e-4, atol=0)


def test_step_fit_ignores_rows_before_the_step(ptc, clean):
    """记录里有台阶之前的读数、电压慢慢调过去、读数有噪声时，拟合不给出错的或负的时间常数。"""
    ref = bench.fit_step(*step_record(ptc, 14.0, R_SENSE, pre=0.0)[:2])[0]
    assert np.isclose(ref, ptc.tau_eff(*bench.stable_state(ptc, T_AMB, 14.0, R_SENSE), R_SENSE), rtol=0.05, atol=0)   # 3% 的台阶偏小约 4%
    for pre in (2.0, 10.0, 30.0):
        tau, _, _, t0 = bench.fit_step(*step_record(ptc, 14.0, R_SENSE, pre=pre)[:2])
        assert np.isclose(tau, ref, rtol=1e-3, atol=0) and t0 == pre
    # 电压在 3 s 里调过去：只看电流会偏大约 7%；同时记录了电源电压，就从电压到位的那一行开始拟合
    t, I, V = step_record(ptc, 14.0, R_SENSE, ramp=3.0)
    assert bench.fit_step(t, I)[0] > 1.05 * ref
    tau, _, _, t0 = bench.fit_step(t, I, V)
    assert np.isclose(tau, ref, rtol=0.01, atol=0) and t0 == 13.0
    _, res = bench.analyze(dict(clean, steps=[(14.0, t, I, V)]), T_AMB, R_SENSE, R_max=ptc.R_max)   # 台阶的第 4 项是电源电压
    assert res["steps"][0]["tau_eff"] == tau and res["steps"][0]["valid"]
    # 噪声 0.3%（计划要求的精度）：20 次里没有离谱的值，散布约 6%
    t, I, _ = step_record(ptc, 14.0, R_SENSE)
    rng = np.random.default_rng(2)
    taus = np.array([bench.fit_step(t, I * (1 + 3e-3 * rng.standard_normal(len(I))))[0] for _ in range(20)])
    assert np.all(abs(taus / ref - 1) < 0.25) and np.std(taus) < 0.1 * ref
    # 噪声 1%：结果可以不准，但必须是正的、有限的
    taus = np.array([bench.fit_step(t, I * (1 + 1e-2 * rng.standard_normal(len(I))))[0] for _ in range(40)])
    assert np.all((taus > 0) & (taus < t[-1]))
    # 还在加速漂移、没有稳下来的记录：τ 是正的，而且大得会被 analyze 挡掉（超过记录长度的三分之一）
    t = np.arange(0.0, 60.0, 0.5)
    assert bench.fit_step(t, 1.0 - 0.05 * np.expm1(t / 200.0))[0] > t[-1] / 3


def test_pipeline_recovers_parameters(ptc):
    data = bench.synthetic_dataset(ptc, T_AMB, R_SENSE, [R_SERIES, 82.0], np.random.default_rng(1))
    fit, res = bench.analyze(data, T_AMB, R_SENSE, R_max=ptc.R_max)
    assert res["warnings"] == []
    assert np.isclose(res["R25"], ptc.R25, rtol=0.02, atol=0) and abs(res["T_ref"] - ptc.T_ref) < 0.5
    assert np.isclose(res["a"], ptc.a, rtol=0.03, atol=0) and np.isclose(res["G"], ptc.G, rtol=0.03, atol=0)
    assert np.isclose(res["exponent"], 1.0, atol=0.03)                              # 生成数据用的是恒定的耗散常数
    assert all(s["valid"] for s in res["steps"])
    assert np.isclose(res["tau"], ptc.tau, rtol=0.12, atol=0)                       # 3% 的台阶不算无穷小，时间常数偏小几个百分点
    assert np.isclose(res["C"], ptc.C, rtol=0.12, atol=0) and fit.C == res["C"]
    assert np.isclose(res["min_dVdI"], 160.0, rtol=0.08, atol=0)                    # 5 点直线拟合偏大约 4%
    assert np.isclose(res["sense_resistance_from_data"], R_SENSE, rtol=0.03, atol=0) and res["iv_up_down_max_diff"] < 0.02
    jump, smooth = res["sweeps"]
    assert jump["jump"] is True and jump["jump_basis"] == "down_sweep"
    assert np.isclose(jump["I_max"], jump["I_peak_voltage_bias"], rtol=0.05, atol=0)   # 跳变前的最大电流 ≈ 电压偏置 I–V 的电流峰
    lo, hi = jump["jump_between_V"]
    assert lo == 25.0 and hi == 25.5                                                # 真值 25.48 V，扫描步长 0.5 V
    for key, truth in (("predicted_jump_V", 25.48), ("predicted_jump_V_model", 25.48),
                       ("predicted_return_V", 23.47), ("predicted_return_V_model", 23.47)):
        assert np.isclose(jump[key], truth, atol=0.3)                               # 由实测 I–V、由拟合的模型
    assert jump["hysteresis_between_V"] == [23.5, 25.0]
    assert smooth["jump"] is False and smooth["jump_between_V"] is None and smooth["hysteresis_between_V"] == []
    roles = {r["R"]: r["role"] for r in res["resistor_table"]}
    assert roles[82.0] == "no_jump" and roles[270.0] == "jump" and roles[150.0] == "" and roles[390.0] == ""   # 390 Ω 超过 30 V


def test_step_operating_point_is_interpolated(ptc, clean):
    """台阶电压落在 I–V 的两行之间时，工作点按电源电压插值；用 0.3% 的小台阶，各台阶的 τ 和 C 都要对上。"""
    data = dict(clean, steps=[(v, *step_record(ptc, v, R_SENSE, frac=0.003)[:2]) for v in (8.5, 14.5, 22.5)])
    _, res = bench.analyze(data, T_AMB, R_SENSE, R_max=ptc.R_max)
    assert res["warnings"] == []
    for s in res["steps"]:
        T0, I0 = bench.stable_state(ptc, T_AMB, s["V_s"], R_SENSE)
        assert s["valid"] and np.isclose(s["loop_gain"], ptc.loop_gain(T0, I0), rtol=0.01, atol=0)
        assert np.isclose(s["R"], ptc.R(T0), rtol=0.01, atol=0)
        assert np.isclose(s["tau"], ptc.tau, rtol=0.02, atol=0) and np.isclose(s["C"], ptc.C, rtol=0.02, atol=0)
    # I–V 在台阶附近太稀，或台阶在 I–V 的范围之外：给出警告，后者不计入平均
    iv = tuple(x[(clean["iv"][0] < 13.0) | (clean["iv"][0] > 16.0)] for x in clean["iv"])
    _, res = bench.analyze(dict(data, iv=iv), T_AMB, R_SENSE, R_max=ptc.R_max)
    assert any("14.5 V" in w and "插值" in w for w in res["warnings"]) and res["steps"][1]["valid"]
    _, res = bench.analyze(dict(data, iv=tuple(x[clean["iv"][0] <= 20.0] for x in clean["iv"])), T_AMB, R_SENSE, R_max=ptc.R_max)
    assert [s["valid"] for s in res["steps"]] == [True, True, False] and any("22.5 V" in w for w in res["warnings"])


def test_untrustworthy_steps_are_excluded(ptc, clean):
    """记录太短（τ_eff 超过记录长度的三分之一）的台阶不进入平均；噪声太大的台阶给出警告。"""
    good = [(v, *step_record(ptc, v, R_SENSE)[:2]) for v in (8.0, 14.0)]
    _, ref = bench.analyze(dict(clean, steps=good), T_AMB, R_SENSE, R_max=ptc.R_max)
    t, I, _ = step_record(ptc, 22.0, R_SENSE, t_end=6.0)                            # 台阶后只记了 6 s，τ_eff 约 2.7 s
    _, res = bench.analyze(dict(clean, steps=[*good, (22.0, t, I)]), T_AMB, R_SENSE, R_max=ptc.R_max)
    assert [s["valid"] for s in res["steps"]] == [True, True, False]
    assert res["tau"] == ref["tau"] and res["C"] == ref["C"] and any("22 V" in w and "不计入平均" in w for w in res["warnings"])
    _, res = bench.analyze(dict(clean, steps=[(22.0, t[:6], I[:6])]), T_AMB, R_SENSE, R_max=ptc.R_max)      # 拟合不了
    assert res["tau"] is None and res["C"] is None and len(res["warnings"]) == 1
    t, I, _ = step_record(ptc, 14.0, R_SENSE)
    noisy = I * (1 + 1e-2 * np.random.default_rng(3).standard_normal(len(I)))
    _, res = bench.analyze(dict(clean, steps=[(14.0, t, noisy)]), T_AMB, R_SENSE, R_max=ptc.R_max)
    assert res["steps"][0]["noise_to_step"] > 0.1 and any("残差" in w for w in res["warnings"])
    assert res["tau"] is None or res["tau"] > 0


def test_sweep_without_jump_is_not_called_a_jump(ptc, clean):
    """串 150 Ω（小于 |dV/dI| 的最小值 160 Ω）：器件电压有很陡的一步，但不是跳变。"""
    _, res = bench.analyze(clean, T_AMB, R_SENSE, R_max=ptc.R_max)
    jump, steep = res["sweeps"]
    assert jump["jump"] is True and steep["jump"] is False and steep["jump_basis"] == "down_sweep"
    assert steep["jump_between_V"] is None and steep["hysteresis_between_V"] == []
    assert steep["predicted_jump_V"] is None and steep["predicted_jump_V_model"] is None
    lo, hi = steep["steepest_step_between_V"]
    assert 16.0 <= lo < hi <= 17.0 and steep["steepest_step_device_V"][1] > 1.2 * steep["steepest_step_device_V"][0]
    assert np.isclose(steep["ratio_to_min_dVdI"], 150.0 / 160.0, rtol=0.06, atol=0) and res["warnings"] == []
    # 只有升压扫描：会跳变的按实测 I–V 的预测判定，不跳变的仍然不算跳变
    up_only = dict(clean, sweeps=[{k: v for k, v in sw.items() if k != "down"} for sw in clean["sweeps"]])
    _, res = bench.analyze(up_only, T_AMB, R_SENSE, R_max=ptc.R_max)
    assert [(s["jump"], s["jump_basis"]) for s in res["sweeps"]] == [(True, "iv_prediction"), (False, "iv_prediction")]
    assert res["sweeps"][0]["jump_between_V"] == [25.0, 25.5] and res["sweeps"][1]["jump_between_V"] is None


def test_sparse_iv_is_reported_as_undecided(ptc, clean):
    """电压偏置 I–V 只有 8 个点：会跳变的 220 Ω 从 I–V 上看不出来，结论应是"判断不了"，不是"不跳变"。"""
    pts = [bench.stable_state(ptc, T_AMB, v, R_SENSE) for v in SPARSE_GRID]
    iv = (SPARSE_GRID, np.array([i * ptc.R(T) for T, i in pts]), np.array([i for _, i in pts]))
    assert bench.load_line_jump(ptc, T_AMB, 220.0) is not None and bench.jump_from_iv(iv[1], iv[2], 220.0) is None
    up = lambda R: bench.synthetic_dataset(ptc, T_AMB, R_SENSE, R, np.random.default_rng(0), noise=0.0)["sweeps"][0]["up"]
    sweeps = [{"name": f"{R:g}", "R_series": R, "up": up(R)} for R in (220.0, R_SERIES)]
    _, res = bench.analyze(dict(clean, iv=iv, sweeps=sweeps, steps=[]), T_AMB, R_SENSE, R_max=ptc.R_max)
    assert res["iv"]["sparse"] and any("少于" in w for w in res["warnings"])
    assert res["sweeps"][0]["jump"] is None and res["sweeps"][0]["jump_basis"] == "iv_too_sparse"
    assert res["sweeps"][1]["jump"] is True and 24.5 < res["sweeps"][1]["predicted_jump_V"] < 25.5   # 稀的 I–V 给出的是下限
    assert res["min_dVdI"] > 1.2 * 160.0                                            # 割线斜率只是上限
    # 同一批扫描配上够密的 I–V：两个都判定为跳变
    _, res = bench.analyze(dict(clean, sweeps=sweeps), T_AMB, R_SENSE, R_max=ptc.R_max)
    assert [s["jump"] for s in res["sweeps"]] == [True, True] and not res["iv"]["sparse"]


def test_input_checks_and_old_format(ptc, clean):
    """扫描文件与登记的电阻对不上（相差超过 5%）、标定范围不够时给出警告；旧格式（一个 cb 加 R_series）照常分析。"""
    wrong = dict(clean, sweeps=[dict(clean["sweeps"][1], R_series=R_SERIES)])        # 150 Ω 的数据登记成 270 Ω
    _, res = bench.analyze(wrong, T_AMB, R_SENSE, R_max=ptc.R_max)
    assert np.isclose(res["sweeps"][0]["R_series_from_data"], 150.0, rtol=1e-6, atol=0)
    assert any("登记的串联电阻是 270 Ω" in w for w in res["warnings"])
    # 按 270 Ω 预测会跳变，但降压扫描与升压扫描重合：以扫描为准（不算跳变），并指出两者不符
    assert res["sweeps"][0]["predicted_jump_V"] is not None and res["sweeps"][0]["jump"] is False
    assert any("没有回滞" in w and "预测会跳变" in w for w in res["warnings"])
    _, res = bench.analyze(clean, T_AMB, 12.0, R_max=ptc.R_max)
    assert any("取样电阻" in w for w in res["warnings"]) and all(s["valid"] for s in res["steps"])
    # 负载电阻登记得比器件电阻还大：反推出的 τ 是负的，这样的台阶不进入平均
    _, res = bench.analyze(clean, T_AMB, 2000.0, R_max=ptc.R_max)
    assert all(s["tau"] < 0 and not s["valid"] for s in res["steps"]) and res["tau"] is None and res["C"] is None
    assert sum("不是正数" in w for w in res["warnings"]) == 3
    short = tuple(x[clean["rt"][0] <= ptc.T_ref + 10.0] for x in clean["rt"])           # 标定只做到 90 °C，工作时到 102 °C
    _, res = bench.analyze(dict(clean, rt=short), T_AMB, R_SENSE, R_max=ptc.R_max)
    assert sum("标定" in w and "外推" in w for w in res["warnings"]) == 1
    old = {k: v for k, v in clean.items() if k not in ("sweeps", "iv_down")} | {"cb": clean["sweeps"][0]["up"]}
    _, res = bench.analyze(old, T_AMB, R_SENSE, R_max=ptc.R_max, R_series=R_SERIES)
    assert len(res["sweeps"]) == 1 and res["sweeps"][0]["jump"] is True and res["warnings"] == []
    assert np.isclose(res["sweeps"][0]["predicted_jump_V"], 25.48, atol=0.2) and res["iv_up_down_max_diff"] is None
    _, res = bench.analyze(old, T_AMB, R_SENSE, R_max=ptc.R_max)                    # 没登记阻值：用数据反推的
    assert np.isclose(res["sweeps"][0]["R_series"], R_SERIES, rtol=1e-6, atol=0)


def test_convective_dissipation_is_recovered(ptc):
    """散热 P ∝ ΔT^1.25（自然对流）时：拟合出指数，回路增益用微分热导，与 I–V 斜率给出的一致。"""
    T = np.linspace(T_AMB + 15.0, T_AMB + 75.0, 400)
    P = 3e-3 * (T - T_AMB) ** 1.25
    R = ptc.R(T)
    V, I = np.sqrt(P * R), np.sqrt(P / R)
    iv = bench.analyze_iv(V, I, ptc, T_AMB)
    assert np.isclose(iv["exponent"], 1.25, rtol=1e-3, atol=0)
    sel = iv["used"].copy()                                                         # 只比 R 明显高于 R25 的点（分析只用这些点）
    sel[-20:] = False                                                               # 数值导数在数组端点不准
    assert np.allclose(iv["loop_gain_model"][sel], (T - T_AMB)[sel] * ptc.dR_dT(T)[sel] / R[sel] / 1.25, rtol=1e-3, atol=0)
    ok = np.abs(iv["loop_gain_iv"][sel] - 1) > 0.5                                  # 避开 ℒ = 1 附近
    assert np.allclose(iv["loop_gain_iv"][sel][ok], iv["loop_gain_model"][sel][ok], rtol=0.02, atol=0)
    assert bench.jump_from_iv(V, I, 30.0) is None and bench.jump_from_iv(V, I, 2000.0) is not None
    Z = np.gradient(V, I)                                                           # |dV/dI| 的最小值对照数值导数
    assert np.isclose(iv["min_dVdI"], np.abs(Z[np.argmax(I) + 5:]).min(), rtol=0.01, atol=0)


def test_pipeline_with_power_law_dissipation(ptc):
    """散热 P = K·ΔT^1.25 的整套数据（台阶由测试自带的积分器生成）：热容要用微分热导反推，
    基于模型的跳变预测要用拟合出的幂律。用平均热导会把 C 低估约 20%，把跳变电压高估约 4.5%。"""
    K, m = 3e-3, 1.25
    state = lambda v, R_L, branch="low": bench.stable_state(ptc, T_AMB, v, R_L, branch, K=K, m=m)
    V_set = np.r_[np.arange(0.5, 12.0, 0.5), np.arange(12.0, 30.01, 1.0)]
    pts = [state(v, R_SENSE) for v in V_set]
    T_cal = np.arange(T_AMB, ptc.T_ref + 30.01, 5.0)
    V_sw = np.arange(2.0, 30.01, 0.5)
    column = lambda grid, R_L, branch: (grid, *np.array([(i * ptc.R(T), i) for T, i in (state(v, R_L, branch) for v in grid)]).T)
    data = {"rt": (T_cal, ptc.R(T_cal)), "iv": (V_set, np.array([i * ptc.R(T) for T, i in pts]), np.array([i for _, i in pts])),
            "steps": [(v, *step_record(ptc, v, R_SENSE, K=K, m=m)[:2]) for v in (8.0, 14.0, 22.0)],
            "sweeps": [{"name": "270", "R_series": R_SERIES, "up": column(V_sw, R_SERIES, "low"), "down": column(V_sw[::-1], R_SERIES, "high")}]}
    _, res = bench.analyze(data, T_AMB, R_SENSE, R_max=ptc.R_max)
    assert np.isclose(res["exponent"], m, rtol=1e-3, atol=0) and np.isclose(res["K"], K, rtol=1e-2, atol=0)
    assert all(np.isclose(s["C"], ptc.C, rtol=0.08, atol=0) for s in res["steps"]) and np.isclose(res["C"], ptc.C, rtol=0.08, atol=0)
    # 真值：沿稳态曲线 V_s = V + I·R_series 的第一个极大值和其后的极小值
    T = np.linspace(T_AMB + 0.01, ptc.T_ref + 150.0, 200001)
    V_s = np.sqrt(K * (T - T_AMB) ** m / ptc.R(T)) * (ptc.R(T) + R_SERIES)
    i = np.where(np.diff(V_s) < 0)[0][0]
    sw = res["sweeps"][0]
    assert sw["jump"] is True and res["warnings"] == []
    for key in ("predicted_jump_V", "predicted_jump_V_model"):
        assert np.isclose(sw[key], V_s[i], rtol=5e-3, atol=0)
    for key in ("predicted_return_V", "predicted_return_V_model"):
        assert np.isclose(sw[key], V_s[i:].min(), rtol=5e-3, atol=0)
    assert sw["jump_between_V"][0] <= V_s[i] <= sw["jump_between_V"][1]


def test_sweep_verdicts_beyond_range_and_near_critical(ptc, clean):
    """预测的跳变电压高于扫描的最高电压：扫描范围内不跳变。阻值略高于临界值、回滞小于步长：判断不了，不说"不是跳变"。"""
    sw = bench.synthetic_dataset(ptc, T_AMB, R_SENSE, [390.0, 180.0], np.random.default_rng(0), noise=0.0)["sweeps"]
    assert bench.load_line_jump(ptc, T_AMB, 390.0)["V_supply"] > 30.0                # 真实的跳变在 34.6 V，扫描只到 30 V
    up_only = {k: v for k, v in sw[0].items() if k != "down"}
    _, res = bench.analyze(dict(clean, sweeps=[up_only, sw[0], sw[1]]), T_AMB, R_SENSE, R_max=ptc.R_max)
    for s in res["sweeps"][:2]:                                                     # 有没有降压扫描都一样
        assert s["jump"] is False and s["jump_basis"] == "jump_above_sweep_range" and s["jump_between_V"] is None
        assert s["predicted_jump_V"] > s["V_supply_max"] == 30.0
    assert sum("高于这次扫描的最高电压" in w for w in res["warnings"]) == 2
    near = res["sweeps"][2]                                                         # 180 Ω：真实的回滞只有 0.16 V，扫描步长 0.5 V
    true = bench.load_line_jump(ptc, T_AMB, 180.0)
    assert 0.1 < true["V_supply"] - true["V_return"] < 0.25 and near["hysteresis_between_V"] == []
    assert near["jump"] is None and near["jump_basis"] == "hysteresis_below_step" and near["ratio_to_min_dVdI"] > 1.0
    # 只有升压扫描时同样判断不了
    _, res = bench.analyze(dict(clean, sweeps=[{k: v for k, v in sw[1].items() if k != "down"}]), T_AMB, R_SENSE, R_max=ptc.R_max)
    assert res["sweeps"][0]["jump"] is None and res["sweeps"][0]["jump_basis"] == "near_critical"


def test_step_fit_survives_noisy_voltage_column_and_bad_readings(ptc):
    """同时记录的电源电压有 0.1% 的噪声或一个坏读数、电流里有一个坏读数时，拟合的起点不被带偏。"""
    ref = bench.fit_step(*step_record(ptc, 14.0, R_SENSE, pre=0.0)[:2])[0]
    t, I, V = step_record(ptc, 14.0, R_SENSE, ramp=3.0)
    rng = np.random.default_rng(5)
    for trial in range(10):
        tau = bench.fit_step(t, I, V * (1 + 1e-3 * rng.standard_normal(len(V))))[0]
        assert np.isclose(tau, ref, rtol=0.03, atol=0), trial
    glitch = V.copy()
    glitch[np.searchsorted(t, 100.0)] *= 1.005                                      # 台阶之后 90 s 处电压读数跳了 0.5%
    assert np.isclose(bench.fit_step(t, I, glitch)[0], ref, rtol=0.03, atol=0)
    t, I, _ = step_record(ptc, 14.0, R_SENSE)
    for k, factor in ((5, 1.06), (5, 0.0), (120, 1.06)):                            # 台阶之前或之后的一个坏读数（偏高 6%，或者掉成 0）
        bad = I.copy()
        bad[k] *= factor
        assert np.isclose(bench.fit_step(t, bad)[0], ref, rtol=0.05, atol=0), (k, factor)


def test_resistor_table_respects_supply_limit(ptc, clean):
    """演示跳变的电阻：1.5–2 倍，并且预测的跳变电压低于电源上限的 95%。没有合适的阻值时给出可用的范围。"""
    V, I = clean["iv"][1], clean["iv"][2]
    role = lambda limit: {r["R"]: r["role"] for r in bench.resistor_table(V, I, V_limit=limit)}
    assert role(30.0)[270.0] == "jump" and role(30.0)[82.0] == "no_jump"
    assert role(30.0)[220.0] == ""                                                 # 1.35 倍：会跳变，但回滞太小，不推荐
    assert role(24.0)[270.0] == "" and role(26.0)[270.0] == ""                     # 25.5 V 跳变：超过 24 V，也超过 26 V 的 95%
    assert role(27.5)[270.0] == "jump"
    lo, hi = bench.jump_window(V, I, 30.0)
    z = bench.negative_slope(V, I)[0]
    assert np.isclose(lo, 1.5 * z, rtol=1e-12, atol=0) and lo < 270.0 < hi <= 2.0 * z + 1e-9
    assert bench.jump_from_iv(V, I, hi)["V_supply"] < 0.95 * 30.0 <= bench.jump_from_iv(V, I, 1.03 * hi)["V_supply"] or hi > 1.99 * z
    lo, hi = bench.jump_window(V, I, 24.0)                                          # 上限低于下限：1.5 倍的电阻也到不了
    assert hi < lo and bench.jump_from_iv(V, I, hi)["V_supply"] < 0.95 * 24.0


def test_calibration_fit_quality_and_short_sampling(ptc, clean):
    """R_max 给错时标定点与拟合式对不上，要有警告；采样间隔太长（响应时间不到采样间隔的 2 倍）的台阶不进入平均。"""
    steep = PTCThermistor(R25=50.0, T_ref=353.15, a=0.30, G=8e-3, C=0.24, R_max=1e5)
    data = bench.synthetic_dataset(steep, T_AMB, R_SENSE, [], np.random.default_rng(0), noise=0.0)
    _, good = bench.analyze(data, T_AMB, R_SENSE, R_max=1e5)
    _, wrong = bench.analyze(data, T_AMB, R_SENSE, R_max=1e6)                        # setup.yaml 里漏了 R_max，用了默认值
    assert good["rt_rms_residual"] < 1e-6 and not any("R_max" in w for w in good["warnings"])
    assert wrong["rt_rms_residual"] > 0.1 and any("R_max" in w for w in wrong["warnings"])
    assert np.isclose(good["a"], 0.30, rtol=1e-6, atol=0) and wrong["a"] < 0.27
    t, I, _ = step_record(ptc, 22.0, R_SENSE, dt=2.0)                                # τ_eff 约 2.7 s，每 2 s 一个点
    _, res = bench.analyze(dict(clean, steps=[(22.0, t, I)]), T_AMB, R_SENSE, R_max=ptc.R_max)
    assert not res["steps"][0]["valid"] and res["tau"] is None and any("采样间隔" in w for w in res["warnings"])


def test_supply_display_offset_is_reported_separately(ptc, clean):
    """电源显示比实际高 0.3 V：反推的取样电阻不受影响，偏移单独报告并警告。"""
    Vs, V, I = clean["iv"]
    _, res = bench.analyze(dict(clean, iv=(Vs + 0.3, V, I)), T_AMB, R_SENSE, R_max=ptc.R_max)
    assert np.isclose(res["sense_resistance_from_data"], R_SENSE, rtol=0.02, atol=0)
    assert np.isclose(res["supply_offset"], 0.3, rtol=0.05, atol=0) and any("系统地高" in w for w in res["warnings"])
    _, res = bench.analyze(clean, T_AMB, R_SENSE, R_max=ptc.R_max)
    assert abs(res["supply_offset"]) < 1e-6 and res["warnings"] == []


def test_script_reads_synthetic_flag_from_every_file(script, tmp_path, capsys, monkeypatch):
    """脚本一级：SYNTHETIC 标记从 setup.yaml 和每个 CSV 读，并点出带标记的文件；数据格式的新旧两种写法都能读。"""
    demo = tmp_path / "demo"
    script.main(["--demo", "--keep", str(demo)])
    out = capsys.readouterr().out
    result = json.loads((demo / "bench_results.json").read_text(encoding="utf-8"))
    assert "不是测量结果" in out and str(demo / "bench_analysis.png") in out and (demo / "bench_analysis.png").stat().st_size > 1e4
    assert result["synthetic_demo"] is True and len(result["synthetic_files"]) == 11 and result["warnings"] == []
    assert np.isclose(result["min_abs_dVdI_ohm"], 160.0, rtol=0.08, atol=0)
    assert [s["jump"] for s in result["series_sweeps"]] == [True, False] and all(s["valid"] for s in result["steps"])
    monkeypatch.setattr(script.bench, "plot_analysis", lambda *a, **k: None)        # 图已经画过一次，后面不再画
    # 重写 setup.yaml（标记丢了，环境温度也改了），CSV 还是示例文件：结果仍然标为模型数据，并点出是哪些文件
    setup = yaml.safe_load((demo / "setup.yaml").read_text(encoding="utf-8"))
    setup.pop(script.TAG)
    (demo / "setup.yaml").write_text(yaml.safe_dump(dict(setup, ambient_C=23.0)), encoding="utf-8")
    script.main([str(demo)])
    out = capsys.readouterr().out
    result = json.loads((demo / "bench_results.json").read_text(encoding="utf-8"))
    assert result["synthetic_demo"] is True and "setup.yaml" not in result["synthetic_files"] and len(result["synthetic_files"]) == 10
    assert "不是测量结果" in out and "rt_calibration.csv" in out.splitlines()[0]
    # 去掉所有标记后就是普通数据目录；旧格式（iv_current_bias.csv 加 series_resistance）仍然能读
    plain = tmp_path / "plain"
    plain.mkdir()
    strip = lambda name: "\n".join((demo / name).read_text(encoding="utf-8").splitlines()[1:]) + "\n"
    for name in ("rt_calibration.csv", "iv_voltage_bias.csv", "step_14V.csv"):
        (plain / name).write_text(strip(name), encoding="utf-8")
    (plain / "iv_current_bias.csv").write_text(strip("iv_series_270ohm.csv"), encoding="utf-8")
    (plain / "setup.yaml").write_text(yaml.safe_dump({"ambient_C": 25.0, "sense_resistance": 10.0, "R_max": 1e5, "series_resistance": 270.0,
                                                      "steps": {"step_14V.csv": 14.0}}), encoding="utf-8")
    script.main([str(plain)])
    out = capsys.readouterr().out
    result = json.loads((plain / "bench_results.json").read_text(encoding="utf-8"))
    assert result["synthetic_demo"] is False and result["synthetic_files"] == [] and "不是测量结果" not in out
    assert result["series_sweeps"][0]["jump"] is True and result["series_sweeps"][0]["jump_basis"] == "iv_prediction"


def test_script_demo_refuses_real_data_and_reports_no_deleted_files(script, tmp_path, capsys, monkeypatch):
    """示例不写进放着没有标记的数据文件的目录；不保留文件时，输出里不出现已经删掉的文件的路径。"""
    monkeypatch.setattr(script.bench, "plot_analysis", lambda *a, **k: None)
    mine = "T_C,R_ohm\n25,61.2\n30,61.0\n"
    (tmp_path / "rt_calibration.csv").write_text(mine, encoding="utf-8")
    with pytest.raises(SystemExit) as stop:
        script.main(["--demo", "--keep", str(tmp_path)])
    assert "rt_calibration.csv" in str(stop.value) and "SYNTHETIC" in str(stop.value)
    assert (tmp_path / "rt_calibration.csv").read_text(encoding="utf-8") == mine and len(list(tmp_path.iterdir())) == 1
    demo = tmp_path / "demo"
    demo.mkdir()
    assert script.write_demo(demo) == script.write_demo(demo) == 30.0               # 全是示例文件的目录可以重写
    (demo / "setup.yaml").write_text("ambient_C: 23.0\nsense_resistance: 10.0\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        script.write_demo(demo)                                                    # 自己写的 setup.yaml 也算数据文件
    capsys.readouterr()
    script.main(["--demo"])
    out = capsys.readouterr().out
    assert "不是测量结果" in out and "--keep" in out
    assert "bench_analysis.png" not in out and "bench_results.json" not in out and "输出：" not in out


def test_script_options_and_output_folder_guard(script, tmp_path, capsys, monkeypatch):
    """脚本一级：setup.yaml 里的 supply_limit、candidate_resistors、R_max 和台阶文件的第三列都起作用；
    示例不写进放着实测结果的目录。"""
    monkeypatch.setattr(script.bench, "plot_analysis", lambda *a, **k: None)
    demo = tmp_path / "demo"
    script.main(["--demo", "--keep", str(demo)])
    base = json.loads((demo / "bench_results.json").read_text(encoding="utf-8"))
    setup = yaml.safe_load((demo / "setup.yaml").read_text(encoding="utf-8"))

    def rerun(**change):
        (demo / "setup.yaml").write_text(yaml.safe_dump({**setup, **change}), encoding="utf-8")
        script.main([str(demo)])
        return json.loads((demo / "bench_results.json").read_text(encoding="utf-8"))

    roles = lambda res: {r["R"]: r["role"] for r in res["resistor_table"]}
    assert roles(base)[270.0] == "jump" and base["supply_limit_V"] == 30.0
    low = rerun(supply_limit=24.0)
    assert low["supply_limit_V"] == 24.0 and roles(low)[270.0] == "" and "没有适合演示跳变的" in capsys.readouterr().out
    assert sorted(roles(rerun(candidate_resistors=[75.0, 250.0]))) == [75.0, 250.0]
    assert rerun(R_max=1.0e3)["a_per_K"] != base["a_per_K"]                           # R_max 进了 R(T) 的拟合
    # 台阶文件加第三列（电源电压）：读进来并交给拟合
    seen = []
    real_fit = script.bench.fit_step
    monkeypatch.setattr(script.bench, "fit_step", lambda t, y, V=None: (seen.append(V is not None), real_fit(t, y, V))[1])
    rerun()
    assert seen == [False, False, False]
    rows = (demo / "step_14V.csv").read_text(encoding="utf-8").splitlines()
    (demo / "step_14V.csv").write_text("\n".join([rows[0], rows[1] + ",V_supply", *(r + (",14.0" if float(r.split(",")[0]) < 10 else ",14.42")
                                                                                   for r in rows[2:])]) + "\n", encoding="utf-8")
    seen.clear()
    rerun()
    assert sorted(seen) == [False, False, True]
    capsys.readouterr()
    # 放着实测分析结果（synthetic_demo 为 false 的 bench_results.json）的目录：拒绝写入示例，原文件不动
    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "bench_results.json").write_text('{"synthetic_demo": false, "tau_s": 31.0}', encoding="utf-8")
    (mine / "notes.txt").write_text("measured 2026-11-20", encoding="utf-8")
    with pytest.raises(SystemExit) as stop:
        script.main(["--demo", "--keep", str(mine)])
    assert "bench_results.json" in str(stop.value) and "notes.txt" in str(stop.value)
    assert json.loads((mine / "bench_results.json").read_text(encoding="utf-8"))["tau_s"] == 31.0 and len(list(mine.iterdir())) == 2

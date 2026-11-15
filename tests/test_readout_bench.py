"""WP2（M5）：PTC 热敏电阻模型和台架数据分析流程（用模型生成的数据检验）。"""
import numpy as np
import pytest

from boson.readout import bench
from boson.readout.lumped import PTCThermistor

T_AMB, R_SENSE, R_SERIES = 298.15, 10.0, 270.0


@pytest.fixture(scope="module")
def ptc():
    return PTCThermistor(R25=50.0, T_ref=353.15, a=0.15, G=8e-3, C=0.24, R_max=1e5)


def test_ptc_law(ptc):
    assert np.isclose(ptc.R(ptc.T_ref), 2 * ptc.R25, rtol=2e-3, atol=0)              # 参考温度处电阻是最小值的 2 倍
    T = np.array([340.0, 355.0, 370.0])
    assert np.allclose(ptc.temperature(ptc.R(T)), T, atol=0)
    h = 1e-4
    assert np.allclose(ptc.dR_dT(T), (ptc.R(T + h) - ptc.R(T - h)) / (2 * h), rtol=1e-6, atol=0)


def test_voltage_bias_single_state_current_bias_bistable(ptc):
    """电压偏置：任何电源电压下只有一个稳态；串大电阻：有一段电压范围出现两个稳定态。"""
    for V in (5.0, 12.0, 25.0):
        assert len(ptc.steady_states(T_AMB, V, R_SENSE)) == 1
    n_stable = [sum(s[2] for s in ptc.steady_states(T_AMB, V, R_SERIES)) for V in (15.0, 24.5, 29.0)]
    assert n_stable[0] == 1 and n_stable[1] == 2 and n_stable[2] == 1
    # 负载线判据：串联电阻小于负阻段 |dV/dI| 的最小值（这组参数 160 Ω）就不跳变
    assert bench.load_line_jump(ptc, T_AMB, 150.0) is None
    jump = bench.load_line_jump(ptc, T_AMB, R_SERIES)
    assert np.isclose(jump["V_supply"], 25.5, atol=0.1)
    T, I = jump["T"], jump["I"]
    L = ptc.loop_gain(T, I)
    assert np.isclose(ptc.R(T) * (L + 1) / (L - 1), R_SERIES, rtol=0.01, atol=0)   # 相切：|dV/dI| = R_series


def test_step_time_constant_matches_tes_formula(ptc):
    """小台阶的指数拟合 = τ·(1 + r)/(1 + r + (1 − r)·ℒ)。"""
    T0, I0 = bench.stable_state(ptc, T_AMB, 14.0, R_SENSE)
    t, _, I = ptc.simulate(T0, 4 * ptc.tau, T_AMB, 14.0 * 1.002, R_SENSE, n=400)
    tau_fit, _, _ = bench.fit_step(t, I)
    assert ptc.loop_gain(T0, I0) > 5
    assert np.isclose(tau_fit, ptc.tau_eff(T0, I0, R_SENSE), rtol=0.02, atol=0)


def test_pipeline_recovers_parameters(ptc):
    data = bench.synthetic_dataset(ptc, T_AMB, R_SENSE, R_SERIES, np.random.default_rng(1))
    fit, res = bench.analyze(data, T_AMB, R_SENSE, R_max=ptc.R_max, R_series=R_SERIES)
    assert np.isclose(res["R25"], ptc.R25, rtol=0.02, atol=0) and abs(res["T_ref"] - ptc.T_ref) < 0.5
    assert np.isclose(res["a"], ptc.a, rtol=0.03, atol=0) and np.isclose(res["G"], ptc.G, rtol=0.03, atol=0)
    assert np.isclose(res["tau"], ptc.tau, rtol=0.12, atol=0)                       # 3% 的台阶不算无穷小，时间常数偏小几个百分点
    cb = res["current_bias"]
    assert np.isclose(cb["I_max"], cb["I_peak_voltage_bias"], rtol=0.05, atol=0)    # 跳变前的最大电流 ≈ 电压偏置 I–V 的电流峰
    lo, hi = cb["jump_between_V"]
    for key in ("predicted_jump_V", "predicted_jump_V_model"):                      # 由实测 I–V、由拟合的模型
        assert lo - 1.0 <= cb[key] <= hi + 1.0                                      # 预测的跳变电压落在实测的那一步附近
    assert np.isclose(res["exponent"], 1.0, atol=0.03)                              # 生成数据用的是恒定的耗散常数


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
    ok = np.abs(iv["loop_gain_iv"][sel] - 1) > 0.5                                  # 避开 ℒ = 1 附近 Z 发散的点
    assert np.allclose(iv["loop_gain_iv"][sel][ok], iv["loop_gain_model"][sel][ok], rtol=0.02, atol=0)
    assert bench.jump_from_iv(V, I, 30.0) is None and bench.jump_from_iv(V, I, 2000.0) is not None

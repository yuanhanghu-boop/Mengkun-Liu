"""WP2：集总电–热模型。"""
import numpy as np
import pytest

from boson.readout.lumped import LumpedBridge


@pytest.fixture
def bridge():
    return LumpedBridge(R_n=0.8, tc=8.452, width=0.01, beta_I=503e-6, G=2e-7, C=2e-7 * 2.75e-9)


def test_operating_point_satisfies_both_equations(bridge):
    T_bath = 8.30
    for frac in (0.1, 0.5, 0.9):
        T, I = bridge.operating_point(T_bath, frac)
        assert np.isclose(bridge.R(T, I), frac * bridge.R_n, rtol=1e-10, atol=0)
        assert np.isclose(I**2 * bridge.R(T, I), bridge.G * (T - T_bath), rtol=1e-10, atol=0)
    assert bridge.operating_point(8.6, 0.5) is None                # 浴温高于转变：无法靠自热维持


def test_tau_eff_matches_numerical_derivative(bridge):
    """τ_eff 公式 = −C/(d(净加热功率)/dT)，对恒流和电压偏置都成立。"""
    T, I = bridge.operating_point(8.33, 0.4)
    for R_L in (2000.0, 0.02):
        V_s = I * (R_L + bridge.R(T, I))
        d = 1e-7
        slope = (bridge.heat_balance(T + d, 8.33, V_s, R_L) - bridge.heat_balance(T - d, 8.33, V_s, R_L)) / (2 * d)
        assert np.isclose(bridge.tau_eff(T, I, R_L), -bridge.C / slope, rtol=1e-4, atol=0)


def test_bias_limits(bridge):
    """R_L → ∞：τ/(1 − ℒ)；R_L → 0：τ·(1 + β)/(1 + β + ℒ)。"""
    T, I = bridge.operating_point(8.33, 0.5)
    L, b = bridge.loop_gain(T, I), bridge.beta(T, I)
    assert np.isclose(bridge.tau_eff(T, I, 1e9), bridge.tau / (1 - L), rtol=1e-6, atol=0)
    assert np.isclose(bridge.tau_eff(T, I, 0.0), bridge.tau * (1 + b) / (1 + b + L), rtol=1e-12, atol=0)
    assert np.isclose(L, I**2 * bridge.R(T, I) * bridge.alpha(T, I) / (bridge.G * T), rtol=1e-12, atol=0)


def test_current_bias_runaway_voltage_bias_stable(bridge):
    """低温端：恒流偏置下中点工作点不稳定并出现双稳；电压偏置下稳定。"""
    T_bath = 8.00
    T, I = bridge.operating_point(T_bath, 0.5)
    assert bridge.loop_gain(T, I) > 1
    assert bridge.tau_eff(T, I, 2000.0) < 0 < bridge.tau_eff(T, I, 0.02)
    states = bridge.steady_states(T_bath, I * (2000.0 + bridge.R(T, I)), 2000.0)
    assert sum(s[2] for s in states) == 2 and len(states) == 3      # 两个稳定态夹一个不稳定态
    states = bridge.steady_states(T_bath, I * (0.02 + bridge.R(T, I)), 0.02)
    assert len(states) == 1 and states[0][2] and np.isclose(states[0][0], T, atol=1e-6)


def test_simulation_relaxes_with_tau_eff(bridge):
    """电压偏置下的小扰动按 τ_eff 指数衰减。"""
    T_bath, R_L = 8.33, 0.02
    T, I = bridge.operating_point(T_bath, 0.4)
    V_s = I * (R_L + bridge.R(T, I))
    te = bridge.tau_eff(T, I, R_L)
    t, Ts, _ = bridge.simulate(T + 1e-5, 3 * te, T_bath, V_s, R_L)
    k = np.argmin(np.abs(t - te))
    assert np.isclose((Ts[k] - T) / 1e-5, np.exp(-t[k] / te), rtol=0.03, atol=0)


def test_ideal_voltage_bias_and_step_response(bridge):
    """R_L = 0 也能解；功率台阶之后的终态等于新的稳态。"""
    T_bath = 8.33
    T, I = bridge.operating_point(T_bath, 0.4)
    V = I * bridge.R(T, I)
    assert np.isclose(bridge.current(T, V, 0.0), I, rtol=1e-9, atol=0)
    P, t_step = 1e-12, 5 * bridge.tau
    step = lambda t: P if t > t_step else 0.0
    t, Ts, Is = bridge.simulate(T, 60 * bridge.tau, T_bath, V, 0.0, step, t_breaks=[t_step])
    (T_new, I_new, stable), = bridge.steady_states(T_bath, V, 0.0, P_opt=P)
    assert stable and np.isclose(Ts[-1], T_new, atol=1e-9) and np.isclose(Is[-1], I_new, rtol=1e-6, atol=0)
    assert np.all(np.diff(t) > 0) and np.allclose(Ts[t <= t_step], T, atol=1e-12)


def test_ringing_inductance_matches_eigenvalues():
    """ringing_inductance 给出的区间端点，正是线性化矩阵的特征值由实变复的地方；稳定上限落在区间内。"""
    from boson.readout.lumped import LumpedBridge
    lump = LumpedBridge(R_n=0.8265, tc=8.452, width=0.01, beta_I=503e-6, G=1.395e-7, C=1.713e-16)
    T, I = lump.operating_point(8.15, 0.5)
    R, b, lg, R_L = lump.R(T, I), lump.beta(T, I), lump.loop_gain(T, I), 0.5
    dRdT = lump.dR_dT(T, I)

    def eig(L):
        A = np.array([[-(R_L + R * (1 + b)) / L, -I * dRdT / L], [I * R * (2 + b) / lump.C, -(1 - lg) / lump.tau]])
        return np.linalg.eigvals(A)

    lo, hi = lump.ringing_inductance(T, I, R_L)
    L_max = lump.max_inductance(T, I, R_L)
    assert lo < L_max < hi
    assert np.all(np.isreal(eig(0.98 * lo))) and np.all(eig(0.98 * lo).real < 0)        # 单调衰减
    assert np.iscomplex(eig(1.02 * lo)).all() and np.all(eig(1.02 * lo).real < 0)        # 衰减振荡
    assert np.all(eig(1.02 * L_max).real > 0) and np.all(eig(0.98 * L_max).real < 0)     # 稳定上限

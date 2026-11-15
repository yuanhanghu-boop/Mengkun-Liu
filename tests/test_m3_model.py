"""M3：谐波解调、临界电流平移、回路增益。"""
import numpy as np
from scipy.special import ive

from boson.coupling import loop_gain, solve
from boson.critical import bias_shift, biased
from boson.demod import demodulate, harmonics, power_waveform
from boson.electrical import LogisticLaw, current_pattern, solve_potential, sheet_conductance
from boson.geometry import bowtie_geometry, strip_geometry

BETA_J = 3.9e10


def test_harmonics_match_bessel():
    """指数耦合的线性响应：X_n = 2·P0·e^(−A/λ)·I_n(A/λ)。"""
    p0, A, lam = 1e-9, 50e-9, 20e-9
    theta, P = power_waveform(p0, A, lam)
    assert np.allclose(harmonics(theta, P, (1, 2, 3)), 2 * p0 * ive([1, 2, 3], A / lam), rtol=1e-10, atol=0)


def test_demodulate_linear_and_saturating():
    """线性响应时各次谐波同号；响应饱和（凹）时二次谐波变号。"""
    p0, A, lam = 1.0, 50e-9, 20e-9
    P = np.linspace(0, 1, 201)
    x1, x2 = demodulate(P, 3.0 * P, p0, A, lam)
    assert np.allclose([x1, x2], 6.0 * ive([1, 2], A / lam), rtol=1e-4, atol=0)
    y1, y2 = demodulate(P, np.minimum(P, 0.02), p0, A, lam)
    assert y1 > 0 and y2 < 0


def test_current_pattern(film):
    g = bowtie_geometry(25e-9, 0.8e-6, 0.25e-6, 1.0e-6, 0.6, 8.5, 8.5)
    k = current_pattern(g)
    assert np.allclose(g.to_grid(k)[g.mask[:, g.nx // 2], g.nx // 2], 1 / 0.25e-6, rtol=5e-3, atol=0)   # 桥中部：1/桥宽
    assert np.allclose(k[g.region == 1], 1 / 0.25e-6, rtol=0.05, atol=0)                                  # 桥端有电流集中
    assert k[g.region == 0].max() < 1.3 / 0.25e-6


def test_critical_current_shift(film):
    """均匀条带：恒流 I 下转变中点出现在 Tc − I/(β_j·d·W)。"""
    W, tc, w = 0.5e-6, 8.5, 0.01
    g = strip_geometry(25e-9, 2e-6, W, tc)
    law, k = LogisticLaw(tc, w), current_pattern(g)
    I = 100e-6
    shift = I / (BETA_J * film.thickness * W)
    assert np.allclose(bias_shift(k, I, film, BETA_J), shift, rtol=1e-6, atol=0)
    gb = biased(g, law, k, I, film, BETA_J)
    s, _ = sheet_conductance(np.full(g.n, tc - shift), gb.rt, film)
    _, V, _ = solve_potential(gb, s, current=I)
    rn = film.rho_n / film.thickness * 2e-6 / W
    assert np.isclose(V / I, rn * (film.rho_floor + (1 - film.rho_floor) * 0.5), rtol=1e-6, atol=0)


def test_loop_gain_matches_lumped(film):
    """均匀条带是集总模型：L = I²·(dR/dT)/G，G = h_sub × 面积。"""
    L_, W, tc, w = 2e-6, 0.5e-6, 8.5, 0.05
    g = strip_geometry(25e-9, L_, W, tc)
    g.law = LogisticLaw(tc, w)
    I = 30e-6
    sol = solve(g, film, tc, "current", I)
    T = sol.T.mean()
    f, df = g.law(np.array([T]))
    dRdT = film.rho_n / film.thickness * L_ / W * (1 - film.rho_floor) * df[0]
    L, s_closed = loop_gain(sol, g, film)
    L_lumped = I**2 * dRdT / (film.h_sub * L_ * W)
    assert 0.02 < L_lumped < 0.9
    assert np.isclose(L, L_lumped, rtol=0.02, atol=0)
    assert np.isclose(s_closed, I * dRdT / (1 - L), rtol=0.02, atol=0)


def test_transition_aware_damping_gives_same_solution(film):
    """max_dF 只影响迭代路径，不影响收敛到的解。"""
    g = bowtie_geometry(50e-9, 0.8e-6, 0.25e-6, 1.0e-6, 0.6, 8.45, 8.45)
    g.law = LogisticLaw(8.45, 0.05)
    a = solve(g, film, 8.40, "current", 20e-6)
    b = solve(g, film, 8.40, "current", 20e-6, max_dT=1.0, max_dF=0.25)
    assert np.allclose(a.x, b.x, rtol=1e-8, atol=1e-12)

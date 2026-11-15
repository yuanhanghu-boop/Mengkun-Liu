import numpy as np

from boson.coupling import energy_audit, residual_jacobian, response_map, sensitivity, solve
from boson.electrical import sheet_conductance, solve_potential
from boson.thermal import solve_temperature, tip_source

T_BATH, I_BIAS, A_TIP = 7.79, 10e-6, 20e-9


def _center(geom):
    return geom.x[geom.nx // 2] - geom.h / 2, geom.y[geom.ny // 2] - geom.h / 2


def test_jacobian_matches_finite_difference(film, small_bridge):
    geom = small_bridge(50e-9)
    n = geom.n
    rng = np.random.default_rng(0)
    for mode, value in (("current", I_BIAS), ("voltage", 2e-5)):
        x = np.r_[1e-5 * rng.random(n), T_BATH + 0.05 * rng.standard_normal(n), 2e-5]
        Q = 1e-12 * rng.random(n)
        _, J, _, _ = residual_jacobian(x, geom, film, T_BATH, mode, value, Q)
        J = J.toarray()
        for k in rng.choice(2 * n + 1, 40, replace=False):
            step = 1e-6 * (1e-5 if k < n or k == 2 * n else 1.0)
            e = np.zeros(2 * n + 1)
            e[k] = step
            Fp = residual_jacobian(x + e, geom, film, T_BATH, mode, value, Q)[0]
            Fm = residual_jacobian(x - e, geom, film, T_BATH, mode, value, Q)[0]
            fd = (Fp - Fm) / (2 * step)
            assert np.allclose(J[:, k], fd, rtol=1e-4, atol=1e-6 * np.abs(J[:, k]).max())


def test_energy_conservation(film, small_bridge):
    geom = small_bridge()
    Q = tip_source(geom, *_center(geom), A_TIP, 1e-9)
    for q in (None, Q):
        sol = solve(geom, film, T_BATH, "current", I_BIAS, Q=q)
        audit = energy_audit(sol, geom, film, T_BATH, q)
        assert audit["err_elec"] < 1e-9
        assert audit["err_therm"] < 1e-9
        assert np.isclose(sol.I, I_BIAS, rtol=1e-9, atol=0)


def test_adjoint_matches_direct_solve(film, small_bridge):
    """伴随法线性响应 = 直接加针尖热源再解一次（小功率极限）。"""
    geom = small_bridge()
    base = solve(geom, film, T_BATH, "current", I_BIAS)
    resp = response_map(base, geom, film, A_TIP)
    P = 1e-13
    for j, i in ((geom.ny // 2, geom.nx // 2), (geom.ny // 2 + 6, geom.nx // 4)):
        Q = tip_source(geom, geom.x[i], geom.y[j], A_TIP, P)
        on = solve(geom, film, T_BATH, "current", I_BIAS, Q=Q, x0=base.x)
        assert np.isclose((on.signal - base.signal) / P, resp[j, i], rtol=1e-3, atol=0)


def test_zero_bias_no_signal_and_polarity(film, small_bridge):
    """零偏置时无信号；信号极性随偏置反转（论文观察）。"""
    geom = small_bridge()
    Q = tip_source(geom, *_center(geom), A_TIP, 1e-9)
    zero = solve(geom, film, T_BATH, "current", 0.0, Q=Q)
    assert zero.V == 0.0
    assert np.allclose(zero.T, solve_temperature(geom, film, T_BATH, Q), rtol=1e-12, atol=0)
    assert np.all(response_map(zero, geom, film, A_TIP) == 0.0)
    pos = response_map(solve(geom, film, T_BATH, "current", I_BIAS), geom, film, A_TIP)
    neg = response_map(solve(geom, film, T_BATH, "current", -I_BIAS), geom, film, A_TIP)
    assert pos.max() > 0 and np.allclose(neg, -pos, rtol=1e-8, atol=1e-12 * pos.max())


def test_mesh_convergence(film, small_bridge):
    """网格加密时，正常态电阻和桥中心响应的变化逐级减小，最细两级相差 < 2%。"""
    r_normal, s_center = [], []
    for h in (50e-9, 25e-9, 12.5e-9):
        geom = small_bridge(h)
        s, _ = sheet_conductance(np.full(geom.n, 9.5), geom.tc, film)
        _, V, I = solve_potential(geom, s, current=I_BIAS)
        r_normal.append(V / I)
        base = solve(geom, film, T_BATH, "current", I_BIAS)
        Q = tip_source(geom, *_center(geom), A_TIP, 1.0)
        # 针尖在桥正中（单元角点上）：信号 = Σ 单元灵敏度 × 单元吸收功率
        s_center.append(float(sensitivity(base, geom, film) @ Q))
    for q in (r_normal, s_center):
        d1, d2 = abs(q[1] - q[0]), abs(q[2] - q[1])
        assert d2 < d1
        assert d2 / abs(q[2]) < 0.02

import numpy as np

from boson.electrical import resistivity, sheet_conductance, solve_potential
from boson.geometry import strip_geometry


def test_strip_resistance_matches_analytic(film):
    """均匀条带：R = (ρ/d)·L/W。"""
    geom = strip_geometry(25e-9, 2e-6, 0.5e-6, film.tc_bulk)
    T = np.full(geom.n, 9.0)
    s, _ = sheet_conductance(T, geom.tc, film)
    _, V, I = solve_potential(geom, s, current=10e-6)
    rho, _ = resistivity(9.0, film.tc_bulk, film)
    assert np.isclose(V / I, rho / film.thickness * 2e-6 / 0.5e-6, rtol=1e-10, atol=0)


def test_conductance_derivative(film):
    """dσ_s/dT 与有限差分一致（覆盖转变边缘两侧）。"""
    T = np.linspace(8.2, 8.8, 13)
    eps = 1e-6
    _, ds = sheet_conductance(T, film.tc_bulk, film)
    sp_, _ = sheet_conductance(T + eps, film.tc_bulk, film)
    sm_, _ = sheet_conductance(T - eps, film.tc_bulk, film)
    assert np.allclose(ds, (sp_ - sm_) / (2 * eps), rtol=1e-5, atol=0)


def test_resistivity_limits(film):
    """远低于 Tc 时为下限 ε·ρ_n，远高于 Tc 时为 ρ_n。"""
    lo, _ = resistivity(film.tc_bulk - 2.0, film.tc_bulk, film)
    hi, _ = resistivity(film.tc_bulk + 2.0, film.tc_bulk, film)
    assert np.isclose(lo, film.rho_floor * film.rho_n, rtol=1e-6, atol=0)
    assert np.isclose(hi, film.rho_n, rtol=1e-6, atol=0)

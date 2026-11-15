import numpy as np

from boson.geometry import strip_geometry
from boson.thermal import healing_length, solve_temperature, tip_source


def test_line_source_matches_analytic(film):
    """一维线热源：T − T_b = P'·L/(2κd)·exp(−|x−x0|/L)，L 为热化长度。"""
    h, length, width = 25e-9, 8e-6, 4 * 25e-9
    geom = strip_geometry(h, length, width, film.tc_bulk)
    L = healing_length(film)
    i0, P = geom.nx // 2, 1e-9
    Q = np.zeros((geom.ny, geom.nx))
    Q[:, i0] = P / geom.ny                      # 一列单元 = 线热源，总功率 P
    theta = geom.to_grid(solve_temperature(geom, film, 0.0, Q[geom.mask]))[0]
    dx = np.abs(geom.x - geom.x[i0])
    exact = (P / width) * L / (2 * film.kappa * film.thickness) * np.exp(-dx / L)
    sel = dx <= 1e-6
    assert np.allclose(theta[sel], exact[sel], rtol=2e-3, atol=0)


def test_tip_source_conserves_power(film):
    geom = strip_geometry(25e-9, 1e-6, 1e-6, film.tc_bulk)
    Q = tip_source(geom, 0.5e-6, 0.5e-6, 20e-9, 1e-9)
    assert np.isclose(Q.sum(), 1e-9, rtol=1e-10, atol=0)


def test_healing_length_formula(film):
    assert np.isclose(healing_length(film) ** 2 * film.h_sub, film.kappa * film.thickness, atol=0)

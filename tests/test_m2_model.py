"""M2：数据驱动的 R(T) 转变律、领结形几何、校准和针尖扫描。"""
import numpy as np
import pytest

from boson.coupling import sensitivity, solve
from boson.electrical import solve_potential
from boson.geometry import bowtie_geometry
from boson.rt_fit import calibrate, evaluate, fit_logistic_sum
from boson.scan import nonlinear_scan
from boson.thermal import tip_source

FIT = {"R0_ohm": 55.8, "split_T": 8.1,
       "components": [[2.4, 7.2, 0.16], [6.0, 7.9, 0.145], [3.4, 8.25, 0.07], [21.6, 8.45, 0.03]]}
I_BIAS = 10e-6


@pytest.fixture
def bowtie(film):
    g = bowtie_geometry(50e-9, 1.2e-6, 0.2e-6, 2.0e-6, 0.6, 8.5, 7.8, window_half=1.6e-6)
    g.law, f, info = calibrate(g, FIT, film)
    return g, f, info


def test_fit_recovers_known_steps():
    T = np.linspace(6.7, 8.9, 700)
    R, _ = evaluate(FIT, T)
    fit = fit_logistic_sum(T, R, [7.4, 7.95, 8.2, 8.5], [0.3, 0.1, 0.1, 0.05])
    assert np.allclose(fit["components"], FIT["components"], rtol=1e-3, atol=0)
    assert fit["rms_ohm"] < 1e-6


def test_law_derivative_and_limits(bowtie):
    g, _, _ = bowtie
    T = np.linspace(6.0, 9.5, g.n)
    F, dF = g.law(T)
    eps = 1e-6
    assert np.allclose(dF, (g.law(T + eps)[0] - g.law(T - eps)[0]) / (2 * eps), rtol=1e-5, atol=1e-8)
    assert np.all(g.law(np.full(g.n, 3.0))[0] < 1e-6)
    assert np.allclose(g.law(np.full(g.n, 12.0))[0], 1.0, atol=1e-6)


def test_bowtie_geometry(bowtie):
    g, _, _ = bowtie
    assert np.array_equal(g.mask, g.mask[::-1]) and np.array_equal(g.mask, g.mask[:, ::-1])
    assert g.mask[:, g.nx // 2].sum() == 4                 # 桥宽 200 nm = 4 个单元
    assert set(np.unique(g.region)) == {0, 1, 2}


def test_calibration_matches_bridge_resistance(bowtie):
    """桥区正常、展宽段超导时，器件电阻等于拟合出的桥区台阶总阻值。"""
    g, film, info = bowtie
    s = np.where(g.region == 1, film.thickness / film.rho_n, 1e9)
    _, V, I = solve_potential(g, s, current=I_BIAS)
    assert np.isclose(V / I, info["R_bridge_ohm"], rtol=1e-4, atol=0)


def test_integrated_response_equals_uniform_heating(bowtie):
    """整个器件上的积分响应 = 均匀加热的响应 = I·(dR/dT)/h_sub，与 κ 无关。"""
    g, film, _ = bowtie
    T0, dT = 7.9, 0.005
    R = [(lambda b: b.V / b.I)(solve(g, film, t, "current", I_BIAS)) for t in (T0 - dT, T0 + dT)]
    lhs = sensitivity(solve(g, film, T0, "current", I_BIAS), g, film).sum() * g.h**2
    assert np.isclose(lhs, I_BIAS * (R[1] - R[0]) / (2 * dT) / film.h_sub, rtol=0.03, atol=0)


def test_nonlinear_scan_reduces_to_linear_response(bowtie):
    g, film, _ = bowtie
    base = solve(g, film, 7.9, "current", I_BIAS)
    xs, ys, P = np.array([0.1e-6, 1.0e-6]), np.array([0.025e-6]), 1e-13
    scan = nonlinear_scan(g, film, 7.9, "current", I_BIAS, 20e-9, P, xs, ys, base=base) / P
    G = sensitivity(base, g, film)
    x0, y0 = g.nx * g.h / 2, g.ny * g.h / 2
    lin = [G @ tip_source(g, x0 + dx, y0 + ys[0], 20e-9, 1.0) for dx in xs]
    assert np.allclose(scan[0], lin, rtol=1e-3, atol=0)

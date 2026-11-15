"""WP3：THz 信号链。"""
import numpy as np
import pytest
from scipy.constants import k as K_B

from boson.thz import feasibility as fz


def test_log_factor_limits():
    """U 很大时 Λ ≈ ln U + 常数；U → 0 时 Λ → 0。"""
    assert fz.current_log_factor(1e-3) < 1e-10
    assert np.isclose(fz.current_log_factor(1000.0) - fz.current_log_factor(100.0), np.log(10.0), rtol=0.01, atol=0)


def test_placeholder_eta_scaling():
    """η ∝ f⁴·FE²·R_s（其余参数固定）。"""
    args = dict(sheet_resistance=0.26, tip_radius=20e-9, numerical_aperture=0.4, cutoff=1e-6)
    e1 = fz.placeholder_eta(1e12, 100.0, **args)
    assert np.isclose(fz.placeholder_eta(2e12, 100.0, **args) / e1, 16.0, rtol=1e-12, atol=0)
    assert np.isclose(fz.placeholder_eta(1e12, 300.0, **args) / e1, 9.0, rtol=1e-12, atol=0)
    args["sheet_resistance"] = 0.52
    assert np.isclose(fz.placeholder_eta(1e12, 100.0, **args) / e1, 2.0, rtol=1e-12, atol=0)
    assert 0 < e1 < 1e-6


def test_surface_resistance_thin_and_thick():
    rho, d = 7e-8, 50e-9
    assert np.isclose(fz.film_surface_resistance(1e12, rho, d), rho / d, atol=0)          # 膜厚 < 趋肤深度
    f = 26.4e12
    delta = np.sqrt(2 * rho / (2 * np.pi * f * 4e-7 * np.pi))
    assert delta < d and np.isclose(fz.film_surface_resistance(f, rho, d), rho / delta, atol=0)


def test_resonant_enhancement():
    assert np.isclose(fz.resonant_enhancement(1.5e12, 1000.0, 3.0, 1.5e12, 3.0), 3000.0, atol=0)     # 谐振处：gain 倍
    assert 1000.0 < fz.resonant_enhancement(0.3e12, 1000.0, 3.0, 1.5e12, 3.0) < 1200.0          # 远离谐振：回到 base


def test_snr_and_required_power_are_consistent():
    kw = dict(eta=1e-9, absorption_ratio=1.0, responsivity=1e4, c1=0.4, e_n=4e-9, bandwidth=1.0)
    p = fz.required_power(target_snr=10.0, **kw)
    assert np.isclose(fz.snr(p, **kw), 10.0, rtol=1e-12, atol=0)


def test_noise_terms():
    total, parts = fz.noise_density(4e-9, 1.0, 8.3, 1.4e-7, 1e4)
    assert np.isclose(parts["johnson"], np.sqrt(4 * K_B * 8.3 * 1.0), atol=0)
    assert np.isclose(parts["thermal_fluctuation"], 1e4 * np.sqrt(4 * K_B * 8.3**2 * 1.4e-7), atol=0)
    assert np.isclose(total, np.sqrt(sum(v**2 for v in parts.values())), atol=0)


def test_tip_table_roundtrip(tmp_path):
    f = tmp_path / "tips.csv"
    f.write_text("# 注释\nfrequency_THz,tip_type,field_enhancement,absorbed_power_per_incident_W\n"
                 "2.0,a,10,1e-9\n1.0,a,5,1e-10\n1.0,b,7,2e-10\n", encoding="utf-8")
    t = fz.load_tip_table(f)
    assert set(t) == {"a", "b"} and np.allclose(t["a"][0], [1e12, 2e12], atol=0) and np.allclose(t["a"][2], [1e-10, 1e-9], atol=0)


def test_multiple_resonances_and_coverage_check():
    fe = fz.resonant_enhancement(np.array([1.5e12, 3.3e12, 2.3e12]), 300.0, 3.0, [1.5e12, 3.3e12], 3.0)
    assert np.allclose(fe[:2], 900.0, atol=0) and 300.0 < fe[2] < 900.0
    table = {"a": (np.array([1e12, 2e12]), np.array([1.0, 1.0]), np.array([1e-9, 1e-9]))}
    fz.check_coverage(table, np.array([1.2e12, 1.9e12]))
    with pytest.raises(ValueError):
        fz.check_coverage(table, np.array([0.5e12, 1.5e12]))


def test_johnson_factor():
    _, a = fz.noise_density(4e-9, 1.0, 8.3, 1.4e-7, 1e4)
    _, b = fz.noise_density(4e-9, 1.0, 8.3, 1.4e-7, 1e4, johnson_factor=17.0)
    assert np.isclose(b["johnson"] / a["johnson"], np.sqrt(17.0), atol=0)

"""WP3：Mattis–Bardeen 电导率。"""
import numpy as np
from scipy.constants import h, k
from scipy.special import ellipe, ellipk

from boson.thz.mattis_bardeen import _sigma, gap, gap_frequency, sigma_ratio, surface_resistance_ratio

TC = 8.5


def test_normal_state_limit():
    """Δ → 0 时 σ1/σ_n → 1，σ2 → 0（任意频率、温度）。"""
    for w in (0.3, 1.0, 5.0):
        s1, s2 = _sigma(w, 0.999, 1e-9)
        assert np.isclose(s1, 1.0, atol=2e-3) and abs(s2) < 1e-3


def test_zero_temperature_closed_form():
    """T = 0、ħω > 2Δ：σ1/σ_n = (1 + 2Δ/ħω)·E(k) − (4Δ/ħω)·K(k)，k = (ħω − 2Δ)/(ħω + 2Δ)；
    σ2/σ_n = ½·[(2Δ/ħω + 1)·E(k′) + (2Δ/ħω − 1)·K(k′)]，k′² = 1 − k²。"""
    d = 1.764
    for w in (2.2 * d, 3.0 * d, 6.0 * d):
        kk = (w - 2 * d) / (w + 2 * d)
        s1 = (1 + 2 * d / w) * ellipe(kk**2) - 4 * d / w * ellipk(kk**2)
        s2 = 0.5 * ((2 * d / w + 1) * ellipe(1 - kk**2) + (2 * d / w - 1) * ellipk(1 - kk**2))
        n1, n2 = _sigma(w, 0.0, d)
        assert np.isclose(n1, s1, rtol=2e-3, atol=0) and np.isclose(n2, s2, rtol=2e-3, atol=0)


def test_below_gap_at_zero_temperature():
    """T = 0、ħω < 2Δ：没有吸收；低频极限 σ2/σ_n → πΔ/ħω。"""
    d = 1.764
    s1, s2 = _sigma(0.05 * d, 0.0, d)
    assert s1 == 0.0 and np.isclose(s2, np.pi * d / (0.05 * d), rtol=5e-3, atol=0)


def test_gap_values():
    assert np.isclose(gap(0.0, TC), 1.765 * k * TC, rtol=1e-3, atol=0)
    assert gap(TC, TC) == 0.0
    assert np.isclose(gap(0.98 * TC, TC), 1.74 * 1.765 * k * TC * np.sqrt(0.02), rtol=0.03, atol=0)     # 近 Tc 极限
    assert np.isclose(gap_frequency(0.0, TC) / 1e12, 3.53 * k * TC / h / 1e12, rtol=1e-3, atol=0)       # ≈ 0.63 THz


def test_absorption_trends():
    """远高于能隙：吸收接近正常态；能隙以下、低温：吸收被强烈抑制。"""
    f = np.array([0.1e12, 3e12])
    cold = surface_resistance_ratio(f, 4.0, TC)
    warm = surface_resistance_ratio(f, 8.3, TC)
    assert cold[0] < 1e-2 and 0.8 < cold[1] < 1.2
    assert 0.3 < warm[0] < 1.5 and 0.9 < warm[1] < 1.1
    s1, s2 = sigma_ratio(f, 9.0, TC)
    assert np.all(s1 == 1.0) and np.all(s2 == 0.0)

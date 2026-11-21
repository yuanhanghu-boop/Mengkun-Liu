"""M9（数字化的 Fig. 2(a) 的定性检验）里不用模型的那些量的测试。全部用现造的数据，不需要论文的图。"""
import sys
from pathlib import Path

import numpy as np
import pytest

from boson.inverse import measured as ms

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.fixture(scope="module")
def m9():
    import run_m9
    return run_m9


def test_side_edges_recover_shift_and_widening(m9):
    """一条"方盒子"剖面：整体平移和两侧加宽都能分别量出来；一侧有本底时边缘取峰值与本底的中点。"""
    v = np.arange(-1.0e-6, 1.0e-6, 20e-9)
    e_lo, e_hi = -0.1e-6, 0.1e-6
    for shift, widen in ((0.0, 0.0), (60e-9, 0.0), (0.0, 40e-9), (-40e-9, 60e-9)):
        lo, hi = e_lo - widen + shift, e_hi + widen + shift
        prof = 10.0 * np.clip((np.minimum(v + 10e-9, hi) - np.maximum(v - 10e-9, lo)) / 20e-9, 0, 1)        # 像素对盒子的覆盖比例
        x_lo, x_hi, peak, b_lo, b_hi = m9.side_edges(prof, v, e_lo, e_hi)
        assert peak == pytest.approx(10.0) and b_lo == 0 and b_hi == 0
        assert 0.5 * (x_hi - x_lo) == pytest.approx(shift, abs=3e-9)
        assert 0.5 * (x_hi + x_lo) == pytest.approx(widen, abs=3e-9)
    # +v 一侧有 4 的本底：那一侧的边缘取 (10 + 4) / 2 = 7 处，位置不变（盒子的边是陡的）
    prof = np.where((v > e_lo) & (v < e_hi), 10.0, 0.0) + np.where(v >= e_hi, 4.0, 0.0)
    x_lo, x_hi, _, b_lo, b_hi = m9.side_edges(prof, v, e_lo, e_hi)
    assert b_hi == pytest.approx(4.0) and b_lo == 0
    assert abs(x_hi) < 20e-9 and abs(x_lo) < 20e-9
    assert all(np.isnan(x) for x in m9.side_edges(np.full(len(v), np.nan), v, e_lo, e_hi))


def test_find_dip_is_one_without_a_dip(m9):
    """深度比：直线和单调的剖面是 1；真有凹陷时是凹陷处与两肩连线之比。"""
    u = np.arange(-1.0e-6, 1.0e-6, 20e-9)
    line = 10.0 - 3e6 * u
    assert m9.find_dip(line, u, (-0.2e-6, 0.2e-6))[4] == pytest.approx(1.0, abs=1e-9)
    assert m9.find_dip(np.exp(-u / 0.5e-6), u, (-0.2e-6, 0.2e-6))[4] == pytest.approx(1.0, abs=1e-9)
    dip = 10.0 - 4.0 * np.exp(-(u - 0.05e-6) ** 2 / (2 * (60e-9) ** 2))
    pos, low, left, right, ratio = m9.find_dip(dip, u, (-0.2e-6, 0.2e-6))
    assert pos == pytest.approx(0.05e-6, abs=20e-9) and low == pytest.approx(6.0, abs=0.1)
    assert ratio == pytest.approx(0.6, abs=0.02)
    assert np.isnan(m9.find_dip(np.full(len(u), np.nan), u, (-0.2e-6, 0.2e-6))[4])


def test_censored_normal_fit(m9):
    """截在 0 处的正态分布：平均值在 0 上下（被截掉三成到七成）时都能还原出截断之前的平均值和标准差。"""
    rng = np.random.default_rng(0)
    for mu, sigma in ((1.0, 1.5), (0.0, 2.0), (-0.5, 0.8)):
        x = np.clip(rng.normal(mu, sigma, 20000), 0.0, None)
        m, s, zero = m9.censored_normal_fit(x)
        assert m == pytest.approx(mu, abs=0.06 * sigma) and s == pytest.approx(sigma, rel=0.04)
        assert zero == pytest.approx(np.mean(x < m9.CENSOR_AT))
        assert x.std() < 0.9 * sigma                                  # 直接算标准差会偏小：这就是要做这个拟合的原因
    assert np.isnan(m9.censored_normal_fit(np.zeros(100))[0])


def test_correlated_noise_and_the_m8_statistic(m9):
    """相邻像素相关的噪声：相关系数照给的来；M8 的"衬底起伏"那个量在白噪声下是 1，在相关噪声下约是 sqrt(6 / (6 − 8ρ₁ + 2ρ₂))。"""
    rng = np.random.default_rng(1)
    shape = (200, 300)
    z = m9.correlated_noise(shape, 0.6, 0.75, rng)
    assert z.std() == pytest.approx(1.0)
    everywhere = np.ones(shape, bool)
    r1x, r1y, r2x = m9.lag_correlation(z, everywhere, 1, 1), m9.lag_correlation(z, everywhere, 1, 0), m9.lag_correlation(z, everywhere, 2, 1)
    assert r1x == pytest.approx(0.6, abs=0.03) and r1y == pytest.approx(0.75, abs=0.03)
    mask = np.zeros(shape, bool)
    mask[95:105] = True
    margin = 6
    white = rng.standard_normal((3, *shape))
    assert m9.m8_quiet_excess(white, mask, everywhere, margin)[0] == pytest.approx(1.0, abs=0.03)
    stack = np.array([m9.correlated_noise(shape, 0.6, 0.75, rng) for _ in range(3)])
    assert m9.m8_quiet_excess(stack, mask, everywhere, margin)[0] == pytest.approx(np.sqrt(6 / (6 - 8 * r1x + 2 * r2x)), rel=0.1)
    assert m9.m8_quiet_excess(stack, mask, everywhere, margin)[0] > 1.3                                    # 超过 M8 的界限，而这里根本没有信号


def test_m8_statistic_matches_the_diagnostics(tmp_path, m9):
    """m8_quiet_excess 与 measured.diagnostics 给的 quiet_excess 是同一个数（在一组现造的扫描图上）。"""
    rng = np.random.default_rng(2)
    ny, nx, h = 40, 90, 25e-9
    device = {"design": {"bridge_width": 0.2e-6, "bridge_length": 0.6e-6, "taper_slope": 0.6, "taper_length": 2.0e-6}, "centre": [nx * h / 2, ny * h / 2], "angle": 0.0}
    U, V = ms.device_coordinates((ny, nx), (h, h), device["centre"], 0.0)
    mask = ms.film_mask((ny, nx), (h, h), device, device["centre"])
    temps = [8.0, 8.04, 8.08, 8.12]
    arrays = {f"s{k}.npy": 5.0 * mask * np.exp(-((U / 0.5e-6) ** 2)) * (1 + 0.2 * k) + m9.correlated_noise((ny, nx), 0.6, 0.7, rng) for k in range(len(temps))}
    setup = {"label": "SYNTHETIC", "pixel": [h, h], "fast_axis": "x", "unit": "nA", "scale": 1.0, "temperature": {"calibrated": True},
             "images": [{"temperature": T, "file": name} for T, name in zip(temps, arrays)], "device": device}
    ms.save_scan(tmp_path, setup, arrays)
    res = ms.analyze(ms.load_scan(tmp_path), healing=0.86e-6, cutoff=155e-9, keep=True)
    p = res["prepared"]
    ours, _ = m9.m8_quiet_excess(p.stack, p.mask, p.common, res["internal"]["margin"])
    assert ours == pytest.approx(res["diagnostics"]["quiet_excess"], rel=1e-9)
    assert ours > 1.3                                                                                      # 相关噪声本身就让这条报警响


def test_digitize_like_and_crossing_zone(m9):
    """照色标的做法：截在 0 和 50，量化到一个灰度级；无效像素是 NaN。两条剖面的交叉范围。"""
    signal = np.array([[-3.0, 0.04, 10.03, 80.0]])
    out = m9.digitize_like(signal, np.zeros_like(signal), np.array([[True, True, True, False]]))
    assert out[0, 0] == 0 and out[0, 1] == 0 and np.isnan(out[0, 3])
    assert out[0, 2] == pytest.approx(round(10.03 / m9.LEVEL) * m9.LEVEL)
    assert m9.digitize_like(np.array([[80.0]]), np.zeros((1, 1)), np.ones((1, 1), bool))[0, 0] == pytest.approx(50.0)
    u = np.arange(-2.0e-6, 2.0e-6, 20e-9)
    a, b = np.exp(-((u - 0.1e-6) / 1.0e-6) ** 2), np.full(len(u), 0.5)
    lo, hi = m9.crossing_zone(a, b, u, 0.1e-6)
    edge = 1.0e-6 * np.sqrt(np.log(2))
    assert lo == pytest.approx(0.1e-6 - edge, abs=40e-9) and hi == pytest.approx(0.1e-6 + edge, abs=40e-9)
    assert m9.crossing_zone(b, a, u, 0.1e-6) == (None, None)                                               # 中心处 a 不大于 b
    assert m9.crossing_zone(a + 1, b, u, 0.1e-6) == (None, None)                                           # 到头都没有交叉：两端都不给

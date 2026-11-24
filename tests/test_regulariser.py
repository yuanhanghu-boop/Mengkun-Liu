"""M11：正则化的权重 p = |j|^q 和压力分布。默认值（q = 2）的结果必须逐位不变。"""
import numpy as np
import pytest
from scipy.special import expit

from boson.coupling import sensitivity, solve
from boson.inverse import baselines as bl
from boson.inverse import measured as ms
from boson.inverse import synth
from boson.params import load_config
from boson.thermal import healing_length

TEMPS = tuple(np.round(np.arange(7.90, 8.501, 0.05), 3))


@pytest.fixture(scope="module")
def small():
    """缩短的器件（展宽段 0.6 μm），算得快。"""
    cfg = synth.SynthConfig(taper_length=0.6e-6, temperatures=TEMPS)
    film = synth.wp4_film(load_config())
    return cfg, film, cfg.geometry(), healing_length(film)


def test_default_weight_is_bit_identical_and_powers_interpolate(small):
    """q = 2 与不给参数逐位相同；q = 0 就是不加权；q = 1 是 |j|² 的平方根；q 越小，宽处压得越轻。"""
    cfg, _, g, L = small
    dec = bl.ThermalDeconvolver(g, L, cfg.tip_radius)
    same = bl.ThermalDeconvolver(g, L, cfg.tip_radius, prior_power=2.0)
    assert np.array_equal(dec.p, same.p) and np.array_equal(dec.p, bl.current_weight(g))
    S = g.to_grid(np.random.default_rng(0).random(g.n), fill=0.0)
    assert np.array_equal(dec.deconvolve(S, 100e-9), same.deconvolve(S, 100e-9))
    flat = bl.ThermalDeconvolver(g, L, cfg.tip_radius, prior="flat")
    zero = bl.ThermalDeconvolver(g, L, cfg.tip_radius, prior_power=0.0)
    assert np.array_equal(zero.p, np.ones(g.n)) and np.array_equal(zero.deconvolve(S, 100e-9), flat.deconvolve(S, 100e-9))
    one = bl.ThermalDeconvolver(g, L, cfg.tip_radius, prior_power=1.0)
    half = bl.ThermalDeconvolver(g, L, cfg.tip_radius, prior_power=0.5)
    assert np.allclose(one.p, np.sqrt(dec.p), rtol=1e-12, atol=0) and np.allclose(half.p, dec.p**0.25, rtol=1e-12, atol=0)
    x = np.abs(g.x - g.x.mean())
    wide = g.mask & (x[None, :] > 1.0e-6)
    size = [np.abs(d.deconvolve(S, 100e-9)[wide]).mean() for d in (dec, one, half, zero)]
    assert size[0] < size[1] < size[2] < size[3]


def test_stress_distribution_rescales_the_cell_sensitivity(small):
    """压力分布：β = 0 时与原来的正向模型相同；β > 0 时单元灵敏度乘 (|j|²)^(−β/2)，窄桥里不变，Tc 图不变。"""
    cfg, film, g0, L = small
    tc, _, _ = synth.random_tc(cfg, np.random.default_rng(2))
    g = cfg.geometry(tc)
    temps = cfg.temperatures[4:7]
    stack = synth.forward_stack(g, film, temps, cfg.bias_current, cfg.tip_radius)
    ones = synth.forward_stack(g, film, temps, cfg.bias_current, cfg.tip_radius, cell_factor=np.ones(g.n))
    assert np.allclose(ones, stack, rtol=0, atol=1e-9 * stack.max())
    assert np.array_equal(synth.stress_factor(g, 0.0), np.ones(g.n))
    f = synth.stress_factor(g, 0.8)
    p = bl.current_weight(g)
    x = np.abs(g.x - g.x.mean())
    in_bridge = (np.broadcast_to(x, g.mask.shape) < cfg.bridge_length / 2 - 0.1e-6)[g.mask]
    assert np.allclose(f[in_bridge], 1.0, rtol=0.01, atol=0) and f.min() >= 1.0 and np.allclose(f[p < 1], p[p < 1] ** -0.4, rtol=1e-12, atol=0)
    stressed = synth.forward_stack(g, film, temps, cfg.bias_current, cfg.tip_radius, cell_factor=f)
    dec = bl.ThermalDeconvolver(g, L, cfg.tip_radius)
    sol = solve(g, film, temps[1], "current", cfg.bias_current, max_dT=1.0, max_dF=0.25, max_iter=60)
    w = dec.M @ sensitivity(sol, g, film)                               # 原来的单元灵敏度
    expect = dec.K @ dec._factor(None).solve(f * w)
    assert np.allclose(stressed[1][g.mask], expect, rtol=1e-4, atol=1e-9 * stack.max())
    assert stressed.max() > stack.max() * 0.999 and np.all(stressed[:, g.mask] >= stack[:, g.mask] - 1e-6 * stack.max())
    b = [synth.stress_beta(s) for s in (5, 5, 6)]
    assert b[0] == b[1] != b[2] and all(0.0 <= v < 1.0 for v in b)
    a, s = synth.make_sample(3, cfg, film), synth.make_sample(3, cfg, film, stress=True)
    assert np.array_equal(a["tc"], s["tc"]) and np.array_equal(a["defect_mask"], s["defect_mask"]) and not np.allclose(a["stack"], s["stack"])


def test_measured_pipeline_takes_the_weight_as_an_explicit_setting(small, tmp_path):
    """读入真实数据的入口：默认和 prior_power = 2 的结果相同；换成别的值时反演用新权重，|j|² 的权重另存着（造仿真真值用）。"""
    cfg, film, g, L = small
    dec = bl.ThermalDeconvolver(g, L, cfg.tip_radius)
    X, Y = np.meshgrid(g.x - g.x.mean(), g.y - g.y.mean())
    tc = np.where(np.abs(X) < cfg.bridge_length / 2, 8.15, 8.35) - 0.1 * np.exp(-((X - 0.2e-6) ** 2 + Y**2) / (2 * (80e-9) ** 2))
    fr = expit((np.array(TEMPS)[:, None, None] - tc) / 0.02)
    p = np.zeros(g.mask.shape)
    p[g.mask] = dec.p
    w = p * fr * (1 - fr)
    K_full = ms.tip_operator_full(g, cfg.tip_radius)
    stack = np.stack([(K_full @ dec._factor(None).solve(w[k][g.mask])).reshape(g.mask.shape) for k in range(len(TEMPS))])
    ms.demo_scan(tmp_path, {"stack": stack, "tc": tc}, cfg, snr=30.0, binning=1, drift=0, drop=(), missing_rows=0, crop_half=None, seed=1)
    scan = ms.load_scan(tmp_path)
    base = ms.analyze(scan, healing=L, cutoff=85e-9, keep=True)
    again = ms.analyze(scan, healing=L, cutoff=85e-9, settings={"prior_power": 2.0})
    assert np.array_equal(base["tc"], again["tc"], equal_nan=True) and base["prior"] == again["prior"]
    assert base["settings"]["prior_power"] == 2.0
    assert np.array_equal(base["internal"]["prior_current"], base["internal"]["dec"].p)
    new = ms.analyze(scan, healing=L, cutoff=85e-9, keep=True, settings={"prior_power": 1.0})
    assert new["prior"].endswith("|j|^1") and new["settings"]["prior_power"] == 1.0
    assert np.array_equal(new["internal"]["prior_current"], base["internal"]["prior_current"])
    assert np.allclose(new["internal"]["dec"].p, np.sqrt(base["internal"]["dec"].p), rtol=1e-12, atol=0)
    assert not np.array_equal(new["tc"], base["tc"], equal_nan=True)

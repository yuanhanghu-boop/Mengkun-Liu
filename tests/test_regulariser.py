"""M11：正则化的权重 p = |j|^q 和压力分布。默认值（q = 2）的结果必须逐位不变。"""
import numpy as np
import pytest
from scipy.special import expit

from boson.coupling import response_map, sensitivity, solve
from boson.electrical import current_pattern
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
    j2 = g.to_grid(current_pattern(g) ** 2)                            # 改动前（提交 3884d4e）写在构造函数里的算法，照抄在这里
    width = g.mask.sum(axis=0)
    old = (j2 / np.nanmedian(j2[:, width == width.min()]))[g.mask]
    assert np.array_equal(dec.p, old)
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
    sol1 = solve(g, film, temps[1], "current", cfg.bias_current, max_dT=1.0, max_dF=0.25, max_iter=60)
    assert np.allclose(stack[1], response_map(sol1, g, film, cfg.tip_radius), rtol=1e-4, atol=0)       # 默认的路径仍是 WP1 的 response_map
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


def _summary(worse_core, worse_roi, regret, long, stress_error, stress_diff):
    """run_m11.decide 要读的那几个量，三个信噪比取同样的值。"""
    one = {"minus_q2_mK": {"bridge_core": [0.0, 0.0, worse_core], "roi": [0.0, 0.0, worse_roi]},
           "rule_minus_truth_picked_mK": {"roi": [regret, 0.0, 0.0], "bridge_core": [regret, 0.0, 0.0]}, "long_or_fallback_fraction": long}
    stress = {"tc_rmse_mK": {"taper_in": [stress_error, 1.0]}, "minus_q2_mK": {"taper_in": stress_diff}}
    return {"sel_orig": {s: one for s in ("10", "30", "100")}, "sel_stress": {"30": stress}}


def test_selection_rule_follows_the_three_written_steps():
    """M11 的三步：不够格的不选；够格的里取压力分布上误差最小的；它与 |j|² 的差的区间没有整个在 0 以下就保留 |j|²。"""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_m11

    base = _summary(0.0, 0.0, 0.5, 0.0, 23.0, [0.0, 0.0, 0.0])
    good = _summary(0.5, 1.0, 0.5, 0.05, 20.0, [-3.0, -4.0, -2.0])
    better = _summary(0.5, 1.0, 0.5, 0.05, 19.0, [-4.0, -5.0, -3.0])
    unclear = _summary(0.5, 1.0, 0.5, 0.05, 22.0, [-1.0, -2.5, 0.5])
    bads = (_summary(1.2, 1.0, 0.5, 0.0, 10.0, [-9.0, -9.5, -8.0]), _summary(0.5, 2.5, 0.5, 0.0, 10.0, [-9.0, -9.5, -8.0]),
            _summary(0.5, 1.0, 3.5, 0.0, 10.0, [-9.0, -9.5, -8.0]), _summary(0.5, 1.0, 0.5, 0.16, 10.0, [-9.0, -9.5, -8.0]))
    for bad in bads:
        d = run_m11.decide({"2": base, "1": bad, "0.5": bad, "0": bad})
        assert d["chosen"] == 2.0 and d["best_admissible"] is None and not d["admissible"]["1"]["passed"]
    d = run_m11.decide({"2": base, "1": good, "0.5": better, "0": unclear})
    assert d["chosen"] == 0.5 and d["best_admissible"] == 0.5 and all(d["admissible"][q]["passed"] for q in ("1", "0.5", "0"))
    assert run_m11.decide({"2": base, "1": unclear, "0.5": unclear, "0": unclear})["chosen"] == 2.0       # 区间含 0
    odd = _summary(0.5, 1.0, 0.5, 0.05, 22.0, [-0.5, 0.2, 0.9])                                             # 点估计为负但整个区间在 0 以上
    assert run_m11.decide({"2": base, "1": odd, "0.5": odd, "0": odd})["chosen"] == 2.0
    # 误差最小的那个与 |j|² 分不清、排第二的分得清：按规程保留 |j|²，不退而取第二个
    first = _summary(0.5, 1.0, 0.5, 0.05, 19.0, [-1.0, -2.5, 0.5])
    d = run_m11.decide({"2": base, "1": first, "0.5": good, "0": bad})
    assert d["best_admissible"] == 1.0 and d["chosen"] == 2.0

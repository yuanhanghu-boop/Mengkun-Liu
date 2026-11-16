"""WP4（M6）：合成数据、两条不需要训练的基线、评估指标和 U-Net 的最小测试。"""
import dataclasses

import numpy as np
import pytest
from scipy.special import expit

from boson.coupling import sensitivity, solve
from boson.inverse import baselines as bl
from boson.inverse import metrics as mt
from boson.inverse import synth
from boson.params import load_config
from boson.thermal import healing_length

TEMPS = tuple(np.round(np.arange(7.90, 8.501, 0.05), 3))


@pytest.fixture(scope="module")
def small():
    """缩短的器件（展宽段 0.6 μm，96 × 24 像素），算得快。"""
    cfg = synth.SynthConfig(taper_length=0.6e-6, temperatures=TEMPS)
    return cfg, synth.wp4_film(load_config())


def test_random_tc_is_reproducible_and_labelled(small):
    cfg, _ = small
    a, b = synth.random_tc(cfg, np.random.default_rng(5)), synth.random_tc(cfg, np.random.default_rng(5))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]
    one = dataclasses.replace(cfg, n_defects=(1, 1), field_rms=(0.0, 0.0), bridge_offset=(0.0, 0.0), defect_bridge_prob=1.0)
    tc, mask, defects = synth.random_tc(one, np.random.default_rng(1))
    (x, y, depth, sig), g = defects[0], one.geometry()
    assert abs(x) < one.bridge_length / 2 and 0.15 <= depth <= 0.40 and 50e-9 <= sig <= 120e-9
    j, i = np.unravel_index(np.argmin(np.where(g.mask, tc, np.inf)), tc.shape)       # Tc 最低处就是缺陷中心
    assert np.isclose(tc.max() - tc[j, i], depth, rtol=0.02, atol=0) and mask[j, i]
    drop = tc.max() - tc                                                              # 标注 = 降低量超过一半的薄膜像素
    assert np.array_equal(mask, g.mask & (drop > 0.5 * depth * (1 - 1e-9)))


def test_forward_model_is_tip_kernel_times_thermal_blur(small):
    """响应图 = 针尖核 × 热扩散 × 单元灵敏度：K·G 等于 response_map，M̃·G 处处非负，反卷积再模糊回到原图。"""
    cfg, film = small
    tc, _, _ = synth.random_tc(cfg, np.random.default_rng(2))
    g = cfg.geometry(tc)
    dec = bl.ThermalDeconvolver(g, healing_length(film), cfg.tip_radius)
    stack = synth.forward_stack(g, film, cfg.temperatures[4:7], cfg.bias_current, cfg.tip_radius)
    sol = solve(g, film, cfg.temperatures[5], "current", cfg.bias_current, max_dT=1.0, max_dF=0.25, max_iter=60)
    G = sensitivity(sol, g, film)
    assert np.allclose(dec.K @ G, stack[1][g.mask], rtol=1e-4, atol=0)       # 两次牛顿迭代的初值不同，解差在 1e-6 量级
    w = dec.M @ G
    assert w.min() > -1e-6 * w.max()                              # 单元灵敏度（正比于 |j|²·dρ/dT）不为负
    back = dec.blur(dec.deconvolve(stack, 1e-12))
    assert np.allclose(back[:, g.mask], stack[:, g.mask], rtol=0, atol=1e-6 * stack.max())


def test_peak_temperature_interpolates_between_grid_points():
    """每个像素的信号是以 Tc 为中心的 logistic 导数：抛物线插值把峰位定到温度步长的十分之一以内。"""
    temps = np.arange(8.0, 8.401, 0.04)
    tc = np.linspace(8.10, 8.30, 50).reshape(5, 10)
    f = expit((temps[:, None, None] - tc) / 0.02)
    stack = f * (1 - f)
    mask = np.ones(tc.shape, bool)
    est = bl.peak_temperature(stack, temps, mask)
    assert np.abs(est - tc).max() < 0.004
    weak = stack.copy()
    weak[:, 0, 0] *= 0.01                                         # 信号太弱的像素不给估计
    assert np.isnan(bl.peak_temperature(weak, temps, mask)[0, 0]) and np.isnan(bl.peak_temperature(stack, temps, ~mask)).all()
    assert np.isfinite(bl.fill_missing(bl.peak_temperature(weak, temps, mask), mask)).all()


def test_deconvolution_sharpens_a_tc_step(small):
    """沿桥的 Tc 台阶：论文做法得到的台阶被热扩散抹宽，反卷积（无噪声）把它收窄到一半以下。"""
    cfg, film = small
    g0 = cfg.geometry()
    x = g0.x - g0.x.mean()
    tc = np.broadcast_to(np.where(x < 0, 8.10, 8.25), g0.mask.shape).copy()
    g = cfg.geometry(tc)
    stack = synth.forward_stack(g, film, cfg.temperatures, cfg.bias_current, cfg.tip_radius)
    row = g.ny // 2
    width = lambda est: np.ptp(x[(est[row] > 8.10 + 0.1 * 0.15) & (est[row] < 8.10 + 0.9 * 0.15)]) if np.any(
        (est[row] > 8.115) & (est[row] < 8.235)) else 0.0
    paper = bl.fill_missing(bl.paper_method(stack, cfg.temperatures, g.mask), g.mask)
    dec = bl.ThermalDeconvolver(g, healing_length(film), cfg.tip_radius)
    sharp = bl.fill_missing(bl.deconvolution_method(stack, cfg.temperatures, dec, 1e-8), g.mask)
    centre = np.abs(x) < 0.5e-6
    err = lambda est: np.sqrt(np.mean((est[row] - tc[row])[centre] ** 2))
    assert err(sharp) < 0.5 * err(paper) and err(sharp) < 0.02
    assert width(sharp) <= 0.5 * width(paper)


def test_noise_definition(small):
    cfg, _ = small
    stack = np.zeros((3, 24, 96), np.float32)
    stack[1, 10, 40] = 2.0
    noisy, sigma = synth.add_noise(stack, 20.0, np.random.default_rng(0), line_fraction=0.5)
    assert np.isclose(sigma, 0.1, rtol=1e-6, atol=0)
    resid = noisy - stack
    assert np.isclose(resid.std(), 0.1 * np.sqrt(1 + 0.25), rtol=0.05, atol=0)       # 白噪声和逐行偏移按功率相加
    rows = resid.mean(axis=2)                                                         # 每行的平均 ≈ 该行的偏移
    assert np.isclose(rows.std(), 0.05, rtol=0.25, atol=0)


def test_defect_matching_and_scores():
    n, nf, nt, hit = mt.match_defects([(10.0, 10.0), (10.5, 10.0), (40.0, 5.0)], [(10.0, 11.0), (30.0, 5.0)], tol=6.0)
    assert (n, nf, nt, hit) == (1, 3, 2, [True, False])                              # 一个真实缺陷只配一次；远的不配
    assert mt.match_defects([], [(1.0, 1.0)], 6.0)[:3] == (0, 0, 1) and mt.match_defects([(1.0, 1.0)], [], 6.0)[:3] == (0, 1, 0)
    p, r, f1 = mt.precision_recall(1, 3, 2)
    assert np.isclose(p, 1 / 3, atol=1e-12) and r == 0.5 and np.isclose(f1, 0.4, atol=1e-12)
    assert mt.precision_recall(0, 0, 0) == (None, None, None) and mt.precision_recall(0, 2, 0)[2] == 0.0
    # 由 Tc 图找缺陷：均匀背景上一个 0.2 K 的凹陷
    tc = np.full((24, 96), 8.2)
    tc[10:14, 40:46] -= 0.2
    mask = np.ones(tc.shape, bool)
    found = bl.detect(bl.defect_score(tc, mask, 15), 0.1)
    assert len(found) == 1 and np.allclose(found[0], (11.5, 42.5), atol=1e-9)
    assert bl.detect(bl.defect_score(tc, mask, 15), 0.3) == []


def test_resolution_from_modulation_transfer():
    truth = 8.2 + 0.05 * np.sin(np.linspace(0, 6 * np.pi, 200))
    sel = np.ones(200, bool)
    assert np.isclose(mt.modulation_transfer(8.3 + 0.4 * (truth - 8.2), truth, sel), 0.4, rtol=1e-9, atol=0)
    assert abs(mt.modulation_transfer(np.full(200, 8.2), truth, sel)) < 1e-12
    periods = np.array([0.2, 0.4, 0.8]) * 1e-6
    assert np.isclose(mt.resolution_from_mtf(periods, [0.1, 0.5, 0.9]), 0.2e-6, rtol=1e-9, atol=0)      # 0.4 μm 的周期正好还原一半
    assert np.isclose(mt.resolution_from_mtf(periods, [0.25, 0.75, 0.9]), 0.5 * np.sqrt(0.2 * 0.4) * 1e-6, rtol=1e-9, atol=0)
    assert mt.resolution_from_mtf(periods, [0.6, 0.8, 0.9]) == 0.1e-6 and mt.resolution_from_mtf(periods, [0.1, 0.2, 0.3]) is None


def test_unet_shapes_and_learning():
    """U-Net 的输入输出形状；在一个很小的任务上训练几步，损失应当下降。"""
    torch = pytest.importorskip("torch")
    from boson.inverse import unet
    torch.manual_seed(0)
    mask = np.zeros((16, 32), bool)
    mask[4:12, :] = True
    rng = np.random.default_rng(0)
    tc = 8.1 + 0.2 * rng.random((8, 1, 1)) * np.ones((8, 16, 32))
    temps = np.linspace(8.0, 8.4, 5)
    f = expit((temps[None, :, None, None] - tc[:, None]) / 0.05)
    stack = (f * (1 - f) * mask).astype(np.float32)
    x = unet.to_input(stack, mask)
    assert x.shape == (8, 6, 16, 32) and np.isclose(x[:, :5].max(), 1.0, atol=1e-6) and np.all(x[:, :5, ~mask] == 0) and np.all(x[:, 5, mask] == 1)
    data = {"stack": stack, "tc": tc.astype(np.float32), "defect_mask": np.zeros((8, 16, 32), bool)}
    model, history = unet.train(data, data, mask, (100.0, 300.0), 0.5, base=8, epochs=30, batch_size=4, lr=3e-3, log=lambda s: None)
    assert history[-1]["train_loss"] < 0.5 * history[0]["train_loss"] and history[-1]["val_tc_rmse_K"] < 0.03
    tc_est, prob = unet.predict(model, stack, mask)
    assert tc_est.shape == (8, 16, 32) and np.isnan(tc_est[:, ~mask]).all() and np.all(prob[:, ~mask] == 0) and prob.max() < 0.5

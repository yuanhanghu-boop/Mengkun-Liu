"""WP4（M6）：合成数据、两条不需要训练的基线、评估指标和 U-Net 的最小测试。"""
import dataclasses
import json
import sys
from pathlib import Path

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
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.fixture(scope="module")
def m6():
    """scripts/run_m6.py 里的评估工具（Bench、Tally 等）。"""
    import run_m6
    return run_m6


@pytest.fixture(scope="module")
def small():
    """缩短的器件（展宽段 0.6 μm，100 × 24 像素），算得快。"""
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
    back = dec.blur(dec.deconvolve(stack, 1e-9))                 # 截止长度 1 nm：几乎不加正则化
    assert np.allclose(back[:, g.mask], stack[:, g.mask], rtol=0, atol=1e-6 * stack.max())


def test_deconvolver_prior_and_cutoff(small):
    """先验权重在窄桥里是 1、展宽段里小于 1；截止长度等于热化长度时 λ = 1/4；不加权时等于 M̃·(KᵀK + λ·M̃·M̃)⁻¹·Kᵀ 的滤波。"""
    cfg, film = small
    g = cfg.geometry()
    L = healing_length(film)
    dec = bl.ThermalDeconvolver(g, L, cfg.tip_radius)
    p = g.to_grid(dec.p)
    x = np.abs(g.x - g.x.mean())
    assert np.allclose(p[:, x < 0.5e-6][g.mask[:, x < 0.5e-6]], 1.0, rtol=0.02, atol=0)      # 窄桥内电流均匀
    assert np.nanmax(p[:, x > 1.0e-6]) < 0.5 and dec.p.min() > 0
    assert np.isclose(dec.lam(L), 0.25, rtol=1e-12, atol=0) and dec.lam(L / 10) < dec.lam(L)
    flat = bl.ThermalDeconvolver(g, L, cfg.tip_radius, prior="flat")
    rng = np.random.default_rng(0)
    S = g.to_grid(rng.random(g.n), fill=0.0)
    lam = flat.lam(100e-9)
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    u = spla.spsolve((flat.K.T @ flat.K + lam * flat.M @ flat.M).tocsc(), flat.K.T @ S[g.mask])
    w_ref = flat.M @ u
    assert np.allclose(flat.deconvolve(S, 100e-9)[g.mask], w_ref, rtol=0, atol=1e-6 * np.abs(w_ref).max())
    # 加权以后展宽段压得更狠：同一个截止长度下，展宽段里估计出的 w 比不加权时小
    wide = g.mask & (x[None, :] > 1.0e-6)
    assert np.abs(dec.deconvolve(S, 100e-9)[wide]).mean() < 0.5 * np.abs(flat.deconvolve(S, 100e-9)[wide]).mean()


def test_peak_temperature_interpolates_between_grid_points():
    """每个像素的信号是以 Tc 为中心的 logistic 导数：在 ln S 上做抛物线插值，峰位误差不到温度步长的 1/25。"""
    temps = np.arange(8.0, 8.401, 0.04)
    tc = np.linspace(8.10, 8.30, 50).reshape(5, 10)
    f = expit((temps[:, None, None] - tc) / 0.02)
    stack = f * (1 - f)
    mask = np.ones(tc.shape, bool)
    est = bl.peak_temperature(stack, temps, mask)
    assert np.abs(est - tc).max() < 0.0015
    raw = temps[np.argmax(stack, axis=0)]                          # 不插值时误差到半个步长
    assert np.abs(raw - tc).max() > 0.015
    stack2 = stack.copy()
    stack2[:, 2, 3] -= 0.15                                       # 峰两侧成了负值的像素退回到线性的抛物线：仍比不插值准
    assert abs(bl.peak_temperature(stack2, temps, mask)[2, 3] - tc[2, 3]) < 0.004 < abs(raw[2, 3] - tc[2, 3])
    end = stack.copy()
    end[-1, 4, 5] = 10.0                                          # 峰在序列的末端：取端点温度
    assert bl.peak_temperature(end, temps, mask)[4, 5] == temps[-1]
    weak = stack.copy()
    weak[:, 0, 0] *= 0.01                                         # 信号太弱的像素不给估计
    assert np.isnan(bl.peak_temperature(weak, temps, mask)[0, 0]) and np.isnan(bl.peak_temperature(stack, temps, ~mask)).all()
    assert np.isfinite(bl.fill_missing(bl.peak_temperature(weak, temps, mask), mask)).all()


def test_deconvolution_sharpens_a_tc_step(small):
    """沿桥的 Tc 台阶（无噪声）。台阶 0.06 K，小于局部转变的半高全宽 0.07 K：两侧的峰重叠，逐点找峰把两侧的水平
    拉到一起，只还原出台阶的约四分之一；反卷积还原出九成。台阶 0.15 K 时两侧的峰分得开，逐点找峰也能还原。"""
    cfg, film = small
    g0 = cfg.geometry()
    x = g0.x - g0.x.mean()
    row = g0.ny // 2
    near = (np.abs(x) < 0.5e-6) & (np.abs(x) > 0.03e-6)            # 不算紧挨台阶的那个像素
    left, right = (x < -0.1e-6) & (x > -0.3e-6), (x > 0.1e-6) & (x < 0.3e-6)
    for lo, hi, peaks_overlap in ((8.15, 8.21, True), (8.10, 8.25, False)):
        tc = np.broadcast_to(np.where(x < 0, lo, hi), g0.mask.shape).copy()
        g = cfg.geometry(tc)
        stack = synth.forward_stack(g, film, cfg.temperatures, cfg.bias_current, cfg.tip_radius)
        paper = bl.fill_missing(bl.paper_method(stack, cfg.temperatures, g.mask), g.mask)
        dec = bl.ThermalDeconvolver(g, healing_length(film), cfg.tip_radius)
        sharp = bl.fill_missing(bl.deconvolution_method(stack, cfg.temperatures, dec, 20e-9), g.mask)
        err = lambda est: np.sqrt(np.mean((est[row] - tc[row])[near] ** 2))
        step = lambda est: est[row][right].mean() - est[row][left].mean()
        assert step(sharp) > 0.85 * (hi - lo) and err(sharp) < 0.01
        if peaks_overlap:
            assert step(paper) < 0.4 * (hi - lo) and err(sharp) < 0.5 * err(paper)
        else:
            assert step(paper) > 0.9 * (hi - lo)


def test_noise_definition(small):
    cfg, _ = small
    stack = np.zeros((3, 24, 96), np.float32)
    stack[1, 10, 40] = 2.0
    noisy, sigma = synth.add_noise(stack, 20.0, np.random.default_rng(0), line_fraction=0.5)
    assert np.isclose(sigma, 0.1, rtol=1e-6, atol=0)
    assert np.isclose(synth.add_noise(stack[:1], 20.0, np.random.default_rng(0), ref=2.0)[1], 0.1, rtol=1e-6, atol=0)   # 参考信号另给
    resid = noisy - stack
    assert np.isclose(resid.std(), 0.1 * np.sqrt(1 + 0.25), rtol=0.05, atol=0)       # 白噪声和逐行偏移按功率相加
    rows = resid.mean(axis=2)                                                         # 每行的平均 ≈ 该行的偏移
    assert np.isclose(rows.std(), 0.05, rtol=0.25, atol=0)
    assert np.isclose(rows.mean(axis=0).std(), 0.05 / np.sqrt(3), rtol=0.3, atol=0)   # 各温度的偏移互相独立：三个温度平均以后小 √3 倍


def test_defect_matching():
    n, nf, nt, hit = mt.match_defects([(10.0, 10.0), (10.5, 10.0), (40.0, 5.0)], [(10.0, 11.0), (30.0, 5.0)], tol=6.0)
    assert (n, nf, nt, hit) == (1, 3, 2, [True, False])                              # 一个真实缺陷只配一次；远的不配
    assert mt.match_defects([], [(1.0, 1.0)], 6.0)[:3] == (0, 0, 1) and mt.match_defects([(1.0, 1.0)], [], 6.0)[:3] == (0, 1, 0)
    assert mt.match_defects([(0.0, 0.0)], [(0.0, 6.0)], 6.0)[0] == 1 and mt.match_defects([(0.0, 0.0)], [(0.0, 6.01)], 6.0)[0] == 0
    # 配上的对数要最多：检出的 A 离两个真实缺陷都在范围内，B 只够得着其中一个，两对都应配上（贪心地先配最近的只能配上一对）
    assert mt.match_defects([(0.0, 3.0), (0.0, -4.0)], [(0.0, 0.0), (0.0, 7.0)], 6.0)[0] == 2
    p, r, f1 = mt.precision_recall(1, 3, 2)
    assert np.isclose(p, 1 / 3, atol=1e-12) and r == 0.5 and np.isclose(f1, 0.4, atol=1e-12)
    assert mt.precision_recall(0, 0, 0) == (None, None, None) and mt.precision_recall(0, 2, 0)[2] == 0.0


def test_profile_detector_ignores_steps_and_finds_dips():
    """剖面检测器：桥区与展宽段之间的 Tc 台阶不算缺陷；沿电流方向的一段凹陷算，位置和个数都对。"""
    mask = np.zeros((16, 160), bool)
    mask[4:12, :] = True
    tc = np.where(mask, 8.35, np.nan)
    tc[4:12, 56:104] = 8.15                                        # 48 列长的"窄桥"，比两侧低 0.2 K
    assert bl.profile_defects(tc, mask, 41, 0.03, 4) == []
    dip = tc.copy()
    dip[4:12, 70:78] -= 0.15
    found = bl.profile_defects(dip, mask, 41, 0.03, 4)
    assert len(found) == 1 and np.allclose(found[0], (7.5, 73.5), atol=1e-9)
    assert bl.profile_defects(dip, mask, 41, 0.2, 4) == [] and bl.profile_defects(dip, mask, 41, 0.03, 12) == []
    half = tc.copy()
    half[4:8, 70:78] -= 0.15                                       # 只占一半宽度：沿宽度平均以后凹陷减半，质心偏向有凹陷的一侧
    assert bl.profile_defects(half, mask, 41, 0.1, 4) == []
    (row, col), = bl.profile_defects(half, mask, 41, 0.05, 4)
    assert 5.0 < row < 6.5 and np.isclose(col, 73.5, atol=1e-9)
    hole = dip.copy()
    hole[5, 20] = np.nan                                           # 没有估计的像素先填成中位数，不产生假的缺陷
    assert len(bl.profile_defects(hole, mask, 41, 0.03, 4)) == 1


def test_profile_detector_on_exact_maps(small, m6):
    """把真实的 Tc 图（没有随机起伏）直接交给检测器：无缺陷的图上不报缺陷；把截面的转变压低 0.07 K 以上、
    旁边 350 nm 以内没有别的缺陷的，几乎都找得到。挨得近的缺陷会连成一段、只报一个，所以不计入。

    原先的检测器（Tc 图减二维的局部中值）在这个测试里把桥区的整体偏移当成缺陷。
    """
    cfg = dataclasses.replace(m6.synth_config(), field_rms=(0.0, 0.0))
    bench = m6.Bench(cfg)
    rng = np.random.default_rng(3)
    false_alarms = hit = n_alone = hit_all = n_strong = 0
    for _ in range(120):
        tc, label, defects = synth.random_tc(cfg, rng)
        d = {"tc": tc[None], "defect_mask": label[None], "defects": np.array(json.dumps([defects]))}
        t = bench.truth(d, 0)
        found = bench.in_roi(bl.profile_defects(np.where(bench.mask, tc, np.nan), bench.mask, 41, 0.06, 2))
        centres = [(r, c) for r, c, *_ in t["defects"]]
        _, _, _, ok = mt.match_defects(found, centres, m6.TOL / bench.h)
        if not defects:
            false_alarms += len(found)
        for k, ((_, col, kind, *_), o) in enumerate(zip(t["defects"], ok)):
            if kind == "bridge_strong":
                alone = all(abs(col - c2) * bench.h > 350e-9 for j, (_, c2) in enumerate(centres) if j != k)
                n_strong, hit_all = n_strong + 1, hit_all + o
                n_alone, hit = n_alone + alone, hit + (o and alone)
    assert false_alarms == 0 and n_alone > 20 and hit / n_alone > 0.95
    assert 0.7 < hit_all / n_strong < 0.9                         # 算上挨得近的，约六分之一找不到（69 个里 57 个）：检测器的局限


def test_regions_truth_and_tally(m6):
    """评估区域的像素数、缺陷的分类和影响区、误差的累加，各用手算的数对一遍。"""
    bench = m6.Bench()
    counts = {k: int(v.sum()) for k, v in bench.reg.items()}
    assert counts == {"roi": 1888, "bridge": 416, "taper": 1472, "bridge_core": 288, "bridge_ends": 128}   # 窄桥 52 × 8 个格点（1.30 μm）
    assert not (bench.reg["bridge_core"] & bench.reg["bridge_ends"]).any()
    h, g = bench.h, bench.geom
    tc = np.full(g.mask.shape, 8.3)
    #          x (m)     y (m)   深度  σ (m)
    defects = [[0.0, 0.0, 0.3, 100e-9],          # 桥中心，宽：截面的转变压低 0.229 K（手算见下），强
               [0.3e-6, 0.0, 0.15, 50e-9],       # 桥内，浅而窄：压低 0.057 K，弱
               [1.0e-6, 0.1e-6, 0.3, 100e-9],    # 展宽段
               [2.2e-6, 0.0, 0.3, 100e-9]]       # 评估窗口之外：不计入
    d = {"tc": tc[None], "defect_mask": np.zeros((1, *g.mask.shape), bool), "defects": np.array(json.dumps([defects]))}
    t = bench.truth(d, 0)
    assert [k for _, _, k, *_ in t["defects"]] == ["bridge_strong", "bridge_weak", "taper"]
    # D = −w·ln[(1/8)·Σ exp(−δ_y/w)]，δ_y 是缺陷在这一列 8 个单元中心（离轴线 12.5、37.5、62.5、87.5 nm）处的凹陷
    w, dist = bench.film.transition_width, (np.arange(8) - 3.5) * h
    expect = [-w * np.log(np.mean(np.exp(-depth * np.exp(-dist**2 / (2 * sig**2)) / w))) for depth, sig in ((0.3, 100e-9), (0.15, 50e-9))]
    D = [D for *_, D, _ in t["defects"]]
    assert np.allclose(D, expect + [0.0], rtol=1e-9, atol=1e-15)
    assert abs(D[0] - 0.2294) < 5e-4 and abs(D[1] - 0.0568) < 5e-4          # 手算：宽的略高于最远单元处的凹陷 0.205 K
    wide = {**d, "defects": np.array(json.dumps([[[0.0, 0.0, 0.2, 2e-6]]]))}                 # 比桥宽得多的缺陷：D 等于它的深度
    assert np.isclose(bench.truth(wide, 0)["defects"][0][3], 0.2, rtol=2e-3, atol=0)
    narrow = {**d, "defects": np.array(json.dumps([[[0.0, 0.0875e-6, 5.0, 30e-9]]]))}        # 很深但只盖住一侧：D 到不了 w·ln 8 的两倍
    assert w * np.log(8 / 5) < bench.truth(narrow, 0)["defects"][0][3] < 2 * w * np.log(8)
    row, col = t["defects"][0][:2]
    assert np.isclose(row, g.ny / 2 - 0.5, atol=1e-9) and np.isclose(col, g.nx / 2 - 0.5, atol=1e-9)   # 器件中心落在四个像素的交点上
    jj, ii = np.mgrid[:g.ny, :g.nx]
    r = np.hypot(jj - row, ii - col) * h
    assert t["zone"][(r < 2.4 * 100e-9)].all() and not t["zone"][(r > 2.6 * 100e-9) & (np.abs(ii - col) < 8)].any()
    assert np.array_equal(t["defects"][0][4], g.mask & (r < np.sqrt(2 * np.log(2)) * 100e-9))
    # 误差：背景上整体偏 +10 mK，第一个缺陷的标注区里偏 −200 mK
    est = np.where(g.mask, tc + 0.010, np.nan)
    est[t["defects"][0][4]] -= 0.210
    t["label"] = t["defects"][0][4] | t["defects"][1][4]
    tally = m6.Tally()
    tally.add(est, [(row, col + 5.0), (row, col + 30.0)], t, bench)          # 第一个检出离缺陷 5 像素（125 nm）
    assert np.isclose(tally.rmse("roi_background"), 0.010, rtol=1e-9, atol=0)
    assert np.isclose(tally.rmse("in_bridge_strong"), 0.200, rtol=1e-9, atol=0)
    assert np.isclose(tally.rmse("in_bridge_weak"), 0.010, rtol=1e-9, atol=0)
    n_lab, n_all = int((bench.reg["bridge"] & t["label"]).sum()), 416
    n_big = int(t["defects"][0][4].sum())
    expect = np.sqrt((n_big * 0.2**2 + (n_all - n_big) * 0.01**2) / n_all)
    assert np.isclose(tally.rmse("bridge"), expect, rtol=1e-9, atol=0) and tally.col("n_bridge_defect")[0] == n_lab
    assert tally.detection() == (0.5, 1 / 3)                                 # 2 个检出里配上 1 个；窗口内 3 个真实缺陷
    assert tally.detection(match="match2") == (0.0, 0.0)                     # 100 nm 的容差下配不上
    s = tally.summary(sd=False)
    assert s["recall_by_kind"] == {"bridge_strong": 1.0, "bridge_weak": 0.0, "taper": 0.0}
    assert s["true_by_transition_drop"]["bin5"] == 1 and s["true_by_transition_drop"]["bin1"] == 1     # 0.229 K 和 0.057 K 各落在哪一档
    tc2 = tc.copy()                                                          # 参照：区域平均不含缺陷影响区
    tc2[bench.reg["bridge"]] = 8.1
    tc2[t["defects"][0][4]] -= 0.3                                           # 凹陷在影响区里面，不应进入平均
    ref = m6.reference_map(dict(t, tc=tc2), bench, ("bridge", "taper"))
    assert np.allclose(ref[bench.reg["bridge"]], 8.1, atol=1e-12) and np.allclose(ref[bench.reg["taper"]], 8.3, atol=1e-12)
    assert tc2[bench.reg["bridge"]].mean() < 8.1 - 0.02                      # 不排除影响区的话，平均会偏低


def test_transition_drop_agrees_with_2d_electrical_solve(m6):
    """缺陷分类用的 D（并联估计）与二维电学解对照：解出缺陷那一列两侧的电势差随温度的变化，
    它升到正常值一半的温度比无缺陷时低多少。并联估计应当比二维解略大（电流还能沿 x 方向绕开），相差在 15 mK 以内。"""
    from boson.electrical import sheet_conductance, solve_potential
    bench = m6.Bench()
    g0, cfg, film = bench.geom, bench.cfg, bench.film
    X, Y = np.meshgrid(g0.x - bench.xc, g0.y - bench.yc)
    i0 = g0.nx // 2
    rows = np.nonzero(g0.mask[:, i0])[0]
    idx = np.full(g0.mask.shape, -1)
    idx[g0.mask] = np.arange(g0.n)
    temps = np.arange(8.05, 8.3301, 0.005)

    def half_normal(tc):
        g, drop = cfg.geometry(tc), []
        for T in [*temps, 9.0]:                                       # 9 K 下整列都是正常态
            sheet, _ = sheet_conductance(np.full(g.n, float(T)), g.rt, film)
            phi, _, current = solve_potential(g, sheet, current=1e-6)
            drop.append((phi[idx[rows, i0 - 1]].mean() - phi[idx[rows, i0 + 1]].mean()) / current)
        drop = np.abs(np.array(drop))
        return np.interp(0.5 * drop[-1], drop[:-1], temps)

    flat = np.full(g0.mask.shape, 8.30)
    t_flat = half_normal(flat)
    assert abs(t_flat - 8.30) < 0.003
    xd = float(X[0, i0])
    for depth, sig, yd in ((0.40, 60e-9, 12.5e-9), (0.20, 50e-9, 12.5e-9)):
        tc = flat - depth * np.exp(-((X - xd) ** 2 + (Y - yd) ** 2) / (2 * sig**2))
        d = {"tc": tc[None], "defect_mask": np.zeros((1, *g0.mask.shape), bool), "defects": np.array(json.dumps([[[xd, yd, depth, sig]]]))}
        D = bench.truth(d, 0)["defects"][0][3]
        D_2d = t_flat - half_normal(tc)
        assert -0.004 < D - D_2d < 0.015, (D, D_2d)
        edge = depth * np.exp(-(abs(yd) + cfg.bridge_width / 2) ** 2 / (2 * sig**2))    # 原先的定义（缺陷在桥边缘处的凹陷）差得远
        assert D_2d - edge > 0.03


def test_smoothing_and_fill_stay_inside_the_film():
    mask = np.zeros((12, 40), bool)
    mask[3:9, 5:35] = True
    flat = np.where(mask, 2.0, 99.0)                               # 薄膜外的值不应当渗进来
    assert np.allclose(bl.smooth_in_film(flat, mask, 2.0)[mask], 2.0, rtol=1e-12, atol=0)
    assert np.all(bl.smooth_in_film(flat, mask, 2.0)[~mask] == 0) and np.all(bl.smooth_in_film(flat, mask, 0.0)[mask] == 2.0)
    est = np.where(mask, 8.2, np.nan)
    est[4, 10:20] = np.nan
    est[5, 6] = 8.6
    filled = bl.fill_missing(est, mask)
    assert np.isfinite(filled[mask]).all() and np.all(filled[4, 10:20] == 8.2) and np.isnan(filled[~mask]).all()


def test_generate_refuses_stale_cache(m6, small, tmp_path, monkeypatch):
    """数据文件的设定指纹：设定或种子变了就报错停下，不悄悄复用旧文件，也不悄悄覆盖。"""
    cfg, film = small
    cfg = dataclasses.replace(cfg, temperatures=TEMPS[4:6])
    monkeypatch.setattr(m6, "DATA", tmp_path)
    a = m6.generate("demo", np.array([5, 6]), cfg, film, workers=1)
    b = m6.generate("demo", np.array([5, 6]), cfg, film, workers=1)
    assert a["stack"].shape == (2, 2, 24, 100) and np.array_equal(a["stack"], b["stack"])
    assert str(b["fingerprint"]) == m6.fingerprint(cfg, film) != m6.fingerprint(cfg, film, {"offset_smooth": 25e-9})
    for changed in (dict(cfg=dataclasses.replace(cfg, tc_lead=(9.0, 9.1)), film=film),
                    dict(cfg=cfg, film=dataclasses.replace(film, transition_width=0.08)),
                    dict(cfg=cfg, film=film, tc_options={"offset_smooth": 25e-9})):
        with pytest.raises(SystemExit):
            m6.generate("demo", np.array([5, 6]), workers=1, **changed)
    with pytest.raises(SystemExit):
        m6.generate("demo", np.array([5, 7]), cfg, film, workers=1)


def test_resolution_from_modulation_transfer():
    truth = 8.2 + 0.05 * np.sin(np.linspace(0, 6 * np.pi, 200))
    sel = np.ones(200, bool)
    assert np.isclose(mt.modulation_transfer(8.3 + 0.4 * (truth - 8.2), truth, sel), 0.4, rtol=1e-9, atol=0)
    assert abs(mt.modulation_transfer(np.full(200, 8.2), truth, sel)) < 1e-12
    periods = np.array([0.2, 0.4, 0.8]) * 1e-6
    assert np.isclose(mt.resolution_from_mtf(periods, [0.1, 0.5, 0.9]), 0.2e-6, rtol=1e-9, atol=0)      # 0.4 μm 的周期正好还原一半
    assert np.isclose(mt.resolution_from_mtf(periods, [0.25, 0.75, 0.9]), 0.5 * np.sqrt(0.2 * 0.4) * 1e-6, rtol=1e-9, atol=0)
    assert mt.resolution_from_mtf(periods, [0.6, 0.8, 0.9]) == 0.1e-6 and mt.resolution_from_mtf(periods, [0.1, 0.2, 0.3]) is None
    assert mt.stays_above([0.1, 0.6, 0.9]) and not mt.stays_above([0.1, 0.9, 0.4]) and not mt.stays_above([0.1, 0.2, 0.3])


def test_unet_accepts_sizes_that_are_not_multiples_of_eight():
    """边长不是 8 的整数倍时在外圈补零再裁回：输出与输入同样大，等于在补好的图上算出来再裁掉外圈；是 8 的整数倍时不补。"""
    torch = pytest.importorskip("torch")
    from boson.inverse import unet
    torch.manual_seed(0)
    net = unet.UNet(3, base=8).eval()
    x = torch.randn(2, 3, 56, 212)                           # 桥长 1.30 μm 时的网格：212 = 4 × 53
    with torch.no_grad():
        y = net(x)
        padded = torch.nn.functional.pad(x, (2, 2, 0, 0))    # 216 = 8 × 27
        full = net(padded)
    assert y.shape == (2, 2, 56, 212) and full.shape == (2, 2, 56, 216)
    assert torch.equal(y, full[..., 2:214])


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
    scaled = unet.to_input(stack * np.arange(1, 9, dtype=np.float32)[:, None, None, None], mask)   # 每个样本各自归一，与绝对幅度无关
    assert np.allclose(scaled, x, rtol=1e-5, atol=1e-7) and np.allclose(scaled[:, :5].max(axis=(1, 2, 3)), 1.0, atol=1e-6)
    data = {"stack": stack, "tc": tc.astype(np.float32), "defect_mask": np.zeros((8, 16, 32), bool)}
    model, history = unet.train(data, data, mask, (100.0, 300.0), 0.5, base=8, epochs=30, batch_size=4, lr=3e-3, log=lambda s: None)
    assert history[-1]["train_loss"] < 0.5 * history[0]["train_loss"] and history[-1]["val_tc_rmse_all_film_K"] < 0.03
    tc_est, prob = unet.predict(model, stack, mask)
    assert tc_est.shape == (8, 16, 32) and np.isnan(tc_est[:, ~mask]).all() and np.all(prob[:, ~mask] == 0) and prob.max() < 0.5

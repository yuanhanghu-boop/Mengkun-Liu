"""M7 的测试：逐行偏移的白化和逐像素权重、噪声估计、不等间距找峰、稳定性规则、热化长度的估计。"""
import numpy as np
import pytest
from scipy.special import expit

from boson.inverse import baselines as bl
from boson.inverse import selfcal as sc
from boson.inverse import synth
from boson.params import load_config
from boson.thermal import healing_length

TEMPS = tuple(np.round(np.arange(7.90, 8.501, 0.05), 4))
CUTS = np.array([40e-9, 80e-9, 160e-9, 320e-9])


@pytest.fixture(scope="module")
def dev():
    """缩短的器件（100 × 24 像素）、它的反卷积算符，和一叠由 blur 生成的无噪声的图（窄桥 8.15 K，展宽段 8.35 K）。"""
    cfg = synth.SynthConfig(taper_length=0.6e-6, temperatures=TEMPS)
    film = synth.wp4_film(load_config())
    g = cfg.geometry()
    dec = bl.ThermalDeconvolver(g, healing_length(film), cfg.tip_radius)
    X = np.broadcast_to(g.x - g.x.mean(), g.mask.shape)
    bridge = g.mask & (np.abs(X) < cfg.bridge_length / 2)
    tc = np.where(bridge, 8.15, 8.35)
    f = expit((np.array(TEMPS)[:, None, None] - tc) / 0.02)
    p = np.zeros(g.mask.shape)
    p[g.mask] = dec.p
    stack = dec.blur(p * f * (1 - f))
    return {"cfg": cfg, "film": film, "g": g, "dec": dec, "bridge": bridge, "tc": tc, "stack": stack, "p": p}


def _noise(shape, sigma, rho, seed):
    rng = np.random.default_rng(seed)
    return sigma * rng.standard_normal(shape) + rho * sigma * rng.standard_normal((shape[0], shape[1], 1))


def test_whitened_solution_equals_dense_generalised_least_squares(dev):
    """用 Woodbury 公式接在分解上的解，等于直接按噪声协方差的逆写出来的稠密广义最小二乘解；带权重时也一样。"""
    dec, g = dev["dec"], dev["g"]
    n, rho, cut = g.n, 0.8, 80e-9
    S = dev["stack"][5] + _noise((1, *g.mask.shape), 0.02 * dev["stack"].max(), rho, 0)[0]
    line = bl.line_index(g.mask)
    R = np.zeros((n, line.max() + 1))
    R[np.arange(n), line] = 1
    rng = np.random.default_rng(1)
    om = np.where(rng.random(n) < 0.15, 0.0, rng.uniform(0.2, 1.0, n))            # 权重不只是 0 和 1
    w_img = np.zeros(g.mask.shape)
    w_img[g.mask] = om
    K, M = dec.K.toarray(), dec.M.toarray()
    for weights, o in ((None, np.ones(n)), (w_img, om)):
        W = np.diag(o) - (o[:, None] * R) @ np.diag(1 / (rho**-2 + R.T @ o)) @ (R.T * o[None, :])
        pos = o > 0                                                              # 闭式的 W 就是噪声协方差的逆
        Sigma = np.diag(1 / o[pos]) + rho**2 * R[pos] @ R[pos].T
        assert np.abs(W[np.ix_(pos, pos)] - np.linalg.inv(Sigma)).max() < 1e-9
        A = K.T @ W @ K + dec.lam(cut) * M @ np.diag(dec.p**-2) @ M
        dense = M @ np.linalg.solve(A, K.T @ W @ S[g.mask])
        fast = dec.deconvolve(S, cut, row_fraction=rho, weights=weights)[g.mask]
        assert np.abs(fast - dense).max() < 1e-8 * np.abs(dense).max()
    # 快轴换一个方向：偏移按列共用
    line0 = bl.line_index(g.mask, fast_axis=0)
    R0 = np.zeros((n, line0.max() + 1))
    R0[np.arange(n), line0] = 1
    W = np.eye(n) - R0 @ np.diag(1 / (rho**-2 + R0.sum(axis=0))) @ R0.T
    dense = M @ np.linalg.solve(K.T @ W @ K + dec.lam(cut) * M @ np.diag(dec.p**-2) @ M, K.T @ W @ S[g.mask])
    assert np.abs(dec.deconvolve(S, cut, row_fraction=rho, fast_axis=0)[g.mask] - dense).max() < 1e-8 * np.abs(dense).max()


def test_default_arguments_reproduce_the_m6_deconvolution(dev):
    """不给行偏移和权重时走原来的算式（逐位相同）；权重全是 1、行偏移趋于零时回到同一个解。"""
    dec, g = dev["dec"], dev["g"]
    S = dev["stack"] + _noise(dev["stack"].shape, 0.02 * dev["stack"].max(), 0.5, 2)
    lu = dec._factor(80e-9)
    old = dec._apply(lambda v: dec.M @ lu.solve(dec.K.T @ v), S)
    assert np.array_equal(dec.deconvolve(S, 80e-9), old)
    ones = np.ones(g.mask.shape)
    assert np.abs(dec.deconvolve(S, 80e-9, weights=ones) - old).max() < 1e-9 * np.abs(old).max()
    assert np.abs(dec.deconvolve(S, 80e-9, row_fraction=1e-6) - old).max() < 1e-6 * np.abs(old).max()


def test_row_offsets_are_rejected_and_zero_weight_pixels_ignored(dev):
    """只有行偏移的"数据"：白化以后几乎不产生灵敏度；零权重的像素上的数据随便改，结果不变。"""
    dec, g = dev["dec"], dev["g"]
    offsets = np.random.default_rng(3).standard_normal((g.ny, 1)) * np.ones((1, g.nx))
    plain = dec.deconvolve(offsets, 80e-9)[g.mask]
    white = dec.deconvolve(offsets, 80e-9, row_fraction=20.0)[g.mask]
    assert np.linalg.norm(white) < 0.02 * np.linalg.norm(plain)
    weights = np.ones(g.mask.shape)
    weights[:, 30:36] = 0.0
    S = dev["stack"][5] + _noise((1, *g.mask.shape), 0.02 * dev["stack"].max(), 0.5, 4)[0]
    bad = S.copy()
    bad[:, 30:36] += 100 * S.max()
    for rho in (0.0, 0.5):
        a, b = dec.deconvolve(S, 80e-9, row_fraction=rho, weights=weights), dec.deconvolve(bad, 80e-9, row_fraction=rho, weights=weights)
        assert np.abs(a - b).max() < 1e-9 * np.abs(a).max()
    assert np.abs(dec.deconvolve(S, 80e-9) - dec.deconvolve(bad, 80e-9)).max() > 0.1 * np.abs(dec.deconvolve(S, 80e-9)).max()
    holes = S.copy()
    holes[:, 30:36] = np.nan                                                     # 没有数据的像素存成 NaN 也可以
    ref = dec.deconvolve(S, 80e-9, row_fraction=0.5, weights=weights)
    out = dec.deconvolve(holes, 80e-9, row_fraction=0.5, weights=weights)
    assert np.isfinite(out[g.mask]).all() and np.abs(out - ref).max() < 1e-9 * np.abs(ref).max()
    outside = weights.copy()
    outside[~g.mask] = 0.3                                                       # 薄膜之外的权重不起作用，也不另占缓存
    assert np.array_equal(dec.deconvolve(S, 80e-9, row_fraction=0.5, weights=outside), ref)
    for k in range(3):                                                           # 只留最近的两组权重
        w_k = np.ones(g.mask.shape)
        w_k[:, 40 + k] = 0.0
        dec.deconvolve(S, 80e-9, weights=w_k)
    assert len(dec._weights) == 2 and len({key[3] for key in dec._lu if isinstance(key, tuple)} - {None}) == 2


def test_noise_estimate_recovers_level_and_row_fraction(dev):
    """从带信号的图里估噪声。这个小器件只有 4 行有衬底像素，所以容差放宽：σ 在 6% 以内，行偏移的比例在 ±(0.15 + 0.15ρ) 以内。
    真实尺寸的器件上的精度在 scripts/run_m7.py 里统计。"""
    g, stack = dev["g"], dev["stack"]
    assert sc.quiet_pixels(g.mask).sum() > 100 and not (sc.quiet_pixels(g.mask) & g.mask).any()
    sigma = 0.05 * stack.max()
    for rho in (0.0, 0.5, 1.5):
        est = sc.estimate_noise(stack + _noise(stack.shape, sigma, rho, 5), g.mask)
        assert est["source"] == "substrate"
        assert np.isclose(est["sigma"], sigma, rtol=0.06, atol=0)
        assert abs(est["row_fraction"] - rho) < 0.15 + 0.15 * rho
    shifted = stack + _noise(stack.shape, sigma, 0.5, 6) + 3.0 * sigma           # 整幅图的直流偏移不算作行偏移
    assert abs(sc.estimate_noise(shifted, g.mask)["row_fraction"] - 0.5) < 0.25
    # 没有衬底像素（整幅图都是薄膜）：退到二阶差分，只给 σ
    full = np.ones((12, 60), bool)
    noise = _noise((6, 12, 60), 1.0, 0.5, 7) + np.linspace(0, 5, 60)[None, None, :]   # 缓变的信号不影响
    est = sc.estimate_noise(noise, full)
    assert est["source"] == "second difference" and est["row_fraction"] is None and np.isclose(est["sigma"], 1.0, rtol=0.1, atol=0)
    # 快轴沿 y：偏移按列共用。竖着的一条薄膜，两侧的衬底列用来估计
    strip = np.zeros((40, 60), bool)
    strip[:, 20:40] = True
    rng = np.random.default_rng(8)
    by_col = rng.standard_normal((10, 40, 60)) + 0.8 * rng.standard_normal((10, 1, 60))
    est = sc.estimate_noise(by_col, strip, fast_axis=0)
    assert est["source"] == "substrate" and np.isclose(est["sigma"], 1.0, rtol=0.05, atol=0) and abs(est["row_fraction"] - 0.8) < 0.15
    assert sc.estimate_noise(by_col, strip, fast_axis=1)["row_fraction"] < 0.1       # 按行看就没有行偏移


def test_peak_temperature_on_unequal_grids():
    """不等间距：ln S 是抛物线时顶点精确；等间距时与原来的算式逐位相同；峰在两端时取端点。"""
    temps = np.array([7.80, 7.86, 7.90, 7.98, 8.02, 8.10, 8.13, 8.20, 8.28, 8.31, 8.40])
    tc = np.linspace(7.9, 8.3, 40).reshape(4, 10)
    mask = np.ones(tc.shape, bool)
    stack = np.exp(-0.5 * ((temps[:, None, None] - tc) / 0.05) ** 2)
    assert np.abs(bl.peak_temperature(stack, temps, mask) - tc).max() < 1e-12
    raw = temps[np.argmax(stack, axis=0)]
    assert np.abs(raw - tc).max() > 0.02                                        # 不插值时差到半个间隔
    even = np.arange(8.0, 8.401, 0.04)
    f = expit((even[:, None, None] - tc.clip(8.1, 8.3)) / 0.02)
    st = f * (1 - f)
    k = np.argmax(st, axis=0)
    a, b, c = (np.log(np.take_along_axis(st, np.clip(k + d, 0, len(even) - 1)[None], 0)[0]) for d in (-1, 0, 1))
    curv = a - 2 * b + c
    inner = (k > 0) & (k < len(even) - 1) & (curv < 0)
    old = even[k] + np.clip(np.where(inner, 0.5 * (a - c) / np.where(inner, curv, 1.0), 0.0), -0.5, 0.5) * (even[1] - even[0])
    assert np.array_equal(bl.peak_temperature(st, even, mask), old)
    nearly = even.copy()
    nearly[3] += 1e-6                                                           # 走不等间距的算式，结果应当几乎相同
    assert np.abs(bl.peak_temperature(st, nearly, mask) - old).max() < 1e-5
    end = stack.copy()
    end[-1] = 10.0
    assert np.all(bl.peak_temperature(end, temps, mask) == temps[-1])
    with pytest.raises(ValueError):                                             # 同一个温度出现两次：要求先平均
        bl.peak_temperature(stack, np.array([7.9, 8.0, 8.1, 8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 8.7, 8.8]), mask)


def test_choose_cutoff_takes_the_shortest_stable_length():
    cuts = np.array([40, 50, 65, 85, 115]) * 1e-9
    assert sc.choose_cutoff(cuts, [0.2, 0.1, 0.05, 0.012, 0.007], 0.02) == 3
    assert sc.choose_cutoff(cuts, [0.2, 0.1, 0.05, 0.03, 0.025], 0.02) == 4          # 都不稳定：取敏感程度最小的
    assert sc.choose_cutoff(cuts, [0.001] * 5, 0.02) == 0                            # 都稳定：取最短的
    assert sc.choose_cutoff(cuts, [0.01, 0.2, 0.05, 0.012, 0.007], 0.02) == 3        # 短的一端偶然落在容差内不算
    assert sc.choose_cutoff(cuts, [0.2, 0.1, 0.012, 0.012, 0.03], 0.02) == 2         # 最长的一档重新变得不稳定：不受它影响
    assert sc.choose_cutoff(cuts, [0.2, 0.1, 0.05, 0.03, 0.01], 0.02) == 4           # 只有最长的一档稳定


def test_stability_rule_follows_the_noise_level(dev):
    """噪声趋于零时选最短的截止长度，全是噪声时选最长的，中间的噪声水平选中间的。"""
    dec, stack, temps = dev["dec"], dev["stack"], np.array(TEMPS)
    picks = []
    for k, level in enumerate((1e-6, 0.03, 30.0)):
        sigma = level * stack.max()
        S = stack + _noise(stack.shape, sigma, 0.5, 10 + k)
        nz = sc.estimate_noise(S, dev["g"].mask)
        curve, maps = sc.stability_curve(dec, S, temps, CUTS, nz, np.random.default_rng(20 + k))
        assert len(maps) == len(CUTS) and maps[0].shape == dev["g"].mask.shape
        picks.append(sc.choose_cutoff(CUTS, curve, 0.02))
    assert picks[0] == 0 and picks[2] == len(CUTS) - 1 and picks[0] <= picks[1] <= picks[2]
    # 与定义直接对照：同样的随机数下，再加一份按估计水平生成的噪声（含行偏移），白化后的 Tc 图在给定区域内的方均根变化
    S = stack + _noise(stack.shape, 0.03 * stack.max(), 0.8, 14)
    nz = sc.estimate_noise(S, dev["g"].mask)
    region = dev["bridge"]
    curve, maps = sc.stability_curve(dec, S, temps, CUTS[1:3], nz, np.random.default_rng(5), region=region, n_draws=1)
    extra = sc.draw_noise(S.shape, nz["sigma"], nz["row_fraction"], np.random.default_rng(5))
    for k, c in enumerate(CUTS[1:3]):
        base = sc.tc_map(dec, S, temps, c, nz["row_fraction"])
        assert np.array_equal(maps[k], base, equal_nan=True)
        direct = np.sqrt(np.mean((sc.tc_map(dec, S + extra, temps, c, nz["row_fraction"]) - base)[region] ** 2))
        assert np.isclose(curve[k], direct, rtol=1e-12, atol=0)
    plain, _ = sc.stability_curve(dec, S, temps, CUTS[1:3], nz, np.random.default_rng(5), region=region, n_draws=1, whiten=False)
    assert not np.allclose(plain, curve, rtol=1e-3, atol=0)                      # 白化与否结果不同
    noise = sc.draw_noise((400, 30, 50), 2.0, 0.7, np.random.default_rng(6))
    assert np.isclose(noise.mean(axis=2).std(), 2.0 * np.sqrt(0.7**2 + 1 / 50), rtol=0.03, atol=0)   # 行平均：偏移加白噪声
    assert np.isclose(sc.draw_noise((400, 30, 50), 2.0, 0.7, np.random.default_rng(6), fast_axis=0).mean(axis=1).std(),
                      2.0 * np.sqrt(0.7**2 + 1 / 30), rtol=0.03, atol=0)
    # 参数自助法：返回每个截止长度一个数；噪声很小时短的截止长度误差最小
    S = stack + _noise(stack.shape, 1e-4 * stack.max(), 0.5, 30)
    boot = sc.bootstrap_curve(dec, S, temps, CUTS, sc.estimate_noise(S, dev["g"].mask), np.random.default_rng(31), pilot=CUTS[1])
    assert boot.shape == (len(CUTS),) and int(np.argmin(boot)) <= 1
    loud = sc.bootstrap_curve(dec, S, temps, CUTS, {"sigma": 0.3 * stack.max(), "row_fraction": 0.5}, np.random.default_rng(31), pilot=CUTS[1])
    assert loud[0] > 5 * boot[0]                                                 # 仿真的数据里确实加了噪声


def test_predictive_rules_quantities(dev):
    """影响矩阵的迹（有效自由度）随截止长度变长而减小，介于 0 和像素数之间；残差随之增大。"""
    dec, stack = dev["dec"], dev["stack"]
    S = stack + _noise(stack.shape, 0.03 * stack.max(), 0.0, 40)
    rows = sc.predictive_rules(dec, S, CUTS, {"sigma": 0.03 * stack.max()}, np.random.default_rng(41), clean=stack, n_probe=8)
    dof, rss = [r["dof"] for r in rows], [r["rss"] for r in rows]
    assert all(0 < d < dev["g"].n for d in dof) and all(np.diff(dof) < 0) and all(np.diff(rss) > 0)
    assert all(r["risk"] >= 0 for r in rows)
    K, M, n, sigma2 = dec.K.toarray(), dec.M.toarray(), dev["g"].n, (0.03 * stack.max()) ** 2
    data = S[:, dev["g"].mask].T
    for r in sc.predictive_rules(dec, S, CUTS[1:3], {"sigma": 0.03 * stack.max()}, np.random.default_rng(42), n_probe=400):
        A = K.T @ K + dec.lam(r["cutoff"]) * M @ np.diag(dec.p**-2) @ M
        H = K @ np.linalg.solve(A, K.T)                                          # 影响矩阵：拟合值 = H·数据
        rss = ((H @ data - data) ** 2).sum() / data.size
        assert np.isclose(r["rss"], rss, rtol=1e-8, atol=0) and np.isclose(r["dof"], np.trace(H), rtol=0.05, atol=0)
        assert np.isclose(r["gcv"], r["rss"] / (1 - r["dof"] / n) ** 2, rtol=1e-12, atol=0)
        assert np.isclose(r["upre"], r["rss"] + 2 * sigma2 * r["dof"] / n - sigma2, rtol=1e-12, atol=0)


def test_healing_length_from_the_signal_tail(dev):
    """源只在窄桥里时，由桥外的尾巴估出的热化长度在 5% 以内（带噪声时 10%）。
    已知的局限也写成断言：展宽段与窄桥在同一个温度上转变时估计偏大，而且拟合照样很好，看不出来；
    真实的热化长度在候选范围之外时，估计顶在范围的边上，被标成不一致。"""
    g, cfg, p = dev["g"], dev["cfg"], dev["p"]
    lengths = np.geomspace(0.3e-6, 2.5e-6, 15)
    est = sc.HealingLengthEstimator(g, cfg.tip_radius, lengths, dev["bridge"])
    temps = np.array(TEMPS)
    f = expit((temps[:, None, None] - 8.15) / 0.02)
    w_bridge = np.where(dev["bridge"], p, 0.0) * f * (1 - f)
    for true in (0.5e-6, 0.9e-6, 1.6e-6):
        fwd = bl.ThermalDeconvolver(g, true, cfg.tip_radius)
        stack = fwd.blur(w_bridge)
        out = est.estimate(stack)
        assert out["consistent"] and abs(out["length"] / true - 1) < 0.05 and abs(out["lower"] / true - 1) < 0.05
        noisy = stack + _noise(stack.shape, 0.03 * stack.max(), 0.5, 50)
        out = est.estimate(noisy, sc.estimate_noise(noisy, g.mask))
        assert abs(out["length"] / true - 1) < 0.10
    assert est.pick_temperatures(stack)[-1] == int(np.argmax(stack[:, dev["bridge"]].sum(axis=1)))
    everywhere = bl.ThermalDeconvolver(g, 0.9e-6, cfg.tip_radius).blur(p * f * (1 - f))        # 展宽段也在同一个温度上转变
    out = est.estimate(everywhere)
    assert out["length"] > 1.3 * 0.9e-6 and out["explained"] > 0.999 and out["consistent"]     # 偏大 30% 以上，却看不出来
    too_long = bl.ThermalDeconvolver(g, 4.0e-6, cfg.tip_radius).blur(w_bridge)                 # 真值在候选范围（到 2.5 μm）之外
    assert not est.estimate(too_long)["consistent"]
    mixed = stack.copy()                                                                       # 各温度的尾巴长短不一：标成不一致
    used = est.pick_temperatures(stack)
    mixed[used[0]] = bl.ThermalDeconvolver(g, 0.5e-6, cfg.tip_radius).blur(w_bridge)[used[0]]
    out = est.estimate(mixed)
    assert len(used) >= 2 and out["upper"] / out["lower"] > 1.5 and not out["consistent"]
    assert est.estimate(mixed, consistency=10.0)["consistent"]
    # 半白化：作用两次等于 W = I − R·D·Rᵀ
    rho, n_fit = 0.7, int(est.fit.sum())
    for axis in (1, 0):
        line = bl.line_index(est.fit, axis)
        R = np.zeros((n_fit, line.max() + 1))
        R[np.arange(n_fit), line] = 1
        W = np.eye(n_fit) - R @ np.diag(1 / (rho**-2 + R.sum(axis=0))) @ R.T
        H = est._half_whiten(np.eye(n_fit), rho, axis)
        assert np.abs(H @ H - W).max() < 1e-10
    # 快轴换成沿 y（偏移按列共用）时，源仍然按沿桥的位置排：估计不受影响
    by_col = stack + 0.03 * stack.max() * (np.random.default_rng(51).standard_normal(stack.shape)
                                            + 0.5 * np.random.default_rng(52).standard_normal((stack.shape[0], 1, stack.shape[2])))
    out = est.estimate(by_col, {"row_fraction": 0.5}, fast_axis=0)
    assert abs(out["length"] / true - 1) < 0.10 and est.G[0].shape[1] == int(dev["bridge"].any(axis=0).sum())

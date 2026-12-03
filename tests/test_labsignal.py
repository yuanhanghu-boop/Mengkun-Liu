"""M14：信号链（labsim 的 chain）、信号的处理（labsignal）、measured.analyze 的三个显式选项。"""
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from boson.inverse import labgeom as lg, labsignal as ls, labsim, measured as ms, selfcal as sc, synth  # noqa: E402


@pytest.fixture(scope="module")
def sample():
    import run_m6 as m6
    cfg = m6.synth_config()
    return cfg, synth.make_sample(4242, cfg, m6.wp4_film())


def scan_of(sim, tmp_path):
    labsim.write_folder(tmp_path, sim)
    scan = ms.load_scan(tmp_path)
    quad = ls.load_quadrature(tmp_path, scan) if sim["setup"]["images"][0].get("quadrature") else (None, None)
    return scan, quad


BASE = dict(pixel=40e-9, window=(4e-6, 6e-6), scale=(1.5, 1.5), angle=90.0, frames=(4, 8, 10, 12, 14), drift=None, shear_size=0.0, stretch_size=0.0)


# ---------------------------------------------------------------- 信号链
def test_lockin_response_matches_simulation():
    rng = np.random.default_rng(0)
    for tau, order in ((0.0, 1), (0.5, 1), (0.9, 1), (0.5, 2)):
        r = labsim.lockin_response(tau, order)
        f, b = labsim._lockin(rng.standard_normal((300, 2, 600)), tau, order, 3)
        assert f.std() == pytest.approx(r["noise_gain"], rel=0.02)
        assert np.mean(f[:, 1:] * f[:, :-1]) / f.var() == pytest.approx(r["lag1"], abs=0.02)
        g = np.exp(-0.5 * ((np.arange(600) - 300) / 30.0) ** 2)
        f, b = labsim._lockin(np.stack([g, g[::-1]])[None], tau, order, 3)
        x = np.arange(200) + 0.5
        centre = (300 + 0.5) / 3
        assert (x * f[0]).sum() / f[0].sum() - centre == pytest.approx(r["delay_px"], abs=0.01)        # 去程往扫描的方向拖
        assert (x * b[0]).sum() / b[0].sum() - centre == pytest.approx(-r["delay_px"], abs=0.01)       # 回程往反方向拖
    assert labsim.lockin_response(0.9)["delay_px"] == pytest.approx(0.9, abs=0.02)                    # 平均延迟就是时间常数
    assert labsim.lockin_response(labsim.tau_for_lag1(0.5))["lag1"] == pytest.approx(0.5, abs=1e-6)


def test_chain_none_is_unchanged_and_topography_is_shared(sample):
    cfg, s = sample
    a = labsim.lab_scan(s, cfg, seed=5, snr=30.0, **BASE)
    b = labsim.lab_scan(s, cfg, seed=5, snr=30.0, chain=None, **BASE)
    c = labsim.lab_scan(s, cfg, seed=5, snr=30.0, chain=dict(tau=0.8, phase=20.0, gain_sd=0.1, band=0.1), **BASE)
    for name in a["arrays"]:
        assert np.array_equal(a["arrays"][name], b["arrays"][name])
        if name.startswith("topography"):
            assert np.array_equal(a["arrays"][name], c["arrays"][name])          # 信号链用第三路随机数，形貌不变
    assert a["truth"] == b["truth"] and "chain" not in a["truth"]
    item = c["setup"]["images"][0]
    assert {"retrace", "quadrature", "quadrature_retrace"} <= set(item) and len(c["truth"]["chain"]["gain"]) == 5
    with pytest.raises(ValueError):
        labsim.lab_scan(s, cfg, seed=5, chain=dict(tua=1.0), **BASE)


def test_chain_noise_level_gain_and_band(sample):
    cfg, s = sample
    clean = labsim.lab_scan(s, cfg, seed=7, snr=1e12, chain=dict(tau=0.0, slow="mean", retrace=False), **BASE)
    m13 = labsim.lab_scan(s, cfg, seed=7, snr=1e12, **BASE)
    k = clean["setup"]["images"][2]["file"]
    assert np.allclose(clean["arrays"][k], m13["arrays"][k], atol=1e-6 * np.abs(m13["arrays"][k]).max())     # 不滤波、像素内平均：就是 M13 的取样
    noisy = labsim.lab_scan(s, cfg, seed=7, snr=20.0, chain=dict(tau=0.8), **BASE)
    quiet = clean["arrays"][k][:, :12]                                           # 离器件远的几列
    assert np.abs(quiet).max() < 1e-3 * np.abs(clean["arrays"][k]).max()
    assert noisy["arrays"][k][:, :12].std() == pytest.approx(noisy["truth"]["sigma"], rel=0.08)             # σ 是滤波以后每个像素上的
    g = labsim.lab_scan(s, cfg, seed=7, snr=1e12, chain=dict(tau=0.0, slow="mean", gain_sd=0.2), **BASE)
    ratio = [np.abs(g["arrays"][i["file"]]).max() / np.abs(clean["arrays"][i["file"]]).max() for i in g["setup"]["images"]]
    assert np.allclose(ratio, g["truth"]["chain"]["gain"], rtol=1e-6) and np.std(np.log(ratio)) > 0.05
    band = labsim.lab_scan(s, cfg, seed=7, snr=1e12, chain=dict(tau=0.0, slow="mean", band=0.15), **BASE)
    diff = band["arrays"][k] - clean["arrays"][k]
    assert diff.min() < -0.1 * clean["arrays"][k].max() and diff.max() <= 1e-9 * clean["arrays"][k].max()    # 只减不加
    cols = np.nonzero(diff.min(axis=0) < 0.5 * diff.min())[0]
    centre = clean["truth"]["centre_m"][0][0] / BASE["pixel"]
    assert (cols < centre).all() or (cols > centre).all()                        # 只在窄桥的一侧


# ---------------------------------------------------------------- 相位
def test_phase_sign_does_not_depend_on_dc_offset():
    """180° 取哪一支由信号（正的峰）定，不由整幅图的直流偏移定：偏移是峰值的 −5% 时也不翻转。"""
    rng = np.random.default_rng(31)
    y, x = np.mgrid[:60, :90]
    peak = np.exp(-0.5 * ((x - 45) / 4.0) ** 2) * (np.abs(y - 30) < 20)
    amp = np.array([0.0, 0.0, 0.3, 1.0, 0.6, 0.1, 0.0])
    th = np.deg2rad(50.0)
    for offset in (0.0, -0.05, +0.05):
        S = amp[:, None, None] * peak + offset
        X = S * np.cos(th) + rng.standard_normal(S.shape) / 30
        Y = S * np.sin(th) + rng.standard_normal(S.shape) / 30
        assert ls.phases(X, Y)["common_deg"] == pytest.approx(50.0, abs=1.5), offset
        assert ls.phases(-X, -Y)["common_deg"] == pytest.approx(50.0 - 180.0, abs=1.5), offset     # 整体反号的数据：角度差 180°


def test_phase_estimate_and_alarm(sample, tmp_path):
    cfg, s = sample
    sim = labsim.lab_scan(s, cfg, seed=11, snr=30.0, chain=dict(tau=0.8, phase=-37.0, baseline=1.0, line_offset=0.5), **BASE)
    scan, (Y, Yb) = scan_of(sim, tmp_path / "a")
    info = ls.phases(scan.stack, Y)
    assert info["common_deg"] == pytest.approx(-37.0, abs=1.0) and not info["flags"]
    scan_i, _ = ls.apply_phase(scan, Y, Yb)
    clean = labsim.lab_scan(s, cfg, seed=11, snr=1e12, chain=dict(tau=0.8), **BASE)
    k = 2
    ref = clean["arrays"][clean["setup"]["images"][k]["file"]]
    # 转完以后同相分量就是信号（差只有噪声和基线）；X 自己只有 cos(37°) 那么多。每条线先减掉自己的平均，基线和逐线的偏移就不进来
    def onto(a):
        a0, r0 = a - a.mean(axis=1, keepdims=True), ref - ref.mean(axis=1, keepdims=True)
        return np.sum(a0 * r0) / np.sum(r0**2)
    assert onto(scan_i.stack[k]) == pytest.approx(1.0, abs=0.05)
    assert onto(scan.stack[k]) == pytest.approx(np.cos(np.deg2rad(37.0)), abs=0.05)
    assert scan_i.retrace is not None and scan_i.meta["phase"]["common_deg"] == info["common_deg"]
    sim2 = labsim.lab_scan(s, cfg, seed=11, snr=30.0, chain=dict(tau=0.8, phase=-37.0, phase_spread=10.0), **BASE)
    scan2, (Y2, _) = scan_of(sim2, tmp_path / "b")
    info2 = ls.phases(scan2.stack, Y2)
    used = np.array(info2["frames_used"])
    assert info2["flags"] and used.sum() >= 3
    assert np.allclose(np.array(info2["per_frame_deg"])[used], np.array(sim2["truth"]["chain"]["phase_deg"])[used], atol=1.5)
    I, Q = ls.rotate(np.ones((2, 3, 3)), np.ones((2, 3, 3)), [45.0, -45.0])
    assert np.allclose(I[0], np.sqrt(2)) and np.allclose(Q[0], 0) and np.allclose(I[1], 0) and np.allclose(Q[1], np.sqrt(2))


def test_phase_is_not_biased_by_line_offsets():
    rng = np.random.default_rng(3)
    x = np.linspace(-1, 1, 80)
    s = np.exp(-(x / 0.2) ** 2)[None, None, :] * np.ones((3, 40, 1))
    th = np.deg2rad(20.0)
    off = rng.standard_normal((2, 3, 40, 1))                                     # 每条线一个偏移，X、Y 各自的
    X = s * np.cos(th) + 0.05 * rng.standard_normal(s.shape) + 0.5 * off[0]
    Y = s * np.sin(th) + 0.05 * rng.standard_normal(s.shape) + 0.5 * off[1]
    assert ls.phases(X, Y)["common_deg"] == pytest.approx(20.0, abs=0.5)
    assert ls.phases(X.transpose(0, 2, 1), Y.transpose(0, 2, 1), fast_axis=0)["common_deg"] == pytest.approx(20.0, abs=0.5)
    assert ls.phases(-X, -Y)["common_deg"] == pytest.approx(20.0 - 180.0, abs=0.5)                     # 信号整体是负的：角度差 180°


# ---------------------------------------------------------------- 去程和回程
def test_retrace_delay_and_combine(sample, tmp_path):
    cfg, s = sample
    for tau in (0.5, 1.5):
        sim = labsim.lab_scan(s, cfg, seed=13, snr=30.0, chain=dict(tau=tau, baseline=1.0), **BASE)
        scan, _ = scan_of(sim, tmp_path / f"t{tau}")
        d = ls.retrace_delay(scan.stack, scan.retrace)
        assert d["delay_px"] == pytest.approx(sim["truth"]["chain"]["delay_px"], rel=0.1) and not d["at_edge"]
        assert ls.retrace_delay(scan.stack.transpose(0, 2, 1), scan.retrace.transpose(0, 2, 1), fast_axis=0)["delay_px"] == pytest.approx(d["delay_px"], abs=1e-9)
    same, shift, info = ls.combine(scan, how="average")
    assert same is scan and not shift.any()
    fwd, shift, info = ls.combine(scan, how="auto", binning=1)                   # 错位 3 个像素：只用去程，延迟交给模型
    assert info["how"] == "forward" and fwd.retrace is None and np.allclose(shift[:, 1], d["delay_px"]) and not shift[:, 0].any()
    assert ls.combine(scan, how="auto", binning=8)[2]["how"] == "average"        # 合并 8 个像素以后错位不到半个像素
    back, shift_b, _ = ls.combine(scan, how="backward")
    assert np.array_equal(back.stack, scan.retrace) and np.allclose(shift_b, -shift)
    only = dataclasses.replace(scan, retrace=None)
    assert ls.combine(only, how="auto")[2]["how"] == "forward, no shift"
    with pytest.raises(ValueError):
        ls.combine(scan, how="both")


def test_delay_shift_has_the_right_sign(sample, tmp_path):
    """只用去程时，把延迟当成位移交给模型以后，信号的横向重心回到掩模的中线上；不交给模型就偏向扫描的方向。"""
    cfg, s = sample
    sim = labsim.lab_scan(s, cfg, seed=17, snr=200.0, chain=dict(tau=2.0), **BASE)
    scan, _ = scan_of(sim, tmp_path)
    tr = sim["truth"]
    geo = {"usable": True, "scale": tr["scale"], "centre_m": tr["centre_m"], "angle": tr["angle"], "width": tr["trench_width"], "flags": [], "shifts_px": tr["shifts_px"]}
    out = {}
    for how in ("forward", "forward, no shift"):
        sc_h, extra, _ = ls.combine(scan, how=how)
        scan2, shifts = lg.apply(sc_h, geo)
        res = ms.analyze(scan2, mode="frames", healing=0.86e-6, shifts=shifts + extra)
        out[how] = res["diagnostics"]["centroid_offset_px"]
    assert abs(out["forward"]) < 0.35 and abs(out["forward, no shift"]) > 1.0 and abs(out["forward, no shift"]) > 4 * abs(out["forward"])


# ---------------------------------------------------------------- 沿快轴相关的噪声
def test_correlated_noise_estimate_and_draw():
    rng = np.random.default_rng(5)
    mask = np.zeros((60, 90), bool)
    mask[:, 40:50] = True
    for phi, rho in ((0.0, 0.0), (0.5, 0.0), (0.6, 0.5)):
        e = sc.draw_noise((6, 60, 90), 2.0, rho, rng, fast_axis=1, lag1=phi)
        n = sc.estimate_noise_correlated(e, mask, fast_axis=1, margin_px=4)
        assert n["sigma"] == pytest.approx(2.0, rel=0.05) and n["lag1"] == pytest.approx(phi, abs=0.05) and n["row_fraction"] == pytest.approx(rho, abs=0.12)
        n0 = sc.estimate_noise_correlated(e.transpose(0, 2, 1), mask.T, fast_axis=0, margin_px=4)
        assert n0["lag1"] == pytest.approx(n["lag1"], abs=1e-9)
    a = sc.draw_noise((2, 5, 7), 1.0, 0.5, np.random.default_rng(1))
    b = sc.draw_noise((2, 5, 7), 1.0, 0.5, np.random.default_rng(1), lag1=0.0)
    assert np.array_equal(a, b)                                                  # 默认的那条路逐位不变
    e = sc.draw_noise((6, 60, 90), 2.0, 0.0, rng, lag1=0.6)
    white = sc.estimate_noise(e, mask, margin_px=4)
    assert white["row_fraction"] > 0.15                                          # 不考虑相关时，相关的噪声被认成逐行偏移
    given = sc.estimate_noise_correlated(e, mask, margin_px=4, phi=0.6)          # 指定相关系数：σ 和逐行偏移的修正也按它算
    assert given["lag1"] == 0.6 and given["sigma"] == pytest.approx(2.0, rel=0.05) and given["row_fraction"] < 0.12
    zero = sc.estimate_noise_correlated(e, mask, margin_px=4, phi=0.0)
    assert zero["lag1"] == 0.0 and zero["row_fraction"] == pytest.approx(white["row_fraction"], abs=0.02)


def test_correlated_solver_equals_dense_gls(sample, tmp_path):
    cfg, s = sample
    sim = labsim.lab_scan(s, cfg, seed=19, snr=30.0, **{**BASE, "pixel": 80e-9, "frames": (8, 10)})
    scan, _ = scan_of(sim, tmp_path)
    tr = sim["truth"]
    geo = {"usable": True, "scale": tr["scale"], "centre_m": tr["centre_m"], "angle": tr["angle"], "width": tr["trench_width"], "flags": [], "shifts_px": tr["shifts_px"]}
    scan2, shifts = lg.apply(scan, geo)
    # 每条扫描线加一个偏移（2σ），这样逐行偏移的那一半（Woodbury）也用得上：指定了相关系数以后，白噪声的数据估出的逐行偏移是 0
    offsets = np.random.default_rng(23).standard_normal(scan2.stack.shape[:2])[:, :, None] * 2.0 * np.nanmax(scan2.stack) / 30.0
    scan2 = dataclasses.replace(scan2, stack=scan2.stack + offsets)
    scan2 = dataclasses.replace(scan2, stack=np.where(np.arange(scan2.stack.shape[2])[None, None, :] == 30, np.nan, scan2.stack), valid=scan2.valid & (np.arange(scan2.stack.shape[2])[None, None, :] != 30))
    res = ms.analyze(scan2, mode="frames", healing=0.86e-6, refine=1, shifts=shifts, settings={"fast_correlation": 0.6}, keep=True)
    it = res["internal"]
    dec, phi, rho, fa = it["dec"], 0.6, it["rho"], it["fast_axis"]
    assert dec.phi == 0.6 and res["noise"]["lag1"] == 0.6 and rho > 0
    _, Keff, used = dec.operator(0)
    v = it["data"][0][used]
    good = np.isfinite(v)
    jj, ii = np.nonzero(used)
    line, pos = (jj, ii) if fa == 1 else (ii, jj)
    K = Keff.toarray()[good]
    C = np.where(line[good][:, None] == line[good][None, :], phi ** np.abs(pos[good][:, None] - pos[good][None, :]).astype(float), 0.0)
    cov = C + rho**2 * (line[good][:, None] == line[good][None, :])
    P = dec.lam(it["cutoff"]) * (dec.M @ sp.diags(dec.p**-2) @ dec.M).toarray()
    x = np.linalg.solve(K.T @ np.linalg.solve(cov, K) + P, K.T @ np.linalg.solve(cov, v[good]))
    dense = dec.M @ x
    assert np.allclose(it["w"][0][dec.mask], dense, rtol=1e-6, atol=1e-9 * np.abs(dense).max())


def test_explicit_options_do_not_change_defaults(sample, tmp_path):
    cfg, s = sample
    sim = labsim.lab_scan(s, cfg, seed=23, snr=30.0, chain=dict(tau=0.8, baseline=1.0), **{**BASE, "pixel": 80e-9})
    scan, _ = scan_of(sim, tmp_path)
    tr = sim["truth"]
    geo = {"usable": True, "scale": tr["scale"], "centre_m": tr["centre_m"], "angle": tr["angle"], "width": tr["trench_width"], "flags": [], "shifts_px": tr["shifts_px"]}
    scan2, shifts = lg.apply(scan, geo)
    base = ms.analyze(scan2, mode="frames", healing=0.86e-6, shifts=shifts)
    assert not {"fast_correlation", "whiten_min_row_fraction", "quiet_distance"} & set(base["settings"]) and "lag1" not in base["noise"]
    same = ms.analyze(scan2, mode="frames", healing=0.86e-6, shifts=shifts, settings={"whiten_min_row_fraction": 0.0})
    assert np.array_equal(base["w"], same["w"], equal_nan=True) and same["whitened"]
    off = ms.analyze(scan2, mode="frames", healing=0.86e-6, shifts=shifts, settings={"whiten_min_row_fraction": 50.0})
    assert not off["whitened"] and base["prepared"].fast_axis == 0               # 快轴垂直于窄桥时才有这条规则
    far = ms.analyze(scan2, mode="frames", healing=0.86e-6, shifts=shifts, settings={"quiet_distance": 0.5e-6})
    assert far["noise"]["sigma"] == pytest.approx(base["noise"]["sigma"], rel=0.2) and far["noise"]["sigma"] != base["noise"]["sigma"]
    corr = ms.analyze(scan2, mode="frames", healing=0.86e-6, shifts=shifts, settings={"fast_correlation": "estimate"}, keep=True)
    assert 0.2 < corr["noise"]["lag1"] < 0.9 and corr["noise"]["row_fraction"] < base["noise"]["row_fraction"] + 0.05
    lim = ls.null_limits(corr, n=6, seed=1)
    assert set(lim["limits"]) <= set(ls.NULL_KEYS) and "misfit_over_signal" in lim["limits"] and len(lim["null"]["misfit_over_signal"]) == 6


def test_truth_on_grid_orientation(sample, tmp_path):
    """真值按器件坐标取到模型网格上。用一张在窄桥两侧明显不对称的图来核对（信号乘上一个随 v 变号的因子）：
    细网格上的图取到模型网格上，应当就是扫描到的图；V 的符号取反（数据转置过的情形）就对不上。"""
    cfg, s = sample
    frames = (8, 10, 12)
    g = cfg.geometry()
    skew = 1.0 + 0.8 * np.tanh((g.y - g.y.mean()) / 50e-9)[:, None]
    s = {**s, "stack": s["stack"] * skew[None]}
    sim = labsim.lab_scan(s, cfg, seed=29, snr=1e9, **{**BASE, "pixel": 37.5e-9, "frames": frames})
    scan, _ = scan_of(sim, tmp_path)
    tr = sim["truth"]
    geo = {"usable": True, "scale": tr["scale"], "centre_m": tr["centre_m"], "angle": tr["angle"], "width": tr["trench_width"], "flags": [], "shifts_px": tr["shifts_px"]}
    scan2, shifts = lg.apply(scan, geo)
    res = ms.analyze(scan2, mode="frames", healing=0.862e-6, refine=1, shifts=shifts)
    assert res["prepared"].transposed and res["grid"]["U"].shape == scan2.stack.shape[1:]
    wrong = dict(res, prepared=dataclasses.replace(res["prepared"], transposed=False))
    err = []
    for r in (res, wrong):
        d2 = s2 = 0.0
        for k, f in enumerate(frames):
            t = labsim.truth_on_grid(s["stack"][f].astype(float), cfg, r, fill=0.0)
            d2, s2 = d2 + float(((scan2.stack[k] - t) ** 2).sum()), s2 + float((scan2.stack[k] ** 2).sum())
        err.append(np.sqrt(d2 / s2))
    assert err[0] < 0.12 and err[1] > 5 * err[0], err
    tc = np.where(cfg.geometry().mask, s["tc"], np.nan)
    zone = labsim.truth_on_grid(np.zeros(tc.shape, bool), cfg, res, fill=True)
    assert zone.dtype == bool and zone.any() and not zone[np.isfinite(labsim.truth_on_grid(tc, cfg, res))].any()

"""M8 的测试：数据文件夹的读写、温度校准、配准、在数据网格上建掩模、计算域、演示数据的端到端分析。"""
import numpy as np
import pytest
import yaml
from scipy.io import savemat
from scipy.ndimage import gaussian_filter
from scipy.special import expit

from boson.geometry import Geometry, bowtie_geometry
from boson.inverse import baselines as bl
from boson.inverse import measured as ms
from boson.inverse import selfcal as sc
from boson.inverse import synth
from boson.params import load_config
from boson.thermal import healing_length

DESIGN = {"bridge_length": 1.2e-6, "bridge_width": 0.2e-6, "taper_slope": 0.6, "taper_length": 0.6e-6}
TEMPS = tuple(np.round(np.arange(7.90, 8.501, 0.05), 4))


def _setup(images, **over):
    base = {"label": "SYNTHETIC", "source": "test", "pixel": [25e-9, 25e-9], "fast_axis": "x", "unit": "V", "temperature": {"calibrated": True},
            "images": images, "device": {"design": dict(DESIGN), "centre": [1.2e-6, 0.3e-6], "angle": 0.0}}
    base.update(over)
    return base


def test_temperature_calibration_follows_the_paper_formula():
    """T = (T_raw^α + ΔT^α)^(1/α)，α = 1.398，ΔT = 5.224 K；逆函数还原。"""
    t = ms.calibrate_temperature([0.0, 4.0, 6.0])
    assert np.isclose(t[0], 5.224, rtol=1e-12, atol=0)
    assert np.isclose(t[1], (4.0**1.398 + 5.224**1.398) ** (1 / 1.398), rtol=1e-12, atol=0) and 7.5 < t[1] < 7.7
    assert np.allclose(ms.raw_temperature(ms.calibrate_temperature([3.0, 5.5, 8.0])), [3.0, 5.5, 8.0], rtol=1e-12, atol=0)


def test_folder_round_trip_in_every_supported_format(tmp_path):
    """.npy、文本矩阵、.gsf、.mat 四种格式读回来都是写进去的数；scale、温度校准、同温度的图取平均、valid 掩模都起作用。"""
    rng = np.random.default_rng(0)
    a = [rng.standard_normal((24, 96)) for _ in range(5)]
    a[1][3, :] = np.nan                                                # 缺一行
    valid = np.ones((24, 96), bool)
    valid[10:12, 40:44] = False
    arrays = {"a.npy": a[0], "b.txt": a[1], "c.gsf": a[2], "d.csv": a[3], "e.npy": a[4], "v.npy": valid, "topo.npy": a[0]}
    images = [{"temperature": 8.1, "file": "a.npy", "topography": "topo.npy"}, {"temperature": 7.9, "file": "b.txt", "topography": "topo.npy"},
              {"temperature": 8.0, "file": "c.gsf", "valid": "v.npy", "topography": "topo.npy"}, {"temperature": 8.2, "file": "d.csv", "topography": "topo.npy"},
              {"temperature": 8.2, "file": "e.npy", "topography": "topo.npy"}, {"temperature": 8.3, "file": "f.mat", "variable": "signal", "topography": "topo.npy"}]
    ms.save_scan(tmp_path, _setup(images, scale=0.5, bias_current=1e-5), arrays)
    savemat(tmp_path / "f.mat", {"signal": a[0] + 1.0, "other": a[1]})
    scan = ms.load_scan(tmp_path)
    assert np.allclose(scan.temps, [7.9, 8.0, 8.1, 8.2, 8.3], rtol=0, atol=1e-12) and scan.stack.shape == (5, 24, 96)
    assert np.allclose(scan.stack[2], 0.5 * a[0], rtol=1e-12, atol=0)                               # npy
    assert np.allclose(scan.stack[0][scan.valid[0]], 0.5 * a[1][np.isfinite(a[1])], rtol=1e-12, atol=0) and not scan.valid[0][3].any()   # 文本，缺行
    assert np.allclose(scan.stack[1][valid], 0.5 * a[2][valid].astype("f4"), rtol=1e-6, atol=0) and not scan.valid[1][10, 40]             # gsf 是 32 位
    assert np.allclose(scan.stack[3], 0.25 * (a[3] + a[4]), rtol=1e-12, atol=0)                     # 同一个温度的两幅取平均
    assert np.allclose(scan.stack[4], 0.5 * (a[0] + 1.0), rtol=1e-12, atol=0)                       # mat
    assert scan.meta["bias_current"] == 1e-5 and scan.topo.shape == (5, 24, 96) and scan.fast_axis == "x"
    setup = yaml.safe_load((tmp_path / "setup.yaml").read_text())
    setup["temperature"]["calibrated"] = False
    (tmp_path / "setup.yaml").write_text(yaml.safe_dump(setup))
    assert np.allclose(ms.load_scan(tmp_path).temps, ms.calibrate_temperature([7.9, 8.0, 8.1, 8.2, 8.3]), rtol=1e-12, atol=0)


@pytest.mark.parametrize("change, message", [
    (lambda s: s.pop("fast_axis"), "fast_axis"), (lambda s: s.update(fast_axis=None), "fast_axis"), (lambda s: s.pop("pixel"), "pixel"),
    (lambda s: s.pop("label"), "label"), (lambda s: s.update(label="real"), "label"), (lambda s: s["temperature"].pop("calibrated"), "calibrated"),
    (lambda s: s.pop("device"), "device"), (lambda s: s["device"]["design"].pop("bridge_width"), "bridge_width"), (lambda s: s.update(pixel=[25.0, 25.0]), "单位是 m"),
    (lambda s: s["images"][0].pop("temperature"), "temperature"), (lambda s: s["images"][0].update(file="missing.npy"), "missing.npy"),
    (lambda s: s["device"].update(outline="o.csv"), "design"), (lambda s: s.pop("unit"), "unit")])
def test_missing_metadata_is_reported_clearly(tmp_path, change, message):
    """缺了分析必需的元数据就报错，错误信息里点出缺的是哪一项。"""
    a = np.zeros((24, 96))
    setup = _setup([{"temperature": 8.0, "file": "a.npy"}, {"temperature": 8.1, "file": "b.npy"}])
    change(setup)
    ms.save_scan(tmp_path, setup, {"a.npy": a, "b.npy": a})
    with pytest.raises((ValueError, FileNotFoundError), match=message):
        ms.load_scan(tmp_path)


def test_digitized_data_may_omit_the_fast_axis(tmp_path):
    """数字化的图不知道快轴：允许写 null，但必须写明来源。"""
    a = np.zeros((24, 96))
    images = [{"temperature": 8.0, "file": "a.npy"}, {"temperature": 8.1, "file": "b.npy"}]
    ms.save_scan(tmp_path, _setup(images, label="digitized", fast_axis=None, source="Fig. X, digitized"), {"a.npy": a, "b.npy": a})
    assert ms.load_scan(tmp_path).fast_axis is None
    setup = _setup(images, label="digitized", fast_axis=None)
    setup.pop("source")
    ms.save_scan(tmp_path, setup, {})
    with pytest.raises(ValueError, match="source"):
        ms.load_scan(tmp_path)


def _feature_image(shape, rng):
    """有边缘、有缓变背景的图（像一幅形貌图）：一个平滑过的领结加几个圆斑。"""
    ny, nx = shape
    Y, X = np.mgrid[:ny, :nx]
    img = (np.abs(Y - ny / 2) < 4 + 0.3 * np.clip(np.abs(X - nx / 2) - 20, 0, None)).astype(float)
    for _ in range(4):
        img += 0.5 * np.exp(-((X - rng.uniform(10, nx - 10)) ** 2 + (Y - rng.uniform(5, ny - 5)) ** 2) / 8.0)
    return gaussian_filter(img, 1.2)


def test_registration_recovers_subpixel_shifts():
    """亚像素位移还原到 0.1 个像素以内：平滑的图用傅里叶相移平移已知的量（另加噪声），再配准。"""
    rng = np.random.default_rng(3)
    ref = _feature_image((64, 160), rng)
    ky, kx = np.fft.fftfreq(64)[:, None], np.fft.fftfreq(160)[None, :]
    for dy, dx in ((0.0, 0.0), (0.3, -0.7), (-1.4, 2.25), (3.5, -4.5), (0.05, 0.45)):
        moved = np.fft.ifft2(np.fft.fft2(ref) * np.exp(-2j * np.pi * (ky * dy + kx * dx))).real
        est = ms.register(ref + 0.01 * rng.standard_normal(ref.shape), moved + 0.01 * rng.standard_normal(ref.shape))
        assert abs(est[0] - dy) < 0.1 and abs(est[1] - dx) < 0.1, (dy, dx, est)
    # 整数平移（裁剪出来的窗口，不是周期的）也对
    big = _feature_image((80, 200), rng)
    est = ms.register(big[8:72, 20:180], big[5:69, 24:184])
    assert abs(est[0] - 3) < 0.1 and abs(est[1] + 4) < 0.1


def test_integer_alignment_minimises_the_residual():
    """整数对齐以后剩下的偏差小于半个像素；位移一半是整数、一半是半整数时正好是 ±0.25；参考图不动；
    位移本来就接近整数时不多挪一个像素。平移数组不插值。"""
    whole, rest, mean = ms.integer_alignment(np.array([[0.0, 0.0], [0.05, -0.04], [0.1, 0.02], [0.15, 0.0], [1e-13, -1e-13]]))
    assert not whole.any() and np.abs(mean).max() < 0.1
    whole, rest, _ = ms.integer_alignment(np.array([[0.0, 0.0], [2.6, -1.4], [-0.6, 0.4]]))
    assert np.array_equal(whole[0], [0, 0]) and whole[1][0] == 3 and np.abs(rest).max() < 0.5
    s = np.array([[0.0, 0.0], [0.5, -1.5], [1.0, 2.0], [-0.5, 0.5], [1.5, -0.5]])
    whole, rest, mean = ms.integer_alignment(s)
    assert np.abs(rest).max() < 0.5 and np.allclose(s, whole + rest + mean, rtol=0, atol=1e-12) and np.allclose(rest.mean(axis=0), 0, rtol=0, atol=1e-12)
    whole, rest, mean = ms.integer_alignment(np.array([[0.0, 0.2], [0.5, 0.7], [1.0, 1.2], [1.5, 1.7]]))
    assert np.allclose(np.abs(rest), 0.25, rtol=0, atol=1e-9)
    whole, rest, mean = ms.integer_alignment(np.array([[0.48, 0.0], [0.52, 0.0], [-0.49, 0.0]]) + 3.0)          # 位移都在半整数附近：不能被舍入拆开
    assert np.abs(rest).max() < 0.03
    a = np.arange(20.0).reshape(4, 5)
    out = ms.shift_frame(a, (1, -2), np.nan)                            # 内容往上移 1 行、往右移 2 列
    assert np.array_equal(out[:3, 2:], a[1:, :3]) and np.isnan(out[3]).all() and np.isnan(out[:, :2]).all()


def test_mask_on_the_data_grid_matches_the_design():
    """不转、居中时与 geometry.bowtie_geometry 逐像素相同；转一个角度、挪一个亚像素以后，与解析轮廓的差不超过 1 个像素。"""
    h = 25e-9
    g = bowtie_geometry(h, 1.2e-6, 0.2e-6, 0.6e-6, 0.6, 0.0, 0.0)
    ny, nx = g.mask.shape
    mask = ms.film_mask((ny, nx), (h, h), {"design": DESIGN}, (nx * h / 2, ny * h / 2), 0.0)
    assert np.array_equal(mask, g.mask)
    # 转 20°、中心挪 (0.37, −0.21) 个像素：掩模的边界像素到解析边界的距离不超过一个像素的对角线的一半再加一个像素
    shape, centre, angle = (120, 160), (80.37 * h, 59.79 * h), 20.0
    mask = ms.film_mask(shape, (h, h), {"design": DESIGN}, centre, angle)
    U, V = ms.device_coordinates(shape, (h, h), centre, angle)
    half = DESIGN["bridge_width"] / 2 + DESIGN["taper_slope"] / 2 * np.clip(np.abs(U) - DESIGN["bridge_length"] / 2, 0, None)
    inside = (np.abs(U) < DESIGN["bridge_length"] / 2 + DESIGN["taper_length"])
    signed = (half - np.abs(V)) / h                                     # 到上下边界的距离（像素），薄膜里为正
    assert not (mask & inside & (signed < -1e-9)).any() and not (~mask & inside & (signed > 1e-9)).any()
    assert mask.sum() > 0.9 * g.mask.sum() and abs(mask.sum() - g.mask.sum()) < 0.03 * g.mask.sum()     # 面积不随转动变
    # 轮廓多边形给出同样的掩模
    b, t, w, s = DESIGN["bridge_length"] / 2, DESIGN["taper_length"], DESIGN["bridge_width"] / 2, DESIGN["taper_slope"] / 2
    poly = np.array([(-b - t, -w - s * t), (-b, -w), (b, -w), (b + t, -w - s * t), (b + t, w + s * t), (b, w), (-b, w), (-b - t, w + s * t)])
    assert np.array_equal(ms.film_mask(shape, (h, h), {"outline_vertices": poly}, centre, angle), mask)


def test_computational_domain_extends_beyond_the_scan_window():
    """计算域是薄膜的外接矩形：窗口比器件短时，薄膜伸出窗口的部分也在计算域里；embed 和 extract 互逆。"""
    h = 25e-9
    full = bowtie_geometry(h, 1.2e-6, 0.2e-6, 0.6e-6, 0.6, 0.0, 0.0)
    ny, nx = full.mask.shape                                            # 96 列
    shape, centre = (ny + 10, 60), (30 * h, (ny + 10) * h / 2)          # 窗口：只有中间 60 列，上下各多 5 行衬底
    geom, (oy, ox) = ms.scan_geometry(shape, h, {"design": DESIGN}, centre, 0.0, pad=1.0e-6)
    film = full.mask[full.mask.any(axis=1)]                             # bowtie_geometry 的网格上下各有一行空的
    assert np.array_equal(geom.mask, film) and (oy, ox) == (-6, 18)
    assert np.array_equal(ms.extract(geom.mask, shape, (oy, ox), False), ms.film_mask(shape, (h, h), {"design": DESIGN}, centre, 0.0))
    a = np.random.default_rng(0).standard_normal((3, *shape))
    back = ms.extract(ms.embed(a, geom.mask.shape, (oy, ox), 0.0), shape, (oy, ox), np.nan)
    assert np.array_equal(back[:, 6:-6], a[:, 6:-6]) and np.isnan(back[:, :6]).all()
    # 展宽段不写长度时一直伸到 pad
    open_design = {k: v for k, v in DESIGN.items() if k != "taper_length"}
    geom2, (oy2, ox2) = ms.scan_geometry(shape, h, {"design": open_design}, centre, 0.0, pad=1.0e-6)
    assert geom2.mask.shape[1] == 60 + 2 * 40 and ox2 == 40 and geom2.mask[:, 0].any() and geom2.mask[:, -1].any()
    with pytest.raises(ValueError, match="没有薄膜"):
        ms.scan_geometry(shape, h, {"design": DESIGN}, (30 * h, 5.0e-6), 0.0, pad=0.5e-6)


def test_binning_keeps_only_complete_pixels():
    a = np.arange(48.0).reshape(1, 6, 8)
    valid = np.ones((1, 6, 8), bool)
    valid[0, 0, 0] = False
    out, ok = ms.bin_pixels(a, valid, 2, 2)
    assert out.shape == (1, 3, 4) and not ok[0, 0, 0] and np.isnan(out[0, 0, 0]) and np.isclose(out[0, 1, 1], np.mean([18, 19, 26, 27]), rtol=1e-12, atol=0)


@pytest.fixture(scope="module")
def small():
    """缩短的器件上由 blur 生成的一个"样本"：窄桥 8.15 K、展宽段 8.35 K，中间有一个 0.1 K 的凹陷。"""
    cfg = synth.SynthConfig(taper_length=0.6e-6, temperatures=TEMPS)
    film = synth.wp4_film(load_config())
    g = cfg.geometry()
    L = healing_length(film)
    dec = bl.ThermalDeconvolver(g, L, cfg.tip_radius)
    X, Y = np.meshgrid(g.x - g.x.mean(), g.y - g.y.mean())
    tc = np.where(np.abs(X) < cfg.bridge_length / 2, 8.15, 8.35) - 0.1 * np.exp(-((X - 0.2e-6) ** 2 + Y**2) / (2 * (80e-9) ** 2))
    f = expit((np.array(TEMPS)[:, None, None] - tc) / 0.02)
    p = np.zeros(g.mask.shape)
    p[g.mask] = dec.p
    w = p * f * (1 - f)
    K_full = ms.tip_operator_full(g, cfg.tip_radius)                    # 衬底上针尖够得着薄膜的像素也有信号，与 WP1 的正向模型一样
    stack = np.stack([(K_full @ dec._factor(None).solve(w[k][g.mask])).reshape(g.mask.shape) for k in range(len(TEMPS))])
    return {"cfg": cfg, "g": g, "L": L, "dec": dec, "tc": tc, "w": w, "sample": {"stack": stack, "tc": tc}}


def test_demo_on_the_original_grid_reproduces_the_m7_pipeline(small, tmp_path):
    """不合并、不漂移、不裁剪、给定热化长度时，读文件夹再分析的结果与直接调 M7 的函数相同
    （模型网格等于数据网格、亚像素位移为零时，取样的反卷积就是 ThermalDeconvolver）。"""
    cfg, g = small["cfg"], small["g"]
    info = ms.demo_scan(tmp_path, small["sample"], cfg, snr=30.0, binning=1, drift=0, drop=(), missing_rows=0, crop_half=None, seed=1)
    scan = ms.load_scan(tmp_path)
    assert scan.label == "SYNTHETIC" and np.allclose(scan.temps, TEMPS, rtol=0, atol=1e-9)      # 存的是温度计读数，读进来换回样品温度
    res = ms.analyze(scan, healing=small["L"])
    p = res["prepared"]
    rows = np.nonzero(g.mask.any(axis=1))[0]                            # 薄膜的外接矩形：去掉上下空的行
    film = g.mask[rows[0]:rows[-1] + 1]
    model = res["geom"].mask                                            # 计算域在外接矩形上下各多留了几行空的格点
    assert res["refine"] == 1 and np.array_equal(model[model.any(axis=1)], film) and res["flags"] == [] and res["healing"]["from"] == "given"
    assert np.abs(res["model_shift_px"]).max() == 0 and res["prior"] == "potential flow"
    j0 = info["extra"] - info["window"][0] + rows[0]                    # 薄膜的第一行在窗口里的行号
    crop = lambda a: a[..., j0:j0 + film.shape[0], :]
    noise = sc.estimate_noise(scan.stack, p.mask, margin_px=6)
    assert np.isclose(noise["sigma"], res["noise"]["sigma"], rtol=1e-12, atol=0) and abs(noise["sigma"] / info["sigma"] - 1) < 0.05
    dec = bl.ThermalDeconvolver(Geometry(g.h, film, np.zeros(film.shape)), small["L"], cfg.tip_radius)
    cuts, temps, rho = np.array(ms.DEFAULTS["cutoffs"]), np.array(TEMPS), noise["row_fraction"]
    roi = film & (np.abs(g.x - g.x.mean())[None, :] < ms.DEFAULTS["roi_half"])
    rng = np.random.default_rng(0)                                      # 与 analyze 里一样：噪声按数据网格的形状生成
    extra = [sc.draw_noise(scan.stack.shape, noise["sigma"], rho, rng) for _ in range(2)]
    curve, maps = [], []
    for c in cuts:
        base = sc.tc_map(dec, crop(scan.stack), temps, c, rho)
        curve.append(np.mean([np.sqrt(np.mean((sc.tc_map(dec, crop(scan.stack + e), temps, c, rho) - base)[roi] ** 2)) for e in extra]))
        maps.append(base)
    k = sc.choose_cutoff(cuts, np.array(curve), 0.5 * 0.05)
    assert res["cutoff"]["used_m"] == cuts[k] and np.allclose(res["cutoff"]["stability_K"], curve, rtol=1e-6, atol=0)
    assert np.allclose(crop(res["tc"])[film], maps[k][film], rtol=0, atol=1e-6)
    w = dec.deconvolve(crop(scan.stack), cuts[k], row_fraction=rho)
    assert np.allclose(crop(res["w"])[:, film], w[:, film], rtol=1e-6, atol=1e-9 * np.abs(w).max())
    truth = ms.demo_truth(small["tc"], g.mask, info, res)
    u = res["grid"]["U"]
    core = np.isfinite(truth) & (np.abs(u) < 0.4e-6) & (np.abs(u - 0.2e-6) > 0.25e-6)           # 窄桥内部，避开凹陷
    assert np.sqrt(np.mean((res["tc"] - truth)[core] ** 2)) < 0.02


def test_sampling_operator_averages_the_model_over_each_data_pixel(small):
    """取样矩阵：数据像素的值是它盖住的模型格点上信号的平均；位移半个数据像素（一个模型像素）时就是错开一格再平均。"""
    A = ms.overlap_matrix(4, 10, 1.0, 2).toarray()
    assert np.allclose(A[0], [0, 0.5, 0.5, 0, 0, 0, 0, 0, 0, 0]) and np.allclose(A[3], [0, 0, 0, 0, 0, 0, 0, 0.5, 0.5, 0])
    A = ms.overlap_matrix(3, 6, -0.25, 2).toarray()                     # 带小数的起点：按重叠的长度加权；落在网格外的部分不计
    assert np.allclose(A[0], [0.5, 0.375, 0, 0, 0, 0]) and np.allclose(A[1], [0, 0.125, 0.5, 0.375, 0, 0])
    g, cfg, dec0 = small["g"], small["cfg"], small["dec"]
    ny, nx = g.mask.shape
    w = np.zeros((2, ny, nx))
    w[:, g.mask] = np.random.default_rng(0).random((2, g.n))
    fine = dec0.blur(w)                                                 # 细网格上的信号（只在薄膜像素上有）
    K_full = ms.tip_operator_full(g, cfg.tip_radius)
    assert abs(K_full[g.mask.ravel()] - dec0.K).max() < 1e-15            # 薄膜格点对应的行就是原来的针尖核
    full = np.stack([(K_full @ dec0._factor(None).solve(w[k][g.mask])).reshape(ny, nx) for k in range(2)])   # 含薄膜之外针尖够得着的格点
    assert np.allclose(full[:, g.mask], fine[:, g.mask], rtol=1e-12, atol=0)
    shifts = np.array([[0.0, 0.0], [0.5, -0.5]])                        # 第二幅图：图样往下、往左各移半个数据像素
    dec = ms.SampledDeconvolver(dec0, g, cfg.tip_radius, (ny // 2, nx // 2), 2, (0, 0), shifts)
    out = dec.blur(w)
    used0, used1 = dec.operator(0)[2], dec.operator(1)[2]
    binned = full[0].reshape(ny // 2, 2, nx // 2, 2).mean(axis=(1, 3))
    assert np.allclose(out[0][used0], binned[used0], rtol=1e-12, atol=0) and np.isnan(out[0][~used0]).all()
    moved = np.zeros((ny + 2, nx + 2))
    moved[2:, :-2] = full[1]                                            # 把细网格上的信号往下移一格、往左移一格（左边多垫一列，等价）
    moved = moved[1:-1, 1:-1].reshape(ny // 2, 2, nx // 2, 2).mean(axis=(1, 3))
    inner = used1.copy()
    inner[[0, -1]] = False
    inner[:, [0, -1]] = False
    assert np.allclose(out[1][inner], moved[inner], rtol=1e-12, atol=0)


def test_subpixel_drift_is_handled_by_the_model_not_by_resampling(small, tmp_path):
    """50 nm 像素、各幅图之间差半个像素：模型按各幅图的位移取样时窄桥里的误差，明显小于把位移当成零（只按整数像素对齐）时的。"""
    cfg, g = small["cfg"], small["g"]
    info = ms.demo_scan(tmp_path, small["sample"], cfg, snr=100.0, drop=(), crop_half=1.05e-6, missing_rows=0, seed=5)
    scan = ms.load_scan(tmp_path)
    err = {}
    for name, kw in (("sampled", {}), ("integer", dict(refine=1, settings={"quantum": 1e9}))):
        res = ms.analyze(scan, healing=small["L"], cutoff=85e-9, **kw)
        truth = ms.demo_truth(small["tc"], g.mask, info, res)
        u = res["grid"]["U"]
        core = np.isfinite(truth) & np.isfinite(res["tc"]) & (np.abs(u) < 0.4e-6) & (np.abs(u - 0.2e-6) > 0.25e-6)
        err[name] = np.sqrt(np.mean((res["tc"] - truth)[core] ** 2))
        if name == "sampled":
            assert res["refine"] == 2 and res["grid"]["h"] == 25e-9 and len({tuple(s) for s in res["model_shift_px"]}) > 1 and res["flags"] == []
            assert res["diagnostics"]["unmodelled_shift_max_px"] < 0.13 and abs(res["diagnostics"]["centroid_offset_px"]) < 0.3
        else:
            assert any("没有算进模型" in f for f in res["flags"])
    assert err["sampled"] < 0.012 and err["integer"] > 1.5 * err["sampled"], err


def test_demo_with_drift_binning_and_missing_rows_runs_end_to_end(small, tmp_path):
    """演示数据（漂移、合并像素、不等间隔的温度、缺行）：位移从形貌里找回来，对齐后的偏差小于半个像素，Tc 图合理。"""
    cfg, g = small["cfg"], small["g"]
    info = ms.demo_scan(tmp_path, small["sample"], cfg, snr=50.0, drop=(2, 11), crop_half=1.05e-6, seed=2)
    scan = ms.load_scan(tmp_path)
    assert scan.pixel == (50e-9, 50e-9) and len(scan.temps) == len(TEMPS) - 2 and (~scan.valid).any() and len(set(np.round(np.diff(scan.temps), 4))) > 1
    res = ms.analyze(scan, healing=small["L"])
    p = res["prepared"]
    true = np.array(info["true_shifts_px"])
    assert np.abs(np.array(p.registration["shifts_px"]) - (true - true[0])).max() < 0.15
    assert p.registration["rest_spread_px"] < 0.5 and p.registration["centre_from"] == "topography" and np.array_equal(p.registration["applied_px"][0], [0, 0])
    at_ref = np.array(info["centre_without_drift_m"]) / p.h + true[0][::-1]                    # 参考图里窄桥中心的真实位置（数据像素）
    assert np.abs(np.array(p.reference) / p.h - at_ref).max() < 0.15
    assert res["refine"] == 2 and res["tc"].shape == (2 * p.mask.shape[0], 2 * p.mask.shape[1])          # 结果在加密一倍的模型网格上
    assert res["geom"].mask.shape[1] > res["tc"].shape[1]               # 计算域比窗口长：薄膜伸出窗口的部分算进去了
    truth = ms.demo_truth(small["tc"], g.mask, info, res)
    u = res["grid"]["U"]
    core = np.isfinite(truth) & np.isfinite(res["tc"]) & (np.abs(u) < 0.4e-6) & (np.abs(u - 0.2e-6) > 0.25e-6)
    lead = np.isfinite(truth) & np.isfinite(res["tc"]) & (np.abs(u) > 0.75e-6)
    assert np.sqrt(np.mean((res["tc"] - truth)[core] ** 2)) < 0.012 and np.sqrt(np.mean((res["tc"] - truth)[lead] ** 2)) < 0.03
    out = ms.summary(res)
    import json
    assert json.loads(json.dumps(out))["label"] == "SYNTHETIC" and out["mode"] == "tc" and out["tc_K"]["median_in_roi"] > 8.0


def test_wrong_mask_position_and_wrong_healing_length_are_flagged(small, tmp_path):
    """故意把掩模横移两个像素、或者把热化长度写成 2 倍：诊断量报出来；都给对的时候不报。"""
    cfg = small["cfg"]
    kw = dict(snr=50.0, drop=(), crop_half=0.9e-6, seed=3, topography=False, give_centre=True, drift=0, missing_rows=0)
    ms.demo_scan(tmp_path, small["sample"], cfg, **kw)
    assert ms.analyze(ms.load_scan(tmp_path), healing=small["L"])["flags"] == []
    setup = yaml.safe_load((tmp_path / "setup.yaml").read_text())
    setup["device"]["centre"][1] += 2 * setup["pixel"][1]
    (tmp_path / "setup.yaml").write_text(yaml.safe_dump(setup))
    res = ms.analyze(ms.load_scan(tmp_path), healing=small["L"])
    assert abs(res["diagnostics"]["centroid_offset_px"] + 2) < 0.7 and any("device.centre" in f for f in res["flags"])
    ms.demo_scan(tmp_path, small["sample"], cfg, **kw)
    res = ms.analyze(ms.load_scan(tmp_path), healing=2 * small["L"])
    assert any("热化长度" in f for f in res["flags"])


def test_shifts_given_by_the_caller_stand_in_for_the_topography(small, tmp_path):
    """没有形貌通道而各幅图有漂移：把各幅图的位移交给 analyze，窄桥里的误差明显小于不校正时的，也没有报警；位移的形状不对就报错。"""
    cfg, g = small["cfg"], small["g"]
    info = ms.demo_scan(tmp_path, small["sample"], cfg, snr=100.0, drop=(), crop_half=1.05e-6, missing_rows=0, seed=5, topography=False, give_centre=True)
    scan = ms.load_scan(tmp_path)
    true = np.array(info["true_shifts_px"], float)                      # 各幅图的图样相对 device.centre 所指位置的位移（数据像素）
    assert scan.topo is None and np.abs(true).max() >= 1.0
    err = {}
    for name, shifts in (("given", true), ("ignored", None)):
        res = ms.analyze(scan, healing=small["L"], cutoff=85e-9, shifts=shifts)
        truth = ms.demo_truth(small["tc"], g.mask, info, res)
        u = res["grid"]["U"]
        core = np.isfinite(truth) & np.isfinite(res["tc"]) & (np.abs(u) < 0.4e-6) & (np.abs(u - 0.2e-6) > 0.25e-6)
        err[name] = np.sqrt(np.mean((res["tc"] - truth)[core] ** 2))
        reg = res["prepared"].registration
        if name == "given":
            assert "given by the caller" in reg["method"] and np.allclose(reg["shifts_px"], true) and res["flags"] == []
            assert np.abs(np.array(reg["rest_px"]) - (true - np.array(reg["applied_px"]))).max() < 1e-12
            assert any("调用者给的" in note for note in res["notes"])
        else:
            assert reg["method"] == "none" and res["flags"]             # 不校正：诊断量报警
    assert err["given"] < 0.02 and err["ignored"] > 1.5 * err["given"]
    with pytest.raises(ValueError, match="shifts"):
        ms.analyze(scan, healing=small["L"], cutoff=85e-9, shifts=true[:-1])


def test_sparse_temperatures_fall_back_to_frame_by_frame_deconvolution(small, tmp_path):
    """温度间隔超过 4 个转变宽度时不出 Tc 图，只给每幅图的灵敏度图和每个像素转变温度所在的区间。"""
    cfg = small["cfg"]
    ms.demo_scan(tmp_path, small["sample"], cfg, snr=50.0, binning=1, drift=0, drop=(1, 2, 4, 5, 7, 8, 10, 11), missing_rows=0, crop_half=None, seed=4)
    scan = ms.load_scan(tmp_path)
    res = ms.analyze(scan, healing=small["L"])
    assert res["mode"] == "frames" and "tc" not in res and res["w"].shape == scan.stack.shape
    lo, hi = res["interval"]
    u = res["grid"]["U"]
    inside = res["grid"]["mask"] & (np.abs(u) < 0.3e-6) & (np.abs(u - 0.2e-6) > 0.25e-6)
    assert np.all(lo[inside] <= 8.15 + 1e-9) and np.all(hi[inside] >= 8.15 - 1e-9) and np.all((hi - lo)[inside] <= 0.3 + 1e-9)
    assert np.allclose(res["peak_frame_temperature"][inside], 8.20, rtol=0, atol=1e-9)          # 留下的温度是 7.90、8.05、8.20、8.35、8.50
    # 最热的一幅图低于展宽段的 Tc（8.35 K）时，那里的区间上端是开的；没有任何转变的数据不给区间
    ms.demo_scan(tmp_path / "b", small["sample"], cfg, snr=50.0, binning=1, drift=0, drop=(1, 2, 4, 5, 7, 9, 10, 11, 12), missing_rows=0, crop_half=None, seed=4)
    res = ms.analyze(ms.load_scan(tmp_path / "b"), healing=small["L"])                          # 7.90、8.05、8.20、8.30
    lo, hi = res["interval"]
    lead = res["grid"]["mask"] & (np.abs(res["grid"]["U"]) > 0.8e-6)
    assert res["mode"] == "frames" and np.isnan(hi[lead]).mean() > 0.9 and np.allclose(lo[lead][np.isfinite(lo[lead])], 8.20, rtol=0, atol=1e-9)
    assert res["frames_summary"]["peak_in_last_frame"] > 0.5 * lead.sum() and any("最热的一幅图" in n for n in res["notes"])
    quiet = {**small["sample"], "stack": 1e-6 * small["sample"]["stack"]}                       # 信号小到只剩噪声
    ms.demo_scan(tmp_path / "c", quiet, cfg, snr=1e-4, binning=1, drift=0, drop=(1, 2, 4, 5, 7, 8, 10, 11), missing_rows=0, crop_half=None, seed=4)
    res = ms.analyze(ms.load_scan(tmp_path / "c"), healing=small["L"])
    assert np.isfinite(res["interval"][0]).mean() < 0.05 and res["frames_summary"]["without_clear_peak"] > 0.9 * res["frames_summary"]["cells_in_window"]


def test_vertical_bridge_is_handled_by_transposing(small, tmp_path):
    """窄桥沿图的 y 方向（angle = 90°）时整体转置再分析：结果等于原来的结果转置；快轴跟着换。"""
    cfg = small["cfg"]
    ms.demo_scan(tmp_path / "a", small["sample"], cfg, snr=50.0, binning=1, drift=0, drop=(), missing_rows=0, crop_half=None, seed=6, topography=False, give_centre=True)
    setup = yaml.safe_load((tmp_path / "a" / "setup.yaml").read_text())
    arrays = {item["file"]: np.load(tmp_path / "a" / item["file"]).T for item in setup["images"]}
    setup["fast_axis"], setup["device"]["angle"] = "y", 90.0
    setup["device"]["centre"] = setup["device"]["centre"][::-1]
    ms.save_scan(tmp_path / "b", setup, arrays)
    a = ms.analyze(ms.load_scan(tmp_path / "a"), healing=small["L"], cutoff=85e-9)
    b = ms.analyze(ms.load_scan(tmp_path / "b"), healing=small["L"], cutoff=85e-9)
    assert b["prepared"].transposed and not a["prepared"].transposed and b["prepared"].fast_axis == 1 and b["whitened"]
    assert b["tc"].shape == a["tc"].T.shape and np.allclose(a["tc"].T, b["tc"], rtol=0, atol=1e-9, equal_nan=True)      # 输出转回了输入的取向
    assert np.isclose(a["noise"]["row_fraction"], b["noise"]["row_fraction"], rtol=1e-9, atol=0)
    assert np.allclose(a["grid"]["U"].T, b["grid"]["U"], rtol=0, atol=1e-12) and a["grid"]["centre_m"] == b["grid"]["centre_m"][::-1]


def test_model_lines_up_with_every_frame_of_drifting_data(small, tmp_path):
    """几乎没有噪声的演示数据（50 nm 像素、各幅图差半个像素）：模型按各幅图的位移取样以后，Tc 的方均根误差只有几 mK，
    拟合没解释掉的信号不到 3%。位移的符号、器件位置的换算有一处反了，误差会到几十到一百 mK。"""
    cfg, g = small["cfg"], small["g"]
    for seed in (7, 9, 11):
        folder = tmp_path / str(seed)
        info = ms.demo_scan(folder, small["sample"], cfg, snr=1e4, line=0.0, drop=(), crop_half=1.05e-6, missing_rows=0, seed=seed)
        res = ms.analyze(ms.load_scan(folder), healing=small["L"], cutoff=65e-9)
        truth = ms.demo_truth(small["tc"], g.mask, info, res)
        u = res["grid"]["U"]
        # 避开凹陷（65 nm 的截止长度分辨不了它）和窄桥两端（夹具里那里是 0.2 K 的突变，50 nm 的像素定它的位置只能准到一个模型格点）
        film = np.isfinite(truth) & np.isfinite(res["tc"]) & (np.abs(u) < 0.9e-6) & (np.abs(u - 0.2e-6) > 0.25e-6) & (np.abs(np.abs(u) - small["cfg"].bridge_length / 2) > 0.06e-6)
        assert np.sqrt(np.mean((res["tc"] - truth)[film] ** 2)) < 0.006, seed
        assert res["diagnostics"]["misfit_over_signal"] < 0.04 and abs(res["diagnostics"]["centroid_offset_px"]) < 0.15, seed
        assert len({tuple(s) for s in res["model_shift_px"]}) > 1


def test_centre_given_in_setup_refers_to_the_coldest_frame(small, tmp_path):
    """setup.yaml 里给的 device.centre 是温度最低的那幅图里窄桥中心的位置：有形貌、有漂移时，给对了与自动定位的结果一样，
    也不报警；给错两个像素时报出来。"""
    cfg, g = small["cfg"], small["g"]
    info = ms.demo_scan(tmp_path, small["sample"], cfg, snr=100.0, drop=(), crop_half=1.05e-6, missing_rows=0, seed=9)
    auto = ms.analyze(ms.load_scan(tmp_path), healing=small["L"], cutoff=85e-9)
    setup = yaml.safe_load((tmp_path / "setup.yaml").read_text())
    true0 = np.array(info["centre_without_drift_m"]) + np.array(info["true_shifts_px"][0])[::-1] * setup["pixel"][0]
    for offset, flagged in ((0.0, False), (2.0, True)):
        setup["device"]["centre"] = [float(true0[0]), float(true0[1] + offset * setup["pixel"][1])]
        (tmp_path / "setup.yaml").write_text(yaml.safe_dump(setup))
        res = ms.analyze(ms.load_scan(tmp_path), healing=small["L"], cutoff=85e-9)
        assert res["prepared"].registration["centre_from"] == "setup.yaml"
        assert abs(res["prepared"].registration["centre_minus_topography_px"][1] - offset) < 0.2
        if flagged:
            assert any("device.centre" in f for f in res["flags"])
        else:
            truth = ms.demo_truth(small["tc"], g.mask, info, res)
            u = res["grid"]["U"]
            film = np.isfinite(truth) & np.isfinite(res["tc"]) & (np.abs(u) < 0.9e-6) & (np.abs(u - 0.2e-6) > 0.25e-6) & (np.abs(np.abs(u) - small["cfg"].bridge_length / 2) > 0.06e-6)
            rms = np.sqrt(np.mean((res["tc"] - truth)[film] ** 2))
            assert res["flags"] == [] and rms < 0.01 and np.abs(np.array(res["grid"]["centre_m"]) - np.array(auto["grid"]["centre_m"])).max() < 0.2 * 50e-9


def test_device_is_located_despite_drift_and_missing_signal_rows(small, tmp_path):
    """器件的位置由形貌定，不受信号里缺行和对齐后缺的边的影响：误差不超过 0.15 个数据像素。"""
    cfg = small["cfg"]
    for binning, seed in ((2, 3), (1, 4), (2, 5)):
        folder = tmp_path / f"{binning}_{seed}"
        info = ms.demo_scan(folder, small["sample"], cfg, snr=50.0, binning=binning, drop=(), crop_half=1.05e-6, missing_rows=4, seed=seed)
        p = ms.prepare(ms.load_scan(folder))
        true = np.array(info["true_shifts_px"])
        at_ref = np.array(info["centre_without_drift_m"]) / p.h + (true[0] - np.array(p.registration["applied_px"][0]))[::-1]
        assert np.abs(np.array(p.reference) / p.h - at_ref).max() < 0.15, (binning, seed)


def test_rotated_closed_device_gets_a_usable_prior_and_runs(small, tmp_path):
    """器件相对网格转了角度、而且整个在计算域里（左右两列只剩角上的格点）：先验改按局部宽度估，窄桥里仍是 1，分析能跑完。"""
    cfg, h = small["cfg"], 25e-9
    for angle in (3.0, 20.0):
        shape, centre = (80, 120), (60.3 * h, 39.6 * h)
        mask = ms.film_mask(shape, (h, h), {"design": DESIGN}, centre, angle)
        geom = Geometry(h, mask, np.zeros(shape))
        U, V = ms.device_coordinates(shape, (h, h), centre, angle)
        tc = np.where(np.abs(U) < DESIGN["bridge_length"] / 2, 8.15, 8.35)
        f = expit((np.array(TEMPS)[:, None, None] - tc) / 0.02)
        notes = []
        prior, origin_of = ms.current_prior(geom, U, mask & (np.abs(U) < 0.6e-6), angle, notes)
        bridge = (np.abs(U) < 0.5e-6)[mask]
        assert origin_of == "local width" and np.all(np.isfinite(prior)) and 0.8 < np.median(prior[bridge]) < 1.25 and notes
        w = np.zeros(shape)
        w[mask] = prior
        w = w * f * (1 - f)
        M = bl.ThermalDeconvolver(geom, small["L"], cfg.tip_radius, prior="flat")
        K_full = ms.tip_operator_full(geom, cfg.tip_radius)
        stack = np.stack([(K_full @ M._factor(None).solve(w[k][mask])).reshape(shape) for k in range(len(TEMPS))])
        rng = np.random.default_rng(int(angle))
        noisy = stack + 0.02 * stack.max() * rng.standard_normal(stack.shape)
        setup = _setup([{"temperature": float(T), "file": f"{k}.npy"} for k, T in enumerate(TEMPS)])
        setup["device"].update(centre=[float(centre[0]), float(centre[1])], angle=angle)
        ms.save_scan(tmp_path / str(angle), setup, {f"{k}.npy": noisy[k] for k in range(len(TEMPS))})
        res = ms.analyze(ms.load_scan(tmp_path / str(angle)), healing=small["L"], cutoff=85e-9)
        core = res["grid"]["mask"] & (np.abs(res["grid"]["U"]) < 0.4e-6)
        assert res["prior"] == "local width" and np.sqrt(np.mean((res["tc"][core] - 8.15) ** 2)) < 0.02


def test_more_metadata_checks(tmp_path):
    """角度必须给；长度写成微米、形状不对的 valid 图、只有一个温度，都报错。"""
    a = np.zeros((24, 96))
    images = [{"temperature": 8.0, "file": "a.npy"}, {"temperature": 8.1, "file": "b.npy"}]
    cases = [(lambda s: s["device"].pop("angle"), "angle"), (lambda s: s["device"]["design"].update(bridge_width=0.2), "单位是 m"),
             (lambda s: s["device"].update(centre=[1.0e-6]), "centre"), (lambda s: s["images"][0].update(valid="v.npy"), "形状"),
             (lambda s: s["images"][1].update(temperature=8.0), "两个不同的温度"), (lambda s: s["temperature"].update(calibrated="yes"), "calibrated"),
             (lambda s: s["images"][0].update(topography="a.npy"), "topography")]
    for change, message in cases:
        setup = _setup([dict(i) for i in images])
        change(setup)
        ms.save_scan(tmp_path, setup, {"a.npy": a, "b.npy": a, "v.npy": np.ones((3, 3), bool)})
        with pytest.raises(ValueError, match=message):
            ms.load_scan(tmp_path)
    setup = _setup([dict(i) for i in images])
    setup["device"]["design"]["bridge_width"] = "2e-7"                 # PyYAML 把不带小数点的科学计数法读成字符串：照样当数用
    ms.save_scan(tmp_path, setup, {"a.npy": a, "b.npy": a})
    assert ms.load_scan(tmp_path).device["design"]["bridge_width"] == 2e-7


def test_entry_script_writes_results_for_coarse_pixels_in_both_modes(small, tmp_path):
    """入口脚本在像素粗（模型网格加密）时两种模式都能出图和结果；换模式以后上一次的结果不留下。"""
    import importlib.util
    import json
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("analyze_scan", Path(__file__).resolve().parents[1] / "scripts" / "analyze_scan.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    ms.demo_scan(tmp_path, small["sample"], small["cfg"], snr=50.0, drop=(), crop_half=1.05e-6, missing_rows=0, seed=8)
    res, out = cli.run(tmp_path, healing=small["L"], cutoff=85e-9)
    names = {f.name for f in out.iterdir()}
    assert {"result.json", "tc_map.npy", "sensitivity.npy", "figure.png"} <= names and ("tc_map_plain.npy" in names) == res["whitened"]
    saved = json.loads((out / "result.json").read_text())
    assert saved["label"] == "SYNTHETIC" and saved["metadata"]["bias_current"] == small["cfg"].bias_current and saved["refine"] == 2
    assert np.load(out / "tc_map.npy").shape == (2 * res["prepared"].mask.shape[0], 2 * res["prepared"].mask.shape[1])
    res, out = cli.run(tmp_path, healing=small["L"], mode="frames")
    names = {f.name for f in out.iterdir()}
    assert {"interval_low.npy", "interval_high.npy", "peak_frame_temperature.npy", "figure.png"} <= names and "tc_map.npy" not in names
    assert json.loads((out / "result.json").read_text())["mode"] == "frames"



def test_fig2a_stage_records_only_a_summary(small, tmp_path):
    """run_m8.py 的 fig2a 阶段：把一个文件夹经接口读一遍，只留能写进 JSON 的汇总；文件夹不在时报清楚的错。"""
    import importlib.util
    import json
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("run_m8", Path(__file__).resolve().parents[1] / "scripts" / "run_m8.py")
    m8 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m8)
    with pytest.raises(SystemExit, match="setup.yaml"):
        m8.stage_fig2a(tmp_path / "nothing here")
    ms.demo_scan(tmp_path, small["sample"], small["cfg"], snr=50.0, binning=1, drift=0, drop=(1, 2, 4, 5, 7, 8, 10, 11), missing_rows=0, crop_half=None, seed=4)
    out = m8.stage_fig2a(tmp_path)
    assert out["label"] == "SYNTHETIC" and out["mode"] == "frames" and out["temperatures_K"] == pytest.approx([7.9, 8.05, 8.2, 8.35, 8.5])
    assert out["frames_summary"]["cells_in_window"] > 0 and set(out["healing_length_um"]) == {"used", "from", "estimates", "at_temperatures_K", "consistent"}
    assert out["data_pixel_nm"] == pytest.approx(25.0) and json.loads(json.dumps(out, ensure_ascii=False)) == out

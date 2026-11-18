"""scripts/digitize_fig2a.py 的测试：单应变换、颜色反演、M8 文件夹格式。

不需要论文图片：测试自己画一张"论文图"（已知的平滑场经色标变成颜色，按已知的射影变换画成一个斜的面板，
上面叠一个遮住一角的面板、黑色笔画和虚线，旁边画色条），整张图再缩小一个非整数倍，然后数字化回来与已知的场比较。
只有最后一个测试用论文的图：环境变量 BOSON_FIG2_DIR 指向放 fig-001.png 的目录时才跑，否则跳过。
"""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest
import yaml
from matplotlib import colormaps
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

_spec = importlib.util.spec_from_file_location("digitize_fig2a", Path(__file__).resolve().parents[1] / "scripts" / "digitize_fig2a.py")
dg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dg)

VMIN, VMAX = 0.0, 50.0
SIZE = (6.0e-6, 2.4e-6)                    # 合成面板的物理尺寸 (Lx, Ly)，m
SHAPE = (60, 150)                          # 数字化到 (ny, nx)，像素 40 nm
FIG = (640, 420)                           # 缩小以后的图（宽, 高）
RESIZE = 1.6                               # 先按这个倍数画大图，再缩小（非整数倍）
BAR = {"cols": (602, 614), "rows": (43, 337), "ticks": ((39.5, VMAX), (339.5, VMIN))}    # 色条占第 40–339 行，两端各留 3 行不读


def field(x, y):
    """已知的平滑场，nA；x、y 是物理坐标 (m)。取值在 10–48 之间。"""
    return 25.0 + 15.0 * np.sin(3.0 * np.pi * x / SIZE[0]) * np.cos(np.pi * y / SIZE[1]) + 8.0 * x / SIZE[0]


def projective_matrix(src, dst):
    """测试自己的解法（8 × 8 线性方程组），不用被测的 homography。"""
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        b += [u, v]
    return np.append(np.linalg.solve(np.array(A, float), np.array(b, float)), 1.0).reshape(3, 3)


def project(H, pts):
    q = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ H.T
    return q[:, :2] / q[:, 2:3]


def make_figure(corners, occluder, cmap="viridis"):
    """画合成的图。返回 (缩小后的 RGB 图, 笔画在缩小后的图里的覆盖率 0–1)。

    corners、occluder：四边形在缩小后的图里的像素坐标（像素中心取整数）。大图的像素 (X, Y) 对应缩小后的
    ((X + 0.5) / rx − 0.5, (Y + 0.5) / ry − 0.5)。
    """
    W, Hh = int(round(FIG[0] * RESIZE)), int(round(FIG[1] * RESIZE))
    rx, ry = W / FIG[0], Hh / FIG[1]
    to_big = lambda p: np.c_[(np.asarray(p, float)[:, 0] + 0.5) * rx - 0.5, (np.asarray(p, float)[:, 1] + 0.5) * ry - 0.5]
    lut = colormaps[cmap]
    colour = lambda v: (np.asarray(lut((np.asarray(v) - VMIN) / (VMAX - VMIN)))[..., :3] * 255).round()

    Y, X = np.mgrid[0:Hh, 0:W]
    small = np.c_[(X.ravel() + 0.5) / rx - 0.5, (Y.ravel() + 0.5) / ry - 0.5]
    lx, ly = SIZE
    to_phys = np.linalg.inv(projective_matrix([(0, 0), (lx, 0), (lx, ly), (0, ly)], corners))
    xy = project(to_phys, small)
    inside = (xy[:, 0] >= 0) & (xy[:, 0] <= lx) & (xy[:, 1] >= 0) & (xy[:, 1] <= ly)
    big = np.full((Hh * W, 3), 255.0)
    big[inside] = colour(field(xy[inside, 0], xy[inside, 1]))
    big = big.reshape(Hh, W, 3)
    # 色条：缩小后的第 40–339 行、第 600–615 列；数值从上到下由 VMAX 线性降到 VMIN
    r0, r1 = int(round(40 * ry)), int(round(340 * ry))
    big[r0:r1, int(round(600 * rx)):int(round(616 * rx))] = colour(np.linspace(VMAX, VMIN, r1 - r0))[:, None, :]

    img = Image.fromarray(big.astype(np.uint8))
    strokes = Image.new("L", img.size, 0)
    for canvas, black, fill in ((ImageDraw.Draw(img), (0, 0, 0), tuple(int(c) for c in colour(5.0))), (ImageDraw.Draw(strokes), 255, None)):
        quad = lambda q: [tuple(p) for p in to_big(q)]
        if fill is not None:
            canvas.line(quad(corners) + quad(corners)[:1], fill=black, width=3)     # 面板的边框
            canvas.polygon(quad(occluder), fill=fill)                               # 上面的面板：盖住一角，自己也有边框
            canvas.line(quad(occluder) + quad(occluder)[:1], fill=black, width=3)
        # 像文字的笔画：几段折线
        for poly in ([(150, 265), (150, 235), (165, 250), (180, 235), (180, 265)], [(195, 265), (195, 235), (212, 235)],
                     [(195, 250), (208, 250)], [(225, 235), (245, 265)], [(245, 235), (225, 265)]):
            canvas.line(quad(poly), fill=black, width=4)
        # 虚线：横穿面板的一条斜线，画 7、空 5（缩小后的像素）
        a, b = np.array([70.0, 200.0]), np.array([470.0, 172.0])
        n = np.hypot(*(b - a)) / 12.0
        for k in range(int(n)):
            canvas.line(quad([a + (b - a) * k / n, a + (b - a) * (k + 7 / 12) / n]), fill=black, width=3)
    small_img = np.asarray(img.resize(FIG, Image.BICUBIC)).astype(float)
    cover = np.asarray(strokes.resize(FIG, Image.BOX)).astype(float) / 255.0
    return small_img, cover


CORNERS = np.array([[40.0, 190.0], [380.0, 70.0], [510.0, 150.0], [150.0, 320.0]])        # 一般的四边形（不是平行四边形）
OCCLUDER = CORNERS + np.array([70.0, -135.0])                                              # 上面的面板：遮住约 18%
AXIS_ALIGNED = np.array([[80.0, 120.0], [530.0, 120.0], [530.0, 300.0], [80.0, 300.0]])
FAR_AWAY = np.array([[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]])              # 不遮住面板的"遮挡物"


@pytest.fixture(scope="module", params=["projective", "axis_aligned"])
def synthetic(request):
    corners, occluder = (CORNERS, OCCLUDER) if request.param == "projective" else (AXIS_ALIGNED, FAR_AWAY)
    image, cover = make_figure(corners, occluder)
    bar = dg.read_colour_bar(image, **BAR)
    panel = dg.digitize_panel(image, corners, SIZE, SHAPE, *bar, occluders=[occluder])
    return {"image": image, "cover": cover, "bar": bar, "panel": panel, "corners": corners, "occluder": occluder}


# ---------------------------------------------------------------- 单应变换
def test_homography_recovers_known_projective_map():
    H0 = np.array([[1.3, 0.2, 40.0], [-0.1, 0.9, 25.0], [4e-4, -2e-4, 1.0]])            # 带透视项
    src = np.array([[0.0, 0.0], [300.0, 10.0], [280.0, 190.0], [-20.0, 160.0]])
    dst = project(H0, src)
    H = dg.homography(src, dst)
    assert np.allclose(H, H0, rtol=1e-9, atol=1e-9)
    fifth = np.array([[123.4, 77.7]])
    assert np.allclose(dg.apply_homography(H, fifth), project(H0, fifth), atol=1e-9)
    assert np.allclose(dg.apply_homography(np.linalg.inv(H), dst), src, atol=1e-8)          # 逆变换回到原来的点
    assert dg.apply_homography(H, src.reshape(2, 2, 2)).shape == (2, 2, 2)                  # 形状保持


def test_homography_reduces_to_scale_and_offset_for_axis_aligned_panel():
    """物理坐标用 m（1e-6 量级）、图用像素：轴对齐的面板只有缩放和平移。"""
    lx, ly = 6.5e-6, 2.6e-6
    H = dg.homography([(0, 0), (lx, 0), (lx, ly), (0, ly)], [(100, 50), (750, 50), (750, 310), (100, 310)])
    expected = np.array([[650 / lx, 0, 100], [0, 260 / ly, 50], [0, 0, 1]])
    assert np.allclose(H, expected, rtol=1e-9, atol=1e-6)
    assert np.allclose(dg.apply_homography(H, [(lx / 2, ly / 4)]), [(425.0, 115.0)], atol=1e-9)


def test_homography_rejects_too_few_points():
    with pytest.raises(ValueError):
        dg.homography([(0, 0), (1, 0), (1, 1)], [(0, 0), (2, 0), (2, 2)])


# ---------------------------------------------------------------- 颜色反演
def test_colour_to_value_exact_between_and_far():
    bar_colours = np.array([[255.0, 255, 255], [255, 200, 200], [255, 100, 100], [255, 0, 0], [255, 0, 0]])
    bar_values = np.array([0.0, 10.0, 30.0, 49.0, 51.0])            # 最后两行颜色相同：数值取平均
    img = np.array([[[255, 255, 255], [255, 100, 100], [255, 0, 0]],
                    [[255, 150, 150], [0, 0, 0], [40, 90, 200]]], float)
    values, valid = dg.colour_to_value(img, bar_colours, bar_values, max_distance=2.0)
    assert valid.tolist() == [[True, True, True], [True, False, False]]
    assert np.allclose(values[0], [0.0, 30.0, 50.0])
    assert values[1, 0] == pytest.approx(20.0)                      # 落在两级之间：按线段上的位置插值
    assert np.isnan(values[1, 1]) and np.isnan(values[1, 2])
    nearest, _ = dg.colour_to_value(img, bar_colours, bar_values, max_distance=80.0, refine=False)
    assert nearest[1, 0] in (10.0, 30.0)                            # 不插值时取最近的一级
    back = dg.value_to_colour(values[0], bar_colours, bar_values)
    assert np.allclose(back, img[0])


def test_ramp_inverts_white_to_red_exactly():
    """Fig. 2(a) 用的两色斜坡：(255, g, g) → 50·(1 − g/255)，纯白是 0、纯红是 50；不在斜坡上的颜色无效。"""
    g = np.array([255.0, 254.0, 200.0, 127.5, 1.0, 0.0])
    img = np.stack([np.full_like(g, 255.0), g, g], axis=-1)[None]
    values, valid, dist = dg.colour_to_value(img, dg.RAMP_COLOURS, dg.RAMP_VALUES, dg.MAX_DISTANCE, return_distance=True)
    assert valid.all() and np.allclose(dist, 0.0, atol=1e-9)
    assert np.allclose(values[0], 50.0 * (1.0 - g / 255.0), atol=1e-12)
    assert values[0, 0] == 0.0 and values[0, -1] == 50.0
    off = np.array([[[0.0, 0, 0], [128, 128, 128], [250, 250, 250], [255, 200, 190], [255, 254, 254]]])
    _, ok = dg.colour_to_value(off, dg.RAMP_COLOURS, dg.RAMP_VALUES, dg.MAX_DISTANCE)
    assert ok[0].tolist() == [False, False, False, False, True]
    assert np.allclose(dg.value_to_colour([0.0, 25.0, 50.0, 60.0, -3.0], dg.RAMP_COLOURS, dg.RAMP_VALUES),
                       [[255, 255, 255], [255, 127.5, 127.5], [255, 0, 0], [255, 0, 0], [255, 255, 255]])


def test_faint_stroke_edges_need_the_grown_invalid_mask():
    """抗锯齿的笔画边缘颜色只偏一点（离斜坡不到 MAX_DISTANCE），单靠颜色距离判不出来，要靠把无效像素向外扩一圈去掉。

    面板与输出网格一一对应（一个图像素 = 一个输出像素）。GROW_INVALID 改成 0 这个测试就不过。
    """
    ny, nx, g = 24, 40, 200.0
    image = np.full((ny + 20, nx + 20, 3), 255.0)
    image[10:10 + ny, 10:10 + nx] = (255.0, g, g)
    image[10:10 + ny, 30] = 0.0                                                   # 黑色的笔画：一列
    image[10:10 + ny, [29, 31]] = (254.0, g - 1.0, g - 1.0)                       # 两边的抗锯齿像素：离斜坡只有 1
    corners = [(9.5, 9.5), (9.5 + nx, 9.5), (9.5 + nx, 9.5 + ny), (9.5, 9.5 + ny)]
    args = (image, corners, (nx * 1e-8, ny * 1e-8), (ny, nx), dg.RAMP_COLOURS, dg.RAMP_VALUES)
    truth, col, inner = 50.0 * (1.0 - g / 255.0), 20, slice(4, ny - 4)
    p = dg.digitize_panel(*args)                                                  # 默认的 grow = GROW_INVALID
    assert dg.GROW_INVALID >= 1
    assert not p["valid"][inner, col - 1:col + 2].any()                           # 笔画和它两边各一列都无效
    assert p["valid"][inner, col - 2].all() and p["valid"][inner, col + 2].all()  # 再往外就有效
    assert np.abs(p["values"][p["valid"]] - truth).max() < 1e-6                   # 有效的像素都是干净的
    q = dg.digitize_panel(*args, grow=0)                                          # 不扩：那两列被当成数据，数值偏 0.2 nA
    assert q["valid"][inner, col - 1].all() and q["valid"][inner, col + 1].all() and not q["valid"][inner, col].any()
    assert np.abs(q["values"][q["valid"]] - truth).max() == pytest.approx(50.0 / 255.0, rel=1e-6)
    assert p["ends"] == (0, 0, int(p["ends"][2])) and p["ends"][2] < q["ends"][2]


def test_ends_count_pixels_at_both_ends_of_the_scale():
    """ends：有效的图像素里数值落在色标下端（纯白）和上端（纯红）的个数。"""
    ny, nx = 20, 30
    image = np.full((ny + 20, nx + 20, 3), 255.0)
    image[10:10 + ny, 10:10 + nx] = (255.0, 100.0, 100.0)
    image[15:20, 15:25] = (255.0, 255.0, 255.0)                                   # 50 个纯白
    image[22:25, 15:25] = (255.0, 0.0, 0.0)                                       # 30 个纯红
    corners = [(9.5, 9.5), (9.5 + nx, 9.5), (9.5 + nx, 9.5 + ny), (9.5, 9.5 + ny)]
    p = dg.digitize_panel(image, corners, (nx * 1e-8, ny * 1e-8), (ny, nx), dg.RAMP_COLOURS, dg.RAMP_VALUES)
    assert p["ends"] == (50, 30, (ny - 6) * (nx - 6))                             # 四周各 3 个像素在边框的余量里
    assert p["values"][7, 8] == 0.0 and p["values"][13, 8] == pytest.approx(50.0)


def test_synthetic_panel_is_inverted_back(synthetic):
    """有效像素与已知的场一致：最大偏差 < 1 nA（色标量程 50 nA 的 2%），均方根 < 0.3 nA；有效的像素超过一半。"""
    p = synthetic["panel"]
    ny, nx = SHAPE
    X, Y = np.meshgrid((np.arange(nx) + 0.5) * p["pixel"][0], (np.arange(ny) + 0.5) * p["pixel"][1])
    err = (p["values"] - field(X, Y))[p["valid"]]
    assert p["valid"].mean() > 0.5
    assert np.abs(err).max() < 1.0
    assert np.sqrt(np.mean(err ** 2)) < 0.3
    assert np.isnan(p["values"][~p["valid"]]).all()
    assert p["pixel"] == pytest.approx((SIZE[0] / nx, SIZE[1] / ny))


def test_strokes_occluder_and_frame_are_flagged_invalid(synthetic):
    p, corners, occluder = synthetic["panel"], synthetic["corners"], synthetic["occluder"]
    ny, nx = SHAPE
    X, Y = np.meshgrid((np.arange(nx) + 0.5) * p["pixel"][0], (np.arange(ny) + 0.5) * p["pixel"][1])
    fig_xy = dg.apply_homography(p["H"], np.c_[X.ravel(), Y.ravel()])
    assert np.allclose(fig_xy, project(projective_matrix([(0, 0), (SIZE[0], 0), SIZE, (0, SIZE[1])], corners), np.c_[X.ravel(), Y.ravel()]), atol=1e-6)
    cover = ndi.map_coordinates(synthetic["cover"], [fig_xy[:, 1], fig_xy[:, 0]], order=0).reshape(SHAPE)
    near = ndi.map_coordinates(ndi.maximum_filter(synthetic["cover"], 9), [fig_xy[:, 1], fig_xy[:, 0]], order=0).reshape(SHAPE)
    d_panel = dg.quad_distance(fig_xy, corners).reshape(SHAPE)
    d_occ = dg.quad_distance(fig_xy, occluder).reshape(SHAPE)
    valid = p["valid"]
    assert (cover > 0.5).sum() > 100 and not valid[cover > 0.5].any()            # 笔画和虚线盖住的像素全部无效
    assert not valid[d_occ > 0].any()                                             # 被上面的面板遮住的全部无效
    assert not valid[d_panel < 1.5].any()                                         # 边框线上的全部无效
    clean = (near == 0) & (d_panel > 5) & (d_occ < -5)                            # 离笔画、边框、遮挡都有 4–5 个像素以上
    assert clean.mean() > 0.5 and valid[clean].all()
    if (d_occ > 0).any():
        assert 0.05 < (d_occ > 0).mean() < 0.5                                    # 这个算例里确实遮住了一角


def test_colour_distance_separates_strokes_from_data(synthetic):
    """阈值的依据：干净的像素到色条的颜色距离都在阈值以内，被黑色完全盖住的像素离得很远。"""
    image, corners, occluder = synthetic["image"], synthetic["corners"], synthetic["occluder"]
    _, _, dist = dg.colour_to_value(image, *synthetic["bar"], dg.MAX_DISTANCE, return_distance=True)
    yy, xx = np.mgrid[0:image.shape[0], 0:image.shape[1]]
    pts = np.c_[xx.ravel(), yy.ravel()].astype(float)
    inside = ((dg.quad_distance(pts, corners) > 4) & (dg.quad_distance(pts, occluder) < -4)).reshape(dist.shape)
    clean = inside & (ndi.maximum_filter(synthetic["cover"], 7) == 0)
    core = inside & (synthetic["cover"] > 0.9)
    assert clean.sum() > 10000 and dist[clean].max() < dg.MAX_DISTANCE
    assert core.sum() > 300 and dist[core].min() > 20.0
    d = synthetic["panel"]["distance"]                                            # digitize_panel 报告的分布
    assert np.median(d) < 1.0 and 0.01 < (d > dg.MAX_DISTANCE).mean() < 0.2


def test_round_trip_through_colour_bar(synthetic):
    """数字化的结果按色条变回颜色、投回图里，与原图的颜色距离很小（平滑的场，没有噪声）。"""
    back = dg.round_trip(synthetic["image"], synthetic["panel"], *synthetic["bar"], synthetic["corners"], [synthetic["occluder"]])
    assert len(back) > 10000
    assert np.median(back) < 2.0 and np.percentile(back, 99) < 6.0


# ---------------------------------------------------------------- 文件夹格式
def test_written_folder_has_required_keys(synthetic, tmp_path):
    p = synthetic["panel"]
    outline = dg.outline_polygon()
    centre = (0.5 * SIZE[0], 0.5 * SIZE[1])
    panels = [(8.25, p["values"], p["valid"]), (7.79, 0.5 * p["values"], p["valid"])]
    dg.write_folder(tmp_path / "scan", panels, p["pixel"], outline, centre, 0.0, "synthetic test panel, Fig. X; digitized", "notes text")
    folder = tmp_path / "scan"
    cfg = yaml.safe_load((folder / "setup.yaml").read_text(encoding="utf-8"))
    assert set(cfg) == {"label", "source", "pixel", "fast_axis", "unit", "scale", "temperature", "images", "device", "notes"}
    assert cfg["label"] == "digitized" and "Fig." in cfg["source"]
    assert cfg["pixel"] == pytest.approx(list(p["pixel"])) and all(isinstance(v, float) for v in cfg["pixel"])
    assert cfg["fast_axis"] is None and cfg["unit"] == "nA" and cfg["scale"] == 1.0
    assert cfg["temperature"] == {"calibrated": True}
    assert isinstance(cfg["notes"], str) and cfg["notes"]
    assert [im["temperature"] for im in cfg["images"]] == [7.79, 8.25]            # 温度从低到高
    for im in cfg["images"]:
        assert set(im) == {"temperature", "file", "valid"}
        assert im["file"].endswith(".npy") and im["valid"] == im["file"][:-4] + "_valid.npy"
        a, v = np.load(folder / im["file"]), np.load(folder / im["valid"])
        assert a.dtype == np.float64 and a.shape == SHAPE
        assert v.dtype == bool and v.shape == SHAPE
        assert np.isfinite(a[v]).all() and np.isnan(a[~v]).all()
    assert np.allclose(np.load(folder / cfg["images"][1]["file"])[p["valid"]], p["values"][p["valid"]])
    dev = cfg["device"]
    assert set(dev) == {"outline", "centre", "angle"}
    assert dev["centre"] == pytest.approx(list(centre)) and dev["angle"] == 0.0
    lines = (folder / dev["outline"]).read_text(encoding="utf-8").splitlines()
    rows = np.array([[float(x) for x in ln.split(",")] for ln in lines if ln and not ln.startswith("#") and ln != "u_m,v_m"])
    assert "u_m,v_m" in lines and rows.shape == (len(outline), 2)
    assert np.allclose(rows, outline, rtol=1e-6, atol=1e-12) and np.allclose(rows[0], rows[-1])


def test_outline_polygon_from_six_lines():
    """轮廓多边形由六条直线拼成：四个拐点加四个外推的端点，闭合，单位是 m。先用一组好算的对称直线。"""
    lines = {"bridge+": (0.0, 0.1), "bridge-": (0.0, -0.1), "left+": (-0.3, -0.05), "left-": (0.3, 0.05),
             "right+": (0.3, -0.05), "right-": (-0.3, 0.05)}                       # 半宽 0.1，拐点在 |u| = 0.5，每侧斜率 0.3
    assert dg.outline_kinks(lines) == pytest.approx({"left+": -0.5, "left-": -0.5, "right+": 0.5, "right-": 0.5})
    assert dg.bridge_length(lines) == pytest.approx(1.0e-6)
    poly = dg.outline_polygon(lines, extend_to=4.0e-6)
    expected = np.array([(-4.0, -1.15), (-0.5, -0.1), (0.5, -0.1), (4.0, -1.15), (4.0, 1.15), (0.5, 0.1), (-0.5, 0.1), (-4.0, 1.15), (-4.0, -1.15)]) * 1e-6
    assert np.allclose(poly, expected, atol=1e-15)
    lo, hi = dg.outline_edges(np.array([-2.0, -0.5, 0.0, 0.3, 1.5]), lines)
    assert np.allclose(hi, [0.55, 0.1, 0.1, 0.1, 0.4]) and np.allclose(lo, -hi)


def test_fig2a_outline_is_the_drawn_one():
    """Fig. 2(a) 的轮廓（OUTLINE_LINES）：窄桥宽约 0.195 μm、长约 1.30 μm，拐点在 |u| ≈ 0.65 μm，每侧斜率约 0.30。"""
    poly = dg.outline_polygon()
    assert poly.shape == (9, 2) and np.allclose(poly[0], poly[-1])
    assert np.abs(poly[:, 0]).max() == pytest.approx(5.0e-6) and np.isclose(np.abs(poly[:, 0]), 5.0e-6).sum() == 5  # 四个端点，其中一个重复
    kinks = dg.outline_kinks()
    assert sorted(kinks) == ["left+", "left-", "right+", "right-"]
    for name, u in kinks.items():
        assert abs(u) == pytest.approx(0.65, abs=0.012) and (u < 0) == name.startswith("left")
    assert dg.bridge_length() == pytest.approx(1.30e-6, abs=0.01e-6)
    lo, hi = dg.outline_edges(np.array([0.0]))
    assert hi[0] - lo[0] == pytest.approx(0.195, abs=0.003) and abs(hi[0] + lo[0]) < 0.004                      # 宽度；窄桥在原点两侧对称
    assert abs(sum(kinks.values())) / 4 < 0.01                                                                  # 拐点关于原点对称
    slopes = {name: abs(dg.OUTLINE_LINES[name][0]) for name in kinks}
    assert all(0.295 < x < 0.305 for name, x in slopes.items() if name != "left+") and slopes["left+"] == pytest.approx(0.3126, abs=0.003)
    assert all(abs(dg.OUTLINE_LINES[name][0]) < 0.002 for name in ("bridge+", "bridge-"))                       # 窄桥的两条边沿 u
    # 多边形的边界与 outline_edges 一致：上、下两条折线在各个 u 处的 v
    u = np.linspace(-4.9, 4.9, 99)
    lo, hi = dg.outline_edges(u)
    lower, upper = poly[:4] * 1e6, poly[4:8][::-1] * 1e6
    assert np.allclose(np.interp(u, lower[:, 0], lower[:, 1]), lo, atol=1e-9) and np.allclose(np.interp(u, upper[:, 0], upper[:, 1]), hi, atol=1e-9)
    assert (hi > lo).all()                                                                                       # 不自交
    # 外推：端点在锥形边的延长线上（ASSUMED 的那一段）
    for name, vertex in (("left-", poly[0]), ("right-", poly[3]), ("right+", poly[4]), ("left+", poly[7])):
        a, b = dg.OUTLINE_LINES[name]
        assert vertex[1] * 1e6 == pytest.approx(a * vertex[0] * 1e6 + b, abs=1e-9)


def test_transverse_centroid_recovers_a_known_offset():
    """横向重心：一条偏在 v = −0.08 μm 的高斯形信号加均匀的底，重心回到 −0.08 μm；没有数据时是 NaN。"""
    shape, pixel, centre = (130, 325), 20e-9, (3.25e-6, 1.3e-6)
    U, V = dg.device_coordinates(shape, (pixel, pixel), centre, 0.0)
    assert U[0, 0] == pytest.approx(10e-9 - 3.25e-6) and V[0, 0] == pytest.approx(10e-9 - 1.3e-6) and U[0, 1] - U[0, 0] == pytest.approx(pixel)
    values = 5.0 + 20.0 * np.exp(-((V + 0.08e-6) ** 2) / (2 * (0.15e-6) ** 2))
    valid = np.ones(shape, bool)
    assert dg.transverse_centroid(values, valid, U, V, pixel) == pytest.approx(-0.08e-6, abs=0.005e-6)
    holes = valid.copy()
    holes[::3, ::2] = False                                                       # 掩掉一部分像素不影响结果
    assert dg.transverse_centroid(np.where(holes, values, np.nan), holes, U, V, pixel) == pytest.approx(-0.08e-6, abs=0.005e-6)
    assert np.isnan(dg.transverse_centroid(values, np.zeros(shape, bool), U, V, pixel))
    Ur, Vr = dg.device_coordinates(shape, (pixel, pixel), centre, 90.0)           # 转 90°：u 沿 +y，v 沿 −x
    assert np.allclose(Ur, V) and np.allclose(Vr, -U)


def test_fig2a_constants_are_consistent():
    """写死的几何常数自洽：面板是平行四边形、比例尺与短边平行、输出像素是正方形、窄桥中心在面板里。"""
    left, top, right, bottom = dg.panel_corners(0)
    assert np.allclose(top - left, right - bottom, atol=0.3)
    bar = dg.SCALE_BAR_ENDS[1] - dg.SCALE_BAR_ENDS[0]
    short = bottom - left
    assert abs(bar[0] * short[1] - bar[1] * short[0]) / (np.hypot(*bar) * np.hypot(*short)) < 2e-3
    lx, ly = dg.panel_size()
    assert ly == pytest.approx(2.59e-6, rel=0.01) and lx == pytest.approx(dg.ASPECT * ly)
    assert lx / dg.SHAPE[1] == pytest.approx(ly / dg.SHAPE[0], rel=1e-9)
    assert len(dg.TEMPERATURES) == 7 and list(dg.TEMPERATURES) == sorted(dg.TEMPERATURES, reverse=True)
    assert np.allclose(dg.panel_corners(3) - dg.panel_corners(2), dg.PANEL_STEP)
    assert 0.4 < dg.DEVICE_CENTRE_FRACTION[0] < 0.6 and 0.4 < dg.DEVICE_CENTRE_FRACTION[1] < 0.6
    # 色标：白是下端（0），红是上端；色条的刻度与斜坡的两端一致（上端 50，下端 0）
    assert dg.RAMP_COLOURS.tolist() == [[255, 255, 255], [255, 0, 0]] and dg.RAMP_VALUES.tolist() == [0.0, 50.0]
    ticks = sorted(dg.COLOUR_BAR["ticks"])
    assert ticks[0][1] == dg.RAMP_VALUES[1] and ticks[-1][1] == dg.RAMP_VALUES[0] and ticks[1][1] == pytest.approx(dg.RAMP_VALUES.mean())


# ---------------------------------------------------------------- 整个脚本（用仿造的 Fig. 2）
SETUP_KEYS = {"label", "source", "pixel", "fast_axis", "unit", "scale", "temperature", "images", "device", "notes"}


def draw_segment(img, a, b, half_width, butt=False):
    """在图（浮点数组）上画一条黑色线段 a → b（像素坐标，不取整）：线宽 2 × half_width，边缘抗锯齿；butt=True 时两端是平头。"""
    (xa, ya), (xb, yb) = a, b
    c0, c1 = max(int(np.floor(min(xa, xb) - half_width)) - 2, 0), int(np.ceil(max(xa, xb) + half_width)) + 3
    r0, r1 = max(int(np.floor(min(ya, yb) - half_width)) - 2, 0), int(np.ceil(max(ya, yb) + half_width)) + 3
    yy, xx = np.mgrid[r0:r1, c0:c1]
    t = ((xx - xa) * (xb - xa) + (yy - ya) * (yb - ya)) / ((xb - xa) ** 2 + (yb - ya) ** 2)
    tc = np.clip(t, 0.0, 1.0)
    cover = np.clip(half_width + 0.5 - np.hypot(xx - xa - tc * (xb - xa), yy - ya - tc * (yb - ya)), 0.0, 1.0)
    if butt:
        cover = np.where((t >= 0.0) & (t <= 1.0), cover, 0.0)
    img[r0:r1, c0:c1] *= (1.0 - cover)[..., None]


def draw_dashes(img, to_figure, centre, lines, period=0.16, dash=0.10, reach=3.1):
    """按 lines（器件坐标 μm 的六条直线）在图上画黑色虚线：线宽约 2 像素，边缘抗锯齿。每条线从拐点向外画。

    to_figure：物理坐标 (m) → 图的像素坐标的射影矩阵；centre：器件原点的物理坐标 (m)。
    返回各段虚线中点的器件坐标 (u, v)，μm。
    """
    kinks, mids = dg.outline_kinks(lines), []
    for name, (a, b) in lines.items():
        side = name[-1]
        if name.startswith("bridge"):
            starts = np.arange(kinks["left" + side], kinks["right" + side] - dash, period)
        elif name.startswith("right"):
            starts = np.arange(kinks[name], reach - dash, period)
        else:
            starts = -np.arange(-kinks[name], reach - dash, period) - dash
        for u0 in starts:
            u = np.array([u0, u0 + dash])
            draw_segment(img, *project(to_figure, np.asarray(centre) + np.c_[u, a * u + b] * 1e-6), half_width=1.0)
            mids.append((u.mean(), a * u.mean() + b))
    return np.array(mids)


def fake_fig2(amplitudes, outline=True):
    """按脚本里写死的几何画一张仿造的 Fig. 2：7 个斜的面板自下而上叠放（上面的遮住下面的）、
    白 → 红的色条、比例尺、最上面的面板里的虚线轮廓。每个面板是一个已知的场，幅度各不相同。没有用到论文的图。
    返回 (图, 已知的场, 各段虚线中点的器件坐标 μm)。
    """
    lx, ly = dg.panel_size()
    w, h = dg.IMAGE_SIZE
    img = np.full((h, w, 3), 255.0)
    known = lambda x, y, amp: amp * (0.55 + 0.45 * np.sin(2 * np.pi * x / lx) * np.cos(np.pi * y / ly))
    for k in reversed(range(len(dg.TEMPERATURES))):
        corners = dg.panel_corners(k)
        x0, y0 = np.floor(corners.min(axis=0)).astype(int)
        x1, y1 = np.ceil(corners.max(axis=0)).astype(int) + 1
        yy, xx = np.mgrid[y0:y1, x0:x1]
        xy = project(np.linalg.inv(projective_matrix([(0, 0), (lx, 0), (lx, ly), (0, ly)], corners)), np.c_[xx.ravel(), yy.ravel()])
        inside = ((xy[:, 0] >= 0) & (xy[:, 0] <= lx) & (xy[:, 1] >= 0) & (xy[:, 1] <= ly)).reshape(yy.shape)
        g = np.round(255 * (1 - known(xy[:, 0], xy[:, 1], amplitudes[k]) / VMAX)).reshape(yy.shape)
        box = img[y0:y1, x0:x1]
        box[inside] = np.stack([np.full(g.shape, 255.0), g, g], axis=-1)[inside]
        for a, b in zip(corners, np.roll(corners, -1, axis=0)):                  # 边框：约 1.9 像素宽
            draw_segment(img, a, b, half_width=0.95)
    rows = np.arange(97, 374)                                        # 色条：数值与脚本里的刻度一致，外面一圈深灰色的边框
    g = np.round(255 * (1 - np.interp(rows, [96.5, 373.5], [VMAX, VMIN]) / VMAX))
    img[94:377, 812:834] = 38.0
    img[97:374, 814:832] = np.stack([np.full(len(rows), 255.0), g, g], axis=-1)[:, None, :]
    draw_segment(img, *dg.SCALE_BAR_ENDS, half_width=2.5, butt=True)             # 比例尺：5 像素粗
    mids = np.zeros((0, 2))
    if outline:
        to_figure = projective_matrix([(0, 0), (lx, 0), (lx, ly), (0, ly)], dg.panel_corners(0))
        mids = draw_dashes(img, to_figure, np.array(dg.DEVICE_CENTRE_FRACTION) * (lx, ly), dg.OUTLINE_LINES)
    return Image.fromarray(np.round(img).astype(np.uint8)), known, mids


AMPLITUDES = [5.0 + 6.0 * k for k in range(7)]                       # 自上而下 5–41 nA


@pytest.fixture(scope="module")
def fake_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("fake_fig2")
    pil, known, mids = fake_fig2(AMPLITUDES)
    pil.save(folder / "fig-001.png")
    return {"dir": folder, "known": known, "mids": mids}


def test_main_end_to_end_on_fake_figure(fake_dir, tmp_path, capsys):
    known, amplitudes = fake_dir["known"], AMPLITUDES
    report = dg.main([str(fake_dir["dir"]), "--out", str(tmp_path / "out")])
    assert capsys.readouterr().out.count(" 130 × 325 ") == len(dg.TEMPERATURES)   # 每个面板一行摘要

    cfg = yaml.safe_load((tmp_path / "out" / "setup.yaml").read_text(encoding="utf-8"))
    assert set(cfg) == SETUP_KEYS                                                 # main() 写出的顶层键正好是这些
    assert cfg["label"] == "digitized" and "Fig. 2(a)" in cfg["source"] and cfg["notes"].count("ASSUMED") >= 7
    assert cfg["fast_axis"] is None and cfg["unit"] == "nA" and cfg["scale"] == 1.0 and cfg["temperature"] == {"calibrated": True}
    assert "All temperatures in this report are calibrated" in cfg["notes"]
    assert [im["temperature"] for im in cfg["images"]] == sorted(dg.TEMPERATURES)
    assert sorted(f.name for f in (tmp_path / "out").iterdir()) == sorted(
        ["setup.yaml", "outline.csv"] + [im[key] for im in cfg["images"] for key in ("file", "valid")])
    dx, dy = cfg["pixel"]
    assert dx == pytest.approx(dy, rel=1e-9) and dx == pytest.approx(20e-9, rel=0.01)
    ny, nx = dg.SHAPE
    X, Y = np.meshgrid((np.arange(nx) + 0.5) * dx, (np.arange(ny) + 0.5) * dy)
    dev = cfg["device"]
    assert set(dev) == {"outline", "centre", "angle", "bridge_length"}            # device 里的键正好是这些
    cx, cy = dev["centre"]
    assert 0.45 < cx / (nx * dx) < 0.55 and 0.45 < cy / (ny * dy) < 0.55 and dev["angle"] == 0.0
    assert dev["bridge_length"] == pytest.approx(1.30e-6, abs=0.01e-6) and dev["bridge_length"] == dg.bridge_length()
    lines = (tmp_path / "out" / dev["outline"]).read_text(encoding="utf-8").splitlines()
    rows = np.array([[float(x) for x in ln.split(",")] for ln in lines if ln and not ln.startswith("#") and ln != "u_m,v_m"])
    assert np.allclose(rows, dg.outline_polygon(), rtol=1e-6, atol=1e-12)
    # 虚线中点所在的输出像素
    mids = fake_dir["mids"]
    mi = np.floor((cx + mids[:, 0] * 1e-6) / dx).astype(int)
    mj = np.floor((cy + mids[:, 1] * 1e-6) / dy).astype(int)
    assert len(mids) > 60 and mi.min() >= 0 and mi.max() < nx and mj.min() >= 0 and mj.max() < ny
    for im in cfg["images"]:
        k = dg.TEMPERATURES.index(im["temperature"])
        a, v = np.load(tmp_path / "out" / im["file"]), np.load(tmp_path / "out" / im["valid"])
        assert a.shape == dg.SHAPE and v.dtype == bool
        assert np.abs(a - known(X, Y, amplitudes[k]))[v].max() < 0.5              # 每个温度对上自己的那个面板
        if k == 0:
            assert v[30:120, 5:320].mean() > 0.85                                 # 虚线和比例尺占掉一部分
            assert v[5:20, 100:300].mean() > 0.95                                 # 最上面的面板没有被遮住
            assert not v[60:70, 38:42].any()                                      # 比例尺（面板短边的中间、长边约 12% 处）
            assert not v[mj, mi].any()                                            # 虚线轮廓压着的像素全部无效
        else:
            assert v[30:120, 5:320].mean() > 0.95                                 # 没被遮住的部分基本都有效
            assert not v[:20, 100:].any()                                         # 被上面的面板遮住的一角
            assert v[5:20, 5:80].mean() > 0.95                                    # 这一角左边的部分看得见
            assert v[mj, mi][mj > 26].all()                                       # 别的面板里同样的位置是数据
    # main() 报告的核对数字：边框、虚线轮廓、色标都在写死的位置上
    assert report["frame"][0] < 0.1 and report["frame"][1] < 0.1                  # 像素
    assert report["outline"][0] < 0.003 and report["outline"][1] < 0.003          # μm、斜率
    assert report["bar"]["off_ramp"] == 0.0 and max(abs(x) for x in report["bar"]["ticks_minus_ramp"]) < 0.2 and report["bar"]["linearity"] < 0.2
    assert [t for t, _, _ in report["round_trip"]] == list(dg.TEMPERATURES)
    assert all(med < 1.5 and p95 < 3.0 for _, med, p95 in report["round_trip"])   # 平滑的场：画回去差不多是原图
    assert all(e[0] == 0 and e[1] == 0 and e[2] > 50000 for e in report["ends"])  # 没有落在色标两端的像素
    top_bridge, six_bridge, all_bridge = report["bridge_valid"]
    assert 0.2 < top_bridge < 0.8 and six_bridge == 1.0 and all_bridge == top_bridge          # 虚线只在最上面的面板里
    assert report["film_valid"][1] < report["film_valid"][0] <= 1.0
    assert [t for t, _ in report["centroids"]] == sorted(dg.TEMPERATURES)[:-1]    # 没有画轮廓的六个面板，温度从低到高


def test_measure_functions_recover_what_was_drawn(fake_dir):
    """从仿造的图里重新量：边框的角、六条虚线、色条，都回到画图时用的值。"""
    image = np.asarray(Image.open(fake_dir["dir"] / "fig-001.png").convert("RGB")).astype(float)
    for k in (0, 3, 6):
        assert np.abs(dg.measure_frame(image, k) - dg.panel_corners(k)).max() < 0.1
    measured = dg.measure_outline(image)
    assert set(measured) == set(dg.OUTLINE_LINES)
    for name, (slope, intercept) in dg.OUTLINE_LINES.items():
        assert measured[name][0] == pytest.approx(slope, abs=0.004) and measured[name][1] == pytest.approx(intercept, abs=0.004)
    # 初值偏 0.02 μm、斜率偏 0.005 也回到同样的直线：量出来的不是初值本身
    start = {name: (slope + 0.005, intercept + 0.02) for name, (slope, intercept) in dg.OUTLINE_LINES.items()}
    again = dg.measure_outline(image, lines=start)
    for name, (slope, intercept) in dg.OUTLINE_LINES.items():
        assert again[name][0] == pytest.approx(slope, abs=0.006) and again[name][1] == pytest.approx(intercept, abs=0.006)
    bar = dg.check_colour_bar(image)
    assert bar["off_ramp"] == 0.0 and abs(bar["ticks_minus_ramp"][2]) < 0.05


def test_main_rejects_figures_that_do_not_match_the_constants(fake_dir, tmp_path, monkeypatch):
    """图与写死的常数对不上时 main() 报错，不输出：没有虚线轮廓；角点差 1.5 像素；色条不是白 → 红的斜坡。"""
    (tmp_path / "plain").mkdir()
    fake_fig2(AMPLITUDES, outline=False)[0].save(tmp_path / "plain" / "fig-001.png")
    with pytest.raises(ValueError, match="虚线轮廓"):
        dg.main([str(tmp_path / "plain"), "--out", str(tmp_path / "out1")])
    image = np.asarray(Image.open(fake_dir["dir"] / "fig-001.png").convert("RGB")).copy()
    image[97:374, 814:832] = image[97:374, 814:832][:, :, ::-1]                   # 色条换成白 → 蓝
    (tmp_path / "blue").mkdir()
    Image.fromarray(image).save(tmp_path / "blue" / "fig-001.png")
    with pytest.raises(ValueError, match="色条"):
        dg.main([str(tmp_path / "blue"), "--out", str(tmp_path / "out2")])
    monkeypatch.setattr(dg, "PANEL_CORNERS", dg.PANEL_CORNERS + np.array([1.5, 0.0]))
    with pytest.raises(ValueError, match="边框"):
        dg.main([str(fake_dir["dir"]), "--out", str(tmp_path / "out3")])
    assert not any((tmp_path / name).exists() for name in ("out1", "out2", "out3"))


def test_check_figure_rejects_other_images():
    with pytest.raises(ValueError):
        dg.check_figure(np.full((100, 200, 3), 255.0))                            # 尺寸不对
    with pytest.raises(ValueError):
        dg.check_figure(np.full((dg.IMAGE_SIZE[1], dg.IMAGE_SIZE[0], 3), 255.0))  # 尺寸对，但没有面板边框


# ---------------------------------------------------------------- 论文的图（可选）
REAL_DIR = os.environ.get("BOSON_FIG2_DIR", "")
# 脚本对 arXiv v1 的 fig-001.png 打印的"画回去"的数字：温度 → (中位数, 95% 分位)，RGB 距离
ROUND_TRIP = {8.48: (0.12, 2.13), 8.33: (1.21, 5.60), 8.25: (1.61, 6.98), 8.01: (1.12, 5.10), 7.79: (2.03, 8.72), 7.35: (2.05, 9.19), 6.70: (1.25, 6.48)}


@pytest.mark.skipif(not (REAL_DIR and (Path(REAL_DIR) / "fig-001.png").is_file()),
                    reason="需要论文的图：把环境变量 BOSON_FIG2_DIR 设成 fig-001.png 所在的目录")
def test_real_figure_agrees_with_hard_coded_constants(tmp_path, capsys):
    """用论文的图核对写死的常数（合成的图是按这些常数画的，查不出常数本身的错）。输出写到临时目录，不进仓库。"""
    report = dg.main([REAL_DIR, "--out", str(tmp_path / "out")])
    printed = capsys.readouterr().out
    # 边框：七个面板重新拟合的角与写死的值
    assert report["frame"][0] < 0.3 and report["frame"][1] < 0.5                  # 像素：看得见的角、被遮住的上角
    image = np.asarray(Image.open(Path(REAL_DIR) / "fig-001.png").convert("RGB")).astype(float)
    fitted = np.array([dg.measure_frame(image, k) for k in range(len(dg.TEMPERATURES))])
    step = np.polyfit(np.arange(len(fitted)), fitted[:, [0, 2, 3], 1].mean(axis=1), 1)[0]
    assert step == pytest.approx(dg.PANEL_STEP[1], abs=0.03)                      # 面板之间的平移，像素
    # 比例尺：沿它的方向取深浅剖面，半高处的长度（取离虚线远的那一侧的三条平行线）
    dark = 1.0 - image.max(axis=2) / 255.0
    a, b = dg.SCALE_BAR_ENDS
    along = (b - a) / np.hypot(*(b - a))
    normal, s = np.array([-along[1], along[0]]), np.arange(-50.0, 50.0, 0.02)
    lengths = []
    for offset in (0.5, 1.0, 1.5):
        q = (a + b) / 2 + offset * normal + s[:, None] * along
        on = s[ndi.map_coordinates(dark, [q[:, 1], q[:, 0]], order=1) > 0.5]
        lengths.append(on.max() - on.min())
    assert np.mean(lengths) == pytest.approx(np.hypot(*(b - a)), abs=0.5)         # 74.5 像素，常数是 74.7（±0.7%）
    # 虚线轮廓、色标
    assert report["outline"][0] < 0.002 and report["outline"][1] < 0.002          # μm、斜率
    lo, hi, mean = report["bar"]["ticks_minus_ramp"]
    assert report["bar"]["off_ramp"] == 0.0 and report["bar"]["linearity"] < 0.4 and -0.2 < lo < hi < 0.6 and 0.1 < mean < 0.3
    # 画回去的数字，就是脚本打印的那些
    assert [t for t, _, _ in report["round_trip"]] == list(dg.TEMPERATURES)
    for t, med, p95 in report["round_trip"]:
        assert med == pytest.approx(ROUND_TRIP[t][0], abs=0.02) and p95 == pytest.approx(ROUND_TRIP[t][1], abs=0.05)
        assert f"{med:.2f} / {p95:.2f}" in printed
    # 色标两端：纯白的比例，纯红只在 7.79 K
    assert [e[1] for e in report["ends"]] == [0, 0, 0, 0, 58, 0, 0]
    white = [e[0] / e[2] for e in report["ends"]]
    assert white[0] == pytest.approx(0.765, abs=0.01) and 0.17 < min(white[1:]) and max(white[1:]) < 0.32
    # 虚线占掉的窄桥；信号的横向重心随温度单调
    assert report["bridge_valid"] == pytest.approx((0.552, 1.0, 0.552), abs=0.01)
    assert report["film_valid"] == pytest.approx((0.958, 0.766), abs=0.01)
    assert report["monotonic"] and [t for t, _ in report["centroids"]] == [6.70, 7.35, 7.79, 8.01, 8.25, 8.33]
    assert [c * 1e6 for _, c in report["centroids"]] == pytest.approx([0.054, 0.003, -0.025, -0.046, -0.103, -0.242], abs=0.005)
    assert min(x for _, x in report["fig2c"]) > 0.85 and max(x for _, x in report["fig2c"]) < 1.12 and len(report["fig2c"]) == 6
    # 输出
    cfg = yaml.safe_load((tmp_path / "out" / "setup.yaml").read_text(encoding="utf-8"))
    assert set(cfg) == SETUP_KEYS and set(cfg["device"]) == {"outline", "centre", "angle", "bridge_length"}
    assert cfg["device"]["bridge_length"] == pytest.approx(1.30e-6, abs=0.005e-6)
    arrays = {im["temperature"]: np.load(tmp_path / "out" / im["file"]) for im in cfg["images"]}
    assert np.nanmin(arrays[8.48]) == 0.0 and np.nanmax(arrays[7.79]) == pytest.approx(50.0) and np.nanmax(arrays[8.48]) < 4.0

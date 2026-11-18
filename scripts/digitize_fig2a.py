#!/usr/bin/env python
"""把论文 Fig. 2(a)（Nb 纳米桥在 7 个温度下的近场光电流图）数字化成 M8 的文件夹格式。

数据来源：Jing et al., arXiv:2504.14547 v1, Fig. 2(a)。输出是数字化数据（digitized），不是原始数据。
论文图片有版权，不放进仓库；数字化得到的二维图写到 data/fig2a/（在 .gitignore 里），也不入库。
先从 PDF 中提取内嵌图片（与 digitize_paper_figures.py 相同）：
    pdfimages -png -f 3 -l 4 2504.14547.pdf fig        # fig-001.png 是 Fig. 2
再运行：
    python scripts/digitize_fig2a.py <fig-001.png 所在目录> [--out data/fig2a]

做法：
  1. 图里的 7 个面板是同一个矩形扫描窗口的斜视图（平行四边形），自上而下叠放，每个面板被上面那个遮住一角。
     面板的四个角 → 物理坐标用单应变换（四对点定出的一般射影变换；这张图里它退化成仿射）。
  2. 颜色 → 数值：图里的色条是白 → 红的线性斜坡（R = 255，G = B），数值 = 50·(1 − G/255) nA，纯白是 0。
     离这条斜坡太远的像素（文字、箭头、虚线、比例尺、边框）记为无效。
  3. 颜色在图的像素网格上反演，再用双线性插值取到规则的物理网格上（像素约 20 nm）。
  4. 写出 setup.yaml、每个温度一幅 .npy 和同形状的 valid 掩模、器件轮廓 outline.csv（8.48 K 面板里画的虚线轮廓）。
下面的像素坐标都是按 arXiv v1 的 fig-001.png（2640 × 1172）定的；像素中心取整数坐标。
每次运行都从图里把边框、虚线轮廓重新量一遍，把斜坡与色条上印的刻度对一遍，打印它们与写死的常数的差。
凡是图里读不出来、只能假设的地方都标了 ASSUMED。
"""
import argparse
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
FIG2C_CSV = ROOT / "data" / "digitized" / "fig2c_integrated_nfpc.csv"
SOURCE = "Jing et al., arXiv:2504.14547 v1, Fig. 2(a); digitized, not raw data"
IMAGE_SIZE = (2640, 1172)                        # fig-001.png 的（宽, 高）

# 最上面的面板（8.48 K）四个角的像素坐标 (x, y)，顺序：左、上、右、下（顺时针）。
# 找法：边框是约 1.9 像素宽的黑线；对每条边框线附近的深色像素（按深浅加权）做全最小二乘直线拟合，
# 相邻两条直线求交点。七个面板分别拟合，形状相同（对边平行到 0.01°），只沿 y 平移；这里是七个面板的平均。
# measure_frame() 是同一个办法，每次运行都重新量一遍（与这里的值相差约 0.1 像素）。
PANEL_CORNERS = np.array([[110.79, 228.43], [615.11, 30.08], [784.28, 124.64], [280.00, 323.03]])
# 相邻面板之间的平移（像素）。七个面板各自拟合的角点与"平均角点 + k × 平移"相差不超过 0.13 像素。
PANEL_STEP = np.array([0.0, 133.51])
# 各面板的温度 (K)，自上而下。读自图左侧 T (K) 轴的标注（每个标注有一条短线指到面板的左角）。
# 正文提到其中的 6.70、7.79、8.01、8.25、8.33、8.48 K；Fig. 2(c) 的 11 个温度点里有这 7 个（相差不超过 7 mK）。
# 这些是校准过的温度（setup.yaml 里 calibrated: true）：论文正文写 "All temperatures in this report are
# calibrated (calibration method is detailed in SI)"，SI 第 4 节写 "all temperatures reported are calibrated"。
TEMPERATURES = (8.48, 8.33, 8.25, 8.01, 7.79, 7.35, 6.70)

# 比例尺（"1 μm"，画在 8.48 K 的面板里）的两个端点，像素坐标。
# 找法：它是一条 4.95 像素粗的黑线，方向 29.21°，与面板的短边（29.21°）平行、居中；
# 沿它的方向取深浅剖面，半高处的两个端点相距 74.74 像素（±0.5 像素，即 ±0.7%）。
# 另外两次独立的重读是 74.5 和 74.55 像素（短 0.25%，在上面的误差之内），常数没有改。
SCALE_BAR_ENDS = np.array([[224.87, 232.90], [290.09, 269.37]])
# ASSUMED：比例尺在面板平面内（沿短边）正好是 1 μm。图里印的是 "1 μm"，作者画得有多准不知道。
# 旁证：Fig. 2(b) 的坐标轴给出的窗口、窄桥的长和宽与这里定的尺度一致到 0.3%（见下），所以长度的绝对尺度按约 ±1% 看待。
SCALE_BAR_LENGTH = 1.0e-6                        # m
# 扫描窗口的长宽比（长边 / 短边，物理尺寸）。比例尺只给出短边方向的尺度，长边方向因斜视而尺度不同，要另定。
# ASSUMED：面内两个方向等比例（斜视图只是把一幅正方形像素的图斜着放）。取 2.5，范围 2.50–2.51。三个估计：
#   2.500        按正交投影解出视角（面板两条边的方向 −21.47° 和 29.21° 给出方位角 40.0°、仰角 28.0°，
#                长边、短边方向的缩短系数是 0.823 和 0.736），这一条就是等比例的假设本身；
#   2.50 ± 0.01  面板里虚线轮廓四条锥形边的斜率，与 Fig. 2(b) 里同一条虚线的斜率之比是 0.996–1.003；
#   2.50–2.51    Fig. 2(b) 的坐标框（论文说 (b) 由 (a) 的数据得到）：框线中心之间 307.4–308.4 × 770.0 像素，
#                刻度 118.56–118.70 像素/μm，即 (2.59–2.60) × 6.49 μm；这里按比例尺定的窗口是 2.594 × 6.486 μm，相差不到 0.3%。
# 取 2.5 时输出的像素正好是正方形。
ASPECT = 2.5
SHAPE = (130, 325)                               # 输出数组的 (ny, nx)：像素是正方形，约 20 nm
# 图的像素在样品上的间距：沿图的水平方向约 10 nm，沿竖直方向约 21 nm（斜视），所以输出像素不取得比 20 nm 更小。

# 窄桥中心在面板里的位置（沿长边、短边的比例，0–1），以及窄桥轴线相对长边的角度。
# 找法：8.48 K 的面板里有黑色虚线画的器件轮廓（见下面的 OUTLINE_LINES）；中心取窄桥两条边的中线、四个拐点的中点。
# 窄桥两条边与长边平行到 0.07°，所以角度取 0。读轮廓的精度约 ±0.01 μm；轮廓本身画得准不准不知道。
# ASSUMED：其余六个面板没有画轮廓，假设它们与 8.48 K 的面板对齐（同一个中心和角度）；对齐的不确定度按约 ±0.1 μm、±1° 看待。
DEVICE_CENTRE_FRACTION = (0.5007, 0.4876)
DEVICE_ANGLE = 0.0                               # 度：器件的 u 轴沿数组的 +x（面板的长边，图里从左角指向上角）
# 0° 还是 180°、v 的正负：把数字化的七幅图逐像素取"信号最大的温度"，得到的图与 Fig. 2(b) 对比，
# 窄桥一侧转变温度最低的那一条（Fig. 2(b) 里窄桥右侧 x > 0 的蓝色区，主要在 y = −0.3 到 1.2 μm）落在 v > 0、u = −0.4 到 1.1 μm：
# 数组的 +x 对应 Fig. 2(b) 的 +y，数组的 +y 对应 Fig. 2(b) 的 +x。
# ASSUMED：斜视图没有镜像（看到的是从上往下看的面）。若有镜像，v 要反号。旁证除了上面的对比，还有轮廓本身：
# 四条锥形边里斜率不同的那一条，在这里位于 (−u, +v)，在 Fig. 2(b) 里位于 (−y, +x)。

# 器件轮廓：8.48 K 的面板里画的黑色虚线，分成六段（窄桥的两条边、四条锥形边），每段是一条直线 v = 斜率 · u + 截距。
# 器件坐标，单位 μm，原点是上面的窄桥中心；名字里 left / right 是 u < 0 / u > 0，+ / − 是 v 的正负。
# 找法（measure_outline()，每次运行都重新量一遍）：面板内的深色像素换到器件坐标，每条线上按间断分成一段段虚线，
# 求每段的重心，对重心做直线拟合；各段重心的残差约 1 nm。左下那条线最靠外的一段与 "1 μm" 的字连在一起，不用。
# 结果：窄桥宽 0.195 μm（半宽 0.0976 μm），四个拐点在 u = −0.653、−0.654、+0.651、+0.642 μm（窄桥长 1.300 μm），
# 锥形边每侧的斜率 0.299–0.301，只有 (−u, +v) 那一条是 0.313。
# 核对：Fig. 2(b) 里的虚线逐行读（每一行找框内的黑色像素，坐标由刻度线定）：窄桥两条边在 x = −0.1306、+0.0649 μm
# （宽 0.1955 μm），四个拐点在 |y| = 0.650 μm（窄桥长 1.300 μm），三条锥形边的斜率 0.300、(−y, +x) 那一条 0.313。
# 两张图画的是同一个轮廓。data/digitized/fig2b_outline.csv 每 0.25 μm 才有一行，定不出拐点，这里不用它。
OUTLINE_LINES = {
    "bridge+": (0.0002, 0.0970), "bridge-": (0.0012, -0.0983),
    "left+": (-0.3126, -0.1072), "left-": (0.2991, 0.0964),
    "right+": (0.3011, -0.0989), "right-": (-0.2999, 0.0949),
}

# 色标：白 → 红的线性斜坡，R = 255、G = B；数值 = 50·(1 − G/255) nA，纯白（G = 255）是 0，纯红（G = 0）是 50。
# 依据：色条内部每一行都是 R = 255、G = B；G 随行号线性变化，直线拟合的残差最大 1.4 级（0.27 nA）；
# 这条直线在 50、25、0 三个刻度的位置给出 49.96、24.78、−0.34 nA，与刻度相差不超过 0.34 nA，在读数误差（约 ±0.4 nA）之内。
# 所以直接用斜坡。若改按"颜色在色条上的行位置"读数，纯白会读成 0.18 nA，七幅图的数值平均高出 0.21–0.26 nA。
# check_colour_bar() 每次运行都把斜坡与色条上印的刻度对一遍。
# ASSUMED：nA 的绝对刻度照色条的标注（0–50 nA），没有别的依据（放大器增益、解调方式都不知道）；读数的系统误差约 ±0.4 nA。
# ASSUMED：七个面板共用这一个色条（图里只画了一个，图注没有说）。旁证只有 fig2c_ratios()：各幅图的平均信号与 Fig. 2(c) 的积分信号成比例。
RAMP_COLOURS = np.array([[255.0, 255.0, 255.0], [255.0, 0.0, 0.0]])
RAMP_VALUES = np.array([0.0, 50.0])
# 色条（NFPC (nA)，在 (a) 的右上角）：取色的列范围、行范围（半开区间），以及刻度的 (行坐标, 数值)。只用来核对上面的斜坡。
# 找法：色条的边框是深灰色（38, 38, 38），内部是第 97–373 行、第 814–831 列。标注 50 和 0 在色条的两端
# （内部的上、下边缘，行坐标 96.5 和 373.5），25 的刻度线中心在第 235.2 行，与中点 235.0 相差 0.2 行：刻度是线性的。
COLOUR_BAR = {"cols": (815, 831), "rows": (97, 374), "ticks": ((96.5, 50.0), (235.2, 25.0), (373.5, 0.0))}

# 颜色离斜坡的最大允许距离（RGB 欧氏距离，0–255 的单位）。没有标注的五个面板里，离边框 2.5 像素以外的像素
# 全部正好落在斜坡上（距离 0）。有标注的两个面板（7.79 K、8.48 K）里有 2.6% 和 3.9% 的像素被黑色描过，
# 它们的距离从 1 一直到 255（一半以上是纯黑，255）；落在 0.5 和 2 之间的不到 0.1%，所以阈值取在这个空档里。
MAX_DISTANCE = 2.0
FRAME_MARGIN = 2.5                               # 像素：离面板边框（以及上面那个面板的边框）这么近的像素不要
GROW_INVALID = 1                                 # 像素：无效像素再向外扩这么多（抗锯齿的边缘颜色只偏一点，单靠距离判不出来）


# ---------------------------------------------------------------- 单应变换
def homography(src_pts, dst_pts):
    """由 N ≥ 4 对点求射影变换 H（3 × 3，归一到 H[2, 2] = 1）：dst ~ H · (x, y, 1)。

    四对点时是精确解，多于四对时是最小二乘解（直接线性变换法，先把两组点各自平移缩放到量级 1）。
    面板只是平移缩放时 H 退化成缩放加平移。
    """
    src, dst = np.asarray(src_pts, float), np.asarray(dst_pts, float)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or len(src) < 4:
        raise ValueError("homography 需要两组形状相同的点，各 N × 2，N ≥ 4")

    def normalise(p):
        c = p.mean(axis=0)
        s = np.sqrt(2.0) / np.sqrt(((p - c) ** 2).sum(axis=1).mean())
        return (p - c) * s, np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])

    a, ta = normalise(src)
    b, tb = normalise(dst)
    rows = []
    for (x, y), (u, v) in zip(a, b):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    h = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 3)
    H = np.linalg.inv(tb) @ h @ ta
    return H / H[2, 2] if abs(H[2, 2]) > 1e-12 * np.abs(H).max() else H / np.linalg.norm(H)


def apply_homography(H, pts):
    """把点 (…, 2) 按 H 变换，返回同样形状的数组。"""
    p = np.asarray(pts, float)
    q = np.c_[p.reshape(-1, 2), np.ones(p.size // 2)] @ np.asarray(H, float).T
    return (q[:, :2] / q[:, 2:3]).reshape(p.shape)


# ---------------------------------------------------------------- 颜色 ↔ 数值
def read_colour_bar(image, cols, rows, ticks):
    """读竖直的色条：每一行取 cols 范围内各列的中位数颜色；数值由刻度的 (行坐标, 数值) 分段线性插值。

    返回 (bar_colours (n, 3), bar_values (n,))，按行号排列。
    """
    colours = np.median(np.asarray(image, float)[rows[0]:rows[1], cols[0]:cols[1]], axis=1)
    t = np.array(sorted(ticks), float)
    return colours, np.interp(np.arange(rows[0], rows[1]), t[:, 0], t[:, 1])


def _bar_table(bar_colours, bar_values):
    """色条的颜色表：相同的颜色合并（数值取平均），按数值从小到大排列。"""
    colours, inverse = np.unique(np.asarray(bar_colours, float), axis=0, return_inverse=True)
    inverse = np.ravel(inverse)
    values = np.bincount(inverse, weights=np.asarray(bar_values, float)) / np.bincount(inverse)
    order = np.argsort(values)
    return colours[order], values[order]


def colour_to_value(rgb_image, bar_colours, bar_values, max_distance, refine=True, return_distance=False):
    """颜色 → 数值。每个像素找颜色表里最近的颜色（RGB 欧氏距离），取它的数值；距离超过 max_distance 的像素无效。

    refine=True 时再到颜色表里相邻两个颜色之间的线段上找最近点，数值按它在线段上的位置插值。
    颜色表只有两个颜色（RAMP_COLOURS）时，这就是把像素投影到那条斜坡上、数值线性插值。
    返回 (values, valid)，形状同图；无效像素的 values 是 NaN。return_distance=True 时多返回颜色距离。
    """
    img = np.asarray(rgb_image, float)
    pix = img.reshape(-1, 3)
    colours, values = _bar_table(bar_colours, bar_values)
    dist, idx = cKDTree(colours).query(pix)
    val = values[idx]
    if refine and len(colours) > 1:
        for step in (-1, 1):
            j = np.clip(idx + step, 0, len(colours) - 1)
            seg = colours[j] - colours[idx]
            len2 = (seg ** 2).sum(axis=1)
            t = np.clip(((pix - colours[idx]) * seg).sum(axis=1) / np.where(len2 > 0, len2, 1.0), 0.0, 1.0)
            d = np.linalg.norm(pix - colours[idx] - t[:, None] * seg, axis=1)
            better = d < dist
            dist = np.where(better, d, dist)
            val = np.where(better, values[idx] + t * (values[j] - values[idx]), val)
    valid = dist <= max_distance
    out = np.where(valid, val, np.nan).reshape(img.shape[:2]), valid.reshape(img.shape[:2])
    return (*out, dist.reshape(img.shape[:2])) if return_distance else out


def value_to_colour(values, bar_colours, bar_values):
    """数值 → 颜色（颜色表的逆过程，用于把数字化的结果画回去核对）。超出范围的取两端的颜色。"""
    colours, table = _bar_table(bar_colours, bar_values)
    v = np.asarray(values, float)
    return np.stack([np.interp(v, table, colours[:, c]) for c in range(3)], axis=-1)


# ---------------------------------------------------------------- 面板
def quad_distance(pts, corners):
    """点到凸四边形各边的带符号距离的最小值：内部为正、外部为负（单位同坐标）。"""
    pts, corners = np.asarray(pts, float), np.asarray(corners, float)
    centre = corners.mean(axis=0)
    d = np.full(len(pts), np.inf)
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        e = (b - a) / np.hypot(*(b - a))
        n = np.array([-e[1], e[0]])
        n = n if (centre - a) @ n > 0 else -n
        d = np.minimum(d, (pts - a) @ n)
    return d


def resample(values, valid, H, shape, pixel):
    """把 (values, valid) 从图的像素网格取到规则的物理网格上（双线性插值）。

    H：物理坐标 (x, y)，m → 图的像素坐标 (列, 行)。输出像素 (j, i) 的中心在 ((i + 0.5)·dx, (j + 0.5)·dy)。
    参加插值的源像素都有效，输出像素才有效；无效处是 NaN。
    """
    ny, nx = shape
    X, Y = np.meshgrid((np.arange(nx) + 0.5) * pixel[0], (np.arange(ny) + 0.5) * pixel[1])
    p = apply_homography(H, np.c_[X.ravel(), Y.ravel()])
    coords = [p[:, 1], p[:, 0]]
    weight = ndi.map_coordinates(np.asarray(valid, float), coords, order=1, mode="constant", cval=0.0)
    v = ndi.map_coordinates(np.where(valid, values, 0.0), coords, order=1, mode="constant", cval=0.0)
    ok = weight > 1.0 - 1e-6
    return np.where(ok, v, np.nan).reshape(shape), ok.reshape(shape)


def digitize_panel(image, corners, size, shape, bar_colours, bar_values, max_distance=MAX_DISTANCE,
                   occluders=(), margin=FRAME_MARGIN, grow=GROW_INVALID):
    """数字化一个面板。

    corners：面板四个角在图里的像素坐标 (x, y)，依次对应物理坐标 (0, 0)、(Lx, 0)、(Lx, Ly)、(0, Ly)；
    size = (Lx, Ly)，m；shape = (ny, nx)。occluders：盖在这个面板上面的四边形（它们的内部记为无效）。
    返回 dict：values、valid（规则网格上）、pixel = (dx, dy)、H（物理坐标 → 图的像素坐标）、
    distance（面板内没被遮住、离边框 margin 以外的像素到颜色表的颜色距离，一维，用来看阈值取得合不合理）、
    ends = (数值在颜色表下端的图像素数, 在上端的图像素数, 有效的图像素数)：落在两端的值可能被色标截断了。
    """
    image, corners = np.asarray(image, float), np.asarray(corners, float)
    lx, ly = size
    H = homography([(0, 0), (lx, 0), (lx, ly), (0, ly)], corners)
    x0, y0 = np.maximum(np.floor(corners.min(axis=0)).astype(int) - 2, 0)
    x1, y1 = np.minimum(np.ceil(corners.max(axis=0)).astype(int) + 3, image.shape[1::-1])
    yy, xx = np.mgrid[y0:y1, x0:x1]
    pts = np.c_[xx.ravel(), yy.ravel()].astype(float)
    box = (y1 - y0, x1 - x0)
    depth = quad_distance(pts, corners).reshape(box)
    seen, clear = depth > 0, depth > margin                               # 在面板内、没被遮住；clear 还要离开边框 margin
    for occ in occluders:
        depth = quad_distance(pts, occ).reshape(box)
        seen, clear = seen & (depth < 0), clear & (depth < -margin)
    values, on_bar, dist = colour_to_value(image[y0:y1, x0:x1], bar_colours, bar_values, max_distance, return_distance=True)
    if grow:
        on_bar = ndi.binary_erosion(on_bar | ~seen, structure=np.ones((3, 3)), iterations=grow, border_value=1)
    good = on_bar & clear
    ends = (int((values[good] <= np.min(bar_values)).sum()), int((values[good] >= np.max(bar_values)).sum()), int(good.sum()))
    full_values, full_valid = np.full(image.shape[:2], np.nan), np.zeros(image.shape[:2], bool)
    full_values[y0:y1, x0:x1], full_valid[y0:y1, x0:x1] = values, good
    pixel = (lx / shape[1], ly / shape[0])
    out_values, out_valid = resample(full_values, full_valid, H, shape, pixel)
    return {"values": out_values, "valid": out_valid, "pixel": pixel, "H": H, "distance": dist[clear], "ends": ends}


def round_trip(image, panel, bar_colours, bar_values, corners, occluders=(), margin=FRAME_MARGIN):
    """把数字化的结果按颜色表变回颜色、投回图里，与原图逐像素比较。

    只比较面板内没被遮住、离边框 margin 以外、而且数字化结果有效的像素。返回这些像素上的颜色距离（一维数组）。
    """
    image, corners = np.asarray(image, float), np.asarray(corners, float)
    x0, y0 = np.floor(corners.min(axis=0)).astype(int)
    x1, y1 = np.ceil(corners.max(axis=0)).astype(int) + 1
    yy, xx = np.mgrid[y0:y1, x0:x1]
    pts = np.c_[xx.ravel(), yy.ravel()].astype(float)
    keep = quad_distance(pts, corners) > margin
    for occ in occluders:
        keep &= quad_distance(pts, occ) < -margin
    pts = pts[keep]
    xy = apply_homography(np.linalg.inv(panel["H"]), pts)
    coords = [xy[:, 1] / panel["pixel"][1] - 0.5, xy[:, 0] / panel["pixel"][0] - 0.5]
    weight = ndi.map_coordinates(panel["valid"].astype(float), coords, order=1, mode="nearest")
    v = ndi.map_coordinates(np.where(panel["valid"], panel["values"], 0.0), coords, order=1, mode="nearest")
    ok = weight > 1.0 - 1e-6
    back = value_to_colour(v[ok], bar_colours, bar_values)
    original = image[pts[ok, 1].astype(int), pts[ok, 0].astype(int)]
    return np.linalg.norm(back - original, axis=1)


# ---------------------------------------------------------------- 器件轮廓和输出
def outline_kinks(lines=OUTLINE_LINES):
    """四个拐点（锥形边与同一侧的窄桥边的交点）的 u，μm：{"left+": …, "left-": …, "right+": …, "right-": …}。"""
    out = {}
    for name, (slope, intercept) in lines.items():
        if not name.startswith("bridge"):
            b_slope, b_intercept = lines["bridge" + name[-1]]
            out[name] = (b_intercept - intercept) / (slope - b_slope)
    return out


def outline_edges(u, lines=OUTLINE_LINES):
    """轮廓在各个 u（μm）处的下边界和上边界 (v−, v+)，μm：薄膜是 v− < v < v+。锥形边向外张开，所以上边界是三条 + 线里最大的。"""
    u = np.asarray(u, float)
    at = lambda sign: np.stack([lines[part + sign][0] * u + lines[part + sign][1] for part in ("bridge", "left", "right")])
    return at("-").min(axis=0), at("+").max(axis=0)


def outline_polygon(lines=OUTLINE_LINES, extend_to=5.0e-6):
    """由六条直线拼出闭合的多边形，器件坐标 (u, v)，m：四个拐点，加上四条锥形边在 u = ±extend_to 处的端点。

    虚线只画到面板的边缘（|u| ≈ 3.2 μm）。更远的部分按锥形边的直线外推到 ±extend_to，是 ASSUMED：
    再往外论文没有画；外推是为了让窗口之外也有薄膜（热扩散的计算域比扫描窗口大）。
    返回 (9, 2) 的数组，首尾是同一个顶点。
    """
    e, kinks = extend_to * 1e6, outline_kinks(lines)
    on = lambda name, u: (u, lines[name][0] * u + lines[name][1])
    poly = [on("left-", -e), on("bridge-", kinks["left-"]), on("bridge-", kinks["right-"]), on("right-", e),
            on("right+", e), on("bridge+", kinks["right+"]), on("bridge+", kinks["left+"]), on("left+", -e)]
    return np.array(poly + poly[:1]) * 1e-6


def bridge_length(lines=OUTLINE_LINES):
    """窄桥的长度，m：左、右拐点之间的距离，两条边取平均。"""
    k = outline_kinks(lines)
    return float(round(0.5 * (k["right+"] - k["left+"] + k["right-"] - k["left-"]) * 1e-6, 9))


def device_coordinates(shape, pixel, centre, angle):
    """数组各像素中心的器件坐标 (U, V)，m。约定与读取程序相同：u 的单位向量是 (cos, sin)，y 朝行号增大的方向。"""
    ny, nx = shape
    X, Y = np.meshgrid((np.arange(nx) + 0.5) * pixel[0] - centre[0], (np.arange(ny) + 0.5) * pixel[1] - centre[1])
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    return X * c + Y * s, -X * s + Y * c


def transverse_centroid(values, valid, U, V, pixel, half_length=0.5e-6, half_width=0.7e-6, percentile=10.0):
    """信号在窄桥处的横向重心（v 方向），m。

    取 |u| < half_length、|v| < half_width 的有效像素，按 v 分档（档宽一个像素）沿 u 平均成横向剖面，
    减去剖面的第 percentile 百分位（基线），负的归零，求重心。没有数据时返回 NaN。
    """
    m = valid & (np.abs(U) < half_length) & (np.abs(V) < half_width)
    if not m.any():
        return float("nan")
    k = np.round((V[m] - V[m].min()) / pixel).astype(int)
    n = np.bincount(k)
    profile = np.bincount(k, weights=values[m])[n > 0] / n[n > 0]
    v = np.bincount(k, weights=V[m])[n > 0] / n[n > 0]
    w = np.clip(profile - np.percentile(profile, percentile), 0.0, None)
    return float((w * v).sum() / w.sum()) if w.sum() > 0 else float("nan")


def fig2c_ratios(panels, csv_path=FIG2C_CSV, floor=0.1):
    """各幅图的平均信号（在所有图都有效的像素上平均，归一到最大的那一幅）与 Fig. 2(c) 数字化的积分信号（归一化）之比。

    panels：[(温度 K, values, valid), …]。返回 [(温度, 比值), …]，温度从低到高；Fig. 2(c) 的值小于 floor 的温度不算
    （8.48 K 那一点接近 0）。找不到 CSV 时返回空表。七个面板若共用一个线性色标，这些比值应当接近 1。
    """
    if not Path(csv_path).exists():
        return []
    rows = [ln.split(",") for ln in Path(csv_path).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")][1:]
    ref_t, ref = np.array([[float(x) for x in row] for row in rows]).T
    common = np.all([valid for _, _, valid in panels], axis=0)
    mean = {t: float(values[common].mean()) for t, values, _ in panels}
    top = max(mean.values())
    out = []
    for t in sorted(mean):
        k = int(np.argmin(np.abs(ref_t - t)))
        if abs(ref_t[k] - t) < 0.02 and ref[k] > floor and top > 0:
            out.append((t, mean[t] / top / ref[k]))
    return out


def file_stem(temperature):
    return f"nfpc_{temperature:.2f}K".replace(".", "p")


def write_folder(folder, panels, pixel, outline, centre, angle, source, notes, unit="nA", device_extra=None):
    """写 M8 的文件夹：setup.yaml、outline.csv、每个温度一幅 .npy 和 _valid.npy。

    panels：[(温度 K, values, valid), …]，按温度从低到高写。centre：窄桥中心在数组坐标里的位置 (x, y)，m；
    angle：器件的 u 轴相对数组 +x 轴的角度（度），u 的单位向量是 (cos, sin)，y 朝行号增大的方向。
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    images = []
    for temperature, values, valid in sorted(panels, key=lambda p: p[0]):
        stem = file_stem(temperature)
        np.save(folder / f"{stem}.npy", np.where(valid, values, np.nan).astype(np.float64))
        np.save(folder / f"{stem}_valid.npy", np.asarray(valid, bool))
        images.append({"temperature": float(temperature), "file": f"{stem}.npy", "valid": f"{stem}_valid.npy"})
    lines = ["# 器件轮廓：闭合多边形的顶点，器件坐标（u 沿电流，v 横向，原点在窄桥中心），单位 m", "u_m,v_m"]
    lines += [f"{u:.6e},{v:.6e}" for u, v in np.asarray(outline, float)]
    (folder / "outline.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    setup = {
        "label": "digitized",
        "source": source,
        "pixel": [float(pixel[0]), float(pixel[1])],
        "fast_axis": None,
        "unit": unit,
        "scale": 1.0,
        "temperature": {"calibrated": True},
        "images": images,
        "device": {"outline": "outline.csv", "centre": [float(centre[0]), float(centre[1])], "angle": float(angle), **(device_extra or {})},
        "notes": notes,
    }
    (folder / "setup.yaml").write_text(yaml.safe_dump(setup, allow_unicode=True, sort_keys=False, width=1000), encoding="utf-8")
    return setup


# ---------------------------------------------------------------- Fig. 2(a) 本身
def panel_corners(k):
    """第 k 个面板（自上而下，0 是 8.48 K）的四个角。顺序：左、上、右、下，对应物理坐标 (0,0)、(Lx,0)、(Lx,Ly)、(0,Ly)。"""
    return PANEL_CORNERS + k * PANEL_STEP


def panel_size():
    """扫描窗口的物理尺寸 (Lx, Ly)，m：短边由比例尺定，长边 = 短边 × ASPECT。"""
    short_px = np.hypot(*(PANEL_CORNERS[3] - PANEL_CORNERS[0]))
    bar_px = np.hypot(*(SCALE_BAR_ENDS[1] - SCALE_BAR_ENDS[0]))
    ly = short_px / bar_px * SCALE_BAR_LENGTH
    return ASPECT * ly, ly


def _darkness_along(dark, p0, p1, n=200):
    """线段 p0 → p1 上的平均深浅（dark：0 = 白，1 = 黑），避开两端各 10%。"""
    t = np.linspace(0.1, 0.9, n)[:, None]
    p = np.asarray(p0, float) * (1 - t) + np.asarray(p1, float) * t
    return float(ndi.map_coordinates(dark, [p[:, 1], p[:, 0]], order=1).mean())


def check_figure(image):
    """确认图片是 arXiv v1 的 Fig. 2：尺寸对，每个面板左下、右下两条边框线和比例尺都在写死的位置上。"""
    if image.shape[:2] != IMAGE_SIZE[::-1]:
        raise ValueError(f"图片是 {image.shape[1]} × {image.shape[0]}，应当是 {IMAGE_SIZE[0]} × {IMAGE_SIZE[1]}（arXiv v1 的 fig-001.png）")
    dark = 1.0 - np.asarray(image, float).max(axis=2) / 255.0
    for k, temperature in enumerate(TEMPERATURES):
        left, _, right, bottom = panel_corners(k)
        for a, b in ((left, bottom), (bottom, right)):
            if _darkness_along(dark, a, b) < 0.7:
                raise ValueError(f"{temperature} K 的面板边框不在预期的位置：图片与 arXiv v1 的 Fig. 2 不一致，像素坐标要重新定")
    if _darkness_along(dark, *SCALE_BAR_ENDS) < 0.9:
        raise ValueError("比例尺不在预期的位置：图片与 arXiv v1 的 Fig. 2 不一致")


def measure_frame(image, k):
    """从图里重新量第 k 个面板的边框，返回四个角的像素坐标（顺序同 panel_corners），用来核对 PANEL_CORNERS 和 PANEL_STEP。

    每条边：在写死的位置附近沿法向取深浅剖面，求深色的重心；对这些重心做全最小二乘直线拟合（去掉偏离超过 3σ 的点）。
    两端各 6% 和被上面的面板遮住的一段不用。相邻两条直线的交点就是角。被遮住的上角是由看得见的两段外推出来的。
    """
    dark = 1.0 - np.asarray(image, float).max(axis=2) / 255.0
    corners = panel_corners(k)
    offsets = np.arange(-5.0, 5.01, 0.25)
    fits = []
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        along = (b - a) / np.hypot(*(b - a))
        normal = np.array([-along[1], along[0]])
        c = a + np.linspace(0.06, 0.94, 400)[:, None] * (b - a)
        if k:
            c = c[quad_distance(c, panel_corners(k - 1)) < -6.0]
        p = c[:, None, :] + offsets[None, :, None] * normal
        profile = ndi.map_coordinates(dark, [p[..., 1].ravel(), p[..., 0].ravel()], order=1).reshape(p.shape[:2])
        w = np.clip(profile - 0.4, 0.0, None)                             # 面板外面的底色最深约 0.3
        ok = profile.max(axis=1) > 0.8
        q = (c + ((w * offsets).sum(axis=1) / np.where(ok, w.sum(axis=1), 1.0))[:, None] * normal)[ok]
        for _ in range(3):
            centre = q.mean(axis=0)
            direction = np.linalg.svd(q - centre)[2][0]
            r = (q - centre) @ np.array([-direction[1], direction[0]])
            q = q[np.abs(r) <= max(3.0 * r.std(), 0.15)]
        fits.append((centre, direction))
    out = []
    for (p0, d0), (p1, d1) in zip(fits[-1:] + fits[:-1], fits):           # 角 i 是边 i−1 和边 i 的交点
        out.append(p0 + np.linalg.solve(np.array([d0, -d1]).T, p1 - p0)[0] * d0)
    return np.array(out)


def measure_outline(image, lines=OUTLINE_LINES, band=0.05, min_pixels=8, reject=0.004):
    """从图里重新拟合 8.48 K 面板里的虚线轮廓，返回 {名字: (斜率, 截距 μm)}，用来核对 OUTLINE_LINES。

    面板内的深色像素换到器件坐标（μm）。每条线取 lines 给的位置 ±band 以内、在它自己那一段 u 范围里的像素，
    按 u 的间断分成一段段虚线（少于 min_pixels 个像素的不要），求每段的重心（按深浅加权），对重心做直线拟合；
    残差超过 reject 的虚线段去掉（左下那条线最靠外的一段与 "1 μm" 的字连在一起），再拟合一次。
    """
    image = np.asarray(image, float)
    size, corners = panel_size(), panel_corners(0)
    H = homography([(0, 0), (size[0], 0), size, (0, size[1])], corners)
    x0, y0 = np.floor(corners.min(axis=0)).astype(int)
    x1, y1 = np.ceil(corners.max(axis=0)).astype(int) + 1
    yy, xx = np.mgrid[y0:y1, x0:x1]
    pts = np.c_[xx.ravel(), yy.ravel()].astype(float)
    dark = 1.0 - image[y0:y1, x0:x1].max(axis=2).ravel() / 255.0
    keep = (dark > 0.3) & (quad_distance(pts, corners) > FRAME_MARGIN + 1.0)
    xy = apply_homography(np.linalg.inv(H), pts[keep]) - np.array(DEVICE_CENTRE_FRACTION) * size
    c, s = np.cos(np.deg2rad(DEVICE_ANGLE)), np.sin(np.deg2rad(DEVICE_ANGLE))
    u_all, v_all, w_all = (xy[:, 0] * c + xy[:, 1] * s) * 1e6, (-xy[:, 0] * s + xy[:, 1] * c) * 1e6, dark[keep]
    kinks, out = outline_kinks(lines), {}
    for name, (slope, intercept) in lines.items():
        lo, hi = {"bridge": (kinks["left" + name[-1]], kinks["right" + name[-1]]), "left": (-np.inf, kinks["left" + name[-1]]),
                  "right": (kinks["right" + name[-1]], np.inf)}[name[:-1]]
        m = (u_all > lo) & (u_all < hi) & (np.abs(v_all - slope * u_all - intercept) < band)
        order = np.argsort(u_all[m])
        u, v, w = u_all[m][order], v_all[m][order], w_all[m][order]
        dashes = [d for d in np.split(np.arange(len(u)), np.where(np.diff(u) > 0.03)[0] + 1) if len(d) >= min_pixels]
        if len(dashes) < 3:
            raise ValueError(f"8.48 K 的面板里找不到虚线轮廓的 {name} 段：图片与 arXiv v1 的 Fig. 2 不一致")
        cu = np.array([np.average(u[d], weights=w[d]) for d in dashes])
        cv = np.array([np.average(v[d], weights=w[d]) for d in dashes])
        ok = np.abs(cv - np.polyval(np.polyfit(cu, cv, 1), cu)) < reject
        out[name] = tuple(float(x) for x in np.polyfit(cu[ok], cv[ok], 1))
    return out


def check_colour_bar(image):
    """把斜坡（RAMP_COLOURS、RAMP_VALUES）与图里的色条对一遍。返回 dict：

    off_ramp：色条各行的颜色离斜坡的最大 RGB 距离（0 表示色条的颜色全在斜坡上）；
    ticks_minus_ramp：色条各行按印出来的刻度（行位置）读的数值减去按斜坡读的数值，(最小, 最大, 平均)，nA；
    linearity：斜坡数值对行号做直线拟合的最大残差，nA（色条的颜色随位置是不是线性的）。
    """
    colours, by_ticks = read_colour_bar(image, **COLOUR_BAR)
    by_ramp, _, dist = colour_to_value(colours[None], RAMP_COLOURS, RAMP_VALUES, np.inf, return_distance=True)
    by_ramp, diff, rows = by_ramp[0], by_ticks - by_ramp[0], np.arange(*COLOUR_BAR["rows"])
    inner = (by_ramp > RAMP_VALUES.min()) & (by_ramp < RAMP_VALUES.max())
    resid = by_ramp[inner] - np.polyval(np.polyfit(rows[inner], by_ramp[inner], 1), rows[inner]) if inner.sum() > 2 else np.array([np.inf])
    return {"off_ramp": float(dist.max()), "ticks_minus_ramp": (float(diff.min()), float(diff.max()), float(diff.mean())),
            "linearity": float(np.abs(resid).max())}


def make_notes(pixel, size, report):
    """setup.yaml 里的 notes：一段文字，逐句拼起来。report 是 main() 里算出来的核对数字。"""
    r, minus = report, lambda text: text.replace("-", "−")
    ends_top, ends_rest = r["ends"][0], r["ends"][1:]
    white = [100.0 * low / n for low, _, n in ends_rest]
    red = [f"{t:.2f} K 的面板里 {e[1]} 个" for t, e in zip(TEMPERATURES, r["ends"]) if e[1]]
    ratios = [x for _, x in r["fig2c"]]
    lo, hi, mean = r["bar"]["ticks_minus_ramp"]
    width = OUTLINE_LINES["bridge+"][1] - OUTLINE_LINES["bridge-"][1]
    slopes = sorted(abs(OUTLINE_LINES[name][0]) for name in ("left-", "right+", "right-"))
    drift = [c for _, c in r["centroids"]]
    trend = f"随温度升高单调地移向 {'−v' if drift[-1] < drift[0] else '+v'} 一侧" if r["monotonic"] else "随温度不是单调变化的"
    top_bridge, six_bridge, all_bridge = (100.0 * x for x in r["bridge_valid"])
    six_film, all_film = (100.0 * x for x in r["film_valid"])
    parts = [
        "论文 Fig. 2(a) 的数字化结果，不是原始数据。",
        # 长度
        f"长度：扫描窗口 {size[0] * 1e6:.2f} × {size[1] * 1e6:.2f} μm。",
        "短边由图里的 1 μm 比例尺定（读数 ±0.7%；ASSUMED：比例尺在面板平面内正好是 1 μm）。",
        f"长边 = 短边 × {ASPECT}（ASSUMED：面内两个方向等比例；由视角、虚线轮廓的斜率、Fig. 2(b) 的坐标框三种办法估计，范围 2.50–2.51）。",
        "Fig. 2(b) 的坐标轴给出的窗口（(2.59–2.60) × 6.49 μm）、窄桥的长和宽与这里的尺度一致到 0.3%，长度的绝对尺度按约 ±1% 看待。",
        f"数组的 x 沿面板的长边（图里从左角到上角），y 沿短边（从左角到下角）；像素 {pixel[0] * 1e9:.2f} nm，",
        "由图的像素（在样品上的间距约 10 nm 和 21 nm）双线性插值得到；相邻像素的噪声是相关的",
        "（6.70、7.35、8.01 K 三幅图信号平缓处：相邻像素的相关系数沿 x 约 0.6、沿 y 约 0.7，隔一个像素 0.0–0.3）；",
        "原始扫描的像素大小和快轴方向从图里读不出来。",
        # 数值
        "数值：图里的色条是白 → 红的线性斜坡（R = 255，G = B），数值 = 50·(1 − G/255) nA，分辨率约 0.2 nA。",
        minus(f"色条上各行按印出来的刻度（行位置）读的数值减去斜坡的数值是 {lo:+.2f} 到 {hi:+.2f} nA（平均 {mean:+.2f}），"),
        "读数的系统误差按约 ±0.4 nA 看待。",
        "ASSUMED：nA 的绝对刻度照色条的标注（0–50 nA），没有别的依据。",
        "ASSUMED：七个面板共用这一个色条（图里只画了一个，图注没有说）。",
        (f"旁证：七幅图共同有效的像素上的平均信号（归一到最大的一幅）与 Fig. 2(c) 的积分信号之比是 {min(ratios):.2f}–{max(ratios):.2f}，"
         "与共用一个线性色标相符。" if ratios else ""),
        "色标两端之外的数值被截断。纯白存成 0：它是色标的下端，代表所有不高于 0 的值，负值被截成 0",
        "（色条最下面两行也是纯白，按刻度相当于 0–0.4 nA，所以纯白也可能包括这样小的正值）；",
        f"有效的图像素里纯白占 {min(white):.0f}%–{max(white):.0f}%（8.48 K 是 {100.0 * ends_top[0] / ends_top[2]:.0f}%），",
        "所以信号小的地方求和或平均会偏高。",
        f"纯红（≥ 50 nA）的图像素：{'、'.join(red)}，那里的峰值可能被截掉了。" if red else "没有纯红（≥ 50 nA）的图像素。",
        # 无效的像素
        "valid = False 的像素：面板边框附近；被上面的面板遮住的一角（除 8.48 K 外每幅图都有，约占 12%）；",
        "8.48 K 面板里的虚线轮廓、比例尺和 '1 μm' 字样；7.79 K 面板里的 'defects' 字样和两个箭头。",
        f"8.48 K 面板里的虚线正好画在薄膜的边上：窄桥内的薄膜像素在这幅图里只有 {top_bridge:.0f}% 有效（其余六幅是 {six_bridge:.0f}%），",
        f"七幅图 valid 的交集只保留窄桥的 {all_bridge:.0f}%、窗口内全部薄膜的 {all_film:.0f}%",
        f"（不算 8.48 K 的六幅图的交集是 {six_bridge:.0f}% 和 {six_film:.0f}%）；用七幅图交集的分析要注意这一点。",
        # 温度
        "温度：图左侧 T (K) 轴上的标注，是校准过的温度",
        "（论文正文：'All temperatures in this report are calibrated (calibration method is detailed in SI)'）。",
        # 器件
        "器件：device.centre、angle 和 outline.csv 都来自 8.48 K 面板里画的虚线轮廓：",
        "六段虚线（窄桥的两条边、四条锥形边）各拟合一条直线，交点连成多边形。",
        f"窄桥宽 {width:.3f} μm、长 {bridge_length() * 1e6:.2f} μm（device.bridge_length），锥形边每侧的斜率 {slopes[0]:.3f}–{slopes[-1]:.3f}，",
        f"只有 (−u, +v) 那一条是 {abs(OUTLINE_LINES['left+'][0]):.3f}。",
        "逐行重读 Fig. 2(b) 的虚线得到同一个轮廓（宽 0.196 μm，拐点在 |y| = 0.650 μm，斜率 0.300，同一条边 0.313）。",
        "读轮廓的精度约 ±0.01 μm，窄桥两条边与数组的 x 轴平行到 0.07°；轮廓本身画得准不准不知道。",
        "虚线只画到面板边缘（|u| ≈ 3.2 μm），outline.csv 里更远的两端是按锥形边直线外推到 ±5 μm 的（ASSUMED）。",
        "ASSUMED：其余六个面板没有画轮廓，假设它们与 8.48 K 的面板对齐，对齐的不确定度按约 ±0.1 μm（5 个像素）、±1° 看待；",
        "图里看不出漂移是否校正过。",
        "这六幅图里信号在窄桥处（|u| < 0.5 μm、|v| < 0.7 μm）的横向重心相对轮廓中线是 ",
        minus("、".join(f"{t:.2f} K {c * 1e6:+.2f}" for t, c in r["centroids"])) + f" μm，{trend}（数值与所取的横向范围有关）；",
        "这可能是漂移，也可能是信号本身不对称（Fig. 2(b) 里转变温度最低的那一条在 +v 一侧），分不开。",
        # 方向
        "方向：u 的正方向和 v 的正负由'信号最大的温度'的图与 Fig. 2(b) 对比定：数组的 +x 是 Fig. 2(b) 的 +y，+y 是它的 +x。",
        "ASSUMED：斜视图没有镜像（若有，v 反号）；旁证是上面的对比，以及斜率不同的那条锥形边在两张图里位于相对应的位置。",
    ]
    return "".join(parts)


def main(argv=None):
    ap = argparse.ArgumentParser(description="把论文 Fig. 2(a) 数字化成 M8 的文件夹格式（digitized）")
    ap.add_argument("image_dir", help="fig-001.png 所在的目录（由 pdfimages 从论文 PDF 提取）")
    ap.add_argument("--out", default=str(ROOT / "data" / "fig2a"), help="输出文件夹（默认 data/fig2a，不入库）")
    args = ap.parse_args(argv)

    image = np.asarray(Image.open(Path(args.image_dir) / "fig-001.png").convert("RGB")).astype(float)
    check_figure(image)
    # 核对写死的常数：边框、虚线轮廓、色标
    frame = np.array([measure_frame(image, k) - panel_corners(k) for k in range(len(TEMPERATURES))])
    frame_visible = float(max(np.abs(frame[:, [0, 2, 3]]).max(), np.abs(frame[0, 1]).max()))     # 上角只有最上面的面板看得见
    frame_hidden = float(np.abs(frame[1:, 1]).max())
    measured = measure_outline(image)
    outline_dev = (max(abs(measured[n][1] - OUTLINE_LINES[n][1]) for n in OUTLINE_LINES),       # 截距，μm
                   max(abs(measured[n][0] - OUTLINE_LINES[n][0]) for n in OUTLINE_LINES))       # 斜率
    bar = check_colour_bar(image)
    if frame_visible > 1.0 or outline_dev[0] > 0.02 or outline_dev[1] > 0.02:
        raise ValueError(f"边框（差 {frame_visible:.2f} 像素）或虚线轮廓（差 {outline_dev[0]:.3f} μm、斜率差 {outline_dev[1]:.3f}）"
                         "不在写死的位置上：图片与 arXiv v1 的 Fig. 2 不一致")
    if bar["off_ramp"] > MAX_DISTANCE or max(abs(x) for x in bar["ticks_minus_ramp"]) > 1.0:
        raise ValueError(f"色条不是预期的白 → 红线性色标（离斜坡 {bar['off_ramp']:.1f}，与刻度差 {bar['ticks_minus_ramp']} nA）")

    size = panel_size()
    panels, rows = [], []
    for k, temperature in enumerate(TEMPERATURES):
        occluders = [panel_corners(k - 1)] if k else []
        p = digitize_panel(image, panel_corners(k), size, SHAPE, RAMP_COLOURS, RAMP_VALUES, occluders=occluders)
        back = round_trip(image, p, RAMP_COLOURS, RAMP_VALUES, panel_corners(k), occluders)
        panels.append((temperature, p["values"], p["valid"]))
        rows.append((temperature, p, back))
    pixel = rows[0][1]["pixel"]
    centre = (DEVICE_CENTRE_FRACTION[0] * size[0], DEVICE_CENTRE_FRACTION[1] * size[1])
    outline = outline_polygon()

    # 信号的横向重心（没有画轮廓的六个面板，温度从低到高）；窄桥和薄膜里各面板 valid 的交集
    U, V = device_coordinates(SHAPE, pixel, centre, DEVICE_ANGLE)
    centroids = [(t, transverse_centroid(p["values"], p["valid"], U, V, pixel[1])) for t, p, _ in sorted(rows[1:], key=lambda row: row[0])]
    steps = np.diff([c for _, c in centroids])
    kinks = outline_kinks()
    v_lo, v_hi = outline_edges(U * 1e6)
    film = (V * 1e6 > v_lo) & (V * 1e6 < v_hi)
    bridge = film & (U * 1e6 > max(kinks["left+"], kinks["left-"])) & (U * 1e6 < min(kinks["right+"], kinks["right-"]))
    top, six = rows[0][1]["valid"], np.all([p["valid"] for _, p, _ in rows[1:]], axis=0)
    report = {
        "frame": (frame_visible, frame_hidden), "outline": outline_dev, "bar": bar,
        "ends": [p["ends"] for _, p, _ in rows],
        "round_trip": [(t, float(np.median(back)), float(np.percentile(back, 95))) for t, _, back in rows],
        "centroids": centroids, "monotonic": bool(np.all(steps < 0) or np.all(steps > 0)), "fig2c": fig2c_ratios(panels),
        "bridge_valid": (float(top[bridge].mean()), float(six[bridge].mean()), float((top & six)[bridge].mean())),
        "film_valid": (float(six[film].mean()), float((top & six)[film].mean())),
    }
    write_folder(args.out, panels, pixel, outline, centre, DEVICE_ANGLE, SOURCE, make_notes(pixel, size, report),
                 device_extra={"bridge_length": bridge_length()})

    print(f"来源：{SOURCE}")
    print(f"扫描窗口 {size[0] * 1e6:.3f} × {size[1] * 1e6:.3f} μm，数组 {SHAPE[0]} × {SHAPE[1]}，像素 {pixel[0] * 1e9:.2f} × {pixel[1] * 1e9:.2f} nm")
    print("核对写死的常数（从图里重新量）：")
    print(f"  边框：七个面板的角与写死的值最大相差 {frame_visible:.2f} 像素（看得见的角）、{frame_hidden:.2f} 像素（被遮住的上角，外推）")
    print(f"  虚线轮廓：六条直线的截距最大相差 {outline_dev[0] * 1e3:.1f} nm，斜率最大相差 {outline_dev[1]:.4f}")
    print(f"  色标：色条的颜色离斜坡最远 {bar['off_ramp']:.2f}（RGB）；按刻度读的数值 − 斜坡 = {bar['ticks_minus_ramp'][0]:+.2f} … {bar['ticks_minus_ramp'][1]:+.2f} nA"
          f"（平均 {bar['ticks_minus_ramp'][2]:+.2f}）；斜坡对行号的直线拟合残差最大 {bar['linearity']:.2f} nA")
    print("颜色距离：面板内离边框 2.5 像素以外的像素到斜坡的 RGB 距离；画回去：数字化结果变回颜色后与原图的 RGB 距离（360.6 对应 50 nA）")
    print("面板   T (K)   形状        数值范围 (nA)      有效比例   颜色距离 >0.5 / >2 / >20 / >200 的比例    画回去 中位数 / 95%    纯白 / 纯红的图像素")
    for k, (temperature, p, back) in enumerate(rows):
        v, d = p["values"][p["valid"]], p["distance"]
        print(f"  {k}    {temperature:.2f}   {SHAPE[0]} × {SHAPE[1]}   {v.min():6.2f} – {v.max():5.2f}      {p['valid'].mean():.3f}      "
              f"{(d > 0.5).mean():.4f} / {(d > 2).mean():.4f} / {(d > 20).mean():.4f} / {(d > 200).mean():.4f}        {np.median(back):.2f} / {np.percentile(back, 95):.2f}"
              f"           {100.0 * p['ends'][0] / p['ends'][2]:.1f}% / {p['ends'][1]}")
    print(f"窄桥中心 ({centre[0] * 1e6:.3f}, {centre[1] * 1e6:.3f}) μm，角度 {DEVICE_ANGLE:.1f}°；轮廓 {len(outline)} 个顶点，"
          f"窄桥宽 {OUTLINE_LINES['bridge+'][1] - OUTLINE_LINES['bridge-'][1]:.4f} μm、长 {bridge_length() * 1e6:.3f} μm，"
          f"拐点 u = {', '.join(f'{kinks[n]:+.3f}' for n in ('left+', 'left-', 'right+', 'right-'))} μm，"
          f"锥形边斜率 {', '.join(f'{abs(OUTLINE_LINES[n][0]):.4f}' for n in ('left+', 'left-', 'right+', 'right-'))}")
    print("信号在窄桥处的横向重心（μm，相对轮廓中线）：" + "，".join(f"{t:.2f} K {c * 1e6:+.3f}" for t, c in centroids)
          + ("；随温度单调" if report["monotonic"] else "；不单调"))
    print("窄桥内的薄膜像素有效的比例：8.48 K {:.3f}，其余六幅的交集 {:.3f}，七幅的交集 {:.3f}；".format(*report["bridge_valid"])
          + "窗口内全部薄膜：六幅 {:.3f}，七幅 {:.3f}".format(*report["film_valid"]))
    if report["fig2c"]:
        print("平均信号（七幅图共同有效的像素，归一到最大的一幅）与 Fig. 2(c) 的积分信号之比："
              + "，".join(f"{t:.2f} K {x:.3f}" for t, x in report["fig2c"]))
    print(f"写入 {args.out}")
    return report


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""M9：论文 Fig. 2(a) 的定性检验（第二阶段，docs/phase2_plan.md）。

数据是从论文图上数字化出来的七幅图（digitized，不是原始数据；先跑 scripts/digitize_fig2a.py，结果在被忽略的 data/fig2a/）。
全部结果只作定性判断。论文图片和二维数组都不入库；这里只把汇总的数和一维的剖面记进 reports/m9_results.json。

  python scripts/run_m9.py simple    不用模型的检查（约 1 分钟）：与 Fig. 2(c) 对照、轮廓以外的信号和截断、各幅图的边缘位置、
                                     两个凹陷、尾巴、噪声的相关性和"衬底起伏"那条报警的零假设
  python scripts/run_m9.py model     用模型的检查（约 15 分钟，占 5 GB 内存）：主配置下残差落在哪里；一次只改一样（位移、轮廓、
                                     针尖核、热化长度、背景、截止长度）；随热化长度变的那些量；尾巴对"源区多长、热化长度多长"
                                     的分辨能力。要先跑 simple
  python scripts/run_m9.py emulate   已知答案的仿真数据（只有数字化的毛病，或再加一种不符）照 M8 的原样分析（约 6 分钟）。要先跑 model
  python scripts/run_m9.py defects   三种缺陷（转变温度低、没有灵敏度、吸收少）在沿轴线的剖面上各是什么样子（仿真，约 2 分钟）
  python scripts/run_m9.py tables    把结果排成表格（Markdown，打印到屏幕）
  python scripts/run_m9.py figure    画 figures/m9_fig2a_check.png（只有一维的剖面和汇总量，没有论文的图）

主配置是看结果之前定的（D83）：各幅图不平移、照论文画的虚线轮廓、针尖核 20 nm、截止长度 155 nm、热化长度 0.86 μm
（本项目的假设；另算论文 SI 假设的 0.5 μm）。别的配置都只是"改一样看变多少"，不从里面挑最好的。
"""
import argparse
import contextlib
import dataclasses
import json
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, label
from scipy.optimize import minimize, nnls
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boson.inverse import baselines as bl  # noqa: E402
from boson.inverse import measured as ms  # noqa: E402
from boson.inverse import selfcal as sc  # noqa: E402

OUT_REP, OUT_FIG = ROOT / "reports", ROOT / "figures"
FOLDER = ROOT / "data" / "fig2a"
RESULTS = OUT_REP / "m9_results.json"
DEFAULT_RESULTS = RESULTS                    # 入库的 M9 结果；--out 另指输出目录时不碰它
QUICK_RESULTS = FOLDER / "m9_quick.json"     # model --quick 的草稿结果
TRUTHS = FOLDER / "m9_truths.npz"            # 仿真真值的信号（model 阶段写，emulate 阶段读；在被忽略的 data/fig2a/ 里）
FIG2C = ROOT / "data" / "digitized" / "fig2c_integrated_nfpc.csv"
FIG2B_AXIS = ROOT / "data" / "digitized" / "fig2b_te_axis.csv"

# ---- 取法（都是约定；看结果之前定的，改了要重跑）
U_BIN = 0.2e-6                 # 沿桥分格的宽度：横向剖面在每一格里平均
REGIONS = {"bridge": (-0.5e-6, 0.5e-6), "left end": (-0.9e-6, -0.5e-6), "right end": (0.5e-6, 0.9e-6), "left neck": (-1.5e-6, -0.9e-6),
           "right neck": (0.9e-6, 1.5e-6), "left far taper": (-2.3e-6, -1.5e-6), "right far taper": (1.5e-6, 2.3e-6)}
BASE_BAND = (0.2e-6, 0.35e-6)  # 边缘以外这个范围里的中位数当作那一侧的本底
FAR_OUTSIDE = 0.45e-6          # 离虚线轮廓这么远以外的像素算"轮廓以外的远处"
AXIAL_HALF_WIDTH = 0.12e-6     # 沿轴线的剖面：离信号中线（轮廓中线加这幅图的横向偏移）这么远以内的像素取平均
DIP_HALF_WINDOW = 0.2e-6       # 在论文箭头所指位置两侧这么远以内找凹陷
DIP_SHOULDER = 0.3e-6          # 凹陷两侧这么远以内的最大值算"肩"
DIP_SMOOTH = 3                 # 找凹陷前沿桥做 3 个像素（60 nm）的滑动平均
MIN_PEAK = 3.0                 # nA：一格里横向剖面的峰值不到它就不量边缘（8.48 K 那幅没有信号）
CENSOR_AT = 0.1                # nA：色标把不高于 0 的值都画成白色；数字化后小于它的算被截断
LEVEL = 50.0 / 255.0           # nA：色标的一个灰度级
EVAL_DILATE = 5                # 评价残差的像素集：虚线轮廓向外 5 个像素（100 nm）以内
EDGE_BAND = 2                  # 轮廓边缘两侧各 2 个像素算"边缘带"
PRIMARY = {"healing": 0.86e-6, "tip_radius": 20e-9, "cutoff": 155e-9}
HEALINGS = (0.5e-6, 0.86e-6, 1.27e-6, 2.0e-6)
ZONE_HALF = 1.25e-6            # 仿真真值里"低转变温度区"的半长（论文 Fig. 2(b) 的数字化读数）
ZONE_HIGH_FROM = 3             # 仿真真值里，别处（展宽段）从第几幅图起才有灵敏度：8.01 K 起。6.70–7.79 K 只有低转变温度区在响应
MULT_NOISE = 0.13              # 仿真里的乘性噪声，ASSUMED：大小是按真的图主配置下窄桥内部的残差选的（所以它"对得上"不是独立的证据）
DEFECT_HALVES = (0.1e-6, 0.2e-6)  # 三种缺陷的仿真：缺陷沿桥的半长（横向占满桥宽），两种大小；位置取真的图上两个凹陷的最小值处
DEFECT_TC_SHIFT = 0.3          # K：转变温度型缺陷里，局部的灵敏度–温度曲线往低温挪这么多（M6 的缺陷深度是 0.15–0.4 K）
DEFECT_ABSORPTION = 0.5        # 吸收型缺陷：针尖在缺陷上方时信号乘这个数
TAIL_SOURCES = (0.65e-6, 0.8e-6, 0.95e-6, 1.1e-6, 1.25e-6, 1.4e-6)
TAIL_LENGTHS = np.geomspace(0.3e-6, 2.5e-6, 10)
TAIL_FRAMES = (0, 1, 2)        # 6.70、7.35、7.79 K：整片膜的转变还没开始
TAIL_REACH = 2.0e-6            # 尾巴的拟合只用 |u| 不超过它的像素
r4 = lambda x: None if x is None or not np.isfinite(x) else float(f"{float(x):.4g}")
r4s = lambda xs: [r4(x) for x in xs]


# ---------------------------------------------------------------- 读数据
@dataclasses.dataclass
class Frames:
    scan: object
    temps: np.ndarray
    h: float
    data: np.ndarray               # (N, ny, nx)，没有数据的像素是 NaN
    valid: np.ndarray
    mask: np.ndarray               # 按虚线轮廓建的薄膜掩模
    U: np.ndarray                  # 器件坐标：沿桥
    V: np.ndarray                  # 横向
    u: np.ndarray                  # 每一列的 u
    v: np.ndarray                  # 每一行的 v
    e_lo: np.ndarray               # 每一列处轮廓的下边（−v 一侧）
    e_hi: np.ndarray               # 上边（+v 一侧）
    outside: np.ndarray            # 每个像素离轮廓的距离（轮廓内是 0）


def outline_edges(device, u):
    """虚线轮廓在 u 处的下边和上边（v 坐标）。"""
    poly = np.asarray(device["outline_vertices"], float)
    lower, upper = poly[poly[:, 1] < 0], poly[poly[:, 1] > 0]
    edge = lambda pts: np.interp(u, *pts[np.argsort(pts[:, 0])].T)
    return edge(lower), edge(upper)


def frames_from(scan) -> Frames:
    p = ms.prepare(scan)
    if p.transposed or abs(p.angle) > 1e-9:
        raise SystemExit("run_m9.py 假设窄桥沿数组的 x 方向、角度为零（数字化脚本就是这样写的）")
    U, V = ms.device_coordinates(p.mask.shape, (p.h, p.h), p.reference, p.angle)
    e_lo, e_hi = outline_edges(scan.device, U[0])
    return Frames(scan, p.temps, p.h, np.where(p.valid, p.stack, np.nan), p.valid, p.mask, U, V, U[0], V[:, 0], e_lo, e_hi,
                  distance_transform_edt(~p.mask) * p.h)


def load(folder=None) -> Frames:
    folder = Path(folder) if folder else FOLDER
    if not (folder / "setup.yaml").exists():
        raise SystemExit(f"没有找到 {folder}/setup.yaml。先用 scripts/digitize_fig2a.py 把论文的 Fig. 2(a) 数字化（论文图片不入库）。")
    return frames_from(ms.load_scan(folder))


# ---------------------------------------------------------------- 不用模型的量
def column_profile(frame, cols):
    """若干列平均成一条横向剖面；一行里有效像素不到一半就不算。"""
    block = frame[:, cols]
    count = np.isfinite(block).sum(axis=1)
    return np.where(count >= max(1, 0.5 * block.shape[1]), np.nansum(block, axis=1) / np.maximum(count, 1), np.nan)


def side_edges(profile, v, e_lo, e_hi, base_band=BASE_BAND):
    """一条横向剖面在两侧的边缘位置，相对虚线轮廓的两条边。

    每一侧的边缘取"峰值与那一侧本底的中点"处（从峰值往外走，线性插值）；本底是轮廓边缘以外 base_band 里的中位数，
    没有数据时取 0。返回 (x_lo, x_hi, 峰值, 本底_lo, 本底_hi)：x 是信号的边缘比轮廓的边缘往外多出多少（往里是负的）。
    """
    profile = np.asarray(profile, float)
    near = (v > e_lo - 0.1e-6) & (v < e_hi + 0.1e-6) & np.isfinite(profile)
    if not near.any():
        return np.nan, np.nan, np.nan, np.nan, np.nan
    i = int(np.argmax(np.where(near, profile, -np.inf)))
    peak = profile[i]

    def base(a, b):
        sel = (v > a) & (v < b) & np.isfinite(profile)
        return float(np.median(profile[sel])) if sel.sum() >= 2 else 0.0

    b_lo, b_hi = base(e_lo - base_band[1], e_lo - base_band[0]), base(e_hi + base_band[0], e_hi + base_band[1])

    def walk(step, level):
        j = i
        while 0 <= j + step < len(profile) and np.isfinite(profile[j + step]) and profile[j + step] > level:
            j += step
        k = j + step
        if not 0 <= k < len(profile) or not np.isfinite(profile[k]) or profile[k] == profile[j]:
            return np.nan
        return v[j] + (level - profile[j]) * (v[k] - v[j]) / (profile[k] - profile[j])

    lo, hi = walk(-1, 0.5 * (peak + b_lo)), walk(+1, 0.5 * (peak + b_hi))
    return e_lo - lo, hi - e_hi, peak, b_lo, b_hi


def robust_centre(x):
    """中位数和它的不确定度（1.4826·MAD/√n）。"""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, 0
    med = float(np.median(x))
    return med, float(1.4826 * np.median(np.abs(x - med)) / np.sqrt(len(x))), len(x)


def edge_table(frame, f: Frames, bins):
    """每一格 u：信号的两条边比轮廓多出多少。offset = 整体往 +v 的偏移，widening = 每侧平均多出的宽度。"""
    rows = []
    for a, b in zip(bins[:-1], bins[1:]):
        cols = (f.u >= a) & (f.u < b)
        uc = 0.5 * (a + b)
        e_lo, e_hi = np.interp(uc, f.u, f.e_lo), np.interp(uc, f.u, f.e_hi)
        x_lo, x_hi, peak, b_lo, b_hi = side_edges(column_profile(frame, cols), f.v, e_lo, e_hi) if cols.any() else (np.nan,) * 5
        if not np.isfinite(peak) or peak < MIN_PEAK:
            x_lo = x_hi = np.nan
        rows.append((uc, x_lo, x_hi, peak, b_lo, b_hi))
    return np.array(rows)


def edge_regions(frame, f: Frames, bins=None):
    """各区域里信号边缘相对轮廓的偏移和每侧多出的宽度（中位数和 1.4826·MAD/√n），以及两条边各自多出多少。返回 (每格的表, 各区域的字典)。"""
    bins = np.arange(-2.3e-6, 2.3e-6 + 1e-12, U_BIN) if bins is None else bins
    t = edge_table(frame, f, bins)
    regions = {}
    for name, (a, b) in REGIONS.items():
        sel = (t[:, 0] > a) & (t[:, 0] < b)
        off, off_err, m = robust_centre(0.5 * (t[sel, 2] - t[sel, 1]))
        wid, wid_err, _ = robust_centre(0.5 * (t[sel, 2] + t[sel, 1]))
        lo, _, _ = robust_centre(t[sel, 1])
        hi, _, _ = robust_centre(t[sel, 2])
        regions[name] = {"offset_nm": r4(off * 1e9), "offset_err_nm": r4(off_err * 1e9), "widening_per_side_nm": r4(wid * 1e9), "widening_err_nm": r4(wid_err * 1e9),
                         "minus_v_edge_nm": r4(lo * 1e9), "plus_v_edge_nm": r4(hi * 1e9), "bins": m}
    return t, regions


def axial_profile(frame, f: Frames, offset=0.0, half_width=AXIAL_HALF_WIDTH):
    """沿桥的剖面：离信号中线 half_width 以内的像素取平均。信号中线 = 轮廓中线 + 这幅图的横向偏移 offset。"""
    block = np.where(np.abs(f.V - 0.5 * (f.e_lo + f.e_hi)[None, :] - offset) < half_width, frame, np.nan)
    n = np.isfinite(block).sum(axis=0)
    return np.where(n >= 2, np.nansum(block, axis=0) / np.maximum(n, 1), np.nan)


def smooth(x, n):
    """n 点的滑动平均，NaN 不参加。"""
    x = np.asarray(x, float)
    k = np.ones(n)
    num = np.convolve(np.where(np.isfinite(x), x, 0.0), k, mode="same")
    den = np.convolve(np.isfinite(x).astype(float), k, mode="same")
    return np.where(den > 0, num / np.maximum(den, 1), np.nan)


def find_dip(profile, u, window, shoulder=DIP_SHOULDER):
    """窗口里的最小值，和它两侧 shoulder 以内的最大值（"肩"）。返回 (位置, 最小值, 左肩, 右肩, 深度比)。

    深度比 = 最小值 / 两个肩之间的连线在最小值处的高度。剖面单调或者是直线时它是 1（没有凹陷）。
    """
    inside = (u > window[0]) & (u < window[1]) & np.isfinite(profile)
    if not inside.any():
        return np.nan, np.nan, np.nan, np.nan, np.nan
    i = int(np.argmin(np.where(inside, profile, np.inf)))

    def shoulder_at(sel):
        if not np.isfinite(profile[sel]).any():
            return None
        j = np.nonzero(sel)[0][int(np.nanargmax(profile[sel]))]
        return j

    jl, jr = shoulder_at((u >= u[i] - shoulder) & (u <= u[i])), shoulder_at((u >= u[i]) & (u <= u[i] + shoulder))
    if jl is None or jr is None:
        return float(u[i]), float(profile[i]), np.nan, np.nan, np.nan
    line = profile[jl] if jr == jl else profile[jl] + (profile[jr] - profile[jl]) * (u[i] - u[jl]) / (u[jr] - u[jl])
    return float(u[i]), float(profile[i]), float(profile[jl]), float(profile[jr]), float(profile[i] / line) if line > 0 else np.nan


def local_depth(low, left, right):
    """最小值除以两个肩里较低的一个：只有两边都比它高才小于 1。

    find_dip 的深度比拿两个肩的连线作参照；凹陷一侧的信号本来就高得多时（窄桥两端比中央亮），连线被抬高，
    那一侧越亮深度比越小，与凹陷本身无关。这个量不看较高的那个肩有多高，是偏保守的读法。
    """
    if not (np.isfinite(low) and np.isfinite(left) and np.isfinite(right)):
        return np.nan
    lower = min(left, right)
    return float(low / lower) if lower > 0 else np.nan


def arrow_targets(f: Frames, k):
    """论文在第 k 幅图（7.79 K）上用箭头标出的两个缺陷的大致位置（沿桥的坐标）。

    箭头和 'defects' 字样在数字化时记成了无效像素，而且只在这一幅图里无效。靠近窄桥的两团无效像素就是两个箭头；
    过一团的重心、沿它的主轴（箭杆的方向）延长到轴线上，就是箭头所指的位置。这个读法不看信号，准到约 ±0.05 μm
    （直接在论文图上拟合箭杆得到 −0.56 和 +0.53–0.55 μm）。
    """
    others = [j for j in range(len(f.temps)) if j != k and j != len(f.temps) - 1]
    only = (~f.valid[k]) & f.valid[others].all(axis=0)
    lab, n = label(only)
    out = []
    for i in range(1, n + 1):
        sel = lab == i
        if not 60 <= sel.sum() <= 400 or np.abs(f.V[sel]).min() > 0.3e-6:
            continue
        uu, vv = f.U[sel], f.V[sel]
        du, dv = np.linalg.eigh(np.cov(np.vstack([uu - uu.mean(), vv - vv.mean()])))[1][:, -1]      # 像素团的主轴（箭杆的方向）
        out.append(float(uu.mean() - du / dv * vv.mean()) if abs(dv) > 1e-9 else float(uu.mean()))
    return sorted(out)


def lag_correlation(a, select, lag, axis):
    """select 的像素上相隔 lag 个像素的相关系数；先减去每条线（沿 x 的一行）的平均。"""
    b = np.where(select, a, np.nan)
    with np.errstate(invalid="ignore"):
        b = b - np.nanmean(b, axis=1, keepdims=True)
    x = b[:, :-lag] if axis == 1 else b[:-lag]
    y = b[:, lag:] if axis == 1 else b[lag:]
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 10:
        return np.nan
    return float((x[ok] * y[ok]).sum() / np.sqrt((x[ok] ** 2).sum() * (y[ok] ** 2).sum()))


def censored_normal_fit(values, censor_at=CENSOR_AT):
    """被截在 0 处的正态分布的最大似然拟合：小于 censor_at 的值只知道"不高于 censor_at"（量化以后的最低一级）。返回 (μ, σ, 被截断的比例)。"""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    pos = values[values >= censor_at]
    n0 = len(values) - len(pos)
    if len(pos) < 10:
        return np.nan, np.nan, n0 / max(len(values), 1)

    def nll(q):
        mu, s = q[0], np.exp(q[1])
        return -(norm.logpdf(pos, mu, s).sum() + n0 * norm.logcdf(censor_at, mu, s))

    best = minimize(nll, [pos.mean() - pos.std(), np.log(max(pos.std(), 1e-3))], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 2000})
    return float(best.x[0]), float(np.exp(best.x[1])), n0 / len(values)


def correlated_noise(shape, rho_x, rho_y, rng):
    """方差为 1、相邻像素相关系数约为 (rho_x, rho_y) 的高斯噪声：白噪声做高斯平滑（平滑的宽度 s 满足 ρ₁ = exp(−1/(4s²))）。"""
    width = lambda rho: np.sqrt(-1.0 / (4.0 * np.log(np.clip(rho, 1e-3, 0.999))))
    pad = 12
    z = gaussian_filter(rng.standard_normal((shape[0] + 2 * pad, shape[1] + 2 * pad)), (width(rho_y), width(rho_x)), mode="wrap")[pad:-pad, pad:-pad]
    return z / z.std()


def calibrate_latent_correlation(shape, select, target, mu, sigma, rng, rounds=4):
    """截断以前的相关系数取多少，才能让"截在 0、量化以后"在 select 的像素上量到的相邻像素相关系数等于 target = (ρx, ρy)。

    截断会把相关系数压低，所以直接把量到的值当作截断以前的值会偏小。每一轮：造一幅场，截断、量化，量相关系数，把差补到输入上。
    """
    latent = np.array(target, float)
    for _ in range(rounds):
        z = np.round(np.clip(mu + sigma * correlated_noise(shape, latent[0], latent[1], rng), 0.0, 50.0) / LEVEL) * LEVEL
        got = np.array([lag_correlation(z, select, 1, 1), lag_correlation(z, select, 1, 0)])
        latent = np.clip(latent + (np.array(target) - got), 0.01, 0.98)
    return latent


def digitize_like(signal, noise, valid):
    """照色标的做法：加噪声，截在 0 和 50 nA，量化到一个灰度级，无效像素记成 NaN。"""
    out = np.round(np.clip(signal + noise, 0.0, 50.0) / LEVEL) * LEVEL
    return np.where(valid, out, np.nan)


def m8_quiet_excess(stack, mask, common, margin):
    """measured.diagnostics 里"衬底上的起伏 / 二阶差分的 σ"那个量的原样算式（快轴按 x）。stack 里无效像素是 0。返回 (比值, σ_d2)。"""
    quiet = sc.quiet_pixels(mask, margin) & common
    d2 = (stack[:, :, :-2] - 2 * stack[:, :, 1:-1] + stack[:, :, 2:])[:, common[:, :-2] & common[:, 1:-1] & common[:, 2:]]
    sigma_d2 = float(1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6.0))
    rows = np.nonzero(quiet.sum(axis=1) >= 4)[0]
    dev = np.concatenate([(stack[:, j, quiet[j]] - stack[:, j, quiet[j]].mean(axis=1, keepdims=True)).ravel() for j in rows])
    return float(np.sqrt((dev**2).sum() / (sum(quiet[j].sum() - 1 for j in rows) * stack.shape[0])) / sigma_d2), sigma_d2


def tip_margin(h, tip_radius=PRIMARY["tip_radius"]):
    return len(bl.tip_kernel(h, tip_radius)) // 2 + 1


def read_fig2c():
    rows = [line.split(",") for line in FIG2C.read_text().splitlines() if line and line[0] not in "#T"]
    return np.array([[float(a), float(b)] for a, b in rows])


def read_fig2b_zone():
    """Fig. 2(b) 沿轴线的颜色：低转变温度区（黄色）的两个边界，μm。"""
    rows = [line.split(",") for line in FIG2B_AXIS.read_text().splitlines() if line and line[0] not in "#y"]
    y = np.array([float(r[0]) for r in rows])
    low = np.array([r[4].strip() == "low" for r in rows])
    return float(y[low].min()), float(y[low].max())


def crossing_zone(a, b, u, width):
    """含器件中心的、a > b 的连通范围（两条沿桥的剖面先做 width 的滑动平均）。返回 (左端, 右端)；到头还没交叉的那一端是 None。"""
    n = max(1, int(round(width / abs(u[1] - u[0]))))
    d = smooth(a, n) - smooth(b, n)
    ok = np.isfinite(d) & (d > 0)
    c = int(np.argmin(np.abs(u)))
    if not ok[c]:
        return None, None
    i = j = c
    while i > 0 and ok[i - 1]:
        i -= 1
    while j < len(u) - 1 and ok[j + 1]:
        j += 1
    return (None if i == 0 or not np.isfinite(d[i - 1]) else float(u[i])), (None if j == len(u) - 1 or not np.isfinite(d[j + 1]) else float(u[j]))


def stage_simple(f: Frames, seed=0):
    n = len(f.temps)
    rng = np.random.default_rng(seed)
    out = {"what": "不用模型的检查；数据是数字化的 Fig. 2(a)（digitized）", "temperatures_K": f.temps.tolist(), "pixel_nm": r4(f.h * 1e9)}
    common = f.valid.all(axis=0)
    # 1 与 Fig. 2(c) 对照（只是检查数字化）：共同有效的像素上的平均信号，归一到最大的一幅
    c = read_fig2c()
    nearest = [int(np.argmin(np.abs(c[:, 0] - T))) for T in f.temps]
    ref = c[nearest, 1] / c[:, 1].max()
    near_film = common & (f.outside < 0.1e-6)
    fig2c = {"fig2c_T_K": r4s(c[nearest, 0]), "fig2c_over_max": r4s(ref), "zero_fraction_in_window": r4s([np.mean(f.data[k][common] < CENSOR_AT) for k in range(n)])}
    for name, sel in (("whole window", common), ("outline plus 100 nm", near_film)):
        mean = np.array([np.mean(f.data[k][sel]) for k in range(n)])
        fig2c[name] = {"frame_mean_over_max": r4s(mean / mean.max()), "ratio_to_fig2c": [r4(a / b) if b > 0.05 else None for a, b in zip(mean / mean.max(), ref)]}
    out["fig2c"] = fig2c
    # 2 轮廓以外的远处：两侧各自的水平、被截断的比例、截断正态分布的拟合
    far = f.outside > FAR_OUTSIDE
    sides = {"minus_v": far & (f.V < 0), "plus_v": far & (f.V > 0)}
    outside = []
    fits = np.full((n, 2, 2), np.nan)
    for k in range(n):
        row = {"T_K": r4(f.temps[k])}
        for s, (name, sel) in enumerate(sides.items()):
            vals = f.data[k][sel & f.valid[k]]
            mu, sg, zero = censored_normal_fit(vals)
            fits[k, s] = mu, sg
            row[name] = {"pixels": int(len(vals)), "mean_nA": r4(vals.mean()), "zero_fraction": r4(zero), "fit_mean_nA": r4(mu), "fit_sigma_nA": r4(sg)}
        outside.append(row)
    sens = []
    for k in range(n):
        vals = f.data[k][sides["plus_v"] & f.valid[k]]
        sens.append([r4(censored_normal_fit(vals, c)[1]) for c in (0.1, 0.3, 0.5)])
    out["outside"] = {"what": f"离虚线轮廓 {FAR_OUTSIDE * 1e6:.2f} μm 以外的像素，按在轮廓的哪一侧分开。fit_*：把数值看成截在 0 处的正态分布（色标把不高于 0 的值都画成白色）"
                              "做最大似然拟合，得到截断之前的平均值和标准差。sigma_vs_censoring_point：+v 一侧，截断点取 0.1 / 0.3 / 0.5 nA 时拟合的标准差"
                              "（数字化时插值过，0.1–0.4 nA 的值一部分其实是白色）", "frames": outside, "sigma_vs_censoring_point_nA": sens}
    # 3 各幅图信号的边缘相对虚线轮廓的位置
    geo, offsets = {}, np.zeros(n)
    for k in range(n):
        t, regions = edge_regions(f.data[k], f)
        entry = {"u_um": r4s(t[:, 0] * 1e6), "edge_beyond_outline_minus_v_nm": r4s(t[:, 1] * 1e9), "edge_beyond_outline_plus_v_nm": r4s(t[:, 2] * 1e9),
                 "peak_nA": r4s(t[:, 3]), "regions": regions}
        geo[f"{f.temps[k]:.2f}"] = entry
        off = entry["regions"]["bridge"]["offset_nm"]
        offsets[k] = 0.0 if off is None else off * 1e-9
    out["edges"] = {"what": "每 0.2 μm 一格的横向剖面上，信号的两条边（峰值与那一侧本底的中点）比虚线轮廓的两条边往外多出多少。"
                            "offset = (+v 侧 − −v 侧)/2，是信号整体往 +v 的偏移；widening = 两侧的平均，是每侧多出的宽度。"
                            "各区域给中位数和 1.4826·MAD/√n。峰值不到 3 nA 的格子不量", "frames": geo}
    out["frame_offset_nm"] = {"what": "各幅图的横向偏移：窄桥中段（|u| < 0.5 μm）的 offset。8.48 K 没有信号，记 0", "values": r4s(offsets * 1e9)}
    # 4 窄桥旁边：轮廓外的最小值（沟槽？）和更远处的水平
    cols = np.abs(f.u) < 0.5e-6
    trench = []
    for k in range(n):
        prof = column_profile(f.data[k], cols)
        row = {"T_K": r4(f.temps[k]), "bridge_peak_nA": r4(np.nanmax(prof))}
        for name, sign in (("minus_v", -1), ("plus_v", +1)):
            edge = float(np.mean(f.e_hi[cols] if sign > 0 else f.e_lo[cols])) + offsets[k]
            d = sign * (f.v - edge)
            near, farther = (d > 0.1e-6) & (d < 0.45e-6) & np.isfinite(prof), (d > 0.45e-6) & (d < 0.9e-6) & np.isfinite(prof)
            if near.sum() < 3:
                continue
            i = int(np.argmin(np.where(near, prof, np.inf)))
            row[name] = {"minimum_nA": r4(prof[i]), "minimum_at_nm_from_edge": r4(d[i] * 1e9), "level_beyond_nA": r4(np.mean(prof[farther])) if farther.sum() >= 3 else None}
        trench.append(row)
    keep_v = np.abs(f.v) < 0.9e-6
    out["transverse_bridge"] = {"what": "窄桥中段（|u| < 0.5 μm）平均的横向剖面，nA；v 是离轮廓中线的距离", "v_nm": r4s(f.v[keep_v] * 1e9),
                                "outline_edges_nm": [r4(np.mean(f.e_lo[cols]) * 1e9), r4(np.mean(f.e_hi[cols]) * 1e9)],
                                "profile_nA": [r4s(column_profile(f.data[k], cols)[keep_v]) for k in range(n)]}
    out["beside_bridge"] = {"what": "窄桥中段的横向剖面在轮廓以外：离按这幅图的横向偏移挪过的虚线轮廓边缘 0.1–0.45 μm 之间的最小值和它的位置，"
                                    "以及 0.45–0.9 μm 处的平均水平。信号的边缘比这条线还往外 0–34 nm（每侧多出的宽度），没有算进去", "frames": trench}
    # 5 沿轴线的剖面、两个凹陷、归一化的尾巴
    prof = np.array([axial_profile(f.data[k], f, offsets[k]) for k in range(n)])
    sm = np.array([smooth(q, DIP_SMOOTH) for q in prof])
    k_arrow = int(np.argmin(np.abs(f.temps - 7.79)))
    targets = arrow_targets(f, k_arrow)
    dips = {"arrow_targets_um": r4s(np.array(targets) * 1e6), "what": "凹陷的位置取自论文在 7.79 K 那幅图上画的两个箭头（不看信号）；在箭头所指位置两侧 0.2 μm 内找最小值，"
            "深度比 = 最小值 / 两侧 0.3 μm 内两个最大值（肩）的连线在该处的高度（没有凹陷时是 1）。null：同样的量在没有标缺陷的地方（|u| = 0.9–2.1 μm，每 0.2 μm 一个窗口）的最小值和中位数。"
            "local_ratio = 最小值 / 两个肩里较低的一个：凹陷一侧的信号本来就高得多时深度比会偏小，这个量不会（偏保守）"}
    if len(targets) == 2:
        for name, t0 in zip(("left", "right"), targets):
            rows = []
            for k in range(n - 1):
                pos, low, left, right, ratio = find_dip(sm[k], f.u, (t0 - DIP_HALF_WINDOW, t0 + DIP_HALF_WINDOW))
                rows.append({"T_K": r4(f.temps[k]), "position_nm": r4(pos * 1e9), "minimum_nA": r4(low), "shoulders_nA": [r4(left), r4(right)], "depth_ratio": r4(ratio),
                             "local_ratio": r4(local_depth(low, left, right))})
            dips[name] = rows
        null = []
        for k in range(n - 1):
            found = [find_dip(sm[k], f.u, (s * c0 - DIP_HALF_WINDOW, s * c0 + DIP_HALF_WINDOW)) for s in (-1, 1) for c0 in np.arange(0.9e-6, 2.11e-6, 0.2e-6)]
            vals, loc = [x[4] for x in found], [local_depth(*x[1:4]) for x in found]
            null.append({"T_K": r4(f.temps[k]), "minimum": r4(np.nanmin(vals)), "median": r4(np.nanmedian(vals)),
                         "local_minimum": r4(np.nanmin(loc)), "local_median": r4(np.nanmedian(loc))})
        dips["null"] = null
    out["dips"] = dips
    tb = np.arange(-3.0e-6, 3.0e-6 + 1e-12, 0.25e-6)
    plateau = np.array([np.nanmean(q[np.abs(f.u) < 0.2e-6]) for q in prof])
    coarse = np.array([[np.nanmean(q[(f.u >= a) & (f.u < b)]) if np.isfinite(q[(f.u >= a) & (f.u < b)]).any() else np.nan for a, b in zip(tb[:-1], tb[1:])] for q in prof])
    out["axial"] = {"what": "沿轴线的剖面（离轮廓中线 0.12 μm 以内取平均），0.25 μm 一格；normalised 是除以窄桥中央（|u| < 0.2 μm）的平均",
                    "u_um": r4s(0.5 * (tb[1:] + tb[:-1]) * 1e6), "bridge_centre_nA": r4s(plateau), "profile_nA": [r4s(row) for row in coarse],
                    "normalised": [r4s(row / c0) for row, c0 in zip(coarse, plateau)]}
    # 6 低转变温度区：沿轴线 7.79 K 的信号比 8.25 K 大的范围（论文 Fig. 2(b) 的做法在七幅图上的近似；只是检查数字化）
    k_lo, k_hi = int(np.argmin(np.abs(f.temps - 7.79))), int(np.argmin(np.abs(f.temps - 8.25)))
    z = crossing_zone(prof[k_lo], prof[k_hi], f.u, 0.1e-6)
    zb = read_fig2b_zone()
    out["low_tc_zone"] = {"what": "沿轴线 7.79 K 的信号大于 8.25 K 的连通范围（含器件中心）；fig2b 是论文自己的转变温度图沿轴线的颜色（digitized）。两者出自同一批数据，只说明数字化没有走样",
                          "from_frames_um": [r4(z[0] * 1e6) if z[0] is not None else None, r4(z[1] * 1e6) if z[1] is not None else None], "fig2b_um": r4s(zb), "bridge_ends_um": [-0.65, 0.65]}
    # 7 逐像素"信号最大的是哪一幅"：6.70 K 胜出的像素在横向的分布，按量出的偏移对齐前后
    vb = np.arange(-0.4e-6, 0.4e-6 + 1e-12, 0.04e-6)

    def coldest_wins(stack):
        filled = np.where(np.isfinite(stack), stack, -np.inf)
        ok = np.isfinite(stack).all(axis=0) & (filled.max(axis=0) > MIN_PEAK) & (np.abs(f.U) < 0.5e-6)
        win = ok & (np.argmax(filled, axis=0) == 0)
        count = lambda sel: [int((sel & (f.V >= a) & (f.V < b)).sum()) for a, b in zip(vb[:-1], vb[1:])]
        return count(win), count(ok)

    px = np.round(offsets / f.h).astype(int)
    aligned = np.array([ms.shift_frame(f.data[k], (px[k], 0), np.nan) for k in range(n)])
    raw_win, raw_n = coldest_wins(f.data)
    al_win, al_n = coldest_wins(aligned)
    out["coldest_frame_wins"] = {"what": "窄桥中段（|u| < 0.5 μm）里七幅图都有数据、最大信号超过 3 nA 的像素中，6.70 K 那幅信号最大的像素数，按横向位置分格。"
                                         "aligned：各幅图按量出的横向偏移平移整数个像素以后（偏移是从同一批数据的边缘量的，所以这只是自洽性的检查）",
                                 "v_nm": r4s(0.5 * (vb[1:] + vb[:-1]) * 1e9), "raw": raw_win, "raw_pixels": raw_n, "aligned": al_win, "aligned_pixels": al_n,
                                 "applied_shift_px": px.tolist(), "outline_edges_nm": [r4(np.mean(f.e_lo[cols]) * 1e9), r4(np.mean(f.e_hi[cols]) * 1e9)]}
    # 8 噪声的相关性，和 M8"衬底起伏"那条报警在"只有相关噪声和截断"下的值
    margin = tip_margin(f.h)
    quiet = sc.quiet_pixels(f.mask, margin)
    stack0 = np.where(f.valid, f.data, 0.0)
    observed, sigma_d2 = m8_quiet_excess(stack0, f.mask, common, margin)
    frames, rho = [], np.zeros((n, 2))
    for k in range(n):
        q = quiet & f.valid[k]
        r1x, r1y, r2x = lag_correlation(f.data[k], q, 1, 1), lag_correlation(f.data[k], q, 1, 0), lag_correlation(f.data[k], q, 2, 1)
        rho[k] = r1x, r1y
        one, s2 = m8_quiet_excess(stack0[k:k + 1], f.mask, f.valid[k], margin)
        frames.append({"T_K": r4(f.temps[k]), "lag1_along_x": r4(r1x), "lag1_along_y": r4(r1y), "lag2_along_x": r4(r2x), "zero_fraction": r4(np.mean(f.data[k][q] < CENSOR_AT)),
                       "sigma_second_difference_nA": r4(s2), "ratio_this_frame": r4(one), "ratio_expected_from_correlation": r4(np.sqrt(6.0 / max(6.0 - 8.0 * r1x + 2.0 * r2x, 1e-6)))})
    # 零假设：薄膜上的信号照旧（不动），轮廓以外的像素换成"相关的正态噪声，截在 0，量化"；平均值和标准差取两侧拟合值里标准差较小的一侧。
    # 截断以前的相关系数调到"截断、量化以后量到的与图上的相同"
    quiet_side = np.argmin(np.where(np.isfinite(fits[:, :, 1]), fits[:, :, 1], np.inf), axis=1)
    mu, sg = fits[np.arange(n), quiet_side, 0], fits[np.arange(n), quiet_side, 1]
    latent = np.array([calibrate_latent_correlation(f.mask.shape, quiet & f.valid[k], rho[k], mu[k], sg[k], rng) for k in range(n)])
    null_values, null_frames, null_rho = [], [], []
    for _ in range(20):
        sim = stack0.copy()
        for k in range(n):
            z = correlated_noise(f.mask.shape, latent[k, 0], latent[k, 1], rng)
            field = np.round(np.clip(mu[k] + sg[k] * z, 0.0, 50.0) / LEVEL) * LEVEL
            sim[k] = np.where(~f.mask & f.valid[k], field, sim[k])
        null_rho.append([lag_correlation(np.where(f.valid[k], sim[k], np.nan), quiet & f.valid[k], 1, 1) for k in range(n)])
        null_values.append(m8_quiet_excess(sim, f.mask, common, margin)[0])
        null_frames.append([m8_quiet_excess(sim[k:k + 1], f.mask, f.valid[k], margin)[0] for k in range(n)])
    null_frames = np.array(null_frames)
    out["noise"] = {"what": "M8 的诊断量 quiet_excess = 离薄膜远的像素上（扣掉每行的平均）的方均根 / 二阶差分给的 σ；白噪声下是 1，界限 1.3。"
                            "null：轮廓以外的像素换成相邻像素相关的正态噪声，截在 0 并量化，其余不动，重复 20 次。噪声的平均值、标准差取这幅图上截断正态拟合的值；"
                            "截断以前的相关系数（latent_correlation）调到截断、量化以后量到的与图上的相同",
                    "latent_correlation_x": r4s(latent[:, 0]), "latent_correlation_y": r4s(latent[:, 1]), "null_lag1_along_x": r4s(np.mean(null_rho, axis=0)),
                    "margin_px": margin, "observed_pooled": r4(observed), "sigma_second_difference_pooled_nA": r4(sigma_d2),
                    "null_pooled_mean": r4(np.mean(null_values)), "null_pooled_min_max": [r4(np.min(null_values)), r4(np.max(null_values))],
                    "null_per_frame_mean": r4s(null_frames.mean(axis=0)), "noise_mean_used_nA": r4s(mu), "noise_sigma_used_nA": r4s(sg), "frames": frames}
    return out


# ---------------------------------------------------------------- 用模型的检查
def with_outline(scan, widen):
    """虚线轮廓每侧加宽 widen（顶点沿横向往外挪）。"""
    if not widen:
        return scan
    v = np.array(scan.device["outline_vertices"], float)
    v[:, 1] += np.sign(v[:, 1]) * widen
    return dataclasses.replace(scan, device={**scan.device, "outline_vertices": v})


def with_stack(scan, stack):
    return dataclasses.replace(scan, stack=np.where(np.isfinite(stack), stack, 0.0), valid=np.isfinite(stack) & scan.valid)


def background_plane(f: Frames, k):
    """第 k 幅图的本底：过两侧"轮廓以外的远处"的截断正态拟合平均值的一个沿横向的平面（至少是 0）。"""
    far = f.outside > FAR_OUTSIDE
    pts = []
    for sel in (far & (f.V < 0), far & (f.V > 0)):
        s = sel & f.valid[k]
        mu, _, _ = censored_normal_fit(f.data[k][s])
        pts.append((float(np.mean(f.V[s])), max(mu, 0.0) if np.isfinite(mu) else 0.0))
    (v0, b0), (v1, b1) = pts
    return np.clip(b0 + (b1 - b0) * (f.V - v0) / (v1 - v0), 0.0, None)


def regions_for_residual(f: Frames, dips_um):
    """评价残差的像素集 E（轮廓向外 100 nm 以内）分成互不重叠的几块。"""
    inside = distance_transform_edt(f.mask)                         # 轮廓内离边缘的距离（像素）
    E = binary_dilation(f.mask, iterations=EVAL_DILATE)
    band = (f.mask & (inside <= EDGE_BAND)) | (~f.mask & E & (f.outside <= EDGE_BAND * f.h + 1e-12))
    bridge = np.abs(f.U) < 0.65e-6
    defect = np.zeros(f.mask.shape, bool)
    for d in dips_um or []:
        defect |= np.abs(f.U - d * 1e-6) < 0.15e-6
    interior = f.mask & ~band
    return E, {"outside the outline (40-100 nm)": E & ~f.mask & ~band, "edge band (within 40 nm of the outline)": band,
               "bridge interior, defect windows": interior & bridge & defect, "bridge interior, elsewhere": interior & bridge & ~defect,
               "taper interior": interior & ~bridge}


def residual_summary(res, f: Frames, E, regions, reference=None):
    """一次分析的残差，在固定的像素集 E 上（模型够不着的像素，预测算 0）。各幅图按分析时挪动的整数像素把 E 跟着挪过去。

    reference：分母用的信号（原始取向、没有挪动的整叠图）。分析的是改过的数据时（比如扣了本底）给原来的数据，
    这样"没解释掉 / 信号"的分母与别的配置相同；不给就用分析的数据本身。
    """
    I, p = res["internal"], res["prepared"]
    data, pred = I["data"], I["dec"].blur(I["w"])
    whole = np.asarray(p.registration["applied_px"], int)
    move = lambda a, k: ms.shift_frame(a, whole[k], False)
    n = len(f.temps)
    resid = data - np.where(np.isfinite(pred), pred, 0.0)
    signal = data if reference is None else np.array([ms.shift_frame(reference[k], whole[k], np.nan) for k in range(n)])
    sse = {name: 0.0 for name in regions}
    ss_signal = {name: 0.0 for name in regions}
    count = {name: 0 for name in regions}
    per_frame = []
    for k in range(n):
        ok = np.isfinite(data[k]) & np.isfinite(signal[k])
        a = b = 0.0
        for name, sel in regions.items():
            s = move(sel, k) & ok
            sse[name] += float((resid[k][s] ** 2).sum())
            ss_signal[name] += float((signal[k][s] ** 2).sum())
            count[name] += int(s.sum())
            a += float((resid[k][s] ** 2).sum())
            b += float((signal[k][s] ** 2).sum())
        per_frame.append(np.sqrt(a / b) if b > 0 else np.nan)
    total, total_signal = sum(sse.values()), sum(ss_signal.values())
    return {"unexplained_over_signal": r4(np.sqrt(total / total_signal)), "unexplained_per_frame": r4s(per_frame),
            "residual_rms_nA": r4(np.sqrt(total / sum(count.values()))), "signal_rms_nA": r4(np.sqrt(total_signal / sum(count.values()))),
            "share_of_residual": {name: r4(sse[name] / total) for name in regions},
            "residual_rms_by_region_nA": {name: r4(np.sqrt(sse[name] / max(count[name], 1))) for name in regions},
            "signal_rms_by_region_nA": {name: r4(np.sqrt(ss_signal[name] / max(count[name], 1))) for name in regions}}, resid


def m8_numbers(res):
    d, est = res["diagnostics"], res["healing"]["estimate"]
    return {"misfit_over_signal": r4(d["misfit_over_signal"]), "quiet_excess": r4(d.get("quiet_excess")), "noise_sigma_nA": r4(res["noise"]["sigma"]),
            "healing_used_um": r4(res["healing"]["used_m"] * 1e6), "healing_from": res["healing"]["from"],
            "healing_estimates_um": None if est is None else r4s(np.array(est["per_temperature"]) * 1e6), "healing_estimates_consistent": None if est is None else est["consistent"],
            "flags": len(res["flags"])}


def model_summaries(res, f: Frames):
    """随热化长度变的几个量（全部是模型给的，不是测量）：沿轴线的灵敏度、7.79 K 大于 8.25 K 的范围、8.25 K 时窄桥上的信号有多少来自窄桥自己的格点、负值占多少。"""
    I = res["internal"]
    dec, w, Uc = I["dec"], I["w"], I["Uc"]
    mask = dec.mask
    n = len(f.temps)
    u_cols = Uc[0]
    W = np.array([np.where(mask, w[k], 0.0).sum(axis=0) for k in range(n)])            # 每一列的灵敏度之和
    W = np.where(mask.any(axis=0)[None, :], W, np.nan)
    k_lo, k_hi = int(np.argmin(np.abs(f.temps - 7.79))), int(np.argmin(np.abs(f.temps - 8.25)))
    zone = crossing_zone(W[k_lo], W[k_hi], u_cols, 0.3e-6)
    tb = np.arange(-2.6e-6, 2.6e-6 + 1e-12, 0.1e-6)
    coarse = np.array([[np.nanmean(q[(u_cols >= a) & (u_cols < b)]) if ((u_cols >= a) & (u_cols < b)).any() else np.nan for a, b in zip(tb[:-1], tb[1:])] for q in W])
    scale = np.nanmax(np.abs(coarse))
    bridge_cells = mask & (np.abs(Uc) < 0.65e-6)
    pixels = f.mask & (np.abs(f.U) < 0.5e-6)
    whole = np.asarray(res["prepared"].registration["applied_px"], int)
    shares, full, own = [], dec.blur(w), dec.blur(np.where(bridge_cells[None], w, 0.0))
    for k in range(n - 1):
        sel = ms.shift_frame(pixels, whole[k], False) & np.isfinite(full[k])
        shares.append(float(own[k][sel].sum() / full[k][sel].sum()) if full[k][sel].sum() != 0 else np.nan)
    window = mask & (np.abs(Uc) < 2.3e-6)
    negative = [float(np.abs(w[k][window & (w[k] < 0)]).sum() / np.abs(w[k][window]).sum()) for k in range(n - 1)]
    return {"low_tc_zone_um": [None if z is None else r4(z * 1e6) for z in zone], "bridge_signal_from_bridge_cells": r4s(shares), "negative_fraction": r4s(negative),
            "axial_sensitivity": {"u_um": r4s(0.5 * (tb[1:] + tb[:-1]) * 1e6), "over_max": [r4s(row / scale) for row in coarse]}}


def zone_truth(dec, Uc, data, valid, bridge_pixels, p_cells, zone_half=ZONE_HALF, high_from=ZONE_HIGH_FROM):
    """已知答案的仿真真值：单元灵敏度 = 电流密度平方的权重 × 每幅图两个系数（|u| < zone_half 的"低转变温度区"一个，别处一个）。

    两个系数用非负最小二乘对着数据定，只是为了让仿真数据的大小像真的；真值本身只有每幅图两个数，没有缺陷、没有横向结构。
    前 high_from 幅图（6.70–7.79 K）里"别处"的系数定为零：这些温度上只有低转变温度区有灵敏度，区外的信号全是热扩散的尾巴；
    这几幅的系数只对着窄桥上的像素（bridge_pixels，数据网格）定，使窄桥上的信号与真的图一样大（对着整幅图定的话，
    为了凑真的图上那条长尾巴，窄桥会被抬高到色标的上限以外）。
    p_cells：电流密度平方的权重（各格点一个数，窄桥里是 1）。真值的形状显式用它，不跟着反演用的权重变（M11）。
    返回 (预测的信号 (N, ny, nx)，模型够不着的像素是 0；每幅图的两个系数；真值的灵敏度图 (N, my, mx))。
    """
    mask = dec.mask
    p_map = np.zeros(mask.shape)
    p_map[mask] = p_cells
    low = np.abs(Uc) < zone_half
    n = len(data)
    basis = [dec.blur(np.repeat(np.where(sel, p_map, 0.0)[None], n, axis=0)) for sel in (mask & low, mask & ~low)]
    out, amps, w = np.zeros(data.shape), [], np.zeros((n, *mask.shape))
    for k in range(n):
        ok = valid[k] & np.isfinite(basis[0][k]) & np.isfinite(data[k])
        if k < high_from:
            ok &= bridge_pixels
            a = np.array([nnls(basis[0][k][ok][:, None], data[k][ok])[0][0], 0.0])
        else:
            a, _ = nnls(np.c_[basis[0][k][ok], basis[1][k][ok]], data[k][ok])
        amps.append(a.tolist())
        out[k] = np.where(np.isfinite(basis[0][k]), a[0] * basis[0][k] + a[1] * basis[1][k], 0.0)
        w[k] = p_map * (a[0] * (mask & low) + a[1] * (mask & ~low))
    return out, amps, w


def defect_truths(dec, Uc, w, amps, temps, positions, f: Frames, half, p_cells):
    """同一个两区真值上加三种缺陷，看沿轴线的凹陷各是什么样子（真值已知，SYNTHETIC）。

    缺陷是沿桥 ±half 的一段，横向占满，位置 positions（m）。三种：
      tc          这一段的转变温度低 DEFECT_TC_SHIFT：它的灵敏度–温度曲线往低温挪（区内系数在温度上线性插值）；
      dead        这一段没有灵敏度（"电流密度低 / 不参与"的极端情形）；
      absorption  灵敏度不变，针尖在这一段上方时沉积的功率乘 DEFECT_ABSORPTION（信号在数据网格上乘这个数）。
    返回 {名称: 信号 (N, ny, nx)}，模型够不着的像素是 0。
    """
    mask = dec.mask
    section = mask & np.any([np.abs(Uc - u0) < half for u0 in positions], axis=0)
    low = np.array([a[0] for a in amps])
    shifted = np.interp(np.asarray(temps) + DEFECT_TC_SHIFT, temps, low, right=0.0)
    p_map = np.zeros(mask.shape)
    p_map[mask] = p_cells                                               # 电流密度平方的权重（不跟着反演用的权重变）
    blur = lambda maps: np.where(np.isfinite(b := dec.blur(maps)), b, 0.0)
    w_tc = np.array([np.where(section, p_map * shifted[k], w[k]) for k in range(len(w))])
    w_dead = np.where(section[None], 0.0, w)
    over = np.any([np.abs(f.U - u0) < half for u0 in positions], axis=0)
    return {"tc": blur(w_tc), "dead": blur(w_dead), "absorption": blur(w) * np.where(over, DEFECT_ABSORPTION, 1.0)[None]}


@contextlib.contextmanager
def flat_prior():
    """临时把正则化的权重 p 换成处处是 1（不按电流密度的平方加权），只为检验"宽处拟合不上是不是权重造成的"。"""
    original = ms.current_prior
    ms.current_prior = lambda geom, Uc, bridge, angle, notes: (np.ones(geom.n), "flat (M9 test only)")
    try:
        yield
    finally:
        ms.current_prior = original


def tail_profile(dec, geom, Uc, data, valid, f: Frames, whole):
    """尾巴能不能分清"源区多长"和"热化长度多长"。

    假设只有 |u| < a 的格点有灵敏度（沿宽度均匀，每一列一个非负的数），再加一个常数本底；对每个 (a, L) 做非负最小二乘，
    记下拟合解释掉的比例。左右两侧分开拟合（只用那一侧 |u| ≤ 2 μm 的像素，源区取全部）。返回每幅图、每一侧、每个 a 的
    最好的 L 和整条"解释掉的比例随 L 变化"的曲线。
    """
    mask = dec.mask
    idx = np.full(mask.shape, -1)
    idx[mask] = np.arange(int(mask.sum()))
    u_cols = Uc[0]
    cols = np.nonzero(mask.any(axis=0) & (np.abs(u_cols) < max(TAIL_SOURCES)))[0]
    E = np.zeros((int(mask.sum()), len(cols)))
    for j, c in enumerate(cols):
        E[idx[:, c][mask[:, c]], j] = 1.0
    spread = [spla.splu((sp.identity(geom.n) + (L / geom.h) ** 2 * geom.L).tocsc()).solve(E) for L in TAIL_LENGTHS]
    out = {}
    for k in TAIL_FRAMES:
        _, Keff, used = dec.operator(k)
        y_all = data[k][used]
        Uk = ms.shift_frame(f.U, whole[k], np.nan)[used]
        ok_all = valid[k][used] & np.isfinite(y_all) & np.isfinite(Uk)
        G = [Keff @ S for S in spread]
        frame = {}
        for side, sel_side in (("left", Uk < 0), ("right", Uk > 0)):
            ok = ok_all & sel_side & (np.abs(Uk) <= TAIL_REACH)
            y = y_all[ok]
            sst = float(((y - y.mean()) ** 2).sum())
            rows = {}
            for a in TAIL_SOURCES:
                src = np.abs(u_cols[cols]) < a
                expl = [1.0 - nnls(np.c_[g[ok][:, src], np.ones(ok.sum())], y)[1] ** 2 / sst for g in G]
                i = int(np.argmax(expl))
                rows[f"{a * 1e6:.2f}"] = {"best_L_um": r4(TAIL_LENGTHS[i] * 1e6), "at_grid_edge": bool(i in (0, len(TAIL_LENGTHS) - 1)), "explained": r4s(expl)}
            frame[side] = rows
        out[f"{f.temps[k]:.2f}"] = frame
    return out


PRIOR_POWER = 2.0                           # 正则化的权重 p = |j|^q 的 q；只能用 --prior-power 改，并且必须同时给 --out（M11）


def analyse(scan, **kw):
    settings = {"tip_radius": kw.pop("tip_radius", PRIMARY["tip_radius"])}
    if PRIOR_POWER != 2.0:
        settings["prior_power"] = PRIOR_POWER
    return ms.analyze(scan, keep=True, settings=settings, **kw)


def in_child(fn, *args):
    """在分出去的子进程里跑 fn(*args)，返回它的结果。每次分析的矩阵分解占几个 GB，放在子进程里，跑完内存全部还给系统
    （在同一个进程里连着跑十几次，即使主动回收，占用也越涨越高，会被系统杀掉）。"""
    ctx = multiprocessing.get_context("fork")
    recv, send = ctx.Pipe(duplex=False)

    def target():
        send.send(fn(*args))
        send.close()

    proc = ctx.Process(target=target)
    proc.start()
    send.close()
    try:
        result = recv.recv()
    except EOFError:
        proc.join()
        raise RuntimeError(f"子进程没有返回结果（退出码 {proc.exitcode}）：多半是内存不够被系统杀掉了，不要同时跑别的分析") from None
    proc.join()
    return result


def stage_model(f: Frames, simple, seed=1, log=print, quick=False):
    n = len(f.temps)
    dips_um = simple["dips"].get("arrow_targets_um")
    E, regions = regions_for_residual(f, dips_um)
    offsets_px = np.c_[np.array(simple["frame_offset_nm"]["values"]) * 1e-9 / f.h, np.zeros(n)]
    planes = np.array([background_plane(f, k) for k in range(n)])
    out = {"what": "用模型的检查。主配置：不平移、虚线轮廓、针尖核 20 nm、截止长度 155 nm、热化长度 0.86 μm。unexplained_over_signal 是在同一批像素上"
                   "（虚线轮廓向外 100 nm 以内，模型够不着的像素预测算 0）残差的方均根 / 原始信号的方均根，各配置可以直接比",
           "tail_lengths_um": r4s(TAIL_LENGTHS * 1e6), "evaluation_pixels": int(E.sum()), "frame_offsets_used_px": r4s(offsets_px[:, 0]),
           "background_plane_nA": [[r4(planes[k][0, 0]), r4(planes[k][-1, 0])] for k in range(n)]}
    P = PRIMARY
    configs = [  # 名称, 轮廓加宽, 传给 analyze 的参数, 数据
        ("primary", 0.0, dict(healing=P["healing"], cutoff=P["cutoff"]), None),
        ("M8 default (L estimated)", 0.0, dict(), None),
        ("L 0.5 um", 0.0, dict(healing=0.5e-6, cutoff=P["cutoff"]), None),
        ("L 1.27 um", 0.0, dict(healing=1.27e-6, cutoff=P["cutoff"]), None),
        ("L 2.0 um", 0.0, dict(healing=2.0e-6, cutoff=P["cutoff"]), None),
        ("frame offsets", 0.0, dict(healing=P["healing"], cutoff=P["cutoff"], shifts=offsets_px), None),
        ("widen 40 nm", 40e-9, dict(healing=P["healing"], cutoff=P["cutoff"]), None),
        ("widen 80 nm", 80e-9, dict(healing=P["healing"], cutoff=P["cutoff"]), None),
        ("tip 60 nm", 0.0, dict(healing=P["healing"], cutoff=P["cutoff"], tip_radius=60e-9), None),
        ("background removed", 0.0, dict(healing=P["healing"], cutoff=P["cutoff"]), f.data - planes),
        ("cut-off 85 nm", 0.0, dict(healing=P["healing"], cutoff=85e-9), None),
        ("flat prior", 0.0, dict(healing=P["healing"], cutoff=P["cutoff"]), None),         # 正则化不按电流密度的平方加权（只为检验）
    ]
    if quick:                                                           # 只为走通流程：四个配置
        configs = [c for c in configs if c[0] in ("widen 80 nm", "L 2.0 um", "L 0.5 um", "primary")]
    bridge_pixels = f.mask & (np.abs(f.U) < 0.5e-6)
    noise_fit = simple["noise"]
    sigma, rho = np.array(noise_fit["noise_sigma_used_nA"]), np.c_[noise_fit["latent_correlation_x"], noise_fit["latent_correlation_y"]]

    def one(name, widen, kw, stack):
        """一个配置：分析、残差、随模型变的量；要给仿真当真值的配置另算真值的信号；主配置另算噪声的份额和尾巴。"""
        t0 = time.time()
        scan = with_outline(f.scan, widen)
        if stack is not None:
            scan = with_stack(scan, stack)
        if name == "flat prior":
            with flat_prior():
                res = analyse(scan, **kw)
        else:
            res = analyse(scan, **kw)
        summary, resid = residual_summary(res, f, E, regions, reference=None if stack is None else f.data)
        entry = {"m8": m8_numbers(res), **summary}
        if name in ("primary", "L 0.5 um", "L 1.27 um", "L 2.0 um", "background removed", "frame offsets", "flat prior"):
            entry["model"] = model_summaries(res, f)
        I = res["internal"]
        truths, extra = {}, {}
        if name in ("primary", "widen 80 nm", "L 2.0 um", "L 0.5 um"):
            signal, amps, w_true = zone_truth(I["dec"], I["Uc"], I["data"], f.valid, bridge_pixels, I["prior_current"])
            truths[name] = signal
            if name == "primary":
                extra["zone_amplitudes_primary"] = [r4s(a) for a in amps]
        if name == "primary":
            # 噪声本身经过同样的拟合剩多少（线性的本底），和残差随信号大小的变化
            rng = np.random.default_rng(seed)
            dec, cut = I["dec"], I["cutoff"]
            fit = lambda z: z - np.where(np.isfinite(b := dec.blur(dec.deconvolve(z, cut, row_fraction=I["rho"], fast_axis=I["fast_axis"], weights=I["weights"]))), b, 0.0)
            floor = {reg: 0.0 for reg in regions}
            draws = 6
            for _ in range(draws):
                z = np.array([sigma[k] * correlated_noise(f.mask.shape, rho[k, 0], rho[k, 1], rng) for k in range(n)])
                rz = fit(np.where(f.valid, z, np.nan))
                for reg, sel in regions.items():
                    floor[reg] += float(sum((rz[k][sel & f.valid[k]] ** 2).sum() for k in range(n))) / draws
            sse = {reg: float(sum((resid[k][sel & f.valid[k]] ** 2).sum() for k in range(n))) for reg, sel in regions.items()}
            pred = np.where(np.isfinite(b := dec.blur(I["w"])), b, 0.0)
            levels = [0, 2, 5, 10, 15, 20, 30, 50]
            inside = np.array([E & f.valid[k] for k in range(n)])
            by_level = [{"signal_nA": [a, b0], "residual_rms_nA": r4(np.sqrt(np.mean(resid[inside & (pred >= a) & (pred < b0)] ** 2))), "pixels": int((inside & (pred >= a) & (pred < b0)).sum())}
                        for a, b0 in zip(levels[:-1], levels[1:])]
            extra["primary_residual"] = {"what": "noise_share：只有噪声（相邻像素相关，标准差取轮廓以外截断正态拟合的值）经过同样的拟合以后剩下的残差平方和，"
                                                 "占实际残差平方和的比例；by_signal_level：残差的方均根随模型给的信号大小的变化（模型够不着的像素算在 0–2 nA 一档）",
                                         "noise_sigma_nA": r4s(sigma), "noise_share_total": r4(sum(floor.values()) / sum(sse.values())),
                                         "noise_share_by_region": {reg: r4(floor[reg] / sse[reg]) for reg in regions}, "by_signal_level": by_level}
            extra["tails_digitized"] = tail_profile(dec, res["geom"], I["Uc"], I["data"], f.valid, f, np.zeros((n, 2), int))
        return entry, truths, extra, round(time.time() - t0)

    runs, truths = {}, {}
    for name, widen, kw, stack in configs:
        entry, new, extra, seconds = in_child(one, name, widen, kw, stack)
        runs[name] = entry
        truths.update(new)
        if "zone_amplitudes_primary" in extra:
            out["zone_amplitudes_primary"] = extra["zone_amplitudes_primary"]
            out["primary_residual"] = extra["primary_residual"]
            out["tails"] = {"what": "只有 |u| < a 的格点有灵敏度、再加一个常数本底时，拟合解释掉的比例随热化长度的变化；左右两侧分开。"
                                    "emulated：真值是 a = 1.25 μm、L = 0.86 μm 的仿真数据（只有数字化的毛病；这三幅图里区外没有灵敏度）",
                            "digitized": extra["tails_digitized"]}
        log(f"  {name}: 没解释掉 {entry['unexplained_over_signal']}，M8 的量 {entry['m8']['misfit_over_signal']}，{seconds} s")
    out["runs"] = runs
    np.savez_compressed(TRUTHS, **{name.replace(" ", "_"): t for name, t in truths.items()})
    return out


def stage_emulate(f: Frames, simple, model, seed=2, log=print, quick=False):
    """已知答案的仿真数据，照 M8 的原样分析（热化长度从数据里估）。真值的信号由 model 阶段存在 data/fig2a/m9_truths.npz 里。"""
    rng = np.random.default_rng(seed)
    n = len(f.temps)
    E, regions = regions_for_residual(f, simple["dips"].get("arrow_targets_um"))
    offsets_px = np.c_[np.array(simple["frame_offset_nm"]["values"]) * 1e-9 / f.h, np.zeros(n)]
    noise_fit = simple["noise"]
    sigma, rho = np.array(noise_fit["noise_sigma_used_nA"]), np.c_[noise_fit["latent_correlation_x"], noise_fit["latent_correlation_y"]]
    truths = np.load(TRUTHS)
    targets = simple["dips"].get("arrow_targets_um") or []
    k_lo, k_hi = int(np.argmin(np.abs(f.temps - 7.79))), int(np.argmin(np.abs(f.temps - 8.25)))
    whole0 = np.zeros((n, 2), int)
    out = {}
    mu = np.array(noise_fit["noise_mean_used_nA"])
    noise = lambda: np.array([sigma[k] * correlated_noise(f.mask.shape, rho[k, 0], rho[k, 1], rng) for k in range(n)])
    mult = lambda s: s * (1.0 + MULT_NOISE * np.array([correlated_noise(f.mask.shape, rho[k, 0], rho[k, 1], rng) for k in range(n)]))
    applied_px = np.round(offsets_px[:, 0]).astype(int)                 # 仿真里各幅图挪的是整数个像素
    moved = lambda s: np.array([ms.shift_frame(s[k], (-int(applied_px[k]), 0), 0.0) for k in range(n)])
    S0, S_wide, S_long = truths["primary"], truths["widen_80_nm"], truths["L_2.0_um"]
    emulations = [  # 名称, 真值的信号, 怎么分析（None：照 M8 的原样；"primary"、"flat"：同一份"只有数字化的毛病"的数据换一种分析）
        ("digitization only", S0, None),
        ("digitization only, measured offset level added", S0 + mu[:, None, None], None),
        ("frame offsets as measured", moved(S0), None),
        ("support 80 nm wider per side", S_wide, None),
        ("true healing length 2.0 um", S_long, None),
        ("multiplicative noise 13%", mult(S0), None),
        ("offsets + wider support + multiplicative noise", mult(moved(S_wide)), None),
        ("digitization only, analysed with the primary configuration", S0, "primary"),
        ("digitization only, analysed with a flat prior", S0, "flat"),
    ]

    def one(name, stack, how):
        t0 = time.time()
        scan = with_stack(f.scan, stack)
        if how is None:                                                 # 照 M8 的原样分析（默认的针尖核和热化长度估计）；权重跟着 --prior-power
            res = ms.analyze(scan, keep=True, **({} if PRIOR_POWER == 2.0 else {"settings": {"prior_power": PRIOR_POWER}}))
        elif how == "flat":
            with flat_prior():
                res = analyse(scan, healing=PRIMARY["healing"], cutoff=PRIMARY["cutoff"])
        else:
            res = analyse(scan, healing=PRIMARY["healing"], cutoff=PRIMARY["cutoff"])
        fe = dataclasses.replace(f, data=stack)
        entry = {"m8": m8_numbers(res), **residual_summary(res, fe, E, regions)[0], "flag_texts": [t.split("：")[0][:40] for t in res["flags"]]}
        # 同样的不用模型的量：边缘的偏移和加宽（看估计方法本身给多少），箭头所指位置上的"凹陷"（真值里没有缺陷）
        edges = [edge_regions(stack[k], fe)[1] for k in range(n - 1)]
        entry["edges"] = {reg: {"offset_nm": [e[reg]["offset_nm"] for e in edges], "widening_per_side_nm": [e[reg]["widening_per_side_nm"] for e in edges]} for reg in REGIONS}
        own = [(edges[k]["bridge"]["offset_nm"] or 0.0) * 1e-9 for k in range(n - 1)]                     # 这组仿真自己量出的横向偏移
        prof = [smooth(axial_profile(stack[k], fe, own[k]), DIP_SMOOTH) for k in range(n - 1)]
        found = [[find_dip(q, f.u, (t0_ * 1e-6 - DIP_HALF_WINDOW, t0_ * 1e-6 + DIP_HALF_WINDOW)) for q in prof] for t0_ in targets]
        entry["dip_ratio_at_arrows"] = [[r4(x[4]) for x in row] for row in found]
        entry["dip_local_ratio_at_arrows"] = [[r4(local_depth(*x[1:4])) for x in row] for row in found]
        # 低转变温度区：真值是 ±1.25 μm。原始信号上（论文的做法）和反卷积以后各是多少
        raw = crossing_zone(axial_profile(stack[k_lo], fe, own[k_lo]), axial_profile(stack[k_hi], fe, own[k_hi]), f.u, 0.1e-6)
        summary = model_summaries(res, fe)
        entry["low_tc_zone_um"] = {"truth": [-ZONE_HALF * 1e6, ZONE_HALF * 1e6], "raw_signal": [None if z is None else r4(z * 1e6) for z in raw], "deconvolved": summary["low_tc_zone_um"]}
        entry["bridge_signal_from_bridge_cells"], entry["negative_fraction"] = summary["bridge_signal_from_bridge_cells"], summary["negative_fraction"]
        tails = None
        if name == "digitization only":
            Ie = res["internal"]
            tails = tail_profile(Ie["dec"], res["geom"], Ie["Uc"], Ie["data"], f.valid, f, whole0)
        return entry, tails, round(time.time() - t0)

    emu, null_stack = {}, None
    for name, signal, how in emulations[:2] if quick else emulations:
        stack = digitize_like(signal, noise(), f.valid) if how is None else null_stack
        if name == "digitization only":
            null_stack = stack
        entry, tails, seconds = in_child(one, name, stack, how)
        if tails is not None:
            out["tails_emulated"] = tails
        emu[name] = entry
        log(f"  仿真 {name}: 没解释掉 {entry['unexplained_over_signal']}，M8 的量 {entry['m8']['misfit_over_signal']} / {entry['m8']['quiet_excess']}，{seconds} s")
    out["applied_offsets_nm"] = r4s(applied_px * f.h * 1e9)
    out["emulations"] = {"what": "真值：每幅图两个系数的分区模型（|u| < 1.25 μm 一个，别处一个；6.70–7.79 K 三幅别处的系数是零），热化长度 0.86 μm，虚线轮廓，没有位移。"
                                 "加上相邻像素相关的噪声，截在 0 和 50 nA，量化，套上真实的无效像素，然后照 M8 的原样分析。别的几行在真值里各加一种不符；"
                                 "最后两行是第一行的同一份数据换一种分析",
                         "zone_amplitudes_primary": model.get("zone_amplitudes_primary"), "runs": emu}
    return out


def stage_defects(f: Frames, simple, seed=3, log=print):
    """三种缺陷在沿轴线的剖面上各是什么样子（真值已知，SYNTHETIC；只量剖面，不反卷积）。

    两个热化长度（0.86、0.5 μm）、两种缺陷长度各做一遍：两区真值上在真的图的两个凹陷处加缺陷，做成同样的图，
    在论文箭头的位置上量深度比。每种做 6 份噪声，取中位数。
    """
    rng = np.random.default_rng(seed)
    n = len(f.temps)
    noise_fit = simple["noise"]
    sigma, rho = np.array(noise_fit["noise_sigma_used_nA"]), np.c_[noise_fit["latent_correlation_x"], noise_fit["latent_correlation_y"]]
    targets = simple["dips"]["arrow_targets_um"]
    positions = [float(np.median([r["position_nm"] for r in simple["dips"][side]])) * 1e-9 for side in ("left", "right")]
    bridge_pixels = f.mask & (np.abs(f.U) < 0.5e-6)

    def one(healing):
        res = analyse(f.scan, healing=healing, cutoff=PRIMARY["cutoff"])
        I = res["internal"]
        signal, amps, w_true = zone_truth(I["dec"], I["Uc"], I["data"], f.valid, bridge_pixels, I["prior_current"])
        out = {"none": signal}
        for half in DEFECT_HALVES:
            for kind, sig in defect_truths(I["dec"], I["Uc"], w_true, amps, f.temps, positions, f, half, I["prior_current"]).items():
                out[f"{kind}, {2e6 * half:.1f} um long"] = sig
        return out

    result, result_local = {}, {}
    for healing in (PRIMARY["healing"], 0.5e-6):
        t0 = time.time()
        truths = in_child(one, healing)
        rows, rows_local = {}, {}
        for name, sig in truths.items():
            ratios, local = [], []
            for _ in range(6):
                stack = digitize_like(sig, np.array([sigma[k] * correlated_noise(f.mask.shape, rho[k, 0], rho[k, 1], rng) for k in range(n)]), f.valid)
                fe = dataclasses.replace(f, data=stack)
                prof = [smooth(axial_profile(stack[k], fe), DIP_SMOOTH) for k in range(n - 1)]
                found = [[find_dip(q, f.u, (t0_ * 1e-6 - DIP_HALF_WINDOW, t0_ * 1e-6 + DIP_HALF_WINDOW)) for q in prof] for t0_ in targets]
                ratios.append([[x[4] for x in row] for row in found])
                local.append([[local_depth(*x[1:4]) for x in row] for row in found])
            rows[name] = [r4s(row) for row in np.nanmedian(np.array(ratios, float), axis=0)]
            rows_local[name] = [r4s(row) for row in np.nanmedian(np.array(local, float), axis=0)]
        result[f"{healing * 1e6:.2f}"], result_local[f"{healing * 1e6:.2f}"] = rows, rows_local
        log(f"  热化长度 {healing * 1e6:.2f} μm：{time.time() - t0:.0f} s")
    return {"what": "两区真值上在真的图的两个凹陷处各加一段横向占满的缺陷（两种长度），三种：tc（局部转变温度低 "
                    f"{DEFECT_TC_SHIFT} K）、dead（这一段没有灵敏度）、absorption（针尖在它上方时信号乘 {DEFECT_ABSORPTION}）；none 是没有缺陷。"
                    "做成同样的图以后，在论文箭头位置上量深度比（左、右两行，各 6.70–8.33 K；6 份噪声的中位数）。按热化长度（μm）分组。"
                    "local_ratios 是同样位置上最小值除以两个肩里较低的一个。SYNTHETIC",
            "positions_um": r4s(np.array(positions) * 1e6), "ratios": result, "local_ratios": result_local}


# ---------------------------------------------------------------- 表格和图
def fmt(x, digits=3):
    return "—" if x is None else f"{x:.{digits}g}"


def stage_tables(out):
    S, M = out["simple"], out.get("model")
    T = S["temperatures_K"]
    head = "| | " + " | ".join(f"{t:.2f} K" for t in T) + " |\n|---|" + "---|" * len(T)
    print("全部来自数字化的 Fig. 2(a)（digitized，不是原始数据），由 `python scripts/run_m9.py tables` 生成。只作定性判断。\n")
    print("## 不用模型的检查\n")
    print("### 表 1 与 Fig. 2(c) 对照（只是检查数字化）：各幅图的平均信号（归一到最大的一幅）除以 Fig. 2(c) 的积分信号\n")
    print(head)
    for name in ("whole window", "outline plus 100 nm"):
        print(f"| {name} | " + " | ".join(fmt(x) for x in S["fig2c"][name]["ratio_to_fig2c"]) + " |")
    print("| 窗口里被截成 0 的像素比例 | " + " | ".join(fmt(x, 2) for x in S["fig2c"]["zero_fraction_in_window"]) + " |")
    print("\n### 表 2 轮廓以外的远处（离虚线轮廓 0.45 μm 以外），两侧分开：平均值 / 被截成 0 的比例 / 截断正态拟合的平均值 / 标准差 (nA)\n")
    print(head)
    for side in ("minus_v", "plus_v"):
        print(f"| {side} | " + " | ".join(f"{fmt(r[side]['mean_nA'])} / {fmt(r[side]['zero_fraction'], 2)} / {fmt(r[side]['fit_mean_nA'], 2)} / {fmt(r[side]['fit_sigma_nA'])}" for r in S["outside"]["frames"]) + " |")
    print("| +v 一侧的标准差，截断点取 0.1 / 0.3 / 0.5 nA | " + " | ".join(" / ".join(fmt(x) for x in row) for row in S["outside"]["sigma_vs_censoring_point_nA"]) + " |")
    print("\n### 表 3 信号的边缘相对虚线轮廓：整体往 +v 的偏移 / 每侧多出的宽度 (nm)，中位数 ± 1.4826·MAD/√n；空着的是峰值不到 3 nA、没有量\n")
    print(head)
    for name in REGIONS:
        cells = []
        for t in T:
            r = S["edges"]["frames"][f"{t:.2f}"]["regions"][name]
            cells.append("—" if r["offset_nm"] is None else f"{r['offset_nm']:+.0f} ± {r['offset_err_nm']:.0f} / {r['widening_per_side_nm']:+.0f} ± {r['widening_err_nm']:.0f}")
        print(f"| {name} | " + " | ".join(cells) + " |")
    print("\n### 表 4 窄桥旁边、轮廓以外：最小值 (nA) @ 离信号边缘的距离 (nm) → 更远处（0.45–0.9 μm）的水平 (nA)\n")
    print(head)
    for side in ("minus_v", "plus_v"):
        print(f"| {side} | " + " | ".join("—" if side not in r else f"{fmt(r[side]['minimum_nA'], 2)} @ {fmt(r[side]['minimum_at_nm_from_edge'])} → {fmt(r[side]['level_beyond_nA'], 2)}" for r in S["beside_bridge"]["frames"]) + " |")
    print("| 窄桥上的峰值 | " + " | ".join(fmt(r["bridge_peak_nA"]) for r in S["beside_bridge"]["frames"]) + " |")
    D = S["dips"]
    print(f"\n### 表 5 两个凹陷（位置取自论文的箭头：{D['arrow_targets_um']} μm）：最小值的位置 (nm) / 深度比 / 最小值除以较低的肩；最后一行是没有标缺陷的地方同样的两个量\n")
    print("| | " + " | ".join(f"{t:.2f} K" for t in T[:-1]) + " |\n|---|" + "---|" * (len(T) - 1))
    for side in ("left", "right"):
        if side in D:
            print(f"| {side} | " + " | ".join(f"{r['position_nm']:+.0f} / {fmt(r['depth_ratio'], 2)} / {fmt(r.get('local_ratio'), 2)}" for r in D[side]) + " |")
    if "null" in D:
        print("| 别处：深度比的最小 / 中位数；除以较低的肩的最小 / 中位数 | "
              + " | ".join(f"{fmt(r['minimum'], 2)} / {fmt(r['median'], 2)}；{fmt(r.get('local_minimum'), 2)} / {fmt(r.get('local_median'), 2)}" for r in D["null"]) + " |")
    C = S["coldest_frame_wins"]
    half = len(C["v_nm"]) // 2
    side = lambda xs, plus: sum(xs[half + 3:]) if plus else sum(xs[:half - 3])
    print("\n### 表 5b 窄桥中段逐像素\"信号最大的是 6.70 K 那幅\"的像素数 / 够条件的像素数（离轮廓中线 120 nm 以外，两侧分开）\n")
    print("| | −v 一侧 | +v 一侧 |\n|---|---|---|")
    print(f"| 原样 | {side(C['raw'], False)} / {side(C['raw_pixels'], False)} | {side(C['raw'], True)} / {side(C['raw_pixels'], True)} |")
    print(f"| 各幅图按量出的偏移平移 {C['applied_shift_px']} 个像素以后 | {side(C['aligned'], False)} / {side(C['aligned_pixels'], False)} | {side(C['aligned'], True)} / {side(C['aligned_pixels'], True)} |")
    N = S["noise"]
    print(f"\n### 表 6 M8 的\"衬底起伏\"那条报警（界限 1.3）：七幅图合在一起实际是 {fmt(N['observed_pooled'])}；轮廓以外只有相关噪声和截断时是 {fmt(N['null_pooled_mean'])}"
          f"（20 次：{fmt(N['null_pooled_min_max'][0])}–{fmt(N['null_pooled_min_max'][1])}）\n")
    print(head)
    for key, label_ in (("lag1_along_x", "相邻像素的相关系数，沿 x"), ("lag1_along_y", "沿 y"), ("zero_fraction", "被截成 0 的比例"), ("sigma_second_difference_nA", "二阶差分的 σ (nA)"),
                        ("ratio_this_frame", "这一幅单独算的比值"), ("ratio_expected_from_correlation", "按相关系数应有的比值")):
        print(f"| {label_} | " + " | ".join(fmt(r[key], 2 if "lag" in key or "zero" in key else 3) for r in N["frames"]) + " |")
    print("| 只有相关噪声和截断时这一幅的比值 | " + " | ".join(fmt(x) for x in N["null_per_frame_mean"]) + " |")
    print("| 仿真用的截断以前的相关系数，沿 x / 沿 y | " + " | ".join(f"{fmt(a, 2)} / {fmt(b, 2)}" for a, b in zip(N["latent_correlation_x"], N["latent_correlation_y"])) + " |")
    print("| 这样造的噪声截断以后量到的相关系数，沿 x | " + " | ".join(fmt(x, 2) for x in N["null_lag1_along_x"]) + " |")
    print("| 截断正态拟合的噪声标准差 (nA) | " + " | ".join(fmt(x) for x in N["noise_sigma_used_nA"]) + " |")
    if not M:
        return
    regions = list(next(iter(M["runs"].values()))["share_of_residual"])
    print("\n## 用模型的检查\n")
    print(f"### 表 7 没解释掉的信号：同一批像素上（虚线轮廓向外 100 nm 以内，{M['evaluation_pixels']} 个像素 × 7 幅）残差的方均根 / 信号的方均根；后面是残差平方和在各块里的份额\n")
    print("| 配置 | 没解释掉 / 信号 | " + " | ".join(regions) + " | M8 的 misfit | M8 的衬底起伏 | 报警数 | 用的热化长度 (μm) |\n|---|---|" + "---|" * (len(regions) + 4))
    order = ["primary", "M8 default (L estimated)", "L 0.5 um", "L 1.27 um", "L 2.0 um", "frame offsets", "widen 40 nm", "widen 80 nm", "tip 60 nm", "background removed", "cut-off 85 nm", "flat prior"]
    for name in [k for k in order if k in M["runs"]]:
        r = M["runs"][name]
        print(f"| {name} | {fmt(r['unexplained_over_signal'])} | " + " | ".join(fmt(r["share_of_residual"][k], 2) for k in regions) +
              f" | {fmt(r['m8']['misfit_over_signal'])} | {fmt(r['m8']['quiet_excess'])} | {r['m8']['flags']} | {fmt(r['m8']['healing_used_um'])} |")
    R = M["primary_residual"]
    print(f"\n### 表 8 主配置的残差里噪声占多少：只有噪声经过同样的拟合剩下的残差平方和 / 实际的残差平方和 = {fmt(R['noise_share_total'], 2)}\n")
    print("| | " + " | ".join(regions) + " |\n|---|" + "---|" * len(regions))
    print("| 噪声的份额 | " + " | ".join(fmt(R["noise_share_by_region"][k], 2) for k in regions) + " |")
    pr = M["runs"]["primary"]
    print("| 残差的方均根 (nA) | " + " | ".join(fmt(pr["residual_rms_by_region_nA"][k]) for k in regions) + " |")
    print("| 信号的方均根 (nA) | " + " | ".join(fmt(pr["signal_rms_by_region_nA"][k]) for k in regions) + " |")
    print("\n残差的方均根随模型给的信号大小：" + "；".join(f"{b['signal_nA'][0]}–{b['signal_nA'][1]} nA：{fmt(b['residual_rms_nA'])}" for b in R["by_signal_level"]) + "\n")
    print("### 表 9 已知答案的仿真数据照 M8 的原样分析（热化长度从数据里估）；第一行是真的数据\n")
    print("| 数据 | 没解释掉 / 信号 | M8 的 misfit（界限 0.10） | M8 的衬底起伏（界限 1.3） | 报警数 | 各温度估出的热化长度 (μm) | 用的 (μm) |\n|---|---|---|---|---|---|---|")
    row = lambda name, r: print(f"| {name} | {fmt(r['unexplained_over_signal'])} | {fmt(r['m8']['misfit_over_signal'])} | {fmt(r['m8']['quiet_excess'])} | {r['m8']['flags']} | "
                                f"{r['m8']['healing_estimates_um']} | {fmt(r['m8']['healing_used_um'])} |")
    if "M8 default (L estimated)" in M["runs"]:
        row("digitized Fig. 2(a)", M["runs"]["M8 default (L estimated)"])
    for name, r in M.get("emulations", {}).get("runs", {}).items():
        row("仿真：" + name, r)
    emu = M.get("emulations", {}).get("runs", {})
    if emu:
        rng_ = lambda xs: "—" if not [x for x in xs if x is not None] else f"{min(x for x in xs if x is not None):.3g}–{max(x for x in xs if x is not None):.3g}"
        print("\n### 表 9b 仿真数据上同样的不用模型的量，和各块里残差的方均根 (nA)；第一行是真的数据（主配置）\n")
        print("| 数据 | 窄桥处的横向偏移，6.70–8.33 K (nm) | 每侧多出的宽度：窄桥 / 右颈 / 右侧远处的展宽段，7.79–8.25 K (nm) | 箭头位置上的深度比，6.70–8.25 K：左 / 右 | 残差：轮廓外 / 边缘带 / 窄桥内部 / 展宽段内部 | 低转变温度区 (μm)：原始信号 / 反卷积 |\n|---|---|---|---|---|---|")
        fr = S["edges"]["frames"]
        Tk = [f"{t:.2f}" for t in T[:-1]]
        real_w = lambda reg: rng_([fr[t]["regions"][reg]["widening_per_side_nm"] for t in Tk[2:5]])
        pr, D = M["runs"]["primary"], S["dips"]
        rr = lambda r: " / ".join(fmt(r["residual_rms_by_region_nA"][k]) for k in regions if "defect" not in k)
        print(f"| digitized Fig. 2(a) | {' / '.join(fmt(fr[t]['regions']['bridge']['offset_nm'], 2) for t in Tk)} | {real_w('bridge')} / {real_w('right neck')} / {real_w('right far taper')} | "
              f"{rng_([r['depth_ratio'] for r in D['left'][:5]])} / {rng_([r['depth_ratio'] for r in D['right'][:5]])} | {rr(pr)} | {S['low_tc_zone']['from_frames_um']} / {pr['model']['low_tc_zone_um']} |")
        for name, r in emu.items():
            e, d = r["edges"], r["dip_ratio_at_arrows"]
            z = r.get("low_tc_zone_um", {})
            print(f"| 仿真：{name} | {' / '.join(fmt(x, 2) for x in e['bridge']['offset_nm'])} | {rng_(e['bridge']['widening_per_side_nm'][2:5])} / {rng_(e['right neck']['widening_per_side_nm'][2:5])} / "
                  f"{rng_(e['right far taper']['widening_per_side_nm'][2:5])} | {rng_(d[0][:5])} / {rng_(d[1][:5])} | {rr(r)} | {z.get('raw_signal')} / {z.get('deconvolved')} |")
        print("\n仿真的真值里没有缺陷，低转变温度区是 ±1.25 μm；薄膜掩模按像素取整，所以仿真里窄桥处的偏移有约 −7 nm 的本底。"
              f"\"frame offsets\"的仿真里各幅图挪的是整数个像素：{M['emulations'].get('applied_offsets_nm')} nm。")
    DT = M.get("defect_types")
    if DT:
        print(f"\n### 表 9c 三种缺陷的仿真（真值已知，SYNTHETIC）：论文箭头位置上的深度比，6.70–8.33 K；缺陷放在 {DT['positions_um']} μm\n")
        print("| 热化长度 (μm) | 缺陷 | 左 | 右 |\n|---|---|---|---|")
        for healing, kinds in DT["ratios"].items():
            for kind, rows in kinds.items():
                print(f"| {healing} | {kind} | " + " | ".join(" / ".join(fmt(x, 2) for x in row) for row in rows) + " |")
        D = S["dips"]
        print("| — | digitized Fig. 2(a) | " + " | ".join(" / ".join(fmt(r["depth_ratio"], 2) for r in D[side]) for side in ("left", "right")) + " |")
        if "local_ratios" in DT:
            print("\n### 表 9d 同样的仿真和位置：最小值除以两个肩里较低的一个（不受凹陷一侧信号本来就高的影响），6.70–8.33 K\n")
            print("| 热化长度 (μm) | 缺陷 | 左 | 右 |\n|---|---|---|---|")
            for healing, kinds in DT["local_ratios"].items():
                for kind, rows in kinds.items():
                    print(f"| {healing} | {kind} | " + " | ".join(" / ".join(fmt(x, 2) for x in row) for row in rows) + " |")
            print("| — | digitized Fig. 2(a) | " + " | ".join(" / ".join(fmt(r.get("local_ratio"), 2) for r in D[side]) for side in ("left", "right")) + " |")
            emu_runs = M.get("emulations", {}).get("runs", {})
            for name, r in emu_runs.items():
                if "dip_local_ratio_at_arrows" in r and "analysed with" not in name:
                    print(f"| 0.86（2.0 的一组除外） | 没有缺陷的仿真：{name} | " + " | ".join(" / ".join(fmt(x, 2) for x in row) for row in r["dip_local_ratio_at_arrows"]) + " |")
    print("\n### 表 10 随热化长度变的量（模型给的，不是测量）\n")
    print("| 配置 | 7.79 K 的灵敏度大于 8.25 K 的范围 (μm) | 窄桥上的信号里来自窄桥自己格点的份额，各幅图 6.70–8.33 K | 灵敏度里负值的份额，各幅图 |\n|---|---|---|---|")
    for name in ("L 0.5 um", "primary", "L 1.27 um", "L 2.0 um", "background removed", "frame offsets", "flat prior"):
        if name in M["runs"] and "model" in M["runs"][name]:
            m = M["runs"][name]["model"]
            print(f"| {name} | {m['low_tc_zone_um']} | " + " / ".join(fmt(x, 2) for x in m["bridge_signal_from_bridge_cells"]) + " | " + " / ".join(fmt(x, 2) for x in m["negative_fraction"]) + " |")
    z = S["low_tc_zone"]
    print(f"\n原始信号上同样的范围：{z['from_frames_um']} μm；论文 Fig. 2(b)：{z['fig2b_um']} μm；窄桥两端 ±0.65 μm。\n")
    print("### 表 11 尾巴：假设只有 |u| < a 的格点有灵敏度时拟合得最好的热化长度 (μm)，左侧 / 右侧；带 * 的落在候选范围的边上\n")
    for key, title in (("digitized", "数字化的 Fig. 2(a)"), ("emulated", "仿真（真值 a = 1.25 μm、L = 0.86 μm）")):
        if key not in M["tails"]:
            continue
        tails = M["tails"][key]
        sources = list(next(iter(tails.values()))["left"])
        print(f"{title}：\n\n| | " + " | ".join(f"a = {a} μm" for a in sources) + " |\n|---|" + "---|" * len(sources))
        for t, frame in tails.items():
            cell = lambda r: f"{fmt(r['best_L_um'])}{'*' if r['at_grid_edge'] else ''}（{fmt(max(r['explained']), 2)}）"
            print(f"| {t} K | " + " | ".join(f"{cell(frame['left'][a])} / {cell(frame['right'][a])}" for a in sources) + " |")
        print()
    print("括号里是拟合解释掉的比例（最好的那个热化长度处）。")


def stage_figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    from matplotlib.lines import Line2D
    S, M = out["simple"], out.get("model")
    T = np.array(S["temperatures_K"])
    fig, axes = plt.subplots(2, 3, figsize=(16, 11))
    val = lambda x: np.nan if x is None else x
    below = dict(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=7.5, frameon=False)
    # (a) 横向偏移
    ax = axes[0, 0]
    for name, style in (("bridge", "o-"), ("right end", "s--"), ("right neck", "^--"), ("left neck", "v--"), ("left far taper", "x:"), ("right far taper", "+:")):
        y = np.array([val(S["edges"]["frames"][f"{t:.2f}"]["regions"][name]["offset_nm"]) for t in T])
        e = np.array([val(S["edges"]["frames"][f"{t:.2f}"]["regions"][name]["offset_err_nm"]) for t in T])
        ok = np.isfinite(y) & (e < 25)
        ax.errorbar(T[ok], y[ok], e[ok], fmt=style, ms=5, lw=1, capsize=2, label=name)
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_xlabel("T (K)"); ax.set_ylabel("offset of the signal toward +v (nm)")
    ax.set_title("(a) Signal position relative to the dashed outline\n(regions with scatter above 25 nm not shown)", fontsize=10)
    ax.legend(ncol=3, **below)
    # (b) 窄桥中段的横向剖面
    ax = axes[0, 1]
    tb = S["transverse_bridge"]
    v = np.array(tb["v_nm"])
    for k, t in enumerate(T[:-1]):
        y = np.array([val(x) for x in tb["profile_nA"][k]])
        ax.semilogy(v, np.clip(y, 0.03, None), lw=1.2, label=f"{t:.2f} K")
    for e in tb["outline_edges_nm"]:
        ax.axvline(e, color="k", ls="--", lw=0.8)
    ax.set_xlim(-900, 900); ax.set_ylim(0.03, 60)
    ax.set_xlabel("v, across the bridge (nm)"); ax.set_ylabel("NFPC averaged over |u| < 0.5 μm (nA)")
    ax.set_title("(b) Transverse profile across the bridge\n(dashed: outline drawn in the paper)", fontsize=10)
    ax.legend(ncol=6, **below)
    # (c) 凹陷
    ax = axes[0, 2]
    D = S["dips"]
    for side, style in (("left", "o-"), ("right", "s-")):
        if side in D:
            ax.plot([r["T_K"] for r in D[side]], [val(r.get("local_ratio")) for r in D[side]], style, label=f"{side} defect (arrow at {D['arrow_targets_um'][0 if side == 'left' else 1]:+.2f} μm)")
    if "null" in D:
        tn = [r["T_K"] for r in D["null"]]
        ax.fill_between(tn, [val(r.get("local_minimum")) for r in D["null"]], [val(r.get("local_median")) for r in D["null"]], color="0.8", label="elsewhere along the device: minimum to median")
    emu0 = (M or {}).get("emulations", {}).get("runs", {}).get("digitization only")
    if emu0:
        both = np.array(emu0.get("dip_local_ratio_at_arrows", emu0["dip_ratio_at_arrows"]), float)
        ax.plot(T[:both.shape[1]], both.min(axis=0), "k:", lw=1, label="same positions, emulation without defects (lower of the two)")
    DT = (M or {}).get("defect_types", {}).get("local_ratios", {}).get("0.86", {})
    for kind, style, text in (("absorption, 0.2 um long", "C2--", "emulated: half the power absorbed over 0.2 μm"), ("dead, 0.4 um long", "C3--", "emulated: no sensitivity over 0.4 μm"),
                              ("tc, 0.4 um long", "C4--", "emulated: local Tc lower by 0.3 K over 0.4 μm")):
        if kind in DT:
            ax.plot(T[:len(DT[kind][0])], np.nanmean(np.array(DT[kind], float), axis=0), style, lw=1, label=text + " (mean of the two)")
    ax.set_ylim(0.3, 1.05); ax.set_xlabel("T (K)"); ax.set_ylabel("dip minimum / lower shoulder (1 = no dip)")
    ax.set_title("(c) The two dips marked as defects in the paper", fontsize=10)
    ax.legend(ncol=1, **below)
    if M:
        # (d) 没解释掉的信号
        ax = axes[1, 0]
        order = ["primary", "L 0.5 um", "L 1.27 um", "L 2.0 um", "frame offsets", "widen 40 nm", "widen 80 nm", "tip 60 nm", "background removed", "cut-off 85 nm", "flat prior"]
        names = [k for k in order if k in M["runs"]]
        regions = list(M["runs"]["primary"]["share_of_residual"])
        bottom = np.zeros(len(names))
        for j, reg in enumerate(regions):
            h_ = np.array([M["runs"][k]["unexplained_over_signal"] ** 2 * M["runs"][k]["share_of_residual"][reg] for k in names])
            ax.barh(range(len(names)), h_, left=bottom, label=reg, color=plt.cm.tab10(j))
            bottom += h_
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8); ax.invert_yaxis()
        ax.set_xlabel("residual sum of squares / signal sum of squares\n(same pixels for every row: outline plus 100 nm)")
        ax.set_title("(d) Unexplained signal by configuration, split by region\n(primary: no shifts, drawn outline, L = 0.86 μm, cut-off 155 nm)", fontsize=10)
        ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.45, -0.2), fontsize=7, frameon=False)
        # (e) 真的数据与仿真：M8 的两个诊断量，各除以它的界限
        ax = axes[1, 1]
        rows = [("digitized Fig. 2(a)", M["runs"].get("M8 default (L estimated)"))] + [("emulation: " + k, r) for k, r in M.get("emulations", {}).get("runs", {}).items()]
        rows = [(k, r) for k, r in rows if r]
        y = np.arange(len(rows))
        ax.barh(y - 0.2, [r["m8"]["misfit_over_signal"] / ms.FLAG_LIMITS["misfit_over_signal"] for _, r in rows], height=0.38, color="C0", label="unexplained signal / signal (limit 0.10)")
        ax.barh(y + 0.2, [val(r["m8"]["quiet_excess"]) / ms.FLAG_LIMITS["quiet_excess"] for _, r in rows], height=0.38, color="C1", label="fluctuation outside the film / noise (limit 1.3)")
        ax.axvline(1.0, color="k", ls="--", lw=1)
        ax.set_yticks(y); ax.set_yticklabels([k if len(k) < 44 else k[:42] + "…" for k, _ in rows], fontsize=6.5); ax.invert_yaxis()
        ax.set_xlabel("M8 diagnostic divided by its alarm limit (alarm fires above 1)")
        ax.set_title("(e) The two M8 alarms: digitized figure vs emulations\nwith a known truth (SYNTHETIC); 'digitization only' = model exactly right", fontsize=10)
        ax.legend(ncol=1, loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=7.5, frameon=False)
        # (f) 尾巴
        ax = axes[1, 2]
        for key, ls in (("digitized", "-"), ("emulated", "--")):
            if key not in M["tails"]:
                continue
            for j, (t, frame) in enumerate(M["tails"][key].items()):
                for side, marker in (("left", "o"), ("right", "s")):
                    a = [float(x) for x in frame[side]]
                    ax.plot(a, [frame[side][x]["best_L_um"] for x in frame[side]], ls, marker=marker, ms=4, lw=1, color=f"C{j}", alpha=0.9 if key == "digitized" else 0.55)
        ax.plot([1.25], [0.86], "k*", ms=13)
        ax.set_yscale("log"); ax.set_yticks([0.3, 0.5, 1.0, 2.0]); ax.set_yticklabels(["0.3", "0.5", "1", "2"])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("assumed half-length of the sensitive zone, a (μm)"); ax.set_ylabel("best-fitting healing length (μm)")
        ax.set_title("(f) Tail fit: healing length vs assumed source length\n(the answer follows the assumption; grid from 0.3 to 2.5 μm)", fontsize=10)
        handles = [Line2D([], [], color=f"C{j}", lw=1.5, label=f"{t} K") for j, t in enumerate(M["tails"]["digitized"])]
        handles += [Line2D([], [], color="0.3", marker="o", lw=0, label="left side"), Line2D([], [], color="0.3", marker="s", lw=0, label="right side"),
                    Line2D([], [], color="0.3", ls="-", label="digitized figure"), Line2D([], [], color="0.3", ls="--", label="emulation"),
                    Line2D([], [], color="k", marker="*", ms=10, lw=0, label="truth of the emulation")]
        ax.legend(handles=handles, ncol=3, **below)
    fig.suptitle("M9: qualitative check on the digitized Fig. 2(a) of Jing et al. (label: digitized; not raw data, not a quantitative result)", fontsize=11)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.9, bottom=0.14, hspace=0.72, wspace=0.45)
    OUT_FIG.mkdir(exist_ok=True)
    fig.savefig(OUT_FIG / "m9_fig2a_check.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- 入口
def read_results():
    if RESULTS.exists():
        return json.loads(RESULTS.read_text())
    out = {"label": "digitized", "source": "Jing et al., arXiv:2504.14547 v1, Fig. 2(a); digitized, not raw data",
           "note": "由 scripts/run_m9.py 生成。数字化的图上的定性检验：不是原始数据，不是定量结论。论文图片和二维数组不入库。"}
    if RESULTS != DEFAULT_RESULTS and DEFAULT_RESULTS.exists():         # 另放的结果：simple 阶段不用模型、与权重无关，从入库的结果里抄
        out["simple"] = json.loads(DEFAULT_RESULTS.read_text())["simple"]
        out["settings"] = {"prior_power": PRIOR_POWER, "simple_copied_from": str(DEFAULT_RESULTS.relative_to(ROOT))}
    return out


def write_results(out):
    RESULTS.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["simple", "model", "emulate", "defects", "tables", "figure"])
    ap.add_argument("--folder", default=None, help="数字化的 Fig. 2(a) 的文件夹（默认 data/fig2a）")
    ap.add_argument("--quick", action="store_true", help="model 阶段只跑三个配置、两组仿真（走通流程用，结果写到草稿文件 data/fig2a/m9_quick.json）")
    ap.add_argument("--prior-power", type=float, default=2.0, help="正则化的权重 p = |j|^q 的 q（默认 2，即入库结果用的 |j|²）；不是 2 时必须同时给 --out")
    ap.add_argument("--out", default=None, help="结果另放的目录（例如 reports/phase3/m9_q1）；给了以后不读写 reports/m9_results.json 和 figures/m9_fig2a_check.png")
    a = ap.parse_args(argv)
    global PRIOR_POWER, RESULTS, TRUTHS, OUT_FIG, QUICK_RESULTS
    if a.prior_power != 2.0 and not a.out:
        raise SystemExit("--prior-power 不是 2 时必须同时给 --out：入库的 M9 结果是用 |j|² 的权重算的，不能覆盖")
    if a.out:
        out_dir = Path(a.out).resolve()
        if out_dir in (OUT_REP.resolve(), OUT_FIG.resolve(), ROOT.resolve()):
            raise SystemExit("--out 不能是 reports/、figures/ 或仓库的根目录：入库的 M9 结果和图不能覆盖")
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = "_".join(out_dir.relative_to(ROOT.resolve()).parts) if out_dir.is_relative_to(ROOT.resolve()) else "_".join(out_dir.parts[1:])
        PRIOR_POWER, RESULTS, OUT_FIG = float(a.prior_power), out_dir / "m9_results.json", out_dir
        TRUTHS, QUICK_RESULTS = FOLDER / f"m9_truths_{tag}.npz", FOLDER / f"m9_quick_{tag}.json"
    t0 = time.time()
    if a.stage == "simple":
        out = read_results()
        out["simple"] = stage_simple(load(a.folder))
        write_results(out)
        print(f"simple：{time.time() - t0:.0f} s，写入 {RESULTS.relative_to(ROOT)}")
    elif a.stage == "model":
        out = read_results()
        if "simple" not in out:
            raise SystemExit("先跑 python scripts/run_m9.py simple")
        model = stage_model(load(a.folder), out["simple"], log=lambda s: print(s, flush=True), quick=a.quick)
        if a.quick:
            QUICK_RESULTS.write_text(json.dumps(model, ensure_ascii=False, indent=1), encoding="utf-8")
        else:
            out["model"] = model
            write_results(out)
        print(f"model：{time.time() - t0:.0f} s")
    elif a.stage == "emulate":
        out = read_results()
        if "model" not in out or not TRUTHS.exists():
            raise SystemExit("先跑 python scripts/run_m9.py model")
        emu = stage_emulate(load(a.folder), out["simple"], out["model"], log=lambda s: print(s, flush=True), quick=a.quick)
        if not a.quick:
            out["model"]["emulations"] = emu["emulations"]
            out["model"]["emulations"]["applied_offsets_nm"] = emu["applied_offsets_nm"]
            out["model"]["tails"]["emulated"] = emu["tails_emulated"]
            write_results(out)
        print(f"emulate：{time.time() - t0:.0f} s")
    elif a.stage == "defects":
        out = read_results()
        if "simple" not in out or "model" not in out:
            raise SystemExit("先跑 python scripts/run_m9.py simple 和 model")
        out["model"]["defect_types"] = stage_defects(load(a.folder), out["simple"], log=lambda s: print(s, flush=True))
        write_results(out)
        print(f"defects：{time.time() - t0:.0f} s")
    elif a.stage == "tables":
        stage_tables(read_results())
    else:
        stage_figure(read_results())
        print(OUT_FIG / "m9_fig2a_check.png")


if __name__ == "__main__":
    main()

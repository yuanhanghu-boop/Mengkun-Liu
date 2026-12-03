"""M13：用形貌通道把实验室的扫描图摆正——器件在各幅图里的位置、长度的比例、转角、平移以外的变形。

实验室的器件是用沟槽从整片 Nb 膜里隔出来的（论文 SI 3；课题组 2026-12-02）：形貌上是一片平的膜，沿器件的轮廓有两条
约 250 nm 宽的沟槽。M8 的定位（measured.locate_device）用的模板是"轮廓内是膜、轮廓外是衬底"，与它符号相反，所以这里
另做一套，M8 的不动。默认的分析流程不调用这个模块。

模型：一幅形貌 z(像素) = a·T(像素; θ) + 平面 + 噪声，T 是各像素被沟槽占的比例。θ：
  centre  窄桥中心在图里的位置（名义坐标，m）；
  scale   (sx, sy) = 名义长度 / 实际长度（扫描器是开环的，Scan_414 上约 1.5；两个方向可以不同）；
  angle   窄桥的轴线相对 x 轴的角度（度，约定与 measured 相同）；
  width   沟槽的宽度（实际长度，m）；
  shear   一幅图之内的漂移：沿慢轴（y）每走单位实际长度，样品沿 x 漂了多少（无量纲）。
a 和平面是线性的，每次直接解出来。a 的符号不事先规定（Z 通道的正方向各家软件不一样），拟合以后报出来。

长度的比例靠的是交给它的器件尺寸（design）：沿桥方向靠窄桥两端的拐点（窄桥的长度），横向主要靠窄桥的宽度（两条沟槽的
内沿相距多远），两个方向的比还靠展宽段的斜率。所以估出来的比例里混着器件实际尺寸与交给它的尺寸之差（加工的偏差、
尺寸本身给得不准），不确定度里要把它算上；线宽错 20 nm，横向的比例就差百分之五上下（reports/wp4_lab_import.md）。
沟槽的宽度是另一个自由参数，只决定沟槽看起来多宽。
"""
from __future__ import annotations

import dataclasses

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares

FABRICATION_TOLERANCE = 0.05          # 器件实际尺寸相对交给分析的尺寸的偏差（一个标准差）；ASSUMED，算进长度比例的不确定度
TIP_BLUR = 20e-9                      # 模板的边缘被针尖抹开多少（高斯的标准差，实际长度）的初值；ASSUMED，取项目里一直用的针尖半径。拟合时它是自由参数
BLUR_MAX = 120e-9                     # 抹开的上限


# ---------------------------------------------------------------- 模板
def sample_coordinates(shape, pixel, centre, angle, scale=(1.0, 1.0), shear=0.0, sub=1):
    """各（子）像素中心的器件坐标 (U, V)，实际长度 (m)。pixel、centre 是名义的；scale、shear 见模块开头。
    scale = (1, 1)、shear = 0、sub = 1 时与 measured.device_coordinates 相同。"""
    ny, nx = shape
    x = ((np.arange(nx * sub) + 0.5) / sub * pixel[0] - centre[0]) / scale[0]
    y = ((np.arange(ny * sub) + 0.5) / sub * pixel[1] - centre[1]) / scale[1]
    X, Y = np.meshgrid(x, y)
    if shear:
        X = X + shear * Y
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    return X * c + Y * s, -X * s + Y * c


def outline_half_width(U, design):
    """领结形轮廓在 u 处的半宽（写法与 measured.film_mask 相同；展宽段当作一直伸下去）。"""
    return design["bridge_width"] / 2 + design["taper_slope"] / 2 * np.clip(np.abs(U) - design["bridge_length"] / 2, 0, None)


def trench_indicator(U, V, design, width, soft=0.0):
    """点在不在沟槽里：在轮廓的外侧，沿轮廓法向的距离不超过 width。展宽段里法向距离是 (|v| − 半宽)·cosθ，θ 是斜边的倾角。

    soft = 0：返回布尔。soft > 0（一个长度，取子像素的间距）：边缘在这个宽度里线性过渡，返回 0–1 的数；
    这样模板随参数连续地变，拟合时能用小步长求导数。"""
    cos = np.where(np.abs(U) > design["bridge_length"] / 2, 1.0 / np.hypot(1.0, design["taper_slope"] / 2), 1.0)
    d = (np.abs(V) - outline_half_width(U, design)) * cos
    if not soft:
        return (d > 0) & (d < width)
    return np.clip(d / soft + 0.5, 0.0, 1.0) * np.clip((width - d) / soft + 0.5, 0.0, 1.0)


def trench_template(shape, pixel, design, centre, angle, scale=(1.0, 1.0), width=2.5e-7, shear=0.0, sub=4, blur=TIP_BLUR, blur_floor=0.25):
    """各像素被沟槽占的比例（0–1）。像素的平均由 sub × sub 的子像素完成；另按 blur（实际长度，m：针尖把边缘抹开多少）做高斯平滑，
    换成像素以后不小于 blur_floor 个像素（太小时模板随参数变得不够平滑，拟合的差分求导不稳）。blur = 0 就不平滑。"""
    if blur > 1e-6:
        raise ValueError(f"blur = {blur} m：它是实际长度（针尖的大小，几十纳米），不是像素数")
    U, V = sample_coordinates(shape, pixel, centre, angle, scale, shear, sub)
    t = trench_indicator(U, V, design, width, soft=float(np.sqrt(pixel[0] * pixel[1] / (scale[0] * scale[1]))) / sub)
    if blur:
        sigma = [max(blur * scale[i] / pixel[i], blur_floor) * sub for i in (1, 0)]              # (行, 列)，子像素
        t = gaussian_filter(t, sigma, mode="nearest")
    return t.reshape(shape[0], sub, shape[1], sub).mean(axis=(1, 3))


# ---------------------------------------------------------------- 一幅图的拟合
def level_rows(z, valid, exclude=None):
    """去掉逐行的高度跳变：每条扫描线（一行）减去它的中位数；exclude 里的像素（比如模板认为是沟槽的地方）不参加算中位数。"""
    use = valid if exclude is None else valid & ~exclude
    out = np.array(z, float)
    for j in range(out.shape[0]):
        sel = use[j] if use[j].sum() >= 4 else valid[j]
        if sel.any():
            out[j] -= np.median(out[j][sel])
    return out


def _linear(z, t, valid, XY):
    """给定模板，解 z ≈ a·t + b0 + bx·x + by·y（只用有数据的像素）。返回 (残差数组, a, 系数)。"""
    A = np.c_[t[valid], np.ones(valid.sum()), XY[0][valid], XY[1][valid]]
    coef, *_ = np.linalg.lstsq(A, z[valid], rcond=None)
    r = np.zeros(z.shape)
    r[valid] = z[valid] - A @ coef
    return r, float(coef[0]), coef


def _best_shift(z, t, valid):
    """模板 t 平移多少个像素 (dy, dx) 与 z 最像（互相关的绝对值最大；两幅图各补零到两倍大小，不卷绕）。"""
    a = np.where(valid, z - z[valid].mean(), 0.0)
    b = t - t.mean()
    ny, nx = a.shape
    F = np.fft.rfft2(a, (2 * ny, 2 * nx)) * np.conj(np.fft.rfft2(b, (2 * ny, 2 * nx)))
    c = np.abs(np.fft.irfft2(F, (2 * ny, 2 * nx)))
    j, i = np.unravel_index(np.argmax(c), c.shape)
    return (j if j < ny else j - 2 * ny), (i if i < nx else i - 2 * nx)


def fit_trench(topo, pixel, design, angle, valid=None, centre=None, scale=None, width=2.5e-7, shear=0.0, free=("centre", "scale", "angle", "width", "shear", "blur"),
               scale_range=(0.9, 2.1), sub=4, blur=TIP_BLUR, search=True):
    """把沟槽的模板拟合到一幅形貌上。

    centre、scale 不给时先搜索：scale 在 scale_range 里取 13 个值，两个方向的比 sy/sx 取 0.8、1、1.25，转角取给的值和 ±4°，
    每一组用互相关定位置，取残差最小的；
    给了 centre 而 search 为真时，仍用互相关在整幅图上重新定位置（大位移）。然后对 free 里列的参数做最小二乘（"stretch" 只动慢轴方向的比例）
    （soft-L1 的损失，对形貌上的颗粒不敏感），其余的固定在给的值上。
    "blur"（模板的边缘被抹开多少）也可以放开：针尖有多大事先不知道，抹开给错 10 nm，比例会偏 1%–2%。
    返回字典：centre（名义 m）、scale、angle、width、shear、blur、amplitude（a，m：负的表示沟槽在这个通道里是凹的）、
    r2（模板解释掉的方差比例，平面不算）、residual_rms、noise（残差的稳健标准差）、sigma（各参数的形式误差，
    键与 free 相同；不计像素之间的相关，偏小）、inside（窄桥中心是否在图里）、at_bound（哪些参数停在了界限上：这样的结果不可信）。
    """
    z0 = np.asarray(topo, float)
    valid = np.isfinite(z0) if valid is None else (np.asarray(valid, bool) & np.isfinite(z0))
    if valid.sum() < 50:
        raise ValueError("形貌上有数据的像素太少，定不了位置")
    ny, nx = z0.shape
    xn, yn = np.meshgrid(np.linspace(-1, 1, nx), np.linspace(-1, 1, ny))
    z = level_rows(np.where(valid, z0, 0.0), valid)
    mid = np.array([nx * pixel[0] / 2, ny * pixel[1] / 2])
    make = lambda c, s, a, w, k, b=blur: trench_template((ny, nx), pixel, design, c, a, s, w, k, sub, b)
    cost = lambda t: float(np.sum(_linear(z, t, valid, (xn, yn))[0] ** 2))

    def locate(s, start, a_deg):
        t = make(start, s, a_deg, width, shear)
        dy, dx = _best_shift(z, t, valid)
        c = np.array(start, float) + np.array([dx * pixel[0], dy * pixel[1]])
        return c, cost(make(c, s, a_deg, width, shear))

    if scale is None:
        best = None
        for s in np.linspace(*scale_range, 13):
            for ratio in (0.8, 1.0, 1.25):                              # sy / sx
                pair = (s / np.sqrt(ratio), s * np.sqrt(ratio))
                if not (scale_range[0] <= min(pair) and max(pair) <= scale_range[1]):
                    continue
                for da in ((-4.0, 0.0, 4.0) if "angle" in free else (0.0,)):
                    c, val = locate(pair, mid if centre is None else centre, angle + da)
                    if best is None or val < best[0]:
                        best = (val, c, pair, angle + da)
        _, centre, scale, angle = best
    elif centre is None or search:
        centre, _ = locate(tuple(scale), mid if centre is None else centre, angle)
    centre, scale = np.array(centre, float), np.array(scale, float)
    if "blur" in free:
        blur = max(float(blur), 5e-9)                                   # 从 0 出发时导数是零，会停在那里

    z = level_rows(np.where(valid, z0, 0.0), valid, exclude=make(centre, scale, angle, width, shear) > 0.05)
    # 最小二乘：变量是相对起点的增量，单位取成"图的边上挪一个像素"左右；雅可比用固定步长的差分（模板是分段线性的，步长太小不行）
    reach = 0.5 * float(np.hypot(nx * pixel[0], ny * pixel[1]))
    px = float(np.sqrt(pixel[0] * pixel[1]))
    units = {"centre": (pixel[0], pixel[1]), "scale": (px / reach, px / reach), "stretch": (px / reach,), "angle": (np.rad2deg(px / reach),), "width": (px,),
             "shear": (px / reach,), "blur": (px / float(np.sqrt(scale[0] * scale[1])),)}
    # 界限：比例是绝对的范围（比 scale_range 各放宽 10%），不随起点变；其余的是相对起点的增量
    lo = {"centre": (-np.inf, -np.inf), "scale": tuple(np.minimum(np.log(0.9 * scale_range[0] / scale), -1e-3)), "stretch": (np.log(0.85),), "angle": (-10.0,),
          "width": (0.2 * width - width,), "shear": (-0.3,), "blur": (-blur,)}
    hi = {"centre": (np.inf, np.inf), "scale": tuple(np.maximum(np.log(1.1 * scale_range[1] / scale), 1e-3)), "stretch": (np.log(1.15),), "angle": (10.0,),
          "width": (3.0 * width - width,), "shear": (0.3,), "blur": (max(BLUR_MAX - blur, 1e-12),)}
    names = [n for n in ("centre", "scale", "stretch", "angle", "width", "shear", "blur") if n in free]
    index, n_var = {}, 0
    for n in names:
        index[n] = slice(n_var, n_var + len(units[n]))
        n_var += len(units[n])
    unit = np.concatenate([units[n] for n in names]) if names else np.zeros(0)

    def unpack(p):
        q = p * unit
        get = lambda n, default: q[index[n]] if n in index else default
        c = centre + get("centre", np.zeros(2))
        s = scale * np.exp(get("scale", np.zeros(2))) * np.exp(np.array([0.0, float(get("stretch", np.zeros(1))[0])]))
        return (c, s, angle + float(get("angle", np.zeros(1))[0]), width + float(get("width", np.zeros(1))[0]), shear + float(get("shear", np.zeros(1))[0]),
                max(blur + float(get("blur", np.zeros(1))[0]), 0.0))

    p = np.zeros(n_var)
    jac, noise0 = None, 1.0
    if n_var:
        bounds = (np.concatenate([lo[n] for n in names]) / unit, np.concatenate([hi[n] for n in names]) / unit)
    for step in ((0.3, 0.1, 0.03) if n_var else ()):                    # 三级：步长由粗到细；每级之前按当前的模板重新拉平（沟槽里的像素不参加）
        z = level_rows(np.where(valid, z0, 0.0), valid, exclude=make(*unpack(p)) > 0.05)
        r0 = _linear(z, make(*unpack(p)), valid, (xn, yn))[0][valid]
        noise0 = 1.4826 * float(np.median(np.abs(r0 - np.median(r0)))) or float(r0.std()) or 1.0

        def residual(p):                                                # 按噪声归一：以 m 为单位的残差太小，最小二乘会按梯度的绝对容差一步不走就停
            return _linear(z, make(*unpack(p)), valid, (xn, yn))[0][valid] / noise0

        def jacobian(p):                                                # 固定步长的中心差分
            cols = []
            for i in range(n_var):
                q1, q2 = p.copy(), p.copy()
                q1[i], q2[i] = min(p[i] + step, bounds[1][i]), max(p[i] - step, bounds[0][i])
                cols.append((residual(q1) - residual(q2)) / (q1[i] - q2[i]))
            return np.array(cols).T

        sol = least_squares(residual, p, jac=jacobian, bounds=bounds, loss="soft_l1", f_scale=3.0, x_scale=1.0, max_nfev=30)
        p, jac = sol.x, sol.jac
    at_bound = []
    if n_var:
        for name in names:
            if name not in ("centre", "blur") and np.any((p[index[name]] <= bounds[0][index[name]] + 1e-6) | (p[index[name]] >= bounds[1][index[name]] - 1e-6)):
                at_bound.append(name)
    c, s, a_deg, w, k, b = unpack(p)
    t = make(c, s, a_deg, w, k, b)
    r, amp, coef = _linear(z, t, valid, (xn, yn))
    plane_only = z[valid] - np.c_[np.ones(valid.sum()), xn[valid], yn[valid]] @ np.linalg.lstsq(np.c_[np.ones(valid.sum()), xn[valid], yn[valid]], z[valid], rcond=None)[0]
    rv = r[valid]
    total = float(np.sum(plane_only**2))
    noise = 1.4826 * float(np.median(np.abs(rv - np.median(rv))))
    sigma = {}
    if jac is not None:
        with np.errstate(all="ignore"):
            cov = np.linalg.pinv(jac.T @ jac) * (noise / noise0) ** 2
        std = np.sqrt(np.clip(np.diag(cov), 0, None)) * unit
        for n in names:
            v = std[index[n]]
            sigma[n] = (v * s if n == "scale" else v).tolist() if len(v) > 1 else float(v[0])
    return {"centre": [float(c[0]), float(c[1])], "scale": [float(s[0]), float(s[1])], "angle": float(a_deg), "width": float(w), "shear": float(k), "blur": float(b),
            "amplitude": amp, "r2": float(1.0 - np.sum(rv**2) / total) if total > 0 and np.ptp(z[valid]) > 0 else 0.0,     # 形貌是常数（通道没有数据）时记 0
            "residual_rms": float(np.sqrt(np.mean(rv**2))),
            "noise": noise, "sigma": sigma, "inside": bool(0 <= c[0] <= nx * pixel[0] and 0 <= c[1] <= ny * pixel[1]), "at_bound": at_bound}


# ---------------------------------------------------------------- 多幅图：位置、比例、诊断
def axis_coverage(shape, pixel, centre, angle, scale):
    """器件的轴线（v = 0）落在图里的那一段：返回 (u_min, u_max)，实际长度 (m)，相对窄桥中心。轴线不经过这幅图时返回 (0, 0)。"""
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    lo, hi = -np.inf, np.inf
    for origin, direction, size in ((centre[0], c * scale[0], shape[1] * pixel[0]), (centre[1], s * scale[1], shape[0] * pixel[1])):
        if abs(direction) < 1e-12:
            if not 0 <= origin <= size:
                return 0.0, 0.0
            continue
        a, b = sorted(((0 - origin) / direction, (size - origin) / direction))
        lo, hi = max(lo, a), min(hi, b)
    return (float(lo), float(hi)) if hi > lo else (0.0, 0.0)


def align(topo, pixel, design, angle, valid=None, scale=None, width=2.5e-7, min_taper=0.5e-6, r2_min=0.2, sub=4):
    """多幅形貌（N, ny, nx）→ 器件在各幅图里的位置、长度的比例、转角、沟槽的宽度、各幅图的变形和报警。

    做两遍。第一遍每幅图各自拟合全部参数（第 0 幅先搜索比例；其余的从第 0 幅的结果出发，位置用互相关在整幅图上重新找，
    所以位移可以很大）。比例、转角、宽度、抹开取各幅"好"图的中位数。第二遍把这几样固定，每幅图只拟合位置、剪切和慢轴方向的
    伸缩，位移用这一遍的位置。scale 给了（课题组的校准值）就不估，直接用。
    返回字典：
      centre_m      (N, 2) 各幅图里窄桥中心的名义坐标 (x, y)
      shifts_px     (N, 2) 各幅图里的图样相对第 0 幅的位移（行、列，名义像素）；可以交给 measured.prepare(shifts=)
      scale、scale_sigma、scale_sigma_with_tolerance   (sx, sy) 和它的不确定度（由各幅图之间的离散算出的中位数的误差，
                    与形式误差取大；后一个另按 FABRICATION_TOLERANCE 加上加工的公差）
      angle、width、amplitude   转角（度）、沟槽宽度 (m)、沟槽的高度差 (m，负的是凹)
      frames        每幅图的 r2、噪声、剪切和慢轴的伸缩（原值，以及换算成整幅图上的位移，m）、窄桥中心是否在图里、是否"好"
      usable        第 0 幅（位移和器件位置的参照）是"好"图（不是的话位置都不可信，apply 会拒绝）
      taper_m       各幅图共有的区域里，窄桥两端各有多长的展宽段（实际长度；负的表示窄桥的那一端不在共有区域里）
      flags         报警（中文的句子）；kinds 是同样的报警按种类记（哪几幅不清楚、哪几幅位移过半个窗口、展宽段不够、
                    两个方向的比例不同、一幅图之内的变形超过两个像素）；notes 说明
    """
    topo = np.asarray(topo, float)
    n, shape = len(topo), topo.shape[1:]
    valid = np.isfinite(topo) if valid is None else (np.asarray(valid, bool) & np.isfinite(topo))
    given = scale is not None
    free1 = ("centre", "angle", "width", "shear", "blur") if given else ("centre", "scale", "angle", "width", "shear", "blur")
    first = [fit_trench(topo[0], pixel, design, angle, valid[0], scale=scale, width=width, free=free1, sub=sub)]
    for k in range(1, n):
        first.append(fit_trench(topo[k], pixel, design, angle, valid[k], centre=first[0]["centre"], scale=first[0]["scale"], width=first[0]["width"],
                                free=free1, sub=sub))
    good = np.array([f["r2"] >= r2_min and f["inside"] and not f["at_bound"] for f in first])
    use = good if good.any() else np.ones(n, bool)
    med = lambda key: np.median(np.array([f[key] for f in first])[use], axis=0)
    s, a_deg, w, blur = (np.array(scale, float) if given else med("scale")), float(med("angle")), float(med("width")), float(med("blur"))
    second = [fit_trench(topo[k], pixel, design, a_deg, valid[k], centre=first[k]["centre"], scale=s, width=w, shear=first[k]["shear"], blur=blur,
                         free=("centre", "stretch", "shear"), sub=sub, search=False) for k in range(n)]
    for k, f in enumerate(second):                                      # 慢轴方向相对公共比例多出来的伸缩；第二遍停在界限上的也不算好
        f["stretch"] = f["scale"][1] / s[1] - 1.0
        good[k] &= not f["at_bound"]
    centre = np.array([f["centre"] for f in second])
    shifts = np.c_[(centre[:, 1] - centre[0, 1]) / pixel[1], (centre[:, 0] - centre[0, 0]) / pixel[0]]
    size = np.array([shape[1] * pixel[0], shape[0] * pixel[1]])
    flags, notes = [], []
    kinds = {"unclear": [int(k) for k in np.nonzero(~good)[0]], "half_window": [], "taper": False, "anisotropy": False, "deformation": False,
             "reference_unclear": bool(not good[0])}
    spread = lambda v: 1.4826 * np.median(np.abs(v - np.median(v, axis=0)), axis=0) if use.sum() >= 3 else np.zeros(np.shape(v)[1:])
    if given:
        s_sigma, notes = np.zeros(2), ["长度的比例是给定的，没有估"]
    else:
        formal = np.median(np.array([f["sigma"].get("scale", [0.0, 0.0]) for f in first])[use], axis=0)
        # 公共的比例是各幅图的中位数：它的误差是单幅的离散除以 √N（中位数再乘 1.25），与单幅的形式误差取大
        s_sigma = np.maximum(1.2533 * spread(np.array([f["scale"] for f in first])[use]) / np.sqrt(use.sum()), formal / np.sqrt(use.sum()))
    frames = []
    for k, (f1, f2) in enumerate(zip(first, second)):
        frames.append({"r2": f2["r2"], "noise_m": f2["noise"], "amplitude_m": f2["amplitude"], "good": bool(good[k]), "inside": f2["inside"],
                       "shear": float(f2["shear"]), "stretch": float(f2["stretch"]),
                       "shear_across_frame_m": float(f2["shear"] * size[1] / s[1]), "stretch_across_frame_m": float(f2["stretch"] * size[1] / s[1]),
                       "centre_sigma_px": [float(v / p) for v, p in zip(np.atleast_1d(f2["sigma"].get("centre", [0.0, 0.0])), pixel)]})
    if not good.all():
        flags.append(f"{int((~good).sum())} 幅图的形貌上沟槽不清楚、窄桥中心不在图里或者拟合停在了参数的界限上（第 {', '.join(str(k) for k in np.nonzero(~good)[0])} 幅）：这几幅的位置不可靠")
    if not good[0]:
        flags.append("参照的第 0 幅（温度最低的那幅）本身不清楚：各幅图的位移和器件的位置都是相对它算的，全部不可靠")
    amp = float(np.median([f["amplitude"] for f in second]))
    if amp > 0:
        notes.append("沟槽在这个通道里是凸的（拟合出的高度差为正）：多半是 Z 通道的正方向朝下，不影响定位")
    far = np.abs(shifts * np.array([pixel[1], pixel[0]])) > 0.5 * size[::-1]
    if far.any():
        kinds["half_window"] = [int(k) for k in np.nonzero(far.any(axis=1))[0]]
        flags.append(f"第 {', '.join(str(k) for k in np.nonzero(far.any(axis=1))[0])} 幅相对第 0 幅的位移超过了半个窗口")
    cover = np.array([axis_coverage(shape, pixel, centre[k], a_deg, second[k]["scale"]) for k in range(n)])   # 各幅图自己的比例（含慢轴的伸缩）
    half = design["bridge_length"] / 2
    taper = [float(-cover[:, 0].max() - half), float(cover[:, 1].min() - half)]
    if min(taper) < min_taper:
        kinds["taper"] = True
        flags.append(f"各幅图共有的区域里窄桥两端的展宽段只有 {taper[0] * 1e6:.2f} 和 {taper[1] * 1e6:.2f} μm（要 {min_taper * 1e6:.1f} μm 以上）："
                     "沿桥方向的位置定不准，不要直接反演")
    if not given and abs(s[0] / s[1] - 1.0) > 0.03:
        kinds["anisotropy"] = True
        flags.append(f"两个方向的比例相差 {100 * abs(s[0] / s[1] - 1):.0f}%（sx = {s[0]:.3f}，sy = {s[1]:.3f}）：现在的分析要求像素是正方形的，只能取两者的几何平均")
    deform = max(max(abs(f["shear_across_frame_m"]), abs(f["stretch_across_frame_m"])) for f in frames)
    if deform > 2.0 * float(np.sqrt(pixel[0] * pixel[1]) / np.sqrt(s[0] * s[1])):
        kinds["deformation"] = True
        flags.append(f"有的图在一幅之内的变形（剪切或慢轴的伸缩）到了 {deform * 1e9:.0f} nm，超过两个像素；这一版只报出来，不改正")
    tol = FABRICATION_TOLERANCE
    return {"centre_m": centre.tolist(), "shifts_px": shifts.tolist(), "scale": s.tolist(), "scale_sigma": np.asarray(s_sigma, float).tolist(),
            "scale_sigma_with_tolerance": (np.hypot(np.asarray(s_sigma, float), tol * s)).tolist(), "scale_given": given,
            "angle": a_deg, "width": w, "blur": blur, "amplitude": amp, "usable": bool(good.any() and good[0]), "frames": frames, "taper_m": taper, "flags": flags, "kinds": kinds, "notes": notes,
            "first_pass": [{k: f[k] for k in ("centre", "scale", "angle", "width", "shear", "r2", "at_bound")} for f in first]}


def apply(scan, result, isotropic=True):
    """把 align 的结果用到一个 measured.Scan 上：像素换成实际的大小，窄桥中心和转角写进 device，形貌通道拿掉
    （位移改由 shifts 给）。返回 (新的 Scan, shifts)，交给 measured.analyze(scan, shifts=shifts)。

    现在的分析要求像素是正方形的，所以两个方向的比例取几何平均（isotropic=True）；相差多少记在 meta 里。
    """
    if not result.get("usable", True):
        raise ValueError("参照的那幅图（第 0 幅）的形貌上认不出沟槽（或者拟合停在了参数的界限上）：器件的位置和长度的比例定不出来，不能据此分析。"
                         "请核对形貌的通道、器件尺寸（device.design）和转角，或者由课题组给校准系数和各幅图的位移")
    s = np.array(result["scale"], float)
    if not isotropic:
        raise NotImplementedError("两个方向用不同的比例要改取样的算子，这一版没有做")
    mean = float(np.sqrt(s[0] * s[1]))
    pixel = (scan.pixel[0] / mean, scan.pixel[1] / mean)
    c0 = result["centre_m"][0]
    device = {**scan.device, "centre": [c0[0] / mean, c0[1] / mean], "angle": float(result["angle"])}
    meta = {**scan.meta, "length_scale": [mean, mean], "alignment": {"scale": s.tolist(), "scale_used": mean, "anisotropy": float(s[0] / s[1] - 1.0), "width_m": result["width"],
                                       "flags": list(result["flags"])}}
    return dataclasses.replace(scan, pixel=pixel, topo=None, device=device, meta=meta), np.array(result["shifts_px"], float)


def align_scan(scan, scale=None, width=None, **options):
    """对一个 measured.Scan 做 align：形貌、名义像素、器件尺寸（device.design）、转角都从 scan 里取。返回 align 的结果。

    scan.device 里可以写 topography: {kind: trench, trench_width: 2.5e-7}；kind 不是 trench 时报错（凸起的薄膜用 M8 原来的定位）。
    setup.yaml 里给了 length_scale（两个数）时，load_scan 已经把像素换成了实际的大小，这里就不再估比例。
    """
    if scan.topo is None:
        raise ValueError("没有形貌通道，定不了器件的位置和长度的比例：请给形貌，或者由课题组给校准系数和各幅图的位移")
    if "design" not in scan.device:
        raise ValueError("沟槽的模板只支持领结形的器件尺寸（device.design）")
    kind = (scan.device.get("topography") or {}).get("kind", "trench")
    if kind != "trench":
        raise ValueError(f"device.topography.kind = {kind!r}：这里只做沟槽的形貌；凸起的薄膜用 measured.analyze 原来的定位")
    if scan.fast_axis != "x":
        raise ValueError("这一版只支持快轴沿数组的行（fast_axis: x；Daisy 的文件都是这样）")
    if scale is None and isinstance(scan.meta.get("length_scale"), (list, tuple)):
        scale = (1.0, 1.0)                                              # 已经按给定的系数换成了实际的像素
    width = float((scan.device.get("topography") or {}).get("trench_width", 2.5e-7)) if width is None else width
    return align(scan.topo, scan.pixel, scan.device["design"], float(scan.device["angle"]), valid=np.isfinite(scan.topo), scale=scale, width=width, **options)

"""M13：实验室条件的合成扫描（SYNTHETIC），用来检验导入和 labgeom 的对齐。M14 加了信号链（lab_scan 的 chain 参数：
锁相的低通、去程和回程、Y 分量、逐幅的增益、慢漂移、按经验加的负带；不给 chain 时与 M13 逐位相同）。

与 measured.demo_scan 的区别（那个函数不动）：
  - 形貌是"一片膜上两条沟槽"，不是凸起的领结；另有样品上固定的起伏、平面的倾斜、逐行的高度跳变；
  - 名义像素与实际像素不同（scale = 名义长度 / 实际长度，两个方向各一个）；
  - 窄桥可以沿任何方向（实验室的数据里快轴垂直于窄桥：angle 约 90°）；
  - 各幅图之间的漂移可以到半个窗口，独立或者累积；一幅图之内另有线性的漂移（剪切和慢轴的伸缩）；
  - 取样的位置相对生成数据的细网格是任意的（无噪声的图用线性插值取样、子像素平均，然后才加噪声）。
窗口比合成样本的计算域大的地方，信号当作零（实际器件在那里是隔着沟槽的、不通电的膜）。

全部参数是 ASSUMED 的取值，只为造出"像那么回事"的数据；每一项的取值范围记在 docs/assumptions.md 第 11 节。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.signal import lfilter

from . import daisy
from . import labgeom as lg
from . import measured as ms

FRAMES = (1, 4, 7, 10, 13, 16, 19)                     # 默认取 20 个温度里的这 7 个（论文 Fig. 2(a) 是 7 幅）


def design_of(cfg, error=0.0):
    """分析时用的设计尺寸。error：器件的实际尺寸相对设计偏了多少（实际 = 设计 × (1 + error)）；合成样本的尺寸是"实际"的，
    所以交给分析的设计尺寸是它除以 (1 + error)。斜率不变。"""
    return {"bridge_length": cfg.bridge_length / (1 + error), "bridge_width": cfg.bridge_width / (1 + error), "taper_slope": cfg.taper_slope}


def _sample(field, U, V, h, origin, sub):
    """在器件坐标 (U, V)（子像素）上对细网格的 field 取样（线性插值，域外是 0），再按 sub × sub 平均成像素。"""
    out = map_coordinates(field, [(V + origin[1]) / h - 0.5, (U + origin[0]) / h - 0.5], order=1, mode="constant", cval=0.0)
    return out.reshape(out.shape[0] // sub, sub, out.shape[1] // sub, sub).mean(axis=(1, 3))


# ---------------------------------------------------------------- M14：信号链
# 全部是 ASSUMED 的写法（docs/assumptions.md 第 12 节）。时间以"每像素的时间"为单位，所以 tau 就是信号被拖开多少个名义像素。
CHAIN = {
    "tau": 0.0,            # 锁相低通的时间常数 / 每像素的时间；0 是不滤波
    "order": 1,            # 低通的阶数（几个相同的一阶环节串起来）
    "slow": "line",        # 慢轴怎么取样："line" 每个像素只取中间的一条线；"mean" 像 M13 那样在像素里平均
    "retrace": True,       # 给不给回程
    "phase": None,         # None：只有 X。给一个角度（度）：信号在 X、Y 两个分量里是 S·cosθ、S·sinθ，各有各的噪声
    "phase_spread": 0.0,   # 各幅图的相位角相对 phase 的偏差的标准差（度）
    "gain_sd": 0.0,        # 逐幅的增益 exp(gain_sd·z)
    "line_offset": 0.0,    # 每条线（去程、回程各算一条）一个随机的偏移，标准差 / σ
    "baseline": 0.0,       # 慢漂移：沿时间的随机游走，一幅图走完时的标准差 / σ
    "band": 0.0,           # 负带的深度（相对窄桥轴线上同一位置、同一幅图的信号）；只在 +v 一侧；按经验加，不作物理解释。
                           # 窄桥竖着放（angle = 90）时 +v 是图上的 −x 一侧，与 Scan_414（负的在 +x 一侧）左右相反
    "band_offset": 0.35e-6, "band_width": 0.12e-6,   # 负带中心离窄桥轴线多远、高斯的标准差（实际长度）
}


def lockin_response(tau, order=1, sub=3):
    """信号链对白噪声和对信号的作用（按 lab_scan 里的离散写法算）。返回 {"noise_gain": 每像素的标准差 / 子样本白噪声的标准差,
    "lag1": 相邻像素的噪声的相关系数, "delay_px": 信号的平均延迟（像素）}。tau = 0 时是纯的像素内平均。"""
    n_h = int(sub * max(2.0, 14.0 * tau * order)) + 2 * sub
    h = np.zeros(n_h)
    h[0] = 1.0
    if tau > 0:
        a = float(np.exp(-1.0 / (tau * sub)))
        for _ in range(int(order)):
            h = lfilter([1.0 - a], [1.0, -a], h)
        h = 0.5 * (h + np.r_[0.0, h[:-1]])                             # 输出取每个子区间起点和终点的平均（见 _lockin）
    c = np.cumsum(h)                                                   # c[m] = Σ_{i≤m} h[i]
    w = np.zeros(n_h + sub)                                            # 第 0 个像素（子样本 0…sub−1 的输出的平均）对输入子样本 j 的权重，j = sub−1 … −n_h
    for j in range(sub - 1, -n_h - 1, -1):                             # 权重 = (1/sub)·Σ_{m=max(j,0)}^{sub−1} h[m − j]
        lo, hi = max(j, 0) - j, sub - 1 - j
        w[sub - 1 - j] = (c[min(hi, n_h - 1)] - (c[lo - 1] if lo > 0 else 0.0)) / sub
    var, cov = float(w @ w), float(w[:-sub] @ w[sub:])
    delay = float(np.arange(n_h) @ h) / max(float(h.sum()), 1e-300) / sub if tau > 0 else 0.0
    return {"noise_gain": float(np.sqrt(var)), "lag1": float(cov / var), "delay_px": float(delay)}


def tau_for_lag1(lag1, order=1, sub=3):
    """相邻像素的噪声相关系数是 lag1 时的时间常数（每像素的时间为单位）；二分法。"""
    lo, hi = 0.0, 20.0
    if not lockin_response(lo, order, sub)["lag1"] < lag1 < lockin_response(hi, order, sub)["lag1"]:
        raise ValueError("这个相关系数在 tau = 0–20 的范围里达不到")
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if lockin_response(mid, order, sub)["lag1"] < lag1 else (lo, mid)
    return 0.5 * (lo + hi)


def _lockin(x, tau, order, sub, lead=None):
    """x：(ny, 2, nx·sub)，每条线的去程和回程按时间的先后排（回程那一条已经倒过来）。整幅图当成一条连续的时间序列通过低通，
    再在每个像素里平均。返回 (去程, 回程)，都是 (ny, nx)，按空间的顺序。
    离散的写法：输入在每个子区间里当作常数，一阶低通按这个假设精确地递推（给出各子区间终点的输出），
    再取每个子区间起点和终点的平均，当作这个子区间里的输出。信号的平均延迟是 lockin_response(...)["delay_px"]：
    一阶、tau 不太小时与 tau 相差千分之几（tau = 0.825 时 0.836）；tau 小或者阶数高时比 tau·order 短（离散得粗）。
    lead：接在最前面的一段输入（噪声用：让滤波器在第一个像素之前到稳态，不然每幅图的头一个像素噪声偏大），输出里不带它。"""
    ny, _, n = x.shape
    y = x.reshape(-1)
    if tau > 0:
        a = float(np.exp(-1.0 / (tau * sub)))
        k = 0 if lead is None else int(lead.size)
        if k:
            y = np.r_[lead, y]
        for _ in range(int(order)):
            y = lfilter([1.0 - a], [1.0, -a], y, zi=[a * y[0]])[0]              # 起始状态取成第一个值的稳态
        y = 0.5 * (y + np.r_[y[:1], y[:-1]])[k:]
    y = y.reshape(ny, 2, n // sub, sub).mean(axis=3)
    return y[:, 0], y[:, 1, ::-1]


def _chain(clean, axis, sigma, opt, rs, sub):
    """一幅图过信号链。clean：(ny, nx·sub) 的无噪声信号（子像素沿快轴，慢轴已经取好）；axis：同样形状，窄桥轴线上同一位置的信号
    和各子像素到轴线的距离 (S_axis, V)，造负带用。返回 ({通道名: 数组}, {增益, 相位})。随机数按固定的顺序抽，与选了什么无关。"""
    ny, n = clean.shape
    z_gain, z_phase = rs.standard_normal(), rs.standard_normal()
    white = rs.standard_normal((2, ny, 2, n))                          # X、Y 两个分量；去程、回程
    z_line, z_walk = rs.standard_normal((2, ny, 2)), rs.standard_normal((2, ny, 2))
    lead = rs.standard_normal((2, 64 * sub))                           # 每幅图开头之前的 64 个像素的噪声（只为让滤波器到稳态）
    gain = float(np.exp(opt["gain_sd"] * z_gain))
    theta = None if opt["phase"] is None else float(opt["phase"] + opt["phase_spread"] * z_phase)
    s = clean
    if opt["band"]:
        s_axis, v = axis
        s = s - opt["band"] * s_axis * np.exp(-0.5 * ((v - opt["band_offset"]) / opt["band_width"]) ** 2)
    s = gain * s
    resp = lockin_response(opt["tau"], opt["order"], sub)
    out = {}
    for c, name in enumerate(("x", "y")):
        if name == "y" and theta is None:
            continue
        part = s if theta is None else s * (np.cos(np.deg2rad(theta)) if name == "x" else np.sin(np.deg2rad(theta)))
        fwd, bwd = _lockin(np.stack([part, part[:, ::-1]], axis=1), opt["tau"], opt["order"], sub)
        nf, nb = _lockin(white[c].copy(), opt["tau"], opt["order"], sub, lead=lead[c])
        walk = np.cumsum(z_walk[c].reshape(-1)).reshape(ny, 2) / np.sqrt(2.0 * ny)
        extra = sigma * (opt["line_offset"] * z_line[c] + opt["baseline"] * walk)                   # (ny, 2)：每条线一个数
        out[name + "_fwd"] = fwd + sigma * nf / resp["noise_gain"] + extra[:, :1]
        out[name + "_bwd"] = bwd + sigma * nb / resp["noise_gain"] + extra[:, 1:]
    return out, {"gain": gain, "phase_deg": theta}


def lab_scan(sample, cfg, pixel=50e-9, window=(4e-6, 6e-6), scale=(1.5, 1.5), angle=90.0, frames=FRAMES, snr=30.0, seed=0,
             topography="trench", trench_width=2.5e-7, trench_depth=60e-9, tip_blur=20e-9, roughness=1.0e-9, tilt=3e-9, row_jump=1.0e-9, height_noise=0.5e-9,
             drift="independent", drift_size=1.0e-6, shear_size=300e-9, stretch_size=300e-9, offset_size=0.3e-6, design_error=0.0, corner=50e-9, sub=3,
             chain=None):
    """把一个合成样本做成实验室条件的扫描。返回字典 {"setup", "arrays", "truth"}（没有写文件；写文件用 write_folder、write_daisy）。

    sample：synth.make_sample 的结果，或者 {"stack": (N_T, ny, nx), "tc": (ny, nx)}，在 cfg 的细网格上（窄桥沿 x）。
    pixel、window：名义的像素大小和窗口 (宽 x, 高 y)，m。scale：名义长度 / 实际长度 (sx, sy)。angle：窄桥的轴线相对 x 轴的角度（度）。
    topography："trench"（膜上的沟槽）、"film"（M8 那样凸起的领结，对照用）或 None（不给形貌）。
    drift："independent"（各幅图独立，每个方向在 ±drift_size 里均匀取）、"walk"（随机游走，每步的标准差是 drift_size / 2，
    限制在 ±半个窗口以内）或 None。第 0 幅的位置在窗口中心附近 ±offset_size。长度都是名义的。
    shear_size、stretch_size：一幅图之内沿 x 的漂移（实际长度）和慢轴方向的伸缩（名义长度），换算成整幅图上的位移，各自在 ± 这个数里均匀取。
    tilt：每幅图一个平面，两个方向各在半个窗口上到 ±tilt（角上到 ±2·tilt）。roughness：样品上固定的起伏的标准差（高斯滤波 σ = 2 个细格）。
    design_error：见 design_of。快轴沿 x（数组的行），与 Daisy 的文件一致。
    corner：沟槽形貌的轮廓拐角被抹圆多少（高斯的标准差，实际长度）。生成时的沟槽是"抹圆以后的轮廓外侧、距离不超过沟槽宽度的一圈"
    （用距离变换算），与 labgeom 拟合用的模板（尖角、沿法向量距离的公式）不是同一种写法。

    随机数分两路：几何（第 0 幅的位置、漂移、剪切、伸缩、倾斜）一路，噪声（信号和形貌的噪声、逐行跳变、样品的起伏）一路；
    几何那一路不管选了什么都按固定的顺序抽，所以同一个 seed 下换像素、窗口、漂移的大小时，各幅图漂到哪里是成比例的同一组数。

    chain（M14）：None 时信号就是取样以后加白噪声（M13 的做法，逐位不变）。给一个字典（键见 CHAIN，没给的用那里的值）时信号走
    信号链：沿快轴按子像素取样，乘增益、加负带，分到 X、Y，各自加白噪声，按时间的先后（每条线先去程后回程）通过低通，
    像素内平均，再加每条线的偏移和慢漂移。snr 仍然是无噪声图叠的最大值 / 每个名义像素上噪声的标准差（滤波以后的）。
    这时 arrays 里信号的文件是 X 的去程，另有回程（setup 里的 retrace）和 Y 的两幅（setup 里的 quadrature、quadrature_retrace）。
    信号链的随机数是第三路，形貌和几何与不给 chain 时相同。
    """
    rg, rng = np.random.default_rng([int(seed), 1]), np.random.default_rng([int(seed), 2])
    opt = None
    if chain is not None:
        unknown = set(chain) - set(CHAIN)
        if unknown:
            raise ValueError(f"chain 里不认识的键：{sorted(unknown)}")
        opt = {**CHAIN, **chain}
        if opt["slow"] not in ("line", "mean"):
            raise ValueError("chain['slow'] 应当是 line 或 mean")
        rs, chain_frames = np.random.default_rng([int(seed), 3]), []
    g = cfg.geometry()
    h = cfg.h
    origin = (float(g.x.mean()), float(g.y.mean()))                    # 窄桥中心在细网格里的位置
    nx, ny = int(round(window[0] / pixel)), int(round(window[1] / pixel))
    size = np.array([nx * pixel, ny * pixel])
    design_true = design_of(cfg)
    stack = np.asarray(sample["stack"], float)
    sigma = float(np.abs(stack).max()) / snr
    # 样品上固定的起伏：实际坐标里的一张大图（相关长度约 50 nm），各幅图在它上面取样
    reach = float(np.hypot(*(size / np.array(scale)))) + 2e-6
    n_r = int(np.ceil(2 * reach / h))
    rough = gaussian_filter(rng.standard_normal((n_r, n_r)), 2.0)
    rough *= roughness / max(rough.std(), 1e-30)
    if drift not in ("independent", "walk", None):
        raise ValueError("drift 应当是 independent、walk 或 None")
    c0 = size / 2 + offset_size * rg.uniform(-1, 1, 2)
    centres, shears, stretches, arrays, images = [], [], [], {}, []
    walk = np.zeros(2)
    for n, k in enumerate(frames):
        u_drift, g_drift, u_shear, u_stretch, u_tilt = rg.uniform(-1, 1, 2), rg.standard_normal(2), rg.uniform(-1, 1), rg.uniform(-1, 1), rg.uniform(-1, 1, 2)
        if drift == "independent":
            d = drift_size * u_drift if n else np.zeros(2)
        elif drift == "walk":
            walk = np.clip(walk + (drift_size / 2 * g_drift if n else 0.0), -size / 2, size / 2)
            d = walk.copy()
        else:
            d = np.zeros(2)
        centre = c0 + d
        shear = float(shear_size * u_shear) / (size[1] / scale[1])                                   # 沿慢轴每走单位实际长度，x 漂多少（实际长度）
        stretch = float(stretch_size * u_stretch) / size[1]                                          # 慢轴方向的比例多出多少（名义长度上的位移 / 窗口高度）
        s_k = (scale[0], scale[1] * (1 + stretch))
        U, V = lg.sample_coordinates((ny, nx), (pixel, pixel), centre, angle, s_k, shear, sub)
        T = float(cfg.temperatures[k])
        white = sigma * rng.standard_normal((ny, nx))                    # 给了 chain 也照样抽，形貌的随机数才不变
        name = f"signal_{n:02d}_{T:.2f}K.npy"
        item = {"temperature": float(ms.raw_temperature(T)), "file": name}
        if opt is None:
            arrays[name] = _sample(stack[k], U, V, h, origin, sub) + white
        else:
            fine = map_coordinates(stack[k], [(V + origin[1]) / h - 0.5, (U + origin[0]) / h - 0.5], order=1, mode="constant", cval=0.0)
            on_axis = map_coordinates(stack[k], [(0 * V + origin[1]) / h - 0.5, (U + origin[0]) / h - 0.5], order=1, mode="constant", cval=0.0)
            rows = (lambda a: a[sub // 2::sub]) if opt["slow"] == "line" else (lambda a: a.reshape(ny, sub, -1).mean(axis=1))
            chans, info = _chain(rows(fine), (rows(on_axis), rows(V)), sigma, opt, rs, sub)
            chain_frames.append(info)
            arrays[name] = chans["x_fwd"]
            for key, tag in (("x_bwd", "retrace"), ("y_fwd", "quadrature"), ("y_bwd", "quadrature_retrace")):
                if key in chans and (opt["retrace"] or not key.endswith("bwd")):
                    item[tag] = f"{tag}_{n:02d}_{T:.2f}K.npy"
                    arrays[item[tag]] = chans[key]
        if topography:
            blur = tip_blur * float(np.sqrt(scale[0] * scale[1])) / pixel * sub                 # 针尖的抹开，换成子像素
            if topography == "trench":
                inside = (np.abs(V) < lg.outline_half_width(U, design_true)).astype(float)
                step = (pixel / (sub * s_k[1]), pixel / (sub * s_k[0]))                              # 子像素在实际长度上的间距（行, 列）
                rounded = gaussian_filter(inside, [corner / step[0], corner / step[1]], mode="nearest") > 0.5 if corner else inside > 0.5
                dist = distance_transform_edt(~rounded, sampling=step)                              # 到（抹圆以后的）轮廓的距离，轮廓内是 0
                z = -trench_depth * ((dist > 0) & (dist < trench_width)).astype(float)
            elif topography == "film":
                z = 50e-9 * (np.abs(V) < lg.outline_half_width(U, design_true)).astype(float)
            else:
                raise ValueError("topography 应当是 trench、film 或 None")
            z = gaussian_filter(z, blur, mode="nearest").reshape(ny, sub, nx, sub).mean(axis=(1, 3))
            z = z + map_coordinates(rough, [(V[sub // 2::sub, sub // 2::sub] + reach) / h, (U[sub // 2::sub, sub // 2::sub] + reach) / h], order=1, mode="nearest")
            xn, yn = np.meshgrid(np.linspace(-1, 1, nx), np.linspace(-1, 1, ny))
            z = z + tilt * (u_tilt[0] * xn + u_tilt[1] * yn) + row_jump * rng.standard_normal((ny, 1)) + height_noise * rng.standard_normal((ny, nx))
            arrays[f"topography_{n:02d}_{T:.2f}K.npy"] = z
            item["topography"] = f"topography_{n:02d}_{T:.2f}K.npy"
        images.append(item)
        centres.append(centre.tolist())
        shears.append(shear)
        stretches.append(stretch)
    centres = np.array(centres)
    setup = {"label": "SYNTHETIC", "source": "generated by boson.inverse.labsim.lab_scan from the WP1 forward model; not measured",
             "pixel": [float(pixel), float(pixel)], "fast_axis": "x", "unit": "nA", "temperature": {"calibrated": False}, "images": images,
             "device": {"design": {k: float(v) for k, v in design_of(cfg, design_error).items()}, "centre": "auto", "angle": float(round(angle / 90.0) * 90.0),
                        "topography": {"kind": topography, "trench_width": 2.5e-7} if topography else None},
             "tip_radius": float(cfg.tip_radius), "bias_current": float(cfg.bias_current),
             "notes": "SYNTHETIC lab-condition scan: nominal pixels differ from actual ones, trench topography, large drift, in-frame drift"}
    truth = {"centre_m": centres.tolist(), "shifts_px": (np.c_[centres[:, 1] - centres[0, 1], centres[:, 0] - centres[0, 0]] / pixel).tolist(),
             "scale": [float(scale[0]), float(scale[1])], "angle": float(angle), "trench_width": float(trench_width), "shear": shears, "stretch": stretches,
             "design_error": float(design_error), "frames": [int(k) for k in frames], "temperatures_K": [float(cfg.temperatures[k]) for k in frames],
             "sigma": sigma, "pixel": float(pixel), "window": [float(size[0]), float(size[1])], "origin_fine_m": list(origin), "h_fine": float(h),
             "sub": int(sub), "seed": int(seed), "drift": drift}
    if opt is not None:
        truth["chain"] = {**opt, **lockin_response(opt["tau"], opt["order"], sub), "gain": [f["gain"] for f in chain_frames],
                          "phase_deg": [f["phase_deg"] for f in chain_frames]}
        setup["notes"] += "; signal chain (lock-in low-pass, retrace, phase, gain): see truth['chain']"
    return {"setup": setup, "arrays": arrays, "truth": truth}


def truth_on_grid(field, cfg, res, fill=np.nan):
    """细网格上的真值（Tc 图、缺陷影响区之类，窄桥沿 x）取到分析结果的模型网格上：每个模型格点按它的器件坐标取最近的细格点。
    细网格以外、或者 field 在那里不是有限数的地方填 fill。模型网格可以是任何间距（M8 的 demo_truth 要求整数倍）。
    分析时整体转置过的数据（窄桥接近竖直），结果里的 V 与生成数据时的 V 反号，这里换回来。"""
    U, V = np.asarray(res["grid"]["U"], float), np.asarray(res["grid"]["V"], float)
    if res["prepared"].transposed:
        V = -V
    g = cfg.geometry()
    j = np.round((V + float(g.y.mean())) / cfg.h - 0.5).astype(int)
    i = np.round((U + float(g.x.mean())) / cfg.h - 0.5).astype(int)
    field = np.asarray(field)
    ok = (j >= 0) & (j < field.shape[0]) & (i >= 0) & (i < field.shape[1])
    out = np.full(U.shape, fill, dtype=float if field.dtype != bool else bool)
    out[ok] = field[j[ok], i[ok]]
    return out


def write_folder(folder, sim):
    """写成 measured.load_scan 能读的数据文件夹（setup.yaml 加 .npy）。真值不写进去。"""
    ms.save_scan(folder, sim["setup"], sim["arrays"])


def write_daisy(root, sim, signal="PC2X", topography="Z", first_number=500, sample_time=0.02):
    """写成实验室那样的文件夹：每幅图一个子文件夹（名字里是温度计的原始读数），里面是参数快照和各通道的 .asc。
    返回 [(子文件夹名, 扫描的名字)]。表头的格式照 Scan_414；内容全是合成的。"""
    root = Path(root)
    setup, truth = sim["setup"], sim["truth"]
    nx_ny = next(iter(sim["arrays"].values())).shape[::-1]
    pixel = truth["pixel"]
    out = []
    for n, item in enumerate(setup["images"]):
        sub = root / f"{n + 1:02d}_c{item['temperature']:.3f}K_{pixel * 1e9:.0f}nm_50uW"
        sub.mkdir(parents=True, exist_ok=True)
        stem = f"Scan_{first_number + n}"
        common = dict(x_length=truth["window"][0], y_length=truth["window"][1], x_offset=1.0e-5, y_offset=1.0e-5, scanspeed=pixel / sample_time * 1e9,
                      date=f"2000-01-01T00:{n:02d}:00")
        daisy.write_asc(sub / f"{stem}-{signal}-fwd.asc", sim["arrays"][item["file"]], signal, "fwd", z_unit="V", **common)
        if item.get("topography"):
            daisy.write_asc(sub / f"{stem}-{topography}-fwd.asc", sim["arrays"][item["topography"]], topography, "fwd", z_unit="m", **common)
        daisy.write_parameters(sub / f"{stem}-Parameters.txt", {
            "Date": common["date"], "Written to": f"C:\\synthetic\\run\\{sub.name}\\{stem}-Parameters.txt", "Daisy Version": "synthetic", "Use Sensor Position": "off",
            "Scan Lines": f"{nx_ny[1]}", "Scan Columns": f"{nx_ny[0]}", "Pixel Size": f"{pixel * 1e9:.6g} nm",
            "Scan Range X": f"{truth['window'][0] * 1e9:.6g} nm", "Scan Range Y": f"{truth['window'][1] * 1e9:.6g} nm",
            "Scan Offset X": "1e+04 nm", "Scan Offset Y": "1e+04 nm", "Scan Rotation": "0 deg", "Sample Time": f"{sample_time * 1e6:.6g} us",
            "Scan Speed": f"{pixel / sample_time * 1e9:.6g} nm/s", "Excitation Frequency": "49.5 kHz", "Piezo Temperature": "20 K"})
        out.append((sub.name, stem))
    return out

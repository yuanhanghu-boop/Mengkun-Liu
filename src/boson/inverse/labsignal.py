"""M14：信号在交给反演之前的处理（相位、去程和回程），以及由估出的噪声现算报警界限。

都是显式调用的工具，measured.analyze 的默认行为不靠它们。数据不在这里平移、不插值（D77）：
相位只是把 X、Y 两个分量线性地组合；去程和回程的错位只估出来，交给模型（analyze 的 shifts）或者只报告。

  phases(X, Y)            各幅图的相位角、共用的角、离散、转完以后另一个分量剩多少、报警
  rotate(X, Y, angle)     (同相分量, 正交分量)
  retrace_delay(fwd, bwd) 由去程和回程的互谱估信号被拖开多少个像素（一阶低通下就是时间常数 / 每像素的时间）
  combine(scan, ...)      按估出的错位决定去程和回程怎么用，返回新的 Scan 和要加到 shifts 上的位移
  null_limits(res, ...)   按估出的噪声模型重新生成数据，量几个诊断量在"模型没错"时的分布
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import yaml

from . import measured as ms
from . import selfcal as sc

PHASE_LIMIT_DEG = 5.0          # 某幅图的相位角与共用的角相差超过它（并且超过 4 倍自己的误差）就报警；ASSUMED，M14 的验收里检验
PHASE_MIN_SNR = 4.0            # 一幅图的角度的误差超过 PHASE_LIMIT_DEG / 这个数时不拿它来判断（信号太弱）
HALF_PIXEL = 0.5               # 去程和回程的错位（合并以后的像素）不到它时照原来的做法取平均


# ---------------------------------------------------------------- 相位
def _moments(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    return float(np.sum(x[ok] ** 2)), float(np.sum(y[ok] ** 2)), float(np.sum(x[ok] * y[ok])), int(ok.sum())


def _axis(sxx, syy, sxy):
    """二阶矩（不减平均）的主方向，(−90°, 90°]；两个本征值。"""
    theta = 0.5 * np.arctan2(2.0 * sxy, sxx - syy)
    root = np.hypot(sxx - syy, 2.0 * sxy)
    return float(theta), 0.5 * (sxx + syy + root), 0.5 * (sxx + syy - root)


def phases(X, Y, limit_deg=PHASE_LIMIT_DEG, fast_axis=1):
    """X、Y：(N, ny, nx)，锁相的两个分量（同一个方向的扫描）。fast_axis：1 是快轴沿数组的行，0 是沿列。返回字典：

    per_frame_deg     各幅图自己的相位角：每条扫描线各自减去平均以后，(X, Y) 散点的主方向。X、Y 的噪声一样大、互不相关时，
                      噪声不使主方向偏；每条线上各自加的偏移和慢漂移在减平均时去掉了
    per_frame_sd_deg  它的误差的估计：σ / sqrt(信号的平方和)，σ² 取较小的本征值 / 像素数（含转完以后剩下的正交分量，所以偏保守）；
                      噪声沿快轴相关时再乘 sqrt((1 + φ)/(1 − φ))，φ 是这幅图的正交分量沿快轴相邻像素的相关系数
    common_deg        把各幅图的二阶矩加起来以后的主方向；180° 的任意性按"信号是正的峰"定：每条线减去平均以后，
                      同相分量的三次方的总和取正（不用总和本身：总和由整幅图的直流偏移和慢漂移决定，与信号无关）
    spread_deg        各幅图的角度相对共用的角的方均根（只算信号够强的图）
    quadrature_over_inphase  用共用的角转完以后，正交分量的方均根 / 同相分量的方均根（整叠图）；纯噪声时是 噪声 / 信号
    quadrature_excess 正交分量在信号强的像素（|同相| 最大的 10%）上的方均根 / 在信号弱的一半像素上的方均根；相位对的时候接近 1
    flags             报警的文字

    主方向只定到 180°：信号整体是负的图会被转成正的。逐幅的角度都归到离共用的角最近的那一支上。
    一条线之内的漂移没有去掉；信号沿快轴完全不变的图定不出角度。
    """
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    if X.shape != Y.shape or X.ndim != 3:
        raise ValueError(f"X、Y 应当是形状相同的 (N, ny, nx)；给的是 {X.shape} 和 {Y.shape}")
    ax = 2 if fast_axis == 1 else 1
    with np.errstate(invalid="ignore"):
        Xc, Yc = X - np.nanmean(X, axis=ax, keepdims=True), Y - np.nanmean(Y, axis=ax, keepdims=True)
    mom = np.array([_moments(x, y) for x, y in zip(Xc, Yc)])
    theta_c, _, _ = _axis(*mom[:, :3].sum(axis=0))
    i_c, _ = rotate(Xc, Yc, np.rad2deg(theta_c))
    if np.nansum(i_c**3) < 0:
        theta_c += np.pi if theta_c <= 0 else -np.pi
    per, sd = [], []
    for (sxx, syy, sxy, n), xc, yc in zip(mom, Xc, Yc):
        th, big, small = _axis(sxx, syy, sxy)
        d = (th - theta_c + np.pi / 2) % np.pi - np.pi / 2             # 归到离共用的角最近的一支
        per.append(np.rad2deg(theta_c + d))
        signal2 = max(big - small, 0.0)
        q = -xc * np.sin(th) + yc * np.cos(th)                        # 按这幅图自己的角转完以后的正交分量：只剩噪声
        q = q if fast_axis == 1 else q.T
        pair = np.isfinite(q[:, 1:]) & np.isfinite(q[:, :-1])
        phi = float(np.clip(np.sum((q[:, 1:] * q[:, :-1])[pair]) / max(np.nansum(q**2), 1e-300), 0.0, 0.95))
        sd.append(np.rad2deg(np.sqrt(small / n / signal2 * (1 + phi) / (1 - phi))) if signal2 > 0 else np.inf)
    per, sd = np.array(per), np.array(sd)
    common = float(np.rad2deg(theta_c))
    strong = sd < limit_deg / PHASE_MIN_SNR
    dev = per - common
    I, Q = rotate(Xc, Yc, common)
    ok = np.isfinite(I) & np.isfinite(Q)
    order = np.sort(np.abs(I[ok]))
    hi, lo = np.abs(I) >= order[int(0.9 * (len(order) - 1))], np.abs(I) <= order[len(order) // 2]
    rms = lambda a: float(np.sqrt(np.mean(a**2))) if a.size else np.nan
    out = {"per_frame_deg": per.tolist(), "per_frame_sd_deg": sd.tolist(), "common_deg": common, "frames_used": strong.tolist(),
           "spread_deg": float(np.sqrt(np.mean(dev[strong] ** 2))) if strong.any() else None,
           "quadrature_over_inphase": rms(Q[ok]) / max(rms(I[ok]), 1e-300), "quadrature_excess": rms(Q[ok & hi]) / max(rms(Q[ok & lo]), 1e-300),
           "limit_deg": float(limit_deg), "flags": []}
    bad = strong & (np.abs(dev) > np.maximum(limit_deg, 4.0 * sd))
    if bad.any():
        out["flags"].append("各幅图的相位角不一致：第 " + "、".join(str(k) for k in np.nonzero(bad)[0]) + f" 幅与共用的角相差 "
                            + "、".join(f"{d:+.1f}°" for d in dev[bad]) + f"（界限 {limit_deg:g}°）。可以改用逐幅的角度（显式的选项），或者先问清楚采集时相位有没有动过")
    if not strong.any():
        out["flags"].append("没有一幅图的信号强到能定出相位角")
    return out


def rotate(X, Y, angle_deg):
    """按相位角把 (X, Y) 转成 (同相分量, 正交分量)。angle_deg 可以是一个数，也可以每幅图一个。"""
    a = np.deg2rad(np.asarray(angle_deg, float))
    a = a.reshape(-1, 1, 1) if a.ndim else a
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    return X * np.cos(a) + Y * np.sin(a), -X * np.sin(a) + Y * np.cos(a)


def load_quadrature(folder, scan: ms.Scan):
    """读数据文件夹里的 Y 分量（setup.yaml 的 images 里的 quadrature、quadrature_retrace；导入脚本和 labsim 都这样写）。
    返回 (Y 去程, Y 回程或 None)，顺序与 scan.stack 相同（load_scan 按温度排过序）。靠"X 的数组逐位相同"来对上各幅图，
    对不上（比如同一温度的几幅图被合并过）就报错。"""
    folder = Path(folder)
    cfg = yaml.safe_load((folder / "setup.yaml").read_text(encoding="utf-8"))
    scale, items = float(cfg.get("scale", 1.0)), cfg["images"]
    if not all(it.get("quadrature") for it in items):
        raise ValueError("setup.yaml 的 images 里不是每幅图都有 quadrature：没有 Y 分量就不做相位的处理，X 照原样用")
    read = lambda it, key: ms.read_array(folder / it[key], it.get("variable")).astype(float) * scale
    X = [read(it, "file") for it in items]
    order = []
    for k in range(len(scan.temps)):
        hit = [i for i, x in enumerate(X) if x.shape == scan.stack[k].shape and np.array_equal(x, scan.stack[k], equal_nan=True)]
        if len(hit) != 1:
            raise ValueError(f"第 {k} 幅图（{scan.temps[k]:.3f} K）在 setup.yaml 里对不上唯一的一幅：同一温度的图被合并过，或者数组被改过")
        order.append(hit[0])
    Y = np.array([read(items[i], "quadrature") for i in order])
    back = np.array([read(items[i], "quadrature_retrace") for i in order]) if all(it.get("quadrature_retrace") for it in items) else None
    return Y, back


def apply_phase(scan: ms.Scan, Y, Y_retrace=None, per_frame=False):
    """把 X（scan.stack、scan.retrace）和 Y 按估出的相位角转成同相分量。返回 (新的 Scan, phases 的结果)。
    角度由去程估；per_frame=True 时每幅图用自己的角（显式的选项；信号太弱、定不出角的图用共用的角）。不取模，负值照原样留着。"""
    info = phases(np.where(scan.valid, scan.stack, np.nan), Y, fast_axis=0 if scan.fast_axis == "y" else 1)
    angle = info["common_deg"]
    if per_frame:
        angle = np.where(info["frames_used"], info["per_frame_deg"], info["common_deg"])
    info["applied_deg"] = np.asarray(angle, float).tolist()
    stack = rotate(scan.stack, Y, angle)[0]
    retrace = scan.retrace
    if retrace is not None:
        if Y_retrace is None:
            raise ValueError("X 有回程而 Y 没有：回程转不了，请两个都给，或者导入时不要回程")
        retrace = rotate(retrace, Y_retrace, angle)[0]
    meta = {**scan.meta, "phase": {k: info[k] for k in ("common_deg", "spread_deg", "applied_deg", "quadrature_over_inphase", "quadrature_excess", "flags")}}
    return dataclasses.replace(scan, stack=stack, valid=scan.valid & np.isfinite(stack), retrace=retrace, meta=meta), info


# ---------------------------------------------------------------- 去程和回程
def _cross_spectrum(fwd, bwd, axis):
    """沿快轴逐条线做傅里叶变换（去掉平均、加 Hann 窗），把去程 × 回程的共轭在各条线上加起来。有缺数据的线不用。"""
    f, b = (fwd, bwd) if axis == 1 else (fwd.T, bwd.T)
    ok = np.isfinite(f).all(axis=1) & np.isfinite(b).all(axis=1)
    if ok.sum() < 4:
        return None
    f, b = f[ok], b[ok]
    win = np.hanning(f.shape[1])
    F = np.fft.rfft((f - f.mean(axis=1, keepdims=True)) * win, axis=1)
    B = np.fft.rfft((b - b.mean(axis=1, keepdims=True)) * win, axis=1)
    return (F * np.conj(B)).sum(axis=0)


def _fit_delay(C, n, order, grid):
    kappa = 2.0 * np.pi * np.arange(len(C)) / n
    use = (kappa > 0) & (kappa <= np.pi / 2)                          # 高频端基本是噪声
    score = [float(np.real(np.sum(C[use] * np.exp(2j * order * np.arctan(kappa[use] * t))))) for t in grid]
    k = int(np.argmax(score))
    if 0 < k < len(grid) - 1:                                        # 三点抛物线细化
        y0, y1, y2 = score[k - 1:k + 2]
        den = y0 - 2 * y1 + y2
        return float(grid[k] + (0.5 * (y0 - y2) / den if den < 0 else 0.0) * (grid[1] - grid[0])), k
    return float(grid[k]), k


def retrace_delay(fwd, bwd, fast_axis=1, order=1, max_px=6.0):
    """由去程和回程估锁相低通把信号拖开了多少。fwd、bwd：(N, ny, nx)，都按空间的顺序；fast_axis：1 是快轴沿数组的行。

    模型：去程 = h * s，回程 = h 的镜像 * s，h 是 order 阶的低通（时间常数 τ，这里以像素为单位）。于是两者的互谱
    C(κ) = |S(κ)|²·H(κ)²，相位是 −2·order·arctan(κτ)，与信号的形状无关；去程和回程的噪声互相独立，在互谱里平均掉，不带来偏差。
    τ 取使 Re Σ C(κ)·exp(+2i·order·arctan(κτ)) 最大的值（按 |C| 加权的相位拟合）。

    返回 {"tau_px": τ（像素；order 阶时每一阶的时间常数）, "delay_px": 信号的平均延迟 order·τ, "offset_px": 去程和回程之间的错位 2·delay,
    "per_frame_px": 各幅图单独估的 τ, "spread_px": 它们的四分位距 / 1.349, "at_edge": 是否停在搜索范围的边上}。
    阶数从这些数据里分不出来：order 给错时 delay_px 仍然大致对，tau_px 差一个倍数。扫描器在两个方向上的回差也会算成错位，这里分不开。
    """
    fwd, bwd = np.asarray(fwd, float), np.asarray(bwd, float)
    if fwd.shape != bwd.shape or fwd.ndim != 3:
        raise ValueError(f"fwd、bwd 应当是形状相同的 (N, ny, nx)；给的是 {fwd.shape} 和 {bwd.shape}")
    n = fwd.shape[2] if fast_axis == 1 else fwd.shape[1]
    grid = np.arange(-1.0, max_px / order + 1e-9, 0.02)
    spectra = [_cross_spectrum(f, b, fast_axis) for f, b in zip(fwd, bwd)]
    have = [c for c in spectra if c is not None]
    if not have:
        raise ValueError("没有一幅图有足够多完整的扫描线，估不出去程和回程的错位")
    tau, k = _fit_delay(np.sum(have, axis=0), n, order, grid)
    per = [None if c is None else _fit_delay(c, n, order, grid)[0] for c in spectra]
    vals = np.array([p for p in per if p is not None])
    q1, q3 = np.percentile(vals, [25, 75])
    return {"tau_px": tau, "delay_px": order * tau, "offset_px": 2.0 * order * tau, "order": int(order), "per_frame_px": per,
            "spread_px": float((q3 - q1) / 1.349), "at_edge": bool(k in (0, len(grid) - 1))}


def combine(scan: ms.Scan, how="auto", binning=1, delay=None):
    """去程和回程怎么用。返回 (新的 Scan, 要加到各幅图位移上的 (行, 列)（没有合并过的像素）, 说明的字典)。

    how："average" 照原来的做法（analyze 里去程和回程取平均），什么也不改；
         "forward" 只用去程，并且把去程的平均延迟当成图样的位移交给模型（数据不平移）；
         "forward, no shift" 只用去程，不告诉模型有延迟（只有去程的文件、估不出延迟时就是这种情形）；
         "backward" 只用回程（延迟反号），给 analyze_pair 用；
         "auto"：错位（换成合并以后的像素）不到半个像素时 "average"，否则 "forward"。
    delay：retrace_delay 的结果；不给就现估。binning：分析时沿快轴合并几个像素（只用来换算"半个像素"）。
    没有回程的 Scan：只能 "forward, no shift"（原样返回）。
    """
    if how not in ("auto", "average", "forward", "forward, no shift", "backward"):
        raise ValueError(f"how = {how!r}：应当是 auto、average、forward、forward, no shift 或 backward")
    zero = np.zeros((len(scan.temps), 2))
    if scan.retrace is None:
        return scan, zero, {"how": "forward, no shift", "note": "没有回程：只用去程；锁相把信号拖开了多少估不出来"}
    if scan.fast_axis is None:
        raise ValueError("不知道快轴的方向，没法处理去程和回程")
    axis = 1 if scan.fast_axis == "x" else 0
    if delay is None:
        delay = retrace_delay(scan.stack, scan.retrace, fast_axis=axis)
    info = {"delay": delay, "offset_binned_px": delay["offset_px"] / binning}
    if how == "auto":
        how = "average" if abs(info["offset_binned_px"]) < HALF_PIXEL else "forward"
    info["how"] = how
    if how == "average":
        return scan, zero, info
    shift = zero.copy()
    if how in ("forward", "backward"):
        shift[:, axis] = delay["delay_px"] * (1.0 if how == "forward" else -1.0)
    stack = scan.retrace if how == "backward" else scan.stack
    return dataclasses.replace(scan, stack=stack, valid=scan.valid & np.isfinite(stack), retrace=None), shift, info


# ---------------------------------------------------------------- 报警的界限：按估出的噪声模型现算
NULL_KEYS = ("misfit_over_signal", "centroid_offset_over_width", "centroid_tilt_deg", "quiet_excess")


def null_limits(res, n=20, seed=0, k_sigma=4.0, correlated=True):
    """analyze(..., keep=True) 的结果 → 几个诊断量在"模型没错、噪声就是估出来的那样"时的分布，和由它定的界限。

    correlated=True（默认）：分析时没有按相关的噪声来估（结果的 noise 里没有 lag1）的话，这里另按"沿快轴一阶自回归 + 逐行偏移"
    重估一遍噪声，只用来生成数据；分析本身（白化不白化、截止长度、热化长度）照 res 里用的不变。

    做法（参数自助法）：拿拟合出的无噪声信号 dec.blur(w)，加上按估出的噪声模型（σ、逐行偏移、沿快轴的相关）生成的噪声，
    用同样的设置重新反卷积、重新算诊断量；重复 n 次。界限取 平均 ± k_sigma 个标准差（misfit、quiet_excess 只看上侧）。
    返回 {"null": {量: [n 个值]}, "limits": {量: (下, 上)}, "observed": {量: 值}, "flags": [超出的量]}。
    用的是固定的截止长度和热化长度（就是 res 里用的），不重新选。
    """
    it, p = res["internal"], res["prepared"]
    dec, w, data, noise = it["dec"], it["w"], it["data"], res["noise"]
    rng = np.random.default_rng(int(seed))
    clean = dec.blur(w)
    gen = dict(noise)                                                   # 生成数据用的噪声模型
    if correlated and gen.get("lag1") is None and p.fast_axis is not None:
        est = sc.estimate_noise_correlated(p.stack, p.mask, fast_axis=p.fast_axis, margin_px=it.get("quiet_margin", it["margin"]), valid=p.common)
        if est.get("lag1") is not None:
            gen = est
    lag1 = gen.get("lag1") or 0.0
    null = {k: [] for k in NULL_KEYS}
    centre = tuple(res["grid"]["centre_m"][::-1] if p.transposed else res["grid"]["centre_m"])
    for _ in range(int(n)):
        e = sc.draw_noise(data.shape, gen["sigma"], gen.get("row_fraction"), rng, it["fast_axis"], lag1=lag1)
        fake = np.where(np.isfinite(data), np.where(np.isfinite(clean), clean, 0.0) + e, np.nan)
        wb = dec.deconvolve(fake, it["cutoff"], row_fraction=it["rho"], fast_axis=it["fast_axis"], weights=it["weights"])
        pb = dataclasses.replace(p, stack=np.where(p.valid, fake, 0.0))
        d = ms.diagnostics(pb, dec, fake, wb, noise, it["fast_axis"], None, res["healing"]["used_m"], False, p.device, it["margin"],
                           np.asarray(res["model_shift_px"])[:, ::-1] if p.transposed else np.asarray(res["model_shift_px"]), centre)
        for k in NULL_KEYS:
            if k in d:
                null[k].append(float(d[k]))
    limits, flags, observed = {}, [], {}
    for k in NULL_KEYS:
        v = np.array(null[k])
        if len(v) < 5 or k not in res["diagnostics"]:
            continue
        lo, hi = float(v.mean() - k_sigma * v.std(ddof=1)), float(v.mean() + k_sigma * v.std(ddof=1))
        if k in ("misfit_over_signal", "quiet_excess"):
            lo = -np.inf
        limits[k], observed[k] = (lo, hi), float(res["diagnostics"][k])
        if not lo <= observed[k] <= hi:
            flags.append(k)
    return {"null": null, "limits": limits, "observed": observed, "flags": flags, "n": int(n), "k_sigma": float(k_sigma),
            "noise_model": {k: gen.get(k) for k in ("sigma", "row_fraction", "lag1")}}

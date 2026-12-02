"""吸收图（M12）：在反卷积的同时估计一张不随温度变的系数图 a(r)。

模型：针尖在 r 处时信号整体乘 a(r)，
  S_k(r) = a(r)·[K·M̃⁻¹·w̃_k](r) + 噪声，k 是温度的编号。
a 与单元灵敏度 w̃ 的区别：w̃ 随温度变，被热扩散抹宽（热化长度）；a 不随温度变，只有针尖那么宽。
所以"针尖在这里时吸收的光少"（a < 1）在各个温度的图上是同一处、同样比例的一个尖锐的凹陷，
而"这一段膜不灵敏"或"这里转变温度低"改的是 w̃，凹陷被热扩散抹开，或者随温度变。

做法：交替求解。给定 a，把数据换成 S/a、权重换成 a²（‖S − a·K·u‖² = Σ a²·(S/a − K·u)²），
就是原来的加权反卷积；给定 w̃（即不含 a 的预测 P_k = K·M̃⁻¹·w̃_k），每个系数是各温度上的最小二乘
  a_g = Σ S·P / Σ P²（对组 g 里的像素和全部温度求和）。
逐行偏移的白化照原样用在 S/a 上：a 偏离 1 的像素不多，这是近似。更新系数的那一步是不加权的最小二乘，没有白化；
系数的统计误差按每个像素的方差 σ²·(1 + ρ²) 算（ρ 是逐行偏移与白噪声的标准差之比），不计同一行的像素之间的相关。

a 和 w̃ 之间有一个整体的比例定不下来（a 乘 c、w̃ 除以 c，信号不变），所以把一部分组（窄桥）的中位数钉为 1。
比热化长度还平缓的 a 的变化同样分不出来：交替求解从 a = 1 出发，只把反卷积拟合不了的那一部分给 a。

全部是方法上的约定（D96 之后的 M12）；默认的分析流程不用这个模块。
"""
from __future__ import annotations

import numpy as np


def estimate(dec, stack, cutoff, groups, pin, rounds=5, row_fraction=0.0, fast_axis=1, weights=None, sigma=None,
             max_error=0.1, limits=(0.2, 5.0), tol=1e-3):
    """交替求解吸收图。dec 是 ThermalDeconvolver 或 SampledDeconvolver（要有 deconvolve 和 blur）。

    stack：(N, ny, nx) 的数据（数据网格）。groups：(ny, nx) 的整数图，≥ 0 的像素参加估计，标号相同的像素共用一个系数，
    −1 的像素 a 固定为 1。pin：长度等于组数的布尔数组，这些组的系数的中位数钉为 1。
    weights：逐像素的权重，(ny, nx) 或 (N, ny, nx)，0 表示没有数据。sigma：白噪声的标准差；给了以后，
    系数的统计误差 σ·√(1 + ρ²)/√(Σ P²) 超过 max_error 的组不估（a 留在 1）。limits：系数的上下限。最多 rounds 轮，
    一轮里系数的最大变化小于 tol 就停。

    返回字典：a（系数图）、coeff（各组的系数，没估的是 1）、estimated（各组有没有估）、error（各组系数的统计误差，
    没给 sigma 时是相对值 1/√(Σ P²)）、w（与最后的 a 相配的单元灵敏度）、model（不含 a 的预测 P）、
    w_plain（第一轮、a = 1 时的单元灵敏度，就是不带吸收图的反卷积）、rounds、change。
    """
    stack = np.asarray(stack, float)
    groups = np.asarray(groups)
    n_groups = int(groups.max()) + 1 if (groups >= 0).any() else 0
    plain = lambda s, wt: dec.deconvolve(s, cutoff, row_fraction=row_fraction, fast_axis=fast_axis, weights=wt)
    if n_groups == 0:                                                   # 没有要估的：就是原来的反卷积
        w = plain(stack, weights)
        return {"a": np.ones(groups.shape), "coeff": np.ones(0), "estimated": np.zeros(0, bool), "error": np.zeros(0), "w": w,
                "model": dec.blur(w), "w_plain": w, "rounds": 0, "change": 0.0}
    pin = np.asarray(pin, bool)
    sel = groups >= 0
    gid = groups[sel]
    om = np.ones(stack.shape) if weights is None else np.broadcast_to(np.asarray(weights, float), stack.shape)
    coeff = np.ones(n_groups)
    a = np.ones(groups.shape)
    change, used, w_plain = np.inf, 0, None
    scale = 1.0 if sigma is None else float(sigma) * np.sqrt(1.0 + float(row_fraction) ** 2)
    for used in range(1, rounds + 1):
        w = plain(stack / a, a**2 if weights is None else np.asarray(weights, float) * a**2)
        if w_plain is None:
            w_plain = w
        P = dec.blur(w)
        ok = np.isfinite(P) & np.isfinite(stack) & (om > 0)
        Pz, Sz = np.where(ok, P, 0.0), np.where(ok, stack, 0.0)
        num = np.bincount(gid, (Sz * Pz * om)[:, sel].sum(axis=0), minlength=n_groups)
        den = np.bincount(gid, (Pz * Pz * om)[:, sel].sum(axis=0), minlength=n_groups)
        with np.errstate(divide="ignore", invalid="ignore"):
            error = scale / np.sqrt(den)
            new = np.where(den > 0, num / den, 1.0)
        estimated = den > 0 if sigma is None else (den > 0) & (error <= max_error)
        new = np.where(estimated, new, 1.0)
        ref = np.median(new[pin & estimated]) if (pin & estimated).any() else 1.0
        new = np.where(estimated, np.clip(new / ref, *limits), 1.0)
        change = float(np.abs(new - coeff).max())
        coeff = new
        a = np.ones(groups.shape)
        a[sel] = coeff[gid]
        if change < tol:
            break
    w = plain(stack / a, a**2 if weights is None else np.asarray(weights, float) * a**2)
    return {"a": a, "coeff": coeff, "estimated": estimated, "error": error, "w": w, "model": dec.blur(w), "w_plain": w_plain, "rounds": used, "change": change}


def dip_score(coeff, at, reference):
    """at 这几组里系数的最小值，比 reference 这几组的中位数低几个稳健标准差（1.4826 × 中位绝对偏差）。

    reference 不到 5 组或者起伏为零时返回 NaN。
    """
    ref = np.asarray(coeff, float)[np.asarray(reference)]
    here = np.asarray(coeff, float)[np.asarray(at)]
    if len(ref) < 5 or len(here) == 0:
        return float("nan")
    med = np.median(ref)
    spread = 1.4826 * np.median(np.abs(ref - med))
    return float((med - here.min()) / spread) if spread > 0 else float("nan")


def bridge_groups(mask, along, across_edge_px, half_length, far_px):
    """分组的约定：窄桥里每个截面（along 相同的一列）共用一个系数；展宽段里离薄膜边缘 far_px 个像素以外的像素各一个系数。

    mask：(ny, nx) 的薄膜掩模；along：(ny, nx)，各像素沿桥的坐标（与 half_length 同单位，桥心是 0），同一截面上相同；
    across_edge_px：(ny, nx)，各像素到薄膜边缘的距离（像素）。
    返回 (groups, pin, columns)：groups 是整数图（−1 不估）；pin 标出窄桥的那些组；columns 是各窄桥组的沿桥坐标。
    """
    bridge = mask & (np.abs(along) < half_length)
    values = np.unique(along[bridge])
    groups = np.full(mask.shape, -1)
    for k, v in enumerate(values):
        groups[bridge & (along == v)] = k
    taper = mask & ~bridge & (across_edge_px > far_px)
    n_bridge = len(values)
    groups[taper] = n_bridge + np.arange(int(taper.sum()))
    pin = np.zeros(n_bridge + int(taper.sum()), bool)
    pin[:n_bridge] = True
    return groups, pin, values

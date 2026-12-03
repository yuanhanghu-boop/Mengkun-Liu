"""自校准：不靠真值，从数据本身定反卷积要用的三样东西（M7）。

1. 噪声：白噪声的标准差 σ 和逐行偏移的相对大小 ρ，用针尖够不着薄膜的衬底像素估计。
2. 截止长度 l_c：稳定性规则。按估计的噪声水平给数据再加一份噪声，看 Tc 图变了多少；
   取"变化不超过容差"的最短的截止长度。另有参数自助法，以及几种按预测误差选的规则（只为说明它们不合用）。
3. 热化长度 L_th：在只有窄桥在转变的那些温度上，信号在桥外的尾巴只由热扩散决定，拟合只在桥里的源，
   看哪个 L 的残差最小。

记号同 baselines.py：S = K·M̃⁻¹·w̃，M̃ = I + (L_th/h)²·L。
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.ndimage import binary_dilation
from scipy.optimize import nnls

from .baselines import ThermalDeconvolver, fill_missing, line_index, peak_temperature, tip_operator


# ---------------------------------------------------------------- 噪声
def quiet_pixels(mask, margin_px=6):
    """针尖够不着薄膜的衬底像素：离薄膜至少 margin_px 个像素（针尖核的半宽是 5 个像素）。那里没有信号，只有噪声。"""
    return ~binary_dilation(mask, structure=np.ones((3, 3), bool), iterations=margin_px)


def estimate_noise(stack, mask, fast_axis=1, margin_px=6, min_pixels=8, valid=None):
    """从数据本身估计噪声。stack 是 (N_T, ny, nx) 的整幅图（含薄膜之外的像素）。
    valid：(ny, nx) 的布尔图，False 的像素没有数据（缺行、图的边缘），不参加估计；默认全部可用。

    返回 {"sigma": 白噪声的标准差, "row_fraction": 逐行偏移的标准差 / σ, "source": 用的是哪种估计, "n_lines": 用到的行数}。
    做法：在衬底像素上（没有信号），同一行内的起伏给 σ；各行平均值之间的起伏是 τ² + σ²/m（m 是该行的衬底像素数），
    减去第二项得到行偏移的方差 τ²。行平均先减去同一幅图各行的平均，所以整幅图的直流偏移不算进去。
    衬底像素不够时退到沿快轴的二阶差分：它去掉了偏移和缓变的信号，白噪声下方差是 6σ²；这时估不出行偏移，row_fraction 给 None。
    """
    stack = np.asarray(stack, float)
    valid = np.ones(mask.shape, bool) if valid is None else np.asarray(valid, bool)
    if fast_axis == 0:
        stack, mask, valid = stack.transpose(0, 2, 1), mask.T, valid.T
    quiet = quiet_pixels(mask, margin_px) & valid
    m = quiet.sum(axis=1)
    lines = np.nonzero(m >= min_pixels)[0]
    if len(lines) >= 4:
        ss, dof, means, inv_m = 0.0, 0, [], []
        for j in lines:
            v = stack[:, j, quiet[j]]                                   # (N_T, m_j)
            mu = v.mean(axis=1)
            ss += float(((v - mu[:, None]) ** 2).sum())
            dof += v.shape[0] * (v.shape[1] - 1)
            means.append(mu)
            inv_m.append(1.0 / v.shape[1])
        sigma2 = ss / dof
        if sigma2 <= 0:
            raise ValueError("衬底像素上的数完全相同，估不出噪声：背景是不是被填成了常数或被截断了？")
        means = np.array(means)                                         # (行, N_T)
        means = means - means.mean(axis=0, keepdims=True)
        var_lines = float((means**2).sum() / ((len(lines) - 1) * means.shape[1]))
        tau2 = max(var_lines - sigma2 * float(np.mean(inv_m)), 0.0)
        return {"sigma": float(np.sqrt(sigma2)), "row_fraction": float(np.sqrt(tau2 / sigma2)), "source": "substrate",
                "n_lines": int(len(lines))}
    d2 = stack[:, :, :-2] - 2 * stack[:, :, 1:-1] + stack[:, :, 2:]
    d2 = d2[:, valid[:, :-2] & valid[:, 1:-1] & valid[:, 2:]]
    mad = np.median(np.abs(d2 - np.median(d2)))
    if not mad > 0:
        raise ValueError("图里相邻像素的差一半以上是零，估不出噪声：数据是不是被平滑、量化或截断过？")
    return {"sigma": float(1.4826 * mad / np.sqrt(6.0)), "row_fraction": None, "source": "second difference", "n_lines": 0}


def estimate_noise_correlated(stack, mask, fast_axis=1, margin_px=6, min_pixels=8, valid=None, phi=None):
    """同 estimate_noise，但允许噪声沿快轴相关（M14，显式的选项）：按一阶自回归来估，多给一项 "lag1"（相邻像素的相关系数）。

    衬底像素上同一条线内的起伏给 σ 和 lag1：相邻像素的乘积的平均 / 方差，再按"减过平均的短序列会把相关系数估低 (1 + 3φ)/m"修正。
    线平均的方差里噪声占 σ²·f/m，f = (1 + φ)/(1 − φ)，减掉它才是逐行偏移的方差；σ² 也按 m − f 个自由度算。
    不相关的噪声下它与 estimate_noise 给出的 σ、row_fraction 在统计误差内相同。衬底像素不够时退回 estimate_noise，lag1 给 None。
    phi：给一个数时相关系数不估，就用它（σ 和逐行偏移的修正也按它算）。
    """
    stack = np.asarray(stack, float)
    valid = np.ones(mask.shape, bool) if valid is None else np.asarray(valid, bool)
    if fast_axis == 0:
        stack, mask, valid = stack.transpose(0, 2, 1), mask.T, valid.T
    quiet = quiet_pixels(mask, margin_px) & valid
    m = quiet.sum(axis=1)
    lines = np.nonzero(m >= min_pixels)[0]
    if len(lines) < 4:
        return {**estimate_noise(stack, mask, 1, margin_px, min_pixels, valid), "lag1": None if phi is None else float(np.clip(phi, 0.0, 0.95))}
    ss, c1, n1, means, counts = 0.0, 0.0, 0, [], []
    for j in lines:
        pos = np.nonzero(quiet[j])[0]
        v = stack[:, j, pos]
        mu = v.mean(axis=1)
        dev = v - mu[:, None]
        ss += float((dev**2).sum())
        adj = np.nonzero(np.diff(pos) == 1)[0]
        c1 += float((dev[:, adj] * dev[:, adj + 1]).sum())
        n1 += dev.shape[0] * len(adj)
        means.append(mu)
        counts.append(len(pos))
    counts = np.array(counts, float)
    n_t = stack.shape[0]
    raw2 = ss / (n_t * (counts - 1).sum())
    if raw2 <= 0:
        raise ValueError("衬底像素上的数完全相同，估不出噪声：背景是不是被填成了常数或被截断了？")
    if phi is None:
        phi = (c1 / max(n1, 1)) / raw2
        phi = float(np.clip(phi + (1 + 3 * phi) / counts.mean(), 0.0, 0.95))
    else:
        phi = float(np.clip(phi, 0.0, 0.95))
    f = (1 + phi) / (1 - phi)
    sigma2 = ss / (n_t * np.maximum(counts - f, 1.0).sum())
    means = np.array(means)
    means = means - means.mean(axis=0, keepdims=True)
    var_lines = float((means**2).sum() / ((len(lines) - 1) * means.shape[1]))
    tau2 = max(var_lines - sigma2 * float(np.mean(np.minimum(f / counts, 1.0))), 0.0)
    return {"sigma": float(np.sqrt(sigma2)), "row_fraction": float(np.sqrt(tau2 / sigma2)), "lag1": phi, "source": "substrate, AR(1) along the fast axis",
            "n_lines": int(len(lines))}


def draw_noise(shape, sigma, row_fraction, rng, fast_axis=1, lag1=0.0):
    """按给定的水平生成一份噪声 (N_T, ny, nx)：白噪声加逐行偏移（每幅图、每一行一个随机常数）。
    lag1（M14，显式的选项）不是零时，"白噪声"那一部分换成沿快轴一阶自回归的噪声（标准差仍是 σ，相邻像素的相关系数 lag1）。"""
    noise = sigma * rng.standard_normal(shape)
    if lag1:
        from scipy.signal import lfilter
        axis = 2 if fast_axis == 1 else 1
        first = [slice(None)] * 3
        first[axis] = slice(0, 1)
        noise[tuple(first)] /= np.sqrt(1.0 - lag1**2)                    # 第一个点直接取平稳分布
        noise = lfilter([np.sqrt(1.0 - lag1**2)], [1.0, -lag1], noise, axis=axis)
    line = (shape[0], shape[1], 1) if fast_axis == 1 else (shape[0], 1, shape[2])
    return noise + (row_fraction or 0.0) * sigma * rng.standard_normal(line)


# ---------------------------------------------------------------- 截止长度
def tc_map(dec: ThermalDeconvolver, stack, temps, cutoff, row_fraction=0.0, fast_axis=1, weights=None):
    """反卷积再逐像素找峰，没有估计的像素填成中位数。"""
    w = dec.deconvolve(stack, cutoff, row_fraction=row_fraction, fast_axis=fast_axis, weights=weights)
    return fill_missing(peak_temperature(w, temps, dec.mask, floor=0.0), dec.mask)


def _rms(a, sel):
    v = a[sel]
    return float(np.sqrt(np.mean(v[np.isfinite(v)] ** 2)))


def stability_curve(dec, stack, temps, cutoffs, noise, rng, region=None, n_draws=2, whiten=True, fast_axis=1, weights=None):
    """每个截止长度下，Tc 图对"再加一份噪声"的敏感程度。

    按估计的噪声水平 noise（estimate_noise 的结果）给数据再加一份噪声，重新反卷积、找峰，与不加时的 Tc 图之差
    在 region（默认整片薄膜）内取方均根；n_draws 份噪声取平均。各截止长度用同一批噪声。
    截止长度太短时噪声被放大，这个量陡升；它不反映正则化带来的偏差，所以只能用来找"噪声开始失控"的位置。
    返回 (各截止长度的敏感程度 (K), 各截止长度不加噪声时的 Tc 图)。
    """
    rho = (noise.get("row_fraction") or 0.0) if whiten else 0.0
    region = dec.mask if region is None else region
    extra = [draw_noise(np.shape(stack), noise["sigma"], noise.get("row_fraction"), rng, fast_axis, lag1=noise.get("lag1") or 0.0) for _ in range(n_draws)]
    curve, maps = [], []
    for c in cutoffs:
        base = tc_map(dec, stack, temps, c, rho, fast_axis, weights)
        curve.append(float(np.mean([_rms(tc_map(dec, stack + e, temps, c, rho, fast_axis, weights) - base, region) for e in extra])))
        maps.append(base)
    return np.array(curve), maps


def choose_cutoff(cutoffs, curve, tol):
    """稳定性规则：从短的一端找起，取第一个"它和比它长一档的截止长度的敏感程度都不超过 tol (K)"的截止长度。
    没有这样的就取敏感程度最小的那个。cutoffs 升序。返回下标。

    要求相邻的一档也稳定，是为了不被短的一端偶然落在容差内的一个点骗过去。只看短的一端而不要求更长的都稳定，
    是因为白化以后最长的几档在低信噪比下有时又超过容差（正则化太强时，行平均里的信号被当成行偏移，展宽段的灵敏度
    被压得很小），那不是"噪声开始失控"的位置。
    这个规则只管"别太短"。白化的估计在截止长度很长时另有一个与噪声无关的偏差，稳定性曲线看不见它；
    第一段稳定的截止长度落得很长时（低信噪比下约 5% 的样本），结果会带着这个偏差。
    """
    ok = np.asarray(curve) <= tol
    for k in range(len(ok)):
        if ok[k:k + 2].all():
            return k
    return int(np.argmin(curve))


def bootstrap_curve(dec, stack, temps, cutoffs, noise, rng, pilot, region=None, n_draws=2, whiten=True, fast_axis=1):
    """参数自助法：把先导估计当作真值，仿真出数据，看各截止长度把它还原得怎样。

    先导估计：用截止长度 pilot 反卷积得到 w̃₀ 和 Tc₀。仿真的数据是 blur(w̃₀) 加按估计水平生成的噪声。
    返回各截止长度下 Tc 估计相对 Tc₀ 的方均根误差 (K)，它同时含偏差和噪声。
    """
    rho = (noise.get("row_fraction") or 0.0) if whiten else 0.0
    region = dec.mask if region is None else region
    w0 = dec.deconvolve(stack, pilot, row_fraction=rho, fast_axis=fast_axis)
    tc0 = fill_missing(peak_temperature(w0, temps, dec.mask, floor=0.0), dec.mask)
    clean = dec.blur(w0)
    sims = [clean + draw_noise(np.shape(stack), noise["sigma"], noise.get("row_fraction"), rng, fast_axis) for _ in range(n_draws)]
    return np.array([float(np.mean([_rms(tc_map(dec, s, temps, c, rho, fast_axis) - tc0, region) for s in sims])) for c in cutoffs])


def predictive_rules(dec, stack, cutoffs, noise, rng, clean=None, n_probe=4):
    """按"预测误差"选截止长度的几种规则用到的量（不加白化的普通最小二乘）。只用来说明这类规则为什么不合用。

    每个截止长度返回：rss（残差平方的平均）、dof（每幅图的有效自由度，影响矩阵 K·A⁻¹·Kᵀ 的迹，Hutchinson 估计）、
    gcv、upre，给了无噪声的数据 clean 时另有真实的预测风险 risk（‖K·u − S_clean‖² 的平均）。
    """
    mask, n = dec.mask, int(dec.mask.sum())
    S = np.asarray(stack, float)[:, mask].T                              # (n, N_T)
    n_tot = S.size
    sigma2 = noise["sigma"] ** 2
    probes = rng.choice([-1.0, 1.0], size=(n, n_probe))
    out = []
    for c in cutoffs:
        lu = dec._factor(float(c))
        fit = dec.K @ lu.solve(dec.K.T @ S)
        rss = float(((fit - S) ** 2).sum() / n_tot)
        dof = float(np.mean(np.sum(probes * (dec.K @ lu.solve(dec.K.T @ probes)), axis=0)))
        row = {"cutoff": float(c), "rss": rss, "dof": dof, "gcv": rss / (1 - dof / n) ** 2, "upre": rss + 2 * sigma2 * dof / n - sigma2}
        if clean is not None:
            row["risk"] = float(((fit - np.asarray(clean, float)[:, mask].T) ** 2).sum() / n_tot)
        out.append(row)
    return out


# ---------------------------------------------------------------- 热化长度
def half_whiten(v, line, row_fraction):
    """W^(1/2)·v：每条扫描线减去它的平均值的一部分。v 是 (n, …)，line 是每个像素所在扫描线的编号。

    每条线上 W = I − (c/s)·11ᵀ，c = ρ²s/(1 + ρ²s)，它的平方根是 I − [(1 − √(1−c))/s]·11ᵀ。
    """
    if not row_fraction:
        return v
    s = np.bincount(line).astype(float)
    c = row_fraction**2 * s / (1 + row_fraction**2 * s)
    frac = (1 - np.sqrt(1 - c)) / np.maximum(s, 1)
    sums = np.zeros((len(s),) + v.shape[1:])
    np.add.at(sums, line, v)
    return v - (frac.reshape((-1,) + (1,) * (v.ndim - 1)) * sums)[line]


def fit_lengths(Gw, y, lengths):
    """一个温度：对每个候选的 L 做非负最小二乘，取残差最小的，在 ln L 上做抛物线插值。返回 (L, 拟合解释掉的比例)。"""
    rss = np.array([nnls(G, y)[1] ** 2 for G in Gw])
    k = int(np.argmin(rss))
    L = lengths[k]
    if 0 < k < len(rss) - 1:
        a, b, c = rss[k - 1], rss[k], rss[k + 1]
        if a - 2 * b + c > 0:
            L = float(np.exp(np.log(L) + 0.5 * (a - c) / (a - 2 * b + c) * np.log(lengths[k + 1] / lengths[k])))
    return float(L), 1 - rss[k] / float(y @ y)


def combine_lengths(est, explained, used, lengths, consistency=1.5):
    """各温度的估计合成一个结果（字典的含义见 HealingLengthEstimator.estimate）。"""
    est = np.array(est)
    inside = bool(len(est)) and bool(np.all((est > lengths[0]) & (est < lengths[-1])))
    ok = inside and len(est) >= 2 and est.max() / est.min() <= consistency
    return {"length": float(np.median(est)) if len(est) else None, "lower": float(est.min()) if len(est) else None,
            "upper": float(est.max()) if len(est) else None, "per_temperature": est.tolist(), "temps_used": list(used),
            "consistent": bool(ok), "explained": float(np.min(explained)) if explained else None}


class HealingLengthEstimator:
    """从信号在源区之外的尾巴估计热化长度。

    假设：在用到的温度上，只有 source_mask 里的单元（窄桥）在转变，别处的单元灵敏度是零；源沿薄膜宽度方向均匀
    （窄桥比热化长度窄得多），所以未知数是源区每一列一个非负的数。对每个候选的 L，正向算符 K·M̃(L)⁻¹ 把这些源
    变成整片薄膜上的信号，做非负最小二乘（按行偏移白化），记下残差；残差最小的 L 就是估计。
    两个约束各管一头：源只在桥里，L 太小时桥外的尾巴拟合不出来；源非负，L 太大时尾巴太长、没法用负的源抵掉。
    假设不成立时（展宽段的窄端也在转变）尾巴里混进了别的源，估计会偏大，而且从拟合的好坏看不出来：
    紧挨着窄桥的源和更长的热扩散尾巴给出几乎一样的信号。能做的只有每个温度分别估、取最小的作工作值
    （混进来的源随温度升高而增多），并检查各温度的估计是否一致。
    """

    def __init__(self, geom, tip_radius, lengths, source_mask, fit_mask=None, bridge_axis=1):
        """bridge_axis：窄桥沿哪个方向（1 = 沿 x）。源按沿桥的位置一格一个未知数，在垂直于桥的方向上均匀。
        它是器件的性质，与扫描的快轴无关（快轴在 estimate 里给）。"""
        self.mask, self.lengths = geom.mask, np.asarray(lengths, float)
        self.fit = geom.mask if fit_mask is None else (fit_mask & geom.mask)
        self.source = source_mask & geom.mask
        K = tip_operator(geom, tip_radius).tocsc()
        cols = np.nonzero(self.source.any(axis=0))[0] if bridge_axis == 1 else np.nonzero(self.source.any(axis=1))[0]
        idx = np.full(geom.mask.shape, -1)
        idx[geom.mask] = np.arange(geom.n)
        E = np.zeros((geom.n, len(cols)))                               # 沿桥每一格源的指示向量
        for k, c in enumerate(cols):
            cells = idx[:, c][self.source[:, c]] if bridge_axis == 1 else idx[c, :][self.source[c, :]]
            E[cells, k] = 1.0
        self.sel = self.fit[geom.mask]                                   # 薄膜单元里参加拟合的
        self.G = []
        for L in self.lengths:
            M = (sp.identity(geom.n) + (L / geom.h) ** 2 * geom.L).tocsc()
            self.G.append((K @ spla.splu(M).solve(E))[self.sel])         # (n_fit, 列数)

    def _half_whiten(self, v, row_fraction, fast_axis=1):
        """W^(1/2)·v：每一行减去它的平均值的一部分（见 ThermalDeconvolver 的说明）。v 是 (n_fit, …)。

        每一行上 W = I − (c/s)·11ᵀ，c = ρ²s/(1 + ρ²s)，它的平方根是 I − [(1 − √(1−c))/s]·11ᵀ。
        """
        return half_whiten(v, line_index(self.fit, fast_axis), row_fraction)

    def pick_temperatures(self, stack, min_signal=0.2):
        """"只有窄桥在转变"的温度：源区的总信号最大的那个温度，以及比它低、总信号不小于最大值 min_signal 倍的温度。"""
        total = np.asarray(stack, float)[:, self.source].sum(axis=1)
        k = int(np.argmax(total))
        return [j for j in range(k + 1) if total[j] >= min_signal * total[k]]

    def estimate(self, stack, noise=None, min_signal=0.2, consistency=1.5, fast_axis=1):
        """返回 {"length": 各温度估计的中位数, "lower": 最小值（工作值）, "upper": 最大值, "per_temperature", "temps_used",
        "consistent", "explained": 拟合解释掉的信号比例}。

        consistent：至少用了两个温度、各温度的估计都落在候选范围之内、最大与最小之比不超过 consistency。
        它为假说明估计不可信；它为真并不保证"只有窄桥在转变"的假设成立（见类的说明）。
        """
        rho = (noise or {}).get("row_fraction") or 0.0
        used = self.pick_temperatures(stack, min_signal)
        Gw = [self._half_whiten(G, rho, fast_axis) for G in self.G]
        est, explained = [], []
        for j in used:
            L, expl = fit_lengths(Gw, self._half_whiten(np.asarray(stack[j], float)[self.fit], rho, fast_axis), self.lengths)
            est.append(L)
            explained.append(expl)
        return combine_lengths(est, explained, used, self.lengths, consistency)

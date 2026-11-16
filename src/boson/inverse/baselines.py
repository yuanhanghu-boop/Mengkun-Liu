"""WP4 的两条不需要训练的基线：论文的逐点找峰，以及基于模型点扩散函数的反卷积。

记号：S(r, T) 是浴温 T 下针尖在像素 r 时的信号（光电压图）。WP1 的模型里（自热可以忽略时）
  S(·, T) = K·M⁻¹·w(·, T)，M = κd·L + h_sub·h²·I，
w 是"单元灵敏度"（该单元温度升高 1 K 引起的电压变化，正比于 |j|²·dρ/dT），L 是薄膜单元的图拉普拉斯，
K 是针尖的高斯核（只有落在薄膜上的那部分功率被吸收）。
M⁻¹ 就是热扩散造成的模糊：它把 w 在热化长度 L_th = √(κd/h_sub) 的范围内抹开，并且只沿薄膜抹开
（窄桥里是一维的指数核，不是无限大薄膜的二维核），所以反卷积按器件的实际轮廓做，不用平移不变的点扩散函数。
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.ndimage import gaussian_filter, label, median_filter

from ..thermal import tip_kernel


def smooth_in_film(img, mask, sigma_px):
    """只在薄膜内做高斯平滑（归一化卷积：薄膜外的像素不参与平均）。img 的最后两维是 (ny, nx)。"""
    if sigma_px <= 0:
        return np.where(mask, img, 0.0)
    sig = (0,) * (img.ndim - 2) + (sigma_px, sigma_px)
    num = gaussian_filter(np.where(mask, img, 0.0), sig, mode="constant")
    den = gaussian_filter(mask.astype(float), sigma_px, mode="constant")
    return np.where(mask, num / np.maximum(den, 1e-12), 0.0)


def peak_temperature(stack, temps, mask, floor=0.05):
    """逐像素找信号最大的温度，用相邻三点的抛物线插值细化。返回 (ny, nx)，没有估计的像素是 NaN。

    没有估计：薄膜之外；信号最大值不到整叠图最大值的 floor 倍（信号太弱，峰的位置由噪声决定）。
    峰落在温度序列两端时取端点温度（真实的峰可能在序列之外）。温度序列必须等间距。
    """
    temps = np.asarray(temps, float)
    k = np.argmax(stack, axis=0)
    top = np.take_along_axis(stack, k[None], 0)[0]
    lo, hi = np.clip(k - 1, 0, len(temps) - 1), np.clip(k + 1, 0, len(temps) - 1)
    y0, y2 = np.take_along_axis(stack, lo[None], 0)[0], np.take_along_axis(stack, hi[None], 0)[0]
    curv = y0 - 2 * top + y2
    inner = (k > 0) & (k < len(temps) - 1) & (curv < 0)
    shift = np.where(inner, 0.5 * (y0 - y2) / np.where(inner, curv, 1.0), 0.0)
    out = temps[k] + np.clip(shift, -0.5, 0.5) * (temps[1] - temps[0])
    return np.where(mask & (top > floor * stack.max()), out, np.nan)


def paper_method(stack, temps, mask, sigma_px=0.0, floor=0.05):
    """基线一（论文的做法）：每个像素取信号最大时的温度作为局部 Tc。可先在薄膜内做高斯平滑以压低噪声。"""
    return peak_temperature(smooth_in_film(stack, mask, sigma_px), temps, mask, floor)


def tip_operator(geom, tip_radius):
    """针尖核的矩阵 K（薄膜单元 → 薄膜单元）：针尖在单元 p 上方时，单元 q 吸收的功率份额。

    与 coupling.response_map 的卷积一致：核是可分离的高斯，薄膜外的单元不吸收。权重小于 1e-6 的项略去。
    """
    k = tip_kernel(geom.h, tip_radius)
    m = len(k) // 2
    idx = np.full(geom.mask.shape, -1)
    idx[geom.mask] = np.arange(geom.n)
    rows, cols, vals = [], [], []
    for dj in range(-m, m + 1):
        for di in range(-m, m + 1):
            wgt = k[dj + m] * k[di + m]
            if wgt < 1e-6:
                continue
            a = idx[max(0, -dj):geom.ny - max(0, dj), max(0, -di):geom.nx - max(0, di)]      # 针尖所在的单元 p
            b = idx[max(0, dj):geom.ny - max(0, -dj), max(0, di):geom.nx - max(0, -di)]      # 吸收功率的单元 q = p + (dj, di)
            ok = (a >= 0) & (b >= 0)
            rows.append(a[ok]); cols.append(b[ok]); vals.append(np.full(int(ok.sum()), wgt))
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(geom.n, geom.n))


class ThermalDeconvolver:
    """基线二：按器件轮廓做的正则化反卷积（Tikhonov，即 Wiener 滤波的非平移不变形式）。

    归一化的热学算符 M̃ = I + (L_th/h)²·L，正向模型 S = K·M̃⁻¹·w̃。
    估计 w̃ = argmin ‖K·M̃⁻¹·w̃ − S‖² + λ‖w̃‖²。令 u = M̃⁻¹·w̃（针尖核之前的"温度图"），正规方程化为
      (KᵀK + λM̃²)·u = Kᵀ·S，w̃ = M̃·u，
    左边是稀疏矩阵，直接分解。不计针尖核（K = I）时就是 w̃ = (I + λM̃²)⁻¹·M̃·S：在 M̃ 的本征基上每个分量
    乘 m/(1 + λm²)（m 是本征值）。λ → 0 是直接求逆（噪声被放大到 m 倍，m 最大约 8(L_th/h)²）；λ 大时高空间
    频率的分量被压掉。λ 相当于 Wiener 滤波里的噪声–信号功率比，由验证集选定。
    """

    def __init__(self, geom, healing_length, tip_radius):
        self.mask = geom.mask
        self.M = (sp.identity(geom.n) + (healing_length / geom.h) ** 2 * geom.L).tocsc()
        self.K = tip_operator(geom, tip_radius).tocsc()
        self._lu = {}

    def _factor(self, lam):
        """lam = None：正向用的 M̃ 的分解；否则是 KᵀK + λM̃² 的分解。分解结果按 λ 缓存。"""
        if lam not in self._lu:
            A = self.M if lam is None else self.K.T @ self.K + lam * (self.M @ self.M)
            self._lu[lam] = spla.splu(A.tocsc())
        return self._lu[lam]

    def _apply(self, fn, img):
        """把 fn 作用在薄膜像素上。fn 接受 (n, N) 的矩阵（每列一幅图），一次处理所有的图。"""
        flat = np.asarray(img).reshape(-1, *self.mask.shape)
        out = np.zeros(flat.shape)
        out[:, self.mask] = np.asarray(fn(np.asarray(flat[:, self.mask], float).T)).T
        return out.reshape(np.shape(img))

    def blur(self, w):
        """正向：把单元灵敏度图 w̃ (…, ny, nx) 变成信号图 S = K·M̃⁻¹·w̃（薄膜内）。"""
        return self._apply(lambda v: self.K @ self._factor(None).solve(v), w)

    def deconvolve(self, stack, lam):
        """把信号图 (…, ny, nx) 反卷积成单元灵敏度图 w̃ 的估计。lam 必须大于 0。"""
        lu = self._factor(float(lam))
        return self._apply(lambda v: self.M @ lu.solve(self.K.T @ v), stack)


def deconvolution_method(stack, temps, deconv: ThermalDeconvolver, lam, floor=0.05):
    """基线二：先对每个温度的图做反卷积，再逐像素找峰。返回 Tc 的估计 (ny, nx)。"""
    return peak_temperature(deconv.deconvolve(stack, lam), temps, deconv.mask, floor)


def fill_missing(tc_est, mask):
    """把没有估计的薄膜像素填成有估计的像素的中位数（评估时所有方法都在同一组像素上比较）。"""
    out = np.where(mask, tc_est, np.nan)
    if np.isfinite(out[mask]).any():
        out[mask & ~np.isfinite(out)] = np.nanmedian(out[mask])
    return out


def defect_score(tc_est, mask, window_px):
    """由 Tc 图给出缺陷得分：局部背景（薄膜内 window_px × window_px 的中值）减去该像素的 Tc (K)。薄膜外为 0。"""
    filled = fill_missing(tc_est, mask)
    big = np.where(mask, filled, np.nanmedian(filled[mask]))          # 薄膜外先填成中位数，免得中值滤波被边界带偏
    return np.where(mask, median_filter(big, size=window_px, mode="nearest") - big, 0.0)


def detect(score, threshold, min_pixels=4):
    """把得分图二值化并找连通块。返回 [(行, 列) 质心, …]（像素坐标）。小于 min_pixels 的块丢掉。"""
    lab, n = label(score > threshold)
    out = []
    for k in range(1, n + 1):
        jj, ii = np.nonzero(lab == k)
        if len(jj) >= min_pixels:
            out.append((float(jj.mean()), float(ii.mean())))
    return out

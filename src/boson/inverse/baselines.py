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

from ..electrical import current_pattern
from ..thermal import tip_kernel


def line_index(mask, fast_axis=1):
    """每个薄膜单元所在的扫描行的编号（单元按行优先的顺序排）。fast_axis = 1：快轴沿 x，同一个 y 的像素是一行。"""
    jj, ii = np.nonzero(mask)
    return jj if fast_axis == 1 else ii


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

    三个点都是正数时抛物线取在 ln S 上：峰两侧的信号按指数下降，对数上更接近抛物线。局部转变宽度 0.02 K、
    温度间隔 0.04 K 时，插值误差的最大值由 4 mK 降到 1 mK（间隔 0.08 K 时由 18 mK 降到 4 mK）。
    没有估计：薄膜之外；信号最大值不到整叠图最大值的 floor 倍（信号太弱，峰的位置由噪声决定）。
    峰落在温度序列两端时取端点温度（真实的峰可能在序列之外）。
    温度序列可以不等间距，但必须严格递增：这时抛物线过三个不等距的点，顶点限制在相邻两个温度点的中点之间。
    等间距时走原来的算式，结果与 M6 逐位相同。
    """
    temps = np.asarray(temps, float)
    k = np.argmax(stack, axis=0)
    top = np.take_along_axis(stack, k[None], 0)[0]
    lo, hi = np.clip(k - 1, 0, len(temps) - 1), np.clip(k + 1, 0, len(temps) - 1)
    y0, y2 = np.take_along_axis(stack, lo[None], 0)[0], np.take_along_axis(stack, hi[None], 0)[0]
    pos = (y0 > 0) & (top > 0) & (y2 > 0)
    a, b, c = (np.where(pos, np.log(np.where(pos, v, 1.0)), v) for v in (y0, top, y2))
    step = np.diff(temps)
    if np.any(step <= 0):
        raise ValueError("温度序列必须严格递增（同一个温度有两幅图时先把它们平均）")
    if np.allclose(step, step[0], rtol=1e-9, atol=0):
        curv = a - 2 * b + c
        inner = (k > 0) & (k < len(temps) - 1) & (curv < 0)
        shift = np.where(inner, 0.5 * (a - c) / np.where(inner, curv, 1.0), 0.0)
        out = temps[k] + np.clip(shift, -0.5, 0.5) * (temps[1] - temps[0])
    else:
        t0, t1, t2 = temps[lo], temps[k], temps[hi]
        inside = (k > 0) & (k < len(temps) - 1)
        d0, d2 = np.where(inside, t1 - t0, 1.0), np.where(inside, t2 - t1, 1.0)
        s0, s2 = (b - a) / d0, (c - b) / d2                      # 两段的斜率
        inner = inside & (s2 < s0)                               # 向下弯才有顶点
        q = np.where(inner, (s2 - s0) / (d0 + d2), -1.0)         # 二阶差商
        vertex = 0.5 * (t0 + t1) - s0 / (2 * q)
        out = np.where(inner, np.clip(vertex, t1 - 0.5 * d0, t1 + 0.5 * d2), t1)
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


def current_weight(geom):
    """电流密度平方的权重（各薄膜单元一个数）：均匀电导下的势流，只由轮廓决定；窄桥里归一成 1。"""
    j2 = geom.to_grid(current_pattern(geom) ** 2)
    width = geom.mask.sum(axis=0)
    narrow = j2[:, width == width.min()]                         # 最窄的截面（窄桥）：电流均匀，取中位数作为 1
    return (j2 / np.nanmedian(narrow))[geom.mask]                # 桥端的内角处电流集中，那里略大于 1


class ThermalDeconvolver:
    """基线二：按器件轮廓做的正则化反卷积（加权的 Tikhonov 正则化）。

    归一化的热学算符 M̃ = I + (L_th/h)²·L，正向模型 S = K·M̃⁻¹·w̃。估计
      w̃ = argmin ‖K·M̃⁻¹·w̃ − S‖² + λ·‖w̃/p‖²，
    p 是先验权重：w̃ 正比于电流密度的平方，所以取 p = |j|²（均匀电导下的势流，只由轮廓决定；窄桥里归一成 1）。
    电流密度小的地方（展宽段的宽处）信号本来就弱，按同样的绝对幅度惩罚会让那里的噪声被放大；除以 p 以后
    各处按相对幅度惩罚，窄桥和展宽段可以共用一个 λ。prior = "flat" 时 p = 1（不加权）。
    prior_power = q（M11）：p 取 |j|^q，即上面的 p 的 q/2 次方；q = 2 是默认的写法（数值逐位不变），q = 0 就是不加权。
    令 u = M̃⁻¹·w̃，正规方程是 (KᵀK + λ·M̃·P⁻²·M̃)·u = Kᵀ·S，w̃ = M̃·u，左边是稀疏矩阵，直接分解。

    正则化的强弱用截止长度 l_c 表示：λ = [1 + (L_th/l_c)²]⁻²。在窄桥里（p = 1、不计针尖核）每个本征分量
    乘 m/(1 + λm²)，m = 1 + (L_th·k)² 是 M̃ 的本征值；波数 k = 1/l_c 的分量正好在 λm² = 1 的分界上，
    比它细的被压掉，比它粗的完全去模糊。l_c 只在窄桥里（p = 1）是这个含义：展宽段里惩罚是 λ/p²，分界变成
    1 + (L_th·k)² = p·[1 + (L_th/l_c)²]，有效的截止长度约为 l_c/√p，比窄桥里粗几倍，这是加权有意造成的。
    热化长度变了以后要重新选 l_c：l_c 不变时 λ 随 L_th 变，分界处的噪声放大倍数 [1 + (L_th/l_c)²]/2 也跟着变。
    噪声和先验都是白的时候这就是 Wiener 滤波；这里的算符不是平移不变的，所以解稀疏方程而不用傅里叶变换。

    噪声不是白的时候（M7）：扫描图每一行另有一个随机的偏移，标准差是白噪声的 ρ 倍；有的像素没有数据或不可信，
    给权重 ω（0 表示没有数据）。噪声的协方差是 σ²·(Ω⁻¹ + ρ²·R·Rᵀ)，R 把行偏移映到像素，它的逆是 σ⁻²·W，
      W = Ω − Ω·R·D·Rᵀ·Ω，D = diag[1/(ρ⁻² + s_r)]，s_r 是第 r 行的权重之和。
    数据项换成 (S − K·u)ᵀ·W·(S − K·u)（广义最小二乘），正规方程是 (KᵀWK + λ·M̃·P⁻²·M̃)·u = Kᵀ·W·S。
    W 作用在一幅图上，就是每一行减去它的（加权）平均值的 ρ²s_r/(1 + ρ²s_r) 倍：行偏移越大，行平均里的信息越不可信。
    KᵀWK = KᵀΩK − B·D·Bᵀ（B = KᵀΩR，每行一列）是在原矩阵上减去一个低秩的项，用 Woodbury 公式接在已有的分解上。
    """

    def __init__(self, geom, healing_length, tip_radius, prior="current", prior_power=2.0):
        self.mask, self.healing, self.h = geom.mask, healing_length, geom.h
        self.M = (sp.identity(geom.n) + (healing_length / geom.h) ** 2 * geom.L).tocsc()
        self.K = tip_operator(geom, tip_radius).tocsc()
        if prior == "current":
            self.p = current_weight(geom)
            if prior_power != 2.0:
                self.p = self.p ** (0.5 * float(prior_power))
        else:
            self.p = np.ones(geom.n)
        self._lu, self._weights = {}, []

    def lam(self, cutoff):
        """截止长度 l_c (m) 对应的 λ。"""
        return (1 + (self.healing / cutoff) ** 2) ** -2

    def _factor(self, cutoff):
        """cutoff = None：正向用的 M̃ 的分解；否则是 KᵀK + λ·M̃·P⁻²·M̃ 的分解。按截止长度缓存。"""
        if cutoff not in self._lu:
            A = self.M if cutoff is None else \
                self.K.T @ self.K + self.lam(cutoff) * (self.M @ sp.diags(self.p**-2) @ self.M)
            self._lu[cutoff] = spla.splu(A.tocsc())
        return self._lu[cutoff]

    def _apply(self, fn, img):
        """把 fn 作用在薄膜像素上。fn 接受 (n, N) 的矩阵（每列一幅图），一次处理所有的图。"""
        flat = np.asarray(img).reshape(-1, *self.mask.shape)
        out = np.zeros(flat.shape)
        out[:, self.mask] = np.asarray(fn(np.asarray(flat[:, self.mask], float).T)).T
        return out.reshape(np.shape(img))

    def blur(self, w):
        """正向：把单元灵敏度图 w̃ (…, ny, nx) 变成信号图 S = K·M̃⁻¹·w̃（薄膜内）。"""
        return self._apply(lambda v: self.K @ self._factor(None).solve(v), w)

    def _gls(self, cutoff, fast_axis, weights):
        """广义最小二乘里与行偏移大小无关的量，按（截止长度、快轴、权重）缓存。

        返回 (分解, ω, R, B = KᵀΩR, Y = A⁻¹B, G = BᵀY, s = 每行的权重和)，A = KᵀΩK + λ·M̃·P⁻²·M̃。
        """
        n = int(self.mask.sum())
        om = np.ones(n) if weights is None else np.asarray(weights, float)[self.mask]      # 只有薄膜像素的权重起作用
        wkey = None if weights is None else om.tobytes()
        if wkey is not None and wkey not in self._weights:                                 # 带权重的分解很占内存：只留最近的两组权重
            if len(self._weights) >= 2:
                old = self._weights.pop(0)
                self._lu = {k: v for k, v in self._lu.items() if not (isinstance(k, tuple) and k[3] == old)}
            self._weights.append(wkey)
        key = ("gls", cutoff, fast_axis, wkey)
        if key not in self._lu:
            if weights is None:
                lu = self._factor(cutoff)
            else:
                A = self.K.T @ sp.diags(om) @ self.K + self.lam(cutoff) * (self.M @ sp.diags(self.p**-2) @ self.M)
                lu = spla.splu(A.tocsc())
            line = line_index(self.mask, fast_axis)
            R = sp.csr_matrix((np.ones(n), (np.arange(n), line)), shape=(n, int(line.max()) + 1))
            B = (self.K.T @ sp.diags(om) @ R).toarray()
            Y = lu.solve(B)
            self._lu[key] = (lu, om, R, B, Y, B.T @ Y, np.asarray(R.T @ om).ravel())
        return self._lu[key]

    def deconvolve(self, stack, cutoff, row_fraction=0.0, fast_axis=1, weights=None):
        """把信号图 (…, ny, nx) 反卷积成单元灵敏度图 w̃ 的估计。cutoff 是截止长度 l_c (m)，必须大于 0。

        row_fraction：逐行偏移的标准差与白噪声标准差之比 ρ（0 = 噪声是白的）。fast_axis：扫描的快轴，
        1 表示沿 x（图的每一行共用一个偏移），0 表示沿 y。weights：逐像素的权重 (ny, nx)，0 表示没有数据
        （那里的数据不看，可以是 NaN）。
        row_fraction = 0 且不给权重时就是 M6 的算法，结果逐位相同。
        """
        if row_fraction == 0 and weights is None:
            lu = self._factor(float(cutoff))
            return self._apply(lambda v: self.M @ lu.solve(self.K.T @ v), stack)
        lu, om, R, B, Y, G, s = self._gls(float(cutoff), fast_axis, weights)
        d = 1.0 / (row_fraction**-2 + s) if row_fraction > 0 else np.zeros(len(s))
        rd = np.sqrt(d)
        small = np.eye(len(d)) - rd[:, None] * G * rd[None, :]

        def solve(v):
            wv = np.where(om[:, None] > 0, om[:, None] * v, 0.0)                  # 权重为零的像素不参加（那里的数据可以是 NaN）
            wv = wv - om[:, None] * (R @ (d[:, None] * (R.T @ wv)))               # W·S
            x = lu.solve(self.K.T @ wv)
            if row_fraction > 0:                                                  # Woodbury：减去的低秩项
                x = x + Y @ (rd[:, None] * np.linalg.solve(small, rd[:, None] * (B.T @ x)))
            return self.M @ x
        return self._apply(solve, stack)


def deconvolution_method(stack, temps, deconv: ThermalDeconvolver, cutoff):
    """基线二：先对每个温度的图做反卷积，再逐像素找峰。返回 Tc 的估计 (ny, nx)。

    找峰时不设信号下限：加权的正则化已经压住了弱信号区的噪声，再按绝对幅度筛掉弱的像素反而会丢掉展宽段。
    """
    return peak_temperature(deconv.deconvolve(stack, cutoff), temps, deconv.mask, floor=0.0)


def fill_missing(tc_est, mask):
    """把没有估计的薄膜像素填成有估计的像素的中位数（评估时所有方法都在同一组像素上比较）。"""
    out = np.where(mask, tc_est, np.nan)
    if np.isfinite(out[mask]).any():
        out[mask & ~np.isfinite(out)] = np.nanmedian(out[mask])
    return out


def profile_defects(tc_est, mask, window_px, threshold, min_columns):
    """由 Tc 图找缺陷（两条不训练的基线用）。返回 [(行, 列) 质心, …]（像素坐标）。

    输运只看得见每个截面上最容易超导的那条通路，所以缺陷表现为沿电流方向的一段 Tc 凹陷。做法：
    把 Tc 图沿薄膜的宽度方向取平均得到一条沿 x 的曲线，减去它的滑动中值（窗口 window_px 列），
    凹陷超过 threshold (K) 并且连续 min_columns 列以上的一段算一个缺陷。
    滑动中值对单调的台阶不起反应（窗口对称时，单调序列的中值就是中间那个值），所以桥区与展宽段之间的
    Tc 台阶不会被当成缺陷；窗口要比缺陷长。质心按凹陷的深度加权。
    """
    filled = fill_missing(tc_est, mask)
    n_film = np.maximum(mask.sum(axis=0), 1)
    prof = np.where(mask, filled, 0.0).sum(axis=0) / n_film
    dip = median_filter(prof, size=window_px, mode="nearest") - prof
    hot = np.r_[False, dip > threshold, False]
    start, stop = np.nonzero(hot[1:] & ~hot[:-1])[0], np.nonzero(~hot[1:] & hot[:-1])[0]
    out = []
    for a, b in zip(start, stop):
        if b - a < min_columns:
            continue
        cols = np.arange(a, b)
        col = float(cols @ dip[a:b] / dip[a:b].sum())
        depth = np.where(mask[:, a:b], np.clip((prof[a:b] + dip[a:b])[None, :] - filled[:, a:b], 0.0, None), 0.0)
        rows = np.arange(mask.shape[0])
        row = float(rows @ depth.sum(axis=1) / depth.sum()) if depth.sum() > 0 else float(rows[mask[:, a:b].any(axis=1)].mean())
        out.append((row, col))
    return out


def detect(score, threshold, min_pixels=4):
    """把得分图（U-Net 的缺陷概率图）二值化并找连通块。返回 [(行, 列) 质心, …]（像素坐标）。小于 min_pixels 的块丢掉。"""
    lab, n = label(score > threshold)
    out = []
    for k in range(1, n + 1):
        jj, ii = np.nonzero(lab == k)
        if len(jj) >= min_pixels:
            out.append((float(jj.mean()), float(ii.mean())))
    return out

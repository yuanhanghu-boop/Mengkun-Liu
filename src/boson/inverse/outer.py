"""器件轮廓以外的沟槽和不通电的膜（M10 第二步）：单层、系数随位置变的热学模型。

现有的模型（`baselines.ThermalDeconvolver`）只有器件的薄膜这一层：S = K·M̃⁻¹·w̃，M̃ = I + (L_th/h)²·L，
薄膜边缘绝热，轮廓以外没有吸收体。这里把导热、吸光的格点扩大到整个矩形：

- 器件的膜：面内热导 1、漏热系数 1（都相对器件的薄膜）；吸收针尖的功率；灵敏度 w̃ 只在这里不为零。
- 沟槽：没有膜，不吸收。它下面的氧化层横向能传一点热，用"面内热导 s_t、漏热系数 h_t 的格点"代表，
  s_t、h_t 取成使一维的通道还原截面解（`boson.trench`）的跨沟槽热导和边缘的附加导纳（`trench_equivalent`）。
- 沟槽以外的膜：不通电，只吸收和导热；面内热导可以与器件不同（超导态导热差一些）。

针尖在 r 处时的信号是 Σ_c K(r, c)·a_c·G_c，G = M⁻¹·w̃（互易性），M = diag(漏热) + (L_th/h)²·Dᵀ·diag(面的热导)·D。
全部参数 ASSUMED；默认的分析流程不用这个模块。
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.ndimage import convolve1d, distance_transform_edt
from scipy.sparse.linalg import splu

from .. import trench as tr
from ..thermal import tip_kernel


def edge_admittance(sheet: float, t_ox: float, h_total: float, kappa_ox: float, dx: float = 5e-9, x_max: float = 9e-6, h_bottom: float = np.inf) -> float:
    """半无限长的膜在绝热的边缘处的输入导纳 (W/(m·K))：计算域就在膜的边缘处截断（边缘以外没有氧化层）。"""
    right = tr.graded_grid(x_max, 1.6e-6, dx)
    edges = right[right >= -1e-15]
    edges[0] = 0.0
    sec = tr.CrossSection([tr.Segment(-1.0, x_max + 1.0, sheet)], t_ox, kappa_ox, h_total, edges, dx, h_bottom)
    q = np.zeros(len(sec.x)); q[0] = 1.0
    film, _ = sec.solve(q)
    return float(1.0 / film[0])


def trench_equivalent(width: float, t_ox: float, sheet: float, h_total: float, kappa_ox: float, outer_factor: float = 1.0, dx: float = 5e-9,
                      h_bottom: float = np.inf):
    """沟槽格点的等效系数，相对器件的薄膜：返回 (面内热导之比 s_t/κd，漏热系数之比 h_t/h_sub，跨沟槽热导 g_x，边缘的附加导纳 ΔY)。

    截面解给出两个膜边缘之间的两端口导纳 Y。面内热导 s_t、衰减长度 λ 的一维通道（宽 w）的两端口是
    Y12 = (s_t/λ)/sinh(w/λ)，每一端的附加导纳 (s_t/λ)·tanh(w/2λ)；两式相除得 cosh(w/λ) = 1 + ΔY/g_x。
    ΔY 取器件一侧的边缘导纳减去同样的膜在绝热边缘处的导纳。
    """
    sec = tr.lead_section(width, t_ox, sheet, h_total, kappa_ox, outer_factor=outer_factor, h_bottom=h_bottom, dx=dx, dz=dx)
    a = int(np.argmin(np.abs(sec.x - (-width - 0.5 * sec.dx.min()))))
    b = int(np.argmin(np.abs(sec.x - 0.5 * sec.dx.min())))
    y = sec.two_port(a, b)
    g_x = -y[0, 1]
    extra = max(y[1, 1] + y[0, 1] - edge_admittance(sheet, t_ox, h_total, kappa_ox, dx, h_bottom=h_bottom), 1e-12)
    decay = width / np.arccosh(1.0 + extra / g_x)
    s_t = g_x * decay * np.sinh(width / decay)
    return float(s_t / sheet), float(s_t / decay**2 / h_total), float(g_x), float(extra)


class OuterDomain:
    """整个矩形上的单层热学模型：器件的膜、沟槽、沟槽以外的膜。

    device：器件薄膜的掩模 (ny, nx)，间距 h；healing：器件薄膜的热化长度。trench：沟槽宽度（离器件这么近以内、
    又不是器件的格点算沟槽）；trench_sheet、trench_loss：沟槽格点的面内热导和漏热系数（相对器件薄膜）。
    outer_factor：沟槽以外的膜的面内热导（相对器件）；None 表示沟槽以外没有膜（不吸收，按沟槽的系数导热）。
    """

    def __init__(self, device, h, healing, trench, trench_sheet, trench_loss, outer_factor=1.0, tip_radius=20e-9):
        self.device = np.asarray(device, bool)
        self.h, self.healing = float(h), float(healing)
        ny, nx = self.device.shape
        dist = distance_transform_edt(~self.device) * self.h
        self.trench = ~self.device & (dist <= trench + 1e-12)
        self.outer = ~self.device & ~self.trench
        if outer_factor is None:
            sheet = np.where(self.device, 1.0, trench_sheet)
            loss = np.where(self.device, 1.0, trench_loss)
            self.absorb = self.device.astype(float)
        else:
            sheet = np.where(self.device, 1.0, np.where(self.trench, trench_sheet, outer_factor))
            loss = np.where(self.trench, trench_loss, 1.0)
            self.absorb = np.where(self.trench, 0.0, 1.0)
        index = np.arange(ny * nx).reshape(ny, nx)
        rows, cols, vals = [], [], []
        diag = loss.ravel().astype(float).copy()
        scale = (self.healing / self.h) ** 2
        for a, b, sa, sb in ((index[:, :-1], index[:, 1:], sheet[:, :-1], sheet[:, 1:]), (index[:-1], index[1:], sheet[:-1], sheet[1:])):
            with np.errstate(divide="ignore", invalid="ignore"):
                g = np.where((sa > 0) & (sb > 0), 2.0 * sa * sb / (sa + sb), 0.0) * scale     # 相邻两格面内热导的调和平均
            a, b, g = a.ravel(), b.ravel(), g.ravel()
            rows.extend((a, b)); cols.extend((b, a)); vals.extend((-g, -g))
            np.add.at(diag, a, g); np.add.at(diag, b, g)
        n = ny * nx
        self.matrix = sp.csc_matrix((np.concatenate(vals + [diag]), (np.concatenate(rows + [np.arange(n)]), np.concatenate(cols + [np.arange(n)]))), shape=(n, n))
        self.lu = splu(self.matrix)
        self.kernel = tip_kernel(self.h, tip_radius)

    def green(self, w):
        """单元灵敏度图 w̃ (ny, nx)（只在器件的格点上不为零）→ 各格点沉积单位功率时的信号 G。"""
        w = np.asarray(w, float)
        if np.any(w[~self.device] != 0):
            raise ValueError("灵敏度只能在器件的格点上不为零")
        return self.lu.solve(w.ravel()).reshape(w.shape)

    def response(self, w):
        """针尖在每个格点上方时的信号图 (ny, nx)：吸收系数 × G，再与针尖核卷积（计算域以外当作没有吸收体）。"""
        field = self.green(w) * self.absorb
        return convolve1d(convolve1d(field, self.kernel, axis=0, mode="constant"), self.kernel, axis=1, mode="constant")

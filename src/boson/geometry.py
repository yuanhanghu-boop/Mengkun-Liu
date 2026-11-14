"""几何与网格：均匀笛卡尔有限体积网格、薄膜掩模、局部 Tc 图。

约定：x 为电流方向（最左列接偏置电极，最右列接地），y 为横向。
单元 (j, i) 的中心在 ((i+0.5)h, (j+0.5)h)。只有掩模为 True 的单元是未知量。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass
class Geometry:
    h: float              # 网格间距 (m)，dx = dy = h
    mask: np.ndarray      # (ny, nx) bool，True = 有薄膜
    tc_map: np.ndarray    # (ny, nx) 局部转变温度 (K)
    region_map: np.ndarray | None = None   # (ny, nx) 区域编号：0 = 体区，1 = 桥区
    law: object = None    # 可选的转变律（如 LogisticSumLaw）；None 时用 tc + logistic

    def __post_init__(self):
        m = self.mask
        self.ny, self.nx = m.shape
        self.n = int(m.sum())
        idx = np.full(m.shape, -1)
        idx[m] = np.arange(self.n)
        self.tc = self.tc_map[m]
        self.region = (np.zeros(m.shape, int) if self.region_map is None else self.region_map)[m]
        self.x = (np.arange(self.nx) + 0.5) * self.h
        self.y = (np.arange(self.ny) + 0.5) * self.h
        # 相邻薄膜单元之间的面 a→b（先水平相邻，后竖直相邻）
        hx, hy = m[:, :-1] & m[:, 1:], m[:-1, :] & m[1:, :]
        self.a = np.r_[idx[:, :-1][hx], idx[:-1, :][hy]]
        self.b = np.r_[idx[:, 1:][hx], idx[1:, :][hy]]
        nf = self.a.size
        self.nfh = int(hx.sum())            # 前 nfh 个面是水平相邻（电流沿 x），其余沿 y
        rows = np.arange(nf)
        # 关联矩阵 D：(Dφ)_f = φ_a − φ_b；A = |D|；L = DᵀD 是图拉普拉斯
        self.D = sp.csr_matrix(
            (np.r_[np.ones(nf), -np.ones(nf)], (np.r_[rows, rows], np.r_[self.a, self.b])),
            shape=(nf, self.n),
        )
        self.A = abs(self.D)
        self.L = (self.D.T @ self.D).tocsr()
        self.left = idx[:, 0][m[:, 0]]      # 接偏置电极的单元
        self.right = idx[:, -1][m[:, -1]]   # 接地的单元

    @property
    def rt(self):
        """传给 resistivity 的转变描述：有转变律用转变律，否则用每个单元的 Tc。"""
        return self.tc if self.law is None else self.law

    def to_grid(self, v: np.ndarray, fill: float = np.nan) -> np.ndarray:
        """把薄膜单元上的向量放回 (ny, nx) 网格，薄膜外填 fill。"""
        out = np.full(self.mask.shape, fill, dtype=float)
        out[self.mask] = v
        return out


def _cells(length: float, h: float) -> int:
    n = round(length / h)
    if n < 1 or abs(n * h - length) > 1e-6 * h:
        raise ValueError(f"长度 {length:g} m 不是网格间距 {h:g} m 的整数倍")
    return n


def strip_geometry(h: float, length: float, width: float, tc: float) -> Geometry:
    """均匀矩形条带（用于与解析解对比）。"""
    shape = (_cells(width, h), _cells(length, h))
    return Geometry(h, np.ones(shape, bool), np.full(shape, float(tc)))


def bridge_geometry(h, pad_length, pad_width, bridge_length, bridge_width,
                    tc_bulk, tc_bridge) -> Geometry:
    """简化器件：左电极区 + 居中的纳米桥 + 右电极区；桥区 Tc 可与体区不同。"""
    npad, nb = _cells(pad_length, h), _cells(bridge_length, h)
    ny, nw = _cells(pad_width, h), _cells(bridge_width, h)
    if (ny - nw) % 2:
        raise ValueError("桥无法在横向居中：(电极区宽 − 桥宽)/h 必须是偶数")
    j0, i0 = (ny - nw) // 2, npad
    mask = np.ones((ny, 2 * npad + nb), bool)
    tc = np.full(mask.shape, float(tc_bulk))
    mask[:, i0:i0 + nb] = False
    mask[j0:j0 + nw, i0:i0 + nb] = True
    tc[:, i0:i0 + nb] = tc_bridge
    region = np.zeros(mask.shape, int)
    region[:, i0:i0 + nb] = 1
    return Geometry(h, mask, tc, region)


def bowtie_geometry(h, bridge_length, bridge_width, taper_length, taper_slope,
                    tc_bulk, tc_bridge, window_half=None) -> Geometry:
    """领结形器件：居中的窄桥，两侧线性展宽（Fig. 2(b) 的光刻轮廓）。

    展宽段的宽度 = bridge_width + taper_slope × 到桥端的距离。
    区域 1 = 窄桥，0 = 展宽段；给了 window_half 时，离中心超过它的展宽段记为区域 2（扫描窗口之外）。
    """
    nb, nt, nw = _cells(bridge_length, h), _cells(taper_length, h), _cells(bridge_width, h)
    ny = 2 * int(np.ceil((bridge_width + taper_slope * taper_length) / (2 * h))) + nw % 2
    nx = nb + 2 * nt
    xc = np.abs((np.arange(nx) + 0.5 - nx / 2) * h)      # 到器件中心的距离
    yc = np.abs((np.arange(ny) + 0.5 - ny / 2) * h)
    half = bridge_width / 2 + taper_slope / 2 * np.clip(xc - bridge_length / 2, 0, None)
    mask = yc[:, None] < half[None, :]
    reg = (xc < bridge_length / 2).astype(int)
    if window_half is not None:
        reg[xc > window_half] = 2
    region = np.broadcast_to(reg, mask.shape)
    tc = np.where(region == 1, float(tc_bridge), float(tc_bulk))
    return Geometry(h, mask, tc, region)

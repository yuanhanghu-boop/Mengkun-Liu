"""沟槽截面上的稳态热传导（M10）：薄膜 + 界面热阻 + 二维的氧化层 + 等温的硅。

在垂直于沟槽的截面 (x, z) 上解。沿沟槽方向（y）假设不变，所以热源是线源；对沿 y 无限长、灵敏度均匀的探测器，
点源的响应沿 y 积分以后就是线源的响应，过沟槽的比例两者相同。窄桥只有 1.3 μm 长，与热化长度相当，用到它上面只是估算。

- 薄膜：厚度方向温度均匀的一层，面内热导 s = κd (W/K)，可以分成若干段（器件、沟槽外侧的膜、沟槽里残留的膜）。
- 界面：薄膜与氧化层顶面之间的热导 G₁ (W/(m²·K))，取成使一整片膜的总热导等于项目里的 h_sub：
  1/h_sub = 1/G₁ + t_ox/κ_ox + 1/h_bottom。
- 氧化层：二维导热 κ_ox∇²T = 0；没有膜的地方顶面绝热；底面经界面热导 h_bottom 接到硅。
- 硅：等温的热沉（温度取 0）。h_bottom 默认无穷大（氧化层的底面直接是等温的）；取有限值时底面的温度可以升高，
  热在氧化层里横向走得更远。
- 所有温度都是相对浴温的升高；量都按沿 y 的单位长度计（功率 W/m，热导 W/(m·K)）。

参数的来源和范围见 docs/assumptions.md 第 8 节，全部 ASSUMED。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.special import erf


@dataclass(frozen=True)
class Segment:
    """顶面上的一段薄膜。sheet：面内热导 κd (W/K)；absorb：吸收针尖功率的比例；detect：算不算进信号。"""

    lo: float
    hi: float
    sheet: float
    absorb: float = 1.0
    detect: bool = False


def interface_conductance(h_total: float, t_ox: float, kappa_ox: float, h_bottom: float = np.inf) -> float:
    """薄膜与氧化层之间的界面热导 G₁，使一整片膜经界面、氧化层、氧化层与硅的界面到硅的总热导等于 h_total。"""
    r = 1.0 / h_total - t_ox / kappa_ox - 1.0 / h_bottom
    if r <= 0:
        raise ValueError(f"氧化层和它底面的界面的热阻 {t_ox / kappa_ox + 1.0 / h_bottom:.3g} 已经不小于总热阻 {1.0 / h_total:.3g}，薄膜一侧的界面热导取不出来")
    return 1.0 / r


def slab_decay_length(t_ox: float) -> float:
    """顶面绝热、底面等温的氧化层里，最低阶模式 cos(πz/2t)·exp(−πx/2t) 的横向衰减长度 2t/π。"""
    return 2.0 * t_ox / np.pi


def graded_grid(x_max: float, fine_half: float, dx_fine: float, growth: float = 1.15, dx_max: float = 50e-9) -> np.ndarray:
    """单元的边界：|x| < fine_half 内间距 dx_fine，往外按 growth 逐格放大到 dx_max，直到 ±x_max。关于 x = 0 对称。"""
    n = int(round(fine_half / dx_fine))
    edges = [k * dx_fine for k in range(n + 1)]
    dx = dx_fine
    while edges[-1] < x_max:
        dx = min(dx * growth, dx_max)
        edges.append(edges[-1] + dx)
    right = np.array(edges)
    return np.concatenate([-right[:0:-1], right])


@dataclass
class CrossSection:
    """一个截面：网格、薄膜的摆法、分解好的矩阵。"""

    segments: list
    t_ox: float
    kappa_ox: float
    h_total: float
    edges: np.ndarray                 # x 方向单元的边界
    dz: float
    h_bottom: float = np.inf          # 氧化层与硅之间的界面热导 (W/(m²·K))；无穷大 = 底面等温
    x: np.ndarray = field(init=False)
    dx: np.ndarray = field(init=False)

    def __post_init__(self):
        self.x = 0.5 * (self.edges[:-1] + self.edges[1:])
        self.dx = np.diff(self.edges)
        nx = len(self.x)
        self.nz = int(round(self.t_ox / self.dz))
        if abs(self.nz * self.dz - self.t_ox) > 1e-12:
            raise ValueError("氧化层厚度要是 dz 的整数倍")
        self.g1 = interface_conductance(self.h_total, self.t_ox, self.kappa_ox, self.h_bottom)
        # 每一列属于哪一段薄膜（−1 是没有膜）
        self.segment_of = np.full(nx, -1)
        for s, seg in enumerate(self.segments):
            inside = (self.x > seg.lo) & (self.x < seg.hi)
            if (self.segment_of[inside] >= 0).any():
                raise ValueError("薄膜的各段不能重叠")
            self.segment_of[inside] = s
        self.has_film = self.segment_of >= 0
        self.sheet = np.array([self.segments[s].sheet if s >= 0 else 0.0 for s in self.segment_of])
        self.absorb = np.array([self.segments[s].absorb if s >= 0 else 0.0 for s in self.segment_of])
        self.detect = np.array([self.segments[s].detect if s >= 0 else False for s in self.segment_of])
        self.film_index = np.full(nx, -1)
        self.film_index[self.has_film] = np.arange(self.has_film.sum())
        self.n_film = int(self.has_film.sum())
        self._assemble()

    # ------------------------------------------------------------ 矩阵
    def _oxide(self, i, j):
        return self.n_film + j * len(self.x) + i

    def _assemble(self):
        nx, nz, k = len(self.x), self.nz, self.kappa_ox
        rows, cols, vals = [], [], []
        diag = np.zeros(self.n_film + nx * nz)

        def link(a, b, g):
            rows.extend((a, b)); cols.extend((b, a)); vals.extend((-g, -g))
            diag[a] += g; diag[b] += g

        i = np.arange(nx)
        centre = 0.5 * (self.dx[:-1] + self.dx[1:])                 # 相邻两列中心的距离
        for j in range(nz):                                          # 氧化层里横向
            a, b = self._oxide(i[:-1], j), self._oxide(i[1:], j)
            g = k * self.dz / centre
            rows.extend(a); cols.extend(b); vals.extend(-g); rows.extend(b); cols.extend(a); vals.extend(-g)
            np.add.at(diag, a, g); np.add.at(diag, b, g)
        for j in range(nz - 1):                                      # 氧化层里竖向
            a, b = self._oxide(i, j), self._oxide(i, j + 1)
            g = k * self.dx / self.dz
            rows.extend(a); cols.extend(b); vals.extend(-g); rows.extend(b); cols.extend(a); vals.extend(-g)
            np.add.at(diag, a, g); np.add.at(diag, b, g)
        self.g_sink = self.dx / (0.5 * self.dz / k + 1.0 / self.h_bottom)   # 最底一层经半格氧化层和底面的界面到硅（等温，取 0）
        np.add.at(diag, self._oxide(i, nz - 1), self.g_sink)
        # 薄膜到氧化层顶层单元：界面热导与半格氧化层串联
        self.g_film_oxide = np.where(self.has_film, self.dx / (1.0 / self.g1 + 0.5 * self.dz / k), 0.0)
        for col in np.nonzero(self.has_film)[0]:
            link(self.film_index[col], self._oxide(col, 0), self.g_film_oxide[col])
        # 薄膜里横向：相邻两列都有膜才连；两段面内热导不同时按串联算
        for col in range(nx - 1):
            if self.has_film[col] and self.has_film[col + 1]:
                g = 1.0 / (0.5 * self.dx[col] / self.sheet[col] + 0.5 * self.dx[col + 1] / self.sheet[col + 1])
                link(self.film_index[col], self.film_index[col + 1], g)
        n = len(diag)
        matrix = sp.csc_matrix((np.concatenate([vals, diag]), (np.concatenate([rows, np.arange(n)]), np.concatenate([cols, np.arange(n)]))), shape=(n, n))
        self.matrix = matrix
        self.lu = splu(matrix)

    # ------------------------------------------------------------ 求解
    def solve(self, film_power):
        """film_power：每一列薄膜上沉积的功率 (W/m)，长度是列数（没有膜的列必须是 0）。返回 (薄膜温度，氧化层温度 (nz, nx))。"""
        film_power = np.asarray(film_power, float)
        if np.any(film_power[~self.has_film] != 0):
            raise ValueError("没有膜的列不能有热源")
        rhs = np.zeros(self.matrix.shape[0])
        rhs[: self.n_film] = film_power[self.has_film]
        sol = self.lu.solve(rhs)
        film = np.full(len(self.x), np.nan)
        film[self.has_film] = sol[: self.n_film]
        return film, sol[self.n_film:].reshape(self.nz, len(self.x))

    def heat_to_sink(self, oxide):
        """流进硅的总功率 (W/m)。稳态下应当等于薄膜上沉积的总功率。"""
        return float((self.g_sink * oxide[-1]).sum())

    def tip_weights(self, x0: float, radius: float):
        """针尖在 x0 处时各列吸收的功率（针尖总功率为 1）。

        线功率密度 exp(−(x−x0)²/a²)/(√π a)，与 thermal.tip_source 的面密度沿 y 积分一致；只有薄膜吸收，再乘各段的吸收比例。
        """
        share = 0.5 * (erf((self.edges[1:] - x0) / radius) - erf((self.edges[:-1] - x0) / radius))
        return share * self.absorb

    def detector_response(self):
        """各列薄膜上沉积单位功率时的信号：算进信号的各列的温度乘列宽之和（互易性：解一次就够）。"""
        rhs = np.zeros(self.matrix.shape[0])
        cols = np.nonzero(self.detect)[0]
        rhs[self.film_index[cols]] = self.dx[cols]
        sol = self.lu.solve(rhs)
        g = np.zeros(len(self.x))
        g[self.has_film] = sol[: self.n_film]
        return g

    def signal(self, positions, radius: float):
        """针尖在各个位置时的信号（针尖总功率为 1）：∫ 探测段上的薄膜温度 dx，单位 K·m/(W/m)。"""
        g = self.detector_response()
        return np.array([float(self.tip_weights(x0, radius) @ g) for x0 in np.atleast_1d(positions)])

    def two_port(self, col_a: int, col_b: int):
        """两个薄膜边缘之间的热学两端口导纳 Y (W/(m·K))：在各自的边缘列上加单位热流，量两处的温度，Y = Z⁻¹。

        −Y[0, 1] 是跨沟槽的等效热导；Y[0, 0] + Y[0, 1] 和 Y[1, 1] + Y[0, 1] 是两侧各自对浴的等效导纳（含边缘处氧化层的漏热）。
        """
        z = np.zeros((2, 2))
        for n, col in enumerate((col_a, col_b)):
            q = np.zeros(len(self.x)); q[col] = 1.0
            film, _ = self.solve(q)
            z[:, n] = film[col_a], film[col_b]
        return np.linalg.inv(z)


def bridge_section(width: float, trench: float, t_ox: float, sheet: float, h_total: float, kappa_ox: float, *,
                   outer_factor: float = 1.0, residual: float = 0.0, h_bottom: float = np.inf, x_max: float = 9e-6, dx: float = 5e-9,
                   dz: float = 5e-9, fine_half: float = 1.6e-6) -> CrossSection:
    """过窄桥的截面：外侧的膜 | 沟槽 | 窄桥（探测段）| 沟槽 | 外侧的膜。

    residual：沟槽里残留的膜的面内热导相对器件薄膜的比例（0 是刻透）；残留的膜不吸收针尖的功率（只看它传热）。
    """
    half = 0.5 * width
    segs = [Segment(-x_max - 1.0, -half - trench, sheet * outer_factor), Segment(-half, half, sheet, detect=True),
            Segment(half + trench, x_max + 1.0, sheet * outer_factor)]
    if residual > 0:
        segs += [Segment(-half - trench, -half, sheet * residual, absorb=0.0), Segment(half, half + trench, sheet * residual, absorb=0.0)]
    return CrossSection(segs, t_ox, kappa_ox, h_total, graded_grid(x_max, fine_half, dx), dz, h_bottom)


def lead_section(trench: float, t_ox: float, sheet: float, h_total: float, kappa_ox: float, *, outer_factor: float = 1.0,
                 residual: float = 0.0, h_bottom: float = np.inf, x_max: float = 9e-6, dx: float = 5e-9, dz: float = 5e-9,
                 fine_half: float = 1.6e-6) -> CrossSection:
    """过宽引线边缘的截面：外侧的膜 (x < −trench) | 沟槽 | 器件的膜 (x > 0，探测段)。"""
    segs = [Segment(-x_max - 1.0, -trench, sheet * outer_factor), Segment(0.0, x_max + 1.0, sheet, detect=True)]
    if residual > 0:
        segs.append(Segment(-trench, 0.0, sheet * residual, absorb=0.0))
    return CrossSection(segs, t_ox, kappa_ox, h_total, graded_grid(x_max, fine_half, dx), dz, h_bottom)


"""WP4 合成数据：随机 Tc 图、缺陷和噪声，以及 WP1 正向模型给出的多温度光电流图。

器件是 Fig. 2 的领结形（窄桥 + 两侧展宽段）。每个样本：
  1. 随机的局部转变温度 Tc(x, y) = 展宽段的平均值 + 桥区的整体偏移 + 平滑的随机起伏 + 若干缺陷（局部的 Tc 凹陷）；
  2. 在一组浴温下用 WP1 的电–热耦合模型求稳态，再用伴随法求整幅线性响应图（针尖在每个像素时的光电压）；
  3. 评估或训练时再加噪声（白噪声 + 逐行的偏移）。
所有随机分布的范围都是 ASSUMED，见 docs/assumptions.md 第 7 节。
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.ndimage import convolve1d, gaussian_filter

from ..coupling import response_map, sensitivity, solve
from ..electrical import sheet_conductance, solve_potential
from ..geometry import Geometry, bowtie_geometry
from ..params import Film
from ..thermal import healing_length, tip_kernel

STRESS_SEED = 77_000_000                     # 压力分布里每个样本的 β 用的随机数种子 = 样本的种子 + 这个数


@dataclass
class SynthConfig:
    """合成数据的设定（SI 单位）。区间都是均匀分布的上下限。"""

    h: float = 25e-9
    bridge_length: float = 1.30e-6
    bridge_width: float = 0.2e-6
    taper_slope: float = 0.6
    taper_length: float = 2.0e-6
    temperatures: tuple = tuple(np.round(np.arange(7.80, 8.561, 0.04), 3))   # 浴温序列 (K)
    bias_current: float = 10e-6
    tip_radius: float = 20e-9
    tip_power: float = 1e-9
    tc_lead: tuple = (8.30, 8.40)            # 展宽段的平均 Tc (K)
    bridge_offset: tuple = (-0.25, -0.05)    # 桥区平均 Tc 相对展宽段的偏移 (K)
    field_rms: tuple = (0.02, 0.06)          # 平滑随机起伏的方均根 (K)
    field_corr: tuple = (100e-9, 400e-9)     # 生成随机起伏用的高斯滤波宽度 σ (m)；自相关降到 1/e 的距离是 2σ
    n_defects: tuple = (0, 3)                # 缺陷个数（含两端）
    defect_depth: tuple = (0.15, 0.40)       # 缺陷中心的 Tc 降低量 (K)
    defect_radius: tuple = (50e-9, 120e-9)   # 缺陷的高斯半径 σ (m)
    defect_bridge_prob: float = 0.6          # 缺陷落在窄桥里的概率（其余落在展宽段）

    def geometry(self, tc_map=None):
        g = bowtie_geometry(self.h, self.bridge_length, self.bridge_width, self.taper_length, self.taper_slope, 0.0, 0.0)
        return g if tc_map is None else Geometry(self.h, g.mask, tc_map, g.region_map)


def random_tc(cfg: SynthConfig, rng, offset_half_length=None, offset_smooth=100e-9):
    """随机 Tc 图。返回 (tc_map, defect_mask, defects)。

    defect_mask：每个缺陷自己的 Tc 降低量超过其中心值一半的像素（半径 1.18σ 以内）的并集。
    defects：[(x, y, 深度, σ), …]，坐标以器件中心为原点 (m)。
    offset_half_length、offset_smooth：桥区偏移所在区域的半长（默认是窄桥的半长）和边界的高斯过渡宽度。
    训练数据里这两个量是固定的；改它们只用来检验方法对"桥区边界的位置和形状"的依赖。
    """
    g = cfg.geometry()
    ny, nx = g.mask.shape
    x, y = g.x - g.x.mean(), g.y - g.y.mean()
    X, Y = np.meshgrid(x, y)
    tc = np.full((ny, nx), rng.uniform(*cfg.tc_lead))
    # 桥区的整体偏移：区域边界用 100 nm 的高斯平滑过渡
    half = cfg.bridge_length / 2 if offset_half_length is None else offset_half_length
    tc += rng.uniform(*cfg.bridge_offset) * gaussian_filter((np.abs(X) < half).astype(float), offset_smooth / cfg.h)
    # 平滑的随机起伏：白噪声经高斯滤波（滤波核的 σ 取 field_corr），再把整片薄膜上的标准差归一到给定值；平均值没有扣掉
    corr = rng.uniform(*cfg.field_corr)
    f = gaussian_filter(rng.standard_normal((ny, nx)), corr / cfg.h, mode="reflect")
    tc += rng.uniform(*cfg.field_rms) * f / f[g.mask].std()
    mask, defects = np.zeros((ny, nx), bool), []
    film = np.argwhere(g.mask)
    in_bridge = np.abs(X[g.mask]) < cfg.bridge_length / 2
    for _ in range(rng.integers(cfg.n_defects[0], cfg.n_defects[1] + 1)):
        pool = film[in_bridge] if rng.random() < cfg.defect_bridge_prob else film[~in_bridge]
        j, i = pool[rng.integers(len(pool))]
        depth, sig = rng.uniform(*cfg.defect_depth), rng.uniform(*cfg.defect_radius)
        r2 = (X - x[i]) ** 2 + (Y - y[j]) ** 2
        tc -= depth * np.exp(-r2 / (2 * sig**2))
        mask |= r2 < 2 * np.log(2) * sig**2
        defects.append((float(x[i]), float(y[j]), float(depth), float(sig)))
    return tc, mask & g.mask, defects


def stress_beta(seed) -> float:
    """压力分布里第 seed 个样本的 β（0–1 均匀）。"""
    return float(np.random.default_rng(int(seed) + STRESS_SEED).uniform(0.0, 1.0))


def stress_factor(geom, beta: float) -> np.ndarray:
    """压力分布（M11，ASSUMED）给各薄膜单元的灵敏度乘的数：(|j|²)^(−β/2)，|j|² 是窄桥里归一成 1 的权重，大于 1 的地方（桥端的内角）按 1 算。

    原来的合成数据里单元灵敏度随宽度按 |j|² 衰减；乘上这个数以后按 |j|^(2−β) 衰减，窄桥里不变。只是稳健性检验用的假设，
    不是对器件的判断。β = 0 时处处是 1。
    """
    from .baselines import current_weight
    return np.minimum(current_weight(geom), 1.0) ** (-0.5 * float(beta))


def forward_stack(geom, film: Film, temperatures, bias_current, tip_radius, tip_power=1.0, cell_factor=None):
    """各浴温下的线性响应图，(N_T, ny, nx)，单位 V（tip_power = 1 时是 V/W）。

    cell_factor（各薄膜单元一个数 f，只在 M11 的压力分布里用）：给了以后，把单元灵敏度 w̃ = M̃·G 乘上 f，再做热扩散和针尖卷积，
    S = K·M̃⁻¹·(f·M̃·G)；G 是伴随法给出的各单元吸收单位功率时的信号，M̃ = I + (L_th/h)²·L 用薄膜自己的热化长度。
    默认 None：原来的写法，结果逐位不变。

    薄膜之外、针尖核够得着的像素（离薄膜边缘约 5 个像素以内）也有信号：针尖在薄膜旁边时仍有一部分功率落在薄膜上，
    紧邻边缘处可达整叠图最大值的约 20%。这里的方法都不使用这些像素。

    每个温度：先用不含自热的电学线性解作初值，再用 WP1 的牛顿迭代求电–热自洽稳态，最后用伴随法求响应图。
    """
    out = np.zeros((len(temperatures), *geom.mask.shape))
    if cell_factor is not None:
        M = (sp.identity(geom.n) + (healing_length(film) / geom.h) ** 2 * geom.L).tocsc()
        lu, kernel = spla.splu(M), tip_kernel(geom.h, tip_radius)
    for k, T in enumerate(temperatures):
        s, _ = sheet_conductance(np.full(geom.n, float(T)), geom.rt, film)
        phi, V, _ = solve_potential(geom, s, current=bias_current)
        sol = solve(geom, film, float(T), "current", bias_current, x0=np.r_[phi, np.full(geom.n, float(T)), V],
                    max_dT=1.0, max_dF=0.25, max_iter=60)
        if cell_factor is None:
            out[k] = tip_power * response_map(sol, geom, film, tip_radius)
        else:
            G = geom.to_grid(lu.solve(cell_factor * (M @ sensitivity(sol, geom, film))), fill=0.0)
            out[k] = tip_power * convolve1d(convolve1d(G, kernel, axis=0, mode="constant"), kernel, axis=1, mode="constant")
    return out


def make_sample(seed, cfg: SynthConfig, film: Film, stress=False, **tc_options):
    """一个无噪声的样本。返回字典：tc、defect_mask、defects、stack（V）。tc_options 传给 random_tc。

    stack 是线性响应（V/W）乘以 cfg.tip_power，不是该功率下的非线性解。
    stress = True（M11 的压力分布，ASSUMED）：Tc 图的取法不变，各单元的灵敏度另乘 stress_factor（β 由种子定，见 stress_beta）。
    """
    rng = np.random.default_rng(seed)
    tc, mask, defects = random_tc(cfg, rng, **tc_options)
    geom = cfg.geometry(tc)
    factor = stress_factor(geom, stress_beta(seed)) if stress else None
    stack = forward_stack(geom, film, cfg.temperatures, cfg.bias_current, cfg.tip_radius, cfg.tip_power, cell_factor=factor)
    return {"tc": tc.astype(np.float32), "defect_mask": mask, "defects": defects, "stack": stack.astype(np.float32)}


def add_noise(stack, snr, rng, line_fraction=0.5, ref=None):
    """给无噪声的图加噪声。snr = 参考信号 / 白噪声的标准差。

    参考信号 ref 默认是这叠图的最大值。只取一部分温度做实验时，把 ref 设成完整温度序列的最大值，
    这样"信噪比"在温度点多少不同的情形之间指的是同样大小的噪声。
    另加逐行的偏移（扫描的慢轴方向，每个温度、每一行一个随机常数），标准差是白噪声的 line_fraction 倍。
    返回 (带噪声的图, 白噪声的标准差)。
    """
    sigma = float(np.abs(stack).max() if ref is None else ref) / snr
    noisy = stack + sigma * rng.standard_normal(stack.shape)
    noisy = noisy + line_fraction * sigma * rng.standard_normal((*stack.shape[:2], 1))
    return noisy.astype(np.float32), sigma


def wp4_film(cfg_all: dict, transition_width=0.02, rho_n=6.98e-8) -> Film:
    """WP4 用的薄膜：电阻率取 M2 在桥长 1.2 μm 下的桥区校准值（方块电阻 1.40 Ω；桥长改成 1.30 μm 后有意不改，D82），局部转变宽度 transition_width；
    其余（膜厚、到衬底的传热系数等）沿用 WP1 的默认值，导热系数由 Wiedemann–Franz 给出。"""
    from ..params import make_film
    film = dataclasses.replace(make_film(cfg_all), rho_n=rho_n, transition_width=transition_width, kappa=None)
    film.__post_init__()
    return film

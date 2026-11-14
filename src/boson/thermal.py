"""热学：薄膜横向导热 + 向衬底散热 + 针尖局部热源。

厚度平均的稳态方程：κd·∇²T − h_sub·(T − T_bath) + q = 0，q 为面功率密度 (W/m²)。
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.special import erf


def healing_length(film) -> float:
    """横向热扩散（热化）长度 L_th = sqrt(κd / h_sub) (m)。"""
    return float(np.sqrt(film.kappa * film.thickness / film.h_sub))


def time_constant(film) -> float:
    """薄膜向衬底散热的热响应时间 τ = c_v·d / h_sub (s)，用于检查准静态假设。"""
    return film.c_v * film.thickness / film.h_sub


def _cell_weights(centers, x0, h, radius):
    """一维高斯 exp(−x²/a²)/(a√π) 在各单元内的积分（精确，用 erf）。"""
    return 0.5 * (erf((centers + h / 2 - x0) / radius) - erf((centers - h / 2 - x0) / radius))


def tip_kernel(h: float, radius: float) -> np.ndarray:
    """针尖位于单元中心时的一维权重核（截断到 ±4a 以外）。"""
    m = int(np.ceil(4 * radius / h)) + 1
    return _cell_weights(np.arange(-m, m + 1) * h, 0.0, h, radius)


def tip_source(geom, x0, y0, radius, power) -> np.ndarray:
    """针尖热源在各薄膜单元上的功率 (W)。

    面功率密度 q = P/(πa²)·exp(−r²/a²)；落在薄膜之外的部分不计入（ASSUMED：只有薄膜吸收）。
    """
    wx = _cell_weights(geom.x, x0, geom.h, radius)
    wy = _cell_weights(geom.y, y0, geom.h, radius)
    return power * np.outer(wy, wx)[geom.mask]


def solve_temperature(geom, film, T_bath, Q) -> np.ndarray:
    """给定各单元热功率 Q (W) 的纯热学线性解（κ 为常数）。返回 T (K)。"""
    M = film.kappa * film.thickness * geom.L + film.h_sub * geom.h**2 * sp.identity(geom.n)
    return T_bath + spla.spsolve(M.tocsc(), Q)

"""电学：R(T) 材料模型与薄膜电流连续方程 ∇·(σ_s ∇φ) = 0。

σ_s = d/ρ(T) 是面电导 (S)。网格 dx = dy，所以相邻单元之间的面电导数值上等于 σ_s。
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.special import expit


def resistivity(T, tc, film):
    """ρ(T) = ρ_n·[ε + (1−ε)·f]，f = 1/(1+exp(−(T−Tc)/w))。返回 (ρ, dρ/dT)。

    ε 是超导态电阻率下限，避免 σ→∞ 的数值奇异；函数形状是 ASSUMED。
    """
    f = expit((T - tc) / film.transition_width)
    rho = film.rho_n * (film.rho_floor + (1 - film.rho_floor) * f)
    drho = film.rho_n * (1 - film.rho_floor) * f * (1 - f) / film.transition_width
    return rho, drho


def sheet_conductance(T, tc, film):
    """面电导 σ_s = d/ρ 及其对温度的导数。"""
    rho, drho = resistivity(T, tc, film)
    return film.thickness / rho, -film.thickness * drho / rho**2


def face_conductance(s, geom):
    """相邻单元取调和平均（两个半单元电阻串联）。返回 g, ∂g/∂s_a, ∂g/∂s_b。"""
    sa, sb = s[geom.a], s[geom.b]
    return 2 * sa * sb / (sa + sb), 2 * sb**2 / (sa + sb) ** 2, 2 * sa**2 / (sa + sb) ** 2


def contact_conductance(s, geom):
    """接触单元中心到电极的半单元电导 2σ_s；其余单元为 0。返回 (c_L, c_R)。"""
    cL, cR = np.zeros(geom.n), np.zeros(geom.n)
    cL[geom.left] = 2 * s[geom.left]
    cR[geom.right] = 2 * s[geom.right]
    return cL, cR


def solve_potential(geom, s, current=None, voltage=None):
    """给定面电导 s 的纯电学线性解（不含自热）。返回 (φ, V, I)。"""
    g, _, _ = face_conductance(s, geom)
    cL, cR = contact_conductance(s, geom)
    M = geom.D.T @ sp.diags(g) @ geom.D + sp.diags(cL + cR)
    u = spla.spsolve(M.tocsc(), cL)     # 左电极加 1 V 时的电势分布
    G = np.sum(cL * (1 - u))            # 器件总电导 (S)
    V = voltage if current is None else current / G
    return V * u, V, V * G

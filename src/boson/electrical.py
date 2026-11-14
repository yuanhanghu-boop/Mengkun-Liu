"""电学：R(T) 材料模型与薄膜电流连续方程 ∇·(σ_s ∇φ) = 0。

σ_s = d/ρ(T) 是面电导 (S)。网格 dx = dy，所以相邻单元之间的面电导数值上等于 σ_s。
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.special import expit


class LogisticSumLaw:
    """按区域给出转变函数 F(T) = Σ_k a_k/(1+exp(−(T−T_k)/w_k))。

    用于把数字化 R(T) 的拟合结果分配给各区域（见 rt_fit.py）。
    components = {区域编号: [(a_k, T_k, w_k), ...]}。Σ a_k 是该区域正常态电阻率
    相对 film.rho_n 的比值（通常为 1）。
    """

    def __init__(self, region, components):
        self.sel = {rid: region == rid for rid in components}
        self.comp = {rid: np.array(c, float) for rid, c in components.items()}

    def __call__(self, T):
        F, dF = np.zeros(T.shape), np.zeros(T.shape)
        for rid, sel in self.sel.items():
            a, tk, wk = self.comp[rid].T
            f = expit((T[sel][:, None] - tk) / wk)
            F[sel], dF[sel] = f @ a, (f * (1 - f) / wk) @ a
        return F, dF


def resistivity(T, rt, film):
    """ρ(T) = ρ_n·[ε + (1−ε)·F(T)]。返回 (ρ, dρ/dT)。

    rt 是每个单元的 Tc（此时 F 为单个 logistic，宽度 film.transition_width），
    或者是一个可调用的转变律（如 LogisticSumLaw），返回 (F, dF/dT)。
    ε 是超导态电阻率下限，避免 σ→∞ 的数值奇异。
    """
    if callable(rt):
        f, df = rt(np.asarray(T, float))
    else:
        f = expit((T - rt) / film.transition_width)
        df = f * (1 - f) / film.transition_width
    rho = film.rho_n * (film.rho_floor + (1 - film.rho_floor) * f)
    return rho, film.rho_n * (1 - film.rho_floor) * df


def sheet_conductance(T, rt, film):
    """面电导 σ_s = d/ρ 及其对温度的导数。"""
    rho, drho = resistivity(T, rt, film)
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

"""电–热耦合：牛顿法求自洽稳态；伴随法一次求出整幅线性响应图。

未知量 x = [φ (n), T (n), V]，V 是左电极电压。残差：
  F_φ：流入每个单元的净电流 = 0
  F_T：导热 + 焦耳热 + 针尖热源 − 向衬底散热 = 0
  F_V：恒流时 总电流 − I_bias = 0；恒压时 V − V_bias = 0
推导见 docs/physics_notes.md。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.ndimage import convolve1d

from .electrical import contact_conductance, face_conductance, resistivity, sheet_conductance
from .thermal import tip_kernel


@dataclass
class Solution:
    x: np.ndarray           # [φ, T, V]
    n: int
    mode: str               # "current" 或 "voltage"
    I: float                # 总电流 (A)
    q_joule: np.ndarray     # 各单元焦耳功率 (W)
    J: sp.csc_matrix        # 收敛态的雅可比矩阵
    iterations: int

    @property
    def phi(self):
        return self.x[: self.n]

    @property
    def T(self):
        return self.x[self.n: 2 * self.n]

    @property
    def V(self):
        return float(self.x[-1])

    @property
    def signal(self):
        """被测量：恒流时是器件电压 V，恒压时是电流 I。"""
        return self.V if self.mode == "current" else self.I


def residual_jacobian(x, geom, film, T_bath, mode, value, Q):
    """返回 (F, J, I, q_joule)。"""
    n, D, A = geom.n, geom.D, geom.A
    phi, T, V = x[:n], x[n:2 * n], x[-1]
    s, ds = sheet_conductance(T, geom.rt, film)
    g, dg_a, dg_b = face_conductance(s, geom)
    cL, cR = contact_conductance(s, geom)
    dcL, dcR = contact_conductance(ds, geom)
    u = D @ phi                 # 每个面两侧的电势差
    vL = V - phi                # 到左电极的电势差（只在接触单元起作用）
    K = film.kappa * film.thickness
    hA = film.h_sub * geom.h**2

    # 焦耳热：内部面的耗散 g·u² 两侧各分一半，接触半单元的耗散全归本单元
    q_joule = 0.5 * (A.T @ (g * u**2)) + cL * vL**2 + cR * phi**2
    I = float(np.sum(cL * vL))
    F = np.r_[
        -(D.T @ (g * u)) + cL * vL - cR * phi,
        -K * (geom.L @ T) + q_joule - hA * (T - T_bath) + Q,
        I - value if mode == "current" else V - value,
    ]

    nf = g.size
    rows = np.arange(nf)
    # Gt[f, k] = ∂g_f/∂T_k
    Gt = sp.csr_matrix(
        (np.r_[dg_a * ds[geom.a], dg_b * ds[geom.b]], (np.r_[rows, rows], np.r_[geom.a, geom.b])),
        shape=(nf, n),
    )
    dg, col = sp.diags, lambda v: sp.csr_matrix(v[:, None])
    J_pp = -(D.T @ dg(g) @ D) - dg(cL + cR)
    J_pT = -(D.T @ dg(u) @ Gt) + dg(dcL * vL - dcR * phi)
    J_Tp = A.T @ dg(g * u) @ D + dg(-2 * cL * vL + 2 * cR * phi)
    J_TT = (-K * geom.L - hA * sp.identity(n) + 0.5 * (A.T @ dg(u**2) @ Gt)
            + dg(dcL * vL**2 + dcR * phi**2))
    if mode == "current":
        last = [col(-cL).T, col(dcL * vL).T, sp.csr_matrix([[cL.sum()]])]
    else:
        last = [sp.csr_matrix((1, n)), sp.csr_matrix((1, n)), sp.csr_matrix([[1.0]])]
    J = sp.bmat([[J_pp, J_pT, col(cL)], [J_Tp, J_TT, col(2 * cL * vL)], last], format="csc")
    return F, J, I, q_joule


def solve(geom, film, T_bath, mode="current", value=0.0, Q=None, x0=None,
          tol=1e-9, max_iter=100, max_dT=0.1, max_dF=None) -> Solution:
    """牛顿迭代到自洽稳态。

    max_dT 限制单步温度修正 (K)。max_dF 不为 None 时，再限制单步内任何单元的 ρ/ρ_n 变化
    不超过 max_dF：转变很陡时，牛顿法的线性化看不到"下一步会跨过转变"，直接走整步会发散；
    这个限制只约束正在跨越转变的单元，对远离转变的大幅温升（如正常态自热）没有影响。
    收敛判据：整步牛顿修正 |δT| < tol K，且 |δφ|、|δV| 相对小于 tol。
    """
    n = geom.n
    Q = np.zeros(n) if Q is None else Q
    x = np.r_[np.zeros(n), np.full(n, float(T_bath)), 0.0] if x0 is None else x0.copy()
    frac = lambda T: resistivity(T, geom.rt, film)[0] / film.rho_n
    for it in range(1, max_iter + 1):
        F, J, _, _ = residual_jacobian(x, geom, film, T_bath, mode, value, Q)
        dx = spla.splu(J).solve(-F)
        dT = np.abs(dx[n:2 * n]).max()
        scale = min(1.0, max_dT / max(dT, 1e-300))
        if max_dF is not None:
            f0 = frac(x[n:2 * n])
            while np.abs(frac(x[n:2 * n] + scale * dx[n:2 * n]) - f0).max() > max_dF and scale > 1e-6:
                scale *= 0.5
        x = x + scale * dx
        v_ref = max(np.abs(x[:n]).max(), abs(x[-1]), 1e-30)
        if scale == 1.0 and dT < tol and max(np.abs(dx[:n]).max(), abs(dx[-1])) < tol * v_ref:
            break
    else:
        raise RuntimeError(f"牛顿迭代在 {max_iter} 步内未收敛")
    _, J, I, q_joule = residual_jacobian(x, geom, film, T_bath, mode, value, Q)
    return Solution(x, n, mode, I, q_joule, J, it)


def energy_audit(sol, geom, film, T_bath, Q=None) -> dict:
    """能量守恒检查：电功率 = 焦耳热；焦耳热 + 针尖功率 = 传给衬底的功率。"""
    p_elec, p_joule = sol.I * sol.V, float(sol.q_joule.sum())
    p_tip = 0.0 if Q is None else float(Q.sum())
    p_sub = film.h_sub * geom.h**2 * float(np.sum(sol.T - T_bath))
    return {
        "P_elec": p_elec, "P_joule": p_joule, "P_tip": p_tip, "P_sub": p_sub,
        "err_elec": abs(p_elec - p_joule) / max(abs(p_elec), 1e-300),
        "err_therm": abs(p_joule + p_tip - p_sub) / max(abs(p_sub), 1e-300),
    }


def sensitivity(sol, geom, film) -> np.ndarray:
    """伴随法：每个薄膜单元吸收单位功率引起的信号变化（恒流 V/W，恒压 A/W）。

    推导：J·δx = −δF，δF 只在热学方程上有 δQ；信号 δS = cᵀδx = −λ_T·δQ，
    其中 Jᵀλ = c，c = ∂S/∂x。所以只需一次转置求解。
    """
    n = sol.n
    c = np.zeros(2 * n + 1)
    if sol.mode == "current":
        c[-1] = 1.0
    else:
        s, ds = sheet_conductance(sol.T, geom.rt, film)
        cL, _ = contact_conductance(s, geom)
        dcL, _ = contact_conductance(ds, geom)
        c[:n], c[n:2 * n], c[-1] = -cL, dcL * (sol.V - sol.phi), cL.sum()
    return -spla.splu(sol.J).solve(c, trans="T")[n:2 * n]


def response_map(sol, geom, film, tip_radius) -> np.ndarray:
    """线性响应图：针尖位于每个单元中心时，单位吸收功率引起的信号变化，(ny, nx) 数组。

    等于单元灵敏度与针尖高斯核的卷积；薄膜外的单元灵敏度为 0。
    """
    G = geom.to_grid(sensitivity(sol, geom, film), fill=0.0)
    k = tip_kernel(geom.h, tip_radius)
    return convolve1d(convolve1d(G, k, axis=0, mode="constant"), k, axis=1, mode="constant")


def loop_gain(sol, geom, film, G=None):
    """电–热回路增益 L 和均匀加热响应 dV/dT_bath（恒流偏置）。返回 (L, dV/dT_bath)。

    开环响应：温度均匀升高 1 K、不考虑焦耳热反馈时的电压变化（只解电学子系统）。
    闭环响应：完整耦合解的 dV/dT_bath = h_sub·h²·Σ(单元灵敏度)。
    两者满足 闭环 = 开环/(1 − L)；L → 1 时闭环响应发散，即恒流偏置下热失控。
    集总模型里 L = I²·(dR/dT)/G。G 是已算好的单元灵敏度（可选，省一次求解）。
    """
    n = sol.n
    J = sol.J.tocsr()
    e, t = np.r_[np.arange(n), 2 * n], np.arange(n, 2 * n)
    c = np.zeros(n + 1)
    c[-1] = 1.0
    lam = spla.splu(J[e][:, e].T.tocsc()).solve(c)
    s_open = -lam @ (J[e][:, t] @ np.ones(n))
    G = sensitivity(sol, geom, film) if G is None else G
    s_closed = film.h_sub * geom.h**2 * G.sum()
    return (1 - s_open / s_closed if abs(s_closed) > 1e-30 else 0.0), float(s_closed)

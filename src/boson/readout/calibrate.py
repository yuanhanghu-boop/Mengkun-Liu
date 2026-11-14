"""由 WP1 的二维模型确定集总模型的参数。"""
from __future__ import annotations

import numpy as np

from ..coupling import loop_gain, sensitivity, solve
from ..critical import biased
from ..devices import fig4_device
from ..rt_fit import region_squares
from ..thermal import time_constant
from .lumped import LumpedBridge

SOLVE_KW = dict(max_dT=1.0, max_dF=0.25, max_iter=60)


def loop_gain_2d(dev, T, fracs):
    """二维模型在浴温 T 下沿偏置（I/I_c 取 fracs）扫描，返回回路增益的最大值和各点 (I, R, L)。"""
    g0, film = dev["geom"], dev["film"]
    Ic = dev["beta_Ic"] * (dev["tc"] - T)
    rows, x0, I_prev = [], None, None
    for f in fracs:
        I = f * Ic
        g = biased(g0, dev["law"], dev["pattern"], I, film, dev["beta_j"])
        if x0 is not None:
            x0 = x0.copy()
            x0[:g.n] *= I / I_prev
            x0[-1] *= I / I_prev
        s = solve(g, film, T, "current", I, x0=x0, **SOLVE_KW)
        L, _ = loop_gain(s, g, film, sensitivity(s, g, film))
        rows.append((I, s.V / I, L))
        x0, I_prev = s.x, I
    rows = np.array(rows)
    return float(rows[:, 2].max()), rows


def lumped_from_2d(cfg, T_ref=8.33, fracs=np.linspace(0.8, 1.05, 26), **device_kw):
    """集总参数：R_n 取桥区正常态电阻；G 调到使集总模型在 T_ref 的最大回路增益等于二维模型的。

    C = G × 薄膜热时间常数（c_v·d/h_sub），即假设热沉通道是向衬底散热。
    返回 (LumpedBridge, 信息字典)。
    """
    dev = fig4_device(cfg, **device_kw)
    film = dev["film"]
    R_n = region_squares(dev["geom"], 1) * film.rho_n / film.thickness
    L2d, rows = loop_gain_2d(dev, T_ref, fracs)
    width = dev["law"].width
    lump = LumpedBridge(R_n=R_n, tc=dev["tc"], width=width, beta_I=dev["beta_Ic"], G=1e-7,
                        C=1e-7 * time_constant(film))
    fr = np.linspace(0.05, 0.95, 91)
    for _ in range(50):                               # 不动点迭代：G ← G·L_集总/L_二维
        Lmax = max(lump.loop_gain(*lump.operating_point(T_ref, f)) for f in fr)
        G = lump.G * Lmax / L2d
        lump.G, lump.C = G, G * time_constant(film)
        if abs(Lmax / L2d - 1) < 1e-6:
            break
    return lump, {"T_ref_K": T_ref, "L_max_2d": L2d, "R_n_ohm": R_n, "G_W_per_K": lump.G,
                  "rho_ohm_m": film.rho_n, "sheet_resistance_ohm": film.rho_n / film.thickness,
                  "tau_ns": lump.tau * 1e9, "sweep": rows.tolist()}

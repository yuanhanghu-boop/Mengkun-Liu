"""由 WP1 的二维模型确定集总模型的参数。"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import minimize_scalar

from ..coupling import loop_gain, sensitivity, solve
from ..critical import biased
from ..devices import fig4_device
from ..rt_fit import region_squares
from ..thermal import time_constant
from .lumped import LumpedBridge

SOLVE_KW = dict(max_dT=1.0, max_dF=0.25, max_iter=60)


def loop_gain_2d(dev, T, fracs, refine=True):
    """二维模型在浴温 T 下沿偏置（I/I_c 取 fracs）扫描回路增益。

    返回 (最大回路增益, 取到最大值的 I/I_c, 各扫描点 (I, R, L))。回路增益随偏置的峰在接近
    失控时很窄，所以粗扫之后在最大点两侧一个步长内再做一维寻优（refine）。
    某个偏置点不收敛（电热双稳的折返点附近）时记 NaN。
    """
    g0, film = dev["geom"], dev["film"]
    Ic = dev["beta_Ic"] * (dev["tc"] - T)

    def point(f, x0=None, f0=None):
        I = f * Ic
        g = biased(g0, dev["law"], dev["pattern"], I, film, dev["beta_j"])
        if x0 is not None:
            x0 = x0.copy()
            x0[:g.n] *= f / f0
            x0[-1] *= f / f0
        s = solve(g, film, T, "current", I, x0=x0, **SOLVE_KW)
        return s, loop_gain(s, g, film, sensitivity(s, g, film))[0]

    rows, xs, x0, f0 = [], [], None, None
    for f in fracs:
        try:
            s, L = point(f, x0, f0)
        except RuntimeError:
            rows.append((f * Ic, np.nan, np.nan))
            xs.append(None)
            x0 = None
            continue
        rows.append((f * Ic, s.V / s.I, L))
        xs.append(s.x)
        x0, f0 = s.x, f
    rows = np.array(rows)
    k = int(np.nanargmax(rows[:, 2]))
    L_max, f_max = float(rows[k, 2]), float(fracs[k])
    if refine and 0 < k < len(fracs) - 1 and xs[k - 1] is not None and xs[k + 1] is not None:
        def neg(f):
            try:
                return -point(f, xs[k], fracs[k])[1]
            except RuntimeError:
                return 0.0
        res = minimize_scalar(neg, bounds=(fracs[k - 1], fracs[k + 1]), method="bounded",
                              options={"xatol": 1e-4 * (fracs[k + 1] - fracs[k - 1])})
        if -res.fun > L_max:
            L_max, f_max = float(-res.fun), float(res.x)
    return L_max, f_max, rows


def bridge_time_constant(dev) -> float:
    """桥区的热响应时间 (s)：桥上均匀加热的阶跃响应的一阶矩时间。

    线性热学问题 M·dθ/dt = q − K·θ（M = c_v·d·h²，K = 导热 + 向衬底散热）。桥区平均温升
    趋近稳态的一阶矩时间是 ⟨K⁻¹·M·K⁻¹·q⟩/⟨K⁻¹·q⟩，⟨·⟩ 是对桥区取平均。全片均匀加热时
    它退化为薄膜热时间常数 c_v·d/h_sub；桥区还能向两侧展宽段横向导热，所以更快。
    """
    g, film = dev["geom"], dev["film"]
    K = (film.kappa * film.thickness * g.L + film.h_sub * g.h**2 * sp.identity(g.n)).tocsc()
    lu = spla.splu(K)
    bridge = g.region == 1
    th1 = lu.solve(bridge.astype(float))
    th2 = lu.solve(film.c_v * film.thickness * g.h**2 * th1)
    return float(th2[bridge].mean() / th1[bridge].mean())


def lumped_from_2d(cfg, T_ref=None, fracs=np.linspace(0.6, 1.05, 46), **device_kw):
    """集总参数：R_n 取桥区正常态电阻；G 调到使集总模型在 T_ref 的最大回路增益等于二维模型的；
    C = G × 桥区热响应时间（由二维线性热学问题算出）。返回 (LumpedBridge, 信息字典)。

    T_ref 不给时取 params/default.yaml 的 fig4_device.check_temperature（M3 的检验温度）。
    标定温度上二维模型的偏置扫描必须连续，回路增益的最大值必须落在 fracs 的内部，否则报错：
    最大值在边上时得到的 G 是错的，而且不会有别的迹象。
    """
    T_ref = float(cfg["fig4_device"]["check_temperature"]) if T_ref is None else T_ref
    dev = fig4_device(cfg, **device_kw)
    film = dev["film"]
    R_n = region_squares(dev["geom"], 1) * film.rho_n / film.thickness
    L2d, f2d, rows = loop_gain_2d(dev, T_ref, fracs)
    if np.isnan(rows[:, 2]).any():
        raise RuntimeError(f"二维模型在 T_ref = {T_ref} K 的偏置扫描中有不收敛的点；请选更高的标定温度")
    if not fracs[0] < f2d < fracs[-1]:
        raise RuntimeError(f"二维模型在 T_ref = {T_ref} K 的回路增益最大值落在偏置扫描范围的边上（I/I_c = {f2d:.3f}）；请放宽 fracs")
    tau = bridge_time_constant(dev)
    lump = LumpedBridge(R_n=R_n, tc=dev["tc"], width=dev["law"].width, beta_I=dev["beta_Ic"], G=1e-7, C=1e-7 * tau)
    fr = np.linspace(0.05, 0.95, 91)
    for _ in range(50):                               # 不动点迭代：G ← G·L_集总/L_二维
        Lmax = max(lump.loop_gain(*lump.operating_point(T_ref, f)) for f in fr)
        G = lump.G * Lmax / L2d
        lump.G, lump.C = G, G * tau
        if abs(Lmax / L2d - 1) < 1e-6:
            break
    return lump, {"T_ref_K": T_ref, "L_max_2d": L2d, "bias_over_Ic_at_L_max_2d": f2d, "R_n_ohm": R_n,
                  "G_W_per_K": lump.G, "rho_ohm_m": film.rho_n, "sheet_resistance_ohm": film.rho_n / film.thickness,
                  "tau_bridge_ns": tau * 1e9, "tau_film_ns": time_constant(film) * 1e9, "sweep": rows.tolist()}

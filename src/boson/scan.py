"""针尖扫描：逐点解完整非线性问题，得到大功率下的信号图。

器件关于中心左右、上下镜像对称，信号图也对称，所以只算四分之一。
"""
from __future__ import annotations

import numpy as np

from .coupling import solve
from .thermal import tip_source


def quarter_points(geom, pitch, half_x, half_y):
    """四分之一扫描窗口内的针尖位置（相对器件中心的偏移，m）。"""
    xs = np.arange(pitch / 2, half_x, pitch)
    ys = np.arange(pitch / 2, half_y, pitch)
    return xs, ys


def nonlinear_scan(geom, film, T_bath, mode, value, radius, power, xs, ys, base=None, max_dT=0.1):
    """针尖在 (ys × xs) 各点时的信号变化（完整非线性解 − 基态）。离薄膜超过 3a 的点记 0。"""
    base = solve(geom, film, T_bath, mode, value) if base is None else base
    x0, y0 = geom.nx * geom.h / 2, geom.ny * geom.h / 2
    out = np.zeros((len(ys), len(xs)))
    for j, dy in enumerate(ys):
        for i, dx in enumerate(xs):
            Q = tip_source(geom, x0 + dx, y0 + dy, radius, power)
            if Q.sum() < 1e-3 * power:
                continue
            on = solve(geom, film, T_bath, mode, value, Q=Q, x0=base.x, max_dT=max_dT)
            out[j, i] = on.signal - base.signal
    return out


def response_curve(geom, film, T_bath, mode, value, radius, powers, dx, dy, base, **solve_kw):
    """针尖固定在距器件中心 (dx, dy) 处，吸收功率取 powers 各值时的信号变化。

    powers 要从小到大排列；每一级用上一级的解作初值。solve_kw 传给 solve。
    """
    Q1 = tip_source(geom, geom.nx * geom.h / 2 + dx, geom.ny * geom.h / 2 + dy, radius, 1.0)
    out, x_prev = [], base.x
    for p in powers:
        if p == 0:
            out.append(0.0)
            continue
        on = solve(geom, film, T_bath, mode, value, Q=p * Q1, x0=x_prev, **solve_kw)
        x_prev = on.x
        out.append(on.signal - base.signal)
    return np.array(out)

#!/usr/bin/env python
"""M1 入口：简化几何上的二维稳态电–热模型，输出一个温度点的模拟光电压图。

用法：python scripts/run_m1.py            （约 1–2 分钟）
      python scripts/run_m1.py --skip-fine （跳过最细网格，更快）
输出：figures/m1_overview.png、reports/m1_results.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import k0

from boson.coupling import energy_audit, response_map, sensitivity, solve
from boson.electrical import sheet_conductance, solve_potential
from boson.geometry import bridge_geometry
from boson.params import load_config, make_film
from boson.thermal import healing_length, time_constant, tip_source

TIP_PERIOD = 20e-6  # 针尖振动周期 (s)，Ω ≈ 50 kHz（SI 1）


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-fine", action="store_true", help="网格收敛不算 12.5 nm")
    args = ap.parse_args()
    t0 = time.time()

    cfg = load_config()
    film = make_film(cfg)
    gcfg = {k: float(v) for k, v in cfg["geometry"].items()}
    mode, value = cfg["bias"]["mode"], float(cfg["bias"]["value"])
    T_bath = float(cfg["bath_temperature"])
    a_tip, P = float(cfg["tip"]["radius"]), float(cfg["tip"]["power"])

    def build(h):
        return bridge_geometry(h, gcfg["pad_length"], gcfg["pad_width"], gcfg["bridge_length"],
                               gcfg["bridge_width"], film.tc_bulk, film.tc_bridge)

    # ---- 1. 基态（无针尖）与线性响应图 ----
    geom = build(gcfg["h"])
    h = geom.h
    base = solve(geom, film, T_bath, mode, value)
    resp = response_map(base, geom, film, a_tip)      # V/W
    dV = P * resp
    jc, ic = geom.ny // 2, geom.nx // 2                # 桥中心附近的单元
    L_th, tau = healing_length(film), time_constant(film)

    # ---- 2. 能量守恒（基态；针尖在桥中心）----
    Qc = tip_source(geom, geom.x[ic], geom.y[jc], a_tip, P)
    on = solve(geom, film, T_bath, mode, value, Q=Qc, x0=base.x)
    audits = {"base": energy_audit(base, geom, film, T_bath),
              "tip_on": energy_audit(on, geom, film, T_bath, Qc)}

    # ---- 3. 线性响应的适用范围：与完整非线性解对比 ----
    npad = round(gcfg["pad_length"] / h)
    points = {"bridge_center": ic, "pad_0.5um": npad - round(0.5e-6 / h),
              "pad_1.5um": npad - round(1.5e-6 / h)}
    powers = [1e-10, 1e-9, 1e-8, 1e-7]
    linearity = {}
    for name, i in points.items():
        ratio = []
        for p in powers:
            Q = tip_source(geom, geom.x[i], geom.y[jc], a_tip, p)
            direct = solve(geom, film, T_bath, mode, value, Q=Q, x0=base.x).signal - base.signal
            ratio.append(float(direct / (p * resp[jc, i])))
        linearity[name] = ratio

    # ---- 4. 信号的空间铺展（沿桥轴线，左电极区）----
    axis = np.abs(dV[jc])
    r = gcfg["pad_length"] - geom.x[:npad][::-1]       # 到桥口的距离，从近到远
    prof = axis[:npad][::-1]
    spread = {f"r_{tag}": float(np.interp(-np.log(frac), -np.log(prof / prof[0]), r))
              for tag, frac in (("1/e", np.exp(-1)), ("10%", 0.1))}

    # ---- 5. 网格收敛 ----
    conv = []
    for hh in (50e-9, 25e-9) + (() if args.skip_fine else (12.5e-9,)):
        gm = build(hh)
        s, _ = sheet_conductance(np.full(gm.n, film.tc_bulk + 20 * film.transition_width), gm.tc, film)
        _, Vn, In = solve_potential(gm, s, current=value)
        b = base if hh == h else solve(gm, film, T_bath, mode, value)
        xc, yc = gm.x[gm.nx // 2] - hh / 2, gm.y[gm.ny // 2] - hh / 2   # 器件正中
        conv.append({"h_nm": hh * 1e9, "cells": gm.n, "R_normal_ohm": float(Vn / In),
                     "R_op_ohm": b.V / b.I, "dT_self_max_mK": 1e3 * float((b.T - T_bath).max()),
                     "S_center_V_per_W": float(sensitivity(b, gm, film) @ tip_source(gm, xc, yc, a_tip, 1.0))})

    results = {
        "inputs": {"T_bath_K": T_bath, "bias_mode": mode, "bias_value": value,
                   "tip_radius_m": a_tip, "P_abs_W": P, "h_m": h, "cells": geom.n},
        "derived": {"kappa_W_per_mK": film.kappa, "healing_length_um": L_th * 1e6,
                    "tau_thermal_ns": tau * 1e9, "tau_over_tip_period": tau / TIP_PERIOD},
        "baseline": {"R_op_ohm": base.V / base.I, "V_uV": base.V * 1e6,
                     "P_joule_nW": float(base.q_joule.sum()) * 1e9,
                     "dT_self_max_mK": 1e3 * float((base.T - T_bath).max()),
                     "newton_iterations": base.iterations},
        "signal": {"dV_peak_uV": float(dV.max()) * 1e6, "dV_min_uV": float(dV.min()) * 1e6,
                   "responsivity_peak_V_per_W": float(resp.max()),
                   "spread_from_bridge_mouth_um": {k: v * 1e6 for k, v in spread.items()}},
        "energy_audit": audits,
        "linearity_direct_over_linear": {"P_abs_W": powers, **linearity},
        "mesh_convergence": conv,
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "m1_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))

    # ---- 6. 图 ----
    um = 1e6
    ext = [0, geom.nx * h * um, 0, geom.ny * h * um]
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)

    im = ax[0, 0].imshow(1e3 * geom.to_grid(base.T - T_bath), origin="lower", extent=ext, cmap="inferno")
    fig.colorbar(im, ax=ax[0, 0], label="self-heating $T - T_{bath}$ (mK)")
    ax[0, 0].set_title(f"(a) Baseline, no tip: $T_{{bath}}$ = {T_bath} K, $I$ = {value * 1e6:g} μA", fontsize=10)

    vmax = np.abs(dV).max() * um
    im = ax[0, 1].imshow(dV * um, origin="lower", extent=ext, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax[0, 1].contour(geom.x * um, geom.y * um, geom.mask, levels=[0.5], colors="k", linewidths=0.6)
    fig.colorbar(im, ax=ax[0, 1], label="photovoltage $\\delta V$ (μV)")
    ax[0, 1].set_title(f"(b) Photovoltage map, $P_{{abs}}$ = {P * 1e9:g} nW (ASSUMED)", fontsize=10)
    for a in ax[0]:
        a.set_xlabel("x (μm)")
        a.set_ylabel("y (μm)")
        a.set_facecolor("0.8")

    x_um = geom.x * um
    ax[1, 0].semilogy(x_um[2:-2], axis[2:-2] * um, "k", label="model, cut along bridge axis")
    rr = np.linspace(0.05e-6, gcfg["pad_length"] - 0.05e-6, 200)
    scale = np.interp(L_th, r, prof) / k0(1.0)
    ax[1, 0].semilogy((gcfg["pad_length"] - rr) * um, scale * k0(rr / L_th) * um, "--", color="C1",
                      label=f"$K_0(r/L_{{th}})$, $L_{{th}}$ = {L_th * um:.2f} μm")
    ax[1, 0].axvspan(gcfg["pad_length"] * um, (gcfg["pad_length"] + gcfg["bridge_length"]) * um,
                     color="0.85", label="bridge")
    ax[1, 0].set(xlabel="x (μm)", ylabel="$|\\delta V|$ (μV)", title="(c) Signal spread into the pads")
    ax[1, 0].title.set_fontsize(10)
    ax[1, 0].legend(fontsize=8)

    for name, ratio in linearity.items():
        ax[1, 1].semilogx(np.array(powers) * 1e9, ratio, "o-", label=name.replace("_", " "))
    ax[1, 1].axhline(1.0, color="0.5", lw=0.8)
    ax[1, 1].set(xlabel="$P_{abs}$ (nW)", ylabel="full nonlinear / linear response",
                 title="(d) Validity of linear response")
    ax[1, 1].title.set_fontsize(10)
    ax[1, 1].legend(fontsize=8, title="tip position", title_fontsize=8)

    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "m1_overview.png", dpi=200)

    # ---- 7. 摘要 ----
    b, s_ = results["baseline"], results["signal"]
    print(f"L_th = {L_th * um:.3f} μm（SI 假设 0.5 μm）；τ = {tau * 1e9:.2f} ns = {tau / TIP_PERIOD:.1e} × 针尖周期")
    print(f"基态：R = {b['R_op_ohm']:.3f} Ω，自热峰值 {b['dT_self_max_mK']:.3f} mK，牛顿 {b['newton_iterations']} 步")
    print(f"信号：δV 峰值 {s_['dV_peak_uV']:.3f} μV @ {P * 1e9:g} nW；铺展（距桥口）1/e：{spread['r_1/e'] * um:.2f} μm，10%：{spread['r_10%'] * um:.2f} μm")
    print("能量守恒相对误差：", {k: (f"{v['err_elec']:.1e}", f"{v['err_therm']:.1e}") for k, v in audits.items()})
    print("线性度（非线性解/线性响应）：", {k: [round(x, 3) for x in v] for k, v in linearity.items()})
    for c in conv:
        print("收敛：", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in c.items()})
    print(f"用时 {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

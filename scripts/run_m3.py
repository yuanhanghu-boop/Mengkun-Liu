#!/usr/bin/env python
"""M3 入口：临界电流模型的检验、谐波解调与符号翻转、几何扫参。

用法：python scripts/run_m3.py      （4 核约 5–6 分钟）
输入：data/digitized/fig4a_Ic.csv、params/rt_fit.yaml（M2 生成）
输出：figures/m3_*.png、reports/m3_results.json
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ive

from boson.coupling import loop_gain, sensitivity, solve
from boson.critical import biased
from boson.demod import demodulate, harmonics, power_waveform
from boson.devices import critical_current_fit, fig4_device
from boson.params import load_config
from boson.scan import response_curve
from boson.thermal import tip_source

CFG = load_config()
DEV, DM, BT = CFG["fig4_device"], CFG["demod"], CFG["bowtie"]
A_TIP = float(CFG["tip"]["radius"])
W0, D0 = float(DEV["bridge_width"]), float(CFG["film"]["thickness"])
SOLVE_KW = dict(max_dT=1.0, max_dF=0.25, max_iter=60)

BETA_I, TC, _ic = critical_current_fit()          # I_c = β_I·(Tc* − T)，由 Fig. 4(a) 拟合
BETA_J = BETA_I / (W0 * D0)                       # A/(m²·K)
T_CHECK = float(DEV["check_temperature"])         # 检验温度：基准器件恒流偏置扫描连续的最低候选温度（下面会核对）
T_CANDIDATES = (8.27, 8.33, 8.36, 8.39, 8.41, 8.43)
FR_RUN = np.linspace(0.55, 1.15, 41)              # 找回路增益最大值用的偏置范围（I/I_c）
_DEVICES = {}


def device(**kw):
    """Fig. 4 型器件（见 boson.devices.fig4_device）。每个进程缓存。返回 (几何, 薄膜, 电流分布, 转变律, dI_c/dT)。"""
    key = tuple(sorted(kw.items()))
    if key not in _DEVICES:
        d = fig4_device(CFG, **kw)
        _DEVICES[key] = (d["geom"], d["film"], d["pattern"], d["law"], d["beta_Ic"])
    return _DEVICES[key]


def bias_sweep(a):
    """沿偏置向上扫描。a = (器件参数字典, T, I/I_c 数组)。

    每个偏置点返回：I、R、dV/dT_bath、回路增益 L、针尖在桥中心的响应度 (V/W)、
    信号降到桥端处 10% 的距离 (m)。不收敛（电热双稳的折返点附近）记 NaN。
    """
    kw, T, fracs = a
    g0, film, pat, law, beta = device(**kw)
    Ic = beta * (TC - T)
    jc, ic = g0.ny // 2, g0.nx // 2
    Qc = tip_source(g0, g0.nx * g0.h / 2, g0.ny * g0.h / 2, A_TIP, 1.0)
    i_end = ic + round(float(DEV["bridge_length"]) / 2 / g0.h)
    rows, x0, I_prev = [], None, None
    for f in fracs:
        I = f * Ic
        g = biased(g0, law, pat, I, film, BETA_J)
        if x0 is not None:
            x0 = x0.copy()
            x0[:g.n] *= I / I_prev
            x0[-1] *= I / I_prev
        try:
            s = solve(g, film, T, "current", I, x0=x0, **SOLVE_KW)
        except RuntimeError:
            rows.append([I] + [np.nan] * 5)
            x0 = None
            continue
        G = sensitivity(s, g, film)
        L, s_closed = loop_gain(s, g, film, G)
        prof = g.to_grid(G, 0.0)[jc, i_end:]
        k = int(np.argmax(prof < 0.1 * prof[0])) if prof[0] > 0 else 0
        spread = g.h * (k - 1 + (prof[k - 1] - 0.1 * prof[0]) / (prof[k - 1] - prof[k])) if k > 0 else np.nan
        rows.append([I, s.V / I, s_closed, L, float(G @ Qc), spread])
        x0, I_prev = s.x, I
    return np.array(rows)


def runaway_task(kw):
    """从低到高试候选温度，取第一个可以当参考的温度：偏置扫描连续（没有电热双稳的折返点）、扫描从超导一侧开始、
    回路增益的最大值在扫描范围内部。返回 (参考温度或 None, 该温度的扫描结果, [(温度, 是否可用), …])。"""
    tried, r = [], None
    for T in T_CANDIDATES:
        r = bias_sweep((kw, T, FR_RUN))
        k = int(np.nanargmax(r[:, 3])) if np.isfinite(r[:, 3]).any() else 0
        ok = bool(not np.isnan(r[:, 1]).any() and 0 < k < len(FR_RUN) - 1 and r[0, 1] < 0.5 * r[-1, 1])
        tried.append([T, ok])
        if ok:
            return T, r, tried
    return None, r, tried


def demod_task(a):
    """一个偏置点上，针尖在轴线各位置的一次、二次谐波。返回 (强功率 X, 线性响应度)。"""
    f, T, xs, p0 = a
    g0, film, pat, law, beta = device()
    I = f * beta * (TC - T)
    g = biased(g0, law, pat, I, film, BETA_J)
    base = solve(g, film, T, "current", I, **SOLVE_KW)
    G = sensitivity(base, g, film)
    powers = p0 * np.array([0.0, 0.03, 0.1, 0.25, 0.5, 1.0])
    strong, lin, curve0 = [], [], None
    for dx in xs:
        try:
            fP = response_curve(g, film, T, "current", I, A_TIP, powers, dx, g.h / 2, base, **SOLVE_KW)
            strong.append(demodulate(powers, fP, p0, float(DM["amplitude"]), float(DM["decay"]), form=DM["form"]))
        except RuntimeError:
            fP = np.full(powers.size, np.nan)
            strong.append([np.nan, np.nan])
        curve0 = fP if curve0 is None else curve0
        lin.append(float(G @ tip_source(g, g.nx * g.h / 2 + dx, g.ny * g.h / 2 + g.h / 2, A_TIP, 1.0)))
    return np.array(strong), np.array(lin), curve0


def peak(rows, col):
    """sweep 结果中第 col 列的最大值所在行（忽略 NaN）。"""
    return rows[int(np.nanargmax(rows[:, col]))]


def main():
    t0 = time.time()
    out = {"critical_current": {"beta_I_uA_per_K": BETA_I * 1e6, "Tc_star_K": TC, "beta_j_A_per_m2K": BETA_J,
                                "fit_max_residual_uA": float(np.abs(BETA_I * (TC - _ic[:, 0]) * 1e6 - _ic[:, 1]).max())}}
    fracs = np.linspace(0.7, 1.15, 31)
    temps = _ic[:, 0][::-1]                                   # 8.03 … 8.39 K
    base_kw = {}
    rs0 = device()[1].rho_n / D0                              # 基准薄膜的方块电阻（M2 桥区台阶的校准值）
    variants = {"baseline": {}, "sheet resistance 2.0 ohm (literature upper bound)": {"rho_scale": float(DEV["rho_scale"]) * 2.0 / rs0},
                "transition width x2": {"w": 2 * float(DEV["transition_width"])},
                "h_sub x2 (2e5, value used before 2026-11-21)": {"hsub_scale": 2.0},
                "h_sub x0.1 (1e4, literature lower bound)": {"hsub_scale": 0.1}, "h_sub x10 (1e6)": {"hsub_scale": 10.0},
                "kappa x2": {"kappa_scale": 2.0}}
    xs = np.array([0.0, 0.2, 0.4, 0.6, 0.9, 1.3, 1.8]) * 1e-6
    fr_demod = np.linspace(0.6, 1.2, 25)
    T_demod, p_strong = T_CHECK, float(DM["strong_power"])
    widths, thicks, dT0 = [250e-9, 200e-9, 150e-9, 100e-9, 50e-9], [50e-9, 35e-9, 20e-9], round(TC - T_CHECK, 3)
    T_next = T_CANDIDATES[T_CANDIDATES.index(T_CHECK) + 1]   # 核对 L_max ∝ (Tc* − T)² 用的第二个温度
    geo_fr = np.linspace(0.6, 1.1, 21)
    geo_kw = [{"width": w_, "thickness": d_, "h": 25e-9 if w_ >= 200e-9 else 12.5e-9} for d_ in thicks for w_ in widths]

    with Pool(4) as pool:
        # 1. 模型的 dV/dT_bath–偏置曲线（对应 Fig. 4(a) 的 FFPC）
        ffpc = pool.map(bias_sweep, [(base_kw, T, fracs) for T in temps])
        # 2. 回路增益与失控起始温度：L_max ∝ (Tc* − T)²，由一个稳定温度点外推到 L_max = 1
        var = pool.map(runaway_task, list(variants.values()))
        if var[0][0] != T_CHECK:
            raise SystemExit(f"基准器件恒流偏置扫描连续的最低候选温度是 {var[0][0]} K，与 params/default.yaml 的 "
                             f"fig4_device.check_temperature = {T_CHECK} K 不一致：改参数文件（thz.operating_temperature 也要跟着改）再运行")
        nxt = pool.map(bias_sweep, [(base_kw, T_next, FR_RUN)])[0]
        # 3. 解调与符号翻转
        dem = pool.map(demod_task, [(f, T_demod, xs, p_strong) for f in fr_demod])
        # 4. 几何扫参：同一约化温度 Tc* − T = dT0
        geo = pool.map(bias_sweep, [(kw, TC - dT0, geo_fr) for kw in geo_kw])
        # 核对"等稳定裕度"换算：最宽最厚的器件直接算到 L = 0.5 附近
        chk_dT = dT0 * np.sqrt(0.5 / np.nanmax(geo[0][:, 3]))
        chk = pool.map(bias_sweep, [(geo_kw[0], TC - chk_dT, geo_fr)])[0]

    # ---- 整理 1、2 ----
    cc = out["critical_current"]
    cc["model_peak_bias_uA"] = {f"{T:g}": float(peak(r, 2)[0] * 1e6) if np.isfinite(r[:, 2]).any() else None
                                for T, r in zip(temps, ffpc)}
    cc["model_peak_dVdT_mV_per_K"] = {f"{T:g}": float(np.nanmax(r[:, 2]) * 1e3) for T, r in zip(temps, ffpc)}
    cc["model_has_jump"] = {f"{T:g}": bool(np.isnan(r[:, 1]).any()) for T, r in zip(temps, ffpc)}
    runaway = {}
    for name, (T_ref, r, tried) in zip(variants, var):
        if T_ref is None:                                     # 候选温度里没有一个可用
            runaway[name] = {"T_ref_K": None, "L_max_at_T_ref": None, "bias_over_Ic_at_L_max": None, "continuous": False,
                             "T_runaway_K": None, "bracket_K": [T_CANDIDATES[-1], TC], "candidates": tried}
            continue
        Lmax, below = float(np.nanmax(r[:, 3])), [T for T, ok in tried if not ok]
        runaway[name] = {"T_ref_K": T_ref, "L_max_at_T_ref": Lmax, "bias_over_Ic_at_L_max": float(FR_RUN[int(np.nanargmax(r[:, 3]))]),
                         "continuous": True, "T_runaway_K": float(TC - (TC - T_ref) / np.sqrt(Lmax)),
                         # 失控起始温度落在"最高的不连续候选温度"和参考温度之间；外推值只是这个区间里的估计
                         "bracket_K": [below[-1] if below else None, T_ref], "candidates": tried}
    L_next = float(np.nanmax(nxt[:, 3]))
    cc["runaway"] = runaway
    cc["check_temperature_K"] = T_CHECK
    cc["baseline_sheet_resistance_ohm"] = float(rs0)
    cc["scaling_check"] = {"T_K": T_next, "L_max_direct": L_next,
                           "L_max_scaled_from_check_temperature": runaway["baseline"]["L_max_at_T_ref"] * ((TC - T_next) / (TC - T_CHECK)) ** 2}

    # ---- 整理 3 ----
    A, lam, form = float(DM["amplitude"]), float(DM["decay"]), DM["form"]
    th, pw = power_waveform(1.0, A, lam, form=form)
    c1, c2 = harmonics(th, pw)                                # 线性响应时 X_n = c_n·P0·G
    X = np.array([d[0] for d in dem])                         # (偏置, x, 谐波)
    lin = np.array([d[1] for d in dem])                       # (偏置, x)
    Ic_d = BETA_I * (TC - T_demod)
    k_pk = int(np.nanargmax(X[:, 0, 0]))
    sign_change = fr_demod[np.where(np.diff(np.sign(X[:, 0, 1])) != 0)[0]]
    table = {}
    for fm in ("exp", "power"):
        for A_, l_ in ((50e-9, 10e-9), (50e-9, 20e-9), (50e-9, 40e-9), (25e-9, 20e-9), (100e-9, 20e-9)):
            h1, h2 = harmonics(*power_waveform(1.0, A_, l_, form=fm))
            table[f"{fm}, A={A_ * 1e9:g} nm, decay={l_ * 1e9:g} nm"] = {"c1": float(h1), "c2": float(h2), "c2_over_c1": float(h2 / h1)}
    out["demodulation"] = {
        "T_K": T_demod, "Ic_uA": Ic_d * 1e6, "strong_power_nW": p_strong * 1e9, "amplitude_nm": A * 1e9,
        "decay_nm": lam * 1e9, "form": form, "linear_coefficients": {"c1": float(c1), "c2": float(c2)},
        "bessel_check_c1": float(2 * ive(1, A / lam)) if form == "exp" else None,
        "bridge_center": {"bias_over_Ic": fr_demod.tolist(), "X1_strong_uV": (X[:, 0, 0] * 1e6).tolist(),
                          "X2_strong_uV": (X[:, 0, 1] * 1e6).tolist(),
                          "responsivity_linear_V_per_W": lin[:, 0].tolist()},
        "X2_sign_changes_at_bias_over_Ic": sign_change.tolist(),
        "X1_strong_always_positive": bool(np.nanmin(X[:, :, 0]) >= -1e-12),
        "coupling_scan_linear_regime": table,
    }

    # ---- 整理 4 ----
    geom_rows = []
    for kw, r in zip(geo_kw, geo):
        pk = peak(r, 4)
        L = float(pk[3])
        geom_rows.append({"width_nm": kw["width"] * 1e9, "thickness_nm": kw["thickness"] * 1e9,
                          "Ic_uA": BETA_J * kw["width"] * kw["thickness"] * dT0 * 1e6, "peak_bias_uA": float(pk[0] * 1e6),
                          "responsivity_V_per_W": float(pk[4]), "loop_gain": L, "spread_10pct_um": float(pk[5] * 1e6),
                          "responsivity_open_loop_V_per_W": float(pk[4] * (1 - L)),
                          "responsivity_at_L0.5_V_per_W": float(pk[4] * (1 - L) * np.sqrt(0.5 / L) / 0.5)})
    out["geometry_sweep"] = {"reduced_temperature_K": dT0, "rows": geom_rows,
                             "scaling_check_250x50": {"direct_V_per_W": float(peak(chk, 4)[4]), "direct_L": float(peak(chk, 4)[3]),
                                                      "scaled_V_per_W": geom_rows[0]["responsivity_at_L0.5_V_per_W"]}}
    (ROOT / "reports" / "m3_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

    # ---- 图 1：临界电流 ----
    figdir = ROOT / "figures"
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    Tl = np.linspace(8.0, TC, 50)
    ax[0].plot(_ic[:, 0], _ic[:, 1], "ko", mfc="none", label="digitized (by eye), Fig. 4(a)")
    ax[0].plot(Tl, BETA_I * (TC - Tl) * 1e6, "k-", lw=1, label=f"fit: {BETA_I * 1e6:.0f} μA/K × ({TC:.3f} K − T)")
    pkb = [cc["model_peak_bias_uA"][f"{T:g}"] for T in temps]
    ax[0].plot(temps, pkb, "C3s", ms=4, label="model: bias of maximum response")
    ax[0].set(xlabel="T (K)", ylabel="critical current (μA)", title="(a) Critical current of the 250 nm bridge")
    ax[0].legend(fontsize=8)
    cmap = plt.get_cmap("plasma")
    for k, (T, r) in enumerate(zip(temps, ffpc)):
        ax[1].plot(r[:, 0] * 1e6, r[:, 2] * 1e3, "-", color=cmap(k / len(temps)), label=f"{T:.2f} K")
    ax[1].set(xlabel="bias current (μA)", ylabel="$dV/dT_{bath}$ (mV/K)",
              title="(b) Model response to uniform heating\n(gaps: no continuous solution, bridge switches)")
    ax[1].title.set_fontsize(10)
    ax[1].legend(fontsize=7, ncol=2)
    Tr = np.linspace(8.0, 8.44, 100)
    for k, name in enumerate(variants):
        rr = runaway[name]
        if rr["T_ref_K"] is None:
            continue
        ax[2].semilogy(Tr, rr["L_max_at_T_ref"] * ((TC - Tr) / (TC - rr["T_ref_K"])) ** 2, f"C{k}-",
                       label=f"{name}: onset {rr['T_runaway_K']:.2f} K")
        ax[2].plot(rr["T_ref_K"], rr["L_max_at_T_ref"], f"C{k}o")
    ax[2].plot(T_next, L_next, "C0x", label="baseline, direct check")
    ax[2].axhline(1.0, color="k", lw=0.8)
    ax[2].axvline(8.09, color="0.5", ls=":")
    ax[2].text(8.095, 14, "paper: 8.09 K", fontsize=8, color="0.4")
    ax[2].set(xlabel="T (K)", ylabel="maximum loop gain along the bias sweep", ylim=(0.01, 100),
              title="(c) Thermal runaway onset (loop gain = 1)")
    ax[2].legend(fontsize=7, loc="lower left")
    fig.savefig(figdir / "m3_critical_current.png", dpi=200)
    plt.close(fig)

    # ---- 图 2：解调与符号翻转 ----
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    pfrac = np.array([0.0, 0.03, 0.1, 0.25, 0.5, 1.0])
    picks = {"below the edge": max(k_pk - 4, 0), "at the edge": k_pk, "above the edge": min(k_pk + 5, len(dem) - 1)}
    for (lab, k), st in zip(picks.items(), ("C0o-", "C1s-", "C2^-")):
        fP = dem[k][2]
        ax[0, 0].plot(pfrac * p_strong * 1e9, fP / fP[-1], st, label=f"{lab}: I = {fr_demod[k]:.2f} $I_c$")
    ax[0, 0].plot([0, p_strong * 1e9], [0, 1], "k:", lw=0.8)
    ax[0, 0].set(xlabel="absorbed power (nW)", ylabel="$\\delta V$ / $\\delta V(P_0)$",
                 title="(a) Static response curve, tip on the bridge center")
    ax[0, 0].legend(fontsize=8)
    a = ax[0, 1]
    wk = lin[:, 0]
    a.plot(fr_demod, wk / np.nanmax(wk), "k--", label="weak power (linear response): both $X_1$ and $X_2$")
    a.plot(fr_demod, X[:, 0, 0] / np.nanmax(np.abs(X[:, 0, 0])), "C0o-", ms=3, label=f"{p_strong * 1e9:g} nW: $X_1$ (1Ω)")
    a.plot(fr_demod, X[:, 0, 1] / np.nanmax(np.abs(X[:, 0, 0])), "C3s-", ms=3, label=f"{p_strong * 1e9:g} nW: $X_2$ (2Ω)")
    a.axhline(0, color="k", lw=0.6)
    a.set(xlabel="bias current / $I_c$", ylabel="harmonic (normalized to max $X_1$)",
          title=f"(b) Harmonics vs bias at {T_demod} K, tip on the bridge center")
    a.legend(fontsize=8)
    xx = np.r_[-xs[:0:-1], xs] * 1e6
    yy = np.r_[-fr_demod[::-1], fr_demod] * Ic_d * 1e6
    for col, (n, lab) in enumerate(((0, "$X_1$ (1Ω)"), (1, "$X_2$ (2Ω)"))):
        half = np.c_[X[:, :0:-1, n], X[:, :, n]] * 1e6                 # x 镜像
        full = np.r_[-half[::-1], half]                                 # 负偏置：信号反号
        vmax = np.nanmax(np.abs(full))
        im = ax[1, col].pcolormesh(xx, yy, full, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="nearest")
        ax[1, col].axhspan(-fr_demod[0] * Ic_d * 1e6, fr_demod[0] * Ic_d * 1e6, color="0.92")
        ax[1, col].set(xlabel="tip position along the device axis (μm)", ylabel="bias current (μA)",
                       title=f"({'cd'[col]}) {lab} at {p_strong * 1e9:g} nW; gray band: not computed (no signal)")
        ax[1, col].title.set_fontsize(10)
        fig.colorbar(im, ax=ax[1, col], label="μV")
    fig.savefig(figdir / "m3_demodulation.png", dpi=200)
    plt.close(fig)

    # ---- 图 3：几何扫参 ----
    fig, ax = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    panels = (("responsivity_open_loop_V_per_W", "open-loop responsivity (V/W)",
               f"(a) Peak responsivity without feedback gain, $T_c - T$ = {dT0} K", True),
              ("loop_gain", "loop gain at the peak", "(b) Loop gain (1 = thermal runaway)", True),
              ("spread_10pct_um", "10% distance from bridge end (μm)", "(c) Signal spread (resolution)", False),
              ("responsivity_at_L0.5_V_per_W", "responsivity (V/W)", "(d) Responsivity at equal stability margin (L = 0.5)", True))
    for a, (key, yl, title, logy) in zip(ax.ravel(), panels):
        for d_ in thicks:
            rs = [r for r in geom_rows if abs(r["thickness_nm"] - d_ * 1e9) < 1e-6]
            (a.semilogy if logy else a.plot)([r["width_nm"] for r in rs], [r[key] for r in rs], "o-", label=f"{d_ * 1e9:g} nm thick")
        a.set(xlabel="bridge width (nm)", ylabel=yl, title=title)
        a.title.set_fontsize(10)
        a.legend(fontsize=8)
    fig.savefig(figdir / "m3_geometry.png", dpi=200)

    # ---- 摘要 ----
    print(f"I_c 拟合：β_I = {BETA_I * 1e6:.0f} μA/K，Tc* = {TC:.3f} K，最大残差 {cc['fit_max_residual_uA']:.1f} μA；β_j = {BETA_J:.3g}")
    print("模型峰值偏置 μA：", {k: (round(v, 1) if v else v) for k, v in cc["model_peak_bias_uA"].items()}, "数据：", {float(a): float(b) for a, b in _ic})
    print("模型峰值 dV/dT (mV/K)：", {k: round(v, 2) for k, v in cc["model_peak_dVdT_mV_per_K"].items()})
    print("是否跳变：", cc["model_has_jump"])
    for n, r in runaway.items():
        print(f"  {n:52s} 参考 {r['T_ref_K']} K，L_max = {r['L_max_at_T_ref']}，I/I_c = {r['bias_over_Ic_at_L_max']}，失控起始 {r['T_runaway_K']}，区间 {r['bracket_K']}")
    print("L ∝ ΔT² 核对：", {k: round(float(v), 3) for k, v in cc["scaling_check"].items()})
    d = out["demodulation"]
    print(f"解调：c1 = {c1:.4f}，c2 = {c2:.4f}；X2 变号处 I/I_c = {np.round(sign_change, 3).tolist()}；X1 恒正 {d['X1_strong_always_positive']}")
    print("  X1/max:", np.round(X[:, 0, 0] / np.nanmax(np.abs(X[:, 0, 0])), 2).tolist())
    print("  X2/max:", np.round(X[:, 0, 1] / np.nanmax(np.abs(X[:, 0, 0])), 2).tolist())
    print("  线性耦合扫描 c2/c1：", {k: round(v["c2_over_c1"], 3) for k, v in table.items()})
    for r in geom_rows:
        print("  ", {k: round(float(v), 3) for k, v in r.items()})
    print("等裕度换算核对：", {k: round(v, 3) for k, v in out["geometry_sweep"]["scaling_check_250x50"].items()})
    print(f"用时 {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

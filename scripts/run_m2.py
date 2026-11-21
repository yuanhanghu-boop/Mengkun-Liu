#!/usr/bin/env python
"""M2 入口：用论文数字化数据驱动模型，做温度扫描、敏感性分析和热化长度对比。

用法：python scripts/run_m2.py      （4 核约 3–4 分钟）
输入：data/digitized/*.csv（由 scripts/digitize_paper_figures.py 生成）
输出：params/rt_fit.yaml、figures/m2_*.png、reports/m2_results.json
"""
import copy
import dataclasses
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

from boson.coupling import response_map, solve
from boson.devices import paper_film
from boson.electrical import LogisticSumLaw
from boson.geometry import bowtie_geometry
from boson.params import load_config
from boson.rt_fit import calibrate, evaluate, fit_logistic_sum, load_curve, load_fit, save_fit
from boson.scan import nonlinear_scan, quarter_points
from boson.thermal import healing_length

DIG = ROOT / "data" / "digitized"
CFG = load_config()
BT, SC = CFG["bowtie"], CFG["scan"]
BIAS, A_TIP, P_REF = float(CFG["bias"]["value"]), float(CFG["tip"]["radius"]), float(CFG["tip"]["power"])
WX, WY = float(SC["window_half_x"]), float(SC["window_half_y"])
T_FIG2A = [6.70, 7.35, 7.79, 8.01, 8.25, 8.33, 8.48]      # Fig. 2(a) 的七个温度 (K)
H_COARSE, H_FINE = 50e-9, 25e-9
_MODELS = {}


def read_csv(path, usecols):
    rows = [l.split(",") for l in Path(path).read_text(encoding="utf-8").splitlines()
            if l and not l.startswith("#")][1:]
    return np.array([[float(r[k]) for k in usecols] for r in rows])


def model(h, scenario="shared", scale=1.0):
    """按数字化数据校准的领结形器件模型：(几何, 薄膜, 校准信息)。每个进程缓存一份。"""
    if (h, scenario, scale) not in _MODELS:
        g = bowtie_geometry(h, float(BT["bridge_length"]), float(BT["bridge_width"]),
                            float(BT["taper_length"]), float(BT["taper_slope"]), 8.5, 7.8, window_half=WX)
        g.law, film, info = calibrate(g, load_fit(), paper_film(CFG), scenario, scale)
        _MODELS[(h, scenario, scale)] = (g, film, info)
    return _MODELS[(h, scenario, scale)]


def xc(g):
    return (np.arange(g.nx) + 0.5 - g.nx / 2) * g.h          # 到器件中心的 x 坐标


def linear_map(g, film, T, a_tip=A_TIP, bias=BIAS):
    base = solve(g, film, T, "current", bias)
    return response_map(base, g, film, a_tip), base


def integrated(r, g):
    """扫描窗口内的积分响应 (V·m²/W)。"""
    return float(r[:, np.abs(xc(g)) < WX].sum() * g.h**2)


def lin_task(a):
    h, scenario, scale, T, full = a
    g, film, _ = model(h, scenario, scale)
    r, base = linear_map(g, film, T)
    return integrated(r, g), base.V / base.I, (r if full else r[g.ny // 2])


def nl_task(a):
    T, P, pitch = a
    g, film, _ = model(H_COARSE)
    xs, ys = quarter_points(g, pitch, WX, WY)
    return float(4 * nonlinear_scan(g, film, T, "current", BIAS, A_TIP, P, xs, ys).sum() * pitch**2 / P)


def zone_half_length(profiles, g):
    """按论文做法（每点取信号最大的温度）得到轴线上低转变温度区的半长 (m)。

    profiles：T_FIG2A 各温度下沿轴线的信号。低温区 = 最大信号出现在 ≤ 8.01 K 的点。
    """
    low = np.array(T_FIG2A)[np.argmax(profiles, axis=0)] <= 8.01
    ic = g.nx // 2
    k = np.argmax(~low[ic:]) if (~low[ic:]).any() else low[ic:].size
    return k * g.h


def outputs(g, film, T_br, T_bk, a_tip=A_TIP, bias=BIAS):
    """敏感性分析的四个输出量（线性响应）。"""
    r1, _ = linear_map(g, film, T_br, a_tip, bias)
    r2, _ = linear_map(g, film, T_bk, a_tip, bias)
    jc, ic = g.ny // 2, g.nx // 2
    prof = r1[jc, ic + round(float(BT["bridge_length"]) / 2 / g.h):]
    k = int(np.argmax(prof < 0.1 * prof[0]))                 # 信号在计算域内没有降到 10% 时（热化长度长、展宽段自己也有响应）记 NaN
    spread = g.h * (k - 1 + (prof[k - 1] - 0.1 * prof[0]) / (prof[k - 1] - prof[k])) if k > 0 else np.nan
    return {"bridge_peak": float(r1.max()), "bulk_ref": float(r2[jc, ic + round(2e-6 / g.h)]),
            "spread_10pct": float(spread), "ratio_int": integrated(r1, g) / integrated(r2, g)}


def sweep(pool, Tf, scenario, scale=1.0):
    res = pool.map(lin_task, [(H_COARSE, scenario, scale, t, False) for t in Tf])
    return np.array([v[0] for v in res]), np.array([v[1] for v in res])


def main():
    t0 = time.time()
    out = {}

    # ---- 1. 拟合数字化的 R(T)；远场照明引起的平移 ----
    T, R = load_curve(DIG / "fig2c_RT.csv", "light_off")
    fit = fit_logistic_sum(T, R, CFG["rt_fit"]["centers"], CFG["rt_fit"]["widths"])
    fit["split_T"] = float(CFG["rt_fit"]["split_T"])
    save_fit(fit)
    T2, R2 = load_curve(DIG / "fig2c_RT.csv", "10uW")
    sel, shifts = (T2 > 8.35) & (T2 < 8.6), np.arange(-0.05, 0.1001, 0.001)
    dT_ff = float(shifts[np.argmin([np.mean((R2[sel] - np.interp(T2[sel] + s, T, R)) ** 2) for s in shifts])])
    nfpc = read_csv(DIG / "fig2c_integrated_nfpc.csv", (0, 1))
    Td, data = nfpc[:, 0], nfpc[:, 1]
    te = [l.split(",") for l in (DIG / "fig2b_te_axis.csv").read_text(encoding="utf-8").splitlines()
          if l and not l.startswith("#")][1:]
    y_low = [float(r[0]) for r in te if r[4] == "low"]
    zone_data = (max(y_low) - min(y_low)) / 2 * 1e-6          # Fig. 2(b) 低转变温度区半长
    comps = np.array(fit["components"])
    T_br = float(comps[comps[:, 1] < fit["split_T"]][-1, 1])   # 桥区主台阶中心
    T_bk = float(comps[np.argmax(comps[:, 0]), 1])             # 体区主台阶中心
    out["rt_fit"] = {**fit, "farfield_shift_K": dT_ff}

    # ---- 2. 温度扫描 ----
    # 基准：展宽段与桥区同一种薄膜，标称温度，没有可调参数。
    # 调整：只有温度轴偏移 δ 一个参数，对 11 个数据点做最小二乘；整片膜同一个电阻率（D82）。
    # 留作对照、后面不用："δ + 展宽段电阻率比值 r"的两参数拟合（2026-11-21 前的做法；r 落在文献范围之外）。
    # 另外检验两种替代解释：窗口归属方案（不加偏移）、针尖局部加热（完整非线性解）。
    Tf = np.arange(6.6, 8.7501, 0.025)
    powers = [1e-8, 3e-8, 1e-7]
    norm = lambda v: v / v.max()
    rms = lambda m: float(np.sqrt(np.mean((m - data) ** 2)))
    with Pool(4) as pool:
        (I1, R_model), (I0, _), (Iw, _) = (sweep(pool, Tf, sc, r) for sc, r in
                                           (("shared", 1.0), ("shared", 0.0), ("window", 1.0)))
        offsets, scales = np.arange(0.0, 0.3001, 0.005), np.logspace(-2, 0.3, 70)
        grid = np.array([[rms(norm(np.interp(Td + d, Tf, I0 + r * (I1 - I0)))) for r in scales] for d in offsets])
        kd, kr = np.unravel_index(np.argmin(grid), grid.shape)
        d_two, r_two = float(offsets[kd]), float(scales[kr])          # 两参数拟合：只记录
        I_two, _ = sweep(pool, Tf, "shared", r_two)
        one = np.array([rms(norm(np.interp(Td + d, Tf, I1))) for d in offsets])
        d_best, r_best, I_adj = float(offsets[np.argmin(one)]), 1.0, I1
        nl = {P: np.array(pool.map(nl_task, [(t + dT_ff, P, 200e-9) for t in Td])) for P in powers}
        maps = {key: [v[2] for v in pool.map(lin_task, [(H_FINE, "shared", r, t + d, True) for t in T_FIG2A])]
                for key, r, d in (("baseline", 1.0, 0.0), ("adjusted", r_best, d_best))}
    curves = {"baseline": norm(np.interp(Td, Tf, I1)), "adjusted": norm(np.interp(Td + d_best, Tf, I_adj)),
              "two_parameter_fit_not_used": norm(np.interp(Td + d_two, Tf, I_two)),
              "window_attribution": norm(np.interp(Td, Tf, Iw)),
              **{f"nonlinear_{P * 1e9:g}nW": norm(nl[P]) for P in powers}}
    g, film, info = model(H_COARSE, "shared", r_best)
    out["calibration"] = {**info, "kappa_W_per_mK": film.kappa, "healing_length_um": healing_length(film) * 1e6,
                          "sheet_resistance_bridge_ohm": info["rho_n_ohm_m"] / film.thickness,
                          "sheet_resistance_taper_ohm": r_best * info["rho_n_ohm_m"] / film.thickness,
                          "window_scenario": model(H_COARSE, "window")[2]}
    out["temperature_sweep"] = {
        "T_data_K": Td.tolist(), "data": data.tolist(), "best_offset_K": d_best, "taper_scale": r_best,
        "offset_range_within_10pct_rms": [float(offsets[one < 1.1 * one.min()].min()), float(offsets[one < 1.1 * one.min()].max())],
        "two_parameter_fit_not_used": {"offset_K": d_two, "taper_scale": r_two, "rms": float(grid.min()),
                                       "sheet_resistance_taper_ohm": r_two * model(H_COARSE)[2]["rho_n_ohm_m"] / model(H_COARSE)[1].thickness,
                                       "note": "2026-11-21 前的做法；比值对应的方块电阻在文献范围（1.4–2.0 Ω）之外，后面的计算不用"},
        "curves": {k: np.round(v, 3).tolist() for k, v in curves.items()},
        "rms": {k: rms(v) for k, v in curves.items()},
        "model_R_ohm_baseline": {f"{t:g}": float(np.interp(t, Tf, R_model)) for t in (6.7, 7.8, 8.1, 8.3, 8.7)},
    }

    # ---- 3. Fig. 2(a) 的七个温度：信号图（h = 25 nm）与"转变温度图" ----
    gf = model(H_FINE, "shared", r_best)[0]
    stack = np.array(maps["adjusted"])
    te_map = np.where(stack.max(axis=0) > 0.02 * stack.max(), np.array(T_FIG2A)[stack.argmax(axis=0)], np.nan)
    zone_model = float(zone_half_length(stack[:, gf.ny // 2], gf))
    out["te_zone_half_length_um"] = {"data_fig2b": zone_data * 1e6, "model": zone_model * 1e6,
                                     "bridge_half_length": float(BT["bridge_length"]) / 2 * 1e6}

    # ---- 4. 敏感性：每个参数 ×2 和 ÷2，取对数斜率 ----
    def with_widths(f):
        g2 = copy.copy(g)
        g2.law = LogisticSumLaw(g.region, {rid: np.c_[c[:, :2], c[:, 2] * f] for rid, c in g.law.comp.items()})
        return g2
    rep = dataclasses.replace
    variations = {
        "h_sub": lambda f: (g, rep(film, h_sub=film.h_sub * f), {}),
        "kappa": lambda f: (g, rep(film, kappa=film.kappa * f), {}),
        "rho_n (kappa fixed)": lambda f: (g, rep(film, rho_n=film.rho_n * f), {}),
        "transition widths": lambda f: (with_widths(f), film, {}),
        "tip radius": lambda f: (g, film, {"a_tip": A_TIP * f}),
        "rho floor": lambda f: (g, rep(film, rho_floor=film.rho_floor * f), {}),
        "bias current": lambda f: (g, film, {"bias": BIAS * f}),
    }
    ref = outputs(g, film, T_br, T_bk)
    sens = {}
    for name, make in variations.items():
        hi, lo = (outputs(gg, ff, T_br, T_bk, **kw) for gg, ff, kw in (make(2.0), make(0.5)))
        sens[name] = {k: float(np.log(hi[k] / lo[k]) / np.log(4.0)) if np.isfinite(hi[k]) and np.isfinite(lo[k]) else None for k in ref}
    floor = {f"{e:g}": {k: v / ref[k] for k, v in outputs(g, rep(film, rho_floor=e), T_br, T_bk).items()}
             for e in (1e-6, 1e-5, 1e-3, 1e-2)}
    out["sensitivity"] = {"T_bridge_K": T_br, "T_bulk_K": T_bk, "reference": ref, "log_slopes": sens,
                          "rho_floor_relative_to_1e-4": floor}

    # ---- 5. 热化长度：随 h_sub 变化，与 Fig. 2(b) 的低转变温度区对比 ----
    scan = []
    for hs in np.logspace(4, 6, 9):                            # 1×10⁴–1×10⁶ W/(m²·K)，中间一个点是基准 1×10⁵
        f2 = rep(film, h_sub=float(hs))
        prof = np.array([linear_map(g, f2, t + d_best)[0][g.ny // 2] for t in T_FIG2A])
        scan.append({"h_sub": float(hs), "L_th_um": healing_length(f2) * 1e6,
                     "zone_half_um": float(zone_half_length(prof, g)) * 1e6})
    out["healing_length_scan"] = {"data_zone_half_um": zone_data * 1e6, "si_assumption_um": 0.5, "scan": scan}
    (ROOT / "reports" / "m2_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

    # ---- 6. 图 ----
    figdir = ROOT / "figures"
    # 图 1：R(T) 拟合；dR/dT 与论文的积分 NFPC
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    Tp = np.linspace(6.6, 8.9, 600)
    Rf, dRf = evaluate(fit, Tp)
    c = np.array(fit["components"])
    part = lambda sel: (1 / (1 + np.exp(-(Tp[:, None] - c[sel, 1]) / c[sel, 2]))) @ c[sel, 0]
    br = c[:, 1] < fit["split_T"]
    ax[0].plot(T, R, ".", ms=2, color="0.6", label="digitized, Fig. 2(c) light off")
    ax[0].plot(Tp, Rf, "k", lw=1.2, label=f"fit: 4 logistic steps (rms {fit['rms_ohm']:.2f} Ω)")
    ax[0].plot(Tp, fit["R0_ohm"] + part(br), "C0--", label=f"offset + bridge steps ({c[br, 0].sum():.1f} Ω)")
    ax[0].plot(Tp, fit["R0_ohm"] + part(~br), "C3--", label=f"offset + bulk steps ({c[~br, 0].sum():.1f} Ω)")
    ax[0].set(xlabel="T (K)", ylabel="R (Ω)", title="(a) Device R(T) and its decomposition")
    ax[0].legend(fontsize=8)
    ax[1].plot(Tp, dRf / dRf.max(), "k", label="dR/dT of the fit (normalized)")
    ax[1].plot(Td, data, "o-", color="C1", mfc="none", label="integrated NFPC, digitized Fig. 2(c)")
    ax[1].plot(Td + d_best, data, "o:", color="C1", ms=3, label=f"same, shifted by +{d_best:.2f} K")
    ax[1].set(xlabel="T (K)", ylabel="normalized", title="(b) NFPC peaks sit below the dR/dT peaks")
    ax[1].legend(fontsize=8)
    fig.savefig(figdir / "m2_rt_fit.png", dpi=200)
    plt.close(fig)

    # 图 2：七个温度的信号图（左：标称温度；右：加最佳偏移）
    um = 1e6
    ext = [-gf.nx * gf.h / 2 * um, gf.nx * gf.h / 2 * um, -gf.ny * gf.h / 2 * um, gf.ny * gf.h / 2 * um]
    fig, ax = plt.subplots(len(T_FIG2A), 2, figsize=(10, 11.5), constrained_layout=True, sharex=True, sharey=True)
    titles = {"baseline": "Baseline: one film, nominal T",
              "adjusted": f"Adjusted: T + {d_best:.2f} K (one film)"}
    for col, key in enumerate(("baseline", "adjusted")):
        vmax = max(m.max() for m in maps[key]) * P_REF * um
        for row, (Tn, m) in enumerate(zip(T_FIG2A[::-1], maps[key][::-1])):   # 高温在上，与论文一致
            a = ax[row, col]
            im = a.imshow(m * P_REF * um, origin="lower", extent=ext, cmap="Reds", vmin=0, vmax=vmax)
            a.contour(xc(gf) * um, (np.arange(gf.ny) + 0.5 - gf.ny / 2) * gf.h * um, gf.mask,
                      levels=[0.5], colors="k", linewidths=0.4, linestyles="--")
            a.set(xlim=(-WX * um, WX * um), ylim=(-WY * um, WY * um))
            a.text(0.02, 0.86, f"{Tn:.2f} K", transform=a.transAxes, fontsize=9)
        ax[0, col].set_title(titles[key] + "\n(linear response, shared color scale)", fontsize=10)
        fig.colorbar(im, ax=ax[:, col], shrink=0.4, label=f"$\\delta V$ (μV) at $P_{{abs}}$ = {P_REF * 1e9:g} nW (ASSUMED)")
    for a in ax[-1]:
        a.set_xlabel("x along current (μm)")
    fig.savefig(figdir / "m2_temperature_series.png", dpi=170)
    plt.close(fig)

    # 图 3：与数据对比、转变温度图、热化长度、敏感性
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    a = ax[0, 0]
    a.plot(Td, data, "ko", ms=7, mfc="none", label="digitized Fig. 2(c)")
    for key, style, lab in (("baseline", "C0--", "baseline (no free parameter)"),
                            ("adjusted", "C0-", f"adjusted: T + {d_best:.2f} K (one film)"),
                            ("two_parameter_fit_not_used", "0.6", f"not used: T + {d_two:.2f} K, taper ρ × {r_two:.2f}"),
                            ("window_attribution", "C2-.", "alternative: 'window' attribution"),
                            ("nonlinear_100nW", "C3:", "baseline + tip heating, 100 nW")):
        a.plot(Td, curves[key], style, marker=".", label=f"{lab} (rms {rms(curves[key]):.2f})")
    a.set(xlabel="nominal T (K)", ylabel="integrated signal (normalized)", title="(a) Integrated signal vs temperature")
    a.legend(fontsize=8)
    a = ax[0, 1]
    im = a.imshow(te_map, origin="lower", extent=ext, cmap="RdYlBu_r", vmin=6.7, vmax=8.5)
    for s in (-1, 1):
        a.axvline(s * zone_data * um, color="k", ls=":", lw=1)
    a.set(xlim=(-WX * um, WX * um), ylim=(-WY * um, WY * um), xlabel="x along current (μm)", ylabel="y (μm)",
          title="(b) Adjusted model: temperature of maximum signal\n(dotted: zone edge digitized from Fig. 2(b))")
    a.title.set_fontsize(10)
    a.set_facecolor("0.8")
    fig.colorbar(im, ax=a, label="temperature of maximum signal (K)", shrink=0.7)
    a = ax[1, 0]
    a.semilogx([s["L_th_um"] for s in scan], [s["zone_half_um"] for s in scan], "C0o-",
               label="adjusted model")
    a.axhline(zone_data * um, color="k", ls=":", label="Fig. 2(b), digitized")
    a.axhline(float(BT["bridge_length"]) / 2 * um, color="0.6", ls="--", label="lithographic bridge end")
    a.axvline(0.5, color="0.5", lw=0.8)
    a.text(0.52, 0.03, "SI: 0.5 μm", fontsize=8, color="0.4", transform=a.get_xaxis_transform())
    a.set(xlabel="healing length $L_{th}$ (μm), varied through $h_{sub}$",
          ylabel="half-length of low-T zone (μm)", title="(c) Low transition-temperature zone vs $L_{th}$")
    a.set_xticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
    a.minorticks_off()
    a.legend(fontsize=8)
    a = ax[1, 1]
    names, keys = list(sens), ["bridge_peak", "bulk_ref", "spread_10pct", "ratio_int"]
    labels = ["bridge peak responsivity", "bulk responsivity (2 μm from center)",
              "spread: 10% distance from bridge end", "integrated bridge / bulk ratio"]
    y = np.arange(len(names))
    for k, (key, lab) in enumerate(zip(keys, labels)):
        a.barh(y + (k - 1.5) * 0.2, [np.nan if sens[n][key] is None else sens[n][key] for n in names], height=0.2, label=lab)
    a.set_yticks(y, names)
    a.invert_yaxis()
    a.axvline(0, color="k", lw=0.6)
    a.set(xlabel="log-sensitivity  d ln(output) / d ln(parameter)", title="(d) Parameter sensitivity (×2 and ÷2)")
    a.legend(fontsize=7)
    fig.savefig(figdir / "m2_comparison.png", dpi=200)

    # ---- 7. 摘要 ----
    print(f"拟合 rms {fit['rms_ohm']:.3f} Ω；桥区 {info['R_bridge_ohm']:.2f} Ω，体区 {info['R_bulk_ohm']:.2f} Ω；"
          f"ρ_n = {info['rho_n_ohm_m']:.3g} Ω·m；κ = {film.kappa:.2f}；L_th = {healing_length(film) * um:.2f} μm")
    print(f"远场平移 {dT_ff:.3f} K；调整：偏移 {d_best:.3f} K（rms 增加 10% 以内的范围 "
          f"{out['temperature_sweep']['offset_range_within_10pct_rms']}）；不用的两参数拟合：偏移 {d_two:.3f} K，比值 {r_two:.3f}")
    print("rms：", {k: round(v, 3) for k, v in out["temperature_sweep"]["rms"].items()})
    for k, v in curves.items():
        print(f"  {k:20s}", np.round(v, 2).tolist())
    print(f"  {'data':20s}", np.round(data, 2).tolist())
    print("低温区半长 μm：", {k: round(v, 2) for k, v in out["te_zone_half_length_um"].items()})
    print("h_sub 扫描 (L_th, 半长)：", [(round(s["L_th_um"], 2), round(s["zone_half_um"], 2)) for s in scan])
    print("参考输出：", {k: float(f"{v:.4g}") for k, v in ref.items()})
    for n, v in sens.items():
        print(f"  {n:22s}", {k: None if x is None else round(x, 2) for k, x in v.items()})
    print("ε 下限相对变化：", {e: {k: round(x, 4) for k, x in v.items()} for e, v in floor.items()})
    print(f"用时 {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

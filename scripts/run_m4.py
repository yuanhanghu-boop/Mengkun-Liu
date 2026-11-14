#!/usr/bin/env python
"""M4 入口：WP2 集总电–热稳定性分析 + WP3 THz 可行性评估。

用法：python scripts/run_m4.py      （约 1 分钟）
输入：reports/m2_results.json、reports/m3_results.json（WP1 的响应度和解调系数）、
      data/thz/tip_placeholder.csv（针尖数据；目前是占位，可换成真实仿真结果）
输出：figures/m4_stability.png、figures/m4_thz_feasibility.png、reports/m4_results.json
"""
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
from matplotlib.colors import LogNorm
from scipy.optimize import brentq

from boson.params import load_config
from boson.readout.calibrate import lumped_from_2d
from boson.thz import feasibility as fz
from boson.thz.mattis_bardeen import gap_frequency, surface_resistance_ratio

CFG = load_config()
RD, TZ = CFG["readout"], CFG["thz"]
TIP_CSV = ROOT / "data" / "thz" / "tip_placeholder.csv"


def write_placeholder_tips(film_rho, thickness):
    """生成占位的针尖数据 CSV（ASSUMED，不是仿真结果）。格式与简介规定的输入一致。"""
    a, NA, cut = float(CFG["tip"]["radius"]), float(TZ["numerical_aperture"]), float(TZ["current_cutoff"])
    freqs = np.r_[np.arange(0.5, 3.01, 0.125), float(TZ["ir_frequency"]) / 1e12] * 1e12
    lines = ["# 占位数据（ASSUMED），不是电磁仿真结果。由 scripts/run_m4.py 按 params/default.yaml 的 thz 段生成。",
             "# 拿到真实的针尖仿真结果后，用同样的列替换本文件即可。最后一行是红外参考点（880 cm^-1）。",
             "# field_enhancement：针尖下方电场 / 入射场振幅；absorbed_power_per_incident_W：正常态薄膜吸收功率 / 入射功率",
             "frequency_THz,tip_type,field_enhancement,absorbed_power_per_incident_W"]
    for name, tip in TZ["tips"].items():
        for f in freqs:
            ir = f > 10e12
            if ir:
                fe = float(TZ["ir_enhancement"])
            elif tip["kind"] == "flat":
                fe = float(tip["enhancement"])
            else:
                fe = float(fz.resonant_enhancement(f, float(tip["enhancement"]), float(tip["gain"]),
                                                   float(tip["f0"]), float(tip["q"])))
            eta = float(fz.placeholder_eta(f, fe, fz.film_surface_resistance(f, film_rho, thickness), a, NA, cut))
            lines.append(f"{f / 1e12:.4g},{name},{fe:.4g},{eta:.4g}")
    TIP_CSV.parent.mkdir(parents=True, exist_ok=True)
    TIP_CSV.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    t0 = time.time()
    out = {}
    m2 = json.loads((ROOT / "reports" / "m2_results.json").read_text())
    m3 = json.loads((ROOT / "reports" / "m3_results.json").read_text())

    # ================= A. WP2：集总电–热稳定性 =================
    lump, info = lumped_from_2d(CFG)
    R_cur, R_volt = float(RD["series_resistance"]), float(RD["shunt_resistance"])
    Tb = np.linspace(8.0, 8.44, 89)
    fr = np.linspace(0.05, 0.95, 91)
    L = np.full((fr.size, Tb.size), np.nan)
    tau_c, tau_v, I_op, RL_max = L.copy(), L.copy(), L.copy(), L.copy()
    for j, T in enumerate(Tb):
        for i, f in enumerate(fr):
            op = lump.operating_point(T, f)
            if op is None:
                continue
            l_, b_, R = lump.loop_gain(*op), lump.beta(*op), lump.R(*op)
            L[i, j], I_op[i, j] = l_, op[1]
            tau_c[i, j] = lump.tau_eff(*op, R_cur) / lump.tau
            tau_v[i, j] = lump.tau_eff(*op, R_volt) / lump.tau
            RL_max[i, j] = R * (1 + b_ + l_) / (l_ - 1) if l_ > 1 else np.inf      # 稳定要求 R_L 小于它
    Lmax = lambda T: max(lump.loop_gain(*op) for op in (lump.operating_point(T, f) for f in fr) if op is not None)
    T_run = brentq(lambda T: Lmax(T) - 1, 8.0, 8.42)
    T_run_2d = m3["critical_current"]["runaway"]["baseline"]["T_runaway_K"]
    paper = float(RD["paper_runaway_onset"])
    # 失控起始处 L_max ∝ (Tc* − T)²·R_n/(w·G)：要把起始温度移到论文值，w·G/R_n 需要增大的倍数
    factor = ((lump.tc - paper) / (lump.tc - T_run)) ** 2
    # 时域演示：失控区内的中点工作点，加一个小的光功率台阶
    T_demo = float(RD["demo_bath_temperature"])
    T0, I0 = lump.operating_point(T_demo, 0.5)
    step = lambda t: float(RD["demo_power_step"]) if t > 5 * lump.tau else 0.0
    demo = {}
    for name, R_L in (("current bias", R_cur), ("voltage bias", R_volt)):
        t, T, I = lump.simulate(T0, 60 * lump.tau, T_demo, I0 * (R_L + lump.R(T0, I0)), R_L, step)
        demo[name] = (t, T, I * lump.R(T, I), I)
    row = lambda T: int(np.argmin(np.abs(Tb - T)))
    # 对照：薄膜方块电阻取 M2 的桥区校准值（与文献的 1.4–3.2 Ω 一致），在仍然稳定的 8.39 K 标定
    lump_hi, info_hi = lumped_from_2d(CFG, T_ref=8.39, rho_scale=1.0)
    Lmax_hi = lambda T: max(lump_hi.loop_gain(*op) for op in (lump_hi.operating_point(T, f) for f in fr) if op is not None)
    T_run_hi = brentq(lambda T: Lmax_hi(T) - 1, 8.0, 8.44)
    RLmax_hi = {}
    for T in (8.33, 8.27, 8.21, 8.15, 8.09, 8.03):
        vals = [lump_hi.R(*op) * (1 + lump_hi.beta(*op) + lump_hi.loop_gain(*op)) / (lump_hi.loop_gain(*op) - 1)
                for op in (lump_hi.operating_point(T, f) for f in fr) if op is not None and lump_hi.loop_gain(*op) > 1]
        RLmax_hi[f"{T:g}"] = float(min(vals)) if vals else None
    out["wp2_stability"] = {
        "lumped": {**{k: v for k, v in info.items() if k != "sweep"}, "C_J_per_K": lump.C, "tc_K": lump.tc,
                   "width_K": lump.width, "beta_I_uA_per_K": lump.beta_I * 1e6},
        "series_resistance_ohm": R_cur, "shunt_resistance_ohm": R_volt,
        "runaway_onset_K": {"lumped": T_run, "2d_model": T_run_2d, "paper": paper},
        "literature_sheet_resistance_case": {
            **{k: v for k, v in info_hi.items() if k != "sweep"}, "runaway_onset_K": T_run_hi,
            "runaway_onset_2d_K": m3["critical_current"]["runaway"]["sheet resistance x5.4 (bridge value)"]["T_runaway_K"],
            "factor_on_wG_over_Rn_to_match_paper": ((lump_hi.tc - paper) / (lump_hi.tc - T_run_hi)) ** 2,
            "max_stable_load_resistance_ohm": RLmax_hi},
        "factor_on_wG_over_Rn_to_match_paper": factor,
        "L_max_vs_T": {f"{T:g}": float(Lmax(T)) for T in (8.39, 8.33, 8.27, 8.21, 8.15, 8.09, 8.03)},
        "beta_at_L_max": {f"{T:g}": float(max(((lump.loop_gain(*op), lump.beta(*op)) for op in
                                                 (lump.operating_point(T, f) for f in fr) if op), key=lambda p: p[0])[1])
                          for T in (8.33, 8.21, 8.09)},
        "voltage_bias_all_stable": bool(np.nanmin(tau_v) > 0),
        "voltage_bias_tau_eff_over_tau_range": [float(np.nanmin(tau_v)), float(np.nanmax(tau_v))],
        "max_stable_load_resistance_ohm": {f"{T:g}": float(np.nanmin(RL_max[:, row(T)])) for T in (8.21, 8.15, 8.09, 8.03)},
        "demo": {"T_bath_K": T_demo, "power_step_W": float(RD["demo_power_step"]),
                 "final_dT_mK": {k: float((v[1][-1] - T0) * 1e3) for k, v in demo.items()},
                 "final_dV_uV": {k: float((v[2][-1] - I0 * lump.R(T0, I0)) * 1e6) for k, v in demo.items()},
                 "final_dI_nA": {k: float((v[3][-1] - I0) * 1e9) for k, v in demo.items()},
                 "operating_current_uA": I0 * 1e6, "operating_voltage_uV": I0 * lump.R(T0, I0) * 1e6},
    }

    # ================= B. WP3：THz 可行性 =================
    write_placeholder_tips(info["rho_ohm_m"], float(CFG["film"]["thickness"]))
    tips = fz.load_tip_table(TIP_CSV)
    f_ir, gap_ratio, tc_film = float(TZ["ir_frequency"]), float(TZ["gap_ratio"]), float(TZ["tc"])
    T_op, B, c1 = float(TZ["operating_temperature"]), float(TZ["bandwidth"]), m3["demodulation"]["linear_coefficients"]["c1"]
    geo = {(r["width_nm"], r["thickness_nm"]): r for r in m3["geometry_sweep"]["rows"]}
    scen = {   # 名称: (响应度 V/W, 工作点电阻 Ω, 说明)
        "A: Fig. 2 device, 10 uA": (m2["sensitivity"]["reference"]["bridge_peak"],
                                    m2["temperature_sweep"]["model_R_ohm_baseline"]["7.8"], "M2"),
        "B: 250 nm x 50 nm near Ic": (geo[(250.0, 50.0)]["responsivity_at_L0.5_V_per_W"], 0.5 * info["R_n_ohm"], "M3, L = 0.5"),
        "C: 50 nm x 20 nm near Ic": (geo[(50.0, 20.0)]["responsivity_at_L0.5_V_per_W"], 0.5 * info["R_n_ohm"] * 12.5, "M3, L = 0.5"),
    }
    noise = {k: fz.noise_density(float(TZ["amp_noise"]), R, T_op, lump.G, resp) for k, (resp, R, _) in scen.items()}
    # 红外锚点：论文 Fig. 2 在 10 μW 下的信噪比（目测），与模型按同一条链算出的信噪比之比
    ref = TZ["ir_reference"]
    f_tip, fe_tip, eta_tip = tips[ref["tip"]]
    eta_ir = float(np.interp(f_ir, f_tip, eta_tip))
    snr_ir_model = float(fz.snr(float(ref["power"]), eta_ir, 1.0, scen["A: Fig. 2 device, 10 uA"][0], c1,
                                noise["A: Fig. 2 device, 10 uA"][0], B))
    anchor = float(ref["snr"]) / snr_ir_model
    freqs = np.arange(0.5, 3.01, 0.125) * 1e12
    A_mb = surface_resistance_ratio(freqs, T_op, tc_film, gap_ratio)
    target = float(TZ["target_snr"])
    req = {}
    for tip, (ft, fe, eta) in tips.items():
        e = np.interp(freqs, ft, eta)
        for name, (resp, _, _) in scen.items():
            p = fz.required_power(e, A_mb, resp, c1, noise[name][0], B, target)
            req[(tip, name)] = (p, p / anchor)                       # (绝对链, 红外锚定)
    pick = lambda arr, f: float(np.interp(f, freqs, arr))
    out["wp3_thz"] = {
        "operating_temperature_K": T_op, "bandwidth_Hz": B, "target_snr": target, "c1": c1,
        "gap_frequency_THz": {f"{T:g}": float(gap_frequency(T, tc_film, gap_ratio)) / 1e12 for T in (4.2, 6.7, 7.79, 8.27)},
        "absorption_ratio": {f"{T:g} K": {f"{f:g} THz": float(surface_resistance_ratio(f * 1e12, T, tc_film, gap_ratio)[0])
                                          for f in (0.25, 0.5, 1.0, 2.0, 3.0)} for T in (6.7, 7.79, 8.27)},
        "scenarios": {k: {"responsivity_V_per_W": v[0], "resistance_ohm": v[1], "source": v[2],
                          "noise_V_per_rtHz": noise[k][0], "noise_parts_V_per_rtHz": noise[k][1],
                          "NEP_absorbed_W_per_rtHz": noise[k][0] / v[0]} for k, v in scen.items()},
        "ir_anchor": {"power_W": float(ref["power"]), "snr_by_eye": float(ref["snr"]), "eta_ir_placeholder": eta_ir,
                      "snr_model": snr_ir_model, "anchor_factor": anchor,
                      # 交叉核对：按锚定结果，场景 B 在红外下 SNR = 1 所需的入射功率（论文称约 50 nW 仍可成像）
                      "ir_power_for_snr1_scenario_B_W": float(ref["power"]) / float(ref["snr"])
                      * scen["A: Fig. 2 device, 10 uA"][0] / scen["B: 250 nm x 50 nm near Ic"][0]
                      * noise["B: 250 nm x 50 nm near Ic"][0] / noise["A: Fig. 2 device, 10 uA"][0]},
        "placeholder_eta": {tip: {f"{f:g} THz": float(np.interp(f * 1e12, ft, eta)) for f in (0.5, 1.0, 2.0, 3.0)}
                            for tip, (ft, fe, eta) in tips.items()},
        "placeholder_enhancement": {tip: {f"{f:g} THz": float(np.interp(f * 1e12, ft, fe)) for f in (0.5, 1.0, 2.0, 3.0)}
                                    for tip, (ft, fe, eta) in tips.items()},
        "required_power_W": {f"{tip} | {name}": {f"{f:g} THz": {"absolute": pick(p_abs, f * 1e12), "ir_anchored": pick(p_anc, f * 1e12)}
                                                 for f in (0.5, 1.0, 2.0, 3.0)} for (tip, name), (p_abs, p_anc) in req.items()},
        "sources_W": TZ["sources"],
    }
    (ROOT / "reports" / "m4_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

    # ================= 图 =================
    figdir = ROOT / "figures"
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    a = ax[0, 0]
    im = a.pcolormesh(Tb, fr, L, norm=LogNorm(0.03, 10), cmap="viridis", shading="nearest")
    a.contour(Tb, fr, np.nan_to_num(L, nan=0.0), levels=[1.0], colors="w", linewidths=1.5)
    for T, st, lab in ((T_run, "w--", "lumped onset"), (paper, "r:", "paper onset")):
        a.axvline(T, color=st[0], ls=st[1:], lw=1)
        a.text(T + 0.004, 0.9, f"{lab}\n{T:.2f} K", color=st[0], fontsize=8, va="top")
    fig.colorbar(im, ax=a, label="loop gain  $I^2 (dR/dT)/G$")
    a.set(xlabel="bath temperature (K)", ylabel="operating point  $R/R_n$",
          title="(a) Loop gain; white contour: loop gain = 1")
    a = ax[0, 1]
    stable = np.where(tau_c > 0, tau_c, np.nan)
    im = a.pcolormesh(Tb, fr, stable, norm=LogNorm(1, 100), cmap="magma_r", shading="nearest")
    a.contourf(Tb, fr, np.nan_to_num(tau_c, nan=1.0) < 0, levels=[0.5, 1.5], colors=["0.75"], hatches=["//"])
    fig.colorbar(im, ax=a, label="$\\tau_{eff}/\\tau$ (slower near the boundary)")
    a.set(xlabel="bath temperature (K)", ylabel="operating point  $R/R_n$",
          title=f"(b) Current bias ($R_L$ = {R_cur:g} Ω): hatched = unstable (thermal runaway)")
    a = ax[1, 0]
    a.semilogy(Tb, np.nanmin(RL_max, axis=0), "C0-", label="largest $R_L$ that keeps every operating point stable")
    a.axhline(R_cur, color="C3", ls="--", label=f"paper circuit: {R_cur:g} Ω in series")
    a.axhline(lump.R_n, color="C2", ls=":", label=f"bridge normal resistance {lump.R_n:.2f} Ω")
    a.axhline(R_volt, color="k", ls="-.", label=f"voltage bias: {R_volt:g} Ω shunt")
    a.set(xlabel="bath temperature (K)", ylabel="load resistance $R_L$ (Ω)", ylim=(5e-3, 1e4),
          title="(c) How stiff may the bias source be?")
    a.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 0.9))
    a = ax[1, 1]
    for (name, (t, T, V, _)), st in zip(demo.items(), ("C3-", "C0-")):
        a.plot(t * 1e9, (V - V[0]) * 1e6, st, label=name)
    a.axvline(5 * lump.tau * 1e9, color="0.5", ls=":", lw=0.8)
    a.set(xlabel="time (ns)", ylabel="change of bridge voltage (μV)", yscale="symlog",
          title=f"(d) {float(RD['demo_power_step']) * 1e12:g} pW step at {T_demo} K, mid-transition")
    a.set_yscale("symlog", linthresh=1e-3)
    a.legend(fontsize=8)
    fig.savefig(figdir / "m4_stability.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    a = ax[0, 0]
    fl = np.linspace(0.1, 3.0, 120) * 1e12
    for T, st in ((6.7, "C0-"), (7.79, "C1-"), (T_op, "C3-")):
        a.plot(fl / 1e12, surface_resistance_ratio(fl, T, tc_film, gap_ratio), st, label=f"{T} K")
        a.axvline(gap_frequency(T, tc_film, gap_ratio) / 1e12, color=st[:2], ls=":", lw=0.8)
    a.axhline(1.0, color="k", lw=0.6)
    a.set(xlabel="frequency (THz)", ylabel="absorption relative to normal state",
          title="(a) Mattis-Bardeen absorption (dotted: gap frequency 2Δ(T)/h)")
    a.legend(fontsize=8)
    a = ax[0, 1]
    b2 = a.twinx()
    for k, (tip, (ft, fe, eta)) in enumerate(tips.items()):
        m = ft < 10e12
        a.semilogy(ft[m] / 1e12, eta[m], f"C{k}-", label=f"{tip}: absorbed / incident (left)")
        b2.semilogy(ft[m] / 1e12, fe[m], f"C{k}:", label=f"{tip}: field enhancement (right)")
    a.set(xlabel="frequency (THz)", ylabel="absorbed power per incident watt",
          title="(b) Tip inputs: PLACEHOLDER model (ASSUMED), not simulation")
    b2.set_ylabel("field enhancement")
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = b2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower right")
    a = ax[1, 0]
    for k, tip in enumerate(tips):
        for (name, _), st in zip(scen.items(), ("-", "--", ":")):
            a.semilogy(freqs / 1e12, req[(tip, name)][1], f"C{k}{st}", label=f"{tip} | {name}")
    for src, (flo, fhi, p) in TZ["sources"].items():
        a.plot([flo, fhi], [p, p], color="0.4", lw=3, alpha=0.5)
        a.text(flo, p * 1.3, src, fontsize=7, color="0.3")
    a.set(xlabel="frequency (THz)", ylabel=f"incident power for SNR = {target:g} in {B:g} Hz (W)",
          title="(c) Required source power (anchored to the IR experiment)")
    a.legend(fontsize=6, ncol=2)
    a = ax[1, 1]
    names = list(scen)
    for k, part in enumerate(("amplifier", "johnson", "thermal_fluctuation")):
        a.bar(np.arange(len(names)) + (k - 1) * 0.25, [noise[n][1][part] * 1e9 for n in names], width=0.25, label=part.replace("_", " "))
    a.set_yscale("log")
    a.set_xticks(np.arange(len(names)), [n.split(":")[0] for n in names])
    a.set(ylabel="voltage noise density (nV/√Hz)", title="(d) Preliminary noise terms per scenario (amplifier value ASSUMED)")
    a.legend(fontsize=8)
    fig.savefig(figdir / "m4_thz_feasibility.png", dpi=200)

    # ================= 摘要 =================
    s = out["wp2_stability"]
    print("集总参数：", {k: (float(f"{v:.4g}") if isinstance(v, (int, float)) else v) for k, v in s["lumped"].items()})
    print("失控起始 K：", {k: round(v, 3) for k, v in s["runaway_onset_K"].items()}, "；w·G/R_n 需 ×", round(factor, 2))
    print("L_max(T)：", {k: round(v, 2) for k, v in s["L_max_vs_T"].items()}, "；β：", {k: round(v, 1) for k, v in s["beta_at_L_max"].items()})
    print("电压偏置全稳定：", s["voltage_bias_all_stable"], "τ_eff/τ 范围", [round(v, 3) for v in s["voltage_bias_tau_eff_over_tau_range"]])
    print("保持稳定的最大 R_L (Ω)：", {k: round(v, 2) for k, v in s["max_stable_load_resistance_ohm"].items()})
    h_ = s["literature_sheet_resistance_case"]
    print("文献方块电阻算例：", {k: (float(f"{v:.4g}") if isinstance(v, (int, float)) else v) for k, v in h_.items() if k != "max_stable_load_resistance_ohm"},
          "最大 R_L:", {k: (round(v, 1) if v else v) for k, v in h_["max_stable_load_resistance_ohm"].items()})
    print("时域演示：", {k: ({a: float(f"{b:.3g}") for a, b in v.items()} if isinstance(v, dict) else float(f"{v:.4g}")) for k, v in s["demo"].items()})
    w = out["wp3_thz"]
    print("能隙频率 THz：", {k: round(v, 3) for k, v in w["gap_frequency_THz"].items()})
    print("吸收比：", {T: {f: round(v, 3) for f, v in d.items()} for T, d in w["absorption_ratio"].items()})
    for k, v in w["scenarios"].items():
        print(f"  {k:28s} ℜ = {v['responsivity_V_per_W']:.3g} V/W，e_n = {v['noise_V_per_rtHz'] * 1e9:.2f} nV/√Hz，NEP = {v['NEP_absorbed_W_per_rtHz']:.2e} W/√Hz")
    print("红外锚点：", {k: float(f"{v:.3g}") for k, v in w["ir_anchor"].items()})
    print("占位 FE：", {t: {f: float(f"{v:.3g}") for f, v in d.items()} for t, d in w["placeholder_enhancement"].items()})
    print("占位 η：", {t: {f: float(f"{v:.2e}") for f, v in d.items()} for t, d in w["placeholder_eta"].items()})
    for k, v in w["required_power_W"].items():
        print(f"  {k:48s}", {f: f"{d['ir_anchored']:.1e}" for f, d in v.items()}, "(绝对链 1 THz:", f"{v['1 THz']['absolute']:.1e})")
    print(f"用时 {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

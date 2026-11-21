#!/usr/bin/env python
"""M4 入口：WP2 集总电–热稳定性分析 + WP3 THz 可行性评估。

用法：python scripts/run_m4.py      （约 1 分钟）
输入：reports/m2_results.json、reports/m3_results.json（WP1 的响应度和解调系数）；
      针尖数据：如果有 data/thz/tip_data.csv 就用它（真实仿真结果），否则用占位模型
      data/thz/tip_placeholder.csv（每次运行重新生成，ASSUMED）。两个文件的列相同：
      frequency_THz, tip_type, field_enhancement, absorbed_power_per_incident_W
输出：figures/m4_stability.png、figures/m4_thz_feasibility.png、reports/m4_results.json
"""
import dataclasses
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
TIP_PLACEHOLDER = ROOT / "data" / "thz" / "tip_placeholder.csv"
TIP_USER = ROOT / "data" / "thz" / "tip_data.csv"
FR = np.linspace(0.05, 0.95, 91)            # 工作点 R/R_n 的扫描


def write_placeholder_tips(rho, thickness):
    """生成占位的针尖数据 CSV（ASSUMED，不是仿真结果）。格式与简介规定的输入一致。"""
    a, NA, cut = float(CFG["tip"]["radius"]), float(TZ["numerical_aperture"]), float(TZ["current_cutoff"])
    freqs = np.r_[np.arange(0.5, 3.01, 0.125), float(TZ["ir_frequency"]) / 1e12] * 1e12
    lines = ["# 占位数据（ASSUMED），不是电磁仿真结果。由 scripts/run_m4.py 按 params/default.yaml 的 thz 段生成，每次运行都会重写。",
             "# 真实的针尖仿真结果请另存为 data/thz/tip_data.csv（列相同），脚本会优先使用它，不会覆盖。",
             f"# 参考薄膜：电阻率 {rho:.3g} Ω·m、厚 {thickness * 1e9:g} nm（方块电阻 {rho / thickness:.2f} Ω）；最后一行是红外参考点（880 cm^-1）。",
             "# field_enhancement：针尖下方电场 / 入射场振幅；absorbed_power_per_incident_W：正常态薄膜吸收功率 / 入射功率",
             "frequency_THz,tip_type,field_enhancement,absorbed_power_per_incident_W"]
    for name, tip in TZ["tips"].items():
        for f in freqs:
            if f > 10e12:
                fe = float(TZ["ir_enhancement"])
            elif tip["kind"] == "flat":
                fe = float(tip["enhancement"])
            else:
                fe = float(fz.resonant_enhancement(f, float(tip["enhancement"]), float(tip["gain"]),
                                                   [float(x) for x in np.atleast_1d(tip["f0"])], float(tip["q"])))
            eta = float(fz.placeholder_eta(f, fe, fz.film_surface_resistance(f, rho, thickness), a, NA, cut))
            lines.append(f"{f / 1e12:.4g},{name},{fe:.4g},{eta:.4g}")
    TIP_PLACEHOLDER.parent.mkdir(parents=True, exist_ok=True)
    TIP_PLACEHOLDER.write_text("\n".join(lines) + "\n", encoding="utf-8")


def l_max(lump, T):
    """集总模型在浴温 T 下沿转变边缘的最大回路增益。"""
    return max(lump.loop_gain(*op) for op in (lump.operating_point(T, f) for f in FR) if op is not None)


def stability_summary(lump, paper):
    """失控起始温度；把起始温度移到论文值所需的单参数倍数；各浴温下保持稳定的最大负载电阻。"""
    onset = brentq(lambda T: l_max(lump, T) - 1, 8.0, 8.44)
    rep = dataclasses.replace
    factor = lambda make: brentq(lambda s: l_max(make(s), paper) - 1, 1.0, 1000.0)
    rl = {}
    for T in (8.33, 8.27, 8.21, 8.15, 8.09, 8.03):
        ops = [op for op in (lump.operating_point(T, f) for f in FR) if op is not None and lump.loop_gain(*op) > 1]
        rl[f"{T:g}"] = float(min(lump.R(*op) * (1 + lump.beta(*op) + lump.loop_gain(*op)) / (lump.loop_gain(*op) - 1)
                                 for op in ops)) if ops else None
    # 大回路增益极限：R_L,max → R + G/(β_I·I)，由热导和临界电流斜率决定
    op = max((op for op in (lump.operating_point(8.03, f) for f in FR) if op), key=lambda o: lump.loop_gain(*o))
    return {"runaway_onset_K": onset,
            "factor_on_G_to_match_paper": factor(lambda s: rep(lump, G=lump.G * s, C=lump.C * s)),
            "factor_on_width_to_match_paper": factor(lambda s: rep(lump, width=lump.width * s)),
            "max_stable_load_resistance_ohm": rl,
            "asymptote_at_8.03K": {"R_ohm": float(lump.R(*op)), "G_over_betaI_I_ohm": float(lump.G / (lump.beta_I * op[1]))},
            "L_max_vs_T": {f"{T:g}": float(l_max(lump, T)) for T in (8.39, 8.33, 8.27, 8.21, 8.15, 8.09, 8.03)}}


def main():
    t0 = time.time()
    out = {}
    m2 = json.loads((ROOT / "reports" / "m2_results.json").read_text())
    m3 = json.loads((ROOT / "reports" / "m3_results.json").read_text())

    # ================= A. WP2：集总电–热稳定性 =================
    # 基准：整片膜用 M2 桥区台阶的校准值（D82）；对照：方块电阻取文献范围的上限 2.0 Ω。两者都在 M3 的检验温度上标定
    lump, info = lumped_from_2d(CFG)
    lump_hi, info_hi = lumped_from_2d(CFG, rho_scale=float(CFG["fig4_device"]["rho_scale"]) * 2.0 / info["sheet_resistance_ohm"])
    KEY_HI = "sheet resistance 2.0 ohm (literature upper bound)"       # M3 里同一个对照算例的名字
    R_cur, R_volt, paper = float(RD["series_resistance"]), float(RD["shunt_resistance"]), float(RD["paper_runaway_onset"])
    Tb = np.linspace(8.0, 8.44, 89)
    L = np.full((FR.size, Tb.size), np.nan)
    tau_c, tau_v, RL_max = L.copy(), L.copy(), L.copy()
    for j, T in enumerate(Tb):
        for i, f in enumerate(FR):
            op = lump.operating_point(T, f)
            if op is None:
                continue
            l_, b_, R = lump.loop_gain(*op), lump.beta(*op), lump.R(*op)
            L[i, j] = l_
            tau_c[i, j] = lump.tau_eff(*op, R_cur) / lump.tau
            tau_v[i, j] = lump.tau_eff(*op, R_volt) / lump.tau
            RL_max[i, j] = R * (1 + b_ + l_) / (l_ - 1) if l_ > 1 else np.inf      # 稳定要求 R_L 小于它
    summ, summ_hi = stability_summary(lump, paper), stability_summary(lump_hi, paper)
    # 时域演示：失控区内的中点工作点，加一个小的光功率台阶
    T_demo = float(RD["demo_bath_temperature"])
    T0, I0 = lump.operating_point(T_demo, 0.5)
    # 恒流下这个工作点不稳定，偏离按 exp[(ℒ − 1)·t/τ] 增长。台阶要赶在数值误差长大之前加上（不超过 6 个增长时间），
    # 否则桥往哪边跳由舍入误差决定，不由光功率决定
    t_step = min(5 * lump.tau, 6 * lump.tau / max(lump.loop_gain(T0, I0) - 1, 1e-9))
    step = lambda t: float(RD["demo_power_step"]) if t > t_step else 0.0
    demo = {}
    for name, R_L in (("current bias", R_cur), ("voltage bias", R_volt)):
        t, T, I = lump.simulate(T0, 60 * lump.tau, T_demo, I0 * (R_L + lump.R(T0, I0)), R_L, step, t_breaks=[t_step])
        demo[name] = (t, T, I * lump.R(T, I), I)
    beta_at = lambda lm, T: float(max(((lm.loop_gain(*op), lm.beta(*op)) for op in
                                       (lm.operating_point(T, f) for f in FR) if op), key=lambda p: p[0])[1])
    strip = lambda d: {k: v for k, v in d.items() if k != "sweep"}
    out["wp2_stability"] = {
        "series_resistance_ohm": R_cur, "shunt_resistance_ohm": R_volt, "paper_runaway_onset_K": paper,
        "baseline_film": {"description": "whole film at the sheet resistance calibrated from the bridge steps of Fig. 2(c)",
                          "lumped": {**strip(info), "C_J_per_K": lump.C, "tc_K": lump.tc, "width_K": lump.width,
                                     "beta_I_uA_per_K": lump.beta_I * 1e6}, **summ,
                          "runaway_onset_2d_K": m3["critical_current"]["runaway"]["baseline"]["T_runaway_K"],
                          "runaway_onset_2d_bracket_K": m3["critical_current"]["runaway"]["baseline"]["bracket_K"]},
        "comparison_film": {"description": "sheet resistance 2.0 ohm, upper end of the literature range for 50 nm sputtered Nb",
                            "lumped": {**strip(info_hi), "C_J_per_K": lump_hi.C}, **summ_hi,
                            "runaway_onset_2d_K": m3["critical_current"]["runaway"][KEY_HI]["T_runaway_K"],
                            "runaway_onset_2d_bracket_K": m3["critical_current"]["runaway"][KEY_HI]["bracket_K"]},
        "beta_at_L_max": {f"{T:g}": beta_at(lump, T) for T in (8.33, 8.27, 8.21, 8.09)},
        "voltage_bias_all_stable": bool(np.nanmin(tau_v) > 0),
        "voltage_bias_tau_eff_over_tau_range": [float(np.nanmin(tau_v)), float(np.nanmax(tau_v))],
        "demo": {"T_bath_K": T_demo, "power_step_W": float(RD["demo_power_step"]),
                 "final_dT_mK": {k: float((v[1][-1] - T0) * 1e3) for k, v in demo.items()},
                 "final_dV_uV": {k: float((v[2][-1] - I0 * lump.R(T0, I0)) * 1e6) for k, v in demo.items()},
                 "final_dI_nA": {k: float((v[3][-1] - I0) * 1e9) for k, v in demo.items()},
                 "time_to_90pct_ns": {k: float((v[0][np.argmax(np.abs(v[2] - v[2][0]) >= 0.9 * abs(v[2][-1] - v[2][0]))] - t_step) * 1e9)
                                      for k, v in demo.items()},
                 "operating_current_uA": I0 * 1e6, "operating_voltage_uV": I0 * lump.R(T0, I0) * 1e6},
    }

    # ================= B. WP3：THz 可行性 =================
    rho_ref, d_ref = m2["calibration"]["rho_n_ohm_m"], float(TZ["reference_thickness"])
    write_placeholder_tips(rho_ref, d_ref)
    tip_file = TIP_USER if TIP_USER.exists() else TIP_PLACEHOLDER
    tips = fz.load_tip_table(tip_file)
    f_ir, gap_ratio = float(TZ["ir_frequency"]), float(TZ["gap_ratio"])
    B, c1, target = float(TZ["bandwidth"]), m3["demodulation"]["linear_coefficients"]["c1"], float(TZ["target_snr"])
    freqs = np.arange(0.5, 3.01, 0.125) * 1e12
    fz.check_coverage(tips, np.r_[freqs, f_ir])
    geo = {(r["width_nm"], r["thickness_nm"]): r for r in m3["geometry_sweep"]["rows"]}
    beta_B = beta_at(lump, float(TZ["operating_temperature"]))
    # 方案: 响应度 (V/W)、薄膜 (ρ, d)、工作温度与 Tc、工作点电阻、Johnson 噪声修正 1 + 2β、来源
    scen = {
        "A: Fig. 2 device, 10 uA": dict(resp=m2["sensitivity"]["reference"]["bridge_peak"], film=(rho_ref, 50e-9),
                                        T=m2["sensitivity"]["T_bridge_K"], tc=8.5,
                                        R=m2["temperature_sweep"]["model_R_ohm_baseline"]["7.8"], xi=1.0,
                                        note="M2 adjusted model, bridge peak; R is the baseline-model device resistance at 7.8 K"),
        "B: 250 nm x 50 nm near Ic": dict(resp=geo[(250.0, 50.0)]["responsivity_at_L0.5_V_per_W"], film=(info["rho_ohm_m"], 50e-9),
                                          T=float(TZ["operating_temperature"]), tc=float(TZ["tc"]), R=0.5 * info["R_n_ohm"],
                                          xi=1 + 2 * beta_B, note=f"M3 geometry sweep at loop gain 0.5 (film {info['sheet_resistance_ohm']:.2f} ohm/sq)"),
        "C: 50 nm x 20 nm near Ic": dict(resp=geo[(50.0, 20.0)]["responsivity_at_L0.5_V_per_W"], film=(info["rho_ohm_m"], 20e-9),
                                         T=float(TZ["operating_temperature"]), tc=float(TZ["tc"]), R=0.5 * info["R_n_ohm"] * 12.5,
                                         xi=1 + 2 * beta_B, note=f"M3 geometry sweep at loop gain 0.5 (film {info['rho_ohm_m'] / 20e-9:.2f} ohm/sq, 20 nm)"),
    }
    noise = {k: fz.noise_density(float(TZ["amp_noise"]), s["R"], s["T"], lump.G, s["resp"], s["xi"]) for k, s in scen.items()}
    rs_ratio = lambda f, s: fz.film_surface_resistance(f, *s["film"]) / fz.film_surface_resistance(f, rho_ref, d_ref)
    absorb = {k: surface_resistance_ratio(freqs, s["T"], s["tc"], gap_ratio) for k, s in scen.items()}
    # 红外锚点：论文 Fig. 2（方案 A 的器件）在 10 μW 下的信噪比（目测）与模型按同一条链算出的信噪比之比
    ref, kA = TZ["ir_reference"], "A: Fig. 2 device, 10 uA"
    f_tip, fe_tip, eta_tip = tips[ref["tip"]]
    eta_ir = float(np.interp(f_ir, f_tip, eta_tip) * rs_ratio(f_ir, scen[kA]))
    snr_ir_model = float(fz.snr(float(ref["power"]), eta_ir, 1.0, scen[kA]["resp"], c1, noise[kA][0], B))
    anchor = float(ref["snr"]) / snr_ir_model
    fe_ir = float(np.interp(f_ir, f_tip, fe_tip))
    req = {}
    for tip, (ft, fe, eta) in tips.items():
        for name, s in scen.items():
            e = np.interp(freqs, ft, eta) * rs_ratio(freqs, s)
            p = fz.required_power(e, absorb[name], s["resp"], c1, noise[name][0], B, target)
            req[(tip, name)] = (p, p / anchor)                       # (绝对链, 红外锚定)
    pick = lambda arr, f: float(np.interp(f, freqs, arr))
    # 短针尖场增强的扫描：所需功率 ∝ 1/FE²
    fe0 = float(np.interp(1e12, *tips["akiyama"][:2]))
    scan = {f"FE = {fe:g}": {name: {f"{f:g} THz": pick(req[("akiyama", name)][1], f * 1e12) * (fe0 / fe) ** 2 for f in (1.0, 2.0, 3.0)}
                             for name in scen} for fe in TZ["enhancement_scan"]}
    # 与光源对照：各频点的裕量 = 光源功率 / 所需功率
    points = [(f"gas laser {f:g} THz", f, p, p) for f, p in TZ["gas_laser_lines"]]
    points += [(name, 0.5 * (v[0] + v[1]), v[2], v[3]) for name, v in TZ["sources"].items()]
    margins = {src: {"frequency_THz": f, "power_W": [plo, phi],
                     "margin": {f"{tip} | {name}": [plo / pick(p_anc, f * 1e12), phi / pick(p_anc, f * 1e12)]
                                for (tip, name), (_, p_anc) in req.items()}} for src, f, plo, phi in points}
    out["wp3_thz"] = {
        "tip_data_file": str(tip_file.relative_to(ROOT)), "tip_data_is_placeholder": tip_file == TIP_PLACEHOLDER,
        "reference_film": {"rho_ohm_m": rho_ref, "thickness_m": d_ref, "sheet_resistance_ohm": rho_ref / d_ref},
        "bandwidth_Hz_absolute_chain_only": B, "target_snr": target, "c1": c1,
        "gap_frequency_THz": {f"{T:g}": float(gap_frequency(T, float(TZ["tc"]), gap_ratio)) / 1e12 for T in (4.2, 6.7, 7.79, float(TZ["operating_temperature"]))},
        "absorption_ratio": {f"{T:g} K": {f"{f:g} THz": float(surface_resistance_ratio(f * 1e12, T, float(TZ["tc"]), gap_ratio)[0])
                                          for f in (0.25, 0.5, 1.0, 2.0, 3.0)} for T in (6.7, 7.79, float(TZ["operating_temperature"]))},
        "scenarios": {k: {"responsivity_V_per_W": s["resp"], "film_sheet_resistance_ohm": s["film"][0] / s["film"][1],
                          "film_thickness_nm": s["film"][1] * 1e9, "temperature_K": s["T"], "resistance_ohm": s["R"],
                          "johnson_factor": s["xi"], "note": s["note"], "noise_V_per_rtHz": noise[k][0],
                          "noise_parts_V_per_rtHz": noise[k][1], "NEP_absorbed_W_per_rtHz": noise[k][0] / s["resp"],
                          "eta_scale_vs_reference_film": {f"{f:g} THz": float(rs_ratio(f * 1e12, s)) for f in (0.5, 1.0, 2.0, 3.0)}}
                      for k, s in scen.items()},
        "ir_anchor": {"power_W": float(ref["power"]), "snr_by_eye": float(ref["snr"]), "field_enhancement_ir": fe_ir,
                      "eta_ir": eta_ir, "snr_model": snr_ir_model, "anchor_factor": anchor,
                      "anchor_factor_for_ir_enhancement": {f"{x:g}": anchor * (fe_ir / x) ** 2 for x in (10.0, 45.0, 100.0)},
                      # 只检验响应度之比 B/A：η 和锚定因子在这里约掉
                      "ir_power_for_snr1_scenario_B_W": float(ref["power"]) / float(ref["snr"]) * scen[kA]["resp"]
                      / scen["B: 250 nm x 50 nm near Ic"]["resp"] * noise["B: 250 nm x 50 nm near Ic"][0] / noise[kA][0]},
        "tip_enhancement": {tip: {f"{f:g} THz": float(np.interp(f * 1e12, ft, fe)) for f in (0.5, 1.0, 1.5, 2.0, 3.0)}
                            for tip, (ft, fe, eta) in tips.items()},
        "tip_eta_reference_film": {tip: {f"{f:g} THz": float(np.interp(f * 1e12, ft, eta)) for f in (0.5, 1.0, 2.0, 3.0)}
                                   for tip, (ft, fe, eta) in tips.items()},
        "required_power_W": {f"{tip} | {name}": {f"{f:g} THz": {"absolute": pick(p_abs, f * 1e12), "ir_anchored": pick(p_anc, f * 1e12)}
                                                 for f in (0.5, 1.0, 1.5, 2.0, 3.0)} for (tip, name), (p_abs, p_anc) in req.items()},
        "short_tip_enhancement_scan_ir_anchored_W": scan,
        "source_margins": margins,
    }
    (ROOT / "reports" / "m4_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

    # ================= 图 =================
    figdir = ROOT / "figures"
    fig, ax = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    fig.suptitle(f"Lumped model, baseline film {info['sheet_resistance_ohm']:.2f} Ω/sq (calibrated from Fig. 2(c); literature 1.4–2.0), "
                 f"transition width {lump.width} K (by eye from Fig. 4a)", fontsize=10)
    onset = summ["runaway_onset_K"]
    a = ax[0, 0]
    im = a.pcolormesh(Tb, FR, L, norm=LogNorm(0.03, 10), cmap="viridis", shading="nearest")
    a.contour(Tb, FR, np.nan_to_num(L, nan=0.0), levels=[1.0], colors="w", linewidths=1.5)
    for T, st, lab in ((onset, "w--", "lumped onset"), (paper, "r:", "paper onset")):
        a.axvline(T, color=st[0], ls=st[1:], lw=1)
        a.text(T + 0.004, 0.9, f"{lab}\n{T:.2f} K", color=st[0], fontsize=8, va="top")
    fig.colorbar(im, ax=a, label="loop gain  $I^2 (dR/dT)/G$")
    a.set(xlabel="bath temperature (K)", ylabel="operating point  $R/R_n$",
          title="(a) Loop gain; white contour: loop gain = 1")
    a = ax[0, 1]
    im = a.pcolormesh(Tb, FR, np.where(tau_c > 0, tau_c, np.nan), norm=LogNorm(1, 100), cmap="magma_r", shading="nearest")
    a.contourf(Tb, FR, np.nan_to_num(tau_c, nan=1.0) < 0, levels=[0.5, 1.5], colors=["0.75"], hatches=["//"])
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
    a.axvline(t_step * 1e9, color="0.5", ls=":", lw=0.8)
    a.set(xlabel="time (ns)", ylabel="change of bridge voltage (μV)",
          title=f"(d) {float(RD['demo_power_step']) * 1e12:g} pW step at {T_demo} K, mid-transition")
    a.set_yscale("symlog", linthresh=1e-3)
    a.legend(fontsize=8)
    fig.savefig(figdir / "m4_stability.png", dpi=200)
    plt.close(fig)

    tag = "PLACEHOLDER tip model (ASSUMED)" if tip_file == TIP_PLACEHOLDER else f"tip data: {tip_file.name}"
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 9), constrained_layout=True)
    a = ax[0, 0]
    fl = np.linspace(0.1, 3.0, 120) * 1e12
    for T, st in ((6.7, "C0-"), (7.79, "C1-"), (float(TZ["operating_temperature"]), "C3-")):
        a.plot(fl / 1e12, surface_resistance_ratio(fl, T, float(TZ["tc"]), gap_ratio), st, label=f"{T} K")
        a.axvline(gap_frequency(T, float(TZ["tc"]), gap_ratio) / 1e12, color=st[:2], ls=":", lw=0.8)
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
          title=f"(b) Tip inputs: {tag}; film {rho_ref / d_ref:.2f} Ω/sq")
    a.title.set_fontsize(10)
    b2.set_ylabel("field enhancement")
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = b2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower right")
    a = ax[1, 0]
    for k, tip in enumerate(tips):
        for (name, _), st in zip(scen.items(), ("-", "--", ":")):
            a.semilogy(freqs / 1e12, req[(tip, name)][1], f"C{k}{st}", label=f"{tip} | {name}")
    for src, (flo, fhi, plo, phi) in TZ["sources"].items():
        a.fill_between([flo, fhi], plo, phi, color="0.5", alpha=0.25, lw=0)
        if src.startswith("backward"):                 # 与倍频链重叠：标在右侧
            a.text(fhi + 0.03, np.sqrt(plo * phi), "BWO", fontsize=6, color="0.25", va="center")
        elif "0.5-0.75" in src:                        # 标在下方
            a.text(flo, plo * 0.8, src, fontsize=6, color="0.25", va="top")
        else:
            a.text(flo, phi * 1.15, src, fontsize=6, color="0.25")
    gl = np.array(TZ["gas_laser_lines"], float)
    a.plot(gl[:, 0], gl[:, 1], "k*", ms=9, label="gas-laser lines (discrete)")
    a.set(xlabel="frequency (THz)", ylabel=f"incident power for SNR = {target:g} (W)", ylim=(3e-7, 30), xlim=(0.4, 3.25),
          title=f"(c) Required power: {tag}, anchored to by-eye IR SNR;\nvalid at the paper's detection bandwidth and readout noise (unknown)")
    a.title.set_fontsize(9)
    a.legend(fontsize=6, ncol=2, loc="upper right")
    a = ax[1, 1]
    names = list(scen)
    for k, part in enumerate(("amplifier", "johnson", "thermal_fluctuation")):
        a.bar(np.arange(len(names)) + (k - 1) * 0.25, [noise[n][1][part] * 1e9 for n in names], width=0.25, label=part.replace("_", " "))
    a.set_yscale("log")
    a.set_xticks(np.arange(len(names)), [n.split(":")[0] for n in names])
    a.set(ylabel="voltage noise density (nV/√Hz)", title="(d) Preliminary noise terms per scenario (amplifier value ASSUMED)")
    a.title.set_fontsize(10)
    a.legend(fontsize=8)
    fig.savefig(figdir / "m4_thz_feasibility.png", dpi=200)

    # ================= 摘要 =================
    r3 = lambda v: float(f"{v:.3g}") if isinstance(v, (int, float)) and v is not None else v
    for key in ("baseline_film", "comparison_film"):
        s = out["wp2_stability"][key]
        print(key, {k: r3(v) for k, v in s["lumped"].items()})
        print("   起始 K:", r3(s["runaway_onset_K"]), "二维:", r3(s["runaway_onset_2d_K"]), "| 对上论文所需倍数 G:", r3(s["factor_on_G_to_match_paper"]),
              "w:", r3(s["factor_on_width_to_match_paper"]), "| 最大 R_L:", {k: r3(v) for k, v in s["max_stable_load_resistance_ohm"].items()},
              "| 渐近:", {k: r3(v) for k, v in s["asymptote_at_8.03K"].items()})
        print("   L_max:", {k: r3(v) for k, v in s["L_max_vs_T"].items()})
    s = out["wp2_stability"]
    print("β:", {k: r3(v) for k, v in s["beta_at_L_max"].items()}, "| 电压偏置全稳定:", s["voltage_bias_all_stable"],
          [r3(v) for v in s["voltage_bias_tau_eff_over_tau_range"]])
    print("时域演示:", {k: ({a_: r3(b_) for a_, b_ in v.items()} if isinstance(v, dict) else r3(v)) for k, v in s["demo"].items()})
    w = out["wp3_thz"]
    print("针尖文件:", w["tip_data_file"], "占位:", w["tip_data_is_placeholder"], "| 能隙频率 THz:", {k: r3(v) for k, v in w["gap_frequency_THz"].items()})
    for k, v in w["scenarios"].items():
        print(f"  {k:26s} ℜ={v['responsivity_V_per_W']:.3g} Rs={v['film_sheet_resistance_ohm']:.2f} e_n={v['noise_V_per_rtHz'] * 1e9:.2f} nV "
              f"parts={ {a_: r3(b_ * 1e9) for a_, b_ in v['noise_parts_V_per_rtHz'].items()} } NEP={v['NEP_absorbed_W_per_rtHz']:.2e} η×{ {a_: r3(b_) for a_, b_ in v['eta_scale_vs_reference_film'].items()} }")
    print("红外锚点:", {k: ({a_: r3(b_) for a_, b_ in v.items()} if isinstance(v, dict) else r3(v)) for k, v in w["ir_anchor"].items()})
    print("FE:", {t: {f: r3(v) for f, v in d.items()} for t, d in w["tip_enhancement"].items()})
    for k, v in w["required_power_W"].items():
        print(f"  {k:44s}", {f: f"{d['ir_anchored']:.1e}" for f, d in v.items()}, "| 绝对 1 THz:", f"{v['1 THz']['absolute']:.1e}")
    for k, v in w["short_tip_enhancement_scan_ir_anchored_W"].items():
        print(f"  {k}:", {n.split(":")[0]: {f: f"{p:.1e}" for f, p in d.items()} for n, d in v.items()})
    for src, v in w["source_margins"].items():
        print(f"  {src:42s} f={v['frequency_THz']:g} P={v['power_W']}", {k.replace(' | ', '/').replace('akiyama', 'ak').replace('resonant_long', 'res').split(':')[0]: [r3(x) for x in m] for k, m in v["margin"].items()})
    print(f"用时 {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

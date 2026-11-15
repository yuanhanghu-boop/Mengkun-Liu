#!/usr/bin/env python
"""M5 入口：WP2 的电路仿真（ngspice）、噪声预算、原理图和 PTC 台架分析的演示。

用法：python scripts/run_m5.py      （约 2 分钟；需要 ngspice 和 schemdraw）
输入：reports/m4_results.json（集总模型的标定）、reports/m3_results.json（解调系数）
输出：netlists/*.cir、figures/m5_*.png、reports/m5_results.json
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

from boson.params import load_config
from boson.readout import bench, schematic
from boson.readout import noise as nz
from boson.readout import spice as sp
from boson.readout.lumped import LumpedBridge, PTCThermistor

CFG = load_config()
RD, FE, BN = CFG["readout"], CFG["frontend"], CFG["bench"]
FREQS = (50e3, 100e3)                       # 针尖频率 Ω 及其二次谐波
FRAC = float(FE["fraction"])
NETLISTS = ROOT / "netlists"
TERMS = ("amp_voltage", "thermal_fluctuation", "device_johnson", "shunt", "series", "lead", "feedback", "amp_current")
r4 = lambda x: None if x is None or not np.isfinite(x) else float(f"{x:.4g}")


def load_films():
    """两种薄膜的集总模型（M4 由二维模型标定）和各自的恒流参考温度。"""
    m4 = json.loads((ROOT / "reports" / "m4_results.json").read_text())["wp2_stability"]
    base, lit = m4["baseline_film_0.26_ohm"]["lumped"], m4["literature_film_1.40_ohm"]["lumped"]
    common = dict(tc=base["tc_K"], width=base["width_K"], beta_I=base["beta_I_uA_per_K"] * 1e-6)
    mk = lambda d: LumpedBridge(R_n=d["R_n_ohm"], G=d["G_W_per_K"], C=d["C_J_per_K"], **common)
    return {"baseline film (0.26 ohm/sq)": (mk(base), base["T_ref_K"]),
            "literature film (1.40 ohm/sq)": (mk(lit), lit["T_ref_K"])}


def amplifier(name, tia=False):
    """按 params 建放大器。tia = True 时不带增益电阻网络（跨阻放大器的反馈电阻在网表里单独建模）。"""
    a = FE["amplifiers"][name]
    return sp.Amplifier(name, float(a["e_n"]), float(a["i_n"]), gbw=float(a["gbw"]), gain=float(FE["preamp_gain"]),
                        fc_e=float(a["fc_e"]), fc_i=float(a["fc_i"]), r_in=float(a["r_in"]),
                        r_fb=0.0 if tia else float(a["r_fb"]))


def wiring(**kw):
    base = dict(r_series=float(RD["series_resistance"]), l_lead=float(FE["lead_inductance"]),
                r_shunt=float(FE["shunt_resistance"]), l_loop=float(FE["loop_inductance"]),
                t_cold=float(FE["cold_temperature"]), f_link=float(FE["thermal_link_factor"]),
                r_sense=float(FE["sense_lead_resistance"]), t_lead=float(FE["lead_temperature"]))
    return sp.Wiring(**{**base, **kw})


TIA_LINE = dict(r_feedback=float(FE["tia_feedback_resistance"]), l_tia=float(FE["tia_line_inductance"]),
                r_lead=float(FE["tia_line_resistance"]))
TIA_BYPASS = dict(TIA_LINE, c_bypass=float(FE["tia_bypass_capacitance"]))


def frontends():
    """名称 → (网表种类, 放大器, 布线)。前三个是设计方案，后两个是反例（分流电阻或放大器隔着引线）。"""
    pre, tia = amplifier(FE["preamp"]), amplifier(FE["tia"], tia=True)
    return {
        "current": ("current", pre, wiring()),
        "shunt": ("shunt", pre, wiring()),
        "tia": ("tia", tia, wiring(**TIA_BYPASS)),
        "shunt_remote": ("shunt", pre, wiring(l_loop=float(FE["lead_inductance"]))),
        "tia_no_bypass": ("tia", tia, wiring(**TIA_LINE)),
    }


def analytic_voltage(lump, T, I, amp, w, f, r_shunt):
    """电压前放两种接法的解析噪声预算（r_shunt = None 是恒流）。"""
    return nz.voltage_readout(lump, T, I, amp, w.r_series, r_shunt=r_shunt, t_shunt=w.t_cold, f_link=w.f_link, f=f,
                              r_sense=w.r_sense, t_lead=w.t_lead, c_couple=w.c_couple)


def load_resistance(kind, w):
    """器件看到的直流负载电阻。"""
    if kind == "current":
        return w.r_series
    par = w.r_series * w.r_shunt / (w.r_series + w.r_shunt)
    return par + (max(w.r_lead, 1e-6) if kind == "tia" else 0.0)


# ---------------------------------------------------------------- 瞬态
def transients(lump, T_bath):
    """1 pW 光功率台阶的瞬态：五种接法。前两种同时与 Python 集总模型比较。"""
    T0, I0 = lump.operating_point(T_bath, FRAC)
    fe, out = frontends(), {}
    windows = {"current": {}, "shunt": {}, "tia": dict(t_step=2e-6, t_stop=12e-6, t_print=4e-9),
               "shunt_remote": dict(t_step=0.2e-6, t_stop=4e-6, t_print=1e-9),
               "tia_no_bypass": dict(t_step=0.2e-6, t_stop=4e-6, t_print=1e-9)}
    for name, (kind, amp, w) in fe.items():
        r = sp.transient(kind, lump, T_bath, FRAC, amp, w, **windows[name])
        late = r["T"][r["t"] > 0.6 * r["t"][-1]]
        out[name] = {"trace": r, "stable": sp.is_stable(r, T0), "dT_end": r["T"][-1] - T0, "swing": float(np.ptp(late)),
                     "dI_end": r["I"][-1] - I0}
    for name in ("current", "shunt"):                       # 与 Python 集总模型（无电感）对比
        kind, amp, w = fe[name]
        # ns 时间尺度上隔直电容相当于短路，前放的输入支路（电压引线 + 输入电阻）与偏置电路并联
        R_L = 1 / (1 / load_resistance(kind, w) + 1 / (w.r_sense + amp.r_in))
        t_step = 5 * lump.tau
        _, T, I = lump.simulate(T0, 60 * lump.tau, T_bath, I0 * (R_L + lump.R(T0, I0)), R_L,
                                lambda tt: 1e-12 if tt > t_step else 0.0, t_breaks=[t_step])
        out[name]["python_dT_end"], out[name]["python_dI_end"] = T[-1] - T0, I[-1] - I0
    return (T0, I0), out


# ---------------------------------------------------------------- 回路电感上限
def spice_inductance_limit(lump, T_bath, r_shunt, n_bisect=7):
    """电压偏置（芯片分流）下回路电感的稳定上限：对数二分，稳定与否由瞬态判断。"""
    T0, I0 = lump.operating_point(T_bath, FRAC)
    L_ana = lump.max_inductance(T0, I0, r_shunt)
    amp = amplifier(FE["preamp"])

    def stable(L):
        w = wiring(r_shunt=r_shunt, l_loop=L)
        tau_el = L / (r_shunt + lump.R(T0, I0) * (1 + lump.beta(T0, I0)))
        t_stop = 400 * max(lump.tau, tau_el)
        r = sp.transient("shunt", lump, T_bath, FRAC, amp, w, t_stop=t_stop, t_print=t_stop / 4000)
        return sp.is_stable(r, T0)

    lo, hi = 0.3 * L_ana, 3.0 * L_ana
    if not stable(lo) or stable(hi):
        return L_ana, None
    for _ in range(n_bisect):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if stable(mid) else (lo, mid)
    return L_ana, float(np.sqrt(lo * hi))


def inductance_limits(films):
    out = {}
    for film, (lump, _) in films.items():
        rows = []
        for T_bath in FE["bath_temperatures"]:
            for r_sh in (0.05, float(FE["shunt_resistance"]), 2.0):
                T0, I0 = lump.operating_point(T_bath, FRAC)
                if r_sh >= lump.max_load_resistance(T0, I0):
                    continue
                L_ana, L_sp = spice_inductance_limit(lump, T_bath, r_sh)
                rows.append({"T_bath_K": T_bath, "R_shunt_ohm": r_sh, "loop_gain": r4(lump.loop_gain(T0, I0)),
                             "L_max_analytic_nH": r4(L_ana * 1e9), "L_max_spice_nH": r4(L_sp * 1e9) if L_sp else None})
        out[film] = rows
    return out


# ---------------------------------------------------------------- 噪声预算
def budget_row(lump, T_bath, name, kind, amp, w, signal):
    """一个工作点、一种前端的噪声预算（ngspice），并与解析式对照。不稳定时只返回原因。"""
    T, I = lump.operating_point(T_bath, FRAC)
    ss = nz.small_signal(lump, T, I)
    R_L = load_resistance(kind, w)
    row = {"frontend": name, "T_bath_K": T_bath, "T_K": r4(T), "I_uA": r4(I * 1e6), "R_ohm": r4(ss["R"]),
           "loop_gain": r4(ss["loop_gain"]), "beta": r4(ss["beta"]), "Z_ohm": r4(ss["Z"]), "load_resistance_ohm": r4(R_L),
           "max_load_resistance_ohm": r4(lump.max_load_resistance(T, I)), "amplifier": amp.name}
    kw = dict(t_step=2e-6, t_stop=12e-6, t_print=4e-9) if kind == "tia" else {}
    row["stable"] = sp.is_stable(sp.transient(kind, lump, T_bath, FRAC, amp, w, **kw), T)
    if not row["stable"]:
        return row
    f, H, _ = sp.responsivity(kind, lump, T_bath, FRAC, amp, w)
    Hf = np.abs(np.interp(FREQS, f, H.real) + 1j * np.interp(FREQS, f, H.imag))
    nb = sp.noise_breakdown(kind, lump, T_bath, FRAC, amp, w, freqs=FREQS)
    row["responsivity_V_per_W"] = [r4(h) for h in Hf]
    row["output_noise_nV_rtHz"] = {k: [r4(v * 1e9) for v in nb[k]] for k in (*TERMS, "total")}
    row["nep_terms_W_rtHz"] = {k: [r4(v / h) for v, h in zip(nb[k], Hf)] for k in TERMS}
    nep = nb["total"] / Hf
    row["nep_W_rtHz"] = [r4(x) for x in nep]
    # 信号：针尖接触时吸收功率 P_abs，n 次谐波的方均根幅度 c_n·P_abs/√2；1 Hz 带宽
    row["snr_1Hz"] = [r4(c * signal["P_abs"] / (np.sqrt(2) * x)) for c, x in zip(signal["c"], nep)]
    row["min_power_snr1_1Hz_W"] = [r4(np.sqrt(2) * x / c) for c, x in zip(signal["c"], nep)]
    # 解析式对照（跨阻放大器的解析式不含旁路电容和引线电感，只在低频成立）
    ana = []
    for fr in FREQS:
        if kind == "tia":
            a = nz.tia_readout(lump, T, I, amp, w.r_series, w.r_shunt, w.r_feedback, r_lead=w.r_lead, t_shunt=w.t_cold,
                               t_lead=w.t_lead, f_link=w.f_link, f=fr)
        else:
            a = analytic_voltage(lump, T, I, amp, w, fr, None if kind == "current" else w.r_shunt)
        ana.append(a["nep"])
    row["nep_analytic_W_rtHz"] = [r4(x) for x in ana]
    return row


def amplifier_comparison(lump, T_bath, kind, w):
    """换放大器后的 NEP（解析式；电压前放的两种接法）。"""
    T, I = lump.operating_point(T_bath, FRAC)
    out = {}
    for name in FE["amplifiers"]:
        a = analytic_voltage(lump, T, I, amplifier(name), w, FREQS[0], None if kind == "current" else w.r_shunt)
        out[name] = r4(a["nep"])
    return out


def shunt_design_curve(lump, T_bath, amp):
    """芯片分流方案的设计曲线：NEP、响应度和电感上限随分流电阻的变化（解析式，50 kHz）。"""
    T, I = lump.operating_point(T_bath, FRAC)
    R_max = lump.max_load_resistance(T, I)
    rs = np.geomspace(0.02, 0.98 * min(R_max, 50.0), 80)
    w = wiring()
    res = [analytic_voltage(lump, T, I, amp, w, FREQS[0], r) for r in rs]
    return {"R_shunt": rs, "nep": np.array([x["nep"] for x in res]), "resp": np.abs([x["responsivity"] for x in res]),
            "L_max": np.array([lump.max_inductance(T, I, r) for r in rs]), "R_max": R_max,
            "tfn_nep": np.sqrt(4 * 1.380649e-23 * T**2 * lump.G * w.f_link)}


def tia_parasitic_scan(lump, temps):
    """跨阻放大器方案对引线电感和旁路电容的容忍度（ngspice 瞬态判断稳定；100 kHz 与 50 kHz 响应之比）。"""
    amp, out = amplifier(FE["tia"], tia=True), []
    L_amp = nz.tia_input_inductance(amp, TIA_BYPASS["r_feedback"])
    for L in (0.1e-6, 0.3e-6, 1e-6, 3e-6):
        for C in (0.047e-6, 0.1e-6, 0.47e-6, 2.2e-6):
            w = wiring(**{**TIA_BYPASS, "l_tia": L, "c_bypass": C})
            stable = []
            for T_bath in temps:
                T0, _ = lump.operating_point(T_bath, FRAC)
                r = sp.transient("tia", lump, T_bath, FRAC, amp, w, t_step=2e-6, t_stop=30e-6, t_print=1e-8)
                stable.append(sp.is_stable(r, T0))
            f, H, _ = sp.responsivity("tia", lump, temps[0], FRAC, amp, w)
            h = np.interp(FREQS, f, np.abs(H))
            out.append({"line_inductance_uH": r4(L * 1e6), "bypass_capacitance_uF": r4(C * 1e6), "stable": stable,
                        "load_peak_ohm": r4(w.r_shunt + max(w.r_lead, (L + L_amp) / (C * w.r_lead))),
                        "resonance_kHz": r4(1e-3 / (2 * np.pi * np.sqrt((L + L_amp) * C))), "response_100k_over_50k": r4(h[1] / h[0])})
    return out


def shunt_choices(lump, temps, amp):
    """几个分流电阻取值下的 NEP、电感上限和离稳定上限的余量（解析式，50 kHz）。"""
    w, out = wiring(), []
    for r_sh in (0.1, 0.5, 1.0, 2.0):
        row = {"R_shunt_ohm": r_sh}
        for T_bath in temps:
            T, I = lump.operating_point(T_bath, FRAC)
            R_max = lump.max_load_resistance(T, I)
            if r_sh >= R_max:
                row[f"{T_bath} K"] = "unstable"
                continue
            a = analytic_voltage(lump, T, I, amp, w, FREQS[0], r_sh)
            ring = lump.ringing_inductance(T, I, r_sh)
            row[f"{T_bath} K"] = {"nep_W_rtHz": r4(a["nep"]), "responsivity_V_per_W": r4(abs(a["responsivity"])),
                                  "L_max_nH": r4(lump.max_inductance(T, I, r_sh) * 1e9),
                                  "L_no_ringing_nH": r4(ring[0] * 1e9) if ring else None, "R_shunt_over_limit": r4(r_sh / R_max),
                                  "tau_eff_ns": r4(lump.tau_eff(T, I, r_sh) * 1e9)}
        out.append(row)
    return out


# ---------------------------------------------------------------- 网表文件
def write_netlists(films):
    """把基准薄膜的网表写到 netlists/。每个文件可以单独运行：ngspice -b 文件名，数据写到 out.txt。"""
    NETLISTS.mkdir(exist_ok=True)
    for old in NETLISTS.glob("*.cir"):
        old.unlink()
    lump, T_ref = films["baseline film (0.26 ohm/sq)"]
    T_demo = float(FE["demo_bath_temperature"])
    fe = frontends()
    cols = {"tran": "time v(d) | time v(temp) | time i(Vsen) | time v(out)",
            "ac": "freq Re Im of v(out) | v(d) | i(Vsen), per watt of absorbed power",
            "noise": "freq, output noise density (V/rtHz)"}
    plan = [("current", "tran", T_demo), ("current", "ac", T_ref), ("current", "noise", T_ref),
            ("shunt", "tran", T_demo), ("shunt", "ac", T_demo), ("shunt", "noise", T_demo),
            ("tia", "tran", T_demo), ("tia", "ac", T_demo), ("tia", "noise", T_demo),
            ("shunt_remote", "tran", T_demo), ("tia_no_bypass", "tran", T_demo)]
    names = []
    for name, analysis, T_bath in plan:
        kind, amp, w = fe[name]
        kw = {}
        if analysis == "tran" and name != "current" and name != "shunt":
            kw = dict(t_step=2e-6, t_stop=12e-6, t_print=4e-9) if name == "tia" else dict(t_step=0.2e-6, t_stop=4e-6, t_print=1e-9)
        text = sp.netlist(kind, lump, T_bath, FRAC, amp, w, analysis, **kw).splitlines()
        head = [text[0],
                f"* generated by scripts/run_m5.py (do not edit); front end '{name}', analysis '{analysis}', T_bath = {T_bath} K",
                f"* run: ngspice -b <this file>   ->  out.txt columns: {cols[analysis]}",
                "* thermal node: v(temp) is the bridge temperature in K; 1 A in the thermal circuit = 1 nW"]
        fn = f"{name}_{analysis}_{T_bath:.2f}K.cir"
        (NETLISTS / fn).write_text("\n".join(head + text[1:]) + "\n")
        names.append(fn)
    return names


# ---------------------------------------------------------------- PTC 台架
def bench_demo():
    """用模型生成的数据演示台架分析流程（不是测量数据）。"""
    truth = PTCThermistor(R25=float(BN["R25"]), T_ref=float(BN["T_ref"]), a=float(BN["a"]), G=float(BN["G"]),
                          C=float(BN["G"]) * float(BN["tau"]), R_max=float(BN["R_max"]))
    T_amb, R_sense, R_series = float(BN["ambient"]), float(BN["sense_resistance"]), float(BN["series_resistance"])
    data = bench.synthetic_dataset(truth, T_amb, R_sense, R_series, np.random.default_rng(0))
    fit, res = bench.analyze(data, T_amb, R_sense, R_max=truth.R_max, R_series=R_series)
    return truth, data, fit, res


# ---------------------------------------------------------------- 图
def fig_schematics():
    fig, axes = plt.subplots(3, 1, figsize=(11, 12.5))
    w = wiring(**TIA_BYPASS)
    rs, rsh = f"{w.r_series / 1e3:g} kΩ (300 K)", f"$R_{{sh}}$ {w.r_shunt:g} Ω\n(on chip)"
    schematic.draw_current(axes[0], rs=rs, amp=f"voltage preamp\n({FE['preamp']})")
    schematic.draw_tia(axes[1], rs=rs, rsh=rsh, rf=f"$R_f$ {w.r_feedback / 1e3:g} kΩ",
                       cb=f"$C_{{byp}}$ {w.c_bypass * 1e6:g} μF\n(at chip)", amp=f"op-amp ({FE['tia']})")
    schematic.draw_shunt(axes[2], rs=rs, rsh=rsh, amp=f"voltage preamp\n({FE['preamp']})")
    titles = ("(a) Existing: current bias (source + 2 kΩ), voltage preamp",
              "(b) Voltage bias + transimpedance amplifier: needs a bypass capacitor at the chip",
              "(c) Voltage bias by an on-chip shunt, voltage preamp (recommended starting point)")
    for ax, t in zip(axes, titles):
        ax.set_title(t, loc="left", fontsize=12)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "m5_schematics.png", dpi=110)
    plt.close(fig)


def fig_transients(lump, T_bath, op, tr, limits):
    T0, _ = op
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    panels = [("current", "(a) Current bias (existing circuit): runaway"),
              ("shunt", "(b) On-chip shunt, $L_{loop}$ = 0.1 nH: stable"),
              ("shunt_remote", "(c) Shunt behind 1 μH of wiring: oscillates"),
              ("tia_no_bypass", "(d) TIA through 0.3 μH line, no bypass: oscillates"),
              ("tia", "(e) TIA with bypass capacitor at the chip: stable")]
    for ax, (name, title) in zip(axes.flat, panels):
        r = tr[name]["trace"]
        scale, unit = (1e9, "ns") if r["t"][-1] < 1e-6 else (1e6, "μs")
        dT = r["T"] - T0
        if abs(dT).max() < 1e-3:
            ax.plot(r["t"] * scale, dT * 1e6, "C0")
            ax.set_ylabel("T − T$_0$ (μK)")
        else:
            ax.plot(r["t"] * scale, dT * 1e3, "C3")
            ax.set_ylabel("T − T$_0$ (mK)")
        ax.set(xlabel=f"time ({unit})", title=title)
        ax.grid(alpha=0.3)
    ax = axes[1, 2]
    for (film, rows), c in zip(limits.items(), ("C0", "C1")):
        for T_b, m in zip(FE["bath_temperatures"], ("o", "s")):
            sel = [r for r in rows if r["T_bath_K"] == T_b]
            ax.plot([r["R_shunt_ohm"] for r in sel], [r["L_max_analytic_nH"] for r in sel], c + "-", lw=1)
            ax.plot([r["R_shunt_ohm"] for r in sel], [r["L_max_spice_nH"] or np.nan for r in sel], c + m, mfc="none",
                    label=f"{film.split(' (')[0]}, {T_b} K")
    ax.set(xscale="log", yscale="log", xlabel="shunt resistance (Ω)", ylabel="max loop inductance (nH)",
           title="(f) Loop-inductance limit: line = formula, symbols = ngspice")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.suptitle(f"M5 · ngspice transients, 1 pW absorbed-power step, bath {T_bath} K, mid-transition "
                 f"(loop gain {lump.loop_gain(*op):.2f}); all parasitics ASSUMED", fontsize=12)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "m5_transients.png", dpi=110)
    plt.close(fig)


def fig_noise(films, rows, curves):
    lump, T_ref = films["baseline film (0.26 ohm/sq)"]
    fe = frontends()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax, ax2 = axes[0]
    for name, T_b, c in (("current", T_ref, "C3"), ("shunt", float(FE["demo_bath_temperature"]), "C0"),
                         ("tia", float(FE["demo_bath_temperature"]), "C2")):
        kind, amp, w = fe[name]
        f, H, _ = sp.responsivity(kind, lump, T_b, FRAC, amp, w, f_range=(1e3, 1e8))
        fn, n = sp.output_noise(kind, lump, T_b, FRAC, amp, w, f_range=(1e3, 1e8))
        ax.loglog(f, np.abs(H), c, label=f"{name}, {T_b} K")
        ax2.loglog(fn, n / np.abs(np.interp(fn, f, np.abs(H))), c, label=f"{name}, {T_b} K")
    for a in (ax, ax2):
        for fr in FREQS:
            a.axvline(fr, color="k", ls=":", lw=0.8)
        a.grid(alpha=0.3, which="both")
        a.legend(fontsize=9)
    ax.set(xlabel="frequency (Hz)", ylabel="output per absorbed power (V/W)",
           title="(a) Responsivity at the amplifier output (baseline film)")
    ax2.set(xlabel="frequency (Hz)", ylabel="NEP (W/√Hz)", title="(b) Noise-equivalent power (white amplifier noise)")
    ax = axes[1, 0]
    sel = [r for r in rows["baseline film (0.26 ohm/sq)"] + rows["literature film (1.40 ohm/sq)"] if r.get("stable")]
    x = np.arange(len(sel))
    ax.bar(x, [r["nep_W_rtHz"][0] for r in sel], color="0.85", label="total")
    for k, (term, m) in enumerate(zip(TERMS, "osv^D<>x")):
        v = np.array([r["nep_terms_W_rtHz"][term][0] or np.nan for r in sel])
        ax.plot(x, v, m, color=f"C{k}", ms=6, mfc="none", label=term.replace("_", " "))
    n_base = sum(1 for r in rows["baseline film (0.26 ohm/sq)"] if r.get("stable"))
    ax.axvline(n_base - 0.5, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['frontend']}\n{r['T_bath_K']} K" for r in sel], fontsize=7)
    ax.set(yscale="log", ylim=(1e-17, 3e-12), ylabel="NEP contribution (W/√Hz)",
           title="(c) Noise terms at 50 kHz; left: baseline film, right: literature film")
    ax.legend(fontsize=7, ncol=3, loc="lower left")
    ax.grid(alpha=0.3, axis="y")
    ax = axes[1, 1]
    for (label, cv), st in zip(curves.items(), ("C0-", "C0--", "C1-", "C1--")):
        ax.loglog(cv["R_shunt"], cv["nep"], st, label=label)
        ax.axvline(cv["R_max"], color=st[:2], ls=":", lw=0.8)
    ax.axhline(next(iter(curves.values()))["tfn_nep"], color="gray", lw=0.8)
    ax.text(0.021, next(iter(curves.values()))["tfn_nep"] * 1.08, "thermal-fluctuation limit", fontsize=8, color="gray")
    ax.set(xlabel="on-chip shunt resistance (Ω)", ylabel="NEP at 50 kHz (W/√Hz)",
           title=f"(d) Shunt design curve ({FE['preamp']}); dotted = stability limit")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.suptitle("M5 · Noise budget from ngspice netlists (device parameters from the WP1 model; parasitics ASSUMED)", fontsize=12)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "m5_noise_budget.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- 主程序
def main():
    t0 = time.time()
    films = load_films()
    m3 = json.loads((ROOT / "reports" / "m3_results.json").read_text())["demodulation"]["linear_coefficients"]
    signal = {"P_abs": float(FE["absorbed_power"]), "c": (m3["c1"], m3["c2"])}
    base, T_ref = films["baseline film (0.26 ohm/sq)"]
    T_demo = float(FE["demo_bath_temperature"])

    names = write_netlists(films)
    op, tr = transients(base, T_demo)
    limits = inductance_limits(films)
    fe = frontends()
    rows, amps = {}, {}
    for film, (lump, T_cur) in films.items():
        rows[film] = [budget_row(lump, T_cur, name, *fe[name], signal) for name in ("current", "shunt", "tia")]
        amps[film] = {f"current, {T_cur} K": amplifier_comparison(lump, T_cur, "current", fe["current"][2])}
        for T_bath in FE["bath_temperatures"]:
            rows[film].append(budget_row(lump, T_bath, "current", *fe["current"], signal))
            for name in ("shunt", "tia"):
                rows[film].append(budget_row(lump, T_bath, name, *fe[name], signal))
            amps[film][f"shunt, {T_bath} K"] = amplifier_comparison(lump, T_bath, "shunt", fe["shunt"][2])
    curves = {f"{film.split(' (')[0]}, {T_b} K": shunt_design_curve(lump, T_b, amplifier(FE["preamp"]))
              for film, (lump, _) in films.items() for T_b in FE["bath_temperatures"]}
    temps = [float(t) for t in FE["bath_temperatures"]]
    # 偏置源（2 kΩ 之前）的电压噪声要多大，才与放大器的电压噪声相当：用 2 kΩ 热噪声那一项的传递系数换算
    bias_noise = {}
    for label, T_b, r_sh in (("current", T_ref, None), ("shunt", T_demo, fe["shunt"][2].r_shunt)):
        T, I = base.operating_point(T_b, FRAC)
        a = analytic_voltage(base, T, I, fe[label][1], fe[label][2], FREQS[0], r_sh)
        transfer = a["noise"]["series"] / np.sqrt(4 * 1.380649e-23 * 300.15 * fe[label][2].r_series)
        bias_noise[f"{label}, {T_b} K"] = r4(a["noise"]["amp_voltage"] / transfer * 1e6)
    scan = tia_parasitic_scan(base, temps)
    choices = {film: shunt_choices(lump, temps, amplifier(FE["preamp"])) for film, (lump, _) in films.items()}
    truth, data, fit, res = bench_demo()

    fig_schematics()
    fig_transients(base, T_demo, op, tr, limits)
    fig_noise(films, rows, curves)
    bench.plot_analysis(data, fit, res, float(BN["ambient"]), float(BN["sense_resistance"]), ROOT / "figures" / "m5_bench_demo.png",
                        "M5 · Bench analysis pipeline run on SYNTHETIC data (generated from the PTC model with 0.2 % noise; not measured)",
                        note=f"natural time constant used to generate the data: {truth.tau:g} s", color="C3")

    tia_amp = amplifier(FE["tia"], tia=True)
    out = {
        "operating_point_fraction": FRAC, "frequencies_Hz": list(FREQS),
        "signal": {"absorbed_power_W_ASSUMED": signal["P_abs"], "c1": r4(signal["c"][0]), "c2": r4(signal["c"][1])},
        "netlists": names,
        "transients_baseline_film": {
            "T_bath_K": T_demo, "T0_K": r4(op[0]), "I0_uA": r4(op[1] * 1e6), "power_step_W": 1e-12,
            **{k: {"stable": v["stable"], "dT_end_uK": r4(v["dT_end"] * 1e6), "late_swing_uK": r4(v["swing"] * 1e6),
                   "dI_end_nA": r4(v["dI_end"] * 1e9),
                   **({"python_dT_end_uK": r4(v["python_dT_end"] * 1e6), "python_dI_end_nA": r4(v["python_dI_end"] * 1e9)}
                      if "python_dT_end" in v else {})} for k, v in tr.items()}},
        "loop_inductance_limit": limits,
        "preamp_input_noise_nV_rtHz": {name: [r4(amplifier(name).e_n_at(f) * 1e9) for f in FREQS] for name in FE["amplifiers"]},
        "bias_source_noise_equal_to_amplifier_uV_rtHz": bias_noise,
        "tia_input_inductance_nH": {name: {f"R_f = {rf:g} ohm": r4(nz.tia_input_inductance(amplifier(name), rf) * 1e9)
                                           for rf in (100.0, 1e3, 1e4)} for name in ("LMH6629", "OPA211")},
        "tia_design": {**{k: v for k, v in TIA_BYPASS.items()}, "amplifier": tia_amp.name,
                       "resonance_kHz": r4(1e-3 / (2 * np.pi * np.sqrt((TIA_BYPASS["l_tia"] + nz.tia_input_inductance(tia_amp, TIA_BYPASS["r_feedback"])) * TIA_BYPASS["c_bypass"])))},
        "tia_parasitic_scan_baseline_film": {"temperatures_K": temps, "line_resistance_ohm": TIA_BYPASS["r_lead"],
                                             "device_impedance_ohm": [r4(nz.small_signal(base, *base.operating_point(t, FRAC))["Z"]) for t in temps],
                                             "grid": scan},
        "shunt_choices": choices,
        "noise_budget": rows,
        "nep_by_amplifier_50kHz_W_rtHz": amps,
        "shunt_design_curve": {k: {"R_shunt_ohm": [r4(x) for x in cv["R_shunt"][::8]], "nep_W_rtHz": [r4(x) for x in cv["nep"][::8]],
                                   "L_max_nH": [r4(x * 1e9) for x in cv["L_max"][::8]], "max_load_resistance_ohm": r4(cv["R_max"]),
                                   "thermal_fluctuation_nep_W_rtHz": r4(cv["tfn_nep"])} for k, cv in curves.items()},
        "bench_demo_SYNTHETIC": {
            "note": "模型生成的数据（带 0.2% 噪声），只用来检验分析流程，不是测量结果",
            "generating_parameters": {"R25_ohm": truth.R25, "T_ref_K": truth.T_ref, "a_per_K": truth.a, "G_W_per_K": truth.G, "tau_s": truth.tau},
            "recovered": {"R25_ohm": r4(res["R25"]), "T_ref_K": r4(res["T_ref"]), "a_per_K": r4(res["a"]), "G_W_per_K": r4(res["G"]),
                          "dissipation_exponent": r4(res["exponent"]), "tau_s": r4(res["tau"])},
            "steps": [{k: r4(v) for k, v in s.items()} for s in res["steps"]],
            "series_resistor_sweep": {"R_series_ohm": float(BN["series_resistance"]),
                                      "max_current_mA": r4(res["current_bias"]["I_max"] * 1e3),
                                      "voltage_bias_current_peak_mA": r4(res["current_bias"]["I_peak_voltage_bias"] * 1e3),
                                      "jump_between_supply_V": res["current_bias"]["jump_between_V"],
                                      "predicted_jump_supply_V_from_iv": r4(res["current_bias"]["predicted_jump_V"]),
                                      "predicted_jump_supply_V_from_model": r4(res["current_bias"]["predicted_jump_V_model"])}},
    }
    (ROOT / "reports" / "m5_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

    # ---- 摘要 ----
    print(f"瞬态（基准薄膜，{T_demo} K，ℒ = {base.loop_gain(*op):.2f}）：")
    for k, v in tr.items():
        print(f"  {k:14s} {'稳定' if v['stable'] else '不稳定'}  ΔT_end = {v['dT_end'] * 1e6:.3g} μK，后段摆幅 {v['swing'] * 1e6:.3g} μK")
    print("回路电感上限 (nH)：解析 / ngspice")
    for film, rws in limits.items():
        print("  " + film + "：" + "；".join(f"{r['T_bath_K']} K, {r['R_shunt_ohm']} Ω: {r['L_max_analytic_nH']} / {r['L_max_spice_nH']}" for r in rws))
    print("噪声预算（50 kHz / 100 kHz）：")
    for film, rws in rows.items():
        print("  " + film)
        for r in rws:
            if r["stable"]:
                t = r["nep_terms_W_rtHz"]
                top = sorted(TERMS, key=lambda k: -(t[k][0] or 0))[:2]
                print(f"    {r['frontend']:8s} {r['T_bath_K']} K  ℒ = {r['loop_gain']:<6}  NEP = {r['nep_W_rtHz'][0]:.3g} / {r['nep_W_rtHz'][1]:.3g} W/√Hz"
                      f"（解析 {r['nep_analytic_W_rtHz'][0]:.3g}）  主要项：{top[0]}、{top[1]}  SNR(1 Hz, 1Ω/2Ω) = {r['snr_1Hz'][0]:.3g} / {r['snr_1Hz'][1]:.3g}")
            else:
                print(f"    {r['frontend']:8s} {r['T_bath_K']} K  ℒ = {r['loop_gain']:<6}  不稳定（负载 {r['load_resistance_ohm']} Ω，上限 {r['max_load_resistance_ohm']} Ω）")
    print("跨阻方案的寄生参数扫描（稳定：" + "、".join(f"{t} K" for t in temps) + "；响应比 100k/50k）：")
    for g in scan:
        print(f"    L = {g['line_inductance_uH']} μH, C = {g['bypass_capacitance_uF']} μF: {g['stable']}  {g['response_100k_over_50k']}  (负载峰值 {g['load_peak_ohm']} Ω)")
    print("分流电阻取值：", json.dumps(choices, ensure_ascii=False))
    print("换放大器后的 NEP (W/√Hz, 50 kHz)：", json.dumps(amps, ensure_ascii=False))
    print("台架演示（模型数据）：", out["bench_demo_SYNTHETIC"]["recovered"])
    print(f"完成，用时 {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

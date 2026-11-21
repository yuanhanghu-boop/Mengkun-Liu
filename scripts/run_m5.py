#!/usr/bin/env python
"""M5 入口：WP2 的电路仿真（ngspice）、噪声预算、原理图和 PTC 台架分析的演示。

用法：python scripts/run_m5.py      （4 核约 3 分钟；需要 ngspice 和 schemdraw）
输入：reports/m4_results.json（集总模型的标定）、reports/m3_results.json（解调系数）
输出：netlists/*.cir、figures/m5_*.png、reports/m5_results.json
"""
import dataclasses
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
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
from boson.readout.lumped import LumpedBridge

CFG = load_config()
RD, FE, BN = CFG["readout"], CFG["frontend"], CFG["bench"]
FREQS = (50e3, 100e3)                       # 针尖频率 Ω 及其二次谐波
FRAC = float(FE["fraction"])
FR = np.linspace(0.05, 0.95, 91)            # 沿转变的工作点 R/R_n，用来找最不利的工作点（与 M4 相同）
NETLISTS = ROOT / "netlists"
TERMS = ("amp_voltage", "thermal_fluctuation", "device_johnson", "shunt", "series", "lead", "feedback", "amp_current")
r4 = lambda x: None if x is None or not np.isfinite(x) else float(f"{x:.4g}")
E_SERIES = np.sqrt(4 * 1.380649e-23 * sp.T_REF)             # 1 Ω 电阻在 300.15 K 的热噪声 (V/√Hz)；乘 √R 即 R 的热噪声


def pmap(fn, items, workers=3):
    """并行执行（每个任务主要是一个 ngspice 子进程）。结果顺序与 items 相同。"""
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))


# 两种薄膜的名字（也是 m5_results.json 里的键）。基准：整片膜用 M2 桥区台阶的校准值；对照：方块电阻取文献范围的上限 2.0 Ω（D82）
BASE, COMP = "baseline film", "comparison film (2.0 ohm/sq)"


def load_films():
    """两种薄膜的集总模型（M4 由二维模型标定）和各自的恒流参考温度。"""
    m4 = json.loads((ROOT / "reports" / "m4_results.json").read_text())["wp2_stability"]
    base, lit = m4["baseline_film"]["lumped"], m4["comparison_film"]["lumped"]
    common = dict(tc=base["tc_K"], width=base["width_K"], beta_I=base["beta_I_uA_per_K"] * 1e-6)
    mk = lambda d: LumpedBridge(R_n=d["R_n_ohm"], G=d["G_W_per_K"], C=d["C_J_per_K"], **common)
    return {BASE: (mk(base), base["T_ref_K"]),
            COMP: (mk(lit), lit["T_ref_K"])}


def amplifier(name, tia=False):
    """按 params 建放大器。tia = True 时不带增益电阻网络（跨阻放大器的反馈电阻在网表里单独建模）。"""
    a = FE["amplifiers"][name]
    return sp.Amplifier(name, float(a["e_n"]), float(a["i_n"]), gbw=float(a["gbw"]), gain=float(FE["preamp_gain"]),
                        fc_e=float(a["fc_e"]), fc_i=float(a["fc_i"]), r_in=float(a["r_in"]),
                        r_fb=0.0 if tia else float(a["r_fb"]), a0=float(a["a0"]))


def wiring(**kw):
    base = dict(r_series=float(RD["series_resistance"]), l_lead=float(FE["lead_inductance"]),
                r_shunt=float(FE["shunt_resistance"]), l_loop=float(FE["loop_inductance"]),
                t_cold=float(FE["cold_temperature"]), f_link=float(FE["thermal_link_factor"]),
                r_sense=float(FE["sense_lead_resistance"]), t_lead=float(FE["lead_temperature"]),
                c_couple=float(FE["coupling_capacitance"]))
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


def analytic_tia(lump, T, I, amp, w, f):
    """跨阻前端的解析噪声预算（含旁路电容、引线电感和运放的有限增益）。"""
    return nz.tia_readout(lump, T, I, amp, w.r_series, w.r_shunt, w.r_feedback, r_lead=max(w.r_lead, 1e-6), t_shunt=w.t_cold,
                          t_lead=w.t_lead, f_link=w.f_link, f=f, c_bypass=w.c_bypass, l_line=w.l_tia, l_loop=w.l_loop)


def tia_growth(lump, T, I, amp, w):
    """线性化的跨阻前端里实部最大的极点的实部 (1/s)。正数表示不稳定。"""
    return float(nz.tia_poles(lump, T, I, amp, w.r_series, w.r_shunt, w.r_feedback, r_lead=max(w.r_lead, 1e-6),
                              c_bypass=w.c_bypass, l_line=w.l_tia, l_loop=w.l_loop).real.max())


def worst_case(lump, T_bath, r_shunt=None):
    """沿整个转变（R/R_n = 0.05–0.95）最不利的工作点：最大负载电阻的最小值，给定分流电阻时回路电感上限的最小值。

    偏置点不会正好停在转变中点（扫描偏置、针尖加热都会移动它），所以设计余量要按最不利的工作点算。
    """
    ops = [op for op in (lump.operating_point(T_bath, f) for f in FR) if op is not None and lump.loop_gain(*op) > 1]
    if not ops:
        return np.inf, np.inf
    R_max = min(lump.max_load_resistance(*op) for op in ops)
    L_max = min(lump.max_inductance(*op, r_shunt) for op in ops) if r_shunt is not None else np.inf
    return float(R_max), float(L_max)


def load_resistance(kind, w, amp=None):
    """器件看到的直流负载电阻。跨阻前端要给 amp：运放反相端的直流输入电阻 R_f/(1 + a0) 也串在回路里。"""
    if kind == "current":
        return w.r_series
    par = w.r_series * w.r_shunt / (w.r_series + w.r_shunt)
    return par + (max(w.r_lead, 1e-6) + w.r_feedback / (1 + amp.a0) if kind == "tia" else 0.0)


# ---------------------------------------------------------------- 瞬态
def oscillation_period(t, y):
    """由向上穿过平均值的时刻估计振荡周期 (s)；穿越少于 3 次时返回 None。"""
    y = y - y.mean()
    k = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
    if len(k) < 3:
        return None
    return float(np.median(np.diff(t[k] - y[k] * (t[k + 1] - t[k]) / (y[k + 1] - y[k]))))


def transients(lump, T_bath):
    """1 pW 光功率台阶的瞬态：五种接法。前两种同时与 Python 集总模型比较。"""
    T0, I0 = lump.operating_point(T_bath, FRAC)
    fe, out = frontends(), {}
    # 恒流下工作点不稳定，偏离按 exp[(ℒ − 1)·t/τ] 增长：台阶要赶在数值误差长大之前加上（不超过 6 个增长时间）
    t_cur = min(5 * lump.tau, 6 * lump.tau / max(lump.loop_gain(T0, I0) - 1, 1e-9))
    windows = {"current": dict(t_step=t_cur), "shunt": {}, "tia": dict(t_step=2e-6, t_stop=12e-6, t_print=4e-9),
               "shunt_remote": dict(t_step=0.2e-6, t_stop=4e-6, t_print=1e-9),
               "tia_no_bypass": dict(t_step=0.2e-6, t_stop=4e-6, t_print=1e-9)}
    for name, (kind, amp, w) in fe.items():
        r = sp.transient(kind, lump, T_bath, FRAC, amp, w, **windows[name])
        sel = r["t"] > 0.7 * r["t"][-1]
        swing = float(np.ptp(r["dT"][sel]))
        # 持续振荡时结束时刻的值只是某个相位上的瞬时值，没有意义：改记周期和摆幅
        osc = r["t"] > 0.4 * r["t"][-1]
        period = oscillation_period(r["t"][osc], r["dT"][osc]) if swing > 1e-4 else None
        out[name] = {"trace": r, "stable": sp.is_stable(r), "swing": swing, "period": period,
                     "dT_end": None if period else r["dT"][-1], "dI_end": None if period else r["I"][-1] - I0}
    for name in ("current", "shunt"):                       # 与 Python 集总模型（无电感）对比
        kind, amp, w = fe[name]
        # ns 时间尺度上隔直电容相当于短路，前放的输入支路（电压引线 + 输入电阻）与偏置电路并联
        R_L = 1 / (1 / load_resistance(kind, w) + 1 / (w.r_sense + amp.r_in))
        t_step = windows[name].get("t_step", 5 * lump.tau)
        _, T, I = lump.simulate(T0, 60 * lump.tau, T_bath, I0 * (R_L + lump.R(T0, I0)), R_L,
                                lambda tt: 1e-12 if tt > t_step else 0.0, t_breaks=[t_step])
        out[name]["python_dT_end"], out[name]["python_dI_end"] = T[-1] - T0, I[-1] - I0
    return (T0, I0), out


# ---------------------------------------------------------------- 回路电感上限
def spice_inductance_limit(lump, T_bath, r_shunt, n_bisect=10):
    """电压偏置（芯片分流）下回路电感的稳定上限：对数二分，稳定与否由瞬态判断。返回 (公式值, 稳定的最大值, 不稳定的最小值)。"""
    T0, I0 = lump.operating_point(T_bath, FRAC)
    L_ana = lump.max_inductance(T0, I0, r_shunt)
    amp = amplifier(FE["preamp"])

    def stable(L):
        w = wiring(r_shunt=r_shunt, l_loop=L)
        tau_el = L / (r_shunt + lump.R(T0, I0) * (1 + lump.beta(T0, I0)))
        t_stop = 400 * max(lump.tau, tau_el)
        return sp.is_stable(sp.transient("shunt", lump, T_bath, FRAC, amp, w, t_stop=t_stop, t_print=t_stop / 4000))

    lo, hi = 0.3 * L_ana, 3.0 * L_ana
    if not stable(lo) or stable(hi):
        return L_ana, None, None
    for _ in range(n_bisect):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if stable(mid) else (lo, mid)
    return L_ana, float(lo), float(hi)


def inductance_limits(films):
    """转变中点的回路电感上限：公式值、ngspice 二分得到的区间，以及沿整个转变最不利工作点的公式值。"""
    jobs = []
    for film, (lump, _) in films.items():
        for T_bath in FE["bath_temperatures"]:
            for r_sh in (0.05, float(FE["shunt_resistance"]), 2.0):
                if r_sh < lump.max_load_resistance(*lump.operating_point(T_bath, FRAC)):
                    jobs.append((film, lump, T_bath, r_sh))
    res = pmap(lambda j: spice_inductance_limit(j[1], j[2], j[3]), jobs)
    out = {film: [] for film in films}
    for (film, lump, T_bath, r_sh), (L_ana, lo, hi) in zip(jobs, res):
        T0, I0 = lump.operating_point(T_bath, FRAC)
        out[film].append({"T_bath_K": T_bath, "R_shunt_ohm": r_sh, "loop_gain": r4(lump.loop_gain(T0, I0)),
                          "L_max_analytic_nH": r4(L_ana * 1e9),
                          "L_max_spice_bracket_nH": [r4(lo * 1e9), r4(hi * 1e9)] if lo else None,
                          "spice_bracket_over_analytic": [float(round(lo / L_ana, 4)), float(round(hi / L_ana, 4))] if lo else None,
                          "L_max_worst_case_nH": r4(worst_case(lump, T_bath, r_sh)[1] * 1e9)})
    return out


# ---------------------------------------------------------------- 噪声预算
def budget_row(lump, T_bath, name, kind, amp, w, signal):
    """一个工作点、一种前端的噪声预算（ngspice），并与解析式对照。不稳定时只返回原因。"""
    T, I = lump.operating_point(T_bath, FRAC)
    ss = nz.small_signal(lump, T, I)
    R_L = load_resistance(kind, w, amp)
    row = {"frontend": name, "T_bath_K": T_bath, "T_K": r4(T), "I_uA": r4(I * 1e6), "R_ohm": r4(ss["R"]),
           "loop_gain": r4(ss["loop_gain"]), "beta": r4(ss["beta"]), "Z_ohm": r4(ss["Z"]), "load_resistance_ohm": r4(R_L),
           "max_load_resistance_ohm": r4(lump.max_load_resistance(T, I)),
           "max_load_resistance_worst_case_ohm": r4(worst_case(lump, T_bath)[0]), "amplifier": amp.name}
    kw = dict(t_step=2e-6, t_stop=12e-6, t_print=4e-9) if kind == "tia" else {}
    row["stable"] = sp.is_stable(sp.transient(kind, lump, T_bath, FRAC, amp, w, **kw))
    if not row["stable"]:
        return row
    f, H, _ = sp.responsivity(kind, lump, T_bath, FRAC, amp, w)
    Hf = np.abs(np.interp(FREQS, f, H.real) + 1j * np.interp(FREQS, f, H.imag))
    nb = sp.noise_breakdown(kind, lump, T_bath, FRAC, amp, w, freqs=FREQS)
    row["responsivity_at_output_V_per_W"] = [r4(h) for h in Hf]
    row["output_noise_nV_rtHz"] = {k: [r4(v * 1e9) for v in nb[k]] for k in (*TERMS, "total")}
    row["nep_terms_W_rtHz"] = {k: [r4(v / h) for v, h in zip(nb[k], Hf)] for k in TERMS}
    nep = nb["total"] / Hf
    row["nep_W_rtHz"] = [r4(x) for x in nep]
    # 偏置源的电压噪声与 2 kΩ 的热噪声从同一处注入，传递系数相同：由 2 kΩ 那一项换算出
    # "偏置源每 1 μV/√Hz 的噪声对应多大的 NEP"，以及它等于本行合计 NEP 时的源噪声
    per_uV = nb["series"] / Hf / (E_SERIES * np.sqrt(w.r_series)) * 1e-6
    row["bias_source_nep_per_uV_W_rtHz"] = [r4(x) for x in per_uV]
    row["bias_source_noise_equal_to_total_uV_rtHz"] = [r4(x / y) for x, y in zip(nep, per_uV)]
    # 信号：针尖接触时吸收功率 P_abs，n 次谐波的方均根幅度 c_n·P_abs/√2；1 Hz 带宽
    row["snr_1Hz"] = [r4(c * signal["P_abs"] / (np.sqrt(2) * x)) for c, x in zip(signal["c"], nep)]
    row["min_power_snr1_1Hz_W"] = [r4(np.sqrt(2) * x / c) for c, x in zip(signal["c"], nep)]
    # 解析式对照
    ana = []
    for fr in FREQS:
        if kind == "tia":
            a = analytic_tia(lump, T, I, amp, w, fr)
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
    """芯片分流方案的设计曲线：NEP、响应度和电感上限随分流电阻的变化（解析式，50 kHz，转变中点）。

    曲线画到沿转变最不利工作点的稳定上限为止：再大的分流电阻在转变的低阻一侧不稳定。
    """
    T, I = lump.operating_point(T_bath, FRAC)
    R_mid, R_worst = lump.max_load_resistance(T, I), worst_case(lump, T_bath)[0]
    rs = np.geomspace(0.02, 0.98 * min(R_worst, 50.0), 80)
    w = wiring()
    res = [analytic_voltage(lump, T, I, amp, w, FREQS[0], r) for r in rs]
    return {"R_shunt": rs, "nep": np.array([x["nep"] for x in res]), "resp": np.abs([x["responsivity"] for x in res]),
            "L_max": np.array([lump.max_inductance(T, I, r) for r in rs]), "R_max": R_worst, "R_max_mid": R_mid,
            "tfn_nep": np.sqrt(4 * 1.380649e-23 * T**2 * lump.G * w.f_link)}


def tia_parasitic_scan(lump, temps):
    """跨阻放大器方案对引线电感和旁路电容的容忍度。

    稳定性由 ngspice 瞬态判断，并与线性化模型的极点对照；瞬态算到至少 40 个"引线电感–旁路电容"谐振周期，
    增长很慢的振荡才看得出来。NEP 用解析式（已与 ngspice 逐项对过）。
    """
    amp = amplifier(FE["tia"], tia=True)
    L_amp = nz.tia_input_inductance(amp, TIA_BYPASS["r_feedback"])
    grid = [(L, C) for L in (0.1e-6, 0.3e-6, 1e-6, 3e-6) for C in (0.047e-6, 0.1e-6, 0.47e-6, 2.2e-6)]

    def one(job):
        (L, C), T_bath = job
        w = wiring(**{**TIA_BYPASS, "l_tia": L, "c_bypass": C})
        t_stop = 2e-6 + max(28e-6, 40 * 2 * np.pi * np.sqrt((L + L_amp) * C))
        return sp.is_stable(sp.transient("tia", lump, T_bath, FRAC, amp, w, t_step=2e-6, t_stop=t_stop, t_print=t_stop / 3000))

    flags = pmap(one, [(g, T_bath) for g in grid for T_bath in temps])
    r_in = TIA_BYPASS["r_feedback"] / (1 + amp.a0)                    # 运放反相端的直流输入电阻
    out = []
    for k, (L, C) in enumerate(grid):
        w = wiring(**{**TIA_BYPASS, "l_tia": L, "c_bypass": C})
        ops = [lump.operating_point(T_bath, FRAC) for T_bath in temps]
        t_stop = 2e-6 + max(28e-6, 40 * 2 * np.pi * np.sqrt((L + L_amp) * C))
        growth = [tia_growth(lump, *op, amp, w) for op in ops]
        # 沿整个转变（R/R_n = 0.05–0.95）的极点：有一个工作点不稳定就算不稳定
        worst = [max(tia_growth(lump, *op, amp, w) for op in (lump.operating_point(T_bath, f) for f in FR) if op is not None)
                 for T_bath in temps]
        ratio = []
        for T_bath in temps:                                          # 100 kHz 与 50 kHz 的响应之比，每个温度各算
            f, H, _ = sp.responsivity("tia", lump, T_bath, FRAC, amp, w)
            h = np.interp(FREQS, f, np.abs(H))
            ratio.append(r4(h[1] / h[0]))
        r_line = w.r_lead + r_in
        out.append({"line_inductance_uH": r4(L * 1e6), "bypass_capacitance_uF": r4(C * 1e6),
                    "stable": flags[k * len(temps):(k + 1) * len(temps)],
                    "stable_from_poles": [g < 0 for g in growth],
                    "stable_from_poles_worst_case": [g < 0 for g in worst],
                    "pole_growth_rate_per_s": [r4(g) for g in growth],
                    # 增长或衰减慢到瞬态分辨不出来（低于 0.2/t_stop）的点：以极点为准
                    "marginal_for_transient": [bool(abs(g) < 0.2 / t_stop) for g in growth],
                    "load_peak_estimate_ohm": r4(w.r_shunt + max(r_line, (L + L_amp) / (C * r_line))),
                    "resonance_kHz": r4(1e-3 / (2 * np.pi * np.sqrt((L + L_amp) * C))),
                    "response_100k_over_50k": ratio,
                    "nep_analytic_W_rtHz": [[r4(analytic_tia(lump, *op, amp, w, fr)["nep"]) for fr in FREQS] for op in ops]})
    return out


def tia_capacitor_loop_limit(lump, temps):
    """加了旁路电容之后，"分流电阻–器件–旁路电容"这个小回路的电感上限。

    极点模型二分求临界值，再用 ngspice 在临界值的 0.8 和 1.2 倍各算一次瞬态确认。
    """
    amp, out = amplifier(FE["tia"], tia=True), {}
    for T_bath in temps:
        T0, I0 = lump.operating_point(T_bath, FRAC)
        lo, hi = 0.1e-9, 100e-9
        for _ in range(40):
            mid = np.sqrt(lo * hi)
            lo, hi = (mid, hi) if tia_growth(lump, T0, I0, amp, wiring(**{**TIA_BYPASS, "l_loop": mid})) < 0 else (lo, mid)
        check = pmap(lambda sc: sp.is_stable(sp.transient("tia", lump, T_bath, FRAC, amp, wiring(**{**TIA_BYPASS, "l_loop": sc * lo}),
                                                           t_step=2e-6, t_stop=30e-6, t_print=1e-8)), (0.8, 1.2))
        out[f"{T_bath} K"] = {"limit_from_poles_nH": r4(lo * 1e9), "shunt_loop_formula_nH": r4(lump.max_inductance(T0, I0, wiring().r_shunt) * 1e9),
                              "worst_case_formula_nH": r4(worst_case(lump, T_bath, wiring().r_shunt)[1] * 1e9),
                              "ngspice_stable_at_0.8x": check[0], "ngspice_stable_at_1.2x": check[1]}
    return out


def offset_sensitivity(lump, temps):
    """跨阻放大器直流耦合时运放失调电压 V_os 的影响（集总模型的非线性稳态）。

    V_os 串在器件的偏置回路里：I·(R_L + R(T, I)) = V_th − V_os，R_L 是分流电阻（并 2 kΩ）、引线电阻和
    运放反相端的直流输入电阻 R_f/(1 + a0) 之和。
    小信号：dI/dV_os = −1/(R_L + Z)，Z 是器件的小信号阻抗（ℒ > 1 时为负），不是静态电阻 R。
    """
    w = wiring(**TIA_BYPASS)
    R_L, out = load_resistance("tia", w, amplifier(FE["tia"], tia=True)), {}
    for T_bath in temps:
        T0, I0 = lump.operating_point(T_bath, FRAC)
        V_th = I0 * (R_L + lump.R(T0, I0))
        need = {}
        for frac in (0.4, 0.6):                               # 把工作点移到 R/R_n = frac 所需的失调电压
            T, I = lump.operating_point(T_bath, frac)
            need[frac] = V_th - I * (R_L + lump.R(T, I))
        reach = {}
        for v in (-150e-6, -30e-6, 30e-6, 150e-6):            # 典型失调电压下稳态的 R/R_n 和电流变化
            st = [x for x in lump.steady_states(T_bath, V_th - v, R_L) if x[2]]
            reach[f"{v * 1e6:+.0f} uV"] = [{"R_over_Rn": r4(lump.R(T, I) / lump.R_n), "dI_uA": r4((I - I0) * 1e6)} for T, I, _ in st]
        out[f"{T_bath} K"] = {"load_resistance_ohm": r4(R_L),
                              "dI_per_uV_uA": r4(-1e-6 / (R_L + nz.small_signal(lump, T0, I0)["Z"]) * 1e6),
                              "ohmic_estimate_uA_per_uV": r4(-1e-6 / (R_L + lump.R(T0, I0)) * 1e6),
                              "offset_to_reach_0.4_and_0.6_uV": [r4(need[0.4] * 1e6), r4(need[0.6] * 1e6)],
                              "steady_state_at_offset": reach,
                              "bias_change_that_cancels_uA_per_uV": r4(1 / w.r_shunt)}
    return out


def shunt_choices(lump, temps, amp):
    """几个分流电阻取值下的 NEP、电感上限和离稳定上限的余量（解析式，50 kHz）。

    NEP、响应度在转变中点算；余量给两种：相对转变中点的稳定上限，和相对沿转变最不利工作点的稳定上限。
    """
    w, out = wiring(), []
    for r_sh in (0.1, 0.5, 1.0, 2.0):
        row = {"R_shunt_ohm": r_sh}
        for T_bath in temps:
            T, I = lump.operating_point(T_bath, FRAC)
            R_max = lump.max_load_resistance(T, I)
            R_worst, L_worst = worst_case(lump, T_bath, r_sh)
            if r_sh >= R_worst:
                row[f"{T_bath} K"] = "unstable"
                continue
            a = analytic_voltage(lump, T, I, amp, w, FREQS[0], r_sh)
            ring = lump.ringing_inductance(T, I, r_sh)
            row[f"{T_bath} K"] = {"nep_W_rtHz": r4(a["nep"]), "responsivity_at_input_V_per_W": r4(abs(a["responsivity"])),
                                  "L_max_nH": r4(lump.max_inductance(T, I, r_sh) * 1e9), "L_max_worst_case_nH": r4(L_worst * 1e9),
                                  "L_no_ringing_nH": r4(ring[0] * 1e9) if ring else None, "R_shunt_over_limit": r4(r_sh / R_max),
                                  "R_shunt_over_worst_case_limit": r4(r_sh / R_worst),
                                  "tau_eff_ns": r4(lump.tau_eff(T, I, r_sh) * 1e9)}
        out.append(row)
    return out


# ---------------------------------------------------------------- 网表文件
def write_netlists(films):
    """把基准薄膜的网表写到 netlists/。每个文件可以单独运行：ngspice -b 文件名，数据写到 out.txt。"""
    NETLISTS.mkdir(exist_ok=True)
    for old in NETLISTS.glob("*.cir"):
        old.unlink()
    lump, T_ref = films[BASE]
    T_demo = float(FE["demo_bath_temperature"])
    fe = frontends()
    cols = {"tran": "time v(d) | time v(temp) = T - T0 | time i(Vsen) | time v(out)",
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
                *(["* amplifier voltage and current noise sources are white (plateau values); the budget in the report multiplies",
                   "* these two terms by their 1/f factors (spice.noise_breakdown): this file is under 1 % low at 50 kHz and",
                   "* not valid below about 10 kHz"] if analysis == "noise" else []),
                "* thermal node: v(temp) is the bridge temperature minus the operating-point temperature (K);",
                "*               1 A in the thermal circuit = 1 nW"]
        fn = f"{name}_{analysis}_{T_bath:.2f}K.cir"
        (NETLISTS / fn).write_text("\n".join(head + text[1:]) + "\n")
        names.append(fn)
    return names


# ---------------------------------------------------------------- PTC 台架
def bench_demo():
    """用模型生成的数据演示台架分析流程（不是测量数据）。

    res["sweeps"] 是各次串联电阻扫描的结果（一次会跳变，一次不跳变）。res["current_bias"] 指向会跳变的那一次
    （BN["series_resistance"]），键名与以前相同，供汇总使用。
    """
    truth, T_amb, R_sense, data = bench.demo_dataset(BN)
    fit, res = bench.analyze(data, T_amb, R_sense, R_max=truth.R_max, V_limit=float(BN["supply_limit"]))
    res["current_bias"] = next(s for s in res["sweeps"] if s["R_series"] == float(BN["series_resistance"]))
    return truth, data, fit, res


# ---------------------------------------------------------------- 图
def fig_schematics():
    fig, axes = plt.subplots(3, 1, figsize=(11, 12.5))
    w = wiring(**TIA_BYPASS)
    rs, rsh = f"{w.r_series / 1e3:g} kΩ (300 K)", f"$R_{{sh}}$ {w.r_shunt:g} Ω\n(on chip)"
    pre = amplifier(FE["preamp"])
    kw = dict(rsl=f"$R_{{lead}}$ {w.r_sense:g} Ω\n(sense leads)", rin=f"$R_{{in}}$ {pre.r_in / 1e3:g} kΩ")
    schematic.draw_current(axes[0], rs=rs, amp=f"voltage preamp\n(existing one: model unknown;\nbudget uses {FE['preamp']} class)", **kw)
    schematic.draw_tia(axes[1], rs=rs, rsh=rsh, rf=f"$R_f$ {w.r_feedback / 1e3:g} kΩ",
                       cb=f"$C_{{byp}}$ {w.c_bypass * 1e6:g} μF\n(at chip)", amp=f"op-amp ({FE['tia']})")
    schematic.draw_shunt(axes[2], rs=rs, rsh=rsh, amp=f"voltage preamp\n({FE['preamp']} class)", **kw)
    titles = ("(a) Existing circuit as read from Fig. S1 of the paper: bias source + 2 kΩ (current bias), voltage preamp",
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
        dT = r["dT"]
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
            ax.plot([r["R_shunt_ohm"] for r in sel], [np.sqrt(np.prod(r["L_max_spice_bracket_nH"])) if r["L_max_spice_bracket_nH"] else np.nan
                                                      for r in sel], c + m, mfc="none", label=f"{film.split(' (')[0]}, {T_b} K")
            ax.plot([r["R_shunt_ohm"] for r in sel], [r["L_max_worst_case_nH"] for r in sel], c + ":", lw=1)
    ax.set(xscale="log", yscale="log", xlabel="shunt resistance (Ω)", ylabel="max loop inductance (nH)",
           ylim=(2.2, 9.5))
    ax.set_title("(f) Loop-inductance limit at mid-transition: line = formula,\nsymbols = ngspice; dotted = worst point along the transition", fontsize=10)
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    ax.grid(alpha=0.3, which="both")
    fig.suptitle(f"M5 · ngspice transients, 1 pW absorbed-power step, bath {T_bath} K, mid-transition "
                 f"(loop gain {lump.loop_gain(*op):.2f}); all parasitics ASSUMED", fontsize=12)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "m5_transients.png", dpi=110)
    plt.close(fig)


def fig_noise(films, rows, curves):
    lump, T_ref = films[BASE]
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
    sel = [r for r in rows[BASE] + rows[COMP] if r.get("stable")]
    x = np.arange(len(sel))
    ax.bar(x, [r["nep_W_rtHz"][0] for r in sel], color="0.85", label="total")
    for k, (term, m) in enumerate(zip(TERMS, "osv^D<>x")):
        v = np.array([r["nep_terms_W_rtHz"][term][0] or np.nan for r in sel])
        ax.plot(x, v, m, color=f"C{k}", ms=6, mfc="none", label=term.replace("_", " "))
    n_base = sum(1 for r in rows[BASE] if r.get("stable"))
    ax.axvline(n_base - 0.5, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['frontend']}\n{r['T_bath_K']} K" for r in sel], fontsize=7)
    ax.set(yscale="log", ylim=(1e-17, 3e-12), ylabel="NEP contribution (W/√Hz)",
           title="(c) Noise terms at 50 kHz; left: baseline film, right: comparison film")
    ax.legend(fontsize=7, ncol=3, loc="lower left")
    ax.grid(alpha=0.3, axis="y")
    ax = axes[1, 1]
    for (label, cv), st in zip(curves.items(), ("C0-", "C0--", "C1-", "C1--")):
        ax.loglog(cv["R_shunt"], cv["nep"], st, label=label)
        ax.axvline(cv["R_max"], color=st[:2], ls=":", lw=0.8)
    ax.axhline(next(iter(curves.values()))["tfn_nep"], color="gray", lw=0.8)
    ax.text(0.021, next(iter(curves.values()))["tfn_nep"] * 1.08, "thermal-fluctuation limit", fontsize=8, color="gray")
    ax.set(xlabel="on-chip shunt resistance (Ω)", ylabel="NEP at 50 kHz (W/√Hz)",
           title=f"(d) Shunt design curve ({FE['preamp']} class), mid-transition;\ndotted = stability limit at the worst point along the transition")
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
    base, T_ref = films[BASE]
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
    # 偏置线上的低通：把 2 kΩ 拆成两半，中点对地接电容 C，偏置源噪声流进器件的电流衰减 |1 + jωC·R/4| 倍
    r_s, c_f = fe["current"][2].r_series, float(FE["bias_filter_capacitance"])
    bias_filter = [r4(abs(1 + 2j * np.pi * f * c_f * r_s / 4)) for f in FREQS]
    # 预算里几个 ASSUMED 的寄生参数对合计 NEP 的影响（解析式，50 kHz，基准薄膜）
    sens = {}
    for label, T_b, r_sh in (("current", T_ref, None), ("shunt", T_demo, fe["shunt"][2].r_shunt)):
        T, I = base.operating_point(T_b, FRAC)
        ref = analytic_voltage(base, T, I, fe[label][1], wiring(), FREQS[0], r_sh)["nep"]
        change = lambda **kw: r4(analytic_voltage(base, T, I, fe[label][1], wiring(**kw), FREQS[0], r_sh)["nep"] / ref - 1)
        sens[f"{label}, {T_b} K"] = {"sense_leads_0_ohm": change(r_sense=0.0), "sense_leads_40_ohm": change(r_sense=40.0),
                                     "lead_temperature_200_K": change(t_lead=200.0),
                                     "coupling_capacitor_0.1_uF": change(c_couple=0.1e-6), "coupling_capacitor_10_uF": change(c_couple=10e-6)}
    # 跨阻前端把旁路电容换成 0.1 μF 时的 NEP（解析式；与噪声预算表相同的六个算例）
    small_c, w_small = {}, wiring(**{**TIA_BYPASS, "c_bypass": 0.1e-6})
    for film, (lump, T_cur) in films.items():
        for T_b in (T_cur, *temps):
            small_c[f"{film}, {T_b} K"] = [r4(analytic_tia(lump, *lump.operating_point(T_b, FRAC), fe["tia"][1], w_small, f)["nep"]) for f in FREQS]
    scan = tia_parasitic_scan(base, temps)
    cap_loop = tia_capacitor_loop_limit(base, temps)
    offset = offset_sensitivity(base, temps)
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
            **{k: {"stable": v["stable"], "dT_end_uK": r4(v["dT_end"] * 1e6) if v["dT_end"] is not None else None,
                   "late_swing_uK": r4(v["swing"] * 1e6), "oscillation_period_ns": r4(v["period"] * 1e9) if v["period"] else None,
                   "dI_end_nA": r4(v["dI_end"] * 1e9) if v["dI_end"] is not None else None,
                   **({"python_dT_end_uK": r4(v["python_dT_end"] * 1e6), "python_dI_end_nA": r4(v["python_dI_end"] * 1e9)}
                      if "python_dT_end" in v else {})} for k, v in tr.items()}},
        "loop_inductance_limit": limits,
        "preamp_input_noise_nV_rtHz": {name: [r4(amplifier(name).e_n_at(f) * 1e9) for f in FREQS] for name in FE["amplifiers"]},
        "bias_line_filter": {"capacitance_F_ASSUMED": c_f, "attenuation_at_frequencies": bias_filter,
                             "note": "2 kΩ 拆成 1 kΩ + 1 kΩ，中点对地接电容；偏置源噪声的 NEP 除以这个倍数"},
        "relative_change_of_total_nep_50kHz_baseline_film": sens,
        "tia_nep_with_0.1uF_bypass_W_rtHz": small_c,
        "tia_input_inductance_nH": {name: {f"R_f = {rf:g} ohm": r4(nz.tia_input_inductance(amplifier(name), rf) * 1e9)
                                           for rf in (100.0, 1e3, 1e4)} for name in ("LMH6629", "OPA211")},
        "tia_design": {**{k: v for k, v in TIA_BYPASS.items()}, "amplifier": tia_amp.name,
                       "resonance_kHz": r4(1e-3 / (2 * np.pi * np.sqrt((TIA_BYPASS["l_tia"] + nz.tia_input_inductance(tia_amp, TIA_BYPASS["r_feedback"])) * TIA_BYPASS["c_bypass"])))},
        "tia_parasitic_scan_baseline_film": {"temperatures_K": temps, "line_resistance_ohm": TIA_BYPASS["r_lead"],
                                             "device_impedance_ohm": [r4(nz.small_signal(base, *base.operating_point(t, FRAC))["Z"]) for t in temps],
                                             "ngspice_and_poles_agree": sum(g["stable"] == g["stable_from_poles"] for g in scan),
                                             "grid": scan},
        "tia_capacitor_loop_inductance_limit_baseline_film": cap_loop,
        "tia_offset_voltage_baseline_film": offset,
        "shunt_choices": choices,
        "noise_budget": rows,
        "nep_by_amplifier_50kHz_W_rtHz": amps,
        "shunt_design_curve": {k: {"R_shunt_ohm": [r4(x) for x in cv["R_shunt"][::8]], "nep_W_rtHz": [r4(x) for x in cv["nep"][::8]],
                                   "L_max_nH": [r4(x * 1e9) for x in cv["L_max"][::8]],
                                   "max_load_resistance_worst_case_ohm": r4(cv["R_max"]), "max_load_resistance_mid_transition_ohm": r4(cv["R_max_mid"]),
                                   "thermal_fluctuation_nep_W_rtHz": r4(cv["tfn_nep"])} for k, cv in curves.items()},
        "bench_demo_SYNTHETIC": {
            "note": "模型生成的数据（带 0.2% 噪声），只用来检验分析流程，不是测量结果",
            "generating_parameters": {"R25_ohm": truth.R25, "T_ref_K": truth.T_ref, "a_per_K": truth.a, "G_W_per_K": truth.G, "tau_s": truth.tau},
            "recovered": {"R25_ohm": r4(res["R25"]), "T_ref_K": r4(res["T_ref"]), "a_per_K": r4(res["a"]), "G_W_per_K": r4(res["G"]),
                          "dissipation_exponent": r4(res["exponent"]), "tau_s": r4(res["tau"])},
            "steps": [{k: (v if isinstance(v, (bool, np.bool_)) else r4(v)) for k, v in s.items()} for s in res["steps"]],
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
        end = f"周期 {v['period'] * 1e9:.4g} ns" if v["period"] else f"ΔT_end = {v['dT_end'] * 1e6:.4g} μK"
        print(f"  {k:14s} {'稳定' if v['stable'] else '不稳定'}  {end}，后段摆幅 {v['swing'] * 1e6:.3g} μK")
    print("回路电感上限 (nH)：公式 / ngspice 区间与公式之比 / 最不利工作点")
    for film, rws in limits.items():
        print("  " + film + "：" + "；".join(f"{r['T_bath_K']} K, {r['R_shunt_ohm']} Ω: {r['L_max_analytic_nH']} / {r['spice_bracket_over_analytic']} / {r['L_max_worst_case_nH']}" for r in rws))
    print("噪声预算（50 kHz / 100 kHz）：")
    for film, rws in rows.items():
        print("  " + film)
        for r in rws:
            if r["stable"]:
                t = r["nep_terms_W_rtHz"]
                top = sorted(TERMS, key=lambda k: -(t[k][0] or 0))[:2]
                print(f"    {r['frontend']:8s} {r['T_bath_K']} K  ℒ = {r['loop_gain']:<6}  NEP = {r['nep_W_rtHz'][0]:.3g} / {r['nep_W_rtHz'][1]:.3g} W/√Hz"
                      f"（解析 {r['nep_analytic_W_rtHz'][0]:.3g} / {r['nep_analytic_W_rtHz'][1]:.3g}）  主要项：{top[0]}、{top[1]}"
                      f"  偏置源 {r['bias_source_nep_per_uV_W_rtHz'][0]:.3g} W/√Hz 每 μV/√Hz")
            else:
                print(f"    {r['frontend']:8s} {r['T_bath_K']} K  ℒ = {r['loop_gain']:<6}  不稳定（负载 {r['load_resistance_ohm']} Ω，上限 {r['max_load_resistance_ohm']} Ω）")
    print("跨阻方案的寄生参数扫描（稳定：" + "、".join(f"{t} K" for t in temps) + "；响应比 100k/50k）：")
    for g in scan:
        print(f"    L = {g['line_inductance_uH']} μH, C = {g['bypass_capacitance_uF']} μF: {g['stable']} 极点 {g['stable_from_poles']}"
              f" 最不利 {g['stable_from_poles_worst_case']}  {g['response_100k_over_50k']}  (负载峰值约 {g['load_peak_estimate_ohm']} Ω)"
              f"  NEP {g['nep_analytic_W_rtHz']}{'  临界' if any(g['marginal_for_transient']) else ''}")
    print("旁路电容回路的电感上限：", json.dumps(cap_loop, ensure_ascii=False))
    print("失调电压：", json.dumps(offset, ensure_ascii=False))
    print("寄生参数的影响：", json.dumps(sens, ensure_ascii=False))
    print("跨阻，0.1 μF：", json.dumps(small_c, ensure_ascii=False))
    print("分流电阻取值：", json.dumps(choices, ensure_ascii=False))
    print("换放大器后的 NEP (W/√Hz, 50 kHz)：", json.dumps(amps, ensure_ascii=False))
    print("台架演示（模型数据）：", out["bench_demo_SYNTHETIC"]["recovered"])
    print(f"完成，用时 {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""PTC 台架数据的分析脚本（WP2 第 5 项）。测试步骤见 reports/wp2_bench_test_plan.md。

用法：
  python scripts/analyze_bench.py 数据目录        分析实测数据，结果写回数据目录
  python scripts/analyze_bench.py --demo          用模型生成的数据走一遍流程（不是测量数据），不保留文件
  python scripts/analyze_bench.py --demo --keep 目录    同上，并把示例文件、图和结果留在该目录里看格式

数据目录里的文件（CSV，第一行是列名，# 开头的行是注释）：
  setup.yaml                ambient_C: 环境温度 (°C)；sense_resistance: 电压偏置时回路里的串联电阻（取样电阻，Ω）；
                            steps: {文件名: 台阶前的电源电压 (V)}；
                            series_sweeps: {文件名: 串联电阻 (Ω)}，可选，串联电阻的升压扫描，可以登记几个文件；
                            R_max: 可选，高阻端的饱和电阻 (Ω)；supply_limit: 可选，电源的最高电压 (V)，默认 30；
                            candidate_resistors: 可选，手头有的串联电阻阻值 (Ω) 的列表
  rt_calibration.csv        T_C,R_ohm                小功率下的 R(T)
  iv_voltage_bias.csv       V_supply,V_device,I_A    电压偏置的稳态点（升压）
  iv_voltage_bias_down.csv  V_supply,V_device,I_A    可选：降压的那一遍
  step_*.csv                t_s,I_A[,V_supply]       小电压台阶前后的电流；第三列（同时记录的电源电压）可选
  登记在 series_sweeps 里的文件   V_supply,V_device,I_A    串联电阻的升压扫描；文件名加 _down 的是同一电阻的降压扫描（可选）
  旧格式仍然可用：只有一个 iv_current_bias.csv，阻值写在 setup.yaml 的 series_resistance 里。
输出：bench_analysis.png、bench_results.json
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import numpy as np
import yaml

from boson.params import load_config
from boson.readout import bench

TAG = "SYNTHETIC"                 # 模型生成的示例文件都带这个标记
SYNTHETIC_TITLE = "SYNTHETIC demo data (generated from the PTC model; not measured)"


def read_csv(path):
    """读 CSV：跳过 # 开头的注释行和列名行，按列返回；第二个返回值是文件里有没有 SYNTHETIC 标记。"""
    text = Path(path).read_text(encoding="utf-8-sig")
    rows = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip(' "').startswith("#")]
    return np.loadtxt(rows[1:], delimiter=",", unpack=True, ndmin=2), TAG in text


def load(folder):
    """读数据目录。返回字典：data（结构同 bench.synthetic_dataset 的返回值）、T_amb、R_sense、R_max、V_limit、
    candidates、tagged（带 SYNTHETIC 标记的文件名）。"""
    folder = Path(folder)
    text = (folder / "setup.yaml").read_text(encoding="utf-8-sig")
    setup, tagged = yaml.safe_load(text), (["setup.yaml"] if TAG in text else [])

    def get(name):
        cols, synthetic = read_csv(folder / name)
        if synthetic:
            tagged.append(name)
        return tuple(cols)

    T_c, R = get("rt_calibration.csv")
    data = {"rt": (T_c + 273.15, R), "iv": get("iv_voltage_bias.csv"), "steps": [], "sweeps": []}
    if (folder / "iv_voltage_bias_down.csv").exists():
        data["iv_down"] = get("iv_voltage_bias_down.csv")
    for name, V_s in (setup.get("steps") or {}).items():
        data["steps"].append((float(V_s), *get(name)))
    sweeps = setup.get("series_sweeps") or {}
    if not sweeps and (folder / "iv_current_bias.csv").exists():                    # 旧格式
        sweeps = {"iv_current_bias.csv": setup.get("series_resistance")}
    for name, R_s in sweeps.items():
        down = Path(name).stem + "_down.csv"
        data["sweeps"].append({"name": name, "R_series": float(R_s) if R_s else None, "up": get(name),
                               "down": get(down) if (folder / down).exists() else None})
    return {"data": data, "T_amb": float(setup["ambient_C"]) + 273.15, "R_sense": float(setup["sense_resistance"]),
            "R_max": float(setup.get("R_max", 1e6)), "V_limit": float(setup.get("supply_limit", 30.0)),
            "candidates": tuple(setup.get("candidate_resistors") or bench.CANDIDATE_RESISTORS), "tagged": tagged}


def write_demo(folder):
    """按 params/default.yaml 的 bench 段生成一套示例文件（模型数据）。返回生成数据用的时间常数。

    目录必须是空的，或者只有以前的示例留下的文件：带 SYNTHETIC 标记的 CSV、YAML，以及标明是模型数据的
    bench_results.json 和与它配套的 bench_analysis.png。其他任何文件都可能是实测数据或它的分析结果，拒绝写入。
    """
    def from_demo(f):
        if f.suffix.lower() in (".csv", ".yaml", ".yml"):
            return TAG in f.read_text(encoding="utf-8", errors="replace")
        js = folder / "bench_results.json"
        if f.name in ("bench_results.json", "bench_analysis.png") and js.exists():
            try:
                return bool(json.loads(js.read_text(encoding="utf-8")).get("synthetic_demo"))
            except ValueError:
                return False
        return False

    real = sorted(f.name for f in folder.iterdir() if not from_demo(f))
    if real:
        sys.exit(f"拒绝把示例文件写进 {folder}：其中的 {'、'.join(real)} 不是带 SYNTHETIC 标记的示例文件，也不是示例的输出，"
                 "可能是实测数据或它的分析结果。请换一个空目录。")
    truth, T_amb, R_sense, d = bench.demo_dataset(load_config()["bench"])
    tag = f"# {TAG}: generated from the PTC model by scripts/analyze_bench.py --demo; not measured"
    save = lambda name, cols, arrs: np.savetxt(folder / name, np.column_stack(arrs), delimiter=",", header=tag + "\n" + cols,
                                               comments="", fmt="%.6g")
    save("rt_calibration.csv", "T_C,R_ohm", (d["rt"][0] - 273.15, d["rt"][1]))
    save("iv_voltage_bias.csv", "V_supply,V_device,I_A", d["iv"])
    save("iv_voltage_bias_down.csv", "V_supply,V_device,I_A", d["iv_down"])
    for sw in d["sweeps"]:
        save(sw["name"], "V_supply,V_device,I_A", sw["up"])
        save(Path(sw["name"]).stem + "_down.csv", "V_supply,V_device,I_A", sw["down"])
    steps = {}
    for V_s, t, I in d["steps"]:
        steps[f"step_{V_s:g}V.csv"] = float(V_s)
        save(f"step_{V_s:g}V.csv", "t_s,I_A", (t, I))
    (folder / "setup.yaml").write_text(tag + "\n" + yaml.safe_dump(
        {TAG: "generated from the PTC model; not measured", "ambient_C": T_amb - 273.15, "sense_resistance": R_sense,
         "R_max": truth.R_max, "steps": steps, "series_sweeps": {sw["name"]: sw["R_series"] for sw in d["sweeps"]}},
        sort_keys=False), encoding="utf-8")
    return truth.tau


def report(res, R_sense):
    """把分析结果写成给人看的文字（列表，每项一行）。"""
    iv, num = res["iv"], lambda x, f="{:.1f}": "—" if x is None else f.format(x)
    out = [f"R25 = {res['R25']:.2f} Ω，T_ref = {res['T_ref'] - 273.15:.2f} °C，a = {res['a']:.4f} /K"
           f"（标定点与拟合式的偏差：ln R 的方均根 {res['rt_rms_residual'] * 100:.1f}%），"
           f"平均热导 {res['G'] * 1e3:.3f} mW/K，散热 P ∝ ΔT^{res['exponent']:.2f}",
           f"电压偏置 I–V：电流峰 {iv['I_peak'] * 1e3:.1f} mA（器件电压 {iv['V_at_I_peak']:.2f} V）；"
           + (f"负阻段 |dV/dI| 的最小值 {res['min_dVdI']:.0f} Ω（器件电压 {res['V_at_min_dVdI']:.1f} V 附近）"
              if res["min_dVdI"] else "没有测到负阻段，给不出 |dV/dI| 的最小值")
           + f"；由数据反推的取样电阻 {res['sense_resistance_from_data']:.2f} Ω（登记 {R_sense:g} Ω），"
             f"V_supply 一列的偏移 {res['supply_offset']:+.2f} V"
           + (f"；升压和降压两遍的电流最大相差 {res['iv_up_down_max_diff'] * 100:.1f}%" if res["iv_up_down_max_diff"] is not None else "")]
    for s in res["steps"]:
        if s["valid"]:
            out.append(f"  台阶 {s['V_s']:g} V：τ_eff = {s['tau_eff']:.2f} s，工作点 R = {s['R']:.1f} Ω、ℒ = {s['loop_gain']:.2f}，"
                       f"反推 τ = {s['tau']:.1f} s，C = {s['C']:.3f} J/K")
        else:
            out.append(f"  台阶 {s['V_s']:g} V：不计入平均（原因见下面的警告）")
    if res["tau"] is not None:
        out.append(f"  {sum(s['valid'] for s in res['steps'])} 个台阶的平均：τ = {res['tau']:.1f} s，C = {res['C']:.3f} J/K")
    if res["min_dVdI"]:
        out.append(f"串联电阻的选择（由实测 I–V 预测；电源上限 {res['supply_limit']:g} V"
                   + ("；I–V 太稀，下表只供参考" if iv["sparse"] else "") + "）：")
        for r in res["resistor_table"]:
            if r["jump_V"] is None:
                what = "不跳变" if r["ratio"] < 0.8 else "接近临界值，预测不可靠，不要用"
            else:
                what = f"{r['jump_V']:.2f} V 跳变" + (f"，降压时 {r['return_V']:.2f} V 跳回" if r["return_V"] else "") \
                    + ("" if r["jump_V"] < res["supply_limit"] else "，超过电源上限")
            use = {"no_jump": "；可作不跳变的对照", "jump": "；可用来演示跳变", "": ""}[r["role"]]
            out.append(f"  {r['R']:4g} Ω，|dV/dI| 最小值的 {r['ratio']:.2f} 倍：{what}{use}")
        if not any(r["role"] == "jump" for r in res["resistor_table"]):
            lo, hi = res["jump_window"]
            limit = bench.JUMP_MARGIN * res["supply_limit"]
            if hi is not None and hi >= lo:
                out.append(f"  列出的阻值里没有适合演示跳变的。可用的范围是 {lo:.0f}–{hi:.0f} Ω（|dV/dI| 最小值的 1.5–2 倍，"
                           f"并且预测的跳变电压低于 {limit:.1f} V）：用两个电阻串联凑出这个范围里的阻值，写进 candidate_resistors 再运行")
            elif hi is not None:
                out.append(f"  列出的阻值里没有适合演示跳变的，而且 1.5 倍的电阻（{lo:.0f} Ω）要到 {limit:.1f} V 以上才跳变。"
                           f"能在这个电压以下跳变的最大阻值是 {hi:.0f} Ω（{hi / res['min_dVdI']:.2f} 倍）：回滞会很小，"
                           "升压、降压都用 0.25 V 的步长，并在记录里注明判据 A 只靠很小的回滞")
            else:
                out.append(f"  这只元件在电源上限以下演示不了跳变：阻值到 |dV/dI| 最小值的 1 倍以上时，预测的跳变电压都高于 {limit:.1f} V")
    for s in res["sweeps"]:
        lo, hi = s["steepest_step_between_V"]
        out.append(f"串联电阻扫描 {s['name']}：登记 {s['R_series']:g} Ω，由数据反推 {s['R_series_from_data']:.1f} Ω"
                   + (f"，是 |dV/dI| 最小值的 {s['ratio_to_min_dVdI']:.2f} 倍" if s["ratio_to_min_dVdI"] else "")
                   + f"；最大电流 {s['I_max'] * 1e3:.1f} mA")
        out.append(f"  器件电压变化最陡的一步在电源电压 {lo:g} V 和 {hi:g} V 之间（{s['steepest_step_device_V'][0]:.2f} V 变到 "
                   f"{s['steepest_step_device_V'][1]:.2f} V）")
        pred = lambda j, r: "不跳变" if j is None else f"{j:.1f} V 跳变" + (f"、{r:.1f} V 跳回" if r else "")
        out.append(f"  预测：由实测 I–V，{pred(s['predicted_jump_V'], s['predicted_return_V'])}；"
                   f"由拟合的模型，{pred(s['predicted_jump_V_model'], s['predicted_return_V_model'])}")
        h, top = s["hysteresis_between_V"], s["V_supply_max"]
        verdict = {
            ("down_sweep", True): f"降压扫描与升压扫描在电源电压 {h[0]:g} V 到 {h[1]:g} V 之间不重合（回滞），判定为跳变" if h else "",
            ("down_sweep", False): "降压扫描与升压扫描重合，没有回滞：最陡的一步是连续的陡变，不是跳变",
            ("hysteresis_below_step", None): "没有分辨出回滞，但不能排除跳变：阻值接近或超过临界值，回滞如果有，也小于扫描的步长。"
                                             "在最陡的一步附近用 0.25 V 的步长升压、降压各测一遍",
            ("jump_above_sweep_range", False): f"预测的跳变电压高于这次扫描的最高电压 {top:g} V：扫描范围内不跳变",
            ("iv_prediction", True): "没有降压扫描；按实测 I–V 的预测判定为跳变",
            ("iv_prediction", False): "没有降压扫描；实测 I–V 预测不跳变，最陡的一步按连续的陡变处理。"
                                      "要确认，在这一步附近用 0.25–0.5 V 的步长升压、降压各测一遍，看有没有回滞",
            ("near_critical", None): "判断不了是否跳变：没有降压扫描，阻值又接近或超过临界值。补测降压扫描",
            ("iv_too_sparse", None): "判断不了是否跳变：电压偏置 I–V 在电流峰附近的点太少，又没有降压扫描",
        }[(s["jump_basis"], s["jump"])]
        if s["jump"] and s["predicted_jump_V"]:
            p = s["predicted_jump_V"]
            off = 0.0 if lo <= p <= hi else min(abs(p - lo), abs(p - hi)) / p
            verdict += ("；预测的跳变电压落在最陡的这一步之内" if off == 0 else "；预测的跳变电压紧挨着最陡的这一步（相差不到 1%）"
                        if off < 0.01 else f"；预测的跳变电压与最陡的这一步相差 {off * 100:.0f}%")
        out.append("  " + verdict)
    out += ["警告：" + w for w in res["warnings"]]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="PTC 台架数据分析")
    ap.add_argument("folder", nargs="?", help="数据目录")
    ap.add_argument("--demo", action="store_true", help="用模型生成的数据演示")
    ap.add_argument("--keep", help="演示时把示例文件留在这个目录")
    args = ap.parse_args(argv)
    if not args.demo and not args.folder:
        ap.error("给出数据目录，或者用 --demo")
    tmp, note = None, ""
    if args.demo:
        folder = Path(args.keep) if args.keep else Path((tmp := tempfile.TemporaryDirectory()).name)
        folder.mkdir(parents=True, exist_ok=True)
        note = f"natural time constant used to generate the data: {write_demo(folder):g} s"
    else:
        folder = Path(args.folder)
    cfg = load(folder)
    # 示例文件带 SYNTHETIC 标记。只要 setup.yaml 或任何一个 CSV 带着它，结果就整体标为模型数据
    synthetic = args.demo or bool(cfg["tagged"])
    fit, res = bench.analyze(cfg["data"], cfg["T_amb"], cfg["R_sense"], R_max=cfg["R_max"], V_limit=cfg["V_limit"],
                             candidates=cfg["candidates"])
    bench.plot_analysis(cfg["data"], fit, res, cfg["T_amb"], cfg["R_sense"], folder / "bench_analysis.png",
                        SYNTHETIC_TITLE if synthetic else f"Bench data: {folder}", note=note, color="C3" if synthetic else "k")
    iv = res["iv"]
    out = {"synthetic_demo": bool(synthetic), "synthetic_files": cfg["tagged"],
           "R25_ohm": res["R25"], "T_ref_C": res["T_ref"] - 273.15, "a_per_K": res["a"],
           "G_mean_W_per_K": res["G"], "dissipation_exponent": res["exponent"], "dissipation_K_SI": res["K"],
           "tau_s": res["tau"], "C_J_per_K": res["C"], "steps": res["steps"],
           "voltage_bias_current_peak_A": iv["I_peak"], "voltage_bias_current_peak_V_device": iv["V_at_I_peak"],
           "min_abs_dVdI_ohm": res["min_dVdI"], "V_device_at_min_abs_dVdI": res["V_at_min_dVdI"],
           "iv_points_between_peak_and_twice_peak_voltage": iv["n_near_peak"],
           "rt_fit_rms_residual_of_lnR": res["rt_rms_residual"],
           "sense_resistance_from_data_ohm": res["sense_resistance_from_data"], "supply_reading_offset_V": res["supply_offset"],
           "iv_up_down_max_relative_difference": res["iv_up_down_max_diff"], "supply_limit_V": res["supply_limit"],
           "resistor_table": res["resistor_table"], "jump_resistance_window_ohm": res["jump_window"],
           "series_sweeps": res["sweeps"], "warnings": res["warnings"]}
    (folder / "bench_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    if synthetic:
        print("【模型数据演示，不是测量结果】" + (f"带 SYNTHETIC 标记的文件：{'、'.join(cfg['tagged'])}" if not args.demo else ""))
    print("\n".join(report(res, cfg["R_sense"])))
    if tmp:
        tmp.cleanup()
        print("示例文件、图和结果文件没有保留。要留下来看，加 --keep 目录。")
    else:
        print(f"输出：{folder / 'bench_analysis.png'}、{folder / 'bench_results.json'}")


if __name__ == "__main__":
    main()

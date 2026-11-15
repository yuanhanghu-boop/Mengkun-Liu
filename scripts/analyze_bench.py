#!/usr/bin/env python
"""PTC 台架数据的分析脚本（WP2 第 5 项）。测试步骤见 reports/wp2_bench_test_plan.md。

用法：
  python scripts/analyze_bench.py 数据目录        分析实测数据，结果写回数据目录
  python scripts/analyze_bench.py --demo          用模型生成的数据走一遍流程（不是测量数据）
  python scripts/analyze_bench.py --demo --keep 目录    同上，并把生成的示例文件留在该目录里看格式

数据目录里的文件（CSV，第一行是列名，# 开头的行是注释）：
  setup.yaml             ambient_C: 环境温度；sense_resistance: 电流取样电阻 (Ω)；
                         series_resistance: 跳变实验里串联的电阻 (Ω)，可选；
                         R_max: 可选，高阻端的饱和电阻 (Ω)；steps: {文件名: 台阶前的电源电压 (V)}
  rt_calibration.csv     T_C,R_ohm                小功率下的 R(T)
  iv_voltage_bias.csv    V_supply,V_device,I_A    电压偏置的稳态点，按电源电压从小到大
  iv_current_bias.csv    V_supply,V_device,I_A    可选：串大电阻时逐级升压的稳态点（会出现跳变）
  step_*.csv             t_s,I_A                  小电压台阶后的电流；文件名登记在 setup.yaml 的 steps 里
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
from boson.readout.lumped import PTCThermistor


def read_csv(path):
    """读 CSV：跳过 # 开头的注释行和列名行，按列返回。"""
    rows = [ln for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    return np.loadtxt(rows[1:], delimiter=",", unpack=True)


def load(folder):
    """读数据目录，返回 (data, T_amb, R_sense, R_max, R_series)。"""
    folder = Path(folder)
    setup = yaml.safe_load((folder / "setup.yaml").read_text(encoding="utf-8"))
    T_c, R = read_csv(folder / "rt_calibration.csv")
    data = {"rt": (T_c + 273.15, R), "iv": tuple(read_csv(folder / "iv_voltage_bias.csv")), "steps": []}
    for name, V_s in (setup.get("steps") or {}).items():
        t, I = read_csv(folder / name)
        data["steps"].append((float(V_s), t, I))
    if (folder / "iv_current_bias.csv").exists():
        data["cb"] = tuple(read_csv(folder / "iv_current_bias.csv"))
    R_series = setup.get("series_resistance")
    return (data, float(setup["ambient_C"]) + 273.15, float(setup["sense_resistance"]), float(setup.get("R_max", 1e6)),
            float(R_series) if R_series else None)


def write_demo(folder):
    """按 params/default.yaml 的 bench 段生成一套示例文件（模型数据）。返回生成数据用的时间常数。"""
    bn = load_config()["bench"]
    truth = PTCThermistor(R25=float(bn["R25"]), T_ref=float(bn["T_ref"]), a=float(bn["a"]), G=float(bn["G"]),
                          C=float(bn["G"]) * float(bn["tau"]), R_max=float(bn["R_max"]))
    T_amb, R_sense, R_series = float(bn["ambient"]), float(bn["sense_resistance"]), float(bn["series_resistance"])
    d = bench.synthetic_dataset(truth, T_amb, R_sense, R_series, np.random.default_rng(0))
    tag = "# SYNTHETIC: generated from the PTC model by scripts/analyze_bench.py --demo; not measured"
    save = lambda name, cols, arrs: np.savetxt(folder / name, np.column_stack(arrs), delimiter=",", header=tag + "\n" + cols,
                                               comments="", fmt="%.6g")
    save("rt_calibration.csv", "T_C,R_ohm", (d["rt"][0] - 273.15, d["rt"][1]))
    save("iv_voltage_bias.csv", "V_supply,V_device,I_A", d["iv"])
    save("iv_current_bias.csv", "V_supply,V_device,I_A", d["cb"])
    steps = {}
    for V_s, t, I in d["steps"]:
        steps[f"step_{V_s:g}V.csv"] = float(V_s)
        save(f"step_{V_s:g}V.csv", "t_s,I_A", (t, I))
    (folder / "setup.yaml").write_text(tag + "\n" + yaml.safe_dump(
        {"ambient_C": T_amb - 273.15, "sense_resistance": R_sense, "series_resistance": R_series, "R_max": truth.R_max,
         "steps": steps}))
    return truth.tau


def main():
    ap = argparse.ArgumentParser(description="PTC 台架数据分析")
    ap.add_argument("folder", nargs="?", help="数据目录")
    ap.add_argument("--demo", action="store_true", help="用模型生成的数据演示")
    ap.add_argument("--keep", help="演示时把示例文件留在这个目录")
    args = ap.parse_args()
    if not args.demo and not args.folder:
        ap.error("给出数据目录，或者用 --demo")
    tmp = None
    if args.demo:
        folder = Path(args.keep) if args.keep else Path((tmp := tempfile.TemporaryDirectory()).name)
        folder.mkdir(parents=True, exist_ok=True)
        tau_true = write_demo(folder)
        title, note = "SYNTHETIC demo data (generated from the PTC model; not measured)", f"generated with {tau_true:g} s"
    else:
        folder, title, note = Path(args.folder), f"Bench data: {args.folder}", ""
    # 示例文件带 SYNTHETIC 标记；即使当作普通数据目录来分析，结果也要带着这个标记
    synthetic = args.demo or "SYNTHETIC" in (folder / "setup.yaml").read_text(encoding="utf-8")
    if synthetic and not args.demo:
        title = "SYNTHETIC demo data (generated from the PTC model; not measured)"
    data, T_amb, R_sense, R_max, R_series = load(folder)
    fit, res = bench.analyze(data, T_amb, R_sense, R_max=R_max, R_series=R_series)
    bench.plot_analysis(data, fit, res, T_amb, R_sense, folder / "bench_analysis.png", title, note=note,
                        color="C3" if synthetic else "k")
    out = {"synthetic_demo": bool(synthetic), "R25_ohm": res["R25"], "T_ref_C": res["T_ref"] - 273.15, "a_per_K": res["a"],
           "G_mean_W_per_K": res["G"], "dissipation_exponent": res["exponent"], "tau_s": res["tau"], "C_J_per_K": res["C"],
           "steps": res["steps"],
           "voltage_bias_current_peak_A": res["iv"]["I_peak"], "current_bias": res.get("current_bias")}
    (folder / "bench_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(("【模型数据演示，不是测量结果】\n" if synthetic else "") +
          f"R25 = {res['R25']:.2f} Ω，T_ref = {res['T_ref'] - 273.15:.2f} °C，a = {res['a']:.4f} /K，"
          f"平均热导 {res['G'] * 1e3:.3f} mW/K，散热 P ∝ ΔT^{res['exponent']:.2f}")
    for s in res["steps"]:
        print(f"  台阶 {s['V_s']:g} V：τ_eff = {s['tau_eff']:.2f} s，ℒ = {s['loop_gain']:.2f} → τ = {s['tau']:.1f} s，C = {s['C']:.3f} J/K")
    if res.get("current_bias"):
        cb = res["current_bias"]
        pred = f"{cb['predicted_jump_V']:.1f} V（由实测 I–V）" if cb["predicted_jump_V"] else "不跳变（或没有给 series_resistance）"
        print(f"  串联电阻扫描：最大电流 {cb['I_max'] * 1e3:.1f} mA（电压偏置 I–V 的电流峰值 {cb['I_peak_voltage_bias'] * 1e3:.1f} mA）；"
              f"跳变发生在电源电压 {cb['jump_between_V'][0]:g}–{cb['jump_between_V'][1]:g} V 之间，模型预测 {pred}")
    print(f"输出：{folder / 'bench_analysis.png'}、{folder / 'bench_results.json'}")
    if tmp:
        tmp.cleanup()


if __name__ == "__main__":
    main()

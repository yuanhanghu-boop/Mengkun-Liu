#!/usr/bin/env python
"""M13：把实验室（Daisy）导出的文件夹变成分析用的数据文件夹（setup.yaml 加数组，格式见 reports/wp4_data_delivery.md）。

用法：
  python scripts/import_daisy.py 实验室的文件夹 输出的文件夹 --config import.yaml [--align]

实验室的文件夹：下面（含子文件夹）有 `<名字>-<通道>-fwd.asc`、`<名字>-<通道>-bwd.asc` 和 `<名字>-Parameters.txt`，
一幅扫描一组；温度写在每幅图所在的文件夹名里（Scan_414 的是 `08_c2.79K_20nm_50uW`，2.79 K 是温度计的原始读数）。
文件里没有的东西写在 import.yaml 里：

  signal: PC2X                       信号的通道名（必填）
  quadrature: PC2Y                   可选：另一个分量的通道名；原样存下来（setup.yaml 的 images 里记成 quadrature、quadrature_retrace），
                                     读入时不用它；相位的处理见 boson.inverse.labsignal（M14）
  topography: Z                      可选：形貌的通道名
  backward: retrace | ignore         回程（bwd）当作 retrace 交给分析（现在的做法是与去程取平均），还是不用；默认 retrace
  temperature:
    pattern: "c([0-9.]+)K"           从文件夹名里取温度的正则（第一个括号里的数）；或者
    values: {文件夹名: 温度}          逐个文件夹写
    calibrated: false                false：是温度计的原始读数，分析时按论文 SI 4 的公式换算
  unit: V                            存的数乘 scale 以后的单位
  scale: 1.0
  length_scale: auto | [sx, sy]      名义长度 / 实际长度。扫描器是开环的，名义尺寸不准；auto 表示要从形貌估
  device:
    design: {bridge_length: 1.3e-6, bridge_width: 2.0e-7, taper_slope: 0.6}
    angle: 90.0                      窄桥的轴线相对图的 x 轴（扫描线的方向）的角度，度；大致给，有形貌时会细调
    centre: auto
    topography: {kind: trench, trench_width: 2.5e-7}
  bias_current、tip_radius、notes    可选，原样记下来
  label: measured                    可选：数据的性质，measured（默认）、digitized 或 SYNTHETIC。合成的文件夹（演练用的替身数据）导入时要写 SYNTHETIC

读不懂的地方一律报错，不猜。各幅图的像素数、名义尺寸、扫描转角不一致时不导入（报出哪几幅不同）；只有扫描的偏移不同时，
把偏移记下来，数组不动（偏移是名义值，不能代替配准）。原始文件不改动；输出的数组存成 .npy，数值与原文件逐位相同。
加 --align：导入以后用形貌做对齐（boson.inverse.labgeom），结果写进输出文件夹的 alignment.json。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boson.inverse import daisy, labgeom, measured as ms  # noqa: E402

REQUIRED = ("signal", "temperature", "unit", "device")


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for key in REQUIRED:
        if cfg.get(key) is None:
            raise SystemExit(f"{path} 里缺少 {key}（写法见本脚本开头的说明）")
    t = cfg["temperature"]
    if ("pattern" in t) == ("values" in t):
        raise SystemExit("temperature 里要有 pattern（从文件夹名里取温度的正则）或 values（逐个文件夹写），不能都有或都没有")
    if not isinstance(t.get("calibrated"), bool):
        raise SystemExit("temperature.calibrated 应当写 true 或 false")
    if cfg.get("backward", "retrace") not in ("retrace", "ignore"):
        raise SystemExit("backward 应当是 retrace 或 ignore")
    if cfg.get("label", "measured") not in ms.LABELS:
        raise SystemExit(f"label 应当是 {', '.join(ms.LABELS)} 之一")
    return cfg


def temperature_of(scan, params, cfg):
    """这幅扫描的温度：先看它所在的文件夹名，再看参数文件里记的保存路径的最后一级。"""
    t = cfg["temperature"]
    names = [scan["folder"].name] + ([daisy.saved_folder(params)] if params and daisy.saved_folder(params) else [])
    if "values" in t:
        for name in names:
            if name in t["values"]:
                return float(t["values"][name]), name
        raise SystemExit(f"temperature.values 里没有 {names} 中的任何一个")
    errors = []
    for name in names:
        try:
            return daisy.folder_temperature(name, t["pattern"]), name
        except ValueError as exc:
            errors.append(str(exc))
    raise SystemExit("；".join(errors))


def import_folder(source, out, cfg, log=print):
    """导入。返回 (setup, 说明的列表)。"""
    scans = daisy.find_scans(source)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    notes, images, arrays, records, infos = [], [], {}, [], []
    use_back = cfg.get("backward", "retrace") == "retrace"
    for scan in scans:
        key = (cfg["signal"], "fwd")
        if key not in scan["frames"]:
            notes.append(f"{scan['folder'].name}/{scan['stem']}：没有 {cfg['signal']} 的 fwd 文件，跳过（有的是 {sorted(scan['frames'])}）")
            continue
        params = daisy.read_parameters(scan["parameters"]) if scan["parameters"] else None
        if params is None:
            notes.append(f"{scan['folder'].name}/{scan['stem']}：没有参数文件，采集参数只有 .asc 表头里的那几项")
        t_value, t_from = temperature_of(scan, params, cfg)
        signal, head = daisy.read_asc(scan["frames"][key])
        info = daisy.frame_info(head, scan["frames"][key].name)
        acq = daisy.acquisition(params) if params else {}
        if acq and (acq["columns"], acq["lines"]) != (info["nx"], info["ny"]):
            raise SystemExit(f"{scan['stem']}：参数文件写 {acq['columns']} 列 × {acq['lines']} 行，.asc 是 {info['nx']} × {info['ny']}")
        tag = f"{len(images):02d}_{scan['stem']}"
        item = {"temperature": t_value, "file": f"{tag}_{cfg['signal']}_fwd.npy"}
        arrays[item["file"]] = signal

        def other(channel, direction, what):
            path = scan["frames"].get((channel, direction))
            if path is None:
                return None
            a, h = daisy.read_asc(path)
            if a.shape != signal.shape:
                raise SystemExit(f"{path.name} 的形状 {a.shape} 与 {cfg['signal']} fwd 的 {signal.shape} 不同")
            name = f"{tag}_{channel}_{direction}.npy"
            arrays[name] = a
            return name

        if use_back:
            back = other(cfg["signal"], "bwd", "retrace")
            if back:
                item["retrace"] = back
        if cfg.get("topography"):
            topo = other(cfg["topography"], "fwd", "topography")
            if topo:
                item["topography"] = topo
        extra = {}
        if cfg.get("quadrature"):
            for direction in ("fwd", "bwd"):
                name = other(cfg["quadrature"], direction, "quadrature")
                if name:
                    extra[f"quadrature_{direction}"] = name
                    item["quadrature" if direction == "fwd" else "quadrature_retrace"] = name
        images.append(item)
        infos.append(info)
        records.append({"scan": scan["stem"], "folder": scan["folder"].name, "temperature_from": t_from, "channels": sorted(f"{c} {d}" for c, d in scan["frames"]),
                        "x_offset_m": info["x_offset"], "y_offset_m": info["y_offset"], **{k: v for k, v in acq.items() if v is not None}, **extra})
        if acq.get("not_parsed"):
            notes.append(f"{scan['stem']}：参数文件里这几项读不成数或单位不认识，没有用：{acq['not_parsed']}")
    if len(images) < 2:
        raise SystemExit(f"只找到 {len(images)} 幅带 {cfg['signal']} fwd 的扫描；分析至少要两个温度")
    temps = [item["temperature"] for item in images]
    twice = sorted({t for t in temps if temps.count(t) > 1})
    if twice:
        where = [f"{r['folder']}/{r['scan']}" for r, t in zip(records, temps) if t in twice]
        raise SystemExit(f"同一个温度 {twice} 有几幅扫描（{where}）：读入时同一温度的图会被直接平均，而两次扫描之间有漂移。请只留一幅，或者在 temperature.values 里给它们不同的温度")
    for name in ("topography", "retrace"):
        have = [name in item for item in images]
        if any(have) and not all(have):
            missing = [r["scan"] for r, h in zip(records, have) if not h]
            raise SystemExit(f"只有一部分扫描有 {name}（缺的：{missing}）：要么都有，要么在 import.yaml 里不要它")
    # 各幅图的像素数、名义尺寸、转角要一致
    for key in ("nx", "ny", "x_length", "y_length"):
        values = {round(i[key], 12) if isinstance(i[key], float) else i[key] for i in infos}
        if len(values) != 1:
            raise SystemExit(f"各幅扫描的 {key} 不一致：{[(r['scan'], i[key]) for r, i in zip(records, infos)]}。像素或窗口不同的图不能放在一起分析；请分开导入")
    rotations = {r.get("rotation_deg") for r in records}
    if len(rotations) > 1:
        raise SystemExit(f"各幅扫描的转角不一致：{[(r['scan'], r.get('rotation_deg')) for r in records]}")
    offsets = np.array([[i["x_offset"] or 0.0, i["y_offset"] or 0.0] for i in infos])
    if np.ptp(offsets, axis=0).max() > 0:
        notes.append("各幅扫描的偏移不同（记在 acquisition 里）：数组没有据此挪动，偏移是名义值；器件在各幅图里的位置要靠形貌来定")
    info = infos[0]
    pixel = [info["x_length"] / info["nx"], info["y_length"] / info["ny"]]
    device = dict(cfg["device"])
    setup = {"label": str(cfg.get("label", "measured")), "source": f"imported from Daisy files by scripts/import_daisy.py ({len(images)} scans: {', '.join(r['folder'] + '/' + r['scan'] for r in records)})",
             "pixel": [float(pixel[0]), float(pixel[1])], "fast_axis": "x", "unit": str(cfg["unit"]), "scale": float(cfg.get("scale", 1.0)),
             "temperature": {"calibrated": bool(cfg["temperature"]["calibrated"])}, "images": images, "device": device}
    if cfg.get("length_scale") is not None:
        setup["length_scale"] = cfg["length_scale"]
    for key in ("bias_current", "tip_radius", "notes", "harmonic", "time_constant"):
        if cfg.get(key) is not None:
            setup[key] = cfg[key]
    setup["acquisition"] = records
    setup["import_notes"] = notes
    ms.save_scan(out, setup, arrays)
    for line in notes:
        log("注意：" + line)
    log(f"导入 {len(images)} 幅扫描，{info['nx']} × {info['ny']} 像素，名义像素 {pixel[0] * 1e9:.4g} × {pixel[1] * 1e9:.4g} nm → {out}")
    return setup, notes


def main():
    ap = argparse.ArgumentParser(description="把 Daisy 导出的文件夹变成分析用的数据文件夹")
    ap.add_argument("source")
    ap.add_argument("out")
    ap.add_argument("--config", required=True)
    ap.add_argument("--align", action="store_true", help="导入以后用形貌做对齐，结果写进 alignment.json")
    args = ap.parse_args()
    cfg = load_config(args.config)
    try:
        import_folder(args.source, args.out, cfg)
    except (ValueError, FileNotFoundError) as exc:                      # 文件读不懂：给出说明，不甩一屏的调用栈
        raise SystemExit(f"导入失败：{exc}") from None
    if args.align:
        scan = ms.load_scan(args.out)
        result = labgeom.align_scan(scan)
        Path(args.out, "alignment.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        s = result["scale"]
        print(f"对齐：比例 sx = {s[0]:.3f}，sy = {s[1]:.3f}；转角 {result['angle']:.2f}°；沟槽宽 {result['width'] * 1e9:.0f} nm；"
              f"各幅图的位移（像素）最大 {np.abs(result['shifts_px']).max():.1f}")
        for flag in result["flags"]:
            print("报警：" + flag)


if __name__ == "__main__":
    main()

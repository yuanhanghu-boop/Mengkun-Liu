#!/usr/bin/env python
"""M8 入口：真实数据接口的检验。把合成样本做成"仿真的真实数据"文件夹，读进来、分析，与真值比较。

用法：
  python scripts/run_m8.py demo [--set val|confirm] [-n 样本数]   各种情形下的 Tc 误差：原始网格、裁剪、不等间隔的温度、缺行、
                                                                漂移、合并像素，以及全部加在一起（演示数据）
  python scripts/run_m8.py diag [--set val|confirm] [-n 样本数]   故意给错掩模的位置、角度、桥宽或热化长度，看诊断量报不报
  python scripts/run_m8.py reg                                    只看配准：形貌通道上位移和器件位置定得多准，随扫描窗口的长短和像素大小怎么变
  python scripts/run_m8.py fig2a                                  数字化的 Fig. 2(a)（digitized；先跑 scripts/digitize_fig2a.py，数据在被忽略的
                                                                data/fig2a/）经接口读一遍，只把汇总的数记进 reports/m8_results.json
  python scripts/run_m8.py tables                                 把结果排成表格（Markdown，打印到屏幕）
  python scripts/run_m8.py figure                                 画一个样本的例子 figures/m8_demo.png
除 fig2a 以外全部是合成数据（SYNTHETIC）。--set val 是调诊断界限时用的验证集；写进报告的数用 confirm（M7 的确认集，没有用来调过任何东西）。
诊断界限是在窄桥 1.2 μm 的验证集上定的；窄桥改成 1.30 μm 后（D82）两个数据集都按原样重跑，界限没有重调。
结果写 reports/m8_results.json（confirm）或 reports/m8_dev.json（val）。只用本机 CPU；不需要 PyTorch。
加 --prior-power q --out 目录（M11 的回归用）：正则化的权重换成 |j|^q，结果和图另放，不碰入库的 reports/m8_*.json。q 不是 2 时必须给 --out。
"""
import os
import sys

STAGE = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "demo"
if STAGE in ("demo", "diag"):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

import run_m6 as m6
from boson.inverse import measured as ms

OUT_FIG, OUT_REP = ROOT / "figures", ROOT / "reports"


def _option(name, default=None):
    """命令行里 "--name 值" 或 "--name=值" 的值（工作进程一导入就要用，所以不等 argparse）。"""
    for k, tok in enumerate(sys.argv):
        if tok == name:
            if k + 1 >= len(sys.argv):
                raise SystemExit(f"{name} 后面要跟一个值")
            return sys.argv[k + 1]
        if tok.startswith(name + "="):
            return tok.split("=", 1)[1]
    return default


PRIOR_POWER = float(_option("--prior-power", 2.0))    # 正则化的权重 p = |j|^q 的 q；默认 2（入库的结果用的）
if _option("--out"):
    if Path(_option("--out")).resolve() in (OUT_REP.resolve(), OUT_FIG.resolve(), ROOT):
        raise SystemExit("--out 不能是 reports/、figures/ 或仓库的根目录：入库的 M8 结果不能覆盖")
    OUT_FIG = OUT_REP = Path(_option("--out")).resolve()
elif PRIOR_POWER != 2.0:
    raise SystemExit("--prior-power 不是 2 时必须同时给 --out：入库的 M8 结果是用 |j|² 的权重算的，不能覆盖")
EXTRA = {} if PRIOR_POWER == 2.0 else {"settings": {"prior_power": PRIOR_POWER}}       # 直接调 ms.analyze 的地方带上
SNRS = (10.0, 30.0, 100.0)
REG = ("roi", "bridge_core", "bridge_ends", "taper")
BASE = dict(binning=1, drift=0, drop=(), missing_rows=0)
# 情形：名称 → (demo_scan 的参数, 用哪些信噪比)
CASES = {
    "original": (dict(BASE, crop_half=None), SNRS),               # 原始网格、整个器件、全部温度：与 M7 的做法相同
    "crop": (dict(BASE), (30.0,)),                                # 扫描窗口只取中间 ±2.0 μm
    "crop+temperatures": (dict(BASE, drop=(1, 3, 16, 18)), (30.0,)),
    "crop+missing rows": (dict(BASE, missing_rows=2), (30.0,)),
    "crop+drift (whole pixels)": (dict(BASE, drift=3), (30.0,)),
    "crop+binning": (dict(BASE, binning=2), (30.0,)),
    "crop+binning+drift (half pixels)": (dict(BASE, binning=2, drift=3), (30.0,)),
    "demo, 25 nm pixels": (dict(binning=1), SNRS),                # 全部加在一起，但不合并像素（漂移是整数个像素）
    "demo": (dict(), SNRS),                                       # 演示数据的默认设置：50 nm 像素，漂移是半个像素的整数倍
    # 对照：最初的设计——模型建在数据的网格上，各幅图只按整数像素对齐（亚像素位移当成零）
    "demo, model on the data grid, whole-pixel alignment only": (dict(analysis=dict(refine=1, settings={"quantum": 1e9})), SNRS),
}
_W = {}
r4 = m6.r4
KINDS = {"重心偏离": "centroid", "倾斜": "tilt", "衬底像素": "substrate", "指定的热化长度": "healing", "没有解释掉": "misfit", "达到容差": "stability",
         "没有算进模型": "unmodelled shift", "与形貌通道定出来": "centre vs topography", "没有数据": "missing data"}


def input_flags(flags):
    """有没有"输入可能不对"的报警。"没有一个截止长度达到容差"说的是数据太吵，不算在内（另在 flag_kinds 里计数）。"""
    return any("达到容差" not in f for f in flags)


def flag_kinds(rows, key):
    """各种报警出现在多少个样本里。"""
    out = {}
    for r in rows:
        for kind in {name for f in r[key]["flags"] for word, name in KINDS.items() if word in f}:
            out[kind] = out.get(kind, 0) + 1
    return out


def _init():
    cfg = m6.synth_config()
    _W.update(cfg=cfg, bench=m6.Bench(cfg), mask=cfg.geometry().mask)


def _load(name):
    return m6.load_split("val") if name == "val" else m6.generate("m7_confirm", 600_000 + np.arange(100))


def _errors(res, info, truth_fine, zone_fine):
    """分析结果与真值的误差：各区域（去掉缺陷影响区）的平方和与像素数。区域按器件坐标定，与 M6 的定义相同。"""
    p, cfg = res["prepared"], _W["cfg"]
    truth = ms.demo_truth(truth_fine, _W["mask"], info, res)
    zone = ms.demo_blocks(zone_fine, info, p.registration["applied_px"], False, res["refine"], res["model_shift_px"]).any(axis=(1, 3))
    ok = np.isfinite(truth) & np.isfinite(res["tc"]) & ~zone
    u = np.abs(res["grid"]["U"])
    sel = {"roi": u < float(m6.INV["roi_half_x"]), "bridge_core": u < cfg.bridge_length / 2 - 0.2e-6,
           "bridge_ends": (u < cfg.bridge_length / 2) & (u >= cfg.bridge_length / 2 - 0.2e-6),
           "taper": (u >= cfg.bridge_length / 2) & (u < float(m6.INV["roi_half_x"]))}
    d2 = (res["tc"] - truth) ** 2
    return {k: (float(d2[ok & s].sum()), int((ok & s).sum())) for k, s in sel.items()}


def _analyse(sample, truth, snr, seed, kw, tweak=None, **options):
    kw = dict(kw)
    options = {**kw.pop("analysis", {}), **options}
    if PRIOR_POWER != 2.0:
        options["settings"] = {**options.get("settings", {}), "prior_power": PRIOR_POWER}
    with tempfile.TemporaryDirectory() as tmp:
        info = ms.demo_scan(tmp, sample, _W["cfg"], snr=snr, seed=seed, **kw)
        if tweak:
            path = Path(tmp) / "setup.yaml"
            setup = yaml.safe_load(path.read_text())
            tweak(setup)
            path.write_text(yaml.safe_dump(setup, allow_unicode=True, sort_keys=False))
        res = ms.analyze(ms.load_scan(tmp), **options)
    return res, info


def demo_job(job):
    i, sample, d1 = job
    truth = _W["bench"].truth(d1, 0)
    out = {"i": i}
    for name, (kw, snrs) in CASES.items():
        for snr in snrs:
            res, info = _analyse(sample, truth, snr, 800_000 + i, kw)
            p = res["prepared"]
            true = np.array(info["true_shifts_px"])
            out[f"{name}|{snr:g}"] = {
                "err": _errors(res, info, truth["tc"], truth["zone"]), "cutoff_nm": res["cutoff"]["used_m"] * 1e9, "healing_um": res["healing"]["used_m"] * 1e6,
                "healing_from": res["healing"]["from"], "flags": res["flags"], "sigma_ratio": res["noise"]["sigma"] / (info["sigma"] / info["binning"]),
                "row_fraction": res["noise"]["row_fraction"], "registration_error_px": float(np.abs(np.array(p.registration["shifts_px"]) - (true - true[0])).max()),
                "residual_px": p.registration.get("rest_spread_px", 0.0), "within_line": res["diagnostics"]["residual_within_line_over_sigma"],
                "misfit": res["diagnostics"]["misfit_over_signal"], "refine": res["refine"]}
    return out


def _jobs(data, n):
    defects = json.loads(str(data["defects"]))
    for i in range(n):
        d1 = {"tc": data["tc"][i][None], "defect_mask": data["defect_mask"][i][None], "defects": np.array(json.dumps([defects[i]]))}
        yield i, {"stack": data["stack"][i], "tc": data["tc"][i]}, d1


def _tally(rows, key, region):
    t = m6.Tally()
    t.rows = [{"sq_x": r[key]["err"][region][0], "n_x": r[key]["err"][region][1]} for r in rows]
    return t


def stage_demo(name, n):
    data = _load(name)
    t0 = time.time()
    with Pool(4, initializer=_init) as pool:
        rows = pool.map(demo_job, list(_jobs(data, n)), chunksize=1)
    print(f"demo（{name}，{n} 个样本）：{time.time() - t0:.0f} s", flush=True)
    out = {}
    for key in rows[0]:
        if key == "i":
            continue
        case, snr = key.split("|")
        ref = f"original|{snr}"
        c = {"error_mK": {k: [r4(1e3 * _tally(rows, key, k).rmse("x")), r4(1e3 * _tally(rows, key, k).boot(lambda idx, k=k: _tally(rows, key, k).rmse("x", idx)))] for k in REG},
             "minus_original_mK": {k: _tally(rows, key, k).difference(_tally(rows, ref, k), "x") for k in REG},
             "cutoff_nm_counts": {f"{c:.0f}": int(v) for c, v in zip(*np.unique([r[key]["cutoff_nm"] for r in rows], return_counts=True))},
             "healing_um_median": r4(float(np.median([r[key]["healing_um"] for r in rows]))),
             "healing_estimated_fraction": r4(float(np.mean([r[key]["healing_from"].startswith("estimated") for r in rows]))),
             "sigma_ratio_mean": r4(float(np.mean([r[key]["sigma_ratio"] for r in rows]))),
             "registration_error_px_max": r4(float(np.max([r[key]["registration_error_px"] for r in rows]))),
             "residual_px_max": r4(float(np.max([r[key]["residual_px"] for r in rows]))),
             "within_line_median": r4(float(np.median([r[key]["within_line"] for r in rows]))),
             "misfit_over_signal_median": r4(float(np.median([r[key]["misfit"] for r in rows]))), "refine": int(rows[0][key]["refine"]),
             "flagged_fraction": r4(float(np.mean([input_flags(r[key]["flags"]) for r in rows]))), "flag_kinds": flag_kinds(rows, key)}
        out.setdefault(case, {})[snr] = c
    return {"n": n, "cases": out, "settings": {k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v[0].items()} for k, v in CASES.items()}}


# ---------------------------------------------------------------- 故意给错的输入
def _centre(dy_px):
    def f(setup):
        setup["device"]["centre"] = [setup["device"]["centre"][0], setup["device"]["centre"][1] + dy_px * setup["pixel"][1]]
    return f


def _set(path, value):
    def f(setup):
        d = setup
        for key in path[:-1]:
            d = d[key]
        d[path[-1]] = value
    return f


NO_TOPO = dict(topography=False, give_centre=True, drift=0)      # 没有形貌通道，中心由 setup.yaml 给：只有信号本身能发现掩模放错了
WRONG = {   # 名称 → (demo_scan 的参数, 对 setup.yaml 的改动, analyze 的参数, 这种错误应当被报出来吗)
    "correct, with topography": ({}, None, {}, False),
    "correct, no topography": (NO_TOPO, None, {}, False),
    "mask shifted sideways by 1 pixel": (NO_TOPO, _centre(1), {}, True),
    "mask shifted sideways by 2 pixels": (NO_TOPO, _centre(2), {}, True),
    "mask rotated by 3 degrees": (NO_TOPO, _set(("device", "angle"), 3.0), {}, True),
    "mask rotated by 6 degrees": (NO_TOPO, _set(("device", "angle"), 6.0), {}, True),
    "bridge width given as 0.3 um": ({}, _set(("device", "design", "bridge_width"), 0.3e-6), {}, True),
    "bridge width given as 0.1 um": ({}, _set(("device", "design", "bridge_width"), 0.1e-6), {}, True),
    "centre in setup.yaml off by 2 pixels, topography present": (dict(give_centre=True, drift=0), _centre(2), {}, True),
    "healing length given as 0.5 um": ({}, None, {"healing": 0.5e-6}, True),
    "healing length given as 1.5 um": ({}, None, {"healing": 1.5e-6}, True),
    "healing length given as 0.86 um (true)": ({}, None, {"healing": 0.86e-6}, False),
}


def diag_job(job):
    i, sample, d1 = job
    truth = _W["bench"].truth(d1, 0)
    out = {"i": i}
    for name, (kw, tweak, options, _) in WRONG.items():
        for snr in (10.0, 30.0):
            res, info = _analyse(sample, truth, snr, 800_000 + i, kw, tweak, **options)
            d = res["diagnostics"]
            out[f"{name}|{snr:g}"] = {"flags": res["flags"], "err": _errors(res, info, truth["tc"], truth["zone"]),
                                      "values": {k: d.get(k) for k in ("misfit_over_signal", "centroid_offset_over_width", "centroid_tilt_deg", "quiet_excess",
                                                                         "healing_estimate_over_used")}}
    return out


def stage_diag(name, n):
    data = _load(name)
    t0 = time.time()
    with Pool(4, initializer=_init) as pool:
        rows = pool.map(diag_job, list(_jobs(data, n)), chunksize=1)
    print(f"diag（{name}，{n} 个样本）：{time.time() - t0:.0f} s", flush=True)
    out = {}
    for key in rows[0]:
        if key == "i":
            continue
        case, snr = key.split("|")
        vals = {k: [r[key]["values"][k] for r in rows if r[key]["values"][k] is not None] for k in rows[0][key]["values"]}
        out.setdefault(case, {})[snr] = {
            "should_be_flagged": WRONG[case][3], "flagged_fraction": r4(float(np.mean([input_flags(r[key]["flags"]) for r in rows]))), "flag_kinds": flag_kinds(rows, key),
            "error_mK": {k: r4(1e3 * _tally(rows, key, k).rmse("x")) for k in ("roi", "bridge_core")},
            "values_5_50_95": {k: [r4(x) for x in np.percentile(v, [5, 50, 95])] if v else None for k, v in vals.items()}}
    return {"n": n, "limits": ms.FLAG_LIMITS, "cases": out}


# ---------------------------------------------------------------- 配准
def stage_reg(n=12):
    """形貌通道上的配准精度。不需要正向模型：演示数据的形貌只由器件轮廓生成。"""
    cfg = m6.synth_config()
    g = cfg.geometry()
    sample = {"stack": np.zeros((len(cfg.temperatures), *g.mask.shape)), "tc": np.zeros(g.mask.shape)}
    out = {}
    for taper in (0.3e-6, 0.4e-6, 0.6e-6, 1.0e-6, 2.0e-6 - cfg.bridge_length / 2):   # 窗口里每端的展宽段；最后一个是演示数据的设置（沿桥 ±2.0 μm）
        half = cfg.bridge_length / 2 + taper
        for binning in (1, 2):
            shift, centre = [], []
            for seed in range(n):
                with tempfile.TemporaryDirectory() as tmp:
                    info = ms.demo_scan(tmp, sample, cfg, seed=seed, binning=binning, crop_half=half, missing_rows=0)
                    p = ms.prepare(ms.load_scan(tmp))
                true = np.array(info["true_shifts_px"])
                shift.append((np.array(p.registration["shifts_px"]) - (true - true[0]))[1:])   # 第一幅是参考图，位移按定义是零，不算
                at_ref = (true[0] - np.array(p.registration["applied_px"][0]))[::-1]       # 参考图里器件相对"没有漂移时的窗口"的位移（x, y）
                centre.append(np.array(p.reference) / p.h - (np.array(info["centre_without_drift_m"]) / p.h + at_ref))
            shift, centre = np.concatenate(shift), np.array(centre)
            out[f"{half * 1e6:g}um_bin{binning}"] = {
                "taper_in_window_um": r4((half - cfg.bridge_length / 2) * 1e6), "pixel_nm": r4(cfg.h * binning * 1e9),
                "shift_error_px": {"across_rms": r4(np.sqrt(np.mean(shift[:, 0] ** 2))), "along_rms": r4(np.sqrt(np.mean(shift[:, 1] ** 2))), "max": r4(np.abs(shift).max())},
                "centre_error_px": {"across_rms": r4(np.sqrt(np.mean(centre[:, 1] ** 2))), "along_rms": r4(np.sqrt(np.mean(centre[:, 0] ** 2))), "max": r4(np.abs(centre).max())}}
    return {"n_seeds": n, "what": "演示数据的形貌通道（50 nm 高的台阶，白噪声 0.5 nm，逐行偏移 1 nm；ASSUMED）。每幅图有 ±3 个细像素以内的随机漂移。"
                               "shift：各幅图相对第一幅的位移的误差（不算第一幅自己）；centre：窄桥中心的误差。方均根是对零算的，单位是数据像素", "cases": out}


# ---------------------------------------------------------------- 数字化的 Fig. 2(a)
def stage_fig2a(folder=None):
    """数字化的 Fig. 2(a) 经接口读一遍，只留汇总的数（二维的图不入库）。不是合成数据：label 是 digitized。"""
    folder = Path(folder) if folder else ROOT / "data" / "fig2a"
    if not (folder / "setup.yaml").exists():
        raise SystemExit(f"没有找到 {folder}/setup.yaml。先用 scripts/digitize_fig2a.py 把论文的 Fig. 2(a) 数字化（论文图片不入库）。")
    s = ms.summary(ms.analyze(ms.load_scan(folder), **EXTRA))
    est = s["healing_length"]["estimate_m"]
    d = s["diagnostics"]
    return {"label": s["label"], "source": s["source"], "mode": s["mode"], "temperatures_K": s["temperatures_K"], "data_pixel_nm": r4(s["data_pixel_m"] * 1e9),
            "data_shape": s["data_shape"], "whitened": s["whitened"], "fast_axis_known": s["fast_axis_along_bridge"] is not None,
            "healing_length_um": {"used": r4(s["healing_length"]["used_m"] * 1e6), "from": s["healing_length"]["from"],
                                  "estimates": None if est is None else [None if v is None else r4(v * 1e6) for v in est["per_temperature"]],
                                  "at_temperatures_K": None if est is None else est["temperatures_used_K"], "consistent": None if est is None else est["consistent"]},
            "diagnostics": {k: r4(d[k]) for k in ("misfit_over_signal", "quiet_excess") if d.get(k) is not None},
            "frames_summary": s.get("frames_summary"), "flags": s["flags"], "notes": s["notes"]}


# ---------------------------------------------------------------- 表格和图
def stage_tables():
    for fname, title in (("m8_results.json", "确认集（写进报告的数）"), ("m8_dev.json", "验证集（诊断界限是在改动前、窄桥 1.2 μm 的验证集上定的；这里是窄桥改成 1.30 μm 后用同样的界限重跑的结果，界限没有重调）")):
        path = OUT_REP / fname
        if not path.exists():
            continue
        out = json.loads(path.read_text())
        pm = lambda v: f"{v[0]:.3g} ± {v[1]:.2g}"
        print(f"## {title}\n")
        if "demo" in out:
            d = out["demo"]
            print(f"### 表 1 各种情形下背景 Tc 的方均根误差 (mK)，{d['n']} 个样本：评估窗口 / 窄桥内部 / 窄桥两端 / 展宽段；括号里是减去\"原始网格\"的差（评估窗口 / 窄桥内部）\n")
            print("| 情形 | 信噪比 | 误差 | 减原始网格 | 选中的截止长度 (nm: 样本数) | 热化长度中位数 (μm) | 配准误差最大 (px) | 模型加密倍数 | 没解释掉的信号 / 信号（中位数） | 被报警的比例 |\n|---|---|---|---|---|---|---|---|---|---|")
            for case, by_snr in d["cases"].items():
                for snr, c in by_snr.items():
                    e, g = c["error_mK"], c["minus_original_mK"]
                    print(f"| {case} | {snr} | " + " / ".join(f"{e[k][0]:.3g}" for k in REG) + f" | {pm(g['roi'])} / {pm(g['bridge_core'])} | {c['cutoff_nm_counts']} | "
                          f"{c['healing_um_median']} | {c['registration_error_px_max']} | {c['refine']} | {c['misfit_over_signal_median']} | {c['flagged_fraction']} {c.get('flag_kinds') or ''} |")
        if "reg" in out:
            d = out["reg"]
            print(f"\n### 表 3 配准的精度（{d['n_seeds']} 组随机漂移）：{d['what']}\n")
            print("| 窗口里每端的展宽段 (μm) | 像素 (nm) | 位移的误差：横向 / 沿桥（方均根），最大 | 器件中心的误差：横向 / 沿桥（方均根），最大 |\n|---|---|---|---|")
            for c in d["cases"].values():
                a, b = c["shift_error_px"], c["centre_error_px"]
                print(f"| {c['taper_in_window_um']} | {c['pixel_nm']} | {a['across_rms']} / {a['along_rms']}，{a['max']} | {b['across_rms']} / {b['along_rms']}，{b['max']} |")
        if "fig2a" in out:
            d = out["fig2a"]
            h, f = d["healing_length_um"], d["frames_summary"] or {}
            print(f"\n### 数字化的 Fig. 2(a) 经接口读出来的汇总（label: {d['label']}；不是合成数据，不是结论）\n")
            print(f"- 来源：{d['source']}")
            print(f"- {len(d['temperatures_K'])} 幅图，{d['temperatures_K']} K；数据 {d['data_shape']} 个像素，{d['data_pixel_nm']} nm；模式 {d['mode']}；白化 {d['whitened']}")
            print(f"- 热化长度 (μm)：用的是 {h['used']}（{h['from']}）；各温度的估计 {h['estimates']}（{h['at_temperatures_K']} K），相互一致：{h['consistent']}")
            print(f"- 诊断量：{d['diagnostics']}")
            print(f"- 逐幅反卷积的汇总：{f}")
            for x in d["flags"]:
                print(f"- 报警：{x}")
        if "diag" in out:
            d = out["diag"]
            print(f"\n### 表 2 故意给错的输入：诊断量报不报（{d['n']} 个样本；界限 {d['limits']}）\n")
            print("\"报了的比例\"只算\"输入可能不对\"的报警；花括号里是各种报警出现的样本数（stability 是\"没有一个截止长度达到容差\"，说的是数据太吵）。"
                  "后五列是中位数（5%–95% 分位）。\n")
            print("| 情形 | 信噪比 | 应当报 | 报了的比例 | 误差 (mK)：评估窗口 / 窄桥内部 | 没解释掉的信号 / 信号 | 重心偏移 / 桥宽 | 重心倾斜 (°) | 衬底起伏/σ | 热化长度：估计/所用 |\n|---|---|---|---|---|---|---|---|---|---|")
            for case, by_snr in d["cases"].items():
                for snr, c in by_snr.items():
                    v = c["values_5_50_95"]
                    mid = lambda k: "—" if v[k] is None else f"{v[k][1]:.2f}（{v[k][0]:.2f}–{v[k][2]:.2f}）"
                    print(f"| {case} | {snr} | {'是' if c['should_be_flagged'] else '否'} | {c['flagged_fraction']} {c.get('flag_kinds') or ''} | {c['error_mK']['roi']} / {c['error_mK']['bridge_core']} | "
                          + " | ".join(mid(k) for k in ("misfit_over_signal", "centroid_offset_over_width", "centroid_tilt_deg", "quiet_excess", "healing_estimate_over_used")) + " |")
        print()


def stage_figure(i=0, snr=30.0):
    """一个验证集样本的演示数据：几幅原始的图、掩模、Tc 图与真值、稳定性曲线。"""
    _init()
    data = m6.load_split("val")
    i, sample, d1 = list(_jobs(data, i + 1))[i]
    truth = _W["bench"].truth(d1, 0)
    with tempfile.TemporaryDirectory() as tmp:
        info = ms.demo_scan(tmp, sample, _W["cfg"], snr=snr, seed=800_000 + i)
        scan = ms.load_scan(tmp)
        res = ms.analyze(scan, **EXTRA)
    p = res["prepared"]
    tc_true = ms.demo_truth(truth["tc"], _W["mask"], info, res)
    fig, axes = plt.subplots(3, 3, figsize=(16, 9.5))
    ext = [0, p.mask.shape[1] * p.h * 1e6, p.mask.shape[0] * p.h * 1e6, 0]
    for ax, k in zip(axes[0], (2, len(scan.temps) // 2, len(scan.temps) - 4)):
        im = ax.imshow(np.where(scan.valid[k], scan.stack[k], np.nan) * 1e6, extent=ext, cmap="viridis")
        ax.contour(np.linspace(ext[0], ext[1], p.mask.shape[1]), np.linspace(ext[3], ext[2], p.mask.shape[0]), p.mask, [0.5], colors="w", linewidths=0.6)
        ax.set(title=f"raw frame at {scan.temps[k]:.2f} K", xlabel="x (μm)", ylabel="y (μm)")
        fig.colorbar(im, ax=ax, label="signal (μV)", shrink=0.8)
    lim = (np.nanmin(tc_true[res["roi"]]) - 0.02, np.nanmax(tc_true[res["roi"]]) + 0.02)
    for ax, img, title in ((axes[1, 0], tc_true, f"true $T_c$ (on the model grid, {res['grid']['h'] * 1e9:.0f} nm)"), (axes[1, 1], res["tc"], "estimated $T_c$ (self-calibrated deconvolution)")):
        im = ax.imshow(img, extent=ext, cmap="coolwarm", vmin=lim[0], vmax=lim[1])
        ax.set(title=title, xlabel="x (μm)", ylabel="y (μm)")
        fig.colorbar(im, ax=ax, label="K", shrink=0.8)
    im = axes[1, 2].imshow(1e3 * (res["tc"] - tc_true), extent=ext, cmap="RdBu_r", vmin=-60, vmax=60)
    axes[1, 2].set(title="estimate − truth", xlabel="x (μm)", ylabel="y (μm)")
    fig.colorbar(im, ax=axes[1, 2], label="mK", shrink=0.8)
    ax = axes[2, 0]
    c = res["cutoff"]
    ax.loglog(1e9 * np.array(c["candidates_m"]), 1e3 * np.array(c["stability_K"]), "o-")
    ax.axhline(1e3 * c["tolerance_K"], color="k", ls="-.", lw=0.8, label="tolerance")
    ax.axvline(1e9 * c["used_m"], color="C3", ls=":", label="chosen")
    ax.set(xlabel="cut-off length (nm)", ylabel="change of $T_c$ map under extra noise (mK)", title="stability rule")
    ax.legend(fontsize=8)
    ax = axes[2, 1]
    true = np.array(info["true_shifts_px"])
    est = np.array(p.registration["shifts_px"])
    ax.plot(true[:, 1] - true[0, 1], true[:, 0] - true[0, 0], "ko", mfc="none", ms=9, label="true drift")
    ax.plot(est[:, 1], est[:, 0], "C3x", label="from topography")
    ax.set(xlabel="shift along x (pixels)", ylabel="shift along y (pixels)", title="drift between frames (relative to the first frame)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[2, 2]
    ax.axis("off")
    d = res["diagnostics"]
    lines = [f"label: {res['label']}", f"data pixel: {p.h * 1e9:.0f} nm, {len(scan.temps)} temperatures (unequal steps)",
             f"noise: sigma = {res['noise']['sigma'] * 1e9:.2f} nV, row offset / sigma = {res['noise']['row_fraction']:.2f}",
             f"healing length: {res['healing']['used_m'] * 1e6:.2f} um ({res['healing']['from']})", f"cut-off: {c['used_m'] * 1e9:.0f} nm ({c['from']})",
             f"residual within a line / sigma: {d['residual_within_line_over_sigma']:.2f}", f"unexplained signal / signal: {d['misfit_over_signal']:.3f}",
             f"centroid offset: {d.get('centroid_offset_px', float('nan')):+.2f} px", f"model grid: {res['grid']['h'] * 1e9:.1f} nm (data pixel / {res['refine']})",
             f"flags: {len(res['flags'])}"]
    ax.text(0.0, 1.0, "\n".join(lines), va="top", family="monospace", fontsize=9)
    fig.suptitle("M8 · SYNTHETIC demo of the measured-data interface (drift, binned pixels, unequal temperatures, missing rows); not measured data\n"
                 "top row: three of the raw frames as stored, each with its own drift; white line: film mask at the position found from the topography channel", fontsize=10)
    fig.tight_layout()
    OUT_FIG.mkdir(exist_ok=True)
    fig.savefig(OUT_FIG / "m8_demo.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", nargs="?", default="demo")
    ap.add_argument("--set", default="confirm", choices=("val", "confirm"))
    ap.add_argument("-n", type=int, default=40)
    ap.add_argument("--prior-power", type=float, default=2.0)       # 这两个在文件开头已经读过（工作进程要用），这里只为让 argparse 认得
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.prior_power != PRIOR_POWER or (a.out is not None) != (_option("--out") is not None):
        raise SystemExit("--prior-power / --out 没有读对（请写成 --prior-power 1 --out 目录）")
    if a.stage in ("demo", "diag", "reg", "fig2a"):
        path = OUT_REP / ("m8_results.json" if a.set == "confirm" else "m8_dev.json")
        out = json.loads(path.read_text()) if path.exists() else {"note": "合成数据（SYNTHETIC）。" + ("确认集：M7 的 100 个新种子样本的前 n 个，没有用来调过任何东西" if a.set == "confirm"
                                                                                               else "验证集的前 n 个样本：诊断界限是在改动前（窄桥 1.2 μm）的这批种子上定的，窄桥改成 1.30 μm 后按原样重跑，界限没有重调；不写进报告的结论")}
        if a.stage == "fig2a" and a.set != "confirm":
            raise SystemExit("fig2a 只写 reports/m8_results.json，不要加 --set val")
        out[a.stage] = (stage_demo(a.set, a.n) if a.stage == "demo" else stage_diag(a.set, a.n) if a.stage == "diag" else stage_reg() if a.stage == "reg"
                        else stage_fig2a())
        OUT_REP.mkdir(parents=True, exist_ok=True)
        if _option("--out"):                                            # 另放的结果里记下用的权重（默认的输出不变）
            out["settings"] = {"prior_power": PRIOR_POWER}
        path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    elif a.stage == "tables":
        stage_tables()
    elif a.stage == "figure":
        stage_figure()

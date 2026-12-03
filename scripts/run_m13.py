#!/usr/bin/env python
"""M13 入口：把实验室的文件读进来并摆正——验收。

规程在 docs/phase4_plan.md 的 M13 一节和 docs/assumptions.md 第 11 节，看结果之前定的；本脚本里没有可调的量。
全部是合成数据（SYNTHETIC）：实验室条件的扫描由 boson.inverse.labsim 生成，定位用 boson.inverse.labgeom。

用法：
  python scripts/run_m13.py geometry   各种条件下的定位：长度的比例、各幅图的位移、报警。写 reports/phase4/m13_results.json 的 geometry 一项
  python scripts/run_m13.py import     导入的往返检验（合成的 Daisy 文件夹）。写 import 一项
  python scripts/run_m13.py scan414 --source 目录   用 Henry 上传的 Scan_414 的两个文件对一遍读入（只读；目录里要有那两个文件）。
                                       写 reports/phase4/m13_scan414.json；没有这两个文件时这一步不能跑，别的阶段不受影响
  python scripts/run_m13.py tables     表格（Markdown，打印到屏幕）
  python scripts/run_m13.py figure     画 figures/phase4/m13_geometry.png
  加 --quick：每种条件 4 个样本（种子另取），结果写到 data/wp4/quick/，只为走通流程和量时间。
  加 --resume：geometry 每种条件算完都存在 data/wp4/m13_cache/ 里；中途断了，加这个选项重跑时已算完的直接读（代码改过就不要用）。
只用本机 CPU。默认的分析流程和入库的 M1–M12 结果都不动。
"""
import os
import sys

STAGE = next((a for a in sys.argv[1:] if not a.startswith("-")), "tables")
if STAGE in ("geometry", "import"):                    # 按样本并行，每个进程只用一个线程
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_v, "1")

import json
import pickle
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_m6 as m6  # noqa: E402
import import_daisy  # noqa: E402
from boson.inverse import daisy, labgeom as lg, labsim, measured as ms  # noqa: E402

QUICK = m6.QUICK
RESUME = "--resume" in sys.argv
OUT_REP = (m6.DATA / "quick") if QUICK else (ROOT / "reports" / "phase4")
OUT_FIG = (m6.DATA / "quick") if QUICK else (ROOT / "figures" / "phase4")
CACHE = m6.DATA / ("quick" if QUICK else "") / "m13_cache"
RESULTS = OUT_REP / "m13_results.json"
SEED0, N = (1_290_000, 4) if QUICK else (1_200_000, 40)
# 扫描（漂移、形貌、噪声）和每个样本的参数（比例、转角、沟槽宽度）的随机数。几何的结果只由这两组种子决定，与基础样本无关，
# 所以 --quick 另用一组（15,000,000 和 15,500,000 起的前 4 个在写代码时用过，不再用）
SCAN_SEED0, PARAM_SEED0 = (15_900_000, 15_950_000) if QUICK else (15_100_000, 15_600_000)
SCALE_RANGE, ANGLE_RANGE, WIDTH_RANGE = (1.3, 1.7), (-5.0, 5.0), (150e-9, 350e-9)
DESIGN_ERROR = 0.05                                    # "器件尺寸整体偏离"那一种条件：每个样本的偏差取正态分布，标准差 5%
MIN_TAPER = 0.5e-6                                     # 共有的区域里窄桥每端至少要有这么长的展宽段
SHIFT_LIMIT, SHIFT_SHARE, SCALE_LIMIT = 0.2, 0.90, 0.03
# 条件：名字 → lab_scan 的参数（没写的用基准）。基准：名义像素 50 nm，窗口 4 × 6 μm，各幅图独立漂 ±1 μm，一幅图之内的剪切和伸缩 ±300 nm
CONDITIONS = {
    "baseline": {},
    "pixel 25 nm": {"pixel": 25e-9},
    "pixel 100 nm": {"pixel": 100e-9},
    "pixel 200 nm": {"pixel": 200e-9},
    "window 8 x 8 um": {"window": (8e-6, 8e-6)},
    "drift: random walk": {"drift": "walk"},
    "drift up to half the window": {"drift_size": 2.0e-6},
    "no in-frame drift": {"shear_size": 0.0, "stretch_size": 0.0},
    "device size off by 5%": {"design_error": "random"},
    "raised-film topography (M8 style)": {"topography": "film"},
}
ACCEPT_SCALE = ("baseline", "pixel 100 nm")
ACCEPT_SHIFT = ("baseline", "pixel 100 nm", "window 8 x 8 um", "drift: random walk")
BASE = dict(pixel=50e-9, window=(4e-6, 6e-6), drift="independent", drift_size=1.0e-6, shear_size=300e-9, stretch_size=300e-9, snr=30.0)
r4 = m6.r4
_W = {}


def dataset():
    return m6.generate(("quick_" if QUICK else "") + "m13_base", SEED0 + np.arange(N))


def sample_parameters(i):
    """第 i 个样本的比例、转角、沟槽宽度、器件尺寸的偏差：各种条件下相同（配对）。"""
    rng = np.random.default_rng(PARAM_SEED0 + i)
    return {"scale": tuple(rng.uniform(*SCALE_RANGE, 2)), "angle": 90.0 + float(rng.uniform(*ANGLE_RANGE)), "trench_width": float(rng.uniform(*WIDTH_RANGE)),
            "design_error": float(rng.normal(0.0, DESIGN_ERROR))}


def simulate(i, name):
    d, cfg = _W["d"], _W["cfg"]
    par = sample_parameters(i)
    kw = {**BASE, **CONDITIONS[name]}
    kw["design_error"] = par["design_error"] if kw.get("design_error") == "random" else 0.0
    sample = {"stack": d["stack"][i], "tc": d["tc"][i]}
    return labsim.lab_scan(sample, cfg, scale=par["scale"], angle=par["angle"], trench_width=par["trench_width"], seed=SCAN_SEED0 + i, **kw)   # 各种条件同一个种子


def _init():
    _W.update(d=dataset(), cfg=m6.synth_config())


def _job(job):
    i, name = job
    t0 = time.time()
    sim = simulate(i, name)
    truth, setup = sim["truth"], sim["setup"]
    pixel = truth["pixel"]
    topo = np.array([sim["arrays"][item["topography"]] for item in setup["images"]])
    r = lg.align(topo, (pixel, pixel), setup["device"]["design"], setup["device"]["angle"], min_taper=MIN_TAPER)
    shape, s_true = topo.shape[1:], np.array(truth["scale"])
    # 真值里各幅图共有的区域：按各幅图自己的比例（含一幅图之内慢轴的伸缩）算
    cover = np.array([lg.axis_coverage(shape, (pixel, pixel), c, truth["angle"], (s_true[0], s_true[1] * (1 + e))) for c, e in zip(truth["centre_m"], truth["stretch"])])
    half = _W["cfg"].bridge_length / 2
    taper_true = [float(-cover[:, 0].max() - half), float(cover[:, 1].min() - half)]
    size_y = shape[0] * pixel
    sy_mean = s_true[1] * (1 + float(np.mean(truth["stretch"])))          # 各幅图实际的慢轴比例的平均（含伸缩）
    return {"i": i, "scale_error": (np.array(r["scale"]) / s_true - 1).tolist(), "scale_sigma": r["scale_sigma"],
            "scale_sigma_with_tolerance": r["scale_sigma_with_tolerance"], "scale_estimate": r["scale"], "sy_error_against_frame_mean": float(r["scale"][1] / sy_mean - 1),
            "pixel_actual_m": float(pixel / np.sqrt(s_true[0] * s_true[1])),
            "shift_error_px": np.abs(np.array(r["shifts_px"]) - np.array(truth["shifts_px"])).max(axis=1).tolist(),
            "true_shift_px": np.abs(np.array(truth["shifts_px"])).max(axis=1).tolist(),
            "taper_true_m": taper_true, "taper_m": r["taper_m"], "kinds": r["kinds"], "angle_error_deg": r["angle"] - truth["angle"],
            "width_error_m": r["width"] - truth["trench_width"], "amplitude_m": r["amplitude"], "r2_min": min(f["r2"] for f in r["frames"]),
            "shear_error_m": [f["shear_across_frame_m"] - k * size_y / s_true[1] for f, k in zip(r["frames"], truth["shear"])],
            "stretch_error_m": [f["stretch_across_frame_m"] - e * size_y / s_true[1] for f, e in zip(r["frames"], truth["stretch"])],
            "deformation_true_m": [max(abs(k), abs(e)) * size_y / s_true[1] for k, e in zip(truth["shear"], truth["stretch"])],
            "design_error": truth["design_error"], "seconds": time.time() - t0}


def summarise(rows):
    """一种条件的汇总。位移的统计只算第 1 幅以后的（第 0 幅是参照）。"""
    enough = np.array([min(r["taper_true_m"]) >= MIN_TAPER for r in rows])
    se = np.abs(np.array([r["scale_error"] for r in rows]))
    frames = [(r, k, e) for r, ok in zip(rows, enough) if ok for k, e in enumerate(r["shift_error_px"]) if k]
    bad = [(r, k) for r, k, e in frames if e > SHIFT_LIMIT]
    reported = [bool(r["kinds"]["taper"] or k in r["kinds"]["unclear"] or k in r["kinds"]["half_window"]) for r, k in bad]
    by_frame = [bool(k in r["kinds"]["unclear"] or k in r["kinds"]["half_window"]) for r, k in bad]      # 只算这一幅自己的报警
    est = np.array([r["scale_estimate"] for r in rows])
    true = est / (1 + np.array([r["scale_error"] for r in rows]))
    cover = lambda key: [r4(float(np.mean(np.abs(est[:, a] - true[:, a]) <= 2 * np.array([r[key][a] for r in rows])))) for a in (0, 1)]
    deform_true = np.array([max(r["deformation_true_m"]) > 2 * r["pixel_actual_m"] for r in rows])
    deform_flag = np.array([r["kinds"]["deformation"] for r in rows])
    flag_t = np.array([r["kinds"]["taper"] for r in rows])
    q = lambda v, p: float(np.percentile(v, p)) if len(v) else None
    err = np.array([e for _, _, e in frames])
    out = {"n": len(rows), "scale_error_median": [r4(v) for v in np.median(se, axis=0)], "scale_error_p90": [r4(v) for v in np.percentile(se, 90, axis=0)],
           "scale_error_signed_median": [r4(v) for v in np.median(np.array([r["scale_error"] for r in rows]), axis=0)],
           "scans_with_enough_taper": int(enough.sum()), "frames_checked": len(frames),
           "shift_share_within_limit": r4(float((err <= SHIFT_LIMIT).mean())) if len(err) else None,
           "shift_error_px_median": r4(q(err, 50)) if len(err) else None, "shift_error_px_p90": r4(q(err, 90)) if len(err) else None,
           "shift_error_px_max": r4(float(err.max())) if len(err) else None,
           "frames_over_limit": len(bad), "frames_over_limit_reported": int(sum(reported)), "frames_over_limit_reported_by_frame_flag": int(sum(by_frame)),
           "sy_error_against_frame_mean_median": r4(float(np.median(np.abs([r["sy_error_against_frame_mean"] for r in rows])))),
           "scale_within_2_sigma": cover("scale_sigma"), "scale_within_2_sigma_with_tolerance": cover("scale_sigma_with_tolerance"),
           "deformation_true": int(deform_true.sum()), "deformation_flag_and_true": int((deform_flag & deform_true).sum()),
           "deformation_flag_but_not_true": int((deform_flag & ~deform_true).sum()), "deformation_true_but_no_flag": int((~deform_flag & deform_true).sum()),
           "scans_without_enough_taper": int((~enough).sum()), "of_which_flagged": int((flag_t & ~enough).sum()), "taper_flag_but_enough": int((flag_t & enough).sum()),
           "scans_with_unclear_frames": int(sum(bool(r["kinds"]["unclear"]) for r in rows)), "scans_with_half_window_flag": int(sum(bool(r["kinds"]["half_window"]) for r in rows)),
           "scans_with_anisotropy_flag": int(sum(r["kinds"]["anisotropy"] for r in rows)), "scans_with_deformation_flag": int(sum(r["kinds"]["deformation"] for r in rows)),
           "angle_error_deg_median_abs": r4(float(np.median(np.abs([r["angle_error_deg"] for r in rows])))),
           "width_error_nm_median_abs": r4(1e9 * float(np.median(np.abs([r["width_error_m"] for r in rows])))),
           "shear_error_nm_median_abs": r4(1e9 * float(np.median(np.abs(np.concatenate([r["shear_error_m"] for r in rows]))))),
           "stretch_error_nm_median_abs": r4(1e9 * float(np.median(np.abs(np.concatenate([r["stretch_error_m"] for r in rows]))))),
           "amplitude_nm_median": r4(1e9 * float(np.median([r["amplitude_m"] for r in rows]))), "r2_min_median": r4(float(np.median([r["r2_min"] for r in rows]))),
           "true_shift_px_max": r4(float(max(max(r["true_shift_px"]) for r in rows))), "seconds_per_scan": r4(float(np.median([r["seconds"] for r in rows])))}
    return out


def read_results():
    return json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {
        "note": "由 scripts/run_m13.py 生成。合成数据（SYNTHETIC）；生成扫描用的参数范围是 ASSUMED（docs/assumptions.md 第 11 节）。"}


def write_results(out):
    OUT_REP.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def stage_geometry(log=print):
    CACHE.mkdir(parents=True, exist_ok=True)
    dataset()
    by, t0, computed = {}, time.time(), 0
    with Pool(4, initializer=_init) as pool:
        for name in CONDITIONS:
            path = CACHE / (name.replace(" ", "_").replace(":", "").replace("%", "pct").replace("(", "").replace(")", "") + ".pkl")
            if RESUME and path.exists():
                rows = pickle.loads(path.read_bytes())
            else:
                rows = pool.map(_job, [(i, name) for i in range(N)], chunksize=1)
                path.write_bytes(pickle.dumps(rows))
                computed += 1
            by[name] = summarise(rows)
            log(f"{name}：比例误差的中位数 {by[name]['scale_error_median']}，位移在 {SHIFT_LIMIT} 个像素以内的帧 {by[name]['shift_share_within_limit']}（累计 {time.time() - t0:.0f} s）")
    acc = {"scale": {n: bool(max(by[n]["scale_error_median"]) <= SCALE_LIMIT) for n in ACCEPT_SCALE},
           "shift_share": {n: bool(by[n]["shift_share_within_limit"] is not None and by[n]["shift_share_within_limit"] >= SHIFT_SHARE) for n in ACCEPT_SHIFT},
           "shift_rest_reported": {n: bool(by[n]["frames_over_limit"] == by[n]["frames_over_limit_reported"]) for n in ACCEPT_SHIFT},
           "insufficient_all_flagged": {n: bool(by[n]["scans_without_enough_taper"] == by[n]["of_which_flagged"]) for n in CONDITIONS}}
    acc["all_passed"] = bool(all(all(v.values()) for v in acc.values()))
    out = read_results()
    seconds = r4(time.time() - t0)
    if not computed:                                                    # 全部是从缓存读的（只是重新汇总）：留着原来的计算时间
        seconds = out.get("geometry", {}).get("settings", {}).get("seconds", seconds)
    out["geometry"] = {"settings": {"n": N, "seeds": [SEED0, SEED0 + N - 1], "scan_seed0": SCAN_SEED0, "parameter_seed0": PARAM_SEED0, "scale_range": SCALE_RANGE,
                                    "angle_range_deg": ANGLE_RANGE, "trench_width_range_nm": [w * 1e9 for w in WIDTH_RANGE], "base": {k: (list(v) if isinstance(v, tuple) else v) for k, v in BASE.items()},
                                    "limits": {"shift_px": SHIFT_LIMIT, "shift_share": SHIFT_SHARE, "scale": SCALE_LIMIT, "min_taper_um": MIN_TAPER * 1e6},
                                    "seconds": seconds},
                       "conditions": by, "acceptance": acc}
    write_results(out)
    log(f"验收：{acc}")


# ---------------------------------------------------------------- 导入
CONFIG = {"signal": "PC2X", "topography": "Z", "temperature": {"pattern": r"c([0-9.]+)K", "calibrated": False}, "unit": "V", "length_scale": "auto",
          "device": {"design": None, "angle": 90.0, "centre": "auto", "topography": {"kind": "trench", "trench_width": 2.5e-7}}}


def stage_import(log=print):
    """合成的 Daisy 文件夹 → 导入 → 读回：数组是否逐位相同，元数据是否一致；导入以后的对齐与直接在数组上做的是否相同。"""
    _init()
    rows = []
    for i in range(min(N, 5)):
        sim = simulate(i, "baseline")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            names = labsim.write_daisy(tmp / "lab", sim)
            cfg = json.loads(json.dumps(CONFIG))
            cfg["device"]["design"] = sim["setup"]["device"]["design"]
            (tmp / "import.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
            setup, notes = import_daisy.import_folder(tmp / "lab", tmp / "out", import_daisy.load_config(tmp / "import.yaml"), log=lambda s: None)
            scan = ms.load_scan(tmp / "out")
            same, same_topo = True, True
            for k, (folder, stem) in enumerate(names):
                same &= bool(np.array_equal(scan.stack[k], daisy.read_asc(tmp / "lab" / folder / f"{stem}-PC2X-fwd.asc")[0]))
                same_topo &= bool(np.array_equal(scan.topo[k], daisy.read_asc(tmp / "lab" / folder / f"{stem}-Z-fwd.asc")[0]))
            # 写成文本时只留 9 位有效数字：与生成时的数组相差多少
            text_error = max(float(np.abs(scan.stack[k] - sim["arrays"][item["file"]]).max() / max(np.abs(sim["arrays"][item["file"]]).max(), 1e-300))
                             for k, item in enumerate(sim["setup"]["images"]))
            truth = sim["truth"]
            r_file = lg.align_scan(scan)
            topo = np.array([sim["arrays"][item["topography"]] for item in sim["setup"]["images"]])
            r_mem = lg.align(topo, (truth["pixel"],) * 2, sim["setup"]["device"]["design"], 90.0)
            rows.append({"i": i, "signal_identical": same, "topography_identical": same_topo, "text_rounding_relative": text_error,
                         "pixel_ok": bool(np.allclose(scan.pixel, (truth["pixel"],) * 2, rtol=1e-9, atol=0)),
                         "temperature_error_K": float(np.abs(scan.temps - np.array(truth["temperatures_K"])).max()),
                         "scans": len(names), "notes": len(notes), "sample_time_ok": bool(all(np.isclose(a["sample_time_s"], 0.02) for a in setup["acquisition"])),
                         "alignment_shift_difference_px": float(np.abs(np.array(r_file["shifts_px"]) - np.array(r_mem["shifts_px"])).max()),
                         "alignment_scale_difference": float(np.abs(np.array(r_file["scale"]) - np.array(r_mem["scale"])).max())})
    out = read_results()
    out["import"] = {"what": "合成的 Daisy 文件夹（labsim.write_daisy）经 scripts/import_daisy.py 导入再读回", "rows": rows,
                     "passed": bool(all(r["signal_identical"] and r["topography_identical"] and r["pixel_ok"] and r["sample_time_ok"] and r["temperature_error_K"] < 2e-3
                                        and r["text_rounding_relative"] < 1e-8 for r in rows))}
    write_results(out)
    log(json.dumps(out["import"], ensure_ascii=False)[:600])


def stage_scan414(log=print):
    """用 Henry 上传的 Scan_414 的两个文件对一遍读入（D101 第 1 条：只读；只检验读入、元数据的解析和噪声的估计；不出物理结论）。"""
    if "--source" not in sys.argv:
        raise SystemExit("用法：python scripts/run_m13.py scan414 --source 放着那两个文件的目录")
    src = Path(sys.argv[sys.argv.index("--source") + 1])
    asc = sorted(src.glob("*Scan_414-PC2X-fwd.asc"))
    par = sorted(src.glob("*Scan_414-Parameters.txt"))
    if len(asc) != 1 or len(par) != 1:
        raise SystemExit(f"{src} 里要正好有一个 *Scan_414-PC2X-fwd.asc 和一个 *Scan_414-Parameters.txt（找到 {len(asc)} 和 {len(par)} 个）")
    a, head = daisy.read_asc(asc[0])
    info = daisy.frame_info(head, "Scan_414 的 .asc")
    params = daisy.read_parameters(par[0])
    acq = daisy.acquisition(params)
    folder = daisy.saved_folder(params)
    t_raw = daisy.folder_temperature(folder, CONFIG["temperature"]["pattern"])
    unknown = []
    for key in params:
        try:
            daisy.parameter(params, key)
        except ValueError:
            unknown.append(key)
    # 噪声：左右两边各 15 列（离器件最远），每行减去这一段自己的平均
    band = np.concatenate([a[:, :15], a[:, -15:]], axis=0)
    resid = band - band.mean(axis=1, keepdims=True)
    lag1 = float(np.sum(resid[:, 1:] * resid[:, :-1]) / np.sum(resid[:, 1:] ** 2))
    # 把这一幅当成两个"温度"放进临时文件夹，走一遍完整的导入（只为检验真文件的格式；临时文件夹随后删掉）
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for n, t in enumerate((t_raw, t_raw + 0.01)):
            sub = tmp / "lab" / f"{n:02d}_c{t:.2f}K"
            sub.mkdir(parents=True)
            (sub / "Scan_414-PC2X-fwd.asc").write_bytes(asc[0].read_bytes())
            (sub / "Scan_414-Parameters.txt").write_bytes(par[0].read_bytes())
        cfg = {"signal": "PC2X", "temperature": {"pattern": CONFIG["temperature"]["pattern"], "calibrated": False}, "unit": "V", "length_scale": "auto",
               "device": {"design": labsim.design_of(m6.synth_config()), "angle": 90.0, "centre": [2e-6, 3e-6]}}
        setup, notes = import_daisy.import_folder(tmp / "lab", tmp / "out", cfg, log=lambda s: None)
        scan = ms.load_scan(tmp / "out")
        identical = bool(np.array_equal(scan.stack[0], a))
        acquisition_keys = sorted(k for k in setup["acquisition"][0] if k not in ("scan", "folder", "temperature_from", "channels"))
    out = {"what": "Henry 2026-11-30 上传的 Scan_414 的两个文件（实验室的原始数据，没有入库）：只检验读入、元数据的解析和噪声的估计，不出物理结论（D101）",
           "label": "measured (lab file; read-only check)",
           "asc": {"shape": list(a.shape), "channel": info["channel"], "direction": info["direction"], "x_length_m": info["x_length"], "y_length_m": info["y_length"],
                   "z_unit": info["z_unit"], "header_keys": sorted(head), "header_keys_expected_missing": sorted(set(daisy.ASC_KEYS) - set(head)),
                   "min": float(a.min()), "max": float(a.max()), "negative_fraction": float((a < 0).mean())},
           "parameters": {"n_keys": len(params), "keys_not_parsed_as_number_with_known_unit": len(unknown),
                          "acquisition": {k: v for k, v in acq.items() if k not in ("date",)}, "saved_folder": folder},
           "consistency": {"pixels": bool((acq["columns"], acq["lines"]) == (info["nx"], info["ny"])),
                           "range": bool(np.isclose(acq["range_x_m"], info["x_length"]) and np.isclose(acq["range_y_m"], info["y_length"])),
                           "offset": bool(np.isclose(acq["offset_x_m"], info["x_offset"], rtol=1e-3) and np.isclose(acq["offset_y_m"], info["y_offset"], rtol=1e-3))},
           "temperature": {"raw_K": t_raw, "calibrated_K": float(ms.calibrate_temperature(t_raw))},
           "noise_far_columns": {"within_line_sigma_V": float(resid.std()), "lag1_correlation_along_fast_axis": lag1},
           "import": {"array_identical_after_import": identical, "pixel_nominal_m": list(scan.pixel), "fast_axis": scan.fast_axis, "acquisition_keys": acquisition_keys,
                      "single_scan_refused": None}}
    with tempfile.TemporaryDirectory() as tmp:                         # 只有一幅时导入应当拒绝并说明原因
        tmp = Path(tmp)
        sub = tmp / "lab" / f"00_c{t_raw:.2f}K"
        sub.mkdir(parents=True)
        (sub / "Scan_414-PC2X-fwd.asc").write_bytes(asc[0].read_bytes())
        try:
            import_daisy.import_folder(tmp / "lab", tmp / "out", cfg, log=lambda s: None)
            out["import"]["single_scan_refused"] = False
        except SystemExit as exc:
            out["import"]["single_scan_refused"] = "至少要两个温度" in str(exc)
    OUT_REP.mkdir(parents=True, exist_ok=True)
    (OUT_REP / "m13_scan414.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    log(json.dumps({k: out[k] for k in ("consistency", "temperature", "noise_far_columns", "import")}, ensure_ascii=False))


# ---------------------------------------------------------------- 表格和图
NAMES = {"baseline": "基准（50 nm，4 × 6 μm）", "pixel 25 nm": "像素 25 nm", "pixel 100 nm": "像素 100 nm", "pixel 200 nm": "像素 200 nm", "window 8 x 8 um": "窗口 8 × 8 μm",
         "drift: random walk": "漂移：随机游走", "drift up to half the window": "漂移到半个窗口（±2 μm）", "no in-frame drift": "一幅图之内没有漂移",
         "device size off by 5%": "器件尺寸整体偏离（标准差 5%）", "raised-film topography (M8 style)": "形貌是凸起的领结（对照）"}


def stage_tables():
    out = read_results()
    f = lambda v, n=2: "—" if v is None else f"{v:.{n}f}"
    print("# M13 的表格：把实验室的文件读进来并摆正（由 `python scripts/run_m13.py tables` 生成；合成数据 SYNTHETIC）\n")
    print("生成扫描用的参数范围是 ASSUMED（docs/assumptions.md 第 11 节）。长度都是名义的，除非写了\"实际\"。\n")
    if "geometry" in out:
        G = out["geometry"]
        s = G["settings"]
        print(f"每种条件 {s['n']} 个样本（种子 {s['seeds'][0]}–{s['seeds'][1]}），每个 7 幅图。比例 sx、sy 各自在 {s['scale_range'][0]}–{s['scale_range'][1]} 里取，"
              f"转角 90° ± 5°，沟槽宽 {s['trench_width_range_nm'][0]:.0f}–{s['trench_width_range_nm'][1]:.0f} nm。\n")
        print("## 表 1 长度的比例：估计值 / 真值 − 1 的绝对值\n")
        print("sy 的真值是不含一幅图之内伸缩的那个；\"对各幅图的平均\"一列是与各幅图实际的慢轴比例的平均相比。覆盖率：误差不超过两倍不确定度的样本比例（不含 / 含加工的公差）。\n")
        print("| 条件 | sx：中位数 | 90% 分位 | sy：中位数 | 90% 分位 | sy 对各幅图的平均：中位数 | 带符号的中位数 (sx / sy) | 覆盖率 sx | 覆盖率 sy | 报\"两个方向的比例不同\"的样本 |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        pc = lambda v: "—" if v is None else f"{100 * v:.0f}%"
        for name, c in G["conditions"].items():
            print(f"| {NAMES[name]} | {100 * c['scale_error_median'][0]:.2f}% | {100 * c['scale_error_p90'][0]:.2f}% | {100 * c['scale_error_median'][1]:.2f}% | "
                  f"{100 * c['scale_error_p90'][1]:.2f}% | {100 * c['sy_error_against_frame_mean_median']:.2f}% | {100 * c['scale_error_signed_median'][0]:+.2f}% / {100 * c['scale_error_signed_median'][1]:+.2f}% | "
                  f"{pc(c['scale_within_2_sigma'][0])} / {pc(c['scale_within_2_sigma_with_tolerance'][0])} | {pc(c['scale_within_2_sigma'][1])} / {pc(c['scale_within_2_sigma_with_tolerance'][1])} | "
                  f"{c['scans_with_anisotropy_flag']} / {c['n']} |")
        print("\n## 表 2 各幅图相对第 0 幅的位移（名义像素）\n")
        print("只算真值里\"共有的区域够\"（窄桥每端有 0.5 μm 以上的展宽段）的样本，第 1–6 幅。\n")
        print("| 条件 | 够的样本 | 帧数 | 误差在 0.2 个像素以内的 | 中位数 | 90% 分位 | 最大 | 超过 0.2 的帧 | 其中被报出的（靠这一幅自己的报警） | 真的位移最大（像素） |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for name, c in G["conditions"].items():
            share = "—" if c["shift_share_within_limit"] is None else f"{100 * c['shift_share_within_limit']:.1f}%"
            print(f"| {NAMES[name]} | {c['scans_with_enough_taper']} / {c['n']} | {c['frames_checked']} | {share} | {f(c['shift_error_px_median'], 3)} | "
                  f"{f(c['shift_error_px_p90'], 3)} | {f(c['shift_error_px_max'], 2)} | {c['frames_over_limit']} | {c['frames_over_limit_reported']}（{c['frames_over_limit_reported_by_frame_flag']}） | {c['true_shift_px_max']:.0f} |")
        print("\n## 表 3 报警\n")
        print("变形的报警：真值里一幅图之内的剪切或伸缩超过两个（实际）像素的样本数；报对的 / 误报的 / 漏报的。\n")
        print("| 条件 | 共有区域不够的样本 | 其中报出\"展宽段不够\"的 | 够的样本里误报的 | 有\"沟槽不清楚\"的帧的样本 | 报\"位移过半个窗口\"的 | 变形：真的超过的样本 | 报对 / 误报 / 漏报 |\n| --- | --- | --- | --- | --- | --- | --- | --- |")
        for name, c in G["conditions"].items():
            print(f"| {NAMES[name]} | {c['scans_without_enough_taper']} | {c['of_which_flagged']} | {c['taper_flag_but_enough']} | {c['scans_with_unclear_frames']} | "
                  f"{c['scans_with_half_window_flag']} | {c['deformation_true']} | {c['deformation_flag_and_true']} / {c['deformation_flag_but_not_true']} / {c['deformation_true_but_no_flag']} |")
        print("\n## 表 4 别的量（绝对误差的中位数）\n")
        print("| 条件 | 转角 (°) | 沟槽宽度 (nm) | 一幅图之内的剪切 (nm，实际) | 慢轴的伸缩 (nm，实际) | 沟槽的高度差 (nm，中位数；真值 −60) | 各幅图 r² 最小值的中位数 | 每个样本的时间 (s) |\n| --- | --- | --- | --- | --- | --- | --- | --- |")
        for name, c in G["conditions"].items():
            print(f"| {NAMES[name]} | {c['angle_error_deg_median_abs']:.2f} | {c['width_error_nm_median_abs']:.0f} | {c['shear_error_nm_median_abs']:.0f} | "
                  f"{c['stretch_error_nm_median_abs']:.0f} | {c['amplitude_nm_median']:.1f} | {c['r2_min_median']:.2f} | {c['seconds_per_scan']:.0f} |")
        a = G["acceptance"]
        yes = lambda v: "通过" if v else "没通过"
        print("\n## 验收（跑之前定的，docs/assumptions.md 第 11 节）\n")
        print("| 条 | 内容 | 结果 |\n| --- | --- | --- |")
        print("| 1 | 长度的比例：两个系数误差的中位数都不超过 3% | " + "；".join(f"{NAMES[n]} {yes(v)}" for n, v in a["scale"].items()) + " |")
        print("| 2 | 位移：共有区域够的样本里，90% 以上的帧在 0.2 个像素以内 | " + "；".join(f"{NAMES[n]} {yes(v)}" for n, v in a["shift_share"].items()) + " |")
        C = G["conditions"]
        print("| 3 | 其余的帧全部被报出 | " + "；".join(f"{NAMES[n]} {yes(v)}（{C[n]['frames_over_limit']} 帧" + ("，无从检验" if C[n]["frames_over_limit"] == 0 else "") + "）"
                                                 for n, v in a["shift_rest_reported"].items()) + " |")
        n_bad = sum(C[n]["scans_without_enough_taper"] for n in C)
        empty = [NAMES[n] for n in C if C[n]["scans_without_enough_taper"] == 0]
        print("| 4 | 共有区域不够的样本全部被报出（全部条件） | " + ("通过" if all(a["insufficient_all_flagged"].values()) else "没通过：" + "、".join(NAMES[n] for n, v in a["insufficient_all_flagged"].items() if not v))
              + f"（共 {n_bad} 个这样的样本" + (f"；{'、'.join(empty)} 里一个也没有，无从检验" if empty else "") + "） |")
    if "import" in out:
        I = out["import"]
        print("\n## 表 5 导入的往返（合成的 Daisy 文件夹）\n")
        print("| 样本 | 信号逐位相同 | 形貌逐位相同 | 像素 | 每像素的时间 | 温度的误差 (K) | 写成文本时舍入的相对误差 | 导入后对齐与直接对齐的差（像素 / 比例） |\n| --- | --- | --- | --- | --- | --- | --- | --- |")
        for r in I["rows"]:
            ok = lambda v: "是" if v else "否"
            print(f"| {r['i']} | {ok(r['signal_identical'])} | {ok(r['topography_identical'])} | {ok(r['pixel_ok'])} | {ok(r['sample_time_ok'])} | {r['temperature_error_K']:.4f} | "
                  f"{r['text_rounding_relative']:.1e} | {r['alignment_shift_difference_px']:.1e} / {r['alignment_scale_difference']:.1e} |")
        print(f"\n导入的验收：{'通过' if I['passed'] else '没通过'}。温度的误差来自合成的文件夹名里读数只写三位小数。")
    path = OUT_REP / "m13_scan414.json"
    if path.exists():
        S = json.loads(path.read_text(encoding="utf-8"))
        print("\n## 表 6 用 Scan_414 的两个文件对读入（实验室的文件，只读；不出物理结论）\n")
        print("| 项目 | 结果 |\n| --- | --- |")
        print(f"| .asc | {S['asc']['shape'][0]} 行 × {S['asc']['shape'][1]} 列，通道 {S['asc']['channel']} {S['asc']['direction']}，单位 {S['asc']['z_unit']}；表头里预期的键缺 {len(S['asc']['header_keys_expected_missing'])} 个 |")
        print(f"| 参数文件 | {S['parameters']['n_keys']} 个键；像素数、尺寸、偏移与 .asc 的表头一致：{S['consistency']['pixels']} / {S['consistency']['range']} / {S['consistency']['offset']} |")
        acq = S["parameters"]["acquisition"]
        print(f"| 读到的采集参数 | 每像素 {acq['sample_time_s'] * 1e3:.0f} ms，扫描速度 {acq['scan_speed_m_per_s'] * 1e9:.0f} nm/s，转角 {acq['rotation_deg']}°，针尖频率 {acq['excitation_frequency_Hz'] / 1e3:.3f} kHz，一幅 {acq['frame_time_s']:.0f} s |")
        print(f"| 温度 | 文件夹名 {S['parameters']['saved_folder']} → 读数 {S['temperature']['raw_K']} K → 校准后 {S['temperature']['calibrated_K']:.3f} K |")
        print(f"| 噪声（最左、最右各 15 列） | 一行之内的标准差 {S['noise_far_columns']['within_line_sigma_V'] * 1e3:.1f} mV；沿快轴相邻像素的相关 {S['noise_far_columns']['lag1_correlation_along_fast_axis']:.2f} |")
        print(f"| 完整的导入（把这一幅当两个温度） | 数组逐位相同：{S['import']['array_identical_after_import']}；只有一幅时拒绝并说明：{S['import']['single_scan_refused']} |")


def stage_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _init()
    out = read_results()
    G = out["geometry"]["conditions"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), constrained_layout=True)
    sim = simulate(0, "baseline")
    truth, setup = sim["truth"], sim["setup"]
    pixel = truth["pixel"]
    topo = np.array([sim["arrays"][item["topography"]] for item in setup["images"]])
    r = lg.align(topo, (pixel, pixel), setup["device"]["design"], 90.0)
    for ax, k in zip(axes[0], (0, 3)):
        z = lg.level_rows(topo[k], np.ones(topo[k].shape, bool))
        ax.imshow(z * 1e9, cmap="gray", origin="upper", extent=(0, topo.shape[2] * pixel * 1e6, topo.shape[1] * pixel * 1e6, 0))
        fr = r["frames"][k]                                             # 这一幅自己的剪切和慢轴的伸缩也画进去
        t = lg.trench_template(topo.shape[1:], (pixel, pixel), setup["device"]["design"], r["centre_m"][k], r["angle"],
                               (r["scale"][0], r["scale"][1] * (1 + fr["stretch"])), r["width"], fr["shear"], blur=r["blur"])
        ax.contour((np.arange(topo.shape[2]) + 0.5) * pixel * 1e6, (np.arange(topo.shape[1]) + 0.5) * pixel * 1e6, t, levels=[0.5], colors="tab:red", linewidths=0.8)
        ax.plot(*np.array(truth["centre_m"][k]) * 1e6, "+", color="tab:blue", ms=12, label="true bridge centre")
        ax.plot(*np.array(r["centre_m"][k]) * 1e6, "x", color="tab:red", ms=8, label="fitted")
        ax.set_title(f"SYNTHETIC topography, frame {k} (nominal 50 nm pixels)\nred: fitted trench (this frame's shear and stretch included)", fontsize=10)
        ax.set_xlabel("x, nominal (um)")
        ax.set_ylabel("y, nominal (um)")
        ax.legend(fontsize=8, loc="lower right")
    names = list(G)
    short = ["baseline", "25 nm", "100 nm", "200 nm", "8x8 um", "walk", "half window", "no in-frame", "size 5%", "raised film"]
    x = np.arange(len(names))
    ax = axes[1][0]
    ax.bar(x - 0.2, [100 * G[n]["scale_error_median"][0] for n in names], 0.4, label="sx (across the bridge), median |error|")
    ax.bar(x + 0.2, [100 * G[n]["scale_error_median"][1] for n in names], 0.4, label="sy (along the bridge)")
    ax.axhline(100 * SCALE_LIMIT, color="k", lw=0.8, ls="--", label="acceptance limit (baseline, 100 nm)")
    ax.set_xticks(x, short, rotation=30, ha="right")
    ax.set_ylabel("length-scale error (%)")
    ax.set_yscale("log")
    ax.set_title("length scale: estimate / truth - 1", fontsize=10)
    ax.legend(fontsize=8)
    ax = axes[1][1]
    share = [100 * (G[n]["shift_share_within_limit"] or 0) for n in names]
    ax.bar(x, share, 0.6, color="tab:green")
    ax.axhline(100 * SHIFT_SHARE, color="k", lw=0.8, ls="--", label="acceptance limit")
    for xi, n in zip(x, names):
        ax.text(xi, 3, f"{G[n]['scans_with_enough_taper']}/{G[n]['n']}", ha="center", fontsize=8, color="w")
    ax.set_xticks(x, short, rotation=30, ha="right")
    ax.set_ylabel("frames with shift error <= 0.2 px (%)")
    ax.set_title("frame shifts (scans whose common region is sufficient; count shown in the bars)", fontsize=10)
    ax.legend(fontsize=8, loc="center right")
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG / "m13_geometry.png", dpi=120)
    print(OUT_FIG / "m13_geometry.png")


if __name__ == "__main__":
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    if STAGE == "geometry":
        stage_geometry(log)
    elif STAGE == "import":
        stage_import(log)
    elif STAGE == "scan414":
        stage_scan414(log)
    elif STAGE == "tables":
        stage_tables()
    elif STAGE == "figure":
        stage_figure()
    else:
        raise SystemExit(f"不认识的阶段：{STAGE}")
    if STAGE in ("geometry", "import", "scan414"):
        print(f"完成（{STAGE}），用时 {time.time() - t0:.0f} s")

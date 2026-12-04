#!/usr/bin/env python
"""M14 入口：信号怎么处理；眼前这批数据的条件下（A 格）现有的方法能读出什么。

规程在 docs/phase4_plan.md 的 M14 一节和 docs/assumptions.md 第 12 节，看结果之前定的。全部是合成数据（SYNTHETIC）：
样本由 WP1 的正向模型生成（七个温度、三种局部转变宽度），实验室条件的扫描和信号链由 boson.inverse.labsim 生成。

用法：
  python scripts/run_m14.py data       生成样本（data/wp4/m14_*.npz；每组每种宽度一个文件）
  python scripts/run_m14.py handling   相位、去程和回程的延迟：验收（12.3）
  python scripts/run_m14.py align      报告集的 G1、G2 两档几何：在形貌上对齐（结果存在缓存里，与信号无关）
  python scripts/run_m14.py select     选择集：可能要改的几处、给错输入时的报警；写 m14_selection.json（界限和哪几处合起来）
  python scripts/run_m14.py report     报告集：全部条件，只跑一次
  python scripts/run_m14.py m8check    在 A 格过了的几处，在 M8 的演示数据上再比一次
  python scripts/run_m14.py alarms     第 4 处：报警的界限按估出的噪声现算（选择集说要做才做；--force 照样跑）
  python scripts/run_m14.py tables     表格（Markdown，打印到屏幕）
  python scripts/run_m14.py figure     画 figures/phase4/m14_conditions.png
  python scripts/run_m14.py all        上面除 tables 以外的各阶段按顺序跑一遍
  加 --quick：每组 3 个样本（种子另取），结果写到 data/wp4/quick/，只为走通流程和量时间。
  加 --resume：每种条件、每种宽度算完都存在 data/wp4/m14_cache/ 里；中途断了，加这个选项重跑时已算完的直接读（代码改过就不要用）。
只用本机 CPU。默认的分析流程和入库的 M1–M13 结果都不动。
"""
import os
import sys

STAGE = next((a for a in sys.argv[1:] if not a.startswith("-")), "tables")
if STAGE in ("all", "data", "handling", "align", "select", "report", "m8check", "alarms"):      # 按样本并行，每个进程只用一个线程
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_v, "1")

import dataclasses
import gc
import json
import pickle
import tempfile
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_m6 as m6  # noqa: E402
from boson.inverse import labgeom as lg, labsignal as ls, labsim, measured as ms  # noqa: E402

QUICK = m6.QUICK
RESUME = "--resume" in sys.argv
OUT_REP = (m6.DATA / "quick") if QUICK else (ROOT / "reports" / "phase4")
OUT_FIG = (m6.DATA / "quick") if QUICK else (ROOT / "figures" / "phase4")
CACHE = m6.DATA / ("quick" if QUICK else "") / "m14_cache"
RESULTS = OUT_REP / "m14_results.json"
SELECTION = OUT_REP / "m14_selection.json"
r4 = m6.r4

T7 = (6.70, 7.35, 7.79, 8.01, 8.25, 8.33, 8.48)        # Fig. 2(a) 的七个温度
WIDTHS = (0.02, 0.3, 1.0)                              # 局部转变宽度 (K)
# 各组样本：名字 → (样本的种子起点, 个数, lab_scan 的种子起点)
SETS = ({"handling": (1_295_000, 3, 16_900_000), "select": (1_295_100, 3, 16_900_100), "report": (1_295_200, 3, 16_900_200)} if QUICK else
        {"handling": (1_200_040, 40, 16_100_000), "select": (1_210_000, 20, 16_200_000), "report": (1_250_000, 40, 16_300_000)})
PHASE_SEED0 = 16_950_000 if QUICK else 16_150_000
BOOT_SEED, BOOT_N = 2026, 2000
TAU_A = labsim.tau_for_lag1(0.5)                       # A 格的时间常数（每像素的时间为单位）：相邻像素的噪声相关 0.5
HEALING_TRUE = 0.862e-6                                # 合成薄膜的热化长度（与转变宽度无关）
REG = ("bridge_core", "bridge_ends", "taper")
ROI_HALF = 1.6e-6
# A 格。gen：造数据；ana：分析。没写的用这里的值
GEN0 = dict(pixel=20e-9, snr=45.0, level="G0", bin=2, chain=dict(tau=TAU_A, baseline=1.0))
ANA0 = dict(scale=1.0, retrace="average", healing=None, settings=None, shift_m=0.0, rotate=0.0, width=None, modes=("F", "T"))


def _c(**chain):
    return dict(chain={**GEN0["chain"], **chain})


def conditions(which, choice=None):
    """条件的表：名字 → (gen 的改动, ana 的改动)。which："select" 或 "report"。choice：选择集定下来的东西（report 用）。"""
    wmin = (choice or {}).get("whiten_min_row_fraction")
    c2, quiet = {"fast_correlation": "estimate"}, {"quiet_distance": 0.6e-6}
    out = {"reference": (dict(snr=1e9, chain=None), {}), "A0": ({}, {})}
    wrong = {"wrong: mask shifted 50 nm": ({}, dict(shift_m=50e-9)), "wrong: mask rotated 3 deg": ({}, dict(rotate=3.0)),
             "wrong: bridge width 0.3 um": ({}, dict(width=0.3e-6)), "wrong: healing 0.5 um": ({}, dict(healing=0.5e-6)),
             "wrong: healing 1.5 um": ({}, dict(healing=1.5e-6)), "wrong: scale +3%": ({}, dict(scale=1.03)), "wrong: scale +10%": ({}, dict(scale=1.10)),
             "A0, true healing": ({}, dict(healing=HEALING_TRUE))}
    changes = {
        "tau 1.5": (_c(tau=1.5), {}), "line offset 0.5": (_c(line_offset=0.5), {}), "band 15%": (_c(band=0.15), {}),
        "forward + shift": ({}, dict(retrace="forward")), "tau 1.5, forward + shift": (_c(tau=1.5), dict(retrace="forward")),
        "pair": ({}, dict(retrace="pair", modes=("T",))), "tau 1.5, pair": (_c(tau=1.5), dict(retrace="pair", modes=("T",))),
        "C2": ({}, dict(settings=c2)), "tau 1.5, C2": (_c(tau=1.5), dict(settings=c2)), "line offset 0.5, C2": (_c(line_offset=0.5), dict(settings=c2)),
        "band 15%, quiet distance": (_c(band=0.15), dict(settings=quiet)),
        "P100": (dict(pixel=150e-9, bin=1), {}), "P100, C1": (dict(pixel=150e-9, bin=1), dict(settings="C1")),
    }
    if which == "select":
        for v in (0.1, 0.2, 0.3):
            changes[f"C3 {v:g}"] = ({}, dict(settings={"whiten_min_row_fraction": v}, modes=("T",)))
            changes[f"line offset 0.5, C3 {v:g}"] = (_c(line_offset=0.5), dict(settings={"whiten_min_row_fraction": v}, modes=("T",)))
        return {**out, **changes, **wrong}
    c3 = {"whiten_min_row_fraction": wmin}
    changes.update({"C3": ({}, dict(settings=c3)), "line offset 0.5, C3": (_c(line_offset=0.5), dict(settings=c3))})
    if set((choice or {}).get("combine") or []) >= {"C2", "C3"}:        # 合起来的一格：两处在选择集上都过了才做（12.4）
        changes.update({"C2+C3": ({}, dict(settings={**c2, **c3})), "line offset 0.5, C2+C3": (_c(line_offset=0.5), dict(settings={**c2, **c3})),
                        "tau 1.5, C2+C3": (_c(tau=1.5), dict(settings={**c2, **c3}))})
    degrade = {
        "A0, G1": (dict(level="G1"), {}), "A0, G2": (dict(level="G2"), {}),
        "gain 5%": (_c(gain_sd=0.05), {}), "gain 20%": (_c(gain_sd=0.20), {}),
        "tau 0": (_c(tau=0.0), {}), "tau 0.15": (_c(tau=0.15), {}), "tau 0.5": (_c(tau=0.5), {}),
        "forward only": ({}, dict(retrace="forward, no shift")), "tau 1.5, forward only": (_c(tau=1.5), dict(retrace="forward, no shift")),
        "band 5%": (_c(band=0.05), {}), "snr 15": (dict(snr=15.0), {}),
    }
    return {**out, **degrade, **changes, **wrong}


def base_of(name, names):
    """配对差相对谁算。名字是“某个条件, 某处改动”的，相对那个条件（它得在这一批里）；别的相对 A0。A0 和参照没有。"""
    if name in ("A0", "reference"):
        return None
    head = name.split(", ")[0]
    return head if head != name and head in names else "A0"


_W = {}


def cfg7():
    return dataclasses.replace(m6.synth_config(), temperatures=T7)


def dataset(group, width):
    seed0, n, _ = SETS[group]
    return m6.generate(("quick_" if QUICK else "") + f"m14_{group}_w{width:g}", seed0 + np.arange(n), cfg=cfg7(), film=m6.wp4_film(transition_width=width))


def _init(group):
    cfg = cfg7()
    _W.update(group=group, cfg=cfg, bench=m6.Bench(cfg), data={w: dataset(group, w) for w in WIDTHS})


# ---------------------------------------------------------------- 造数据、摆几何
LEVELS = {"G0": dict(drift=None, shear_size=0.0, stretch_size=0.0), "G1": dict(drift="independent", drift_size=1.0e-6, shear_size=0.0, stretch_size=0.0),
          "G2": dict(drift="independent", drift_size=1.0e-6, shear_size=300e-9, stretch_size=300e-9)}


def simulate(i, width, gen):
    d, cfg = _W["data"][width], _W["cfg"]
    g = {**GEN0, **gen}
    return labsim.lab_scan({"stack": d["stack"][i], "tc": d["tc"][i]}, cfg, pixel=g["pixel"], window=(4e-6, 6e-6), scale=(1.5, 1.5), angle=90.0,
                           frames=tuple(range(len(T7))), snr=g["snr"], seed=SETS[_W["group"]][2] + i, chain=g["chain"], **LEVELS[g["level"]])


def load(sim):
    """lab_scan 的结果 → measured.Scan（走写文件夹再读回的路，与真实数据相同）。返回 (scan, Y 去程, Y 回程)。"""
    with tempfile.TemporaryDirectory() as tmp:
        labsim.write_folder(tmp, sim)
        scan = ms.load_scan(tmp)
        quad = ls.load_quadrature(tmp, scan) if sim["setup"]["images"][0].get("quadrature") else (None, None)
    return dataclasses.replace(scan, folder=None), quad[0], quad[1]


def bin_scan(scan, b):
    if b == 1:
        return scan
    stack, valid = ms.bin_pixels(scan.stack, scan.valid, b, b)
    topo = None if scan.topo is None else ms.bin_pixels(scan.topo, np.isfinite(scan.topo), b, b)[0]
    back = None if scan.retrace is None else ms.bin_pixels(scan.retrace, np.isfinite(scan.retrace), b, b)[0]
    return dataclasses.replace(scan, stack=np.where(valid, stack, np.nan), valid=valid, topo=topo, retrace=back, pixel=(scan.pixel[0] * b, scan.pixel[1] * b))


def geometry(i, sim, scan_b, level, b):
    """对齐的结果（labgeom.align 的字典）。G0：比例、位置给真值；G1、G2：在合并以后的形貌上估（缓存，与信号无关）。"""
    tr = sim["truth"]
    if level == "G0":
        return {"usable": True, "scale": tr["scale"], "centre_m": tr["centre_m"], "angle": tr["angle"], "width": tr["trench_width"], "flags": [],
                "shifts_px": (np.array(tr["shifts_px"]) / b).tolist()}
    path = CACHE / f"align_{_W['group']}_{level}_b{b}_{i:03d}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    try:
        r = lg.align_scan(scan_b)
    except Exception as exc:                                             # noqa: BLE001  对齐自己出错也算“认不出器件”，原因记在 flags 里
        r = {"usable": False, "flags": [f"align_scan 出错：{type(exc).__name__}: {exc}"[:200]]}
    keep = {k: r[k] for k in ("usable", "scale", "centre_m", "angle", "width", "flags", "shifts_px", "kinds", "taper_m", "scale_sigma") if k in r}
    keep["truth"] = {"scale": tr["scale"], "shifts_px": (np.array(tr["shifts_px"]) / b).tolist(), "centre_m": tr["centre_m"]}
    path.write_bytes(pickle.dumps(keep))
    return keep


# ---------------------------------------------------------------- 误差
KINDS = {"重心偏离": "centroid", "倾斜": "tilt", "衬底像素": "substrate", "指定的热化长度": "healing", "没有解释掉": "misfit", "达到容差": "stability",
         "没有算进模型": "unmodelled shift", "没有数据": "missing data"}


def _regions(res, truth, zone):
    u = np.abs(res["grid"]["U"])
    half = _W["cfg"].bridge_length / 2
    film = np.isfinite(truth) & res["grid"]["mask"] & ~zone
    return {"bridge_core": film & (u < half - 0.2e-6), "bridge_ends": film & (u < half) & (u >= half - 0.2e-6), "taper": film & (u >= half) & (u < ROI_HALF)}


def _truth(res, i, width):
    cfg, t = _W["cfg"], _W["bench"].truth(_W["data"][width], i, width=width)
    tc = labsim.truth_on_grid(np.where(cfg.geometry().mask, t["tc"], np.nan), cfg, res)
    zone = labsim.truth_on_grid(t["zone"], cfg, res, fill=True)
    return tc, zone


def errors_T(tc_map, res, i, width):
    truth, zone = _truth(res, i, width)
    out = {}
    for name, sel in _regions(res, truth, zone).items():
        ok = sel & np.isfinite(tc_map)
        out[name] = (float(((tc_map - truth) ** 2)[ok].sum()), int(ok.sum()))
        # 对照：真的 Tc 在这个区域里本身起伏多大（相对这个样本、这个区域的平均）。Tc 图的误差比它大，就等于没有读出空间上的变化
        out[name + "|spread"] = (float(((truth[ok] - truth[ok].mean()) ** 2).sum()) if ok.any() else 0.0, int(ok.sum()))
    return out


def errors_F(res, i, width):
    truth, zone = _truth(res, i, width)
    lo, hi = res["interval"]
    pk, temps = res["peak_frame_temperature"], np.asarray(res["temps"])
    out = {}
    for name, sel in _regions(res, truth, zone).items():
        clear = sel & np.isfinite(pk)
        inside = clear & (np.isnan(lo) | (truth >= lo)) & (np.isnan(hi) | (truth <= hi))
        floor = np.abs(truth[clear][:, None] - temps[None, :]).min(axis=1) if clear.any() else np.zeros(0)
        out[name] = {"cells": int(sel.sum()), "clear": int(clear.sum()), "inside": int(inside.sum()), "peak_sq": float(((pk - truth) ** 2)[clear].sum()),
                     "floor_sq": float((floor**2).sum())}
    return out


def _kinds(flags):
    return sorted({name for f in flags for word, name in KINDS.items() if word in f})


def _info(res):
    n, d = res["noise"], res["diagnostics"]
    return {"flags": _kinds(res["flags"]), "cutoff_nm": res["cutoff"]["used_m"] * 1e9, "healing_um": res["healing"]["used_m"] * 1e6, "healing_from": res["healing"]["from"],
            "sigma": n["sigma"], "row_fraction": n.get("row_fraction"), "lag1": n.get("lag1"), "whitened": bool(res["whitened"]),
            "misfit": d.get("misfit_over_signal"), "quiet_excess": d.get("quiet_excess"), "centroid": d.get("centroid_offset_over_width"), "tilt": d.get("centroid_tilt_deg"),
            "residual_lag1": d.get("residual_lag1_along_fast_axis")}


# ---------------------------------------------------------------- 一个样本、一种条件
def _settings(ana, scan2, sim):
    s = ana["settings"]
    if s == "C1":                                                        # 截止长度的候选不取比实际像素、比延迟的长度短的
        bound = max(scan2.pixel[0], sim["truth"].get("chain", {}).get("delay_px", 0.0) * scan2.pixel[0])
        return {"cutoffs": tuple(c for c in ms.DEFAULTS["cutoffs"] if c >= bound - 1e-12)}
    return s


def _job(job):
    i, width, name, gen, ana = job
    t0 = time.time()
    g, a = {**GEN0, **gen}, {**ANA0, **ana}
    row = {"i": i}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            row.update(_run(i, width, name, g, a))
    except Exception as exc:                                             # noqa: BLE001  一个样本失败不让整组停下；失败的原因记下来
        row["failed"] = f"{type(exc).__name__}: {exc}"[:300]
    row["seconds"] = time.time() - t0
    gc.collect()                                                        # 反卷积算符里有循环引用（缓存的求解函数），不及时回收的话每个进程会涨到几个 GB
    return row


def _analyse(scan2, shifts, mode, a, settings):
    return ms.analyze(scan2, mode=mode, healing=a["healing"], settings=settings, shifts=shifts, keep=bool(a.get("keep")))


def _run(i, width, name, g, a):
    sim = simulate(i, width, g)
    b = g["bin"]
    scan, _, _ = load(sim)
    out = {}
    how = a["retrace"] if scan.retrace is not None else "forward, no shift"
    delay = None
    if scan.retrace is not None:
        delay = ls.retrace_delay(scan.stack, scan.retrace)
        out["delay_px"], out["delay_true_px"] = delay["delay_px"], sim["truth"]["chain"]["delay_px"]
    views = []                                                          # [(Scan, 加在位移上的 (行, 列)，合并以后的像素)]
    for h in (("forward", "backward") if how == "pair" else (how,)):
        sc_h, extra, _ = ls.combine(scan, how=h, binning=b, delay=delay)
        views.append((bin_scan(sc_h, b), extra / b))
    geo = geometry(i, sim, views[0][0], g["level"], b)
    out["alignment_flags"] = len(geo.get("flags", []))
    if not geo.get("usable", True):
        out["failed"] = "alignment refused: reference frame not usable"
        return out
    if g["level"] != "G0":
        tr = geo["truth"]
        out["scale_error"] = (np.array(geo["scale"]) / np.array(tr["scale"]) - 1).tolist()
        out["shift_error_px"] = float(np.abs(np.array(geo["shifts_px"]) - np.array(tr["shifts_px"])).max())
    geo = {**geo, "scale": [s * a["scale"] for s in geo["scale"]]}
    done = {}
    for mode in a["modes"]:
        results = []
        for scan_b, extra in views:
            scan2, shifts = lg.apply(scan_b, geo)
            dev = dict(scan2.device)
            if a["shift_m"]:
                dev["centre"] = [dev["centre"][0] + a["shift_m"], dev["centre"][1]]                  # 横移：垂直于窄桥（窄桥沿 y）
            if a["rotate"]:
                dev["angle"] = dev["angle"] + a["rotate"]
            if a["width"]:
                dev["design"] = {**dev["design"], "bridge_width": a["width"]}
            scan2 = dataclasses.replace(scan2, device=dev)
            results.append(_analyse(scan2, shifts + extra, "auto" if mode == "F" else "tc", a, _settings(a, scan2, sim)))
        res = results[0]
        if mode == "T":
            tc = np.mean([r["tc"] for r in results], axis=0)
            out["T"] = {"err": errors_T(tc, res, i, width), **_info(res)}
            if "tc_plain" in res:
                out["T"]["err_plain"] = errors_T(res["tc_plain"], res, i, width)
        else:
            if res["mode"] != "frames":
                raise RuntimeError(f"mode auto 给出的是 {res['mode']}，不是 frames")
            out["F"] = {"err": errors_F(res, i, width), **_info(res)}
            done["w"] = res
    if "w" in done:                                                     # 逐幅的灵敏度图与参照的差（窄桥内部）。参照存两份：
        # w 是参照这一行自己的结果（默认设置，热化长度从信号估；12.2 说的“同样的两种读法”）；w_true 是参照改用真的热化长度
        res = done["w"]
        ref_path = CACHE / f"ref_{_W['group']}_w{width:g}_{i:03d}.npz"
        truth, zone = _truth(res, i, width)
        core = _regions(res, truth, zone)["bridge_core"]
        if name == "reference":
            scan2, shifts = lg.apply(views[0][0], geo)
            ref = ms.analyze(scan2, mode="frames", healing=HEALING_TRUE, shifts=shifts)
            np.savez_compressed(ref_path, w=res["w"].astype(np.float32), w_true=ref["w"].astype(np.float32), U=res["grid"]["U"].astype(np.float32))
        elif ref_path.exists():
            ref = np.load(ref_path)
            if ref["w"].shape == res["w"].shape and np.allclose(ref["U"], res["grid"]["U"], atol=1e-9):
                for key, tag in (("w", "w_rel"), ("w_true", "w_rel_true")):
                    dw = np.where(core, res["w"] - ref[key], 0.0)
                    out[tag] = (float(np.nansum(dw**2)), float(np.nansum(np.where(core, ref[key], 0.0) ** 2)))
    return out


# ---------------------------------------------------------------- 汇总
def pooled(rows, mode, region, key="err"):
    sq = sum(r[mode][key][region][0] for r in rows if mode in r and key in r[mode])
    n = sum(r[mode][key][region][1] for r in rows if mode in r and key in r[mode])
    return float(np.sqrt(sq / n)) if n else None


def paired(rows, base, region="bridge_core", mode="T"):
    """方均根误差的配对差（这种条件减 base），和对样本做自助法的 5%–95%。只用两边都算出来的样本。单位 K。"""
    a = {r["i"]: r[mode]["err"][region] for r in rows if mode in r}
    b = {r["i"]: r[mode]["err"][region] for r in base if mode in r}
    ids = sorted(set(a) & set(b))
    if len(ids) < 3:
        return None
    A, B = np.array([a[k] for k in ids], float), np.array([b[k] for k in ids], float)
    rmse = lambda v: np.sqrt(v[:, 0].sum() / max(v[:, 1].sum(), 1.0))
    rng = np.random.default_rng(BOOT_SEED)
    pick = rng.integers(0, len(ids), (BOOT_N, len(ids)))
    boot = np.array([rmse(A[p]) - rmse(B[p]) for p in pick])
    return {"diff_mK": r4(1e3 * (rmse(A) - rmse(B))), "lo_mK": r4(1e3 * np.percentile(boot, 5)), "hi_mK": r4(1e3 * np.percentile(boot, 95)), "n": len(ids)}


def summarise(rows, base=None, base_name=None, a0=None):
    """一种条件、一种宽度的汇总。base：配对差相对它算的那种条件的各样本结果（名字 base_name）；a0：A 格的（基准不是 A0 时另给一个相对 A0 的差）。"""
    ok = [r for r in rows if "failed" not in r]
    out = {"n": len(rows), "failed": len(rows) - len(ok), "failures": sorted({r["failed"][:80] for r in rows if "failed" in r}),
           "alignment_refused": int(sum(r.get("failed", "").startswith("alignment refused") for r in rows)),
           "seconds_per_sample": r4(float(np.median([r["seconds"] for r in rows])))}
    if any("delay_px" in r for r in ok):
        out["delay_px_median"] = r4(float(np.median([r["delay_px"] for r in ok if "delay_px" in r])))
    if any("scale_error" in r for r in ok):
        out["scale_error_median"] = r4(float(np.median([np.abs(r["scale_error"]).max() for r in ok if "scale_error" in r])))
        out["shift_error_px_median"] = r4(float(np.median([r["shift_error_px"] for r in ok if "shift_error_px" in r])))
        out["alignment_flagged"] = int(sum(r.get("alignment_flags", 0) > 0 for r in rows))
    for mode in ("T", "F"):
        have = [r for r in ok if mode in r]
        if not have:
            continue
        m = {"n": len(have), "cutoff_nm_median": r4(float(np.median([r[mode]["cutoff_nm"] for r in have]))),
             "healing_um_median": r4(float(np.median([r[mode]["healing_um"] for r in have]))),
             "healing_estimated_share": r4(float(np.mean([r[mode]["healing_from"].startswith("estimated") for r in have]))),
             "row_fraction_median": r4(float(np.median([r[mode]["row_fraction"] if r[mode]["row_fraction"] is not None else np.nan for r in have]))),
             "whitened_share": r4(float(np.mean([r[mode]["whitened"] for r in have]))),
             "misfit_median": r4(float(np.median([r[mode]["misfit"] for r in have]))),
             "flagged_share": r4(float(np.mean([any(k != "stability" for k in r[mode]["flags"]) for r in have]))),
             "flag_kinds": {k: int(sum(k in r[mode]["flags"] for r in have)) for k in sorted({k for r in have for k in r[mode]["flags"]})}}
        lag = [r[mode]["lag1"] for r in have if r[mode].get("lag1") is not None]
        if lag:
            m["lag1_median"] = r4(float(np.median(lag)))
        if mode == "T":
            m["rmse_mK"] = {k: (None if pooled(have, "T", k) is None else r4(1e3 * pooled(have, "T", k))) for k in REG}
            m["truth_spread_mK"] = {k: (None if pooled(have, "T", k + "|spread") is None else r4(1e3 * pooled(have, "T", k + "|spread"))) for k in REG}
            if any("err_plain" in r["T"] for r in have):
                m["rmse_plain_mK"] = {k: r4(1e3 * pooled(have, "T", k, "err_plain")) for k in REG if pooled(have, "T", k, "err_plain") is not None}
            if base is not None:
                m["base"] = base_name
                m["paired_vs_base"] = {k: paired(have, base, k) for k in REG}
                if a0 is not None and base_name != "A0":
                    m["paired_vs_A0"] = {"bridge_core": paired(have, a0, "bridge_core")}
        else:
            tot = lambda k, f: sum(r["F"]["err"][k][f] for r in have)
            m["clear_share"] = {k: r4(tot(k, "clear") / max(tot(k, "cells"), 1)) for k in REG}
            m["interval_covers_truth"] = {k: (r4(tot(k, "inside") / tot(k, "clear")) if tot(k, "clear") else None) for k in REG}
            m["peak_frame_rmse_mK"] = {k: (r4(1e3 * np.sqrt(tot(k, "peak_sq") / tot(k, "clear"))) if tot(k, "clear") else None) for k in REG}
            m["nearest_frame_floor_mK"] = {k: (r4(1e3 * np.sqrt(tot(k, "floor_sq") / tot(k, "clear"))) if tot(k, "clear") else None) for k in REG}
        out[mode] = m
    for key, tag in (("w_rel", "w_relative_difference"), ("w_rel_true", "w_relative_difference_true_healing_reference")):
        rel = [r[key] for r in ok if key in r]
        if rel:
            out[tag] = r4(float(np.sqrt(sum(a for a, _ in rel) / max(sum(b for _, b in rel), 1e-300))))
    return out


def read_json(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write_results(key, value):
    out = read_json(RESULTS, {"note": "由 scripts/run_m14.py 生成。合成数据（SYNTHETIC）；信号链和各种条件的取值是 ASSUMED（docs/assumptions.md 第 12 节）。"})
    out[key] = value
    OUT_REP.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def _slug(name):
    return "".join(ch if ch.isalnum() else "_" for ch in name)


def run_conditions(group, conds, log=print):
    """跑一组条件 × 三种宽度。返回 {宽度: {条件: 各样本的结果}}。参照先跑（别的条件要用它存下的灵敏度图）。"""
    CACHE.mkdir(parents=True, exist_ok=True)
    n = SETS[group][1]
    for w in WIDTHS:
        dataset(group, w)
    rows, t0 = {w: {} for w in WIDTHS}, time.time()
    if not RESUME:                                                      # 不接着上次跑时，上次留下的参照图不用（参照这次失败的话就没有可比的）
        for f in CACHE.glob(f"ref_{group}_*.npz"):
            f.unlink()
    with Pool(4, initializer=_init, initargs=(group,), maxtasksperchild=12) as pool:
        for name, (gen, ana) in conds.items():
            for w in WIDTHS:
                path = CACHE / f"{group}_w{w:g}_{_slug(name)}.pkl"
                if RESUME and path.exists():
                    rows[w][name] = pickle.loads(path.read_bytes())
                else:
                    rows[w][name] = pool.map(_job, [(i, w, name, gen, ana) for i in range(n)], chunksize=1)
                    path.write_bytes(pickle.dumps(rows[w][name]))
            s = {w: summarise(rows[w][name]) for w in WIDTHS}
            log(f"{name}：窄桥内部 T " + " / ".join(str((s[w].get("T") or {}).get("rmse_mK", {}).get("bridge_core")) for w in WIDTHS)
                + " mK；失败 " + " / ".join(str(s[w]["failed"]) for w in WIDTHS) + f"（累计 {time.time() - t0:.0f} s）")
    return rows


def summary_table(rows):
    out = {}
    for w in WIDTHS:
        names = rows[w]
        out[f"{w:g}"] = {name: summarise(r, base=names.get(base_of(name, names)), base_name=base_of(name, names), a0=names.get("A0")) for name, r in names.items()}
    return out


# ---------------------------------------------------------------- 处理的验收（12.3）
HANDLING_TAUS = (0.15, 0.5, TAU_A, 1.5)


def _handling_job(job):
    i, width = job
    d, cfg = _W["data"][width], _W["cfg"]
    sample = {"stack": d["stack"][i], "tc": d["tc"][i]}
    theta0 = float(np.random.default_rng(PHASE_SEED0 + i).uniform(-60.0, 60.0))
    base = dict(pixel=20e-9, window=(4e-6, 6e-6), scale=(1.5, 1.5), angle=90.0, frames=tuple(range(len(T7))), snr=30.0, seed=SETS["handling"][2] + i, **LEVELS["G0"])
    out = {"i": i, "theta0": theta0}
    for tag, spread in (("common", 0.0), ("spread", 10.0)):
        sim = labsim.lab_scan(sample, cfg, chain=dict(tau=TAU_A, baseline=1.0, phase=theta0, phase_spread=spread), **base)
        scan, Y, Yb = load(sim)
        scan_i, info = ls.apply_phase(scan, Y, Yb)
        out[tag] = {"error_deg": info["common_deg"] - theta0, "flagged": bool(info["flags"]), "spread_deg": info["spread_deg"],
                    "quadrature_excess": info["quadrature_excess"], "frames_used": int(np.sum(info["frames_used"])),
                    "per_frame_error_deg": (np.array(info["per_frame_deg"]) - np.array(sim["truth"]["chain"]["phase_deg"]))[np.array(info["frames_used"])].tolist()}
        if tag == "common":                                              # 转完相位以后再估延迟（真实数据的顺序）
            dl = ls.retrace_delay(scan_i.stack, scan_i.retrace)
            out["delay_after_phase"] = {"estimate": dl["delay_px"], "true": sim["truth"]["chain"]["delay_px"]}
    out["delay"] = {}
    for tau in HANDLING_TAUS:
        sim = labsim.lab_scan(sample, cfg, chain=dict(tau=tau, baseline=1.0), **base)
        scan, _, _ = load(sim)
        dl = ls.retrace_delay(scan.stack, scan.retrace)
        out["delay"][f"{tau:.3g}"] = {"estimate": dl["delay_px"], "true": sim["truth"]["chain"]["delay_px"], "at_edge": dl["at_edge"]}
    tau2 = labsim.tau_for_lag1(0.5, order=2)
    sim = labsim.lab_scan(sample, cfg, chain=dict(tau=tau2, order=2, baseline=1.0), **base)
    scan, _, _ = load(sim)
    dl = ls.retrace_delay(scan.stack, scan.retrace)
    out["delay_order2"] = {"estimate": dl["delay_px"], "true": sim["truth"]["chain"]["delay_px"]}
    return out


def stage_handling(log=print):
    n = SETS["handling"][1]
    for w in WIDTHS:
        dataset("handling", w)
    CACHE.mkdir(parents=True, exist_ok=True)
    res, t0 = {}, time.time()
    with Pool(4, initializer=_init, initargs=("handling",)) as pool:
        for w in WIDTHS:
            path = CACHE / f"handling_w{w:g}.pkl"
            rows = pickle.loads(path.read_bytes()) if RESUME and path.exists() else pool.map(_handling_job, [(i, w) for i in range(n)], chunksize=1)
            path.write_bytes(pickle.dumps(rows))
            rel = lambda key: [abs(r["delay"][key]["estimate"] / r["delay"][key]["true"] - 1) for r in rows]
            res[f"{w:g}"] = {
                "n": n, "phase_error_median_deg": r4(float(np.median([abs(r["common"]["error_deg"]) for r in rows]))),
                "phase_error_max_deg": r4(float(np.max([abs(r["common"]["error_deg"]) for r in rows]))),
                "phase_flips": int(sum(abs(r["common"]["error_deg"]) > 90 for r in rows)) + int(sum(abs(r["spread"]["error_deg"]) > 90 for r in rows)),
                "phase_false_alarm_share": r4(float(np.mean([r["common"]["flagged"] for r in rows]))),
                "phase_spread_flagged_share": r4(float(np.mean([r["spread"]["flagged"] for r in rows]))),
                "phase_error_with_spread_median_deg": r4(float(np.median([abs(r["spread"]["error_deg"]) for r in rows]))),
                "per_frame_phase_error_rms_deg": r4(float(np.sqrt(np.mean(np.concatenate([r["spread"]["per_frame_error_deg"] for r in rows]) ** 2)))),
                "frames_used_median": float(np.median([r["common"]["frames_used"] for r in rows])),
                "quadrature_excess_median": {k: r4(float(np.median([r[k]["quadrature_excess"] for r in rows]))) for k in ("common", "spread")},
                "delay_relative_error_median": {f"{t:.3g}": r4(float(np.median(rel(f"{t:.3g}")))) for t in HANDLING_TAUS},
                "delay_true_px": {f"{t:.3g}": r4(rows[0]["delay"][f"{t:.3g}"]["true"]) for t in HANDLING_TAUS},
                "delay_after_phase_relative_error_median": r4(float(np.median([abs(r["delay_after_phase"]["estimate"] / r["delay_after_phase"]["true"] - 1) for r in rows]))),
                "delay_order2": {"true_px": r4(rows[0]["delay_order2"]["true"]),
                                 "relative_error_median": r4(float(np.median([abs(r["delay_order2"]["estimate"] / r["delay_order2"]["true"] - 1) for r in rows])))}}
            log(f"宽度 {w:g} K：{res[f'{w:g}']}（累计 {time.time() - t0:.0f} s）")
    key_a = f"{TAU_A:.3g}"
    acc = {"phase_error": {k: bool(v["phase_error_median_deg"] <= 3.0) for k, v in res.items()},
           "phase_spread_flagged": {k: bool(v["phase_spread_flagged_share"] >= 0.9) for k, v in res.items()},
           "delay": {k: bool(v["delay_relative_error_median"][key_a] <= 0.2 and v["delay_relative_error_median"]["1.5"] <= 0.2) for k, v in res.items()}}
    acc["all_passed"] = bool(all(all(v.values()) for v in acc.values()))
    write_results("handling", {"settings": {"n": n, "seeds": [SETS["handling"][0], SETS["handling"][0] + n - 1], "scan_seed0": SETS["handling"][2], "phase_seed0": PHASE_SEED0,
                                            "snr": 30.0, "tau_A": r4(TAU_A), "phase_limit_deg": ls.PHASE_LIMIT_DEG}, "widths": res, "acceptance": acc})
    log(f"验收：{acc}")


# ---------------------------------------------------------------- 报告集的对齐（G1、G2）
def _align_job(job):
    i, level = job
    sim = simulate(i, WIDTHS[1], dict(level=level))
    scan, _, _ = load(sim)
    t0 = time.time()
    geo = geometry(i, sim, bin_scan(scan, GEN0["bin"]), level, GEN0["bin"])
    return {"i": i, "level": level, "usable": bool(geo.get("usable", True)), "flags": len(geo.get("flags", [])), "seconds": time.time() - t0}


def stage_align(log=print):
    CACHE.mkdir(parents=True, exist_ok=True)
    n = SETS["report"][1]
    for w in WIDTHS:
        dataset("report", w)
    if not RESUME:                                                      # 不接着上次跑时重新对齐（geometry 见到缓存就直接读）
        for f in CACHE.glob("align_report_*.pkl"):
            f.unlink()
    b = GEN0["bin"]
    cached = lambda level, i: CACHE / f"align_report_{level}_b{b}_{i:03d}.pkl"
    if RESUME and all(cached(level, i).exists() for level in ("G1", "G2") for i in range(n)):
        rows = None                                                     # 对齐的结果都在缓存里：只重新汇总
    else:
        with Pool(4, initializer=_init, initargs=("report",)) as pool:
            rows = pool.map(_align_job, [(i, level) for level in ("G1", "G2") for i in range(n)], chunksize=1)
    out = {"settings": {"n": n, "width_K": WIDTHS[1], "bin": b, "what": "报告集；对齐只用形貌，与信号无关。误差的算法照 M13：比例 |估计 / 真值 − 1|；位移取两个方向里大的一个，不算第一幅。位移的单位是合并以后的像素（2 × 2 合并；M13 用的是名义像素，要乘 2 才能比）"}}
    for level in ("G1", "G2"):
        geos = [pickle.loads(cached(level, i).read_bytes()) for i in range(n)]
        ok = [g for g in geos if g.get("usable", True)]
        scale = np.array([np.abs(np.array(g["scale"]) / np.array(g["truth"]["scale"]) - 1) for g in ok])
        shift = np.concatenate([np.abs(np.array(g["shifts_px"]) - np.array(g["truth"]["shifts_px"])).max(axis=1)[1:] for g in ok]) if ok else np.array([])
        out[level] = {"n": n, "usable": len(ok), "flagged": int(sum(len(g.get("flags", [])) > 0 for g in geos)),
                      "scale_error_median": [r4(float(v)) for v in np.median(scale, axis=0)] if ok else None,
                      "scale_error_p90": [r4(float(v)) for v in np.percentile(scale, 90, axis=0)] if ok else None,
                      "shift_error_px_median": r4(float(np.median(shift))) if len(shift) else None,
                      "shift_error_px_p90": r4(float(np.percentile(shift, 90))) if len(shift) else None,
                      "shift_error_px_max": r4(float(shift.max())) if len(shift) else None}
        if rows is not None:
            out[level]["seconds_per_scan"] = r4(float(np.median([r["seconds"] for r in rows if r["level"] == level])))
        log(f"{level}：{out[level]}")
    write_results("align", out)


# ---------------------------------------------------------------- 选择集、报告集
def passes(table, name, base_hi=1.0):
    """采用条件里 A 格的那一半：三种宽度里至少一种的上端 < 0，其余的上端 ≤ +1 mK。"""
    his = [((table[f"{w:g}"].get(name) or {}).get("T") or {}).get("paired_vs_base", {}).get("bridge_core") for w in WIDTHS]
    if any(h is None for h in his):
        return False
    return bool(any(h["hi_mK"] < 0 for h in his) and all(h["hi_mK"] <= base_hi for h in his))


def stage_select(log=print):
    rows = run_conditions("select", conditions("select"), log)
    table = summary_table(rows)
    # 第 3 处的界限：A 格和"逐行偏移 0.5σ"两格、三种宽度合起来，窄桥内部 T 的方均根误差最小的那个
    score = {}
    for v in (0.1, 0.2, 0.3):
        sq = n = 0.0
        for w in WIDTHS:
            for name in (f"C3 {v:g}", f"line offset 0.5, C3 {v:g}"):
                for r in rows[w][name]:
                    if "T" in r:
                        sq, n = sq + r["T"]["err"]["bridge_core"][0], n + r["T"]["err"]["bridge_core"][1]
        score[f"{v:g}"] = r4(1e3 * float(np.sqrt(sq / max(n, 1))))
    best = [k for k, v in score.items() if v == min(score.values())]
    wmin = float(max(best, key=float))                                  # 并列时取最大的界限，并记下是并列（12.7）
    # 第 4 处做不做：输入正确时（A 格、时间常数 1.5、逐行偏移 0.5σ）误报超过 10%，或者某一种给错的输入漏报超过一半
    alarm, correct = {}, ("A0", "tau 1.5", "line offset 0.5")
    for w in WIDTHS:
        t = table[f"{w:g}"]
        alarm[f"{w:g}"] = {name: (t[name].get("F") or {}).get("flagged_share") for name in t if name in correct or name.startswith("wrong") or name == "A0, true healing"}
    fa = [a[k] for a in alarm.values() for k in correct if a.get(k) is not None]
    det = [v for a in alarm.values() for k, v in a.items() if k.startswith("wrong") and v is not None]
    false_alarm, worst_miss = (max(fa) if fa else None), (min(det) if det else None)
    passed = {name: passes(table, name) for name in ("C2", "forward + shift", "pair", f"C3 {wmin:g}")}
    combine = ["C2", "C3"] if passed["C2"] and passed[f"C3 {wmin:g}"] else []
    choice = {"whiten_min_row_fraction": wmin, "whiten_min_row_fraction_scores_mK": score, "whiten_min_row_fraction_tie": len(best) > 1,
              "passes_on_selection_set": passed, "combine": combine,
              "fixed_alarms": alarm, "change_4_needed": bool((false_alarm is not None and false_alarm > 0.10) or (worst_miss is not None and worst_miss < 0.5)),
              "change_4_reason": {"false_alarm_share_max": false_alarm, "detection_share_min": worst_miss,
                                  "not_evaluated": sorted({k for a in alarm.values() for k, v in a.items() if v is None})}}
    OUT_REP.mkdir(parents=True, exist_ok=True)
    SELECTION.write_text(json.dumps(choice, ensure_ascii=False, indent=1), encoding="utf-8")
    write_results("select", {"settings": {"n": SETS["select"][1], "seeds": [SETS["select"][0], SETS["select"][0] + SETS["select"][1] - 1], "scan_seed0": SETS["select"][2]},
                             "choice": choice, "conditions": table})
    log(f"选择集定下来的：{choice}")


def stage_report(log=print):
    if not SELECTION.exists():
        raise SystemExit("先跑 select：报告集要用选择集定下来的界限")
    choice = json.loads(SELECTION.read_text(encoding="utf-8"))
    t0 = time.time()
    rows = run_conditions("report", conditions("report", choice), log)
    table = summary_table(rows)
    adopt = {name: passes(table, name) for name in ("C2", "C3", "C2+C3", "forward + shift", "pair") if name in table["0.3"]}
    out = read_json(RESULTS, {}).get("report", {})
    seconds = r4(time.time() - t0) if not RESUME else out.get("settings", {}).get("seconds", r4(time.time() - t0))
    write_results("report", {"settings": {"n": SETS["report"][1], "seeds": [SETS["report"][0], SETS["report"][0] + SETS["report"][1] - 1], "scan_seed0": SETS["report"][2],
                                          "tau_A": r4(TAU_A), "gen": {k: v for k, v in GEN0.items()}, "temperatures_K": T7, "widths_K": WIDTHS,
                                          "bootstrap": {"seed": BOOT_SEED, "n": BOOT_N}, "choice": choice, "seconds": seconds},
                             "conditions": table, "passes_in_cell_A": adopt})
    log(f"A 格里过了采用条件前一半的：{adopt}")


# ---------------------------------------------------------------- M8 的演示数据上再比一次
def _m8_job(job):
    i, sample, settings = job
    import run_m8 as m8                                                  # noqa: PLC0415  （它在导入时读命令行；这里只用它的函数）
    if "cfg" not in m8._W:
        m8._init()
    truth = m8._W["bench"].truth(_W["m8data"], i)
    out = {"i": i}
    for tag, s in (("as is", None), ("changed", settings)):
        res, info = m8._analyse(sample, truth, 30.0, 800_000 + i, {}, **({"settings": s} if s else {}))
        out[tag] = m8._errors(res, info, truth["tc"], truth["zone"])
    return out


def _m8_init():
    _W["m8data"] = m6.generate("m7_confirm", 600_000 + np.arange(100))


def stage_m8check(log=print):
    choice = json.loads(SELECTION.read_text(encoding="utf-8"))
    rep = read_json(RESULTS, {}).get("report", {})
    cand = {"C2": {"fast_correlation": "estimate"}, "C3": {"whiten_min_row_fraction": choice["whiten_min_row_fraction"]}}
    cand["C2+C3"] = {**cand["C2"], **cand["C3"]}
    todo = {k: v for k, v in cand.items() if rep.get("passes_in_cell_A", {}).get(k)}
    if "--all" in sys.argv:
        todo = cand
    n = 4 if QUICK else 40
    d = m6.generate("m7_confirm", 600_000 + np.arange(100))
    out = {}
    with Pool(4, initializer=_m8_init) as pool:
        for name, settings in todo.items():
            rows = pool.map(_m8_job, [(i, {"stack": d["stack"][i], "tc": d["tc"][i]}, settings) for i in range(n)], chunksize=1)
            A = [{"i": r["i"], "T": {"err": r["changed"]}} for r in rows]
            B = [{"i": r["i"], "T": {"err": r["as is"]}} for r in rows]
            out[name] = {"n": n, "rmse_as_is_mK": r4(1e3 * pooled(B, "T", "bridge_core")), "rmse_changed_mK": r4(1e3 * pooled(A, "T", "bridge_core")),
                         "paired": paired(A, B), "passes": bool((paired(A, B) or {"hi_mK": 9e9})["hi_mK"] <= 1.0)}
            log(f"{name}：{out[name]}")
    write_results("m8check", {"what": "M8 的演示数据（确认集前 40 个样本，信噪比 30，默认的 demo 设置；快轴沿窄桥），改了的减原样的，窄桥内部", "candidates": out,
                              "not_run": sorted(set(cand) - set(todo))})


# ---------------------------------------------------------------- 第 4 处：报警的界限按估出的噪声现算
ALARM_CASES = ("A0", "tau 1.5", "line offset 0.5", "band 15%", "wrong: mask shifted 50 nm", "wrong: mask rotated 3 deg", "wrong: bridge width 0.3 um",
               "wrong: scale +3%", "wrong: scale +10%", "wrong: healing 0.5 um", "wrong: healing 1.5 um")
NULL_KIND = {"misfit_over_signal": "misfit", "centroid_offset_over_width": "centroid", "centroid_tilt_deg": "tilt", "quiet_excess": "substrate"}


def _alarm_job(job):
    i, width, name, gen, ana = job
    g, a = {**GEN0, **gen}, {**ANA0, **ana, "modes": ("F",), "keep": True}
    row = {"i": i}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sim = simulate(i, width, g)
            scan, _, _ = load(sim)
            sc_h, extra, _ = ls.combine(scan, how="average", binning=g["bin"])
            scan_b = bin_scan(sc_h, g["bin"])
            geo = geometry(i, sim, scan_b, "G0", g["bin"])
            scan2, shifts = lg.apply(scan_b, {**geo, "scale": [s * a["scale"] for s in geo["scale"]]})
            dev = dict(scan2.device)
            if a["shift_m"]:
                dev["centre"] = [dev["centre"][0] + a["shift_m"], dev["centre"][1]]
            if a["rotate"]:
                dev["angle"] = dev["angle"] + a["rotate"]
            if a["width"]:
                dev["design"] = {**dev["design"], "bridge_width": a["width"]}
            res = _analyse(dataclasses.replace(scan2, device=dev), shifts + extra / g["bin"], "auto", a, None)
            lim = ls.null_limits(res, n=20, seed=i)
            fixed = [k for k in _kinds(res["flags"]) if k in NULL_KIND.values()]
            null = sorted(NULL_KIND[k] for k in lim["flags"])
            row.update(fixed=fixed, null=null, both=sorted(set(fixed) & set(null)), healing="healing" in _kinds(res["flags"]),
                       observed=lim["observed"], limits=lim["limits"], noise_model=lim["noise_model"])
    except Exception as exc:                                             # noqa: BLE001
        row["failed"] = f"{type(exc).__name__}: {exc}"[:300]
    gc.collect()
    return row


def stage_alarms(log=print):
    choice = read_json(SELECTION, {})
    if not choice.get("change_4_needed") and "--force" not in sys.argv:
        raise SystemExit("选择集上固定的界限没有触发“要做第 4 处”的条件（12.4）；要照样跑就加 --force")
    conds = conditions("report", choice)
    CACHE.mkdir(parents=True, exist_ok=True)
    n, out, t0 = SETS["report"][1], {}, time.time()
    with Pool(4, initializer=_init, initargs=("report",), maxtasksperchild=12) as pool:
        for name in ALARM_CASES:
            for w in WIDTHS:
                path = CACHE / f"alarms_w{w:g}_{_slug(name)}.pkl"
                if RESUME and path.exists():
                    rows = pickle.loads(path.read_bytes())
                else:
                    rows = pool.map(_alarm_job, [(i, w, name, *conds[name]) for i in range(n)], chunksize=1)
                    path.write_bytes(pickle.dumps(rows))
                ok = [r for r in rows if "failed" not in r]
                share = lambda key: r4(float(np.mean([bool(r[key]) for r in ok]))) if ok else None
                kinds = lambda key: {k: int(sum(k in r[key] for r in ok)) for k in sorted({k for r in ok for k in r[key]})}
                out.setdefault(name, {})[f"{w:g}"] = {"n": len(ok), "failed": len(rows) - len(ok), "fixed_flagged": share("fixed"), "null_flagged": share("null"),
                                                        "both_flagged": share("both"), "fixed_kinds": kinds("fixed"), "null_kinds": kinds("null"),
                                                        "both_kinds": kinds("both"), "healing_flagged": share("healing"),
                                                        "lag1_median": r4(float(np.median([r["noise_model"]["lag1"] or 0.0 for r in ok]))) if ok else None,
                                                        # 各量的中位数：量到的值、现算的界限的下端和上端（只作说明用）
                                                        "medians": {k: [r4(float(np.median([r["observed"][k] for r in ok if k in r["observed"]]))),
                                                                        r4(float(np.median([r["limits"][k][0] for r in ok if k in r["limits"]]))),
                                                                        r4(float(np.median([r["limits"][k][1] for r in ok if k in r["limits"]])))]
                                                                    for k in NULL_KIND if any(k in r["observed"] for r in ok)}}
            log(f"{name}：固定的 / 现算的 / 两者都超 报警的比例 " + "；".join(
                f"{out[name][f'{w:g}']['fixed_flagged']} / {out[name][f'{w:g}']['null_flagged']} / {out[name][f'{w:g}']['both_flagged']}" for w in WIDTHS)
                + f"（累计 {time.time() - t0:.0f} s）")
    correct = ("A0", "tau 1.5", "line offset 0.5")
    wrong = [c for c in ALARM_CASES if c.startswith("wrong")]
    acc = {}
    for variant in ("null", "both"):                                    # null：12.4 原来写的；both：12.7 补的“只放宽、不收紧”
        key = variant + "_flagged"
        fa = {c: bool(all(v[key] is not None and v[key] <= 0.10 for v in out[c].values())) for c in correct}
        miss = {c: bool(all(v[key] is not None and v[key] >= v["fixed_flagged"] for v in out[c].values())) for c in wrong}
        acc[variant] = {"false_alarms_at_most_10pct": fa, "misses_not_worse_than_fixed": miss, "passes": bool(all(fa.values()) and all(miss.values()))}
    acc["fixed"] = {"false_alarms_at_most_10pct": {c: bool(all(v["fixed_flagged"] is not None and v["fixed_flagged"] <= 0.10 for v in out[c].values())) for c in correct}}
    write_results("alarms", {"what": "报告集，G0，F 读法；四个诊断量（没解释掉的信号、横向重心、倾斜、衬底上的起伏）的界限：fixed 是固定的（M8）；null 是按估出的噪声模型"
                                     "现算的（20 份，平均 ± 4 个标准差）；both 是两个界限都超出才报（只放宽、不收紧）。热化长度的报警不在现算之列，另列。"
                                     "band 15% 是模型里没有的信号，报不报都列出来，不算在采用条件里",
                             "cases": out, "acceptance": acc})
    log(f"第 4 处：{acc}")


# ---------------------------------------------------------------- 表格
def _fmt(v, nd=1):
    return "—" if v is None else f"{v:.{nd}f}"


def stage_tables():
    res = read_json(RESULTS, {})
    P = print
    P("# M14 的表格（由 `python scripts/run_m14.py tables` 生成；合成数据，SYNTHETIC）\n")
    if "handling" in res:
        h = res["handling"]
        P(f"## 表 1 相位和延迟的估计（{h['settings']['n']} 个样本，信噪比 30，G0）\n")
        P("| 宽度 (K) | 共用相位角的误差：中位数 / 最大 (°) | 相位相同时误报 | 逐幅偏离 10° 时报出 | 逐幅角度的误差（方均根，°） | 延迟的相对误差的中位数：τ = "
          + " / ".join(h["widths"]["0.3"]["delay_relative_error_median"]) + " | 二阶低通时 |")
        P("| --- | --- | --- | --- | --- | --- | --- |")
        for w, v in h["widths"].items():
            P(f"| {w} | {v['phase_error_median_deg']:.2f} / {v['phase_error_max_deg']:.2f} | {100 * v['phase_false_alarm_share']:.0f}% | {100 * v['phase_spread_flagged_share']:.0f}% | "
              f"{v['per_frame_phase_error_rms_deg']:.2f} | " + " / ".join(f"{100 * x:.1f}%" for x in v["delay_relative_error_median"].values())
              + f" | {100 * v['delay_order2']['relative_error_median']:.1f}% |")
        P(f"\n验收：{h['acceptance']}\n")
    if "align" in res:
        g = res["align"]
        P(f"## 对齐（报告集，{g['settings']['n']} 个样本；只用形貌；G1 各幅图漂移，G2 再加一幅图之内的变形）\n")
        P("| 档 | 认得出器件 | 有报警 | 比例的误差：中位数（sx / sy） | 90% 分位 | 位移的误差（合并后的像素）：中位数 / 90% 分位 / 最大 |")
        P("| --- | --- | --- | --- | --- | --- |")
        for level in ("G1", "G2"):
            v = g[level]
            P(f"| {level} | {v['usable']} / {v['n']} | {v['flagged']} | " + " / ".join(f"{100 * x:.2f}%" for x in v["scale_error_median"]) + " | "
              + " / ".join(f"{100 * x:.2f}%" for x in v["scale_error_p90"]) + f" | {v['shift_error_px_median']:.3f} / {v['shift_error_px_p90']:.3f} / {v['shift_error_px_max']:.3f} |")
        P("")
    for key, title in (("report", "报告集"), ("select", "选择集")):
        if key not in res:
            continue
        t = res[key]["conditions"]
        P(f"## {title}（{res[key]['settings']['n']} 个样本）\n")
        a0 = {w: (t[f"{w:g}"].get("A0") or {}).get("T", {}).get("truth_spread_mK") for w in WIDTHS}
        P("### T 读法（强制出 Tc 图）：方均根误差 (mK)，窄桥内部 / 两端 / 展宽段；括号里是窄桥内部的配对差和 90% 区间"
          "（名字是“某条件, 某处改动”的相对那个条件，别的相对 A0）\n")
        P("对照：真的 Tc 在各区域里本身的起伏（相对每个样本、每个区域的平均，mK）：" + "；".join(
            f"宽度 {w:g} K " + " / ".join(_fmt(a0[w][k]) for k in REG) for w in WIDTHS if a0[w]) + "\n")
        P("| 条件 | " + " | ".join(f"宽度 {w:g} K" for w in WIDTHS) + " |")
        P("| --- | --- | --- | --- |")
        for name in t["0.3"]:
            cells = []
            for w in WIDTHS:
                m = (t[f"{w:g}"].get(name) or {}).get("T")
                if not m:
                    cells.append("—")
                    continue
                c = " / ".join(_fmt(m["rmse_mK"][k]) for k in REG)
                pd = (m.get("paired_vs_base") or {}).get("bridge_core")
                cells.append(c + (f"（{pd['diff_mK']:+.1f}，{pd['lo_mK']:+.1f} 到 {pd['hi_mK']:+.1f}）" if pd else ""))
            P(f"| {name} | " + " | ".join(cells) + " |")
        P("\n### F 读法（逐幅反卷积）：窄桥内部——有区间的格点 / 区间盖住真值 / 最大那幅的温度的误差 (mK)（下限）/ 灵敏度图与参照的相对差"
          "（括号里：参照改用真的热化长度）\n")
        P("| 条件 | " + " | ".join(f"宽度 {w:g} K" for w in WIDTHS) + " |")
        P("| --- | --- | --- | --- |")
        for name in t["0.3"]:
            cells = []
            for w in WIDTHS:
                s = t[f"{w:g}"].get(name) or {}
                m = s.get("F")
                if not m:
                    cells.append("—")
                    continue
                k = "bridge_core"
                cov = m["interval_covers_truth"][k]
                cells.append(f"{100 * m['clear_share'][k]:.0f}% / {'—' if cov is None else f'{100 * cov:.0f}%'} / {_fmt(m['peak_frame_rmse_mK'][k], 0)}（{_fmt(m['nearest_frame_floor_mK'][k], 0)}）/ "
                             + _fmt(s.get("w_relative_difference"), 2) + f"（{_fmt(s.get('w_relative_difference_true_healing_reference'), 2)}）")
            P(f"| {name} | " + " | ".join(cells) + " |")
        P("\n### 用的截止长度（nm，T）/ 热化长度（μm，T；括号里是从信号估出来的样本比例）/ 估出的逐行偏移 / 报警的样本比例（F；不算“达不到容差”）和种类\n")
        P("| 条件 | " + " | ".join(f"宽度 {w:g} K" for w in WIDTHS) + " |")
        P("| --- | --- | --- | --- |")
        for name in t["0.3"]:
            cells = []
            for w in WIDTHS:
                s = t[f"{w:g}"].get(name) or {}
                m, f = s.get("T"), s.get("F")
                if not (m or f):
                    cells.append(f"失败 {s.get('failed')}/{s.get('n')}")
                    continue
                a = m or f
                cells.append((f"{a['cutoff_nm_median']:.0f}" if m else "—") + f" / {a['healing_um_median']:.2f}（{100 * a['healing_estimated_share']:.0f}%）/ {_fmt(a['row_fraction_median'], 2)} / "
                             + (f"{100 * f['flagged_share']:.0f}% {f['flag_kinds']}" if f else "—")
                             + (f"；失败 {s['failed']}（其中对齐认不出器件 {s.get('alignment_refused', 0)}）" if s.get("failed") else ""))
            P(f"| {name} | " + " | ".join(cells) + " |")
        P("")
        if key == "select":
            P(f"选择集定下来的：{res[key]['choice']}\n")
        else:
            P(f"A 格里过了采用条件前一半的：{res[key]['passes_in_cell_A']}\n")
    if "m8check" in res:
        P(f"## M8 的演示数据上再比一次\n\n{res['m8check']}\n")
    if "alarms" in res:
        al = res["alarms"]
        P("## 报警的界限按估出的噪声现算（第 4 处）\n")
        P(al["what"] + "\n")
        P("报警的样本比例：固定的 / 现算的 / 两者都超（括号里：现算的界限下报出的种类）\n")
        P("| 情形 | " + " | ".join(f"宽度 {w:g} K" for w in WIDTHS) + " |")
        P("| --- | --- | --- | --- |")
        for name, by in al["cases"].items():
            P(f"| {name} | " + " | ".join(
                "—" if by[f"{w:g}"]["fixed_flagged"] is None else
                f"{100 * by[f'{w:g}']['fixed_flagged']:.0f}% / {100 * by[f'{w:g}']['null_flagged']:.0f}% / {100 * by[f'{w:g}']['both_flagged']:.0f}%（{by[f'{w:g}']['null_kinds']}）"
                for w in WIDTHS) + " |")
        P(f"\n验收：{al['acceptance']}\n")


def stage_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = read_json(RESULTS, {})
    t = res["report"]["conditions"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    x = np.arange(len(WIDTHS))
    ax = axes[0]
    for k, (name, label) in enumerate((("reference", "noise-free reference"), ("A0", "cell A, ideal geometry (G0)"), ("A0, G1", "G1: drift, alignment estimated"),
                                       ("A0, G2", "G2: + in-frame deformation"), ("A0, true healing", "G0, true healing length"))):
        y = [((t[f"{w:g}"].get(name) or {}).get("T") or {}).get("rmse_mK", {}).get("bridge_core") or np.nan for w in WIDTHS]
        ax.bar(x + (k - 2) * 0.16, y, 0.16, label=label)
    spread = (t["0.3"].get("A0") or {}).get("T", {}).get("truth_spread_mK", {}).get("bridge_core")
    if spread:
        ax.axhline(spread, color="k", ls="--", lw=0.8, label=f"spread of the true Tc itself ({spread:.0f} mK)")
    ax.set_xticks(x, [f"{w:g} K" for w in WIDTHS])
    ax.set_xlabel("local transition width")
    ax.set_ylabel("Tc RMSE, bridge interior (mK)")
    ax.set_title("Forced Tc map from 7 temperatures (SYNTHETIC)")
    ax.set_ylim(0, 1.45 * ax.get_ylim()[1])
    ax.legend(fontsize=7, loc="upper left")
    ax = axes[1]
    names = [n for n in t["0.3"] if n not in ("reference", "A0") and not n.startswith("wrong") and "P100" not in n
             and all((((t[f"{w:g}"].get(n) or {}).get("T") or {}).get("paired_vs_base") or {}).get("bridge_core") for w in WIDTHS)]
    for j, w in enumerate(WIDTHS):
        d = [t[f"{w:g}"][n]["T"]["paired_vs_base"]["bridge_core"] for n in names]
        y = np.arange(len(names)) + (j - 1) * 0.25
        ax.errorbar([v["diff_mK"] for v in d], y, xerr=[[v["diff_mK"] - v["lo_mK"] for v in d], [v["hi_mK"] - v["diff_mK"] for v in d]], fmt="o", ms=3, label=f"{w:g} K")
    ax.axvline(0, color="k", lw=0.5)
    ax.set_yticks(np.arange(len(names)), names, fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("paired difference (mK), 90% interval; 'X, change' is relative to X, others to cell A")
    ax.set_title("One change at a time (bridge interior)")
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xticks([-100, -10, 0, 10, 100], ["-100", "-10", "0", "10", "100"])
    ax.legend(fontsize=7, loc="lower right")
    ax = axes[2]
    for k, (name, label) in enumerate((("reference", "noise-free reference"), ("A0", "cell A (G0)"), ("A0, G2", "G2: drift + in-frame deformation"),
                                       ("gain 20%", "frame-to-frame gain 20%"))):
        y = [100 * (((t[f"{w:g}"].get(name) or {}).get("F") or {}).get("interval_covers_truth", {}).get("bridge_core") or np.nan) for w in WIDTHS]
        ax.bar(x + (k - 1.5) * 0.2, y, 0.2, label=label)
    ax.set_xticks(x, [f"{w:g} K" for w in WIDTHS])
    ax.set_ylim(0, 140)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("local transition width")
    ax.set_ylabel("cells whose interval contains the true Tc (%)")
    ax.set_title("Frame-by-frame reading: bracketing interval")
    ax.legend(fontsize=7, loc="upper right")
    fig.suptitle("M14: what the existing method reads under the conditions of the incoming data (SYNTHETIC; parameters ASSUMED)", fontsize=10)
    fig.tight_layout()
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG / "m14_conditions.png", dpi=150)
    print(f"图：{OUT_FIG / 'm14_conditions.png'}")


def stage_data(log=print):
    for group in SETS:
        for w in WIDTHS:
            t0 = time.time()
            d = dataset(group, w)
            log(f"{group}，宽度 {w:g} K：{len(d['tc'])} 个样本（{time.time() - t0:.0f} s）")


if __name__ == "__main__":
    stages = {"data": stage_data, "handling": stage_handling, "align": stage_align, "select": stage_select, "report": stage_report, "m8check": stage_m8check,
              "alarms": stage_alarms,
              "tables": stage_tables, "figure": stage_figure}
    if STAGE == "all":                                                  # 按顺序跑全部的计算和图；表格要重定向，另外跑 tables
        for _name in ("data", "handling", "align", "select", "report", "m8check", "alarms", "figure"):
            print(f"=== {_name}", flush=True)
            stages[_name]()
    elif STAGE not in stages:
        raise SystemExit(f"不认识的阶段 {STAGE!r}；可用的：all、{'、'.join(stages)}")
    else:
        stages[STAGE]()

#!/usr/bin/env python
"""M14 的 B 部分入口：给以后采集用的对照表。问题（D107）：多少个温度、间隔多密，Tc 图才出得来，局部转变宽度不同时各是多少。

规程在 docs/assumptions.md 第 13 节，看正式的结果之前定的。全部是合成数据（SYNTHETIC）；信号链、各档取值、时间模型都是 ASSUMED。
样本在一套"主温度表"（53 个温度）上生成一次，各种温度的排法从里面挑；同一个样本在各种排法、各种条件下 Tc 图相同（配对）。
其余条件与 A 部分的 A 格相同（名义 20 nm 像素、比例 1.5、2 × 2 合并、信噪比 45、锁相时间常数 0.825 个像素、慢漂移 1σ），
复用 scripts/run_m14.py 的造数据、对齐、算误差的函数。

用法：
  python scripts/run_m14b.py data      生成样本（data/wp4/m14b_w*.npz）
  python scripts/run_m14b.py step1     第一步：12 种温度排法 × 3 种转变宽度，信噪比 45；两种分析的给法（照原样、固定的给法）加无噪声的参照
  python scripts/run_m14b.py step2     第二步：信噪比 15–135 在 6 种排法上；另外几样（时间常数、像素、逐幅的增益、漂移）只在各宽度的门槛排法上
  python scripts/run_m14b.py tables    表格（Markdown，打印到屏幕）
  python scripts/run_m14b.py figure    画 figures/phase4/m14b_temperatures.png
  python scripts/run_m14b.py all       data、step1、step2、figure 按顺序跑
  加 --quick：3 个样本（种子另取），结果写到 data/wp4/quick/。加 --pilot：6 个开发用的样本（定规程之前量时间、看量级用，结果不进报告）。
  加 --resume：每格算完都存在缓存里；中途断了，加这个选项重跑时已算完的直接读（代码改过就不要用）。加 --only 名字,名字：只跑这几种排法。
只用本机 CPU。默认的分析流程和入库的结果都不动。
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):       # 按样本并行，每个进程只用一个线程
    os.environ.setdefault(_v, "1")

import dataclasses
import json
import pickle
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_m14 as m14  # noqa: E402
from boson.inverse import labgeom as lg, labsignal as ls, labsim, measured as ms  # noqa: E402

m6, r4 = m14.m6, m14.r4
STAGE = next((a for a in sys.argv[1:] if not a.startswith("-")), "tables")
QUICK, PILOT, RESUME = m14.QUICK, "--pilot" in sys.argv, "--resume" in sys.argv
if QUICK and PILOT:
    raise SystemExit("--quick 和 --pilot 只能给一个")
TAG = "quick_" if QUICK else "pilot_" if PILOT else ""
SCRATCH = QUICK or PILOT
OUT_REP = (m6.DATA / "quick") if SCRATCH else (ROOT / "reports" / "phase4")
OUT_FIG = (m6.DATA / "quick") if SCRATCH else (ROOT / "figures" / "phase4")
CACHE = (m6.DATA / "quick" / f"{TAG}m14b_cache") if SCRATCH else (m6.DATA / "m14b_cache")
RESULTS = OUT_REP / f"{TAG}m14b_results.json"
m14.CACHE = CACHE                                    # 对齐的缓存（m14.geometry）也放在这里，不动 A 部分的缓存

# 样本的种子起点、个数、lab_scan 的种子起点
SEED0, N, SCAN_SEED0 = (1_295_300, 3, 16_900_300) if QUICK else (2_987_000, 6, 2_987_500) if PILOT else (1_260_000, 40, 16_400_000)
WIDTHS = m14.WIDTHS
REG = m14.REG


# ---------------------------------------------------------------- 温度的排法
def _grid(start, step, n):
    return [round(start + step * k, 2) for k in range(n)]


FINE = _grid(7.79, 0.02, 40)                         # 窄窗口 7.79–8.57 K（合成的 Tc 都在里面），0.02 K 一档
WIDE = _grid(6.71, 0.12, 17)                         # 宽窗口 6.71–8.63 K，0.12 K 一档（7.79 以上的与 FINE 重合）
P7 = list(m14.T7)                                    # 论文 Fig. 2(a) 的七个温度
MASTER = tuple(sorted(set(FINE) | set(WIDE) | set(P7)))
ARR = {
    "U0.02": FINE, "U0.04": FINE[::2], "U0.06": FINE[::3], "U0.08": FINE[::4], "U0.12": FINE[::6], "U0.24": FINE[::12],
    "V0.12": WIDE, "V0.24": WIDE[::2], "V0.48": WIDE[::4],
    "P7": P7, "P7+3": sorted(P7 + [8.09, 8.17, 8.41]), "P7+9": sorted(P7 + [8.05, 8.09, 8.13, 8.17, 8.21, 8.29, 8.37, 8.41, 8.45]),
}
U_SERIES = ("U0.02", "U0.04", "U0.06", "U0.08", "U0.12", "U0.24")       # 从密到稀
IDX = {name: tuple(MASTER.index(t) for t in temps) for name, temps in ARR.items()}
_only = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--only=")), None)
ONLY = tuple(_only.split(",")) if _only else tuple(ARR)

GEN0 = dict(m14.GEN0)                                # A 格
ANA0 = dict(healing=None, cutoff=None, tolerance=None, width=None, modes=("T",))
CUTOFF_FIXED = float(ms.DEFAULTS["frames_cutoff"])   # 155 nm：逐幅反卷积本来就用的固定截止长度（ASSUMED），这里不另挑
TOLERANCE_M7 = 0.02                                  # K：M7 冻结的容差（0.04 K 的间隔下的 20 mK），这里不另挑
# 截止长度的三种定法（都是 measured.analyze 已有的参数；热化长度都照默认从信号里估）：
#   as-is：稳定性规则，容差 = 0.5 × 温度间隔的中位数（默认设置；温度稀时本来不出 Tc 图，这里强制出）；
#   cutoff 155 nm：不用规则，固定 155 nm；
#   rule 20 mK：稳定性规则，容差固定 20 mK，不随温度间隔变（间隔的中位数是 0.04 K 的排法下与 as-is 是同一个计算）
VARIANTS = {"as-is": {}, "cutoff 155 nm": dict(cutoff=CUTOFF_FIXED), "rule 20 mK": dict(tolerance=TOLERANCE_M7)}
EXPLICIT = ("cutoff 155 nm", "rule 20 mK")
NOISELESS = dict(snr=1e9, chain=None)
WRONG, TRUE_HEALING = dict(width=0.3e-6), dict(healing=m14.HEALING_TRUE)
STEP1 = {
    "as-is": ({}, dict(VARIANTS["as-is"], modes=("F", "T"))),
    "cutoff 155 nm": ({}, VARIANTS["cutoff 155 nm"]),
    "rule 20 mK": ({}, VARIANTS["rule 20 mK"]),
    "reference, cutoff 155 nm": (NOISELESS, VARIANTS["cutoff 155 nm"]),
}
STEP1_EXTRA_AT = ("U0.04", "P7")                     # 只在这两种排法上多做五格：热化长度给真值、无噪声的参照照原样分析（A 部分的做法）、给错桥宽
STEP1_EXTRA = {
    "as-is, true healing": ({}, TRUE_HEALING),
    "cutoff 155 nm, true healing": ({}, {**VARIANTS["cutoff 155 nm"], **TRUE_HEALING}),
    "reference, as-is": (NOISELESS, {}),
    "as-is, wrong bridge width": ({}, WRONG),
    "cutoff 155 nm, wrong bridge width": ({}, {**VARIANTS["cutoff 155 nm"], **WRONG}),
}
BASE_OF = {"cutoff 155 nm": "as-is", "rule 20 mK": "as-is", "reference, cutoff 155 nm": "cutoff 155 nm", "as-is, true healing": "as-is",
           "cutoff 155 nm, true healing": "cutoff 155 nm", "reference, as-is": "as-is", "as-is, wrong bridge width": "as-is",
           "cutoff 155 nm, wrong bridge width": "cutoff 155 nm"}
SNR_ARR = ("U0.04", "U0.08", "U0.12", "U0.24", "P7", "V0.24")
SNR_STEPS = {"snr 15": 15.0, "snr 26": 45.0 / np.sqrt(3.0), "snr 78": 45.0 * np.sqrt(3.0), "snr 135": 135.0}     # 每像素的时间 ×1/9、×1/3、×3、×9（噪声 ∝ 时间^-1/2 的时间模型）
STEP2_SNR = {f"{name}, {v}": (dict(snr=float(val)), VARIANTS[v]) for name, val in SNR_STEPS.items() for v in EXPLICIT}
NUISANCE = {
    "tau 2.5": dict(chain={**GEN0["chain"], "tau": 3.0 * m14.TAU_A}),          # 每像素的时间缩到 1/3、时间常数不变（另一种时间模型）
    "pixel 100 nm": dict(pixel=150e-9, bin=1),                                 # 名义 150 nm、不合并：实际 100 nm
    "gain 5%": dict(chain={**GEN0["chain"], "gain_sd": 0.05}),
    "G1": dict(level="G1"),                                                    # 各幅图独立漂 ±1 μm，在形貌上对齐
}
STEP2_NUISANCE = {f"{name}, {v}": (gen, VARIANTS[v]) for name, gen in NUISANCE.items() for v in EXPLICIT}


def cfg_master():
    return dataclasses.replace(m6.synth_config(), temperatures=MASTER)


def dataset(width):
    return m6.generate(f"{TAG}m14b_w{width:g}", SEED0 + np.arange(N), cfg=cfg_master(), film=m6.wp4_film(transition_width=width))


def _init():
    cfg = cfg_master()
    m14._W.update(group="acq", cfg=cfg, bench=m6.Bench(cfg), data={w: dataset(w) for w in WIDTHS})


def auto_mode(temps):
    """默认的 mode="auto" 会选什么（只看温度间隔的中位数，见 measured.analyze）。"""
    step = float(np.median(np.diff(temps)))
    return ("tc" if step <= 4 * ms.DEFAULTS["transition_width"] + 1e-9 else "frames"), step


# ---------------------------------------------------------------- 误差
REG_ALL = (*REG, "bridge_core_all")


def errors_T(tc_map, res, i, width):
    """Tc 图的误差。各区域（m14._regions 的三个，都不含缺陷影响区；另加 bridge_core_all：窄桥内部、含缺陷影响区）各给：
    名字：(误差的平方和, 像素数)，与 m14 的写法相同；名字|spread：真的 Tc 相对这个样本、这个区域的平均的平方和；
    名字|pattern：误差减去它在这个区域里的平均（整体偏移）以后的平方和；名字|offset：整体偏移 (K)；
    名字|cov：(真值与 Tc 图的协方差之和, Tc 图自己的方差之和)，算相关系数用。"""
    truth, zone = m14._truth(res, i, width)
    regs = dict(m14._regions(res, truth, zone))
    u, half = np.abs(res["grid"]["U"]), m14._W["cfg"].bridge_length / 2
    regs["bridge_core_all"] = np.isfinite(truth) & res["grid"]["mask"] & (u < half - 0.2e-6)
    out = {}
    for name, sel in regs.items():
        ok = sel & np.isfinite(tc_map)
        n = int(ok.sum())
        e, t, m = (tc_map - truth)[ok], truth[ok], tc_map[ok]
        dt, dm = (t - t.mean(), m - m.mean()) if n else (t, m)
        out[name] = (float((e**2).sum()), n)
        out[name + "|spread"] = (float((dt**2).sum()), n)
        out[name + "|pattern"] = (float(((e - e.mean()) ** 2).sum()) if n else 0.0, n)
        out[name + "|offset"] = float(e.mean()) if n else None
        out[name + "|cov"] = (float((dt * dm).sum()), float((dm**2).sum()))
    return out


# ---------------------------------------------------------------- 一个样本、一格
def _run(i, width, arr, g, a):
    d, cfg = m14._W["data"][width], m14._W["cfg"]
    sim = labsim.lab_scan({"stack": d["stack"][i], "tc": d["tc"][i]}, cfg, pixel=g["pixel"], window=(4e-6, 6e-6), scale=(1.5, 1.5), angle=90.0,
                          frames=IDX[arr], snr=g["snr"], seed=SCAN_SEED0 + i, chain=g["chain"], **m14.LEVELS[g["level"]])
    scan, _, _ = m14.load(sim)
    b, out, delay = g["bin"], {}, None
    if scan.retrace is not None:
        delay = ls.retrace_delay(scan.stack, scan.retrace)
        out["delay_px"], out["delay_true_px"] = delay["delay_px"], sim["truth"]["chain"]["delay_px"]
    sc_h, extra, _ = ls.combine(scan, how="average" if scan.retrace is not None else "forward, no shift", binning=b, delay=delay)
    view, extra = m14.bin_scan(sc_h, b), extra / b
    m14._W["group"] = "acq_" + m14._slug(arr)                             # 对齐的缓存按排法分开（各排法的幅数不同）
    geo = m14.geometry(i, sim, view, g["level"], b)
    out["alignment_flags"] = len(geo.get("flags", []))
    if not geo.get("usable", True):
        out["failed"] = "alignment refused: reference frame not usable"
        return out
    if g["level"] != "G0":
        tr = geo["truth"]
        out["scale_error"] = (np.array(geo["scale"]) / np.array(tr["scale"]) - 1).tolist()
        out["shift_error_px"] = float(np.abs(np.array(geo["shifts_px"]) - np.array(tr["shifts_px"])).max())
    scan2, shifts = lg.apply(view, geo)
    if a["width"]:
        scan2 = dataclasses.replace(scan2, device={**scan2.device, "design": {**scan2.device["design"], "bridge_width": a["width"]}})
    for mode in a["modes"]:
        if mode == "T":
            step = float(np.median(np.diff(ARR[arr])))
            given = {"tolerance_over_step": a["tolerance"] / step} if a["tolerance"] else None                  # 容差固定成多少 K
            res = ms.analyze(scan2, mode="tc", healing=a["healing"], cutoff=a["cutoff"], settings=given, shifts=shifts + extra)
            out["T"] = {"err": errors_T(res["tc"], res, i, width), **m14._info(res), "tolerance_K": res["cutoff"].get("tolerance_K")}
        else:
            res = ms.analyze(scan2, mode="frames", healing=a["healing"], shifts=shifts + extra)
            out["F"] = {"err": m14.errors_F(res, i, width), **m14._info(res)}
    return out


def _job(job):
    i, width, arr, gen, ana = job
    t0 = time.time()
    g, a = {**GEN0, **gen}, {**ANA0, **ana}
    row = {"i": i}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            row.update(_run(i, width, arr, g, a))
    except Exception as exc:                                             # noqa: BLE001  一个样本失败不让整组停下；失败的原因记下来
        row["failed"] = f"{type(exc).__name__}: {exc}"[:300]
    row["seconds"] = time.time() - t0
    m14.gc.collect()
    return row


def run_cells(cells, log=print):
    """cells：[(排法, 条件的名字, gen, ana, 宽度的元组)]。返回 {(排法, 条件, 宽度): 各样本的结果}。"""
    CACHE.mkdir(parents=True, exist_ok=True)
    for w in WIDTHS:
        dataset(w)
    rows, t0 = {}, time.time()
    with Pool(4, initializer=_init, maxtasksperchild=12) as pool:
        for arr, name, gen, ana, widths in cells:
            for w in widths:
                path = CACHE / f"{arr}_w{w:g}_{m14._slug(name)}.pkl"
                if RESUME and path.exists():
                    rows[arr, name, w] = pickle.loads(path.read_bytes())
                else:
                    rows[arr, name, w] = pool.map(_job, [(i, w, arr, gen, ana) for i in range(N)], chunksize=1)
                    path.write_bytes(pickle.dumps(rows[arr, name, w]))
            log(f"{arr}（{len(ARR[arr])} 幅），{name}：窄桥内部 去偏移的误差/起伏 " + " / ".join(_show(rows[arr, name, w]) for w in widths) + f"（累计 {time.time() - t0:.0f} s）")
    return rows


def _show(rows):
    ok = [r for r in rows if "failed" not in r and "T" in r]
    e, s = m14.pooled(ok, "T", "bridge_core|pattern"), m14.pooled(ok, "T", "bridge_core|spread")
    return "—" if e is None else f"{1e3 * e:.0f}/{1e3 * s:.0f} mK（失败 {len(rows) - len(ok)}）"


# ---------------------------------------------------------------- 汇总
def _boot(n):
    return np.random.default_rng(m14.BOOT_SEED).integers(0, n, (m14.BOOT_N, n))


def ratio(rows, region="bridge_core", kind="pattern"):
    """误差 / 真的 Tc 在这个区域里自己的起伏（各样本的平方和先加起来再相除），和对样本做自助法的 5%–95%。
    kind："pattern"（误差先减去每个样本在这个区域里的整体偏移）或 "total"（不减）。全是同一个值的图在 pattern 下正好是 1。"""
    ok = [r for r in rows if "failed" not in r and "T" in r]
    if len(ok) < 3:
        return None
    E = np.array([r["T"]["err"][region + ("|pattern" if kind == "pattern" else "")][0] for r in ok])
    S = np.array([r["T"]["err"][region + "|spread"][0] for r in ok])
    if S.sum() <= 0:
        return None
    pick = _boot(len(ok))
    boot = np.sqrt(E[pick].sum(axis=1) / np.maximum(S[pick].sum(axis=1), 1e-300))
    return {"ratio": r4(float(np.sqrt(E.sum() / S.sum()))), "lo": r4(float(np.percentile(boot, 5))), "hi": r4(float(np.percentile(boot, 95))), "n": len(ok)}


def summarise(rows, base=None, base_name=None):
    out = m14.summarise(rows, base=base, base_name=base_name)
    ok = [r for r in rows if "failed" not in r and "T" in r]
    if "T" in out and ok:
        t = out["T"]
        t["pattern_ratio"] = {k: ratio(rows, k, "pattern") for k in REG_ALL}
        t["total_ratio"] = {k: ratio(rows, k, "total") for k in REG_ALL}
        rms = lambda key: {k: (None if m14.pooled(ok, "T", k + key) is None else r4(1e3 * m14.pooled(ok, "T", k + key))) for k in REG_ALL}
        t["rmse_mK"], t["pattern_rmse_mK"], t["truth_spread_mK"] = rms(""), rms("|pattern"), rms("|spread")
        off = lambda k: [r["T"]["err"][k + "|offset"] for r in ok if r["T"]["err"][k + "|offset"] is not None]
        t["offset_median_mK"] = {k: (r4(1e3 * float(np.median(off(k)))) if off(k) else None) for k in REG_ALL}
        t["offset_sd_mK"] = {k: (r4(1e3 * float(np.std(off(k)))) if off(k) else None) for k in REG_ALL}
        cov = lambda k: (sum(r["T"]["err"][k + "|cov"][0] for r in ok), sum(r["T"]["err"][k + "|spread"][0] for r in ok), sum(r["T"]["err"][k + "|cov"][1] for r in ok))
        t["correlation"] = {k: (r4(cov(k)[0] / np.sqrt(cov(k)[1] * cov(k)[2])) if cov(k)[1] > 0 and cov(k)[2] > 0 else None) for k in REG_ALL}
        tol = [r["T"]["tolerance_K"] for r in ok if r["T"].get("tolerance_K") is not None]
        t["tolerance_mK"] = r4(1e3 * float(np.median(tol))) if tol else None
        if base is not None:
            t["paired_pattern_vs_base"] = {k: m14.paired(ok, base, k + "|pattern") for k in ("bridge_core", "bridge_core_all")}
    return out


def passes(summary, region="bridge_core", kind="pattern"):
    """"Tc 图出得来"（13.2）：窄桥内部 去掉整体偏移以后的误差 / 起伏 的 90% 区间的上端小于 1。"""
    q = (((summary or {}).get("T") or {}).get(kind + "_ratio") or {}).get(region)
    return bool(q and q["hi"] < 1.0)


def verdicts(summary):
    return {"pattern": passes(summary), "pattern_with_defects": passes(summary, "bridge_core_all"), "total": passes(summary, kind="total")}


def read_json(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write_results(key, value):
    out = read_json(RESULTS, {"note": "由 scripts/run_m14b.py 生成。合成数据（SYNTHETIC）；信号链、各档取值和时间模型是 ASSUMED（docs/assumptions.md 第 12、13 节）。"})
    out[key] = value
    OUT_REP.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def arrangement_info():
    out = {}
    for name, temps in ARR.items():
        mode, step = auto_mode(temps)
        d = np.diff(temps)
        out[name] = {"temperatures_K": temps, "n": len(temps), "step_median_K": r4(step), "step_min_K": r4(float(d.min())), "step_max_K": r4(float(d.max())),
                     "span_K": r4(temps[-1] - temps[0]), "auto_mode": mode}
    return out


def settings():
    return {"n": N, "sample_seeds": [SEED0, SEED0 + N - 1], "scan_seed0": SCAN_SEED0, "widths_K": list(WIDTHS), "master_temperatures_K": list(MASTER),
            "base_cell": {"pixel_nominal_m": GEN0["pixel"], "bin": GEN0["bin"], "scale": 1.5, "snr": GEN0["snr"], "chain": GEN0["chain"], "level": GEN0["level"]},
            "cutoff_fixed_m": CUTOFF_FIXED, "tolerance_fixed_K": TOLERANCE_M7, "healing_true_m": m14.HEALING_TRUE,
            "snr_reference": "无噪声图叠在主温度表（53 个温度）上的最大值 / 每个名义像素上噪声的标准差：同一个样本在各种排法下噪声一样大",
            "arrangements": arrangement_info()}


# ---------------------------------------------------------------- 第一步
def step1_cells():
    cells = [(arr, name, gen, ana, WIDTHS) for arr in ARR if arr in ONLY for name, (gen, ana) in STEP1.items()]
    return cells + [(arr, name, gen, ana, WIDTHS) for arr in STEP1_EXTRA_AT if arr in ONLY for name, (gen, ana) in STEP1_EXTRA.items()]


def stage_step1(log=print):
    rows = run_cells(step1_cells(), log)
    out = {}
    for arr in ARR:
        if arr not in ONLY:
            continue
        out[arr] = {}
        for w in WIDTHS:
            names = [name for (a, name, wd) in rows if a == arr and wd == w]
            cell = {name: summarise(rows[arr, name, w], base=rows.get((arr, BASE_OF.get(name), w)), base_name=BASE_OF.get(name)) for name in names}
            for name in names:
                cell[name]["verdict"] = verdicts(cell[name])
            out[arr][f"{w:g}"] = cell
    write_results("settings", settings())
    write_results("step1", out)
    write_results("threshold", thresholds(out))
    write_results("judgements", judgements(out))
    log(f"门槛排法：{thresholds(out)}")
    log(f"事先定的判断：{judgements(out)}")


def judgements(step1):
    """13.4 事先定的第 2、3 个判断。"""
    out = {}
    pr = lambda arr, key, name: ((step1.get(arr, {}).get(key, {}).get(name, {}).get("T") or {}).get("pattern_ratio") or {}).get("bridge_core")
    if "P7" in step1:
        rows = {}
        for w in WIDTHS:
            key = f"{w:g}"
            a, b = pr("P7", key, "reference, as-is"), pr("P7", key, "reference, cutoff 155 nm")
            rows[key] = {"reference_as_is": a and a["ratio"], "reference_cutoff_155nm": b and b["ratio"], "less_than_half": bool(a and b and b["ratio"] < 0.5 * a["ratio"])}
        out["a_part_reference"] = {"per_width": rows, "correct_part_a": sum(r["less_than_half"] for r in rows.values()) >= 2}
        sug = {}
        for v in EXPLICIT:
            d = {f"{w:g}": (((step1["P7"][f"{w:g}"].get(v, {}).get("T") or {}).get("paired_pattern_vs_base") or {}).get("bridge_core")) for w in WIDTHS}
            sug[v] = {"paired_vs_as_is": d, "suggest": all(x is not None and x["hi_mK"] < 0 for x in d.values())}
        out["p7_suggestion"] = sug
    return out


def thresholds(step1):
    """每种宽度的门槛排法（13.4）：信噪比 45 下，两种显式的定法（固定 155 nm、容差 20 mK 的规则）里至少一种通过的排法中幅数最少的
    （幅数相同取温度范围窄的）；一种都不通过时取 去掉整体偏移以后的误差 / 起伏（两种定法里小的那个）最小的排法。"""
    out = {}
    for w in WIDTHS:
        key = f"{w:g}"
        q = lambda a, v: (step1[a][key].get(v, {}).get("T", {}).get("pattern_ratio") or {}).get("bridge_core")
        have = [a for a in step1 if any(q(a, v) for v in EXPLICIT)]
        passed = [a for a in have if any(step1[a][key][v]["verdict"]["pattern"] for v in EXPLICIT if q(a, v))]
        if passed:
            out[key] = {"arrangement": min(passed, key=lambda a: (len(ARR[a]), ARR[a][-1] - ARR[a][0])), "rule": "fewest frames among passing"}
        else:
            out[key] = {"arrangement": min(have, key=lambda a: min(q(a, v)["ratio"] for v in EXPLICIT if q(a, v)), default=None), "rule": "none passes; smallest ratio"}
    return out


# ---------------------------------------------------------------- 第二步
def stage_step2(log=print):
    res = read_json(RESULTS, {})
    if "threshold" not in res:
        raise SystemExit("先跑 step1")
    thr = res["threshold"]
    cells = [(arr, name, gen, ana, WIDTHS) for arr in SNR_ARR if arr in ONLY for name, (gen, ana) in STEP2_SNR.items()]
    for w in WIDTHS:
        arr = thr[f"{w:g}"]["arrangement"]
        if arr is not None:
            cells += [(arr, name, gen, ana, (w,)) for name, (gen, ana) in STEP2_NUISANCE.items()]
    global RESUME
    keep, RESUME = RESUME, True                                         # 配对差的基准是第一步的两格：从缓存里读，不重跑
    base = run_cells([(arr, v, *STEP1[v], WIDTHS) for arr in sorted({c[0] for c in cells}) for v in EXPLICIT], log=lambda *_: None)
    RESUME = keep
    rows = run_cells(cells, log)
    out = {"snr": {}, "nuisance": {}}
    for (arr, name, w), r in rows.items():
        v = name.rsplit(", ", 1)[1]
        s = summarise(r, base=base[arr, v, w], base_name=v)
        s["verdict"] = verdicts(s)
        out["snr" if name in STEP2_SNR else "nuisance"].setdefault(arr, {}).setdefault(f"{w:g}", {})[name] = s
    write_results("step2", out)


def stage_data(log=print):
    for w in WIDTHS:
        t0 = time.time()
        d = dataset(w)
        log(f"宽度 {w:g} K：{len(d['tc'])} 个样本，{d['stack'].shape[1]} 个温度（{time.time() - t0:.0f} s）")


if __name__ == "__main__":
    stages = {"data": stage_data, "step1": stage_step1, "step2": stage_step2}
    if STAGE == "all":
        for _name in ("data", "step1", "step2"):
            print(f"=== {_name}", flush=True)
            stages[_name]()
    elif STAGE not in stages:
        raise SystemExit(f"不认识的阶段 {STAGE!r}；可用的：all、{'、'.join(stages)}")
    else:
        stages[STAGE]()

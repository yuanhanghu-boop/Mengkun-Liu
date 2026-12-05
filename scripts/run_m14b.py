#!/usr/bin/env python
"""M14 的 B 部分入口：给以后采集用的对照表。问题（D107）：多少个温度、间隔多密，Tc 图才出得来，局部转变宽度不同时各是多少。

规程在 docs/assumptions.md 第 13 节，看正式的结果之前定的。全部是合成数据（SYNTHETIC）；信号链、各档取值、时间模型都是 ASSUMED。
样本在一套"主温度表"（53 个温度）上生成一次，各种温度的排法从里面挑；同一个样本在各种排法、各种条件下 Tc 图相同（配对）。
其余条件与 A 部分的 A 格相同（名义 20 nm 像素、比例 1.5、2 × 2 合并、信噪比 45、锁相时间常数 0.825 个像素、慢漂移 1σ），
复用 scripts/run_m14.py 的造数据、对齐、算误差的函数。

用法：
  python scripts/run_m14b.py data      生成样本（data/wp4/m14b_w*.npz）
  python scripts/run_m14b.py step1     第一步：12 种温度排法 × 3 种转变宽度，信噪比 45；截止长度的三种定法加无噪声的参照
  python scripts/run_m14b.py step2     第二步：信噪比 15–135 在 6 种排法上；另外几样（时间常数、像素、逐幅的增益、漂移、图内变形）只在各宽度的门槛排法上
  python scripts/run_m14b.py cutoffs   事后的诊断（13.10）：U0.04 上把固定的截止长度换成 85–400 nm，带噪声的和无噪声的参照各一遍
  python scripts/run_m14b.py widths    事后加的（13.10）：局部转变宽度 0.05、0.1 K，只在 U0.04、U0.08 上
  python scripts/run_m14b.py pixelwidth  评审以后加的（只作描述）：合成样本上窄桥中心一个像素的信号–温度曲线的半高全宽（无噪声），几秒钟
  python scripts/run_m14b.py tables    表格（Markdown，打印到屏幕）
  python scripts/run_m14b.py figure    画 figures/phase4/m14b_temperatures.png
  python scripts/run_m14b.py all       data、step1、step2、figure 按顺序跑
  加 --quick：3 个样本（种子另取），结果写到 data/wp4/quick/。加 --pilot：6 个开发用的样本（定规程之前量时间、看量级用，结果不进报告）。
  加 --resume：每格算完都存在缓存里；中途断了，加这个选项重跑时已算完的直接读（代码改过就不要用）。加 --only=名字,名字：只跑这几种排法（只能与 --quick 或 --pilot 一起用）。
  加 --no-compute（与 --resume 一起）：只从缓存重算汇总，缺缓存就报错退出，不重跑任何格子。
只用本机 CPU。默认的分析流程和入库的结果都不动。
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):       # 按样本并行，每个进程只用一个线程
    os.environ.setdefault(_v, "1")

import dataclasses
import hashlib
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
NO_COMPUTE = "--no-compute" in sys.argv               # 只从缓存重算汇总：缺缓存就报错，不重跑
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
if _only and not SCRATCH:
    raise SystemExit("--only 只能与 --quick 或 --pilot 一起用：正式的结果要 12 种排法都跑，门槛排法才定得对")

GEN0 = dict(m14.GEN0)                                # A 格
ANA0 = dict(healing=None, cutoff=None, tolerance=None, width=None, modes=("T",))
CUTOFF_FIXED = float(ms.DEFAULTS["frames_cutoff"])   # 155 nm：逐幅反卷积本来就用的固定截止长度（ASSUMED），这里不另挑
TOLERANCE_M7 = 0.02                                  # K：M7 冻结的容差（0.04 K 的间隔下的 20 mK），这里不另挑
# 截止长度的三种定法（都是 measured.analyze 已有的参数）：
#   as-is：稳定性规则，容差 = 0.5 × 温度间隔的中位数；热化长度从信号里估（默认设置；温度稀时本来不出 Tc 图，这里强制出）；
#   cutoff 155 nm：不用规则，固定 155 nm；热化长度给合成薄膜的真值；
#   rule 20 mK：稳定性规则，容差固定 20 mK，不随温度间隔变；热化长度给真值。
# 后两种把热化长度当作已知（13.9）：估不出来时默认值 0.86 μm 碰巧就是真值，稀的排法会白得一个对的热化长度
TRUE_HEALING = dict(healing=m14.HEALING_TRUE)
VARIANTS = {"as-is": {}, "cutoff 155 nm": dict(cutoff=CUTOFF_FIXED, **TRUE_HEALING), "rule 20 mK": dict(tolerance=TOLERANCE_M7, **TRUE_HEALING)}
EXPLICIT = ("cutoff 155 nm", "rule 20 mK")
NOISELESS = dict(snr=1e9, chain=None)
WRONG, ESTIMATED, HEALING_SI = dict(width=0.3e-6), dict(healing=None), dict(healing=0.5e-6)
STEP1 = {
    "as-is": ({}, dict(VARIANTS["as-is"], modes=("F", "T"))),
    "cutoff 155 nm": ({}, VARIANTS["cutoff 155 nm"]),
    "rule 20 mK": ({}, VARIANTS["rule 20 mK"]),
    "reference, cutoff 155 nm": (NOISELESS, VARIANTS["cutoff 155 nm"]),
}
STEP1_EXTRA_AT = ("U0.04", "P7")                     # 只在这两种排法上多做的几格
STEP1_EXTRA = {
    "as-is, true healing": ({}, TRUE_HEALING),                                                 # U0.04 上与 rule 20 mK 是同一个计算（自检）
    "cutoff 155 nm, estimated healing": ({}, {**VARIANTS["cutoff 155 nm"], **ESTIMATED}),
    "rule 20 mK, estimated healing": ({}, {**VARIANTS["rule 20 mK"], **ESTIMATED}),            # U0.04 上与 as-is 是同一个计算（自检）
    "cutoff 155 nm, healing 0.5 um": ({}, {**VARIANTS["cutoff 155 nm"], **HEALING_SI}),        # 热化长度给错（论文 SI 的 0.5 μm）
    "rule 20 mK, healing 0.5 um": ({}, {**VARIANTS["rule 20 mK"], **HEALING_SI}),
    "reference, as-is": (NOISELESS, {}),                                                       # A 部分的做法
    "reference, cutoff 155 nm, estimated healing": (NOISELESS, {**VARIANTS["cutoff 155 nm"], **ESTIMATED}),
    "as-is, wrong bridge width": ({}, WRONG),
    "cutoff 155 nm, wrong bridge width": ({}, {**VARIANTS["cutoff 155 nm"], **WRONG}),
}
BASE_OF = {"cutoff 155 nm": "as-is", "rule 20 mK": "as-is", "reference, cutoff 155 nm": "cutoff 155 nm", "as-is, true healing": "as-is",
           "cutoff 155 nm, estimated healing": "cutoff 155 nm", "rule 20 mK, estimated healing": "rule 20 mK",
           "cutoff 155 nm, healing 0.5 um": "cutoff 155 nm", "rule 20 mK, healing 0.5 um": "rule 20 mK", "reference, as-is": "as-is",
           "reference, cutoff 155 nm, estimated healing": "reference, cutoff 155 nm", "as-is, wrong bridge width": "as-is",
           "cutoff 155 nm, wrong bridge width": "cutoff 155 nm"}
SELF_CHECKS = (("U0.04", "as-is, true healing", "rule 20 mK"), ("U0.04", "rule 20 mK, estimated healing", "as-is"))   # 应当逐位相同的两对
N_ALIGN = 20                                         # 要在形貌上对齐的两样（G1、G2）只用前 20 个样本：对齐一幅图要几秒
SNR_ARR = ("U0.04", "U0.08", "U0.12", "U0.24", "P7", "V0.24")
SNR_STEPS = {"snr 15": 15.0, "snr 26": 45.0 / np.sqrt(3.0), "snr 78": 45.0 * np.sqrt(3.0), "snr 135": 135.0}     # 每像素的时间 ×1/9、×1/3、×3、×9（噪声 ∝ 时间^-1/2 的时间模型）
STEP2_SNR = {f"{name}, {v}": (dict(snr=float(val)), VARIANTS[v]) for name, val in SNR_STEPS.items() for v in EXPLICIT}
STEP2_SNR_AS_IS_AT = ("U0.04",)                      # 默认设置随信噪比怎么变，只在 M7 验证过的那种间隔上看
STEP2_SNR_AS_IS = {f"{name}, as-is": (dict(snr=float(val)), VARIANTS["as-is"]) for name, val in SNR_STEPS.items()}
NUISANCE = {
    "tau 2.5": dict(chain={**GEN0["chain"], "tau": 3.0 * m14.TAU_A}),          # 每像素的时间缩到 1/3、时间常数不变（另一种时间模型）
    "pixel 100 nm": dict(pixel=150e-9, bin=1),                                 # 名义 150 nm、不合并：实际 100 nm
    "gain 5%": dict(chain={**GEN0["chain"], "gain_sd": 0.05}),
    "G1": dict(level="G1", n=N_ALIGN),                                         # 各幅图独立漂 ±1 μm，在形貌上对齐
    "G2": dict(level="G2", n=N_ALIGN),                                         # G1 再加一幅图之内的变形
}
STEP2_NUISANCE = {f"{name}, {v}": (gen, VARIANTS[v]) for name, gen in NUISANCE.items() for v in VARIANTS}
FALLBACK_ARR = "U0.04"                               # 一种宽度下没有门槛排法时，那几样在这一种上做（只看趋势）
STRICT = 0.7                                         # 另报的更严的一档：比值的区间上端不超过它（不是判据）
MAX_FAILED = 0.10                                    # 失败的样本超过这个比例的格子不算通过


def cfg_master():
    return dataclasses.replace(m6.synth_config(), temperatures=MASTER)


def dataset(width):
    return m6.generate(f"{TAG}m14b_w{width:g}", SEED0 + np.arange(N), cfg=cfg_master(), film=m6.wp4_film(transition_width=width))


_LOAD = tuple(WIDTHS)                                # 工作进程里要读进来的宽度（run_cells 在开进程池之前定）


def _init():
    cfg = cfg_master()
    m14._W.update(group="acq", cfg=cfg, bench=m6.Bench(cfg), data={w: dataset(w) for w in _LOAD})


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
    名字|cov：(真值与 Tc 图的协方差之和, Tc 图自己的方差之和)，算相关系数用；名字|edge：(Tc 图落在第一幅或最后一幅的温度上的像素数, 像素数)。"""
    truth, zone = m14._truth(res, i, width)
    regs = dict(m14._regions(res, truth, zone))
    u, half = np.abs(res["grid"]["U"]), m14._W["cfg"].bridge_length / 2
    regs["bridge_core_all"] = np.isfinite(truth) & res["grid"]["mask"] & (u < half - 0.2e-6)
    t_lo, t_hi = float(np.min(res["temps"])), float(np.max(res["temps"]))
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
        out[name + "|edge"] = (int(((m <= t_lo + 1e-9) | (m >= t_hi - 1e-9)).sum()), n)       # Tc 图落在第一幅或最后一幅的温度上的像素
    return out


# ---------------------------------------------------------------- 一个样本、一格
def _run(i, width, arr, g, a):
    d, cfg = m14._W["data"][width], m14._W["cfg"]
    sim = labsim.lab_scan({"stack": d["stack"][i], "tc": d["tc"][i]}, cfg, pixel=g["pixel"], window=(4e-6, 6e-6), scale=(1.5, 1.5), angle=90.0,
                          frames=IDX[arr], snr=g["snr"], seed=SCAN_SEED0 + i, chain=g["chain"], **m14.LEVELS[g["level"]])
    scan, _, _ = m14.load(sim)
    b, out, delay = g["bin"], {}, None
    full = float(np.abs(d["stack"][i]).max())                            # 这种排法自己的各幅图上的最大值 / 噪声：实验上看得见的信噪比
    out["visible_snr"] = float(g["snr"] * np.abs(d["stack"][i][list(IDX[arr])]).max() / full) if full > 0 else None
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


def _fingerprint(gen, ana):
    """一格的设置的短指纹（生成和分析的参数、样本数、种子）。分析代码（src/boson）改没改不在里面：代码改了要清缓存。"""
    return hashlib.sha1(repr(({**GEN0, **gen}, {**ANA0, **ana}, min(N, gen.get("n", N)), SEED0, SCAN_SEED0)).encode()).hexdigest()[:12]


def run_cells(cells, log=print):
    """cells：[(排法, 条件的名字, gen, ana, 宽度的元组)]。返回 {(排法, 条件, 宽度): 各样本的结果}。
    缓存的文件名只有排法、宽度和条件的名字；manifest.json 另记每个文件算的时候的设置的指纹，读缓存时核对，对不上就停下
    （评审以后加的；加之前算的缓存第一次被读到时按当时的设置补记）。"""
    global _LOAD
    CACHE.mkdir(parents=True, exist_ok=True)
    manifest = read_json(CACHE / "manifest.json", {})
    _LOAD = tuple(sorted({w for c in cells for w in c[4]}))
    for w in _LOAD:
        dataset(w)
    rows, t0 = {}, time.time()
    with Pool(4, initializer=_init, maxtasksperchild=12) as pool:
        for arr, name, gen, ana, widths in cells:
            for w in widths:
                path = CACHE / f"{arr}_w{w:g}_{m14._slug(name)}.pkl"
                fp = _fingerprint(gen, ana)
                if RESUME and path.exists():
                    if manifest.setdefault(path.name, fp) != fp:
                        raise SystemExit(f"缓存 {path.name} 是用别的设置算的（指纹 {manifest[path.name]}，现在 {fp}）：删掉它再跑")
                    rows[arr, name, w] = pickle.loads(path.read_bytes())
                elif NO_COMPUTE:
                    raise SystemExit(f"--no-compute：缺缓存 {path.name}")
                else:
                    rows[arr, name, w] = pool.map(_job, [(i, w, arr, gen, ana) for i in range(min(N, gen.get("n", N)))], chunksize=1)
                    path.write_bytes(pickle.dumps(rows[arr, name, w]))
                    manifest[path.name] = fp
                (CACHE / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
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
        t["slope"] = {k: (r4(cov(k)[0] / cov(k)[1]) if cov(k)[1] > 0 else None) for k in REG_ALL}        # Tc 图对真值的回归斜率：0 是平的图，1 是幅度对
        per = lambda k: [float(np.sqrt(r["T"]["err"][k + "|pattern"][0] / r["T"]["err"][k + "|spread"][0])) for r in ok if r["T"]["err"][k + "|spread"][0] > 0]
        t["per_sample_ratio"] = {k: ({"median": r4(float(np.median(per(k)))), "q25": r4(float(np.percentile(per(k), 25))), "q75": r4(float(np.percentile(per(k), 75)))}
                                     if per(k) else None) for k in REG_ALL}                               # 逐样本的比值（合起来的比值会被少数样本带着走）
        tol = [r["T"]["tolerance_K"] for r in ok if r["T"].get("tolerance_K") is not None]
        t["tolerance_mK"] = r4(1e3 * float(np.median(tol))) if tol else None
        t["edge_share"] = {k: (r4(sum(r["T"]["err"][k + "|edge"][0] for r in ok) / max(sum(r["T"]["err"][k + "|edge"][1] for r in ok), 1))) for k in REG_ALL}
        t["rule_not_met_share"] = r4(float(np.mean(["stability" in r["T"]["flags"] for r in ok])))      # 规则里没有一档达到容差（退到曲线最低的一档）
        est = [float(r["T"]["healing_um"]) for r in ok if str(r["T"].get("healing_from", "")).startswith("estimated")]
        t["healing_um_estimated_only"] = ({"n": len(est), "median": r4(float(np.median(est))), "min": r4(min(est)), "max": r4(max(est))} if est else None)   # 退回假设值的样本不算
        if base is not None:
            t["paired_pattern_vs_base"] = {k: m14.paired(ok, base, k + "|pattern") for k in ("bridge_core", "bridge_core_all")}
            common = {r["i"] for r in ok}
            t["base_ratio_common"] = {k: ratio([r for r in base if r.get("i") in common], k, "pattern") for k in ("bridge_core", "bridge_core_all")}   # 基准在同一批样本上的比值
    vis = [r["visible_snr"] for r in rows if r.get("visible_snr") is not None]
    out["visible_snr_median"] = r4(float(np.median(vis))) if vis else None
    return out


def passes(summary, region="bridge_core", kind="pattern", level=1.0):
    """"Tc 图出得来"（13.2、13.9）：窄桥内部 去掉整体偏移以后的误差 / 起伏 的 90% 区间的上端小于 1；失败的样本超过一成的格子不算通过。"""
    q = (((summary or {}).get("T") or {}).get(kind + "_ratio") or {}).get(region)
    few_failed = (summary or {}).get("n", 0) > 0 and summary.get("failed", 0) <= MAX_FAILED * summary["n"]
    return bool(q and few_failed and (q["hi"] <= level if level == STRICT else q["hi"] < level))     # 判据是"小于 1"；更严的一档是"不超过 0.7"（13.9）


def verdicts(summary):
    return {"pattern": passes(summary), "pattern_strict": passes(summary, level=STRICT), "pattern_with_defects": passes(summary, "bridge_core_all"),
            "total": passes(summary, kind="total")}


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
            "cutoff_fixed_m": CUTOFF_FIXED, "tolerance_fixed_K": TOLERANCE_M7, "healing_true_m": m14.HEALING_TRUE, "n_alignment_cells": min(N, N_ALIGN),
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
    write_results("judgements", judgements(out, rows))
    log(f"门槛排法：{thresholds(out)}")
    log(f"事先定的判断：{judgements(out, rows)}")


def judgements(step1, rows=None):
    """13.4 事先定的第 2、3 个判断（13.9 修订以后的写法），和两项自检。"""
    out = {}
    cell = lambda arr, key, name: step1.get(arr, {}).get(key, {}).get(name) or {}
    pr = lambda arr, key, name: _q(cell(arr, key, name))
    if "P7" in step1:
        per = {}
        for w in WIDTHS:
            key = f"{w:g}"
            a, b = pr("P7", key, "reference, as-is"), pr("P7", key, "reference, cutoff 155 nm, estimated healing")
            noisy = ((cell("P7", key, "reference, cutoff 155 nm").get("T") or {}).get("paired_pattern_vs_base") or {}).get("bridge_core")     # 参照 − 带噪声的
            per[key] = {"reference_as_is": a and a["ratio"], "reference_cutoff_155nm_estimated_healing": b and b["ratio"],
                        "a_cutoff_contributes": bool(a and b and b["ratio"] < 0.5 * a["ratio"]),
                        "b_seven_temperatures_enough_without_noise": bool(cell("P7", key, "reference, cutoff 155 nm").get("verdict", {}).get("pattern")),
                        "reference_minus_noisy_cutoff_155nm": noisy, "c_noise_matters": bool(noisy and noisy["hi_mK"] < 0)}
        out["a_part_reference"] = {"per_width": per}
        sug = {}
        for v in EXPLICIT:
            name = f"{v}, estimated healing"                            # 真实数据上做得到的给法：热化长度不知道，照默认从信号里估
            d = {f"{w:g}": (m14.paired(rows["P7", name, w], rows["P7", "as-is", w], "bridge_core|pattern") if rows and ("P7", name, w) in rows else None) for w in WIDTHS}
            ok = [f"{w:g}" for w in WIDTHS if cell("P7", f"{w:g}", name).get("verdict", {}).get("pattern")]
            better = all(x is not None and x["hi_mK"] < 0 for x in d.values())
            sug[v] = {"cell": name, "paired_vs_as_is": d, "better_than_as_is_at_all_widths": better, "passes_at_widths": ok, "suggest_for_widths": ok if better else []}
        out["p7_suggestion"] = sug
    if rows is not None:                                                # 应当是同一个计算的两对：逐样本比
        checks = {}
        for arr, x, y in SELF_CHECKS:
            for w in WIDTHS:
                if (arr, x, w) in rows and (arr, y, w) in rows:
                    ex = {r["i"]: r["T"]["err"]["bridge_core|pattern"][0] for r in rows[arr, x, w] if "T" in r}
                    ey = {r["i"]: r["T"]["err"]["bridge_core|pattern"][0] for r in rows[arr, y, w] if "T" in r}
                    ids = sorted(set(ex) & set(ey))
                    checks[f"{arr}: {x} = {y}, {w:g} K"] = {"n": len(ids), "identical": bool(ids) and all(ex[k] == ey[k] for k in ids),
                                                             "max_relative_difference": r4(max((abs(ex[k] - ey[k]) / max(abs(ey[k]), 1e-300) for k in ids), default=0.0))}
        out["self_checks"] = checks
    return out


def thresholds(step1):
    """每种宽度的门槛（13.9）：在均匀的 U 系列里，对每一种定法，找最稀的一种排法，使它和比它密的各种排法都通过。
    三种定法里幅数最少的那个门槛，就是这种宽度下做"一次只变一样"的排法；一种定法都没有门槛时用 U0.04，只看趋势。"""
    out = {}
    for w in WIDTHS:
        key = f"{w:g}"
        per = {}
        for v in VARIANTS:
            thr = None
            for a in U_SERIES:                                          # 从密到稀
                if a in step1 and (step1[a][key].get(v) or {}).get("verdict", {}).get("pattern"):
                    thr = a
                else:
                    break
            per[v] = thr
        found = [a for a in per.values() if a]
        arr = min(found, key=lambda a: len(ARR[a])) if found else None
        out[key] = {"per_variant": per, "arrangement": arr or FALLBACK_ARR, "interpretable": arr is not None,
                    "set_by": [v for v, a in per.items() if a == arr] if arr else []}
    return out


# ---------------------------------------------------------------- 第二步
def stage_step2(log=print):
    res = read_json(RESULTS, {})
    if "threshold" not in res or set(res.get("step1", {})) != set(ONLY):
        raise SystemExit("先跑 step1（要跑的各种排法都得在结果文件里）")
    thr = res["threshold"]
    cells = [(arr, name, gen, ana, WIDTHS) for arr in SNR_ARR if arr in ONLY for name, (gen, ana) in STEP2_SNR.items()]
    cells += [(arr, name, gen, ana, WIDTHS) for arr in STEP2_SNR_AS_IS_AT if arr in ONLY for name, (gen, ana) in STEP2_SNR_AS_IS.items()]
    for w in WIDTHS:
        arr = thr[f"{w:g}"]["arrangement"]
        if arr in ONLY:
            cells += [(arr, name, gen, ana, (w,)) for name, (gen, ana) in STEP2_NUISANCE.items()]
    global RESUME
    keep, RESUME = RESUME, True                                         # 配对差的基准是第一步的三格：从缓存里读，不重跑
    base = run_cells([(arr, v, *STEP1[v], WIDTHS) for arr in sorted({c[0] for c in cells}) for v in VARIANTS], log=lambda *_: None)
    RESUME = keep
    rows = run_cells(cells, log)
    out = {"snr": {}, "nuisance": {}}
    for (arr, name, w), r in rows.items():
        v = name.rsplit(", ", 1)[1]
        s = summarise(r, base=base[arr, v, w], base_name=v)
        s["verdict"] = verdicts(s)
        if name.startswith("G2, ") and (arr, f"G1, {v}", w) in rows and "T" in s:                 # 图内变形本身：G2 − G1（同一批样本；评审以后加的）
            s["T"]["paired_pattern_vs_g1"] = m14.paired([x for x in r if "failed" not in x and "T" in x], rows[arr, f"G1, {v}", w], "bridge_core|pattern")
        out["nuisance" if name in STEP2_NUISANCE else "snr"].setdefault(arr, {}).setdefault(f"{w:g}", {})[name] = s
    write_results("step2", out)


# ---------------------------------------------------------------- 事后的诊断（13.10；不是事先定的，只作描述）
SCAN_ARR = "U0.04"
SCAN_CUTOFFS = (85e-9, 115e-9, 210e-9, 290e-9, 400e-9)                   # 155 nm 在第一步里已经有


def stage_cutoffs(log=print):
    """固定的截止长度换成别的值会不会不同：U0.04、信噪比 45 和无噪声的参照，热化长度给真值。同一批样本，只作描述，不据此挑截止长度。"""
    cells = [(SCAN_ARR, f"{'reference, ' if ref else ''}cutoff {1e9 * c:.0f} nm", NOISELESS if ref else {}, dict(cutoff=c, **TRUE_HEALING), WIDTHS)
             for c in SCAN_CUTOFFS for ref in (False, True)]
    rows = run_cells(cells, log)
    global RESUME
    keep, RESUME = RESUME, True                                         # 155 nm 的两格从第一步的缓存里读
    rows.update(run_cells([(SCAN_ARR, n, *STEP1[n], WIDTHS) for n in ("cutoff 155 nm", "reference, cutoff 155 nm")], log=lambda *_: None))
    RESUME = keep
    out = {}
    for (arr, name, w), r in rows.items():
        sm = summarise(r)
        sm["verdict"] = verdicts(sm)
        out.setdefault(f"{w:g}", {})[name] = sm
    write_results("cutoff_scan", {"arrangement": SCAN_ARR, "cutoffs_nm": sorted([1e9 * c for c in SCAN_CUTOFFS] + [1e9 * CUTOFF_FIXED]), "cells": out})


EXTRA_WIDTHS = (0.05, 0.1)                                               # 事后加的两种局部转变宽度（13.10）
EXTRA_WIDTH_ARR = ("U0.04", "U0.08")


def stage_widths(log=print):
    """0.02 和 0.3 K 之间补两种宽度，只在 U0.04、U0.08 上做第一步的四格；判据不变（13.2）。同一批种子，所以是同一批 Tc 图。"""
    rows = run_cells([(arr, name, gen, ana, EXTRA_WIDTHS) for arr in EXTRA_WIDTH_ARR for name, (gen, ana) in STEP1.items()], log)
    out = {}
    for arr in EXTRA_WIDTH_ARR:
        for w in EXTRA_WIDTHS:
            cell = {name: summarise(rows[arr, name, w], base=rows.get((arr, BASE_OF.get(name), w)), base_name=BASE_OF.get(name)) for name in STEP1}
            for name in cell:
                cell[name]["verdict"] = verdicts(cell[name])
            out.setdefault(arr, {})[f"{w:g}"] = cell
    write_results("extra_widths", {"widths_K": list(EXTRA_WIDTHS), "arrangements": list(EXTRA_WIDTH_ARR), "cells": out})


# ---------------------------------------------------------------- 评审以后加的：像素级的宽度（只作描述）
def _fwhm(temps, y):
    """从最大值向两侧找第一次降到半高以下的位置（线性插值）；有一侧在温度表里找不到就返回 None。"""
    y = np.asarray(y, float)
    k, lo, hi = int(np.argmax(y)), None, None
    half = y[k] / 2
    for j in range(k, 0, -1):
        if y[j - 1] < half <= y[j]:
            lo = temps[j - 1] + (half - y[j - 1]) / (y[j] - y[j - 1]) * (temps[j] - temps[j - 1])
            break
    for j in range(k, len(temps) - 1):
        if y[j + 1] < half <= y[j]:
            hi = temps[j] + (y[j] - half) / (y[j] - y[j + 1]) * (temps[j + 1] - temps[j])
            break
    return None if lo is None or hi is None else float(hi - lo)


def stage_pixelwidth(log=print):
    """针尖在窄桥中心时，无噪声的信号随温度的曲线的半高全宽（主温度表上，线性插值）。实验上"取一个像素、温度密排"量到的是这个量，
    它比每个点自己的响应宽（约 3.53 w），因为一个像素的信号混着周围热化长度以内各处的响应，而各处的转变温度不同。
    评审以后加的，只作描述：给对照表添一列"实验上量得到的宽度"。合成的 Tc 分布是 ASSUMED，真实器件上各处的 Tc 差得更多时这个量更宽。"""
    cfg = cfg_master()
    bench = m6.Bench(cfg)
    core = bench.reg["bridge_core"]
    ny, nx = core.shape
    x, y = (np.arange(nx) + 0.5) * bench.h, (np.arange(ny) + 0.5) * bench.h
    idx = np.argwhere(core)
    iy, ix = idx[int(np.argmin((x[idx[:, 1]] - bench.xc) ** 2 + (y[idx[:, 0]] - bench.yc) ** 2))]
    out = {}
    for w in sorted(set(WIDTHS) | set(EXTRA_WIDTHS)):
        d = dataset(w)
        temps = np.asarray(d["temperatures"], float)
        got = [_fwhm(temps, d["stack"][i][:, iy, ix]) for i in range(len(d["tc"]))]
        ok = np.array([v for v in got if v is not None])
        out[f"{w:g}"] = {"local_fwhm_K": r4(2 * np.log(3 + 2 * np.sqrt(2)) * w), "n": len(got), "not_measurable": len(got) - len(ok),
                         **({"median_K": r4(float(np.median(ok))), "q10_K": r4(float(np.percentile(ok, 10))), "q90_K": r4(float(np.percentile(ok, 90))),
                             "min_K": r4(float(ok.min())), "max_K": r4(float(ok.max()))} if len(ok) else {})}
        log(f"宽度 {w:g} K：每个点自己的半高全宽 {out[f'{w:g}']['local_fwhm_K']:.3f} K；窄桥中心一个像素 "
            + (f"中位数 {np.median(ok):.3f} K（{ok.min():.3f}–{ok.max():.3f}）" if len(ok) else "—") + f"；温度表里量不出的 {len(got) - len(ok)}/{len(got)}")
    write_results("pixel_width", {"note": "评审以后加的，只作描述。无噪声；针尖在窄桥中心（模型格点）；主温度表（6.70–8.63 K，7.79–8.57 K 之间每 0.02 K 一个点）上线性插值",
                                  "pixel_index_yx": [int(iy), int(ix)], "temperature_range_K": [float(MASTER[0]), float(MASTER[-1])], "per_width": out})


# ---------------------------------------------------------------- 表格
LABEL = {"as-is": "照原样", "cutoff 155 nm": "固定 155 nm", "rule 20 mK": "容差 20 mK 的规则", "reference, cutoff 155 nm": "无噪声的参照，固定 155 nm"}
EXTRA_LABEL = {
    "as-is": "照原样（容差随间隔变，热化长度从信号里估）",
    "as-is, true healing": "照原样，热化长度给真值",
    "as-is, wrong bridge width": "照原样，给错桥宽（0.3 μm）",
    "reference, as-is": "无噪声的参照，照原样分析（A 部分的做法）",
    "cutoff 155 nm": "固定 155 nm（热化长度给真值）",
    "cutoff 155 nm, estimated healing": "固定 155 nm，热化长度从信号里估",
    "cutoff 155 nm, healing 0.5 um": "固定 155 nm，热化长度给成 0.5 μm",
    "cutoff 155 nm, wrong bridge width": "固定 155 nm，给错桥宽（0.3 μm）",
    "reference, cutoff 155 nm": "无噪声的参照，固定 155 nm（热化长度给真值）",
    "reference, cutoff 155 nm, estimated healing": "无噪声的参照，固定 155 nm，热化长度从信号里估",
    "rule 20 mK": "容差 20 mK 的规则（热化长度给真值）",
    "rule 20 mK, estimated healing": "容差 20 mK 的规则，热化长度从信号里估",
    "rule 20 mK, healing 0.5 um": "容差 20 mK 的规则，热化长度给成 0.5 μm",
}
NUISANCE_LABEL = {"tau 2.5": "锁相时间常数 2.5 个像素", "pixel 100 nm": "实际像素 100 nm（每个名义像素上的噪声不变）", "gain 5%": "逐幅的增益起伏 5%",
                  "G1": "各幅图漂 ±1 μm，在形貌上对齐", "G2": "同上，再加一幅图之内的变形"}
SNR_LIST = [("snr 15", 15.0), ("snr 26", 45 / np.sqrt(3)), (None, 45.0), ("snr 78", 45 * np.sqrt(3)), ("snr 135", 135.0)]


def _q(cell, region="bridge_core", kind="pattern"):
    return (((cell or {}).get("T") or {}).get(kind + "_ratio") or {}).get(region)


def _cell(cell, region="bridge_core", kind="pattern"):
    """比值 [5%, 95%] 和通过与否（失败的样本超过一成的格子不算通过）；有失败的样本时注明。"""
    q = _q(cell, region, kind)
    if not q:
        return "—"
    out = f"{q['ratio']:.2f} [{q['lo']:.2f}, {q['hi']:.2f}] {'通过' if passes(cell, region, kind) else '不'}"
    return out + (f"（失败 {cell['failed']}/{cell['n']}）" if cell.get("failed") else "")


def _num(v, nd=0):
    return "—" if v is None else f"{v:.{nd}f}"


def _pct(v):
    return "—" if v is None else f"{100 * v:.0f}%"


def _pd(cell):
    d = (((cell or {}).get("T") or {}).get("paired_pattern_vs_base") or {}).get("bridge_core")
    return "—" if not d else f"{d['diff_mK']:+.0f} [{d['lo_mK']:+.0f}, {d['hi_mK']:+.0f}]"


def _time_units(arr, snr):
    return len(ARR[arr]) * (snr / 45.0) ** 2


def stage_tables():
    res = read_json(RESULTS, None)
    if not res or "step1" not in res:
        raise SystemExit("先跑 step1")
    s1, st, wk = res["step1"], res["settings"], [f"{w:g}" for w in WIDTHS]
    P = print
    P("# M14 的 B 部分：表格\n")
    P(f"由 `scripts/run_m14b.py tables` 生成，数值在 `{RESULTS.name}`。合成数据（SYNTHETIC）；各档取值是 ASSUMED（`docs/assumptions.md` 第 12、13 节）。")
    P(f"样本 {st['n']} 个（种子 {st['sample_seeds'][0]}–{st['sample_seeds'][1]}）。三个数一组的，依次是局部转变宽度 {' / '.join(wk)} K。")
    P("\"比值\"= 窄桥内部（不含缺陷影响区）Tc 图去掉整体偏移以后的方均根误差 / 真的 Tc 在那里自己的起伏；处处相同的图得 1。")
    P("方括号里是对样本做自助法的 5%–95%；上端小于 1、失败的样本不超过一成，记\"通过\"（13.2、13.9）。")
    P("\"固定 155 nm\"、\"容差 20 mK 的规则\"和无噪声的参照都把热化长度当作已知（给的是合成薄膜的真值 0.862 μm）；\"照原样\"从信号里估。\n")
    P("## 温度的排法\n")
    P("\"看得见的信噪比\"= 这种排法自己的各幅图上的最大信号 / 每个名义像素上的噪声（中位数）；名义的信噪比 45 是对 53 个温度的主表算的。\n")
    P("| 排法 | 幅数 | 间隔的中位数 (K) | 最小–最大 (K) | 范围 (K) | 默认设置出不出 Tc 图 | 看得见的信噪比 |")
    P("|---|---|---|---|---|---|---|")
    for name, a in st["arrangements"].items():
        vis = " / ".join(_num((s1.get(name, {}).get(w, {}).get("as-is") or {}).get("visible_snr_median"), 0) for w in wk)
        P(f"| {name} | {a['n']} | {a['step_median_K']:.2f} | {a['step_min_K']:.2f}–{a['step_max_K']:.2f} | {a['temperatures_K'][0]:.2f}–{a['temperatures_K'][-1]:.2f} | "
          f"{'出' if a['auto_mode'] == 'tc' else '不出（这里强制出）'} | {vis} |")
    spread = s1[next(iter(s1))][wk[0]]["as-is"]["T"]["truth_spread_mK"]
    P(f"\n真的 Tc 自己的起伏（方均根，mK）：窄桥内部 {_num(spread['bridge_core'], 1)}，含缺陷影响区 {_num(spread['bridge_core_all'], 1)}，窄桥两端 {_num(spread['bridge_ends'], 1)}，展宽段 {_num(spread['taper'], 1)}。")
    names = tuple(STEP1)
    for w in wk:
        P(f"\n## 第一步，局部转变宽度 {w} K（信噪比 45）：比值\n")
        P("| 排法 | 幅数 | " + " | ".join(LABEL[n] for n in names) + " |")
        P("|---|---|" + "---|" * len(names))
        for arr in s1:
            P(f"| {arr} | {len(ARR[arr])} | " + " | ".join(_cell(s1[arr][w].get(n)) for n in names) + " |")
    P("\n## 第一步：哪些排法通过\n")
    P(f"\"更严的一档\"是比值的区间上端不超过 {STRICT:g}（另报，不是判据）。\n")
    P("| 宽度 (K) | 分析的给法 | 通过的排法 | 其中过更严一档的 | 含缺陷影响区也通过的 |")
    P("|---|---|---|---|---|")
    got = lambda w, n, key: "、".join(a for a in s1 if (s1[a][w].get(n) or {}).get("verdict", {}).get(key)) or "没有"
    for w in wk:
        for n in names:
            P(f"| {w} | {LABEL[n]} | {got(w, n, 'pattern')} | {got(w, n, 'pattern_strict')} | {got(w, n, 'pattern_with_defects')} |")
    thr = res.get("threshold") or {}
    if thr:
        P("\n## 门槛（13.9）\n")
        P("均匀的 U 系列里最稀的一种排法，使它和比它密的各种排法都通过；V、P 两个系列不参加，见上表。\n")
        P("| 宽度 (K) | " + " | ".join(LABEL[v] for v in VARIANTS) + " | 第二步\"一次只变一样\"用的排法 |")
        P("|---|" + "---|" * (len(VARIANTS) + 1))
        for w in wk:
            t = thr[w]
            P(f"| {w} | " + " | ".join(t["per_variant"][v] or "没有" for v in VARIANTS) + f" | {t['arrangement']}" + ("" if t["interpretable"] else "（没有门槛：图出不来，只看趋势）") + " |")
    P("\n## 第一步：别的量（三种宽度）\n")
    P("\"逐样本的比值\"是每个样本各算一个比值以后的中位数；\"斜率\"是 Tc 图对真值的回归斜率（各样本合起来算；0 是平的图，1 是幅度对）。这两样是跑完以后加的（13.10），不是判据。")
    for n in names:
        P(f"\n### {LABEL[n]}\n")
        P("| 排法 | 含缺陷影响区的比值 | 不去偏移的比值 | 整体偏移的中位数 (mK) | 偏移在样本间的标准差 (mK) | 相关系数 | 斜率 | 逐样本的比值（中位数） | 截止长度的中位数 (nm) | 热化长度的中位数 (μm；含退回假设值的样本) | 热化长度是估出来的样本 "
          "| 只算估出来的样本的中位数 (μm) | 规则没达到容差的样本 | Tc 落在第一幅或最后一幅上的像素 | 有报警的样本 |")
        P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for arr in s1:
            c = [s1[arr][w].get(n, {}) for w in wk]
            t = [x.get("T") or {} for x in c]
            g = lambda f: " / ".join(f(x) for x in t)
            P(f"| {arr} | " + " / ".join((f"{_q(x, 'bridge_core_all')['ratio']:.2f}" if _q(x, 'bridge_core_all') else "—") for x in c) + " | "
              + " / ".join((f"{_q(x, kind='total')['ratio']:.2f}" if _q(x, kind='total') else "—") for x in c) + " | "
              + g(lambda x: _num((x.get("offset_median_mK") or {}).get("bridge_core"))) + " | " + g(lambda x: _num((x.get("offset_sd_mK") or {}).get("bridge_core"))) + " | "
              + g(lambda x: _num((x.get("correlation") or {}).get("bridge_core"), 2)) + " | " + g(lambda x: _num((x.get("slope") or {}).get("bridge_core"), 2)) + " | "
              + g(lambda x: _num(((x.get("per_sample_ratio") or {}).get("bridge_core") or {}).get("median"), 2)) + " | " + g(lambda x: _num(x.get("cutoff_nm_median"))) + " | "
              + g(lambda x: _num(x.get("healing_um_median"), 2)) + " | " + g(lambda x: _pct(x.get("healing_estimated_share"))) + " | "
              + g(lambda x: _num((x.get("healing_um_estimated_only") or {}).get("median"), 2)) + " | "
              + g(lambda x: _pct(x.get("rule_not_met_share"))) + " | " + g(lambda x: _pct((x.get("edge_share") or {}).get("bridge_core"))) + " | " + g(lambda x: _pct(x.get("flagged_share"))) + " |")
    P("\n## 第一步：窄桥两端和展宽段（13.2 要另报的；三种宽度）\n")
    P("每格：比值；相关系数。这两个区域不是判据。评审以后补进表里的（数在第一步时已经算了）。\n")
    for region, lab in (("bridge_ends", "窄桥两端"), ("taper", "展宽段")):
        P(f"\n### {lab}\n")
        P("| 排法 | " + " | ".join(LABEL[n] for n in names) + " |")
        P("|---|" + "---|" * len(names))
        for arr in s1:
            row = []
            for n in names:
                c = [s1[arr][w].get(n, {}) for w in wk]
                row.append(" / ".join((f"{_q(x, region)['ratio']:.2f}" if _q(x, region) else "—") for x in c) + "；"
                           + " / ".join(_num((((x.get("T") or {}).get("correlation")) or {}).get(region), 2) for x in c))
            P(f"| {arr} | " + " | ".join(row) + " |")
    P("\n## 第一步：逐幅读法（照原样的设置，`mode=\"frames\"`；窄桥内部）\n")
    P("区间是\"灵敏度最大的那幅图的前一幅到后一幅\"：排得越密区间越窄，盖住的比例在不同排法之间不能直接比。\n")
    P("| 排法 | 区间盖住真值的比例 | 读得出的像素的比例 | 灵敏度最大那幅图的温度的方均根误差 (mK) | 它的下限：真值到最近一幅的距离 (mK) |")
    P("|---|---|---|---|---|")
    for arr in s1:
        f = [(s1[arr][w]["as-is"].get("F") or {}) for w in wk]
        g = lambda key, pct=False: " / ".join("—" if (x.get(key) or {}).get("bridge_core") is None else (f"{100 * x[key]['bridge_core']:.0f}%" if pct else f"{x[key]['bridge_core']:.0f}") for x in f)
        P(f"| {arr} | {g('interval_covers_truth', True)} | {g('clear_share', True)} | {g('peak_frame_rmse_mK')} | {g('nearest_frame_floor_mK')} |")
    P("\n## 第一步：只在 U0.04 和 P7 上多做的几格（三种宽度）\n")
    P("配对差是\"这一格 − 基准\"的去偏移的方均根误差；基准是同一种定法的第一步那一格（无噪声的参照相对带噪声的同一种给法）。\n")
    P("| 排法 | 哪一格 | 比值 | 截止长度的中位数 (nm) | 热化长度的中位数 (μm) | 相对基准的配对差 (mK) [5%, 95%] |")
    P("|---|---|---|---|---|---|")
    for arr in STEP1_EXTRA_AT:
        if arr not in s1:
            continue
        for n, lab in EXTRA_LABEL.items():
            c = [s1[arr][w].get(n) for w in wk]
            if not any(c):
                continue
            t = [((x or {}).get("T") or {}) for x in c]
            P(f"| {arr} | {lab} | " + " / ".join(_cell(x) for x in c) + " | " + " / ".join(_num(x.get("cutoff_nm_median")) for x in t) + " | "
              + " / ".join(_num(x.get("healing_um_median"), 2) for x in t) + " | " + " / ".join(_pd(x) for x in c) + " |")
    j = res.get("judgements") or {}
    if j:
        P("\n## 事先定的判断（13.4，按 13.9 修订）\n")
        a = j.get("a_part_reference")
        if a:
            per = a["per_width"]
            P("判断 2（P7，无噪声的参照）：\n")
            P("- (a) 截止长度的选法有没有贡献。比值：照原样分析 " + " / ".join(_num(per[w]["reference_as_is"], 2) for w in wk)
              + "；只把截止长度固定成 155 nm（热化长度同样从信号里估）" + " / ".join(_num(per[w]["reference_cutoff_155nm_estimated_healing"], 2) for w in wk)
              + f"。小一半以上的宽度有 {sum(per[w]['a_cutoff_contributes'] for w in wk)} 种（要 2 种）。")
            P("- (b) 没有噪声时七个温度够不够（固定 155 nm、热化长度已知的参照自己过不过 13.2）：" + " / ".join("过" if per[w]["b_seven_temperatures_enough_without_noise"] else "不过" for w in wk) + "。")
            fmt = lambda d: "—" if not d else f"{d['diff_mK']:+.0f} [{d['lo_mK']:+.0f}, {d['hi_mK']:+.0f}]"
            P("- (c) 噪声和信号链有没有影响（固定 155 nm：无噪声的参照 − 带噪声的，配对差 mK）：" + " / ".join(fmt(per[w]["reference_minus_noisy_cutoff_155nm"]) for w in wk)
              + "；区间上端小于 0 的：" + ("、".join(f"{w} K" for w in wk if per[w]["c_noise_matters"]) or "没有") + "。")
        if j.get("p7_suggestion"):
            P("\n判断 3（P7 上要不要提出显式的给法；看的是热化长度照默认从信号里估的那一格，真实数据上做得到的就是这种；条件：三种宽度都比照原样好，并且它自己在 P7 上通过 13.2）：\n")
        for v, d in (j.get("p7_suggestion") or {}).items():
            pv = d["paired_vs_as_is"]
            verdict = ("在 " + "、".join(d["suggest_for_widths"]) + " K 上满足条件") if d["suggest_for_widths"] else (
                "比照原样好，但图仍然出不来，不建议" if d["better_than_as_is_at_all_widths"] else "不满足条件，不建议")
            P(f"- {LABEL[v]}：相对照原样的配对差 (mK) " + " / ".join(("—" if not pv[w] else f"{pv[w]['diff_mK']:+.0f} [{pv[w]['lo_mK']:+.0f}, {pv[w]['hi_mK']:+.0f}]") for w in wk)
              + "；它自己通过的宽度：" + ("、".join(d["passes_at_widths"]) + " K" if d["passes_at_widths"] else "没有") + f"。{verdict}。")
        if j.get("self_checks"):
            P("\n自检（应当是同一个计算的两格，逐样本比）：" + "；".join(f"{k}：{'逐位相同' if c['identical'] else '不同，最大相对差 ' + format(c['max_relative_difference'], '.2g')}（{c['n']} 个样本）"
                                                    for k, c in j["self_checks"].items()) + "。")
    ew = res.get("extra_widths")
    if ew:
        P("\n## 事后加的：0.02 和 0.3 K 之间的两种宽度（13.10；信噪比 45，比值）\n")
        P("跑完第一步以后加的，跑之前写进了规程；判据不变。0.02 和 0.3 K 两行是第一步的结果，抄在这里对照。\n")
        P("| 排法 | 局部转变宽度 (K) | 响应的半高全宽 (K) | " + " | ".join(LABEL[n] for n in names) + " |")
        P("|---|---|---|" + "---|" * len(names))
        for arr in ew["arrangements"]:
            for w in sorted([0.02, 0.3] + list(ew["widths_K"])):
                block = ew["cells"][arr].get(f"{w:g}") or (s1.get(arr) or {}).get(f"{w:g}") or {}
                P(f"| {arr} | {w:g} | {3.525 * w:.2f} | " + " | ".join(_cell(block.get(n)) for n in names) + " |")
    pw = res.get("pixel_width")
    if pw:
        P("\n## 评审以后加的：窄桥中心一个像素上量到的宽度（只作描述）\n")
        P("无噪声的信号随温度的曲线的半高全宽，针尖在窄桥中心；40 个样本。实验上\"取一个像素、温度密排\"量到的是这个量，不是每个点自己的宽度。"
          f"温度表只到 {pw['temperature_range_K'][0]:.2f}–{pw['temperature_range_K'][1]:.2f} K，半高的位置落在表外的样本量不出来。\n")
        P("| 局部转变宽度 (K) | 每个点自己的半高全宽 (K) | 一个像素上量到的：中位数 (K) | 10%–90% (K) | 最小–最大 (K) | 量不出来的样本 |")
        P("|---|---|---|---|---|---|")
        for w, d in sorted(pw["per_width"].items(), key=lambda kv: float(kv[0])):
            have = "median_K" in d
            P(f"| {w} | {d['local_fwhm_K']:.2f} | " + (f"{d['median_K']:.2f} | {d['q10_K']:.2f}–{d['q90_K']:.2f} | {d['min_K']:.2f}–{d['max_K']:.2f}" if have else "— | — | —")
              + f" | {d['not_measurable']}/{d['n']} |")
    cs = res.get("cutoff_scan")
    if cs:
        P(f"\n## 事后的诊断：固定的截止长度换成别的值（{cs['arrangement']}，热化长度给真值；13.10）\n")
        P("同一批样本，跑完第一步以后加的，只作描述，不据此挑截止长度。每格：比值 [5%, 95%]；斜率。\n")
        P("| 截止长度 (nm) | " + " | ".join(f"信噪比 45，{w} K" for w in wk) + " | " + " | ".join(f"无噪声的参照，{w} K" for w in wk) + " |")
        P("|---|" + "---|" * (2 * len(wk)))
        for c in cs["cutoffs_nm"]:
            row = []
            for ref in ("", "reference, "):
                for w in wk:
                    x = cs["cells"][w].get(f"{ref}cutoff {c:.0f} nm")
                    row.append(f"{_cell(x)}；{_num((((x or {}).get('T') or {}).get('slope') or {}).get('bridge_core'), 2)}")
            P(f"| {c:.0f} | " + " | ".join(row) + " |")
    s2 = res.get("step2")
    if not s2:
        return
    for v in EXPLICIT:
        for w in wk:
            P(f"\n## 第二步，{LABEL[v]}，局部转变宽度 {w} K：比值随信噪比\n")
            P("括号里是总时间的相对值（幅数 × (信噪比 / 45)²；时间模型一，不算换温度的开销）。\n")
            P("| 排法 | 幅数 | " + " | ".join(f"信噪比 {val:.0f}" for _, val in SNR_LIST) + " |")
            P("|---|---|" + "---|" * len(SNR_LIST))
            for arr in SNR_ARR:
                if arr not in s2["snr"]:
                    continue
                cells = [(s1[arr][w].get(v) if key is None else s2["snr"][arr][w].get(f"{key}, {v}")) for key, _ in SNR_LIST]
                P(f"| {arr} | {len(ARR[arr])} | " + " | ".join(f"{_cell(c)}（{_time_units(arr, val):.1f}）" for c, (_, val) in zip(cells, SNR_LIST)) + " |")
    for arr in STEP2_SNR_AS_IS_AT:
        if arr not in s2["snr"]:
            continue
        P(f"\n## 第二步，照原样（默认设置），{arr}：比值随信噪比\n")
        P("| 宽度 (K) | " + " | ".join(f"信噪比 {val:.0f}" for _, val in SNR_LIST) + " |")
        P("|---|" + "---|" * len(SNR_LIST))
        for w in wk:
            cells = [(s1[arr][w].get("as-is") if key is None else s2["snr"][arr][w].get(f"{key}, as-is")) for key, _ in SNR_LIST]
            P(f"| {w} | " + " | ".join(_cell(c) for c in cells) + " |")
    P("\n## 第二步：门槛排法上一次只变一样\n")
    P("每一格：比值；配对差 (mK) [5%, 95%]（相对同一种定法在第一步的结果，用两边都有的样本）。没有门槛的宽度用 U0.04，那里图本来就出不来，只看趋势。")
    P(f"后两样（要在形貌上对齐的）只用前 {N_ALIGN} 个样本。\n")
    P("| 宽度 (K) | 排法 | 变了什么 | " + " | ".join(LABEL[v] for v in VARIANTS) + " |")
    P("|---|---|---|" + "---|" * len(VARIANTS))
    for w in wk:
        arr = (thr.get(w) or {}).get("arrangement")
        block = (s2["nuisance"].get(arr) or {}).get(w) or {}
        note = "" if (thr.get(w) or {}).get("interpretable") else "（只看趋势）"
        P(f"| {w} | {arr}{note} | （第一步的结果） | " + " | ".join(_cell(s1[arr][w].get(v)) if arr in s1 else "—" for v in VARIANTS) + " |")
        for key, lab in NUISANCE_LABEL.items():
            P(f"| {w} | {arr}{note} | {lab} | " + " | ".join(f"{_cell(block.get(f'{key}, {v}'))}；{_pd(block.get(f'{key}, {v}'))}" for v in VARIANTS) + " |")
        common = lambda v: ((((block.get(f"G1, {v}") or {}).get("T") or {}).get("base_ratio_common")) or {}).get("bridge_core")
        if any(common(v) for v in VARIANTS):
            P(f"| {w} | {arr}{note} | （第一步的结果，只算后两样用的那 {N_ALIGN} 个样本；评审以后加的） | "
              + " | ".join((f"{common(v)['ratio']:.2f} [{common(v)['lo']:.2f}, {common(v)['hi']:.2f}]" if common(v) else "—") for v in VARIANTS) + " |")
        g21 = lambda v: (((block.get(f"G2, {v}") or {}).get("T") or {}).get("paired_pattern_vs_g1"))
        if any(g21(v) for v in VARIANTS):
            P(f"| {w} | {arr}{note} | （图内变形本身：加了变形的一行减只漂移对齐的一行，配对差 mK；评审以后加的） | "
              + " | ".join((f"{g21(v)['diff_mK']:+.0f} [{g21(v)['lo_mK']:+.0f}, {g21(v)['hi_mK']:+.0f}]" if g21(v) else "—") for v in VARIANTS) + " |")
    fails = [(arr, w, n, c["failed"], c["n"]) for arr in s1 for w in wk for n, c in s1[arr][w].items() if c.get("failed")]
    fails += [(arr, w, n, c["failed"], c["n"]) for part in ("snr", "nuisance") for arr in s2[part] for w in s2[part][arr] for n, c in s2[part][arr][w].items() if c.get("failed")]
    P("\n失败的样本：" + ("没有。" if not fails else "；".join(f"{arr}、{w} K、{n}：{k}/{tot}" for arr, w, n, k, tot in fails) + "。"))


# ---------------------------------------------------------------- 图
# 颜色按 dataviz 的默认调色板的固定顺序取（浅色底上用校验脚本查过：色觉障碍下相邻两色分得开）；每个系列另配不同的标记形状，
# 数值在 m14b_tables.md 里都有（对比度不够的几种颜色靠这两样补）
INK, INK2, GRIDC = "#191919", "#666666", "#e3e3e3"
SERIES = {"as-is": ("#257de0", "o", "as-is: default settings (rule tolerance = 0.5 x median step, healing length estimated)"),
          "cutoff 155 nm": ("#f47230", "s", "fixed cutoff 155 nm, healing length given"),
          "rule 20 mK": ("#00b894", "^", "stability rule with 20 mK tolerance, healing length given"),
          "reference, cutoff 155 nm": (INK2, "D", "noise-free reference (cutoff 155 nm, healing length given)")}
SHORT = {"cutoff 155 nm": "fixed cutoff 155 nm", "rule 20 mK": "rule, 20 mK tolerance"}
ARR_STYLE = {"U0.04": ("#257de0", "o"), "U0.08": ("#f47230", "s"), "U0.12": ("#00b894", "^"), "U0.24": ("#f2a600", "v"), "P7": ("#ee7fac", "D"), "V0.24": ("#008a17", "P")}


def _axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRIDC)
    ax.tick_params(colors=INK2, labelsize=8, length=3)
    ax.grid(axis="y", color=GRIDC, linewidth=0.6)
    ax.set_axisbelow(True)


def stage_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    res = read_json(RESULTS, None)
    if not res or "step1" not in res:
        raise SystemExit("先跑 step1")
    s1, wk = res["step1"], [f"{w:g}" for w in WIDTHS]
    arrs = [a for a in ARR if a in s1]
    yt = FuncFormatter(lambda v, _: f"{v:g}")
    OUT_FIG.mkdir(parents=True, exist_ok=True)

    def ylog(ax, lo, hi):
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        ax.yaxis.set_major_locator(FixedLocator([t for t in (0.25, 0.5, 1, 2, 4, 8, 16) if lo <= t <= hi]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(yt)
        ax.axhline(1.0, color=INK, linewidth=1.0, zorder=1)

    # 图 1：排法 × 宽度（信噪比 45）
    vals = [q[k] for a in arrs for w in wk for n in SERIES if (q := _q(s1[a][w].get(n))) for k in ("lo", "hi")]
    lo, hi = min(0.45, max(0.2, 0.8 * min(vals))), min(20.0, 1.25 * max(vals))
    fig, axes = plt.subplots(3, 1, figsize=(max(9.2, 0.95 * len(arrs)), 8.8), sharex=True)
    for ax, w in zip(axes, wk):
        _axes(ax)
        ylog(ax, lo, hi)
        for k, (name, (color, marker, lab)) in enumerate(SERIES.items()):
            xs, ys, el, eh = [], [], [], []
            for j, a in enumerate(arrs):
                q = _q(s1[a][w].get(name))
                if q:
                    xs.append(j + 0.2 * (k - 1.5)); ys.append(q["ratio"]); el.append(q["ratio"] - q["lo"]); eh.append(q["hi"] - q["ratio"])
            ax.errorbar(xs, ys, yerr=[el, eh], fmt=marker, color=color, markersize=5.5, markeredgecolor="white", markeredgewidth=0.6, elinewidth=1.0, capsize=0,
                        label=lab, zorder=3, clip_on=False)
        for j in range(1, len(arrs)):
            if arrs[j][0] != arrs[j - 1][0]:
                ax.axvline(j - 0.5, color=GRIDC, linewidth=0.8)
        ax.set_title(f"local transition width {w} K", fontsize=9, color=INK, loc="left")
        ax.set_ylabel("pattern error / true spread\n(1 = flat map)", fontsize=8, color=INK2)
    axes[-1].set_xticks(range(len(arrs)))
    axes[-1].set_xticklabels([f"{a}\n{len(ARR[a])} frames" for a in arrs], fontsize=7.5, color=INK2)
    axes[-1].set_xlim(-0.6, len(arrs) - 0.4)
    axes[0].legend(fontsize=7.5, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.45), labelcolor=INK2)
    fig.suptitle("M14 part B: does the Tc map come out? Bridge interior, SNR 45 (SYNTHETIC; settings ASSUMED).\n"
                 "Below the line = better than a flat map; bars = 5-95% over samples",
                 fontsize=8.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT_FIG / f"{TAG}m14b_temperatures.png", dpi=150)
    plt.close(fig)
    print(f"图：{OUT_FIG / f'{TAG}m14b_temperatures.png'}")

    # 图 2：比值随信噪比（两种显式的定法 × 三种宽度）
    s2 = res.get("step2")
    if not s2:
        return
    snrs = SNR_LIST
    cell = lambda a, w, v, key: s1[a][w].get(v) if key is None else ((s2["snr"].get(a) or {}).get(w) or {}).get(f"{key}, {v}")
    vals = [q["ratio"] for a in SNR_ARR if a in s1 for w in wk for v in EXPLICIT for key, _ in snrs if (q := _q(cell(a, w, v, key)))]
    lo, hi = min(0.45, max(0.2, 0.8 * min(vals))), min(20.0, 1.25 * max(vals))
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.8), sharex=True, sharey=True)
    for r, v in enumerate(EXPLICIT):
        for c, w in enumerate(wk):
            ax = axes[r][c]
            _axes(ax)
            ylog(ax, lo, hi)
            ax.set_xscale("log")
            for a in SNR_ARR:
                if a not in s1:
                    continue
                pts = [(val, q["ratio"]) for key, val in snrs if (q := _q(cell(a, w, v, key)))]
                if pts:
                    color, marker = ARR_STYLE[a]
                    ax.plot(*zip(*pts), marker=marker, color=color, linewidth=1.6, markersize=5.5, markeredgecolor="white", markeredgewidth=0.6, label=f"{a} ({len(ARR[a])} frames)", zorder=3)
            ax.set_title(f"{SHORT[v]} (healing length given); width {w} K", fontsize=8, color=INK, loc="left")
            ax.xaxis.set_major_locator(FixedLocator([val for _, val in snrs]))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}"))
            if r == 1:
                ax.set_xlabel("signal-to-noise ratio per frame (45 = base cell)", fontsize=8, color=INK2)
            if c == 0:
                ax.set_ylabel("pattern error / true spread\n(1 = flat map)", fontsize=8, color=INK2)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7.5, frameon=False, ncol=6, loc="upper left", bbox_to_anchor=(0.01, 0.955), labelcolor=INK2)
    fig.suptitle("M14 part B: Tc-map error against per-frame SNR, bridge interior (SYNTHETIC; settings ASSUMED). Below the line = better than a flat map",
                 fontsize=8.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT_FIG / f"{TAG}m14b_snr.png", dpi=150)
    plt.close(fig)
    print(f"图：{OUT_FIG / f'{TAG}m14b_snr.png'}")


def stage_data(log=print):
    for w in WIDTHS:
        t0 = time.time()
        d = dataset(w)
        log(f"宽度 {w:g} K：{len(d['tc'])} 个样本，{d['stack'].shape[1]} 个温度（{time.time() - t0:.0f} s）")


if __name__ == "__main__":
    stages = {"data": stage_data, "step1": stage_step1, "step2": stage_step2, "cutoffs": stage_cutoffs, "widths": stage_widths, "pixelwidth": stage_pixelwidth,
              "tables": stage_tables, "figure": stage_figure}
    if STAGE == "all":
        for _name in ("data", "step1", "step2", "figure"):
            print(f"=== {_name}", flush=True)
            stages[_name]()
    elif STAGE not in stages:
        raise SystemExit(f"不认识的阶段 {STAGE!r}；可用的：all、{'、'.join(stages)}")
    else:
        stages[STAGE]()

#!/usr/bin/env python
"""M11 入口：正则化的权重 p = |j|^q（q = 2、1、0.5、0）的比较。

规程写在 docs/phase3_plan.md 的 M11 一节，是看结果之前定的；本脚本里没有可调的量。每个候选走一遍不改动的 M7 管线
（`run_m7.analyse`：从数据估噪声、白化、冻结的稳定性规则和容差、同一组截止长度），同样的样本、同样的噪声，配对比较。
两种分布：原来的合成数据；压力分布（ASSUMED，`synth.make_sample(stress=True)`：各单元的灵敏度另乘 (|j|²)^(−β/2)）。

用法：
  python scripts/run_m11.py select   选择集（两种分布各 50 个样本）上比较四个候选，按写死的三步定下权重，
                                     写 reports/phase3/m11_selection.json
  python scripts/run_m11.py test     新的测试集（两种分布各 100 个）上评估，对照验收标准，写 reports/phase3/m11_test.json。
                                     要先跑 select；选择记进 docs/decisions.md 以后才跑这一步
  python scripts/run_m11.py tables   两个结果文件里的数排成表格（Markdown，打印到屏幕）
  python scripts/run_m11.py figure   画 figures/phase3/m11_regulariser.png
  python scripts/run_m11.py diag     事后的诊断（Markdown，打印到屏幕；看了测试集的结果以后加的，不参加选择和验收）：各截止长度固定时的误差、
                                     信噪比 10 时差别来自哪些样本。读 data/wp4/m11_cache/ 里测试集的逐样本结果，要先跑过 test
  加 --quick：每组 8 个样本，结果写到 data/wp4/quick/，只为走通流程和量时间。
  加 --resume：每个条件算完都存在 data/wp4/m11_cache/ 里；中途断了，加这个选项重跑时已算完的条件直接读（代码改过就不要用）。
  select 的结果已经冻结（D93）：结果文件已有时 select 拒绝重跑，除非加 --force。
只用本机 CPU（4 个进程）；不需要 PyTorch。默认的权重（|j|²）和入库的 M1–M9 结果都不动。
"""
import os
import sys

STAGE = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "select"
if STAGE in ("select", "test"):                       # 按样本并行，每个进程只用一个线程
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import pickle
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
from scipy.ndimage import distance_transform_edt

import run_m6 as m6
import run_m7 as m7                                    # analyse、make_noisy、rule、tally_of 都沿用 M7 的，不改
from boson.inverse import baselines as bl
from boson.inverse import selfcal as sc
from boson.inverse import synth

QUICK = m6.QUICK
RESUME = "--resume" in sys.argv
OUT_REP = (m6.DATA / "quick") if QUICK else (ROOT / "reports" / "phase3")
OUT_FIG = (m6.DATA / "quick") if QUICK else (ROOT / "figures" / "phase3")
CACHE = m6.DATA / ("quick" if QUICK else "") / "m11_cache"
r4 = m6.r4

# ---- 规程（docs/phase3_plan.md，看结果之前定的）
QS = (2.0, 1.0, 0.5, 0.0)                              # 候选：p = |j|^q；2 是现在用的
SNRS = (10.0, 30.0, 100.0)
LINE = 0.5                                             # 逐行偏移的标准差 / 白噪声的标准差
NOISE_SEED0 = 9_500_000                                # 噪声的种子 = 它 + (样本的种子 − 1,000,000)，各候选共用
SEED_BASE = 1_000_000
SETS = {"sel_orig": (1_000_000, 50, False), "sel_stress": (1_000_050, 50, True),          # 名称: (第一个种子, 样本数, 是不是压力分布)
        "test_orig": (1_050_000, 100, False), "test_stress": (1_050_100, 100, True)}
CUT = m7.CUT
TOL = float(m7.SELF["tolerance"])                      # 稳定性规则的容差（M7 冻结的，0.020 K）
LONG_FROM = int(np.searchsorted(CUT, 290e-9 - 1e-12))  # "选到 290 nm 以上"的下标
REG = ("roi", "bridge_core", "bridge_ends", "taper", "taper_in")
# 第 1 步（够格，原来的分布，各信噪比）：比 |j|² 差的上限 (mK)，按配对自助法 90% 区间的上端算
WORSE_LIMIT = {"bridge_core": 1.0, "roi": 2.0}
RULE_LIMIT = {"roi": 3.0, "bridge_core": 2.0}          # 规则比"用真值选"差的上限 (mK)
LONG_LIMIT = 0.10                                      # 选到 290 nm 以上或退回最小值的样本比例的上限
# 验收（测试集）
RESID_LIMIT = 1.5                                      # 压力分布上展宽段内部的残差 / 已知的噪声标准差，各样本的中位数
NEG_LIMIT = 0.05                                       # 负值的份额，各样本的中位数
NEG_FRAME = 0.20                                       # 只算真值的信号不低于整叠图最大值这么多倍的那些温度
N_BOOT = 2000
_W = {}


# ---------------------------------------------------------------- 数据
def dataset(name):
    """一组无噪声的样本（没有就生成，存在 data/wp4/m11_<name>.npz）。--quick 时只取 8 个种子，另存一个文件。

    压力分布的定义（synth.stress_factor、stress_beta）改了以后，要先删掉 data/wp4/m11_*stress*.npz 再跑：文件的指纹只记了"是压力分布"。"""
    first, n, stress = SETS[name]
    if QUICK:                                                         # 测试集的 --quick 用另外的种子（+40,000），不碰真的测试样本
        first, n, name = first + (40_000 if name.startswith("test") else 0), 8, "quick_" + name
    return m6.generate("m11_" + name, first + np.arange(n), tc_options={"stress": True} if stress else None)


# ---------------------------------------------------------------- 一个样本的计算（在工作进程里）
def _init(q):
    """工作进程的评估环境：M7 的环境，把反卷积的权重换成 |j|^q（q = 2 时不换），再加"展宽段内部"这个区域。"""
    m7._init()
    bench = m7._W["bench"]
    if q != 2.0:
        bench.dec = bl.ThermalDeconvolver(bench.geom, bench.dec.healing, bench.cfg.tip_radius, prior_power=q)
    width = bench.mask.sum(axis=0)
    inner = distance_transform_edt(np.pad(bench.mask, 1))[1:-1, 1:-1] > 2          # 离薄膜边缘超过 2 个像素；计算域的两端也当边缘
    wide = bench.mask & (width > 2 * width.min())[None, :] & inner
    bench.reg["taper_in"] = bench.reg["taper"] & wide                 # 评估窗口里的展宽段内部（Tc 误差用）
    _W.update(wide=wide, wide_roi=bench.reg["roi"] & wide, bridge=bench.reg["bridge_core"])


def _job(job):
    """M7 的 analyse（不改），再在每个截止长度下另记：拟合的残差 / 已知的噪声标准差（三个区域）、负值的份额。"""
    rec = m7.analyse(job)
    bench = m7._W["bench"]
    clean = job["clean"].astype(float)
    S, sigma, _, _ = m7.make_noisy(clean, job["cond"], job["i"], job["seed0"])       # 与 analyse 里用的是同一份噪声（种子相同）
    nz = sc.estimate_noise(S, bench.mask, fast_axis=1)
    rho = nz.get("row_fraction") or 0.0
    strong = clean.reshape(len(clean), -1).max(axis=1) >= NEG_FRAME * clean.max()
    extra = []
    for c in CUT:
        w = bench.dec.deconvolve(S, c, row_fraction=rho, fast_axis=1)
        resid = S - bench.dec.blur(w)
        e = {"res_" + name: float(np.sqrt(np.mean(resid[:, _W[name]] ** 2)) / sigma) for name in ("wide", "wide_roi", "bridge")}
        for name, sel in (("neg", bench.mask), ("neg_roi", bench.reg["roi"])):
            v = w[strong][:, sel]
            e[name] = float(np.abs(v[v < 0]).sum() / np.abs(v).sum())
        extra.append(e)
    rec.pop("rows_plain", None)
    rec["extra"], rec["n_strong"] = extra, int(strong.sum())
    return rec


def run(q, names):
    """候选 q 在 names 这几组数据、三个信噪比下的逐样本结果：{(组, 信噪比): [记录]}。一个候选用一个进程池（分解可以一直用）。"""
    out, pool = {}, None
    for name in names:
        data = dataset(name)
        defects = json.loads(str(data["defects"]))
        for snr in SNRS:
            saved = CACHE / f"{name}_q{q:g}_snr{snr:g}.pkl"
            if RESUME and saved.exists():
                out[name, snr] = pickle.loads(saved.read_bytes())
                continue
            jobs = [{"i": int(data["seeds"][j]) - SEED_BASE, "clean": data["stack"][j], "tc": data["tc"][j].astype(float),
                     "defect_mask": data["defect_mask"][j], "defects": defects[j], "cond": {"kind": "standard", "snr": snr, "line": LINE},
                     "want": set(), "seed0": NOISE_SEED0, "width": None, "ref": None} for j in range(len(data["tc"]))]
            pool = pool or Pool(4, initializer=_init, initargs=(q,))
            t0 = time.time()
            recs = pool.map(_job, jobs, chunksize=2)
            print(f"  q = {q:g}，{name}，信噪比 {snr:g}：{len(recs)} 个样本，{time.time() - t0:.0f} s", flush=True)
            CACHE.mkdir(parents=True, exist_ok=True)
            saved.write_bytes(pickle.dumps(recs))
            out[name, snr] = recs
    if pool is not None:
        pool.close()
        pool.join()
    return out


# ---------------------------------------------------------------- 汇总
def fallback(r):
    """稳定性规则找不到"连着两档都稳定"的截止长度、退回敏感程度最小的那个（与 selfcal.choose_cutoff 的写法相同）。"""
    ok = np.asarray(r["stab_white"]) <= TOL
    return not any(ok[k:k + 2].all() for k in range(len(ok)))


def paired(t, ref, key):
    """t 减 ref 的方均根误差之差 (mK)：[差, 配对自助法 90% 区间的下端, 上端]（对样本重抽样，随机数固定）。"""
    rng = np.random.default_rng(2026)
    n = len(t.rows)
    idx = rng.integers(0, n, (N_BOOT, n))
    rm = lambda tt: np.sqrt(tt.col("sq_" + key)[idx].sum(axis=1) / tt.col("n_" + key)[idx].sum(axis=1))
    lo, hi = np.percentile(1e3 * (rm(t) - rm(ref)), [5, 95])
    return [r4(1e3 * (t.rmse(key) - ref.rmse(key))), r4(lo), r4(hi)]


def quartiles(v):
    return [r4(x) for x in np.percentile(np.asarray(v, float), [50, 25, 75])]


def summarise(recs, recs_ref):
    """一个候选、一组数据、一个信噪比的汇总。recs_ref 是 |j|² 在同样的样本和噪声上的结果。"""
    t, t_ref = m7.tally_of(recs, "white", m7.rule), m7.tally_of(recs_ref, "white", m7.rule)
    k_best = m7.best_global(recs, "white")
    t_best = m7.tally_of(recs, "white", lambda r: k_best)
    picks = [int(m7.rule(r)) for r in recs]
    fb = np.array([fallback(r) for r in recs])
    long = np.array(picks) >= LONG_FROM
    at = lambda key: [r["extra"][k][key] for r, k in zip(recs, picks)]
    return {"n": len(recs),
            "tc_rmse_mK": {k: [r4(1e3 * t.rmse(k + "_background")), r4(1e3 * t.boot(lambda i, k=k: t.rmse(k + "_background", i)))] for k in REG},
            "minus_q2_mK": {k: paired(t, t_ref, k + "_background") for k in REG},
            "rule_minus_truth_picked_mK": {k: paired(t, t_best, k + "_background") for k in REG},
            "truth_picked_cutoff_nm": r4(CUT[k_best] * 1e9), "truth_picked_rmse_mK": {k: r4(1e3 * t_best.rmse(k + "_background")) for k in REG},
            "cutoff_counts": np.bincount(picks, minlength=len(CUT)).tolist(),
            "fallback_fraction": r4(fb.mean()), "long_fraction": r4(long.mean()), "long_or_fallback_fraction": r4((fb | long).mean()),
            "residual_over_sigma": {k: quartiles(at("res_" + k)) for k in ("wide", "wide_roi", "bridge")},
            "negative_fraction": {"film": quartiles(at("neg")), "roi": quartiles(at("neg_roi"))},
            "noise_sigma_ratio_median": r4(np.median([r["sigma"] / r["sigma_true"] for r in recs]))}


def collect(names):
    """各候选在 names 上的汇总：{q: {组: {信噪比: 汇总}}}，另返回用时。|j|² 先算，别的候选与它配对。"""
    results, seconds = {}, {}
    for name in names:                                                # 数据先生成好（生成时自己开 4 个进程）
        dataset(name)
    for q in QS:
        t0 = time.time()
        results[q] = run(q, names)
        seconds[f"{q:g}"] = r4(time.time() - t0)
    out = {f"{q:g}": {name: {f"{snr:g}": summarise(results[q][name, snr], results[2.0][name, snr]) for snr in SNRS} for name in names} for q in QS}
    return out, seconds


def decide(cand):
    """写死的三步。cand 是 select 的汇总。返回各步的结果和选定的 q。"""
    steps = {"admissible": {}}
    for q in QS:
        rows, ok = {}, True
        for snr in SNRS:
            s = cand[f"{q:g}"]["sel_orig"][f"{snr:g}"]
            worse = {k: s["minus_q2_mK"][k][2] for k in WORSE_LIMIT}                  # 90% 区间的上端
            regret = {k: s["rule_minus_truth_picked_mK"][k][0] for k in RULE_LIMIT}
            passed = {"not_worse": all(worse[k] <= WORSE_LIMIT[k] for k in WORSE_LIMIT),
                      "rule_fits": all(regret[k] <= RULE_LIMIT[k] for k in RULE_LIMIT),
                      "not_long": s["long_or_fallback_fraction"] <= LONG_LIMIT}
            rows[f"{snr:g}"] = {"worse_upper_mK": worse, "rule_regret_mK": regret, "long_or_fallback": s["long_or_fallback_fraction"], **passed}
            ok &= all(passed.values())
        steps["admissible"][f"{q:g}"] = {"passed": bool(ok), "by_snr": rows}
    good = [q for q in QS if q != 2.0 and steps["admissible"][f"{q:g}"]["passed"]]
    key = lambda q: cand[f"{q:g}"]["sel_stress"]["30"]["tc_rmse_mK"]["taper_in"][0]
    steps["stress_taper_interior_mK_snr30"] = {f"{q:g}": key(q) for q in QS}
    if not good:
        steps.update(best_admissible=None, chosen=2.0, reason="没有别的候选够格，保留 |j|²")
        return steps
    best = min(good, key=key)
    diff = cand[f"{best:g}"]["sel_stress"]["30"]["minus_q2_mK"]["taper_in"]
    steps.update(best_admissible=best, best_minus_q2_mK=diff)
    if not diff[2] < 0.0:                                                             # 90% 配对区间没有整个落在 0 以下：差在区间以内，或者不比 |j|² 好
        steps.update(chosen=2.0, reason="够格的候选里最好的那个与 |j|² 的差在配对区间以内（或不比它好），保留 |j|²")
    else:
        steps.update(chosen=best, reason="够格，并且在压力分布的展宽段内部比 |j|² 好，差在配对区间以外")
    return steps


PROTOCOL = {
    "candidates": "p = |j|^q，q = 2（现在用的）、1、0.5、0",
    "pipeline": "不改动的 M7 管线：从数据估噪声、白化、冻结的稳定性规则（容差 20 mK）、同一组截止长度；热化长度用假设的 0.86 μm",
    "noise": "信噪比 10 / 30 / 100，逐行偏移 0.5σ；噪声种子 9,500,000 + (样本种子 − 1,000,000)，各候选共用",
    "stress_distribution": "ASSUMED：各单元的灵敏度乘 (|j|²)^(−β/2)，窄桥里不变，β 每个样本在 0–1 均匀取（synth.stress_beta）",
    "regions": "taper_in：评估窗口里的展宽段中局部宽度大于窄桥 2 倍、离薄膜边缘超过 2 个像素的像素；residual 的 wide 是同样的条件但不限于评估窗口",
    "step1": "原来的分布上各信噪比：比 |j|² 差的 90% 配对区间上端不超过 1 mK（窄桥内部）和 2 mK（评估窗口）；规则比用真值选的差不超过 3 mK 和 2 mK；"
             "选到 290 nm 以上或退回最小值的样本不超过 10%",
    "step2": "够格的候选里取压力分布上展宽段内部 Tc 误差最小的（信噪比 30）",
    "step3": "它与 |j|² 的差在配对区间以内就保留 |j|²",
    "acceptance": "测试集。原来的分布：比 |j|² 差的 90% 配对区间上端不超过 1 mK / 2 mK（各信噪比）。压力分布：展宽段内部的残差 / 已知的噪声标准差，"
                  "各样本的中位数不超过 1.5（各信噪比）。负值的份额（只算真值的信号不低于整叠图最大值 20% 的温度，整片薄膜）中位数不超过 5%（两种分布、各信噪比）",
}


def stage_select():
    if (OUT_REP / "m11_selection.json").exists() and not QUICK and "--force" not in sys.argv:
        raise SystemExit("reports/phase3/m11_selection.json 已经有了，选择已冻结（D93）。真要重跑，加 --force。")
    cand, seconds = collect(("sel_orig", "sel_stress"))
    out = {"note": "合成数据（SYNTHETIC）上比较正则化的权重。选择集：原来的分布 50 个（种子 1,000,000 起）、压力分布 50 个（种子 1,000,050 起）。"
                   "误差是背景 Tc 的方均根误差 (mK)，[数值, 自助法标准差]；minus_q2 和 rule_minus_truth_picked 是配对的差，[差, 90% 区间下端, 上端]；"
                   "residual_over_sigma 和 negative_fraction 是各样本的 [中位数, 25%, 75%]（在规则选的截止长度下）",
           "protocol": PROTOCOL, "cutoffs_nm": [r4(c * 1e9) for c in CUT], "seconds_per_candidate": seconds,
           "candidates": cand, "decision": decide(cand)}
    OUT_REP.mkdir(parents=True, exist_ok=True)
    (OUT_REP / "m11_selection.json").write_text(m7.dump(out) + "\n", encoding="utf-8")
    d = out["decision"]
    print(f"选定 q = {d['chosen']:g}：{d['reason']}")


def stage_test():
    path = OUT_REP / "m11_selection.json"
    if not path.exists():
        raise SystemExit("先运行 python scripts/run_m11.py select")
    chosen = float(json.loads(path.read_text())["decision"]["chosen"])
    cand, seconds = collect(("test_orig", "test_stress"))
    acc = {}
    for q in QS:
        c = cand[f"{q:g}"]
        rows = {f"{snr:g}": {
            "orig_worse_upper_mK": {k: c["test_orig"][f"{snr:g}"]["minus_q2_mK"][k][2] for k in WORSE_LIMIT},
            "stress_residual_wide_median": c["test_stress"][f"{snr:g}"]["residual_over_sigma"]["wide"][0],
            "negative_median": {name: c[name][f"{snr:g}"]["negative_fraction"]["film"][0] for name in ("test_orig", "test_stress")}} for snr in SNRS}
        passed = {"orig_not_worse": all(v["orig_worse_upper_mK"][k] <= WORSE_LIMIT[k] for v in rows.values() for k in WORSE_LIMIT),
                  "stress_residual": all(v["stress_residual_wide_median"] <= RESID_LIMIT for v in rows.values()),
                  "negative": all(x <= NEG_LIMIT for v in rows.values() for x in v["negative_median"].values())}
        acc[f"{q:g}"] = {"passed": passed, "all_passed": bool(all(passed.values())), "by_snr": rows}
    out = {"note": "合成数据（SYNTHETIC）。测试集：原来的分布 100 个（种子 1,050,000 起）、压力分布 100 个（种子 1,050,100 起），选择定下来以后才生成和评估。"
                   "验收只对选定的候选作数；别的候选的数只作对照。量的含义同 m11_selection.json",
           "chosen_q": chosen, "limits": {"worse_upper_mK": WORSE_LIMIT, "residual_over_sigma": RESID_LIMIT, "negative_fraction": NEG_LIMIT},
           "seconds_per_candidate": seconds, "acceptance": acc, "candidates": cand}
    (OUT_REP / "m11_test.json").write_text(m7.dump(out) + "\n", encoding="utf-8")
    a = acc[f"{chosen:g}"]
    print(f"选定的 q = {chosen:g}：验收 {a['passed']}")


# ---------------------------------------------------------------- 表格和图
def stage_tables():
    pm = lambda v: "—" if v[0] is None else f"{v[0]:.1f} ± {v[1]:.1f}"
    ci = lambda v: f"{v[0]:+.1f} ({v[1]:+.1f}, {v[2]:+.1f})"
    med = lambda v: f"{v[0]:.2f} ({v[1]:.2f}–{v[2]:.2f})"
    pct = lambda v: f"{100 * v[0]:.1f}% ({100 * v[1]:.1f}–{100 * v[2]:.1f})"
    title = {"sel_orig": "选择集，原来的分布", "sel_stress": "选择集，压力分布", "test_orig": "测试集，原来的分布", "test_stress": "测试集，压力分布"}
    print("# M11 的表格（由 `python scripts/run_m11.py tables` 生成；合成数据 SYNTHETIC）\n")
    for fname in ("m11_selection.json", "m11_test.json"):
        path = OUT_REP / fname
        if not path.exists():
            continue
        out = json.loads(path.read_text())
        cand = out["candidates"]
        for name in next(iter(cand.values())):
            n = cand["2"][name]["30"]["n"]
            print(f"## {title[name]}（{n} 个样本）\n")
            print("背景 Tc 的方均根误差 (mK)，± 是自助法标准差；规则选的截止长度。\n")
            print("| q | 信噪比 | 评估窗口 | 窄桥内部 | 窄桥两端 | 展宽段 | 展宽段内部 |\n| --- | --- | --- | --- | --- | --- | --- |")
            for q in cand:
                for snr in cand[q][name]:
                    s = cand[q][name][snr]["tc_rmse_mK"]
                    print(f"| {q} | {snr} | " + " | ".join(pm(s[k]) for k in REG) + " |")
            print("\n与 |j|² 的配对差 (mK)，括号里是 90% 区间。\n")
            print("| q | 信噪比 | 评估窗口 | 窄桥内部 | 窄桥两端 | 展宽段 | 展宽段内部 |\n| --- | --- | --- | --- | --- | --- | --- |")
            for q in cand:
                if q == "2":
                    continue
                for snr in cand[q][name]:
                    s = cand[q][name][snr]["minus_q2_mK"]
                    print(f"| {q} | {snr} | " + " | ".join(ci(s[k]) for k in REG) + " |")
            print("\n规则合不合用：规则减去用真值选的 (mK，评估窗口 / 窄桥内部)；用真值选的截止长度；选到 290 nm 以上或退回最小值的比例；各截止长度被选中的样本数。\n")
            print("| q | 信噪比 | 规则 − 真值选的（窗口） | （窄桥内部） | 真值选的 (nm) | 长或退回 | 退回 | 40–400 nm 各档的样本数 |\n| --- | --- | --- | --- | --- | --- | --- | --- |")
            for q in cand:
                for snr in cand[q][name]:
                    s = cand[q][name][snr]
                    print(f"| {q} | {snr} | {ci(s['rule_minus_truth_picked_mK']['roi'])} | {ci(s['rule_minus_truth_picked_mK']['bridge_core'])} | "
                          f"{s['truth_picked_cutoff_nm']:g} | {100 * s['long_or_fallback_fraction']:.0f}% | {100 * s['fallback_fraction']:.0f}% | "
                          f"{' '.join(str(c) for c in s['cutoff_counts'])} |")
            print("\n拟合的残差 / 已知的噪声标准差，和负值的份额：各样本的中位数（25%–75%）。噪声里有 0.5σ 的逐行偏移，模型完全对时残差约 1.12。\n")
            print("| q | 信噪比 | 展宽段内部（整个） | 展宽段内部（评估窗口里） | 窄桥内部 | 负值的份额（整片膜） | （评估窗口） |\n| --- | --- | --- | --- | --- | --- | --- |")
            for q in cand:
                for snr in cand[q][name]:
                    s = cand[q][name][snr]
                    print(f"| {q} | {snr} | " + " | ".join(med(s["residual_over_sigma"][k]) for k in ("wide", "wide_roi", "bridge"))
                          + f" | {pct(s['negative_fraction']['film'])} | {pct(s['negative_fraction']['roi'])} |")
            print()
        if "decision" in out:
            d = out["decision"]
            print("## 三步选择\n\n| q | 够格 | " + " | ".join(f"信噪比 {s:g}：差的上端（窄桥内部 / 窗口），规则的代价（窗口 / 窄桥内部），长或退回" for s in SNRS) + " |")
            print("| --- | --- | " + " | ".join("---" for _ in SNRS) + " |")
            for q, a in d["admissible"].items():
                cells = [f"{v['worse_upper_mK']['bridge_core']:+.1f} / {v['worse_upper_mK']['roi']:+.1f}，{v['rule_regret_mK']['roi']:+.1f} / "
                         f"{v['rule_regret_mK']['bridge_core']:+.1f}，{100 * v['long_or_fallback']:.0f}%" for v in a["by_snr"].values()]
                print(f"| {q} | {'是' if a['passed'] else '否'} | " + " | ".join(cells) + " |")
            print(f"\n压力分布、信噪比 30、展宽段内部的 Tc 误差 (mK)：{d['stress_taper_interior_mK_snr30']}。"
                  f"够格的候选里最好的：{d['best_admissible']}；与 |j|² 的差：{d.get('best_minus_q2_mK')}。选定 q = {d['chosen']:g}：{d['reason']}\n")
        if "acceptance" in out:
            print(f"## 验收（选定的 q = {out['chosen_q']:g}；别的候选只作对照）\n")
            print("| q | 原来的分布不变差 | 压力分布的残差 | 负值的份额 | 各信噪比：差的上端（窄桥内部 / 窗口） mK；残差的中位数；负值的份额（原来的 / 压力） |\n| --- | --- | --- | --- | --- |")
            yes = lambda b: "通过" if b else "没通过"
            for q, a in out["acceptance"].items():
                cells = "；".join(f"{snr}: {v['orig_worse_upper_mK']['bridge_core']:+.1f} / {v['orig_worse_upper_mK']['roi']:+.1f}，"
                                 f"{v['stress_residual_wide_median']:.2f}，{100 * v['negative_median']['test_orig']:.1f}% / "
                                 f"{100 * v['negative_median']['test_stress']:.1f}%" for snr, v in a["by_snr"].items())
                p = a["passed"]
                print(f"| {q} | {yes(p['orig_not_worse'])} | {yes(p['stress_residual'])} | {yes(p['negative'])} | {cells} |")
            print()


def stage_diag():
    """事后的诊断：q = 1 与 |j|² 在测试集上，各截止长度固定时的误差；规则选长的样本各有多少、去掉它们以后的差。"""
    load = lambda name, q, snr: pickle.loads((CACHE / f"{name}_q{q:g}_snr{snr:g}.pkl").read_bytes())
    title = {"test_orig": "测试集，原来的分布", "test_stress": "测试集，压力分布"}
    names = {"bridge_core": "窄桥内部", "bridge_ends": "窄桥两端", "taper_in": "展宽段内部", "roi": "评估窗口"}
    print("# M11 的事后诊断（由 `python scripts/run_m11.py diag` 生成；合成数据 SYNTHETIC）\n")
    print("事后的诊断（看了测试集的结果以后做的，只为解释，不参加选择和验收）。\n")
    for name in ("test_orig", "test_stress"):
        print(f"## {title[name]}：每个截止长度固定时的背景 Tc 误差 (mK)\n")
        print("| 信噪比 | 区域 | q | " + " | ".join(f"{c * 1e9:.0f} nm" for c in CUT) + " |\n| --- | --- | --- | " + " | ".join("---" for _ in CUT) + " |")
        recs = {(q, snr): load(name, q, snr) for q in (2.0, 1.0) for snr in SNRS}
        for snr in SNRS:
            for reg in names:
                for q in (2.0, 1.0):
                    row = [1e3 * m7.tally_of(recs[q, snr], "white", lambda r, k=k: k).rmse(reg + "_background") for k in range(len(CUT))]
                    print(f"| {snr:g} | {names[reg]} | {q:g} | " + " | ".join(f"{v:.1f}" for v in row) + " |")
        print(f"\n## {title[name]}：规则选到 290 nm 以上的样本，和去掉它们以后评估窗口的误差 (mK)\n")
        print("| 信噪比 | q = 1 选长的 | \\|j\\|² 选长的 | 两者都选长的 | 去掉这些样本以后：q = 1 | \\|j\\|² | 全部样本：q = 1 | \\|j\\|² |\n| --- | --- | --- | --- | --- | --- | --- | --- |")
        for snr in SNRS:
            r1, r2 = recs[1.0, snr], recs[2.0, snr]
            long1, long2 = (np.array([m7.rule(r) for r in rr]) >= LONG_FROM for rr in (r1, r2))
            t1, t2 = m7.tally_of(r1, "white", m7.rule), m7.tally_of(r2, "white", m7.rule)
            sub = lambda t, sel: 1e3 * np.sqrt(t.col("sq_roi_background")[sel].sum() / t.col("n_roi_background")[sel].sum())
            keep = ~(long1 | long2)
            print(f"| {snr:g} | {long1.sum()} | {long2.sum()} | {(long1 & long2).sum()} | {sub(t1, keep):.1f} | {sub(t2, keep):.1f} | {sub(t1, slice(None)):.1f} | {sub(t2, slice(None)):.1f} |")
        print()


def stage_figure():
    """四幅：两种分布上各区域的 Tc 误差（信噪比 30）；展宽段内部的残差；负值的份额。优先用测试集，没有就用选择集。"""
    path = OUT_REP / "m11_test.json"
    pre = "test"
    if not path.exists():
        path, pre = OUT_REP / "m11_selection.json", "sel"
    cand = json.loads(path.read_text())["candidates"]
    qs = list(cand)
    colours = {"2": "#444444", "1": "#1f77b4", "0.5": "#2ca02c", "0": "#d62728"}
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    regs = (("bridge_core", "bridge interior"), ("bridge_ends", "bridge ends"), ("taper", "taper"), ("taper_in", "taper interior"))
    for ax, name, label in ((axes[0, 0], pre + "_orig", "original distribution"), (axes[0, 1], pre + "_stress", "stress distribution (ASSUMED)")):
        for j, q in enumerate(qs):
            s = cand[q][name]["30"]["tc_rmse_mK"]
            ax.bar(np.arange(len(regs)) + 0.2 * (j - 1.5), [s[k][0] for k, _ in regs], 0.2, yerr=[s[k][1] for k, _ in regs],
                   color=colours[q], label=f"p = |j|^{q}" + (" (current)" if q == "2" else ""), capsize=2)
        ax.set_xticks(np.arange(len(regs)), [lab for _, lab in regs])
        ax.set_ylabel("background Tc error (mK)")
        ax.set_title(f"SYNTHETIC, {label}, SNR 30", fontsize=10)
        ax.legend(fontsize=8)
    x = np.arange(len(SNRS))
    for ax, key, sub, title, limit, scale in ((axes[1, 0], "residual_over_sigma", "wide", "taper-interior residual / known noise sigma", RESID_LIMIT, 1.0),
                                              (axes[1, 1], "negative_fraction", "film", "negative share of the recovered sensitivity (%)", NEG_LIMIT, 100.0)):
        for name, style in ((pre + "_orig", "--"), (pre + "_stress", "-")):
            for q in qs:
                v = scale * np.array([cand[q][name][f"{s:g}"][key][sub] for s in SNRS])
                ax.errorbar(x + 0.04 * (qs.index(q) - 1.5) + (0.02 if style == "-" else -0.02), v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]],
                            color=colours[q], ls=style, marker="o", ms=4, capsize=2, label=f"p = |j|^{q}" if style == "-" else None)
        ax.axhline(scale * limit, color="k", lw=0.8, ls=":")
        ax.set_xticks(x, [f"SNR {s:g}" for s in SNRS])
        if scale != 1.0:
            ax.set_ylim(0, None)
        ax.set_title(f"SYNTHETIC, {title}\nsolid: stress, dashed: original; median over samples, bars 25-75 %; dotted: pre-set limit", fontsize=9)
        ax.legend(fontsize=8)
    fig.tight_layout()
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG / "m11_regulariser.png", dpi=120)
    print(OUT_FIG / "m11_regulariser.png")


if __name__ == "__main__":
    t0 = time.time()
    if STAGE == "select":
        stage_select()
    elif STAGE == "test":
        stage_test()
    elif STAGE == "tables":
        stage_tables()
    elif STAGE == "figure":
        stage_figure()
    elif STAGE == "diag":
        stage_diag()
    else:
        raise SystemExit(f"不认识的阶段：{STAGE}")
    if STAGE in ("select", "test"):
        print(f"完成（{STAGE}），用时 {time.time() - t0:.0f} s")

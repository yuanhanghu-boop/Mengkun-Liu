#!/usr/bin/env python
"""M7 入口：自校准的反卷积。不靠真值，从数据本身定噪声水平和截止长度，再做反卷积。

主结果里热化长度仍用假设的 0.86 μm（ASSUMED）；"热化长度也从数据里估"是单独的一种做法（rule_estL），另外列出。

用法：
  python scripts/run_m7.py val      在验证集上比较各种选法，写 reports/m7_validation.json 和 figures/m7_validation.png。
                                    规则和容差在这一步定下来（写进 params/default.yaml 的 inverse.selfcal），之后才跑 test。
  python scripts/run_m7.py test     用定下来的规则在测试集和模型失配的数据上评估，写 reports/m7_results.json 和 figures/m7_selfcal.png
  python scripts/run_m7.py tables   把两个结果文件里的数字排成表格（Markdown，打印到屏幕）
  python scripts/run_m7.py diag     事后的诊断（Markdown，打印到屏幕）：规则的代价来自哪些样本、给截止长度加上限会怎样、
                                    热化长度工作值的分布。读 val 和 test 存在 data/wp4/m7_cache/ 里的逐样本结果，要先跑过这两步
  python scripts/run_m7.py figures  只根据两个结果文件重画图
  python scripts/run_m7.py all      依次做 val 和 test
  加 --quick：用很少的样本把流程走一遍，结果写到 data/wp4/quick/，只用来检查代码。
  加 --resume：每个条件算完都存在 data/wp4/m7_cache/ 里；中途断了，加这个选项重跑时已算完的条件直接读（代码改过就不要用）。
  加 --prior-power q --out 目录（M11 的回归用）：正则化的权重换成 |j|^q，结果、图和逐样本的缓存都另放（缓存在 data/wp4/m7_cache_<目录名>/），
        不碰入库的 reports/m7_*.json。q 不是 2 时必须给 --out。test 阶段要的验证集结果在新目录里没有时，读入库的 reports/m7_validation.json
        （那是 |j|² 下定的；只影响"M6 查表"那几列参照）。
数据用 M6 生成的 data/wp4/*.npz（没有就自动生成，见 scripts/run_m6.py）。只用本机 CPU；不需要 PyTorch。
"""
import os
import sys

STAGE = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "all"
if STAGE in ("val", "test", "all"):                   # 按样本并行，每个进程只用一个线程
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import dataclasses
import json
import pickle
import re
import time
from collections import OrderedDict
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import run_m6 as m6                                    # Bench、Tally、数据的生成和读取都沿用 M6 的
from boson.inverse import baselines as bl
from boson.inverse import selfcal as sc
from boson.thermal import healing_length

QUICK = m6.QUICK
SELF = m6.INV["selfcal"]
OUT_FIG, OUT_REP = m6.OUT_FIG, m6.OUT_REP
CUT = np.array(m6.CUTOFFS)
SNRS = m6.SNRS
LINES = (0.0, 0.5, 1.0)                               # 逐行偏移的标准差 / 白噪声的标准差
TOLS = (0.010, 0.015, 0.020, 0.025, 0.030)            # K，验证集上试的容差
REG = ("roi", "bridge_core", "bridge_ends", "taper")
LENGTHS = np.geomspace(float(SELF["healing_grid"][0]), float(SELF["healing_grid"][1]), int(SELF["healing_grid"][2]))
N_DRAWS = int(SELF["n_draws"])
r4 = m6.r4
RESUME = "--resume" in sys.argv
CACHE = m6.DATA / ("quick" if QUICK else "") / "m7_cache"


def _option(name, default=None):
    """命令行里 "--name 值" 或 "--name=值" 的值。"""
    for k, tok in enumerate(sys.argv):
        if tok == name:
            if k + 1 >= len(sys.argv):
                raise SystemExit(f"{name} 后面要跟一个值")
            return sys.argv[k + 1]
        if tok.startswith(name + "="):
            return tok.split("=", 1)[1]
    return default


PRIOR_POWER = float(_option("--prior-power", 2.0))    # 正则化的权重 p = |j|^q 的 q；默认 2（入库的结果用的）
VALIDATION = OUT_REP / "m7_validation.json"           # test 阶段读的验证集结果
if _option("--out"):
    OUT_REP = OUT_FIG = Path(_option("--out")).resolve()
    if OUT_REP in (m6.OUT_REP.resolve(), m6.OUT_FIG.resolve(), ROOT):
        raise SystemExit("--out 不能是 reports/、figures/ 或仓库的根目录：入库的 M7 结果不能覆盖")
    CACHE = m6.DATA / ("quick" if QUICK else "") / f"m7_cache_{OUT_REP.name}_q{PRIOR_POWER:g}"
    if (OUT_REP / "m7_validation.json").exists():
        VALIDATION = OUT_REP / "m7_validation.json"
elif PRIOR_POWER != 2.0:
    raise SystemExit("--prior-power 不是 2 时必须同时给 --out：入库的 M7 结果是用 |j|² 的权重算的，不能覆盖")
OFFSET_BINS = ((0.0, 0.5), (0.5, 1.0), (1.0, 1.5))    # 盲测按真实的逐行偏移比例分三段
_W = {}                                               # 每个工作进程自己的评估环境


# ---------------------------------------------------------------- 噪声条件
def make_noisy(clean, cond, i, seed0, ref=None):
    """按条件 cond 给第 i 个样本加噪声。返回 (带噪声的图, 白噪声的真实标准差, 逐行偏移的真实比例, 真实信噪比)。

    standard：M6 的噪声（白噪声加逐行偏移），随机数种子与 M6 相同；ref 不是 None 时信噪比按它算（噪声的绝对大小
    与另一组数据相同），否则按这叠图自己的最大值。perp：同样的噪声，但偏移是每一列共用一个（快轴垂直于窄桥）。
    blind：每个样本的信噪比（8–150，对数均匀）和逐行偏移比例（0–1.5）随机。
    其余是只用于评估的压力测试（ASSUMED），信噪比 30：
      walk   逐行偏移沿慢轴做随机游走（相邻两行的偏移相关），每一步的标准差是 0.25σ；
      smear  白噪声沿快轴经过一个单极点低通（时间常数 1.5 个像素，锁相的时间常数），方差保持 σ²，另加 0.5σ 的逐行偏移；
      gain   每一行的信号乘以 1 + g，g 的标准差 5%（针尖–样品耦合逐行起伏），另加 M6 的噪声。
    """
    kind = cond["kind"]
    peak = float(np.abs(clean).max()) if ref is None else float(ref)
    if kind == "standard":
        snr, line = cond["snr"], cond["line"]
        return m6.noisy(clean, snr, seed0 + i, line, peak).astype(float), peak / snr, line, snr
    if kind == "perp":
        snr, line = cond["snr"], cond["line"]
        return m6.noisy(clean.transpose(0, 2, 1), snr, seed0 + i, line, peak).transpose(0, 2, 1).astype(float), peak / snr, line, snr
    if kind == "blind":
        rng = np.random.default_rng(12_000_000 + i)
        snr, line = float(np.exp(rng.uniform(np.log(8.0), np.log(150.0)))), float(rng.uniform(0.0, 1.5))
        return m6.noisy(clean, snr, seed0 + i, line).astype(float), peak / snr, line, snr
    snr = 30.0
    sigma = peak / snr
    rng = np.random.default_rng(13_000_000 + i)
    if kind == "walk":
        steps = 0.25 * sigma * rng.standard_normal((clean.shape[0], clean.shape[1], 1))
        return clean + sigma * rng.standard_normal(clean.shape) + np.cumsum(steps, axis=1), sigma, None, snr
    if kind == "smear":
        a = np.exp(-1 / 1.5)
        white = rng.standard_normal(clean.shape)
        out = np.empty_like(white)
        out[..., 0] = white[..., 0]
        for k in range(1, white.shape[-1]):
            out[..., k] = a * out[..., k - 1] + np.sqrt(1 - a**2) * white[..., k]
        return clean + sigma * out + 0.5 * sigma * rng.standard_normal((*clean.shape[:2], 1)), sigma, 0.5, snr
    if kind == "gain":
        gain = 1 + 0.05 * rng.standard_normal((clean.shape[0], clean.shape[1], 1))
        return m6.noisy(clean * gain, snr, seed0 + i, 0.5, peak).astype(float), sigma, 0.5, snr      # 噪声按没乘增益的信号定
    raise ValueError(kind)


# ---------------------------------------------------------------- 一个样本的全部计算（在工作进程里）
def _init():
    bench = m6.Bench()
    if PRIOR_POWER != 2.0:
        bench.dec = bl.ThermalDeconvolver(bench.geom, bench.dec.healing, bench.cfg.tip_radius, prior_power=PRIOR_POWER)
    X = np.broadcast_to(bench.geom.x - bench.xc, bench.mask.shape)
    source = bench.mask & (np.abs(X) < bench.cfg.bridge_length / 2 + float(SELF["source_margin"]))
    _W.update(bench=bench, decs=OrderedDict(),
              est=sc.HealingLengthEstimator(bench.geom, bench.cfg.tip_radius, LENGTHS, source))


def _dec_for(length):
    """按热化长度 length 做反卷积的算符；每个进程只留最近用过的两个（一个约 250 MB）。"""
    decs, bench = _W["decs"], _W["bench"]
    if length not in decs:
        if len(decs) >= 2:
            decs.popitem(last=False)
        decs[length] = bl.ThermalDeconvolver(bench.geom, length, bench.cfg.tip_radius, prior_power=PRIOR_POWER)
    decs.move_to_end(length)
    return decs[length]


def _row(est, truth):
    """一幅 Tc 估计图的误差记录（Tally 的一行），只留背景误差用到的量。"""
    t = m6.Tally()
    t.add(est, None, truth, _W["bench"])
    return {k: v for k, v in t.rows[0].items() if k.endswith("_background")}


def analyse(job):
    """一个样本、一种噪声条件：估噪声、估热化长度、各截止长度下的 Tc 误差和稳定性曲线。

    want 里可以有：plain（不白化时也算稳定性曲线）、boot（参数自助法）、pred（按预测误差选的规则）、
    estL（另按估计出的热化长度做一遍）。
    """
    bench, est, cond, want, i = _W["bench"], _W["est"], job["cond"], job["want"], job["i"]
    clean = job["clean"].astype(float)
    d1 = {"tc": job["tc"][None], "defect_mask": job["defect_mask"][None], "defects": np.array(json.dumps([job["defects"]]))}
    truth = bench.truth(d1, 0, job.get("width"))
    S, sigma, line, snr = make_noisy(clean, cond, i, job["seed0"], job.get("ref"))
    fa = 0 if cond["kind"] == "perp" else 1                           # 快轴：1 沿窄桥（x），0 垂直于窄桥
    nz = sc.estimate_noise(S, bench.mask, fast_axis=fa)
    rec = {"i": i, "sigma_true": sigma, "line_true": line, "snr_true": snr, "sigma": nz["sigma"], "rho": nz["row_fraction"],
           "snr_est": float(bl.smooth_in_film(S, bench.mask, 1.5).max() / nz["sigma"]), "L": est.estimate(S, nz, fast_axis=fa)}
    rng = np.random.default_rng(11_000_000 + i)
    roi, temps, dec = bench.reg["roi"], bench.temps, bench.dec
    curve, maps = sc.stability_curve(dec, S, temps, CUT, nz, rng, region=roi, n_draws=N_DRAWS, whiten=True, fast_axis=fa)
    rec["stab_white"], rec["rows_white"] = curve, [_row(mp, truth) for mp in maps]
    if "plain" in want:
        curve_p, maps_p = sc.stability_curve(dec, S, temps, CUT, nz, rng, region=roi, n_draws=N_DRAWS, whiten=False, fast_axis=fa)
        rec["stab_plain"] = curve_p
    else:
        maps_p = [sc.tc_map(dec, S, temps, c) for c in CUT]
    rec["rows_plain"] = [_row(mp, truth) for mp in maps_p]
    if "boot" in want:
        pilot = CUT[sc.choose_cutoff(CUT, curve, float(SELF["tolerance"]))]
        rec["boot"] = sc.bootstrap_curve(dec, S, temps, CUT, nz, rng, pilot, region=roi, n_draws=N_DRAWS, fast_axis=fa)
    if "pred" in want:
        rec["pred"] = sc.predictive_rules(dec, S, CUT, nz, rng, clean=clean)
    if "estL" in want:
        if rec["L"]["lower"] is not None and rec["L"]["consistent"]:
            Lq = float(LENGTHS[max(int(np.searchsorted(LENGTHS, rec["L"]["lower"], side="right")) - 1, 0)])   # 取不大于估计值的那一档
            curve_l, maps_l = sc.stability_curve(_dec_for(Lq), S, temps, CUT, nz, rng, region=roi, n_draws=N_DRAWS, whiten=True, fast_axis=fa)
            rec["L_used"], rec["stab_estL"], rec["rows_estL"] = Lq, curve_l, [_row(mp, truth) for mp in maps_l]
        else:                                                         # 估计不可信：沿用假设的热化长度
            rec["L_used"], rec["stab_estL"], rec["rows_estL"] = None, rec["stab_white"], rec["rows_white"]
    return rec


def run(data, cond, want=(), seed0=8_000_000, width=None, label="", ref=None):
    """对数据集 data 的每个样本在条件 cond 下做 analyse（4 个进程）。ref：每个样本定噪声大小用的参考信号（默认各自的最大值）。"""
    saved = CACHE / (label.replace(" ", "_") + ".pkl")
    if RESUME and label and saved.exists():
        print(f"  {label}: 读已算完的结果", flush=True)
        return pickle.loads(saved.read_bytes())
    defects = json.loads(str(data["defects"]))
    jobs = [{"i": i, "clean": data["stack"][i], "tc": data["tc"][i].astype(float), "defect_mask": data["defect_mask"][i],
             "defects": defects[i], "cond": cond, "want": set(want), "seed0": seed0, "width": width,
             "ref": None if ref is None else float(ref[i])} for i in range(len(data["tc"]))]
    t0 = time.time()
    if "pool" not in _W:                                  # 进程池只建一次：每个进程里的分解可以一直用
        _W["pool"] = Pool(4, initializer=_init)
    recs = _W["pool"].map(analyse, jobs, chunksize=2)
    print(f"  {label or cond}: {len(recs)} 个样本，{time.time() - t0:.0f} s", flush=True)
    if label:
        CACHE.mkdir(parents=True, exist_ok=True)
        saved.write_bytes(pickle.dumps(recs))
    return recs


# ---------------------------------------------------------------- 汇总
def tally_of(recs, variant, pick):
    """按 pick(记录) → 截止长度下标 给每个样本选一个截止长度，组成一个 Tally。"""
    t = m6.Tally()
    t.rows = [r["rows_" + variant][int(pick(r))] for r in recs]
    return t


def sample_error(row, region="roi"):
    return np.sqrt(row[f"sq_{region}_background"] / max(row[f"n_{region}_background"], 1))


def errors(t):
    """各区域背景误差 (mK) 和它的自助法标准差。"""
    return {k: [r4(1e3 * t.rmse(k + "_background")), r4(1e3 * t.boot(lambda i, k=k: t.rmse(k + "_background", i)))] for k in REG}


def regret(t, ref):
    """t 减 ref 的误差之差 (mK) 和配对自助法的标准差；另给"灾难率"：单个样本的误差超过 ref 的 1.5 倍的比例，
    评估窗口（catastrophic_rate，验收标准用的）和窄桥内部（catastrophic_rate_core）各算一个。"""
    out = {k: t.difference(ref, k + "_background") for k in REG}
    for key, region in (("catastrophic_rate", "roi"), ("catastrophic_rate_core", "bridge_core")):
        out[key] = r4(float(np.mean([sample_error(a, region) > 1.5 * sample_error(b, region) for a, b in zip(t.rows, ref.rows)])))
    return out


def core_samples(t, ref):
    """逐样本的窄桥内部误差平方和与像素数（t 和参照 ref），留给表格阶段把验证集和测试集合起来算。"""
    key = "bridge_core_background"
    return {"sq": [r4(r["sq_" + key]) for r in t.rows], "sq_ref": [r4(r["sq_" + key]) for r in ref.rows], "n": [int(r["n_" + key]) for r in t.rows]}


def rule_all_longer(r, variant="white", tol=None):
    """最初的规则（已放弃，留着作对照；与提交 4a59abd 里的写法相同）：从最长的一端往短里走，
    要求走过的截止长度都稳定；最长的一档就不稳定时停在最长的一档。"""
    ok = np.asarray(r["stab_" + variant]) <= (float(SELF["tolerance"]) if tol is None else tol)
    k = len(ok) - 1
    while k > 0 and ok[k] and ok[k - 1]:
        k -= 1
    return k


def dump(obj):
    """写成 JSON 文本：缩进 2 格，但长的数字数组（逐样本的量）写在一行里。"""
    text = json.dumps(obj, indent=2, ensure_ascii=False)
    number = r"-?\d[\d.eE+-]*"
    return re.sub(r"\[\s*((?:" + number + r",\s*){12,}" + number + r")\s*\]", lambda m: "[" + ", ".join(m.group(1).replace(",", " ").split()) + "]", text)


def fallback_fraction(recs):
    """热化长度的估计不可用（各温度不一致或落在候选范围的边上）、退回假设值的样本比例。"""
    return r4(float(np.mean([r["L_used"] is None for r in recs])))


def counts(recs, pick):
    return np.bincount([int(pick(r)) for r in recs], minlength=len(CUT)).tolist()


def best_global(recs, variant):
    """这批样本上评估窗口误差最小的那个截止长度的下标（用了真值，只作参照）。"""
    return int(np.argmin([tally_of(recs, variant, lambda r, k=k: k).rmse("roi_background") for k in range(len(CUT))]))


def best_per_sample(r, variant):
    return int(np.argmin([sample_error(row) for row in r["rows_" + variant]]))


def rule(r, variant="white", tol=None):
    """稳定性规则选的截止长度下标。"""
    return sc.choose_cutoff(CUT, r["stab_" + variant], float(SELF["tolerance"]) if tol is None else tol)


def curves(recs, variant):
    """误差随截止长度的变化 (mK)：评估窗口和窄桥内部。"""
    out = {}
    for k in ("roi", "bridge_core"):
        out[k] = [r4(1e3 * tally_of(recs, variant, lambda r, j=j: j).rmse(k + "_background")) for j in range(len(CUT))]
    return out


def noise_stats(recs):
    """噪声估计与真值的比较。"""
    ratio = np.array([r["sigma"] / r["sigma_true"] for r in recs])
    out = {"sigma_ratio_mean": r4(ratio.mean()), "sigma_ratio_sd": r4(ratio.std()), "sigma_ratio_worst": r4(ratio[np.argmax(np.abs(ratio - 1))])}
    if recs[0]["line_true"] is not None:
        dev = np.array([r["rho"] - r["line_true"] for r in recs])
        out.update(row_fraction_error_mean=r4(dev.mean()), row_fraction_error_sd=r4(dev.std()), row_fraction_error_worst=r4(dev[np.argmax(np.abs(dev))]))
    return out


def healing_stats(recs, true_length):
    """热化长度估计的统计 (μm)。"""
    ok = [r["L"] for r in recs if r["L"]["length"] is not None]
    med, low = 1e6 * np.array([e["length"] for e in ok]), 1e6 * np.array([e["lower"] for e in ok])
    q = lambda v: [r4(x) for x in np.percentile(v, [5, 50, 95])]
    return {"true_um": r4(true_length * 1e6), "n": len(ok), "median_of_temperatures_5_50_95": q(med), "lower_5_50_95": q(low),
            "lower_min_max": [r4(low.min()), r4(low.max())], "max_estimate": r4(med.max()),
            "fraction_consistent": r4(float(np.mean([e["consistent"] for e in ok]))),
            "fraction_lower_above_true": r4(float(np.mean(low > 1e6 * true_length))),
            "temperatures_used_mean": r4(float(np.mean([len(e["temps_used"]) for e in ok])))}


def films():
    """主结果和两种热化长度的薄膜参数（与 run_m6.stage_eval 里的相同，数据文件的指纹才对得上）。"""
    film = m6.wp4_film()
    out = {"0.86um": film}
    for L in (0.5e-6, 1.5e-6):
        out[f"{L * 1e6:g}um"] = dataclasses.replace(film, h_sub=film.kappa * film.thickness / L**2)
    return out


def cond_key(snr, line):
    return f"snr{snr:g}_line{line:g}"


# ---------------------------------------------------------------- 验证集：定规则
def stage_val():
    val = m6.load_split("val")
    n_val = 8 if QUICK else 50
    fl = films()
    out = {"note": "验证集（合成数据）。规则和容差是在改动前（窄桥 1.2 μm）的验证集上定的；2026-11-21 窄桥改成 1.30 μm 后按原样重跑，没有重调，所以这里的数是对照，不是定规则用的。"
                   "regret_mK 一律是相对\"白化、用真值选一个共同的截止长度\"的差；regret_vs_own_variant_mK 是相对同一种拟合（白化或不白化）自己的参照",
           "cutoffs_nm": [r4(c * 1e9) for c in CUT], "tolerances_mK": [1e3 * t for t in TOLS], "conditions": {}}
    for snr in SNRS:
        for line in ((0.5,) if QUICK else LINES):
            want = ("plain", "boot", "pred") if line == 0.5 else ("plain", "pred") if line == 0 else ("plain",)
            recs = run(val, {"kind": "standard", "snr": snr, "line": line}, want, seed0=7_000_000, label=f"验证集 信噪比 {snr:g} 行偏移 {line:g}")
            c = {"noise": noise_stats(recs)}
            k_white = best_global(recs, "white")
            ref_w = tally_of(recs, "white", lambda r: k_white)         # 所有规则共用的参照：白化、用真值选一个共同的截止长度
            for variant in ("plain", "white"):
                k_val = best_global(recs, variant)
                ref = tally_of(recs, variant, lambda r: k_val)
                v = {"error_vs_cutoff_mK": curves(recs, variant), "stability_median_mK": [r4(1e3 * x) for x in np.median([r["stab_" + variant] for r in recs], axis=0)],
                     "tuned_with_truth": {"cutoff_nm": r4(CUT[k_val] * 1e9), "index": k_val, "error_mK": errors(ref)},
                     "per_sample_oracle_mK": errors(tally_of(recs, variant, lambda r: best_per_sample(r, variant))), "stability_rule": {}}
                for tol in TOLS:
                    t = tally_of(recs, variant, lambda r: rule(r, variant, tol))
                    v["stability_rule"][f"{1e3 * tol:g}"] = {"error_mK": errors(t), "regret_mK": regret(t, ref_w), "regret_vs_own_variant_mK": regret(t, ref),
                                                             "chosen_counts": counts(recs, lambda r: rule(r, variant, tol))}
                c[variant] = v
            t = tally_of(recs, "white", rule)
            c["white"]["frozen_rule_core_samples"] = core_samples(t, ref_w)
            t = tally_of(recs, "white", rule_all_longer)               # 放弃的旧规则，留作对照
            c["white"]["rule_all_longer_stable"] = {"error_mK": errors(t), "regret_mK": regret(t, ref_w), "chosen_counts": counts(recs, rule_all_longer)}
            if "boot" in want:
                t = tally_of(recs, "white", lambda r: int(np.argmin(r["boot"])))
                c["bootstrap_rule"] = {"error_mK": errors(t), "regret_mK": regret(t, ref_w), "chosen_counts": counts(recs, lambda r: int(np.argmin(r["boot"])))}
            if "pred" in want:                                         # 按预测误差选的规则：不白化的最小二乘
                ref = tally_of(recs, "plain", lambda r: c["plain"]["tuned_with_truth"]["index"])
                noise_var = lambda r: r["sigma"] ** 2 * (1 + (r["rho"] or 0.0) ** 2)
                picks = {"true_predictive_risk": lambda r: int(np.argmin([p["risk"] for p in r["pred"]])),
                         "gcv": lambda r: int(np.argmin([p["gcv"] for p in r["pred"]])),
                         "upre": lambda r: int(np.argmin([p["upre"] for p in r["pred"]])),
                         "discrepancy": lambda r: max([j for j, p in enumerate(r["pred"]) if p["rss"] <= noise_var(r)], default=0)}
                c["predictive_rules"] = {}
                for name, pick in picks.items():
                    t = tally_of(recs, "plain", pick)
                    c["predictive_rules"][name] = {"error_mK": errors(t), "regret_mK": regret(t, ref_w), "regret_vs_own_variant_mK": regret(t, ref),
                                                   "chosen_counts": counts(recs, pick)}
                c["predictive_rules"]["residual_over_noise_variance_median"] = [
                    r4(float(np.median([r["pred"][j]["rss"] / noise_var(r) for r in recs]))) for j in range(len(CUT))]
                c["predictive_rules"]["risk_curve_median_relative"] = [
                    r4(float(np.median([r["pred"][j]["risk"] / r["sigma"] ** 2 for r in recs]))) for j in range(len(CUT))]
            if line == 0.5:
                c["healing_length"] = healing_stats(recs, healing_length(fl["0.86um"]))
            out["conditions"][cond_key(snr, line)] = c
    out["healing_length_other_films"] = {}
    for tag in ("0.5um", "1.5um"):                                      # 热化长度的估计：另外两种薄膜
        data = m6.generate(("quick_" if QUICK else "") + f"val_healing_{tag}", 350_000 + np.arange(n_val), film=fl[tag])
        for snr in SNRS:
            recs = run(data, {"kind": "standard", "snr": snr, "line": 0.5}, (), seed0=7_000_000, label=f"验证集 热化长度 {tag} 信噪比 {snr:g}")
            out["healing_length_other_films"][f"{tag}_snr{snr:g}"] = healing_stats(recs, healing_length(fl[tag]))
    OUT_REP.mkdir(parents=True, exist_ok=True)
    (OUT_REP / "m7_validation.json").write_text(dump(out))
    fig_validation(out)


def fig_validation(out):
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
    cut = np.array(out["cutoffs_nm"])
    for ax, snr in zip(axes[0], SNRS):
        c = out["conditions"][cond_key(snr, 0.5)]
        for variant, color in (("plain", "C1"), ("white", "C3")):
            ax.loglog(cut, c[variant]["error_vs_cutoff_mK"]["roi"], "o-", color=color, label=f"$T_c$ error, {variant}")
            ax.loglog(cut, c[variant]["stability_median_mK"], "s--", color=color, mfc="none", label=f"stability, {variant} (median)")
            ax.axvline(c[variant]["tuned_with_truth"]["cutoff_nm"], color=color, lw=0.8, ls=":")
        ax.axhline(1e3 * float(SELF["tolerance"]), color="k", lw=0.8, ls="-.", label="tolerance")
        ax.set(xlabel="cut-off length (nm)", ylabel="mK", title=f"SNR {snr:g}, row offset 0.5σ (validation)\ndotted: cut-off tuned with ground truth", ylim=(0.3, 400))
        ax.legend(fontsize=7)
    ax = axes[1, 0]
    for k, snr in enumerate(SNRS):
        c = out["conditions"][cond_key(snr, 0.5)]
        names = ["stability\n(white)", "stability\n(plain)", "bootstrap", "true pred.\nrisk", "GCV", "UPRE", "discrepancy"]
        tol = f"{1e3 * float(SELF['tolerance']):g}"
        vals = [c["white"]["stability_rule"][tol]["regret_mK"]["roi"], c["plain"]["stability_rule"][tol]["regret_mK"]["roi"], c["bootstrap_rule"]["regret_mK"]["roi"]] + \
               [c["predictive_rules"][n]["regret_mK"]["roi"] for n in ("true_predictive_risk", "gcv", "upre", "discrepancy")]
        ax.bar(np.arange(len(names)) + 0.27 * (k - 1), [v[0] for v in vals], 0.27, yerr=[v[1] for v in vals], capsize=2, label=f"SNR {snr:g}")
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, fontsize=7)
    ax.set(ylabel="error minus truth-tuned error (mK), evaluation window", title="Selection rules vs cut-off tuned with ground truth\n(validation, row offset 0.5σ)", yscale="symlog")
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    for k, line in enumerate(LINES):
        for variant, color in (("plain", "C1"), ("white", "C3")):
            if cond_key(SNRS[0], line) not in out["conditions"]:
                continue
            vals = [out["conditions"][cond_key(snr, line)][variant]["tuned_with_truth"]["error_mK"]["bridge_core"] for snr in SNRS]
            ax.errorbar(np.array(SNRS) * (0.94 + 0.06 * k), [v[0] for v in vals], yerr=[v[1] for v in vals], fmt="o-" if variant == "white" else "s--",
                        color=color, alpha=0.4 + 0.3 * k, capsize=2, label=f"{variant}, row offset {line:g}σ")
    ax.set(xscale="log", xlabel="signal-to-noise ratio", ylabel="rms error of $T_c$ inside the bridge (mK)",
           title="Row-offset noise: whitened vs plain least squares\n(cut-off tuned with ground truth, validation)", ylim=(0, None))
    ax.legend(fontsize=7)
    ax = axes[1, 2]
    items = [("0.5 μm", [out["healing_length_other_films"].get(f"0.5um_snr{s:g}") for s in SNRS]),
             ("0.86 μm", [out["conditions"][cond_key(s, 0.5)].get("healing_length") for s in SNRS]),
             ("1.5 μm", [out["healing_length_other_films"].get(f"1.5um_snr{s:g}") for s in SNRS])]
    for k, (name, stats) in enumerate(items):
        for j, st in enumerate(stats):
            if st is None:
                continue
            lo, med, hi = st["lower_5_50_95"]
            ax.errorbar(k + 0.2 * (j - 1), med, yerr=[[med - lo], [hi - med]], fmt="o", color=f"C{j}", capsize=3, label=f"SNR {SNRS[j]:g}" if k == 0 else None)
        ax.hlines(stats[0]["true_um"] if stats[0] else np.nan, k - 0.4, k + 0.4, color="k", lw=1)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"true {n}" for n, _ in items])
    ax.set(ylabel="estimated healing length, lower end (μm)", title="Healing length from the signal tail\n(median and 5–95 % over validation samples; black: true value)", yscale="log")
    ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=0.3, which="both")
    fig.suptitle("M7 · Self-calibrated deconvolution on SYNTHETIC validation data (rules and tolerance are fixed here, before the test set is used)", fontsize=11)
    fig.tight_layout()
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG / "m7_validation.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- 测试集：规则定下来以后只跑一次
def strategies(recs, k_plain, k_white, lookup=None):
    """各种选法在同一批样本上的结果。

    m6：不白化，截止长度用真值在验证集上选（M6 的做法）。white_tuned：白化，截止长度用真值在验证集上选。
    rule：白化加稳定性规则，全部从数据里定（自校准）。oracle_global / oracle_sample：白化，在这批样本上用真值选一个
    共同的 / 每个样本各自最好的截止长度（参照，达不到）。其余按记录里有什么算什么。
    """
    tol = float(SELF["tolerance"])
    T = {"m6": tally_of(recs, "plain", lambda r: k_plain), "white_tuned": tally_of(recs, "white", lambda r: k_white),
         "rule": tally_of(recs, "white", rule)}
    kg = best_global(recs, "white")
    T["oracle_global"] = tally_of(recs, "white", lambda r: kg)
    T["oracle_sample"] = tally_of(recs, "white", lambda r: best_per_sample(r, "white"))
    if "stab_plain" in recs[0]:
        T["rule_plain"] = tally_of(recs, "plain", lambda r: rule(r, "plain"))
    if "boot" in recs[0]:
        T["bootstrap"] = tally_of(recs, "white", lambda r: int(np.argmin(r["boot"])))
    if lookup is not None:                                             # 按估计出的信噪比查验证集上的表
        T["lookup"] = tally_of(recs, "white", lambda r: lookup[int(np.argmin(np.abs(np.log(np.array(SNRS) / r["snr_est"]))))])
    if "rows_estL" in recs[0]:
        T["rule_estL"] = tally_of(recs, "estL", lambda r: sc.choose_cutoff(CUT, r["stab_estL"], tol))
    out = {name: {"error_mK": errors(t)} for name, t in T.items()}
    for name in ("rule", "rule_plain", "bootstrap", "lookup", "rule_estL"):
        if name in T:
            out[name]["regret_vs_white_tuned_mK"] = regret(T[name], T["white_tuned"])
            out[name]["regret_vs_oracle_global_mK"] = regret(T[name], T["oracle_global"])
    out["white_tuned"]["minus_m6_mK"] = regret(T["white_tuned"], T["m6"])
    out["rule"]["minus_m6_mK"] = regret(T["rule"], T["m6"])
    out["rule"]["chosen_counts"] = counts(recs, rule)
    out["rule"]["core_samples"] = core_samples(T["rule"], T["white_tuned"])
    if "rule_estL" in T:
        out["rule_estL"]["fallback_fraction"] = fallback_fraction(recs)
        out["rule_estL"]["minus_rule_mK"] = regret(T["rule_estL"], T["rule"])
    out["oracle_global"]["cutoff_nm"] = r4(CUT[kg] * 1e9)
    out["m6"]["cutoff_nm"], out["white_tuned"]["cutoff_nm"] = r4(CUT[k_plain] * 1e9), r4(CUT[k_white] * 1e9)
    return out, T


def stage_test():
    path = VALIDATION
    if not path.exists():
        raise SystemExit("先运行 python scripts/run_m7.py val（验证集上用真值选出的截止长度是测试时的参照）")
    val = json.loads(path.read_text())["conditions"]
    tuned = lambda snr, line, variant: val[cond_key(snr, line) if cond_key(snr, line) in val else cond_key(snr, 0.5)][variant]["tuned_with_truth"]["index"]
    lookup = [tuned(s, 0.5, "white") for s in SNRS]
    nearest = lambda snr: SNRS[int(np.argmin(np.abs(np.log(np.array(SNRS) / snr))))]
    test = m6.load_split("test")
    fl, film = films(), m6.wp4_film()
    n_pair, pre = (8, "quick_") if QUICK else (100, "")
    seeds = m6.SEED0["test"] + np.arange(n_pair)
    out = {"note": "测试集（合成数据）。规则、容差和热化长度的估计方法是在改动前（窄桥 1.2 μm）的验证集上定的，定好以后才跑测试集。"
                   "2026-11-21 窄桥改成 1.30 μm 后验证集、测试集、失配数据和确认集全部重跑，规则、容差和验收标准没有重调。"
                   "误差是背景 Tc 的方均根误差 (mK)，[数值, 自助法标准差]；regret 是与参照的差，[差, 配对自助法标准差]",
           "settings": {"tolerance_mK": 1e3 * float(SELF["tolerance"]), "n_draws": N_DRAWS, "cutoffs_nm": [r4(c * 1e9) for c in CUT],
                        "healing_grid_um": [r4(x * 1e6) for x in LENGTHS], "source_margin_um": 1e6 * float(SELF["source_margin"]),
                        "stability_region": "评估窗口（器件中心 ±1.6 μm 的薄膜）"},
           "standard": {}, "noise": {}, "healing_length": {}, "healing_length_other_mismatch": {}, "mismatch": {}, "mismatch_equal_noise": {}}
    T_std = {}
    for snr in SNRS:
        for line in ((0.5,) if QUICK else LINES):
            want = ("plain", "boot", "estL") if line == 0.5 else ()
            recs = run(test, {"kind": "standard", "snr": snr, "line": line}, want, label=f"测试集 信噪比 {snr:g} 行偏移 {line:g}")
            key = cond_key(snr, line)
            out["standard"][key], T_std[key] = strategies(recs, tuned(snr, line, "plain"), tuned(snr, line, "white"), lookup)
            out["noise"][key] = noise_stats(recs)
            if line == 0.5:
                out["healing_length"][f"0.86um_snr{snr:g}"] = healing_stats(recs, healing_length(film))
    # 盲测：每个样本的信噪比和逐行偏移都随机，规则自己估
    recs = run(test, {"kind": "blind"}, (), label="测试集 盲测")
    k_true = lambda r, variant: tuned(nearest(r["snr_true"]), 0.5, variant)
    T = {"m6_true_snr": tally_of(recs, "plain", lambda r: k_true(r, "plain")), "white_true_snr": tally_of(recs, "white", lambda r: k_true(r, "white")),
         "rule": tally_of(recs, "white", rule), "oracle_sample": tally_of(recs, "white", lambda r: best_per_sample(r, "white"))}
    out["blind"] = {name: {"error_mK": errors(t)} for name, t in T.items()}
    out["blind"]["rule"].update(regret_vs_white_true_snr_mK=regret(T["rule"], T["white_true_snr"]), minus_m6_true_snr_mK=regret(T["rule"], T["m6_true_snr"]),
                                chosen_counts=counts(recs, rule))
    out["blind"]["what"] = "每个样本的信噪比 8–150（对数均匀）、逐行偏移 0–1.5σ 随机；参照是知道真实信噪比时查验证集的表（按最近的一档；表是在逐行偏移 0.5σ 下定的）"
    out["blind"]["by_row_offset"] = {}
    for lo, hi in OFFSET_BINS:                                         # 按真实的逐行偏移比例分段：M6 的表在哪一段失效
        idx = [j for j, r in enumerate(recs) if lo <= r["line_true"] < hi or (hi == OFFSET_BINS[-1][1] and r["line_true"] == hi)]
        part = {"n": len(idx)}
        for name, t in T.items():
            sub = m6.Tally()
            sub.rows = [t.rows[j] for j in idx]
            part[name] = errors(sub)
        out["blind"]["by_row_offset"][f"{lo:g}-{hi:g}"] = part
    out["noise"]["blind"] = noise_stats(recs)
    # 快轴的方向：同样大小的噪声，偏移改成每一列共用一个（快轴垂直于窄桥），管线里也按列处理；与快轴沿窄桥的标准条件配对比较
    out["fast_axis"] = {"what": "快轴垂直于窄桥（偏移按列共用），逐行偏移 0.5σ；minus_along 是减去快轴沿窄桥（标准条件、同样的样本）的差"}
    for snr in SNRS:
        key = cond_key(snr, 0.5)
        recs = run(test, {"kind": "perp", "snr": snr, "line": 0.5}, (), label=f"测试集 快轴垂直于窄桥 信噪比 {snr:g}")
        res, Tp = strategies(recs, tuned(snr, 0.5, "plain"), tuned(snr, 0.5, "white"))
        for name in ("m6", "white_tuned", "rule", "oracle_global"):
            res[name]["minus_along_mK"] = {k: Tp[name].difference(T_std[key][name], k + "_background") for k in REG}
        res["noise_estimate"] = noise_stats(recs)
        out["fast_axis"][f"{snr:g}"] = res
    # 压力测试：噪声不是规则假设的那种（ASSUMED，只用于评估），信噪比 30
    out["stress"] = {}
    for kind, what in (("walk", "逐行偏移沿慢轴随机游走（每步 0.25σ）"), ("smear", "白噪声沿快轴低通（时间常数 1.5 像素），另加 0.5σ 的逐行偏移"),
                       ("gain", "每一行的信号乘以 1 + g，g 的标准差 5%，另加 M6 的噪声")):
        recs = run(test, {"kind": kind}, (), label=f"测试集 压力测试 {kind}")
        res, _ = strategies(recs, tuned(30.0, 0.5, "plain"), tuned(30.0, 0.5, "white"))
        res["what"], res["noise_estimate"] = what, noise_stats(recs)
        out["stress"][kind] = res
    # 模型失配：与主测试集前 n_pair 个样本同种子的数据（M6 生成的）
    cfg = m6.synth_config()
    sets = [("true_healing_length_0.5um", dict(film=fl["0.5um"]), "paired_healing_0.5um", None, True),
            ("true_healing_length_1.5um", dict(film=fl["1.5um"]), "paired_healing_1.5um", None, True),
            ("transition_width_0.04K", dict(film=dataclasses.replace(film, transition_width=0.04)), "paired_width_0.04K", 0.04, False),
            ("bridge_boundary_25nm", dict(tc_options={"offset_smooth": 25e-9}), "paired_bridge_boundary_25nm", None, False),
            ("bridge_boundary_moved_150nm", dict(tc_options={"offset_half_length": cfg.bridge_length / 2 + 150e-9}), "paired_bridge_boundary_moved_150nm", None, False)]
    used_stats = lambda recs: (lambda u: [r4(x * 1e6) for x in np.percentile(u, [5, 50, 95])] if len(u) else None)(
        np.array([r["L_used"] for r in recs if r["L_used"] is not None]))
    main_peak = np.abs(test["stack"][:n_pair]).reshape(n_pair, -1).max(axis=1)        # 主测试集里同种子样本的最大信号
    for name, kw, fname, width, with_L in sets:
        data = m6.generate(pre + fname, seeds, **kw)
        out["mismatch"][name] = {}
        for snr in SNRS:
            recs = run(data, {"kind": "standard", "snr": snr, "line": 0.5}, ("estL",) if with_L else (), width=width, label=f"{name} 信噪比 {snr:g}")
            res, _ = strategies(recs, tuned(snr, 0.5, "plain"), tuned(snr, 0.5, "white"))
            out["mismatch"][name][f"{snr:g}"] = res
            if with_L:
                tag = name.split("_")[-1]
                out["healing_length"][f"{tag}_snr{snr:g}"] = healing_stats(recs, healing_length(kw["film"]))
                res["rule_estL"]["length_used_um_5_50_95"] = used_stats(recs)
            else:                                                      # 热化长度没变、别的地方失配时，估计值偏不偏
                out["healing_length_other_mismatch"][f"{name}_snr{snr:g}"] = healing_stats(recs, healing_length(kw.get("film", film)))
        if with_L or width is not None:                                # 信号变小的三种失配：噪声的绝对大小与主测试集相同（而不是信噪比相同）
            out["mismatch_equal_noise"][name] = {}
            for snr in SNRS:
                recs = run(data, {"kind": "standard", "snr": snr, "line": 0.5}, ("estL",) if with_L else (), width=width, ref=main_peak,
                           label=f"{name} 噪声绝对大小相同 信噪比 {snr:g}")
                res, _ = strategies(recs, tuned(snr, 0.5, "plain"), tuned(snr, 0.5, "white"))
                if with_L:
                    res["rule_estL"]["length_used_um_5_50_95"] = used_stats(recs)
                res["snr_actual_median"] = r4(float(np.median([np.abs(data["stack"][i]).max() / r["sigma_true"] for i, r in enumerate(recs)])))
                out["mismatch_equal_noise"][name][f"{snr:g}"] = res
    # 确认集：样本和噪声的随机数种子都没用过（主测试集在 M6 里已经用来量过"不白化"的失败，不算全新）
    n_conf = 8 if QUICK else 100
    conf = m6.generate(pre + "m7_confirm", 600_000 + np.arange(n_conf))
    out["confirmation"] = {"what": f"{n_conf} 个新样本（种子 600000 起），噪声种子 9000000 起；规则、容差、参照用的截止长度都与测试集相同", "standard": {}}
    T_conf = {}
    for snr in SNRS:
        for line in ((0.5,) if QUICK else LINES):
            recs = run(conf, {"kind": "standard", "snr": snr, "line": line}, (), seed0=9_000_000, label=f"确认集 信噪比 {snr:g} 行偏移 {line:g}")
            key = cond_key(snr, line)
            out["confirmation"]["standard"][key], T_conf[key] = strategies(recs, tuned(snr, line, "plain"), tuned(snr, line, "white"))
    recs = run(conf, {"kind": "blind"}, (), seed0=9_000_000, label="确认集 盲测")
    T = {"m6_true_snr": tally_of(recs, "plain", lambda r: k_true(r, "plain")), "white_true_snr": tally_of(recs, "white", lambda r: k_true(r, "white")),
         "rule": tally_of(recs, "white", rule)}
    out["confirmation"]["blind"] = {name: {"error_mK": errors(t)} for name, t in T.items()}
    out["confirmation"]["blind"]["rule"].update(regret_vs_white_true_snr_mK=regret(T["rule"], T["white_true_snr"]),
                                                minus_m6_true_snr_mK=regret(T["rule"], T["m6_true_snr"]), chosen_counts=counts(recs, rule))
    out["confirmation"]["acceptance"] = acceptance({"standard": out["confirmation"]["standard"]}, T_conf)
    out["acceptance"] = acceptance(out, T_std)
    if _option("--out"):                                  # 另放的结果里记下用的权重和读的是哪份验证集结果（默认的输出不变）
        out["settings"].update(prior_power=PRIOR_POWER, validation_read_from=str(VALIDATION.relative_to(ROOT)))
    OUT_REP.mkdir(parents=True, exist_ok=True)
    (OUT_REP / "m7_results.json").write_text(dump(out))
    fig_selfcal(out)


def acceptance(out, T_std):
    """对照 docs/phase2_plan.md 里事先定的验收标准。每条给出最不利的数值。"""
    rows = []
    add = lambda name, value, limit, ok: rows.append({"criterion": name, "worst_value": r4(value), "limit": limit, "passed": bool(ok)})
    std = out["standard"]
    if all(cond_key(s, l) in T_std for s in SNRS for l in (0.0, 1.0)):
        d = [T_std[cond_key(s, 1.0)]["rule"].difference(T_std[cond_key(s, 0.0)]["rule"], "bridge_core_background")[0] for s in SNRS]
        add("白化：逐行偏移加倍（1σ）与没有逐行偏移相比，窄桥内部的误差之差 (mK)", max(d, key=abs), "≤ 2", max(np.abs(d)) <= 2)
        d = [std[cond_key(s, 0.0)]["white_tuned"]["minus_m6_mK"][k][0] for s in SNRS for k in ("roi", "bridge_core")]
        add("白化：没有逐行偏移时，白化相对不白化的损失 (mK)", max(d), "≤ 1", max(d) <= 1)
    reg = {key: c["rule"]["regret_vs_white_tuned_mK"] for key, c in std.items()}          # 全部标准条件（信噪比 × 逐行偏移）
    where = lambda key: key[3:].replace("_line", "、行偏移 ") + "σ"
    for name, pick, limit, text in (("规则：评估窗口内相对用真值选的截止长度的差 (mK)", lambda r: r["roi"][0], 3, "≤ 3"),
                                    ("规则：窄桥内部相对用真值选的截止长度的差 (mK)", lambda r: r["bridge_core"][0], 2, "≤ 2"),
                                    ("规则：灾难率（单个样本在评估窗口内的误差超过参照的 1.5 倍）", lambda r: r["catastrophic_rate"], 0.05, "≤ 0.05")):
        worst = max(reg, key=lambda key: pick(reg[key]))
        add(f"{name}，最差的是信噪比 {where(worst)}", pick(reg[worst]), text, pick(reg[worst]) <= limit)
    worst = max(reg, key=lambda key: reg[key]["catastrophic_rate_core"])
    rows.append({"criterion": f"（不在事先定的标准里，供参考）规则：窄桥内部的灾难率，最差的是信噪比 {where(worst)}",
                 "worst_value": reg[worst]["catastrophic_rate_core"], "limit": "—", "passed": None})
    if "mismatch" not in out:                                          # 确认集：只有上面几条
        return rows
    mis = [(n, s, v["rule"]["regret_vs_oracle_global_mK"]["roi"][0]) for n, c in out["mismatch"].items() for s, v in c.items()]
    if mis:
        worst = max(mis, key=lambda x: x[2])
        add(f"规则：模型失配下相对该情形自己的最优截止长度的差 (mK)，最差的是 {worst[0]}、信噪比 {worst[1]}", worst[2], "≤ 5", worst[2] <= 5)
    mis = [(n, s, v["rule_estL"]["regret_vs_oracle_global_mK"]["roi"][0]) for n, c in out["mismatch"].items() for s, v in c.items() if "rule_estL" in v]
    if mis:
        worst = max(mis, key=lambda x: x[2])
        rows.append({"criterion": f"（不在事先定的标准里，供参考）热化长度也用估计值时的同一个差 (mK)，最差的是 {worst[0]}、信噪比 {worst[1]}；"
                                  "参照仍是按 0.86 μm 做反卷积时最好的共同截止长度", "worst_value": r4(worst[2]), "limit": "—", "passed": None})
    sig = [abs(v["sigma_ratio_worst"] - 1) for v in out["noise"].values()]
    add("噪声估计：σ 的相对误差（最差的样本）", max(sig), "≤ 0.10", max(sig) <= 0.10)
    rho = [abs(v["row_fraction_error_worst"]) for v in out["noise"].values() if "row_fraction_error_worst" in v]
    add("噪声估计：逐行偏移比例的误差（最差的样本）", max(rho), "≤ 0.15", max(rho) <= 0.15)
    dev = [abs(v["median_of_temperatures_5_50_95"][1] / v["true_um"] - 1) for v in out["healing_length"].values()]
    add("热化长度：估计的中位数的相对误差", max(dev), "≤ 0.15", max(dev) <= 0.15)
    short = out["mismatch"].get("true_healing_length_0.5um", {})
    if short:
        tap = [v["rule_estL"]["error_mK"]["taper"][0] for v in short.values()]
        add("热化长度：数据是 0.5 μm 时，按估计值做反卷积的展宽段误差 (mK)", max(tap), "< 36.9", max(tap) < 36.9)
    return rows


def fig_selfcal(out):
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10))
    names = {"m6": "M6: plain, cut-off tuned with truth", "white_tuned": "whitened, cut-off tuned with truth",
             "rule": "self-calibrated (whitened + stability rule), assumed $L_{th}$ = 0.86 μm", "rule_estL": "same, $L_{th}$ estimated from the data",
             "oracle_sample": "per-sample best cut-off (not attainable)"}
    colors = {"m6": "C1", "white_tuned": "C3", "rule": "k", "rule_estL": "C4", "oracle_sample": "0.6"}
    snr = np.array(SNRS)
    for ax, region, title in ((axes[0, 0], "bridge_core", "(a) inside the bridge"), (axes[0, 1], "roi", "(b) whole evaluation window")):
        for name in names:
            if name == "oracle_sample" and region != "roi":          # 每个样本各自最好的截止长度是按评估窗口的误差挑的
                continue
            if name not in out["standard"][cond_key(SNRS[0], 0.5)]:
                continue
            vals = [out["standard"][cond_key(s, 0.5)][name]["error_mK"][region] for s in SNRS]
            ax.errorbar(snr, [v[0] for v in vals], yerr=[v[1] for v in vals], fmt="o-", color=colors[name], capsize=3, label=names[name])
        ax.set(xscale="log", xlabel="signal-to-noise ratio", ylabel="rms error of $T_c$ (mK), defect zones excluded",
               title=title + ", row offset 0.5σ", ylim=(0, None))
        ax.legend(fontsize=8)
    ax = axes[0, 2]
    lines = [l for l in LINES if cond_key(SNRS[0], l) in out["standard"]]
    for k, s in enumerate(SNRS[:2]):
        for name in ("m6", "rule"):
            vals = [out["standard"][cond_key(s, l)][name]["error_mK"]["bridge_core"] for l in lines]
            ax.errorbar(lines, [v[0] for v in vals], yerr=[v[1] for v in vals], fmt="o-" if k else "s--", color=colors[name], capsize=3,
                        label=f"{'M6 (plain)' if name == 'm6' else 'self-calibrated'}, SNR {s:g}")
    ax.set(xlabel="row offset / white noise", ylabel="rms error of $T_c$ inside the bridge (mK)", title="(c) Row-offset noise", ylim=(0, None))
    ax.legend(fontsize=8)
    ax = axes[1, 0]
    cases = [(f"SNR {s:g}\noffset {l:g}σ", out["standard"][cond_key(s, l)]["rule"]["regret_vs_white_tuned_mK"]) for s in SNRS for l in lines]
    cases += [("blind", out["blind"]["rule"]["regret_vs_white_true_snr_mK"])] + [(k, v["rule"]["regret_vs_oracle_global_mK"]) for k, v in out["stress"].items()]
    for j, (region, color) in enumerate((("roi", "C0"), ("bridge_core", "C2"))):
        ax.bar(np.arange(len(cases)) + 0.4 * (j - 0.5), [c[1][region][0] for c in cases], 0.4, yerr=[c[1][region][1] for c in cases], capsize=2, color=color,
               label="evaluation window" if region == "roi" else "inside the bridge")
    conf = out.get("confirmation")
    if conf:                                                           # 确认集（新种子）：同样的条件，画成空心菱形
        extra = [conf["standard"][cond_key(s, l)]["rule"]["regret_vs_white_tuned_mK"] for s in SNRS for l in lines] + [conf["blind"]["rule"]["regret_vs_white_true_snr_mK"]]
        for j, (region, color) in enumerate((("roi", "C0"), ("bridge_core", "C2"))):
            ax.errorbar(np.arange(len(extra)) + 0.4 * (j - 0.5), [e[region][0] for e in extra], yerr=[e[region][1] for e in extra], fmt="D", ms=5, mfc="w", mec="k",
                        ecolor="k", capsize=2, label="confirmation set (new seeds)" if j == 0 else None)
    ax.axhline(3, color="C0", lw=0.8, ls=":")
    ax.axhline(2, color="C2", lw=0.8, ls=":")
    ax.set_xticks(np.arange(len(cases)))
    ax.set_xticklabels([c[0] for c in cases], fontsize=6, rotation=60)
    ax.set(ylabel="error of the rule minus error with truth-tuned cut-off (mK)",
           title="(d) Cost of not knowing the truth\n(bars: test set; dotted: limits set in advance; stress cases: vs best common cut-off)")
    ax.title.set_fontsize(10)
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    order = [("0.5um", "true 0.5 μm"), ("0.86um", "true 0.86 μm"), ("1.5um", "true 1.5 μm")]
    for k, (tag, _) in enumerate(order):
        for j, s in enumerate(SNRS):
            st = out["healing_length"].get(f"{tag}_snr{s:g}")
            if st is None:
                continue
            lo, med, hi = st["lower_5_50_95"]
            ax.errorbar(k + 0.2 * (j - 1), med, yerr=[[med - lo], [hi - med]], fmt="o", color=f"C{j}", capsize=3, label=f"SNR {s:g}" if k == 0 else None)
            ax.hlines(st["true_um"], k - 0.4, k + 0.4, color="k", lw=1)
    ax.set_xticks(range(3))
    ax.set_xticklabels([n for _, n in order])
    ax.set(ylabel="estimated healing length, lower end (μm)", yscale="log", title="(e) Healing length from the signal tail\n(median and 5–95 % over test samples; black: true value)")
    ax.legend(fontsize=8)
    ax = axes[1, 2]
    mm = [(k, v) for k, v in out["mismatch"].items()]
    labels = {"true_healing_length_0.5um": "true $L_{th}$\n0.5 μm", "true_healing_length_1.5um": "true $L_{th}$\n1.5 μm", "transition_width_0.04K": "width\n0.04 K",
              "bridge_boundary_25nm": "boundary\n25 nm", "bridge_boundary_moved_150nm": "boundary\nmoved"}
    key30 = f"{SNRS[1]:g}"
    for j, (name, color, lab) in enumerate((("m6", "C1", "M6 (assumes 0.86 μm, truth-tuned)"), ("rule", "k", "self-calibrated, assumes 0.86 μm"),
                                             ("rule_estL", "C4", "self-calibrated, estimated $L_{th}$"))):
        xs = [i for i, (_, v) in enumerate(mm) if name in v[key30]]
        ax.bar(np.array(xs) + 0.27 * (j - 1), [mm[i][1][key30][name]["error_mK"]["taper"][0] for i in xs], 0.27,
               yerr=[mm[i][1][key30][name]["error_mK"]["taper"][1] for i in xs], capsize=2, color=color, label=lab)
    ax.set_xticks(np.arange(len(mm)))
    ax.set_xticklabels([labels.get(k, k) for k, _ in mm], fontsize=8)
    ax.set(ylabel="rms error of $T_c$ in the tapers (mK)", title=f"(f) Model mismatch, SNR {SNRS[1]:g}, first 100 test seeds")
    ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=0.3)
    fig.suptitle("M7 · Self-calibrated deconvolution on SYNTHETIC test data (noise level and cut-off length taken from the data itself; "
                 "healing length: ASSUMED 0.86 μm unless marked as estimated)", fontsize=11)
    fig.tight_layout()
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG / "m7_selfcal.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- 表格
def stage_tables():
    """把 m7_validation.json 和 m7_results.json 里的数字排成 Markdown 表格。报告里的数取自这些表。"""
    pm = lambda v: "—" if v is None or v[0] is None else f"{v[0]:.3g} ± {v[1]:.2g}"
    four = lambda e: " / ".join(f"{e[k][0]:.3g}" for k in REG)
    val = json.loads(VALIDATION.read_text())
    if _option("--out"):
        print(f"> 另放的结果（`--prior-power {PRIOR_POWER:g} --out`）：测试集各表是 p = |j|^{PRIOR_POWER:g} 下算的。验证集的表读的是 `{VALIDATION.relative_to(ROOT)}`"
              + ("（入库的 |j|² 结果）；\"相对验证集上用真值选的截止长度\"的各项和 M6 查表的参照是 |j|² 下定的，在这里不适用，要看 oracle（同一批样本上最好的截止长度）那几列。\n"
                 if VALIDATION.parent != OUT_REP else "。\n"))
    C = val["conditions"]
    tol = f"{1e3 * float(SELF['tolerance']):g}"
    print("## 验证集（规则是在改动前的验证集上定的；这里是窄桥改成 1.30 μm 后按原样重跑的结果）\n")
    print("### 表 V1 用真值选截止长度时的误差 (mK)：不白化 / 白化。评估窗口、窄桥内部\n")
    print("| 信噪比 | 行偏移 | 不白化：截止长度 (nm) | 评估窗口 | 窄桥内部 | 白化：截止长度 (nm) | 评估窗口 | 窄桥内部 |\n|---|---|---|---|---|---|---|---|")
    for key, c in C.items():
        snr, line = key[3:].split("_line")
        a, b = c["plain"]["tuned_with_truth"], c["white"]["tuned_with_truth"]
        print(f"| {snr} | {line} | {a['cutoff_nm']:.0f} | {pm(a['error_mK']['roi'])} | {pm(a['error_mK']['bridge_core'])} | "
              f"{b['cutoff_nm']:.0f} | {pm(b['error_mK']['roi'])} | {pm(b['error_mK']['bridge_core'])} |")
    print("\n### 表 V2 稳定性规则（白化）：各容差下相对\"用真值选\"的差 (mK)，评估窗口 / 窄桥内部；灾难率；选中各截止长度的样本数\n")
    print("| 信噪比 | 行偏移 | " + " | ".join(f"容差 {t:g} mK" for t in val["tolerances_mK"]) + " |\n|---|---|" + "---|" * len(val["tolerances_mK"]))
    for key, c in C.items():
        snr, line = key[3:].split("_line")
        cells = []
        for t in val["tolerances_mK"]:
            r = c["white"]["stability_rule"][f"{t:g}"]
            g = r["regret_mK"]
            cells.append(f"{pm(g['roi'])} / {pm(g['bridge_core'])}；{g['catastrophic_rate']:.2f}；{r['chosen_counts']}")
        print(f"| {snr} | {line} | " + " | ".join(cells) + " |")
    print(f"\n### 表 V3 各种选法相对\"白化、用真值选\"的差 (mK)，行偏移 0.5σ：评估窗口 / 窄桥内部；选中各截止长度的样本数（截止长度 {val['cutoffs_nm']} nm）\n")
    print("所有列用同一个参照（白化、在验证集上用真值选一个共同的截止长度）。后四列是不白化的拟合，所以差里也含\"没有白化\"的代价。\n")
    print("| 信噪比 | 稳定性规则（白化，容差 " + tol + " mK） | 旧规则（它和所有更长的都稳定，已放弃） | 稳定性规则（不白化） | 参数自助法（白化） | 真实的预测风险最小 | GCV | UPRE | 偏差原理 |\n|---|---|---|---|---|---|---|---|---|")
    cell = lambda r: f"{pm(r['regret_mK']['roi'])} / {pm(r['regret_mK']['bridge_core'])}；{r['chosen_counts']}"
    for snr in SNRS:
        c = C[cond_key(snr, 0.5)]
        print(f"| {snr:g} | {cell(c['white']['stability_rule'][tol])} | {cell(c['white']['rule_all_longer_stable'])} | {cell(c['plain']['stability_rule'][tol])} | {cell(c['bootstrap_rule'])} | "
              + " | ".join(cell(c["predictive_rules"][n]) for n in ("true_predictive_risk", "gcv", "upre", "discrepancy")) + " |")
    print("\n同一张表，没有逐行偏移（行偏移 0）时的预测误差类规则；用真值选出的截止长度下标：不白化 / 白化\n")
    print("| 信噪比 | 用真值选的下标 | 真实的预测风险最小 | GCV | UPRE | 偏差原理 |\n|---|---|---|---|---|---|")
    for line in (0.0, 0.5):
        for snr in SNRS:
            c = C.get(cond_key(snr, line))
            if c is None or "predictive_rules" not in c:
                continue
            print(f"| {snr:g}（行偏移 {line:g}σ） | {c['plain']['tuned_with_truth']['index']} / {c['white']['tuned_with_truth']['index']} | "
                  + " | ".join(cell(c["predictive_rules"][n]) for n in ("true_predictive_risk", "gcv", "upre", "discrepancy")) + " |")
    print("\n残差的方差 / 噪声的方差（中位数，随截止长度）：")
    for snr in SNRS:
        print(f"- 信噪比 {snr:g}：{C[cond_key(snr, 0.5)]['predictive_rules']['residual_over_noise_variance_median']}")
    print("\n### 表 V4 热化长度的估计 (μm)，验证集：各温度估计的中位数 / 取最小的（工作值），5%、50%、95% 分位\n")
    print("| 真值 | 信噪比 | 样本数 | 中位数 | 工作值（各温度里最小的） | 工作值的范围 | 工作值大于真值的比例 | 各温度一致的比例 |\n|---|---|---|---|---|---|---|---|")
    hl = {f"0.86um_snr{snr:g}": C[cond_key(snr, 0.5)]["healing_length"] for snr in SNRS}
    hl.update(val["healing_length_other_films"])
    hrow = lambda k, h: (f"| {h['true_um']} | {k.split('snr')[1]} | {h['n']} | {h['median_of_temperatures_5_50_95']} | {h['lower_5_50_95']} | "
                         f"{h['lower_min_max']} | {h['fraction_lower_above_true']} | {h['fraction_consistent']} |")
    for k, h in sorted(hl.items(), key=lambda kv: (kv[1]["true_um"], float(kv[0].split("snr")[1]))):
        print(hrow(k, h))
    path = OUT_REP / "m7_results.json"
    if not path.exists():
        print("\n（还没有运行 python scripts/run_m7.py test）")
        return
    out = json.loads(path.read_text())
    names = {"m6": "M6 的做法（不白化，用真值选）", "white_tuned": "白化，用真值选", "rule": "自校准（白化 + 稳定性规则）",
             "rule_estL": "自校准，热化长度也用估计值", "rule_plain": "稳定性规则，不白化", "bootstrap": "参数自助法", "lookup": "按估计的信噪比查表",
             "oracle_global": "这批样本上最好的共同截止长度", "oracle_sample": "每个样本各自最好的截止长度"}
    print("\n## 测试集（规则定下来以后才跑；2026-11-21 重跑时规则和容差没有重调）\n")
    print("### 表 1 背景 Tc 的方均根误差 (mK)，行偏移 0.5σ：评估窗口 / 窄桥内部 / 窄桥两端 / 展宽段\n")
    print("| 做法 | " + " | ".join(f"信噪比 {s:g}" for s in SNRS) + " |\n|---|" + "---|" * len(SNRS))
    for n, label in names.items():
        if n in out["standard"][cond_key(SNRS[0], 0.5)]:
            print(f"| {label} | " + " | ".join(four(out["standard"][cond_key(s, 0.5)][n]["error_mK"]) for s in SNRS) + " |")
    def table2(std, blind):
        print("| 条件 | 减\"白化、用真值选\"：评估窗口 / 窄桥内部 / 窄桥两端 | 减 M6 的做法：评估窗口 / 窄桥内部 | 灾难率：评估窗口 / 窄桥内部 | 选中的截止长度 |\n|---|---|---|---|---|")
        for key, c in std.items():
            r = c["rule"]
            a, b = r["regret_vs_white_tuned_mK"], r["minus_m6_mK"]
            print(f"| 信噪比 {key[3:].replace('_line', '，行偏移 ')}σ | {pm(a['roi'])} / {pm(a['bridge_core'])} / {pm(a['bridge_ends'])} | {pm(b['roi'])} / {pm(b['bridge_core'])} | "
                  f"{a['catastrophic_rate']:.3f} / {a['catastrophic_rate_core']:.3f} | {r['chosen_counts']} |")
        b = blind["rule"]
        a = b["regret_vs_white_true_snr_mK"]
        print(f"| 盲测（信噪比和行偏移随机） | {pm(a['roi'])} / {pm(a['bridge_core'])} / {pm(a['bridge_ends'])} | "
              f"{pm(b['minus_m6_true_snr_mK']['roi'])} / {pm(b['minus_m6_true_snr_mK']['bridge_core'])} | {a['catastrophic_rate']:.3f} / {a['catastrophic_rate_core']:.3f} | {b['chosen_counts']} |")

    print("\n### 表 2 自校准相对各参照的差 (mK)；灾难率；选中各截止长度的样本数\n")
    table2(out["standard"], out["blind"])
    print("\n盲测按真实的逐行偏移分段：评估窗口 / 窄桥内部 (mK)\n")
    print("| 逐行偏移 / 白噪声 | 样本数 | M6 的做法（知道真实信噪比查表） | 白化（知道真实信噪比查表） | 自校准 |\n|---|---|---|---|---|")
    two = lambda e: f"{e['roi'][0]:.3g} / {e['bridge_core'][0]:.3g}"
    for rng_, part in out["blind"]["by_row_offset"].items():
        print(f"| {rng_} | {part['n']} | {two(part['m6_true_snr'])} | {two(part['white_true_snr'])} | {two(part['rule'])} |")
    # 信噪比 100、窄桥内部：把验证集和测试集合起来看规则相对"白化、用真值选"的差
    print("\n窄桥内部、行偏移 0.5σ：规则减\"白化、用真值选\"(mK)，验证集 / 测试集 / 两者合并；去掉贡献最大的 5 个样本以后（合并）\n")
    for snr in SNRS:
        parts = [C[cond_key(snr, 0.5)]["white"]["frozen_rule_core_samples"], out["standard"][cond_key(snr, 0.5)]["rule"]["core_samples"]]
        def diff(ps, drop=0):
            sq, ref, n = (np.concatenate([p[k] for p in ps]) for k in ("sq", "sq_ref", "n"))
            keep = np.argsort(sq - ref)[: len(sq) - drop]
            a, b = m6.Tally(), m6.Tally()
            a.rows = [{"sq_x": sq[j], "n_x": n[j]} for j in keep]
            b.rows = [{"sq_x": ref[j], "n_x": n[j]} for j in keep]
            return pm(a.difference(b, "x"))
        print(f"- 信噪比 {snr:g}：{diff(parts[:1])} / {diff(parts[1:])} / {diff(parts)}；去掉 5 个：{diff(parts, 5)}")
    print("\n### 表 3 逐行偏移：窄桥内部 / 评估窗口的误差 (mK)\n")
    print("| 信噪比 | 行偏移 | M6 的做法 | 白化，用真值选 | 自校准 |\n|---|---|---|---|---|")
    for key, c in out["standard"].items():
        snr, line = key[3:].split("_line")
        print(f"| {snr} | {line} | " + " | ".join(f"{pm(c[n]['error_mK']['bridge_core'])} / {pm(c[n]['error_mK']['roi'])}" for n in ("m6", "white_tuned", "rule")) + " |")
    print("\n### 表 4 压力测试（噪声不是规则假设的那种，信噪比 30）：评估窗口 / 窄桥内部 / 窄桥两端 / 展宽段 (mK)\n")
    print("| 噪声 | M6 的做法 | 自校准 | 这批样本上最好的共同截止长度 | 自校准减最好的（评估窗口 / 窄桥内部） | σ 估计 / 真值 |\n|---|---|---|---|---|---|")
    for kind, c in out["stress"].items():
        g = c["rule"]["regret_vs_oracle_global_mK"]
        print(f"| {c['what']} | {four(c['m6']['error_mK'])} | {four(c['rule']['error_mK'])} | {four(c['oracle_global']['error_mK'])}（{c['oracle_global']['cutoff_nm']:.0f} nm） | "
              f"{pm(g['roi'])} / {pm(g['bridge_core'])} | {c['noise_estimate']['sigma_ratio_mean']} |")
    print("\n### 表 4b 快轴的方向（逐行偏移 0.5σ）：快轴垂直于窄桥时的误差，和它减去快轴沿窄桥时的差。评估窗口 / 窄桥内部 (mK)\n")
    print("| 信噪比 | M6 的做法 | 减沿窄桥 | 白化，用真值选 | 减沿窄桥 | 自校准 | 减沿窄桥 | 行偏移比例的估计误差（平均） |\n|---|---|---|---|---|---|---|---|")
    for snr in SNRS:
        c = out["fast_axis"][f"{snr:g}"]
        cells = []
        for n in ("m6", "white_tuned", "rule"):
            cells += [two(c[n]["error_mK"]), f"{pm(c[n]['minus_along_mK']['roi'])} / {pm(c[n]['minus_along_mK']['bridge_core'])}"]
        print(f"| {snr:g} | " + " | ".join(cells) + f" | {c['noise_estimate']['row_fraction_error_mean']} |")
    print("\n### 表 5 噪声估计\n")
    print("| 条件 | σ 估计 / 真值：平均 ± 标准差（最差） | 行偏移比例的误差：平均 ± 标准差（最差） |\n|---|---|---|")
    for key, n in out["noise"].items():
        rho = f"{n['row_fraction_error_mean']:.3g} ± {n['row_fraction_error_sd']:.2g}（{n['row_fraction_error_worst']:.3g}）" if "row_fraction_error_mean" in n else "—"
        print(f"| {key} | {n['sigma_ratio_mean']:.4g} ± {n['sigma_ratio_sd']:.2g}（{n['sigma_ratio_worst']:.4g}） | {rho} |")
    print("\n### 表 6 热化长度的估计 (μm)，测试集\n")
    print("| 真值 | 信噪比 | 样本数 | 中位数 | 工作值（各温度里最小的） | 工作值的范围 | 工作值大于真值的比例 | 各温度一致的比例 |\n|---|---|---|---|---|---|---|---|")
    for k, h in sorted(out["healing_length"].items(), key=lambda kv: (kv[1]["true_um"], float(kv[0].split("snr")[1]))):
        print(hrow(k, h))
    print("\n热化长度没变（0.86 μm）、别的地方失配时的估计：\n")
    print("| 情形 | 信噪比 | 中位数 5/50/95% | 工作值 5/50/95% | 各温度一致的比例 |\n|---|---|---|---|---|")
    for k, h in out["healing_length_other_mismatch"].items():
        print(f"| {k.split('_snr')[0]} | {k.split('_snr')[1]} | {h['median_of_temperatures_5_50_95']} | {h['lower_5_50_95']} | {h['fraction_consistent']} |")
    print("\n按估计的热化长度做反卷积时，估计不可用、退回 0.86 μm 的样本比例：")
    print("- 主测试集（0.86 μm）：" + "、".join(f"信噪比 {s:g}：{out['standard'][cond_key(s, 0.5)]['rule_estL']['fallback_fraction']}" for s in SNRS))
    for name in ("true_healing_length_0.5um", "true_healing_length_1.5um"):
        print(f"- {name}：" + "、".join(f"信噪比 {s}：{r['rule_estL']['fallback_fraction']}" for s, r in out["mismatch"][name].items()))
    def table7(block):
        print("| 情形 | 信噪比 | M6 的做法 | 白化，M6 用的截止长度 | 自校准 | 自校准，热化长度用估计值 | 这批样本上最好的共同截止长度 | 自校准减最好的（评估窗口） | 用估计值减不用（评估窗口 / 展宽段） |\n|---|---|---|---|---|---|---|---|---|")
        for name, c in block.items():
            for snr, r in c.items():
                has = "rule_estL" in r
                est = four(r["rule_estL"]["error_mK"]) + f"（用 {r['rule_estL']['length_used_um_5_50_95']} μm）" if has else "—"
                gain = f"{pm(r['rule_estL']['minus_rule_mK']['roi'])} / {pm(r['rule_estL']['minus_rule_mK']['taper'])}" if has else "—"
                tag = f"{snr}（实际 {r['snr_actual_median']:.3g}）" if "snr_actual_median" in r else snr
                print(f"| {name} | {tag} | {four(r['m6']['error_mK'])} | {four(r['white_tuned']['error_mK'])} | {four(r['rule']['error_mK'])} | {est} | "
                      f"{four(r['oracle_global']['error_mK'])}（{r['oracle_global']['cutoff_nm']:.0f} nm） | {pm(r['rule']['regret_vs_oracle_global_mK']['roi'])} | {gain} |")

    print("\n### 表 7 模型失配（方法按 0.86 μm、0.02 K），信噪比相同：评估窗口 / 窄桥内部 / 窄桥两端 / 展宽段 (mK)\n")
    table7(out["mismatch"])
    print("\n### 表 7b 热化长度失配，噪声的绝对大小与主测试集相同（括号里是这组数据实际的信噪比，中位数）\n")
    table7(out["mismatch_equal_noise"])
    verdict = lambda a: "—" if a["passed"] is None else "达到" if a["passed"] else "没达到"
    print("\n### 表 8 验收标准（docs/phase2_plan.md 里事先定的）\n")
    print("| 标准 | 最不利的数值 | 要求 | 结果 |\n|---|---|---|---|")
    for a in out["acceptance"]:
        print(f"| {a['criterion']} | {a['worst_value']} | {a['limit']} | {verdict(a)} |")
    conf = out["confirmation"]
    print(f"\n### 表 9 确认集：{conf['what']}\n")
    print("背景 Tc 的方均根误差 (mK)，评估窗口 / 窄桥内部 / 窄桥两端 / 展宽段\n")
    print("| 条件 | M6 的做法 | 白化，用真值选 | 自校准 |\n|---|---|---|---|")
    for key, c in conf["standard"].items():
        print(f"| 信噪比 {key[3:].replace('_line', '，行偏移 ')}σ | " + " | ".join(four(c[n]["error_mK"]) for n in ("m6", "white_tuned", "rule")) + " |")
    print("| 盲测 | " + " | ".join(four(conf["blind"][n]["error_mK"]) for n in ("m6_true_snr", "white_true_snr", "rule")) + " |")
    print()
    table2(conf["standard"], conf["blind"])
    print("\n| 标准（确认集） | 最不利的数值 | 要求 | 结果 |\n|---|---|---|---|")
    for a in conf["acceptance"]:
        print(f"| {a['criterion']} | {a['worst_value']} | {a['limit']} | {verdict(a)} |")


# ---------------------------------------------------------------- 事后的诊断
def stage_diag():
    """用存下来的逐样本结果回答几个"为什么"。这些都是看过测试集以后才做的分析，不是验收，也没有据此改规则。"""
    val = json.loads(VALIDATION.read_text())["conditions"]
    load = lambda label: pickle.loads((CACHE / (label.replace(" ", "_") + ".pkl")).read_bytes())
    k_ref = lambda snr, line: val[cond_key(snr, line)]["white"]["tuned_with_truth"]["index"]
    sets = ("验证集", "测试集", "确认集")
    pm = lambda v: f"{v[0]:.2f} ± {v[1]:.2f}"
    nm = lambda j: f"{CUT[j] * 1e9:.0f}"
    print("# M7 事后的诊断\n")
    print("由 `python scripts/run_m7.py diag` 生成。全部是合成数据，是看过测试集和确认集以后做的分析：只用来解释结果，不是验收，规则没有据此改动。\n")
    print("## 1 信噪比 10：规则相对\"白化、用真值选\"的差来自哪里（评估窗口，mK）\n")
    print("\"≥290 nm 的改用参照\"：只把选到 290–400 nm 的样本换成参照的截止长度，别的不动，看差还剩多少。\n")
    print("| 数据 | 行偏移 | 规则 | ≥290 nm 的改用参照 | 选择最长取 210 nm | 最长取 155 nm | 去掉差最大的 2 个样本 | 选 ≥155 / ≥290 nm 的样本 | 灾难样本数（其中选了 ≥290 nm 的） | 差最大的 2 个样本：选的截止长度 (nm)、规则的误差、参照的误差 (mK) |\n|---|---|---|---|---|---|---|---|---|---|")
    for name in sets:
        for line in LINES:
            recs = load(f"{name} 信噪比 10 行偏移 {line:g}")
            k = k_ref(10.0, line)
            ref, full = tally_of(recs, "white", lambda r: k), tally_of(recs, "white", rule)
            picks = np.array([rule(r) for r in recs])
            e_rule, e_ref = (1e3 * np.array([sample_error(row) for row in t.rows]) for t in (full, ref))
            order = np.argsort(e_ref - e_rule)[:2]
            keep = [j for j in range(len(recs)) if j not in order]
            a, b = m6.Tally(), m6.Tally()
            a.rows, b.rows = [full.rows[j] for j in keep], [ref.rows[j] for j in keep]
            cat = e_rule > 1.5 * e_ref
            capped = [pm(tally_of(recs, "white", lambda r, c=c: min(rule(r), c)).difference(ref, "roi_background")) for c in (6, 5)]
            swapped = pm(tally_of(recs, "white", lambda r: k if rule(r) >= 7 else rule(r)).difference(ref, "roi_background"))
            worst = "；".join(f"{nm(picks[j])}、{e_rule[j]:.0f}、{e_ref[j]:.0f}" for j in order)
            print(f"| {name} | {line:g}σ | {pm(full.difference(ref, 'roi_background'))} | {swapped} | {capped[0]} | {capped[1]} | {pm(a.difference(b, 'roi_background'))} | "
                  f"{int((picks >= 5).sum())} / {int((picks >= 7).sum())}（共 {len(recs)}） | {int(cat.sum())}（{int((cat & (picks >= 7)).sum())}） | {worst} |")
    print("\n## 2 信噪比 100：窄桥内部，规则与\"白化、用真值选\"逐样本比较 (mK)\n")
    print("| 数据 | 行偏移 | 选得比参照短的比例 | 逐样本差的中位数（选短了的样本） | 差超过 10 mK 的样本数 | 差最大的 3 个 |\n|---|---|---|---|---|---|")
    for name in sets:
        for line in LINES:
            recs = load(f"{name} 信噪比 100 行偏移 {line:g}")
            k = k_ref(100.0, line)
            picks = np.array([rule(r) for r in recs])
            d = 1e3 * np.array([sample_error(r["rows_white"][p], "bridge_core") - sample_error(r["rows_white"][k], "bridge_core") for r, p in zip(recs, picks)])
            print(f"| {name} | {line:g}σ | {np.mean(picks < k):.2f} | {np.median(d[picks < k]):.2f} | {int((d > 10).sum())}（共 {len(recs)}） | {np.sort(d)[-3:].round(1).tolist()} |")
    print("\n## 3 热化长度：工作值（各温度的估计里最小的）与真值之比，测试集\n")
    print("| 真值 | 信噪比 | 工作值 / 真值的中位数 | 通过一致性检查的比例 | 通过检查而工作值偏大 15% 以上的比例 | 通过检查的样本里工作值 / 真值最大是 |\n|---|---|---|---|---|---|")
    fl = films()
    for tag, label in (("0.5um", "true_healing_length_0.5um 信噪比 {s:g}"), ("0.86um", "测试集 信噪比 {s:g} 行偏移 0.5"), ("1.5um", "true_healing_length_1.5um 信噪比 {s:g}")):
        true = healing_length(fl[tag])
        for snr in SNRS:
            L = [r["L"] for r in load(label.format(s=snr)) if r["L"]["lower"] is not None]
            low, ok = np.array([e["lower"] for e in L]) / true, np.array([e["consistent"] for e in L])
            print(f"| {true * 1e6:.2f} μm | {snr:g} | {np.median(low):.3f} | {ok.mean():.2f} | {np.mean(ok & (low > 1.15)):.3f} | {low[ok].max():.2f} |")
    print("\n## 4 给规则选的截止长度加上限 155 nm 会怎样（没有采用；评估窗口 / 窄桥内部 / 展宽段，mK，行偏移 0.5σ）\n")
    print("| 数据 | 信噪比 | 现在的规则 | 最长取 155 nm |\n|---|---|---|---|")
    three = lambda t: " / ".join(f"{1e3 * t.rmse(k + '_background'):.1f}" for k in ("roi", "bridge_core", "taper"))
    cases = [("测试集", "测试集 信噪比 {s:g} 行偏移 0.5"), ("确认集", "确认集 信噪比 {s:g} 行偏移 0.5")]
    cases += [(n, n + " 信噪比 {s:g}") for n in ("true_healing_length_0.5um", "true_healing_length_1.5um", "transition_width_0.04K",
                                                   "bridge_boundary_25nm", "bridge_boundary_moved_150nm")]
    for name, label in cases:
        for snr in SNRS:
            recs = load(label.format(s=snr))
            print(f"| {name} | {snr:g} | {three(tally_of(recs, 'white', rule))} | {three(tally_of(recs, 'white', lambda r: min(rule(r), 5)))} |")


if __name__ == "__main__":
    t0 = time.time()
    if STAGE in ("val", "all"):
        stage_val()
    if STAGE in ("test", "all"):
        stage_test()
    if STAGE == "figures":
        fig_validation(json.loads(VALIDATION.read_text()))
        fig_selfcal(json.loads((OUT_REP / "m7_results.json").read_text()))
    if STAGE == "tables":
        stage_tables()
    elif STAGE == "diag":
        stage_diag()
    else:
        print(f"完成（{STAGE}），用时 {time.time() - t0:.0f} s")

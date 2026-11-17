#!/usr/bin/env python
"""M7 入口：自校准的反卷积。不靠真值，从数据本身定噪声水平、热化长度和截止长度，再做反卷积。

用法：
  python scripts/run_m7.py val      在验证集上比较各种选法，写 reports/m7_validation.json 和 figures/m7_validation.png。
                                    规则和容差在这一步定下来（写进 params/default.yaml 的 inverse.selfcal），之后才跑 test。
  python scripts/run_m7.py test     用定下来的规则在测试集和模型失配的数据上评估，写 reports/m7_results.json 和 figures/m7_selfcal.png
  python scripts/run_m7.py tables   把两个结果文件里的数字排成表格（Markdown，打印到屏幕）
  python scripts/run_m7.py figures  只根据两个结果文件重画图
  python scripts/run_m7.py all      依次做 val 和 test
  加 --quick：用很少的样本把流程走一遍，结果写到 data/wp4/quick/，只用来检查代码。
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
_W = {}                                               # 每个工作进程自己的评估环境


# ---------------------------------------------------------------- 噪声条件
def make_noisy(clean, cond, i, seed0):
    """按条件 cond 给第 i 个样本加噪声。返回 (带噪声的图, 白噪声的真实标准差, 逐行偏移的真实比例, 真实信噪比)。

    standard：M6 的噪声（白噪声加逐行偏移），随机数种子与 M6 相同。blind：每个样本的信噪比（8–150，对数均匀）
    和逐行偏移比例（0–1.5）随机。其余是只用于评估的压力测试（ASSUMED），信噪比 30：
      walk   逐行偏移沿慢轴做随机游走（相邻两行的偏移相关），每一步的标准差是 0.25σ；
      smear  白噪声沿快轴经过一个单极点低通（时间常数 1.5 个像素，锁相的时间常数），方差保持 σ²，另加 0.5σ 的逐行偏移；
      gain   每一行的信号乘以 1 + g，g 的标准差 5%（针尖–样品耦合逐行起伏），另加 M6 的噪声。
    """
    kind = cond["kind"]
    peak = float(np.abs(clean).max())
    if kind == "standard":
        snr, line = cond["snr"], cond["line"]
        return m6.noisy(clean, snr, seed0 + i, line).astype(float), peak / snr, line, snr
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
        return m6.noisy(clean * gain, snr, seed0 + i, 0.5).astype(float), sigma, 0.5, snr
    raise ValueError(kind)


# ---------------------------------------------------------------- 一个样本的全部计算（在工作进程里）
def _init():
    bench = m6.Bench()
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
        decs[length] = bl.ThermalDeconvolver(bench.geom, length, bench.cfg.tip_radius)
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
    S, sigma, line, snr = make_noisy(clean, cond, i, job["seed0"])
    nz = sc.estimate_noise(S, bench.mask)
    rec = {"i": i, "sigma_true": sigma, "line_true": line, "snr_true": snr, "sigma": nz["sigma"], "rho": nz["row_fraction"],
           "snr_est": float(bl.smooth_in_film(S, bench.mask, 1.5).max() / nz["sigma"]), "L": est.estimate(S, nz)}
    rng = np.random.default_rng(11_000_000 + i)
    roi, temps, dec = bench.reg["roi"], bench.temps, bench.dec
    curve, maps = sc.stability_curve(dec, S, temps, CUT, nz, rng, region=roi, n_draws=N_DRAWS, whiten=True)
    rec["stab_white"], rec["rows_white"] = curve, [_row(mp, truth) for mp in maps]
    if "plain" in want:
        curve_p, maps_p = sc.stability_curve(dec, S, temps, CUT, nz, rng, region=roi, n_draws=N_DRAWS, whiten=False)
        rec["stab_plain"] = curve_p
    else:
        maps_p = [sc.tc_map(dec, S, temps, c) for c in CUT]
    rec["rows_plain"] = [_row(mp, truth) for mp in maps_p]
    if "boot" in want:
        pilot = CUT[sc.choose_cutoff(CUT, curve, float(SELF["tolerance"]))]
        rec["boot"] = sc.bootstrap_curve(dec, S, temps, CUT, nz, rng, pilot, region=roi, n_draws=N_DRAWS)
    if "pred" in want:
        rec["pred"] = sc.predictive_rules(dec, S, CUT, nz, rng, clean=clean)
    if "estL" in want:
        if rec["L"]["lower"] is not None and rec["L"]["consistent"]:
            Lq = float(LENGTHS[max(int(np.searchsorted(LENGTHS, rec["L"]["lower"], side="right")) - 1, 0)])   # 取不大于估计值的那一档
            curve_l, maps_l = sc.stability_curve(_dec_for(Lq), S, temps, CUT, nz, rng, region=roi, n_draws=N_DRAWS, whiten=True)
            rec["L_used"], rec["stab_estL"], rec["rows_estL"] = Lq, curve_l, [_row(mp, truth) for mp in maps_l]
        else:                                                         # 估计不可信：沿用假设的热化长度
            rec["L_used"], rec["stab_estL"], rec["rows_estL"] = None, rec["stab_white"], rec["rows_white"]
    return rec


def run(data, cond, want=(), seed0=8_000_000, width=None, label=""):
    """对数据集 data 的每个样本在条件 cond 下做 analyse（4 个进程）。"""
    defects = json.loads(str(data["defects"]))
    jobs = [{"i": i, "clean": data["stack"][i], "tc": data["tc"][i].astype(float), "defect_mask": data["defect_mask"][i],
             "defects": defects[i], "cond": cond, "want": set(want), "seed0": seed0, "width": width} for i in range(len(data["tc"]))]
    t0 = time.time()
    if "pool" not in _W:                                  # 进程池只建一次：每个进程里的分解可以一直用
        _W["pool"] = Pool(4, initializer=_init)
    recs = _W["pool"].map(analyse, jobs, chunksize=2)
    print(f"  {label or cond}: {len(recs)} 个样本，{time.time() - t0:.0f} s", flush=True)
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
    """t 减 ref 的误差之差 (mK) 和配对自助法的标准差；另给"灾难率"：单个样本在评估窗口内的误差超过 ref 的 1.5 倍的比例。"""
    out = {k: t.difference(ref, k + "_background") for k in REG}
    out["catastrophic_rate"] = r4(float(np.mean([sample_error(a) > 1.5 * sample_error(b) for a, b in zip(t.rows, ref.rows)])))
    return out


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
    out = {"note": "验证集（合成数据）。这一步用来定规则和容差，可以反复看；测试集只在规则定下来以后跑一次。",
           "cutoffs_nm": [r4(c * 1e9) for c in CUT], "tolerances_mK": [1e3 * t for t in TOLS], "conditions": {}}
    for snr in SNRS:
        for line in ((0.5,) if QUICK else LINES):
            want = ("plain", "boot", "pred") if line == 0.5 else ("plain",)
            recs = run(val, {"kind": "standard", "snr": snr, "line": line}, want, seed0=7_000_000, label=f"验证集 信噪比 {snr:g} 行偏移 {line:g}")
            c = {"noise": noise_stats(recs)}
            for variant in ("plain", "white"):
                k_val = best_global(recs, variant)
                ref = tally_of(recs, variant, lambda r: k_val)
                v = {"error_vs_cutoff_mK": curves(recs, variant), "stability_median_mK": [r4(1e3 * x) for x in np.median([r["stab_" + variant] for r in recs], axis=0)],
                     "tuned_with_truth": {"cutoff_nm": r4(CUT[k_val] * 1e9), "index": k_val, "error_mK": errors(ref)},
                     "per_sample_oracle_mK": errors(tally_of(recs, variant, lambda r: best_per_sample(r, variant))), "stability_rule": {}}
                for tol in TOLS:
                    t = tally_of(recs, variant, lambda r: rule(r, variant, tol))
                    picks = np.bincount([rule(r, variant, tol) for r in recs], minlength=len(CUT))
                    v["stability_rule"][f"{1e3 * tol:g}"] = {"error_mK": errors(t), "regret_mK": regret(t, ref), "chosen_counts": picks.tolist()}
                c[variant] = v
            if "boot" in want:
                ref = tally_of(recs, "white", lambda r: c["white"]["tuned_with_truth"]["index"])
                t = tally_of(recs, "white", lambda r: int(np.argmin(r["boot"])))
                c["bootstrap_rule"] = {"error_mK": errors(t), "regret_mK": regret(t, ref),
                                       "chosen_counts": np.bincount([int(np.argmin(r["boot"])) for r in recs], minlength=len(CUT)).tolist()}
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
                    c["predictive_rules"][name] = {"error_mK": errors(t), "regret_mK": regret(t, ref),
                                                   "chosen_counts": np.bincount([pick(r) for r in recs], minlength=len(CUT)).tolist()}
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
    (OUT_REP / "m7_validation.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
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
    out["rule"]["chosen_counts"] = np.bincount([rule(r) for r in recs], minlength=len(CUT)).tolist()
    out["oracle_global"]["cutoff_nm"] = r4(CUT[kg] * 1e9)
    out["m6"]["cutoff_nm"], out["white_tuned"]["cutoff_nm"] = r4(CUT[k_plain] * 1e9), r4(CUT[k_white] * 1e9)
    return out, T


def stage_test():
    path = OUT_REP / "m7_validation.json"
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
    out = {"note": "测试集（合成数据）。规则、容差和热化长度的估计方法都在验证集上定好以后才跑，没有回头调过。"
                   "误差是背景 Tc 的方均根误差 (mK)，[数值, 自助法标准差]；regret 是与参照的差，[差, 配对自助法标准差]",
           "settings": {"tolerance_mK": 1e3 * float(SELF["tolerance"]), "n_draws": N_DRAWS, "cutoffs_nm": [r4(c * 1e9) for c in CUT],
                        "healing_grid_um": [r4(x * 1e6) for x in LENGTHS], "source_margin_um": 1e6 * float(SELF["source_margin"]),
                        "stability_region": "评估窗口（器件中心 ±1.6 μm 的薄膜）"},
           "standard": {}, "noise": {}, "healing_length": {}, "mismatch": {}}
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
                                chosen_counts=np.bincount([rule(r) for r in recs], minlength=len(CUT)).tolist())
    out["blind"]["what"] = "每个样本的信噪比 8–150（对数均匀）、逐行偏移 0–1.5σ 随机；参照是知道真实信噪比时查验证集的表（按最近的一档）"
    out["noise"]["blind"] = noise_stats(recs)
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
                used = np.array([r["L_used"] for r in recs if r["L_used"] is not None])
                res["rule_estL"]["length_used_um_5_50_95"] = [r4(x * 1e6) for x in np.percentile(used, [5, 50, 95])] if len(used) else None
    out["acceptance"] = acceptance(out, T_std)
    (OUT_REP / "m7_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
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
    reg = [std[cond_key(s, 0.5)]["rule"]["regret_vs_white_tuned_mK"] for s in SNRS]
    add("规则：评估窗口内相对用真值选的截止长度的差 (mK)", max(r["roi"][0] for r in reg), "≤ 3", max(r["roi"][0] for r in reg) <= 3)
    add("规则：窄桥内部相对用真值选的截止长度的差 (mK)", max(r["bridge_core"][0] for r in reg), "≤ 2", max(r["bridge_core"][0] for r in reg) <= 2)
    add("规则：灾难率（单个样本的误差超过参照的 1.5 倍）", max(r["catastrophic_rate"] for r in reg), "≤ 0.05", max(r["catastrophic_rate"] for r in reg) <= 0.05)
    mis = [(n, s, v["rule"]["regret_vs_oracle_global_mK"]["roi"][0]) for n, c in out["mismatch"].items() for s, v in c.items()]
    if mis:
        worst = max(mis, key=lambda x: x[2])
        add(f"规则：模型失配下相对该情形自己的最优截止长度的差 (mK)，最差的是 {worst[0]}、信噪比 {worst[1]}", worst[2], "≤ 5", worst[2] <= 5)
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
             "rule": "self-calibrated (whitened + stability rule)", "oracle_sample": "per-sample best cut-off (not attainable)"}
    colors = {"m6": "C1", "white_tuned": "C3", "rule": "k", "oracle_sample": "0.6"}
    snr = np.array(SNRS)
    for ax, region, title in ((axes[0, 0], "bridge_core", "(a) inside the bridge"), (axes[0, 1], "roi", "(b) whole evaluation window")):
        for name in names:
            if name == "oracle_sample" and region != "roi":          # 每个样本各自最好的截止长度是按评估窗口的误差挑的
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
                        label=f"{names[name].split(':')[0].split(' (')[0]}, SNR {s:g}")
    ax.set(xlabel="row offset / white noise", ylabel="rms error of $T_c$ inside the bridge (mK)", title="(c) Row-offset noise", ylim=(0, None))
    ax.legend(fontsize=8)
    ax = axes[1, 0]
    cases = [(f"SNR {s:g}\noffset {l:g}σ", out["standard"][cond_key(s, l)]["rule"]["regret_vs_white_tuned_mK"]) for s in SNRS for l in lines]
    cases += [("blind", out["blind"]["rule"]["regret_vs_white_true_snr_mK"])] + [(k, v["rule"]["regret_vs_oracle_global_mK"]) for k, v in out["stress"].items()]
    for j, (region, color) in enumerate((("roi", "C0"), ("bridge_core", "C2"))):
        ax.bar(np.arange(len(cases)) + 0.4 * (j - 0.5), [c[1][region][0] for c in cases], 0.4, yerr=[c[1][region][1] for c in cases], capsize=2, color=color,
               label="evaluation window" if region == "roi" else "inside the bridge")
    ax.axhline(3, color="C0", lw=0.8, ls=":")
    ax.axhline(2, color="C2", lw=0.8, ls=":")
    ax.set_xticks(np.arange(len(cases)))
    ax.set_xticklabels([c[0] for c in cases], fontsize=6, rotation=60)
    ax.set(ylabel="error of the rule minus error with truth-tuned cut-off (mK)", title="(d) Cost of not knowing the truth\n(stress cases: against the best common cut-off on that set)")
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
    fig.suptitle("M7 · Self-calibrated deconvolution on SYNTHETIC test data (noise level, healing length and cut-off length all taken from the data itself)", fontsize=11)
    fig.tight_layout()
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG / "m7_selfcal.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- 表格
def stage_tables():
    """把 m7_validation.json 和 m7_results.json 里的数字排成 Markdown 表格。报告里的数取自这些表。"""
    pm = lambda v: "—" if v is None or v[0] is None else f"{v[0]:.3g} ± {v[1]:.2g}"
    four = lambda e: " / ".join(f"{e[k][0]:.3g}" for k in REG)
    val = json.loads((OUT_REP / "m7_validation.json").read_text())
    C = val["conditions"]
    tol = f"{1e3 * float(SELF['tolerance']):g}"
    print("## 验证集（规则在这里定）\n")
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
    print(f"\n### 表 V3 各种选法相对\"用真值选\"的差 (mK)，行偏移 0.5σ：评估窗口 / 窄桥内部；选中各截止长度的样本数（截止长度 {val['cutoffs_nm']} nm）\n")
    print("| 信噪比 | 稳定性规则（白化，容差 " + tol + " mK） | 稳定性规则（不白化） | 参数自助法（白化） | 真实的预测风险最小 | GCV | UPRE | 偏差原理 |\n|---|---|---|---|---|---|---|---|")
    for snr in SNRS:
        c = C[cond_key(snr, 0.5)]
        cell = lambda r: f"{pm(r['regret_mK']['roi'])} / {pm(r['regret_mK']['bridge_core'])}；{r['chosen_counts']}"
        print(f"| {snr:g} | {cell(c['white']['stability_rule'][tol])} | {cell(c['plain']['stability_rule'][tol])} | {cell(c['bootstrap_rule'])} | "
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
    print("\n## 测试集（规则定下来以后只跑了一次）\n")
    print("### 表 1 背景 Tc 的方均根误差 (mK)，行偏移 0.5σ：评估窗口 / 窄桥内部 / 窄桥两端 / 展宽段\n")
    print("| 做法 | " + " | ".join(f"信噪比 {s:g}" for s in SNRS) + " |\n|---|" + "---|" * len(SNRS))
    for n, label in names.items():
        if n in out["standard"][cond_key(SNRS[0], 0.5)]:
            print(f"| {label} | " + " | ".join(four(out["standard"][cond_key(s, 0.5)][n]["error_mK"]) for s in SNRS) + " |")
    print("\n### 表 2 自校准相对各参照的差 (mK)：评估窗口 / 窄桥内部；灾难率；选中各截止长度的样本数\n")
    print("| 条件 | 减\"白化、用真值选\" | 减 M6 的做法 | 灾难率 | 选中的截止长度 |\n|---|---|---|---|---|")
    for key, c in out["standard"].items():
        r = c["rule"]
        a, b = r["regret_vs_white_tuned_mK"], r["minus_m6_mK"]
        print(f"| 信噪比 {key[3:].replace('_line', '，行偏移 ')}σ | {pm(a['roi'])} / {pm(a['bridge_core'])} | {pm(b['roi'])} / {pm(b['bridge_core'])} | "
              f"{a['catastrophic_rate']:.3f} | {r['chosen_counts']} |")
    b = out["blind"]["rule"]
    print(f"| 盲测（信噪比和行偏移随机） | {pm(b['regret_vs_white_true_snr_mK']['roi'])} / {pm(b['regret_vs_white_true_snr_mK']['bridge_core'])} | "
          f"{pm(b['minus_m6_true_snr_mK']['roi'])} / {pm(b['minus_m6_true_snr_mK']['bridge_core'])} | {b['regret_vs_white_true_snr_mK']['catastrophic_rate']:.3f} | {b['chosen_counts']} |")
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
    print("\n### 表 5 噪声估计\n")
    print("| 条件 | σ 估计 / 真值：平均 ± 标准差（最差） | 行偏移比例的误差：平均 ± 标准差（最差） |\n|---|---|---|")
    for key, n in out["noise"].items():
        rho = f"{n['row_fraction_error_mean']:.3g} ± {n['row_fraction_error_sd']:.2g}（{n['row_fraction_error_worst']:.3g}）" if "row_fraction_error_mean" in n else "—"
        print(f"| {key} | {n['sigma_ratio_mean']:.4g} ± {n['sigma_ratio_sd']:.2g}（{n['sigma_ratio_worst']:.4g}） | {rho} |")
    print("\n### 表 6 热化长度的估计 (μm)，测试集\n")
    print("| 真值 | 信噪比 | 样本数 | 中位数 | 工作值（各温度里最小的） | 工作值的范围 | 工作值大于真值的比例 | 各温度一致的比例 |\n|---|---|---|---|---|---|---|---|")
    for k, h in sorted(out["healing_length"].items(), key=lambda kv: (kv[1]["true_um"], float(kv[0].split("snr")[1]))):
        print(hrow(k, h))
    print("\n### 表 7 模型失配（方法按 0.86 μm、0.02 K）：评估窗口 / 窄桥内部 / 窄桥两端 / 展宽段 (mK)\n")
    print("| 情形 | 信噪比 | M6 的做法 | 自校准 | 自校准，热化长度用估计值 | 这批样本上最好的共同截止长度 | 自校准减最好的（评估窗口） |\n|---|---|---|---|---|---|---|")
    for name, c in out["mismatch"].items():
        for snr, r in c.items():
            est = four(r["rule_estL"]["error_mK"]) + f"（用 {r['rule_estL']['length_used_um_5_50_95']} μm）" if "rule_estL" in r else "—"
            print(f"| {name} | {snr} | {four(r['m6']['error_mK'])} | {four(r['rule']['error_mK'])} | {est} | {four(r['oracle_global']['error_mK'])} | "
                  f"{pm(r['rule']['regret_vs_oracle_global_mK']['roi'])} |")
    print("\n### 表 8 验收标准（docs/phase2_plan.md 里事先定的）\n")
    print("| 标准 | 最不利的数值 | 要求 | 结果 |\n|---|---|---|---|")
    for a in out["acceptance"]:
        print(f"| {a['criterion']} | {a['worst_value']} | {a['limit']} | {'达到' if a['passed'] else '没达到'} |")


if __name__ == "__main__":
    t0 = time.time()
    if STAGE in ("val", "all"):
        stage_val()
    if STAGE in ("test", "all"):
        stage_test()
    if STAGE == "figures":
        fig_validation(json.loads((OUT_REP / "m7_validation.json").read_text()))
        fig_selfcal(json.loads((OUT_REP / "m7_results.json").read_text()))
    if STAGE == "tables":
        stage_tables()
    else:
        print(f"完成（{STAGE}），用时 {time.time() - t0:.0f} s")

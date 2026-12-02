#!/usr/bin/env python
"""M12 入口（合成数据的部分）：两类新缺陷和吸收图。

规程在 docs/phase3_plan.md 的 M12 一节和 docs/assumptions.md 第 10 节，看结果之前定的；本脚本里没有可调的量。
每个基础样本做三份：原样；加一段"吸收少"；加一段"不灵敏"。三份用同一份噪声。四种方法（逐点找峰、两种权重的反卷积、
U-Net）各给一张 Tc 图和一组检出的缺陷；反卷积另做带吸收图的一遍（boson.inverse.absorption）。

用法：
  python scripts/run_m12.py data      生成 100 个基础样本和"不灵敏"的那一份，存 data/wp4/m12_base.npz（不入库）
  python scripts/run_m12.py synth     评估，写 reports/phase3/m12_results.json
  python scripts/run_m12.py tables    把结果排成表格（Markdown，打印到屏幕）
  python scripts/run_m12.py figure    画 figures/phase3/m12_defects.png
  python scripts/run_m12.py diag      事后的诊断（Markdown，打印到屏幕；看了结果以后加的，不参加验收）：读 data/wp4/m12_cache/ 里的逐样本结果，
                                      另把"原样"那一份在只估窄桥、不估展宽段的分组下重算一遍（约 3 分钟）
  python scripts/run_m12.py diag_variants   事后的诊断，接在 diag 的输出后面：信噪比 30、100 下带新缺陷的两份、两种权重，
                                      只估窄桥的分组与全部分组比（截止长度用缓存里正式那一遍选的）
  python scripts/run_m12.py diag_converge   事后的检查，接在后面：前 24 个样本做 5 轮和 10 轮，看交替求解收敛了没有
  加 --quick：8 个样本，结果写到 data/wp4/quick/，只为走通流程和量时间（种子另取，不碰正式的样本）。
  加 --resume：每个信噪比算完都存在 data/wp4/m12_cache/ 里；中途断了，加这个选项重跑时已算完的直接读（代码改过就不要用）。
只用本机 CPU；U-Net 用入库的 models/wp4_unet.pt，不重新训练。默认的权重和入库的 M1–M11 结果都不动。
"""
import os
import sys

STAGE = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "synth"
if STAGE in ("data", "synth", "diag", "diag_variants", "diag_converge"):                # 按样本并行，每个进程只用一个线程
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
from scipy.optimize import linear_sum_assignment

import run_m6 as m6
import run_m7 as m7                                    # CUT、容差、dump 沿用 M7 的
from boson.inverse import absorption as ab
from boson.inverse import baselines as bl
from boson.inverse import selfcal as sc
from boson.inverse import synth
from boson.thermal import healing_length

QUICK = m6.QUICK
RESUME = "--resume" in sys.argv
OUT_REP = (m6.DATA / "quick") if QUICK else (ROOT / "reports" / "phase3")
OUT_FIG = (m6.DATA / "quick") if QUICK else (ROOT / "figures" / "phase3")
CACHE = m6.DATA / ("quick" if QUICK else "") / "m12_cache"
r4 = m6.r4

# ---- 规程（docs/assumptions.md 第 10.1 节，看结果之前定的）
SEED0, N_BASE = (1_190_000, 8) if QUICK else (1_100_000, 100)      # --quick 用另外的种子
DEFECT_SEED = 88_000_000                               # 新缺陷的随机数种子 = 样本种子 + 这个数
NOISE_SEED0 = 9_700_000                                # 噪声种子 = 它 + 样本序号，三份共用
RULE_SEED0 = 11_500_000                                # 稳定性规则里再加噪声用的种子 = 它 + 样本序号，三份、两种权重共用
SNRS = (10.0, 30.0, 100.0)
LINE = 0.5
HALF_RANGE = (0.05e-6, 0.2e-6)                         # 新缺陷沿桥的半长
COEFF_RANGE = (0.4, 0.8)                               # "吸收少"的系数
VARIANTS = ("base", "absorb", "dead")
NEAR = 150e-9                                          # 假的 Tc 缺陷：沿桥离新缺陷中心不超过 半长 + NEAR
MATCH = m6.TOL                                         # 与真的 Tc 缺陷配对的距离（150 nm，与 M6 相同）
REF_GAP = 100e-9                                       # 参照截面：离这一段两端这么远以外
FAR_PX = 4                                             # 展宽段里离薄膜边缘超过这么多像素的才估系数（100 nm）
ROUNDS, MAX_ERROR = 5, 0.1
Z_LIMIT, DEPTH_LIMIT = 3.0, 0.1
FALSE_LIMIT, TC_WORSE_LIMIT = 0.05, 1.0                # 验收：误报的比例；带吸收图以后 Tc 误差变差的上限 (mK)
DETECT_LIMIT = 0.5                                     # 验收：有"吸收少"时至少这么多的样本报出
CUT = m7.CUT
TOL = float(m7.SELF["tolerance"])
N_DRAWS = m7.N_DRAWS
REG = ("roi", "bridge_core", "bridge_ends", "taper")
METHODS = ("paper", "deconv_q2", "deconv_q1", "unet", "deconv_q2_abs", "deconv_q1_abs")
N_BOOT = 2000
_W = {}


# ---------------------------------------------------------------- 数据
def defect_of(seed, cfg):
    """第 seed 个样本的新缺陷：(沿桥的中心 u0, 半长, "吸收少"的系数)。"""
    rng = np.random.default_rng(int(seed) + DEFECT_SEED)
    half = float(rng.uniform(*HALF_RANGE))
    u0 = float(rng.uniform(-(cfg.bridge_length / 2 - half), cfg.bridge_length / 2 - half))
    return u0, half, float(rng.uniform(*COEFF_RANGE))


def _make(seed):
    """基础样本（与 synth.make_sample 相同的做法）和"不灵敏"的那一份。"""
    cfg, film = m6.synth_config(), m6.wp4_film()
    rng = np.random.default_rng(seed)
    tc, mask, defects = synth.random_tc(cfg, rng)
    geom = cfg.geometry(tc)
    args = (geom, film, cfg.temperatures, cfg.bias_current, cfg.tip_radius, cfg.tip_power)
    u0, half, _ = defect_of(seed, cfg)
    x = np.broadcast_to(geom.x - geom.x.mean(), geom.mask.shape)[geom.mask]
    dead = synth.forward_stack(*args, cell_factor=np.where(np.abs(x - u0) < half, 0.0, 1.0))
    return {"tc": tc.astype(np.float32), "defect_mask": mask, "defects": defects, "stack": synth.forward_stack(*args).astype(np.float32),
            "dead": dead.astype(np.float32)}


def dataset():
    """基础样本和"不灵敏"的那一份（没有就生成）。文件里存着设定的指纹，设定改了就报错停下。"""
    cfg, film = m6.synth_config(), m6.wp4_film()
    seeds = SEED0 + np.arange(N_BASE)
    path = m6.DATA / ("m12_quick_base.npz" if QUICK else "m12_base.npz")
    mark = m6.fingerprint(cfg, film, {"m12": [DEFECT_SEED, list(HALF_RANGE), list(COEFF_RANGE)]})
    if path.exists():
        d = np.load(path, allow_pickle=False)
        if np.array_equal(d["seeds"], seeds) and str(d["fingerprint"]) == mark:
            return {k: d[k] for k in d.files}
        raise SystemExit(f"{path} 是用别的设定或种子生成的。确认不再需要以后删掉它，再重新运行。")
    t0 = time.time()
    with Pool(4) as pool:
        samples = pool.map(_make, [int(s) for s in seeds], chunksize=2)
    params = np.array([defect_of(s, cfg) for s in seeds])
    out = {"seeds": seeds, "fingerprint": np.array(mark), "stack": np.stack([s["stack"] for s in samples]), "dead": np.stack([s["dead"] for s in samples]),
           "tc": np.stack([s["tc"] for s in samples]), "defect_mask": np.stack([s["defect_mask"] for s in samples]),
           "defects": np.array(json.dumps([s["defects"] for s in samples])), "u0": params[:, 0], "half": params[:, 1], "coeff": params[:, 2]}
    np.savez(path, **out)
    print(f"  {path.name}: {len(seeds)} 个样本，{time.time() - t0:.0f} s", flush=True)
    return out


def variants(d, j, mask_shape, X):
    """第 j 个样本的三份无噪声图叠。X：各像素沿桥的坐标。"""
    base = d["stack"][j].astype(float)
    a = np.where(np.abs(X - d["u0"][j]) < d["half"][j], d["coeff"][j], 1.0)
    return {"base": base, "absorb": base * a[None], "dead": d["dead"][j].astype(float)}


def noisy(clean, snr, j, peak):
    """三份共用的噪声：同一个种子，大小按"原样"那一份的最大信号定。"""
    return m6.noisy(clean, snr, NOISE_SEED0 + j, LINE, peak).astype(float)


# ---------------------------------------------------------------- 评分
def matched_found(found, centres, tol_px):
    """检出的缺陷里哪些与真的 Tc 缺陷配上了（一对一，距离不超过 tol_px；配法与 metrics.match_defects 相同）。"""
    hit = np.zeros(len(found), bool)
    if not len(found) or not len(centres):
        return hit
    d = np.hypot(*(np.array(found, float)[:, None, :] - np.array(centres, float)[None, :, :]).transpose(2, 0, 1))
    far = d > tol_px
    rows, cols = linear_sum_assignment(np.where(far, 1e6 + d, d))
    for a, b in zip(rows, cols):
        hit[a] = not far[a, b]
    return hit


def score(est, found, truth, info):
    """一张 Tc 图和一组检出的缺陷的记录：M6 的 Tally 一行，加上 M12 的几个量。info：这个样本的新缺陷和各种掩模。"""
    bench = _W["bench"]
    t = m6.Tally()
    t.add(est, found, truth, bench)
    row = {k: v for k, v in t.rows[0].items() if k.endswith("_background") or k in ("match", "found") or k.startswith(("true_", "hit_"))}
    found = bench.in_roi(found)
    hit = matched_found(found, [(r, c) for r, c, *_ in truth["defects"]], MATCH / bench.h)
    near = [abs((c + 0.5) * bench.h - bench.xc - info["u0"]) <= info["half"] + NEAR for _, c in found]
    row["false_near"] = int(sum(n and not h for n, h in zip(near, hit)))
    err = est - truth["tc"]
    clean = ~truth["zone"]
    for name in REG:
        sel = bench.reg[name] & info["far"] & clean
        row["sq_far_" + name], row["n_far_" + name] = float(err[sel] @ err[sel]), int(sel.sum())
    sel = bench.reg["roi"] & ~info["far"] & ~info["segment"] & clean
    row["sq_near"], row["n_near"] = float(err[sel] @ err[sel]), int(sel.sum())
    sel = info["segment"] & bench.mask & clean
    row["bias_segment"] = float(err[sel].mean()) if sel.any() else float("nan")
    return row


def _init():
    bench = m6.Bench()
    X = np.broadcast_to(np.round(bench.geom.x - bench.xc, 12), bench.mask.shape)
    edge = distance_transform_edt(np.pad(bench.mask, 1))[1:-1, 1:-1]            # 到薄膜边缘的距离（像素）；计算域的边也当边缘
    groups, pin, cols = ab.bridge_groups(bench.mask, X, edge, bench.cfg.bridge_length / 2, FAR_PX)
    _W.update(d=dataset(), bench=bench, X=X, groups=groups, pin=pin, cols=cols, chosen=json.loads((ROOT / "reports" / "m6_results.json").read_text())["chosen_parameters"],
              decs={"q2": bench.dec, "q1": bl.ThermalDeconvolver(bench.geom, bench.dec.healing, bench.cfg.tip_radius, prior_power=1.0)})


def sample_info(d, j):
    X, bench = _W["X"], _W["bench"]
    u0, half = float(d["u0"][j]), float(d["half"][j])
    segment = np.abs(X - u0) < half
    return {"u0": u0, "half": half, "coeff": float(d["coeff"][j]), "segment": segment,
            "far": np.abs(X - u0) > half + bench.dec.healing}


def _job(job):
    """一个样本、一个信噪比：三份 × 三种不训练的方法（逐点找峰、两种权重的反卷积），反卷积另做带吸收图的一遍。"""
    d, j, snr = _W["d"], job["j"], job["snr"]
    bench, cols, chosen = _W["bench"], _W["cols"], _W["chosen"][f"{snr:g}"]
    d1 = {"tc": d["tc"][j][None], "defect_mask": d["defect_mask"][j][None], "defects": np.array(json.dumps([json.loads(str(d["defects"]))[j]]))}
    truth, info = bench.truth(d1, 0), sample_info(d, j)
    clean = variants(d, j, bench.mask.shape, _W["X"])
    peak = float(np.abs(clean["base"]).max())
    at = np.abs(cols - info["u0"]) < info["half"]
    ref = (np.abs(cols - info["u0"]) > info["half"] + REF_GAP)
    # 窄桥里真的 Tc 缺陷：各自标注区（1.18σ）盖住的截面
    tc_defects = [(x, 1.1774 * sig) for x, y, depth, sig in json.loads(str(d["defects"]))[j] if abs(x) < bench.cfg.bridge_length / 2]
    out = {"j": j, "snr": snr, "u0": info["u0"], "half": info["half"], "coeff": info["coeff"], "n_tc_defects_bridge": len(tc_defects)}
    for v in VARIANTS:
        S = noisy(clean[v], snr, j, peak)
        rec = {}
        est = bl.fill_missing(bl.paper_method(S, bench.temps, bench.mask, chosen["paper"]["param"]), bench.mask)
        rec["paper"] = score(est, bl.profile_defects(est, np.isfinite(est), *chosen["paper"]["detector"]), truth, info)
        nz = sc.estimate_noise(S, bench.mask, fast_axis=1)
        rho = nz.get("row_fraction") or 0.0
        for q, dec in _W["decs"].items():
            rng = np.random.default_rng(RULE_SEED0 + j)
            curve, maps = sc.stability_curve(dec, S, bench.temps, CUT, nz, rng, region=bench.reg["roi"], n_draws=N_DRAWS, whiten=True, fast_axis=1)
            k = int(sc.choose_cutoff(CUT, curve, TOL))
            est = maps[k]
            rec["deconv_" + q] = {**score(est, bl.profile_defects(est, np.isfinite(est), *chosen["deconv"]["detector"]), truth, info), "cutoff": k}
            r = ab.estimate(dec, S, CUT[k], _W["groups"], _W["pin"], rounds=ROUNDS, row_fraction=rho, fast_axis=1, sigma=nz["sigma"], max_error=MAX_ERROR)
            c = r["coeff"][:len(cols)]
            est = bl.fill_missing(bl.peak_temperature(r["w"], bench.temps, bench.mask, floor=0.0), bench.mask)
            extra = {"z": ab.dip_score(c, at, ref), "depth": float(np.median(c[ref]) - c[at].min()) if ref.sum() >= 5 else float("nan"),
                     "a_min": float(c[at].min()), "a_mean": float(c[at].mean()), "rounds": int(r["rounds"]),
                     "bridge_estimated": float(r["estimated"][:len(cols)].mean()), "taper_estimated": float(r["estimated"][len(cols):].mean()),
                     "spread": float(1.4826 * np.median(np.abs(c[ref] - np.median(c[ref])))) if ref.sum() >= 5 else float("nan")}
            if v == "base":                                             # 真的 Tc 缺陷处：会不会被认成吸收
                extra["z_tc"] = [ab.dip_score(c, np.abs(cols - x) < rad, np.abs(cols - x) > rad + REF_GAP) for x, rad in tc_defects]
                extra["depth_tc"] = [float(np.median(c[np.abs(cols - x) > rad + REF_GAP]) - c[np.abs(cols - x) < rad].min())
                                     if (np.abs(cols - x) < rad).any() and (np.abs(cols - x) > rad + REF_GAP).sum() >= 5 else float("nan") for x, rad in tc_defects]
            rec[f"deconv_{q}_abs"] = {**score(est, bl.profile_defects(est, np.isfinite(est), *chosen["deconv"]["detector"]), truth, info), **extra}
        rec["noise_sigma_ratio"] = float(nz["sigma"] / (peak / snr))
        out[v] = rec
    return out


def unet_records(d, snr):
    """U-Net（入库的网络，在主进程里一次算完）：每个样本三份的记录。"""
    from boson.inverse import unet
    bench = _W["bench"]
    model, _, _ = m6.train_unet(m6.MODELS / "wp4_unet.pt")
    threshold = _W["chosen"][f"{snr:g}"]["unet"]["detector"]
    defects = json.loads(str(d["defects"]))
    out = []
    for j in range(len(d["tc"])):
        d1 = {"tc": d["tc"][j][None], "defect_mask": d["defect_mask"][j][None], "defects": np.array(json.dumps([defects[j]]))}
        truth, info = bench.truth(d1, 0), sample_info(d, j)
        clean = variants(d, j, bench.mask.shape, _W["X"])
        peak = float(np.abs(clean["base"]).max())
        stacks = np.stack([noisy(clean[v], snr, j, peak) for v in VARIANTS]).astype(np.float32)
        tc, prob = unet.predict(model, stacks, bench.mask)
        out.append({v: score(np.where(bench.mask, tc[i], np.nan), bl.detect(prob[i], threshold), truth, info) for i, v in enumerate(VARIANTS)})
    return out


def run(d, snr):
    saved = CACHE / f"synth_snr{snr:g}.pkl"
    if RESUME and saved.exists():
        return pickle.loads(saved.read_bytes())
    t0 = time.time()
    if "pool" not in _W:
        _W["pool"] = Pool(4, initializer=_init)
    recs = _W["pool"].map(_job, [{"j": j, "snr": snr} for j in range(len(d["tc"]))], chunksize=1)
    if "bench" not in _W:
        _init()
    for rec, u in zip(recs, unet_records(d, snr)):
        for v in VARIANTS:
            rec[v]["unet"] = u[v]
    print(f"  信噪比 {snr:g}：{len(recs)} 个样本，{time.time() - t0:.0f} s", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    saved.write_bytes(pickle.dumps(recs))
    return recs


# ---------------------------------------------------------------- 汇总
def boot_indices(n):
    return np.random.default_rng(2026).integers(0, n, (N_BOOT, n))


def rmse_pair(rows_a, rows_b, sq, n):
    """a 减 b 的方均根误差之差 (mK)：[a 的数值, 差, 90% 区间下端, 上端]。"""
    f = lambda rows, key: np.array([r[key] for r in rows], float)
    sa, na, sb, nb = f(rows_a, sq), f(rows_a, n), f(rows_b, sq), f(rows_b, n)
    idx = boot_indices(len(rows_a))
    def rm(s, m, i=slice(None)):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(m[i].sum(axis=-1) > 0, np.sqrt(s[i].sum(axis=-1) / m[i].sum(axis=-1)), np.nan)
    diff = 1e3 * (rm(sa, na, idx) - rm(sb, nb, idx))
    lo, hi = np.nanpercentile(diff, [5, 95]) if np.isfinite(diff).any() else (np.nan, np.nan)
    return [r4(1e3 * float(rm(sa, na))), r4(1e3 * float(rm(sa, na) - rm(sb, nb))), r4(lo), r4(hi)]


def rate_pair(a, b):
    """比例和配对的差：[a 的比例, b 的比例, 差, 90% 区间下端, 上端]。a、b 是布尔数组。"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = boot_indices(len(a))
    lo, hi = np.percentile(a[idx].mean(axis=1) - b[idx].mean(axis=1), [5, 95])
    return [r4(a.mean()), r4(b.mean()), r4(a.mean() - b.mean()), r4(lo), r4(hi)]


def quartiles(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [r4(x) for x in np.percentile(v, [50, 25, 75])] if len(v) else [None, None, None]


def summarise(recs):
    """一个信噪比的汇总：{方法: {份: 各量}}，以及吸收图的判据。"""
    out = {"n": len(recs), "methods": {}, "absorption": {}}
    for m in METHODS:
        rows = {v: [r[v][m] for r in recs] for v in VARIANTS}
        entry = {}
        for v in VARIANTS:
            t = m6.Tally()
            t.rows = rows[v]
            p, rcl = t.detection()
            e = {"tc_rmse_mK": {k: r4(1e3 * t.rmse(k + "_background")) for k in REG}, "precision": r4(p), "recall": r4(rcl),
                 "false_near_rate": r4(np.mean([r["false_near"] > 0 for r in rows[v]]))}
            if v != "base":
                e["false_near_vs_base"] = rate_pair([r["false_near"] > 0 for r in rows[v]], [r["false_near"] > 0 for r in rows["base"]])
                e["far_background_minus_base_mK"] = {k: rmse_pair(rows[v], rows["base"], "sq_far_" + k, "n_far_" + k) for k in REG}
                e["near_minus_base_mK"] = rmse_pair(rows[v], rows["base"], "sq_near", "n_near")
                diff = np.array([a["bias_segment"] - b["bias_segment"] for a, b in zip(rows[v], rows["base"])], float)
                e["segment_bias_minus_base_mK"] = [r4(1e3 * x) for x in np.nanpercentile(diff, [50, 25, 75])]
            entry[v] = e
        out["methods"][m] = entry
    for q in ("q2", "q1"):
        key = f"deconv_{q}_abs"
        rows = {v: [r[v][key] for r in recs] for v in VARIANTS}
        z = {v: np.array([r["z"] for r in rows[v]], float) for v in VARIANTS}
        depth = {v: np.array([r["depth"] for r in rows[v]], float) for v in VARIANTS}
        flag = {v: z[v] >= Z_LIMIT for v in VARIANTS}
        flag_d = {v: flag[v] & (depth[v] >= DEPTH_LIMIT) for v in VARIANTS}
        z_tc = np.array([x for r in rows["base"] for x in r.get("z_tc", [])], float)
        d_tc = np.array([x for r in rows["base"] for x in r.get("depth_tc", [])], float)
        plain = [r["base"]["deconv_" + q] for r in recs]
        worse = {k: rmse_pair(rows["base"], plain, f"sq_{k}_background", f"n_{k}_background") for k in ("bridge_core", "roi", "bridge_ends", "taper")}
        coeff = np.array([r["coeff"] for r in recs])
        a = {"z": {v: quartiles(z[v]) for v in VARIANTS}, "flag_rate": {v: r4(flag[v].mean()) for v in VARIANTS},
             "flag_rate_with_depth": {v: r4(flag_d[v].mean()) for v in VARIANTS},
             "z_not_available": {v: int((~np.isfinite(z[v])).sum()) for v in VARIANTS},
             "tc_defects_in_bridge": int(len(z_tc)), "tc_defects_z_not_available": int((~np.isfinite(z_tc)).sum()),
             "flag_rate_tc_defects": r4(np.mean(z_tc >= Z_LIMIT)) if len(z_tc) else None,
             "flag_rate_tc_defects_with_depth": r4(np.mean((z_tc >= Z_LIMIT) & (d_tc >= DEPTH_LIMIT))) if len(z_tc) else None,
             "recovered_coefficient_minus_true": quartiles([r["a_min"] - c for r, c in zip(rows["absorb"], coeff)]),
             "a_min": {v: quartiles([r["a_min"] for r in rows[v]]) for v in VARIANTS},
             "reference_spread": quartiles([r["spread"] for r in rows["base"]]),
             "rounds": quartiles([r["rounds"] for r in rows["absorb"]]), "taper_estimated_fraction": quartiles([r["taper_estimated"] for r in rows["base"]]),
             "base_with_map_minus_plain_mK": worse,
             "absorb_with_map_minus_plain_near_mK": rmse_pair(rows["absorb"], [r["absorb"]["deconv_" + q] for r in recs], "sq_near", "n_near"),
             "detection_by_coefficient": {f"{lo:.1f}-{hi:.1f}": r4(flag["absorb"][(coeff >= lo) & (coeff < hi)].mean()) if ((coeff >= lo) & (coeff < hi)).any() else None
                                          for lo, hi in ((0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8))}}
        tc_ok = bool(worse["bridge_core"][3] <= TC_WORSE_LIMIT and worse["roi"][3] <= TC_WORSE_LIMIT)
        for name, fr, ft in (("passed", a["flag_rate"], a["flag_rate_tc_defects"]), ("passed_with_depth", a["flag_rate_with_depth"], a["flag_rate_tc_defects_with_depth"])):
            a[name] = {"detects": bool(fr["absorb"] >= DETECT_LIMIT), "no_false_alarm": bool(fr["base"] <= FALSE_LIMIT), "not_dead": bool(fr["dead"] <= FALSE_LIMIT),
                       "not_tc": bool(ft is not None and ft <= FALSE_LIMIT), "tc_not_worse": tc_ok}
        out["absorption"][q] = a
    out["noise_sigma_ratio_median"] = r4(np.median([r["base"]["noise_sigma_ratio"] for r in recs]))
    out["cutoff_counts"] = {q: np.bincount([r["base"]["deconv_" + q]["cutoff"] for r in recs], minlength=len(CUT)).tolist() for q in ("q2", "q1")}
    return out


def stage_synth():
    d = dataset()
    t0 = time.time()
    by_snr = {f"{snr:g}": summarise(run(d, snr)) for snr in SNRS}
    keys = ("detects", "no_false_alarm", "not_dead", "not_tc", "tc_not_worse")
    acc = {q: {k: bool(all(by_snr[s]["absorption"][q]["passed"][k] for s in by_snr)) for k in keys} for q in ("q2", "q1")}
    acc_d = {q: {k: bool(all(by_snr[s]["absorption"][q]["passed_with_depth"][k] for s in by_snr)) for k in keys} for q in ("q2", "q1")}
    out = {"note": "合成数据（SYNTHETIC）。新缺陷的大小、位置和系数是 ASSUMED。每个基础样本三份（base 原样、absorb 吸收少、dead 不灵敏），同一份噪声。"
                   "误差是背景 Tc 的方均根误差 (mK)。*_minus_base 是与原样那一份配对的差：[这一份的数值, 差, 90% 区间下端, 上端]；"
                   "false_near_vs_base 是 [这一份的比例, 原样的比例, 差, 下端, 上端]；z、a_min 等是各样本的 [中位数, 25%, 75%]",
           "settings": {"n_base": int(len(d["tc"])), "seeds": [int(d["seeds"][0]), int(d["seeds"][-1])], "snrs": list(SNRS), "line_fraction": LINE,
                        "half_length_um": [r4(x * 1e6) for x in HALF_RANGE], "coefficient": list(COEFF_RANGE), "near_nm": r4(NEAR * 1e9),
                        "rounds": ROUNDS, "max_error": MAX_ERROR, "z_limit": Z_LIMIT, "depth_limit": DEPTH_LIMIT, "false_limit": FALSE_LIMIT,
                        "tc_worse_limit_mK": TC_WORSE_LIMIT, "cutoffs_nm": [r4(c * 1e9) for c in CUT], "seconds": r4(time.time() - t0)},
           "by_snr": by_snr, "absorption_acceptance": {q: {**acc[q], "all_passed": bool(all(acc[q].values()))} for q in acc},
           "absorption_acceptance_with_depth": {q: {**acc_d[q], "all_passed": bool(all(acc_d[q].values()))} for q in acc_d}}
    OUT_REP.mkdir(parents=True, exist_ok=True)
    (OUT_REP / "m12_results.json").write_text(m7.dump(out) + "\n", encoding="utf-8")
    print("吸收图的验收（只看 z）：", out["absorption_acceptance"])
    print("吸收图的验收（带最小深度）：", out["absorption_acceptance_with_depth"])


# ---------------------------------------------------------------- 表格和图
NAMES = {"paper": "逐点找峰", "deconv_q2": "反卷积 \\|j\\|²", "deconv_q1": "反卷积 \\|j\\|", "unet": "U-Net",
         "deconv_q2_abs": "反卷积 \\|j\\|² 带吸收图", "deconv_q1_abs": "反卷积 \\|j\\| 带吸收图"}
VNAMES = {"base": "原样", "absorb": "吸收少", "dead": "不灵敏"}


def stage_tables():
    out = json.loads((OUT_REP / "m12_results.json").read_text())
    S = out["by_snr"]
    num = lambda x, spec: "—" if x is None else format(x, spec)
    ci = lambda v: f"{num(v[1], '+.1f')} ({num(v[2], '+.1f')}, {num(v[3], '+.1f')})"
    pct = lambda x: "—" if x is None else f"{100 * x:.0f}%"
    print("# M12 的表格：两类新缺陷和吸收图（由 `python scripts/run_m12.py tables` 生成；合成数据 SYNTHETIC）\n")
    print(f"{out['settings']['n_base']} 个基础样本，每个三份（原样、吸收少、不灵敏），同一份噪声。新缺陷的大小、位置和系数是 ASSUMED。\n")
    print("## 表 1 假的 Tc 缺陷：新缺陷附近报出、又配不上真的 Tc 缺陷的检出\n")
    print("有至少一个这种检出的样本比例；括号里是\"原样\"那一份在同一位置的比例（偶然水平）；后面是配对的差和 90% 区间（百分点）。\n")
    print("| 方法 | 信噪比 | 吸收少 | 差 | 不灵敏 | 差 |\n| --- | --- | --- | --- | --- | --- |")
    for m in METHODS:
        for s in S:
            e = S[s]["methods"][m]
            f = lambda v: (f"{pct(e[v]['false_near_vs_base'][0])}（{pct(e[v]['false_near_vs_base'][1])}）",
                           f"{100 * e[v]['false_near_vs_base'][2]:+.0f} ({100 * e[v]['false_near_vs_base'][3]:+.0f}, {100 * e[v]['false_near_vs_base'][4]:+.0f})")
            print(f"| {NAMES[m]} | {s} | {f('absorb')[0]} | {f('absorb')[1]} | {f('dead')[0]} | {f('dead')[1]} |")
    print("\n## 表 2 新缺陷那一段上 Tc 估计的平均偏移，与\"原样\"相减 (mK)：各样本的中位数（25%–75%）\n")
    print("| 方法 | 信噪比 | 吸收少 | 不灵敏 |\n| --- | --- | --- | --- |")
    for m in METHODS:
        for s in S:
            e = S[s]["methods"][m]
            g = lambda v: "{} ({} – {})".format(*(num(x, "+.0f") for x in e[v]["segment_bias_minus_base_mK"]))
            print(f"| {NAMES[m]} | {s} | {g('absorb')} | {g('dead')} |")
    print("\n## 表 3 背景的 Tc 误差，与\"原样\"配对的差 (mK)，括号里是 90% 区间\n")
    print("远处：沿桥离新缺陷中心\"半长 + 0.86 μm\"以外（评估窗口 / 展宽段）。附近：这个范围以内、不含缺陷那一段。\n")
    print("| 方法 | 信噪比 | 份 | 远处，评估窗口 | 远处，展宽段 | 附近 | 原样的误差：评估窗口 / 窄桥内部 |\n| --- | --- | --- | --- | --- | --- | --- |")
    for m in METHODS:
        for s in S:
            e = S[s]["methods"][m]
            for v in ("absorb", "dead"):
                b = e["base"]["tc_rmse_mK"]
                print(f"| {NAMES[m]} | {s} | {VNAMES[v]} | {ci(e[v]['far_background_minus_base_mK']['roi'])} | {ci(e[v]['far_background_minus_base_mK']['taper'])} | "
                      f"{ci(e[v]['near_minus_base_mK'])} | {num(b['roi'], '.1f')} / {num(b['bridge_core'], '.1f')} |")
    print("\n## 表 4 真的 Tc 缺陷的检出（精确率 / 召回率），三份各自的\n")
    print("| 方法 | 信噪比 | 原样 | 吸收少 | 不灵敏 |\n| --- | --- | --- | --- | --- |")
    for m in METHODS:
        for s in S:
            e = S[s]["methods"][m]
            h = lambda v: f"{num(e[v]['precision'], '.2f')} / {num(e[v]['recall'], '.2f')}"
            print(f"| {NAMES[m]} | {s} | {h('base')} | {h('absorb')} | {h('dead')} |")
    print("\n## 表 5 吸收图：判据的量 z（各样本的中位数，25%–75%）和报出的比例\n")
    print("z ≥ 3 算报出。\"带深度\"是另报的判据：z ≥ 3 而且系数比参照低 0.1 以上。\n")
    print("| 权重 | 信噪比 | z：吸收少 | 原样 | 不灵敏 | 报出：吸收少 | 原样 | 不灵敏 | 真的 Tc 缺陷处 | 带深度：吸收少 / 原样 / 不灵敏 / Tc 缺陷 |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    zq = lambda v: "—" if v[0] is None else f"{v[0]:.1f} ({v[1]:.1f}–{v[2]:.1f})"
    for q, qn in (("q2", "\\|j\\|²"), ("q1", "\\|j\\|")):
        for s in S:
            a = S[s]["absorption"][q]
            fd = a["flag_rate_with_depth"]
            print(f"| {qn} | {s} | {zq(a['z']['absorb'])} | {zq(a['z']['base'])} | {zq(a['z']['dead'])} | {pct(a['flag_rate']['absorb'])} | {pct(a['flag_rate']['base'])} | "
                  f"{pct(a['flag_rate']['dead'])} | {pct(a['flag_rate_tc_defects'])}（{a['tc_defects_in_bridge']} 个，{a['tc_defects_z_not_available']} 个算不出 z） | "
                  f"{pct(fd['absorb'])} / {pct(fd['base'])} / {pct(fd['dead'])} / {pct(a['flag_rate_tc_defects_with_depth'])} |")
    print("\n## 表 6 吸收图：系数还原得怎样，带吸收图以后 Tc 误差变了多少\n")
    print("| 权重 | 信噪比 | 还原的系数减真值 | 参照截面的稳健标准差 | 轮数 | 展宽段估了的比例 | 原样：带图减不带，窄桥内部 (mK) | 评估窗口 | 吸收少：带图减不带，缺陷附近 | 按系数分的报出比例 0.4–0.5 / 0.5–0.6 / 0.6–0.7 / 0.7–0.8 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for q, qn in (("q2", "\\|j\\|²"), ("q1", "\\|j\\|")):
        for s in S:
            a = S[s]["absorption"][q]
            m3 = lambda v: f"{num(v[0], '+.2f')} ({num(v[1], '+.2f')} – {num(v[2], '+.2f')})"
            w = a["base_with_map_minus_plain_mK"]
            print(f"| {qn} | {s} | {m3(a['recovered_coefficient_minus_true'])} | {num(a['reference_spread'][0], '.4f')} | {num(a['rounds'][0], '.0f')} | {pct(a['taper_estimated_fraction'][0])} | "
                  f"{ci(w['bridge_core'])} | {ci(w['roi'])} | {ci(a['absorb_with_map_minus_plain_near_mK'])} | " + " / ".join(pct(x) for x in a["detection_by_coefficient"].values()) + " |")
    print("\n## 吸收图的验收（设计稿的四条，各信噪比都要满足）\n")
    print("两种读法都是跑之前定的：\"只看 z\"是设计稿的字面读法；\"带最小深度\"另要求系数比参照低 0.1 以上。\n")
    print("| 读法 | 权重 | 吸收少能报出（≥ 50% 的样本） | 原样不误报（≤ 5%） | 不灵敏不被认成吸收（≤ 5%） | Tc 缺陷不被认成吸收（≤ 5%） | Tc 误差不变差（≤ 1 mK） | 全部 |\n| --- | --- | --- | --- | --- | --- | --- | --- |")
    yes = lambda b: "通过" if b else "没通过"
    for key, kn in (("absorption_acceptance", "只看 z"), ("absorption_acceptance_with_depth", "带最小深度")):
        for q, qn in (("q2", "\\|j\\|²"), ("q1", "\\|j\\|")):
            a = out[key][q]
            print(f"| {kn} | {qn} | {yes(a['detects'])} | {yes(a['no_false_alarm'])} | {yes(a['not_dead'])} | {yes(a['not_tc'])} | {yes(a['tc_not_worse'])} | {yes(a['all_passed'])} |")


def _diag_job(job):
    """事后的诊断：原样那一份，|j|²，只估窄桥各截面的系数（展宽段固定为 1），带图的 Tc 误差与不带的比。"""
    d, j, snr = _W["d"], job["j"], job["snr"]
    bench, cols = _W["bench"], _W["cols"]
    d1 = {"tc": d["tc"][j][None], "defect_mask": d["defect_mask"][j][None], "defects": np.array(json.dumps([json.loads(str(d["defects"]))[j]]))}
    truth, info = bench.truth(d1, 0), sample_info(d, j)
    clean = variants(d, j, bench.mask.shape, _W["X"])
    S = noisy(clean["base"], snr, j, float(np.abs(clean["base"]).max()))
    nz = sc.estimate_noise(S, bench.mask, fast_axis=1)
    dec = _W["decs"]["q2"]
    curve, maps = sc.stability_curve(dec, S, bench.temps, CUT, nz, np.random.default_rng(RULE_SEED0 + j), region=bench.reg["roi"], n_draws=N_DRAWS, whiten=True, fast_axis=1)
    k = int(sc.choose_cutoff(CUT, curve, TOL))
    only_bridge = np.where(_W["groups"] < len(cols), _W["groups"], -1)
    r = ab.estimate(dec, S, CUT[k], only_bridge, _W["pin"][:len(cols)], rounds=ROUNDS, row_fraction=nz.get("row_fraction") or 0.0, fast_axis=1, sigma=nz["sigma"], max_error=MAX_ERROR)
    est = bl.fill_missing(bl.peak_temperature(r["w"], bench.temps, bench.mask, floor=0.0), bench.mask)
    return {"plain": score(maps[k], [], truth, info), "bridge_only": score(est, [], truth, info)}


def _diag_variant_job(job):
    """事后的诊断：带新缺陷的一份，只估窄桥各截面的系数（展宽段固定为 1）；截止长度用正式那一遍规则选的。"""
    d, j, snr = _W["d"], job["j"], job["snr"]
    bench, cols = _W["bench"], _W["cols"]
    d1 = {"tc": d["tc"][j][None], "defect_mask": d["defect_mask"][j][None], "defects": np.array(json.dumps([json.loads(str(d["defects"]))[j]]))}
    truth, info = bench.truth(d1, 0), sample_info(d, j)
    clean = variants(d, j, bench.mask.shape, _W["X"])
    S = noisy(clean[job["v"]], snr, j, float(np.abs(clean["base"]).max()))
    nz = sc.estimate_noise(S, bench.mask, fast_axis=1)
    only_bridge = np.where(_W["groups"] < len(cols), _W["groups"], -1)
    r = ab.estimate(_W["decs"][job["q"]], S, CUT[job["k"]], only_bridge, _W["pin"][:len(cols)], rounds=ROUNDS, row_fraction=nz.get("row_fraction") or 0.0, fast_axis=1,
                    sigma=nz["sigma"], max_error=MAX_ERROR)
    est = bl.fill_missing(bl.peak_temperature(r["w"], bench.temps, bench.mask, floor=0.0), bench.mask)
    return score(est, [], truth, info)


def stage_diag_variants():
    """事后的诊断（不参加验收）：带新缺陷的两份上，带吸收图以后远处的 Tc 误差变差，是展宽段逐像素的系数造成的吗。"""
    d = dataset()
    print("\n## 3 带新缺陷的两份：带吸收图以后远处（评估窗口）的 Tc 误差，全部分组与只估窄桥的比较\n")
    print("由 `python scripts/run_m12.py diag_variants` 生成。每一格是同一份数据上\"带图减不带\"的配对差 (mK) 和 90% 区间，后面是变差超过 5 mK 的样本数。\n")
    print("| 信噪比 | 权重 | 份 | 展宽段估了的比例（中位数） | 全部分组 | 变差超过 5 mK | 只估窄桥 | 变差超过 5 mK |\n| --- | --- | --- | --- | --- | --- | --- | --- |")
    err = lambda rows: 1e3 * np.array([np.sqrt(r["sq_far_roi"] / r["n_far_roi"]) if r["n_far_roi"] else np.nan for r in rows])
    ci = lambda v: f"{v[1]:+.1f} ({v[2]:+.1f}, {v[3]:+.1f})"
    count = lambda a, b: int(np.nansum(err(a) - err(b) > 5))
    with Pool(4, initializer=_init) as pool:
        for snr in SNRS[1:]:
            recs = pickle.loads((CACHE / f"synth_snr{snr:g}.pkl").read_bytes())
            for q, qn in (("q2", "\\|j\\|²"), ("q1", "\\|j\\|")):
                for v in ("absorb", "dead"):
                    plain, full = [r[v]["deconv_" + q] for r in recs], [r[v][f"deconv_{q}_abs"] for r in recs]
                    new = pool.map(_diag_variant_job, [{"j": r["j"], "snr": snr, "v": v, "q": q, "k": r[v]["deconv_" + q]["cutoff"]} for r in recs], chunksize=2)
                    print(f"| {snr:g} | {qn} | {VNAMES[v]} | {100 * np.median([r['taper_estimated'] for r in full]):.0f}% | {ci(rmse_pair(full, plain, 'sq_far_roi', 'n_far_roi'))} | "
                          f"{count(full, plain)} | {ci(rmse_pair(new, plain, 'sq_far_roi', 'n_far_roi'))} | {count(new, plain)} |", flush=True)


def _converge_job(job):
    """事后的检查：同一份数据做 10 轮，记各轮之间系数的变化、深度和远处的 Tc 误差在第 5 轮和第 10 轮的值。"""
    d, j, snr, v, q = _W["d"], job["j"], job["snr"], job["v"], job["q"]
    bench, cols = _W["bench"], _W["cols"]
    nb = len(cols)
    d1 = {"tc": d["tc"][j][None], "defect_mask": d["defect_mask"][j][None], "defects": np.array(json.dumps([json.loads(str(d["defects"]))[j]]))}
    truth, info = bench.truth(d1, 0), sample_info(d, j)
    clean = variants(d, j, bench.mask.shape, _W["X"])
    S = noisy(clean[v], snr, j, float(np.abs(clean["base"]).max()))
    nz = sc.estimate_noise(S, bench.mask, fast_axis=1)
    at, ref = np.abs(cols - info["u0"]) < info["half"], np.abs(cols - info["u0"]) > info["half"] + REF_GAP
    out = {}
    for rounds in (5, 10):
        r = ab.estimate(_W["decs"][q], S, CUT[job["k"]], _W["groups"], _W["pin"], rounds=rounds, row_fraction=nz.get("row_fraction") or 0.0, fast_axis=1,
                        sigma=nz["sigma"], max_error=MAX_ERROR)
        est = bl.fill_missing(bl.peak_temperature(r["w"], bench.temps, bench.mask, floor=0.0), bench.mask)
        row = score(est, [], truth, info)
        c = r["coeff"][:nb]
        out[rounds] = {"far": 1e3 * np.sqrt(row["sq_far_roi"] / row["n_far_roi"]) if row["n_far_roi"] else np.nan,
                       "depth": float(np.median(c[ref]) - c[at].min()) if ref.sum() >= 5 else np.nan, "rounds": int(r["rounds"]),
                       "taper_estimated": float(r["estimated"][nb:].mean())}
    step = np.abs(np.diff(r["history"], axis=0))
    out["bridge_step5"] = float(step[3, :nb].max()) if len(step) >= 4 else 0.0
    out["bridge_step10"] = float(step[-1, :nb].max()) if len(step) else 0.0
    out["taper_step5"] = float(step[3, nb:].max()) if len(step) >= 4 else 0.0
    out["taper_step10"] = float(step[-1, nb:].max()) if len(step) else 0.0
    return out


def stage_diag_converge(n=24):
    """事后的检查（评审提的，不参加验收）：交替求解 5 轮以后收敛了没有。前 n 个样本，信噪比 10 和 100。"""
    print("\n## 5 交替求解收敛了没有（合成数据；由 `python scripts/run_m12.py diag_converge` 生成）\n")
    print(f"前 {n} 个基础样本。正式的结果用 5 轮（规程定的上限）；这里同一份数据做 5 轮和 10 轮。前 5 轮与正式的结果是同一个计算。")
    print("系数的变化是一轮里的最大变化（各样本的中位数 / 最大值）；深度和远处的 Tc 误差是\"10 轮减 5 轮\"的绝对值（各样本的中位数 / 最大值）。\n")
    print("| 信噪比 | 份 | 权重 | 跑满 5 轮的样本 | 窄桥各截面：第 5 轮的变化 | 第 10 轮 | 展宽段各像素：第 5 轮 | 第 10 轮 | 深度的变化 | 远处 Tc 误差的变化 (mK) | 展宽段估了的比例：5 轮 → 10 轮（中位数） |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    mm = lambda v: f"{np.nanmedian(v):.3f} / {np.nanmax(v):.3f}"
    with Pool(4, initializer=_init) as pool:
        for snr in (SNRS[0], SNRS[-1]):
            recs = pickle.loads((CACHE / f"synth_snr{snr:g}.pkl").read_bytes())[:n]
            for v in VARIANTS:
                for q, qn in (("q2", "\\|j\\|²"), ("q1", "\\|j\\|")):
                    res = pool.map(_converge_job, [{"j": r["j"], "snr": snr, "v": v, "q": q, "k": r[v]["deconv_" + q]["cutoff"]} for r in recs], chunksize=1)
                    g = lambda key: np.array([x[key] for x in res], float)
                    dd = np.array([abs(x[10]["depth"] - x[5]["depth"]) for x in res])
                    df = np.array([abs(x[10]["far"] - x[5]["far"]) for x in res])
                    same = np.nanmax([abs(x[5]["depth"] - r[v][f"deconv_{q}_abs"]["depth"]) for x, r in zip(res, recs)])
                    print(f"| {snr:g} | {VNAMES[v]} | {qn} | {sum(x[5]['rounds'] == 5 for x in res)} / {len(res)} | {mm(g('bridge_step5'))} | {mm(g('bridge_step10'))} | "
                          f"{mm(g('taper_step5'))} | {mm(g('taper_step10'))} | {mm(dd)} | {np.nanmedian(df):.1f} / {np.nanmax(df):.1f} | "
                          f"{100 * np.median([x[5]['taper_estimated'] for x in res]):.0f}% → {100 * np.median([x[10]['taper_estimated'] for x in res]):.0f}% |"
                          + ("" if same < 1e-9 else f" （5 轮的深度与缓存的差 {same:.2g}）"), flush=True)


def stage_diag():
    """事后的诊断（不参加验收）。"""
    d = dataset()
    print("# M12 的事后诊断（由 `python scripts/run_m12.py diag` 生成；合成数据 SYNTHETIC）\n")
    print("看了结果以后做的，只为解释，不参加验收。\n")
    print("## 1 \"不灵敏\"的一段在吸收图上是什么样子\n")
    print("系数比参照低多少（各样本的中位数）；按新缺陷的长度分两半看被报出的比例（带最小深度的读法）。\n")
    print("| 信噪比 | 权重 | 深度：吸收少（真值的中位数） | 不灵敏 | 原样 | 不灵敏被报出：短于 0.25 μm 的 | 不短于 0.25 μm 的 | 规则选的截止长度的中位数 (nm) |\n| --- | --- | --- | --- | --- | --- | --- | --- |")
    for snr in SNRS:
        recs = pickle.loads((CACHE / f"synth_snr{snr:g}.pkl").read_bytes())
        half, coeff = np.array([r["half"] for r in recs]), np.array([r["coeff"] for r in recs])
        for q, qn in (("q2", "\\|j\\|²"), ("q1", "\\|j\\|")):
            key = f"deconv_{q}_abs"
            z = lambda v: np.array([r[v][key]["z"] for r in recs])
            dp = lambda v: np.array([r[v][key]["depth"] for r in recs])
            flag = (z("dead") >= Z_LIMIT) & (dp("dead") >= DEPTH_LIMIT)
            short = half < 0.125e-6
            cut = np.median([CUT[r["dead"]["deconv_" + q]["cutoff"]] for r in recs]) * 1e9
            print(f"| {snr:g} | {qn} | {np.median(dp('absorb')):.2f}（{np.median(1 - coeff):.2f}） | {np.median(dp('dead')):.3f} | {np.median(dp('base')):.3f} | "
                  f"{100 * flag[short].mean():.0f}%（{short.sum()} 个） | {100 * flag[~short].mean():.0f}%（{(~short).sum()} 个） | {cut:.0f} |")
    print("\n## 2 带吸收图以后评估窗口的 Tc 误差变差，是展宽段逐像素的系数造成的吗（\\|j\\|²，原样）\n")
    print("评估窗口和窄桥内部都看（验收的第 4 条两处都要过）。\n")
    print("| 信噪比 | 展宽段估了的比例（中位数） | 评估窗口，全部分组：带图减不带 (mK)，90% 区间 | 变差超过 5 mK 的样本数 | 评估窗口，只估窄桥 | 变差超过 5 mK 的样本数 | 窄桥内部，全部分组 | 窄桥内部，只估窄桥 |\n| --- | --- | --- | --- | --- | --- | --- | --- |")
    err = lambda rows: 1e3 * np.array([np.sqrt(r["sq_roi_background"] / r["n_roi_background"]) for r in rows])
    with Pool(4, initializer=_init) as pool:
        for snr in SNRS:
            recs = pickle.loads((CACHE / f"synth_snr{snr:g}.pkl").read_bytes())
            full, plain = [r["base"]["deconv_q2_abs"] for r in recs], [r["base"]["deconv_q2"] for r in recs]
            new = pool.map(_diag_job, [{"j": j, "snr": snr} for j in range(len(d["tc"]))], chunksize=2)
            ci = lambda v: f"{v[1]:+.1f} ({v[2]:+.1f}, {v[3]:+.1f})"
            a = rmse_pair(full, plain, "sq_roi_background", "n_roi_background")
            b = rmse_pair([r["bridge_only"] for r in new], [r["plain"] for r in new], "sq_roi_background", "n_roi_background")
            core_a = rmse_pair(full, plain, "sq_bridge_core_background", "n_bridge_core_background")
            core_b = rmse_pair([r["bridge_only"] for r in new], [r["plain"] for r in new], "sq_bridge_core_background", "n_bridge_core_background")
            check = np.abs(err([r["plain"] for r in new]) - err(plain)).max()
            print(f"| {snr:g} | {100 * np.median([r['taper_estimated'] for r in full]):.0f}% | {ci(a)} | {(err(full) - err(plain) > 5).sum()} | {ci(b)} | "
                  f"{(err([r['bridge_only'] for r in new]) - err([r['plain'] for r in new]) > 5).sum()} | {ci(core_a)} | {ci(core_b)} |" + ("" if check < 1e-6 else f" （重算的不带图的误差与缓存的差 {check:.2g} mK）"))


def stage_figure():
    out = json.loads((OUT_REP / "m12_results.json").read_text())
    S = out["by_snr"]
    snrs = list(S)
    colours = {"paper": "#7f7f7f", "deconv_q2": "#444444", "deconv_q1": "#1f77b4", "unet": "#d62728", "deconv_q2_abs": "#8c564b", "deconv_q1_abs": "#17becf"}
    labels = {"paper": "peak finding", "deconv_q2": "deconvolution |j|^2", "deconv_q1": "deconvolution |j|", "unet": "U-Net",
              "deconv_q2_abs": "|j|^2 + absorption map", "deconv_q1_abs": "|j| + absorption map"}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    x = np.arange(len(snrs))
    for col, v in enumerate(("absorb", "dead")):
        ax = axes[0, col]
        for k, m in enumerate(METHODS):
            y = [100 * S[s]["methods"][m][v]["false_near_vs_base"][0] for s in snrs]
            b = [100 * S[s]["methods"][m][v]["false_near_vs_base"][1] for s in snrs]
            ax.bar(x + 0.13 * (k - 2.5), y, 0.13, color=colours[m], label=labels[m])
            ax.plot(x + 0.13 * (k - 2.5), b, "k_", ms=9)
        ax.set_xticks(x, [f"SNR {s}" for s in snrs])
        ax.set_ylabel("false Tc defect near new defect (% of samples)")
        ax.set_title(f"SYNTHETIC: '{'less absorption' if v == 'absorb' else 'insensitive segment'}' (ASSUMED)\nblack marks: same place, sample without the new defect", fontsize=9)
        if col == 0:
            ax.legend(fontsize=7)
        ax = axes[1, col]
        for k, m in enumerate(METHODS):
            q = np.array([S[s]["methods"][m][v]["segment_bias_minus_base_mK"] for s in snrs], float)
            ax.errorbar(x + 0.06 * (k - 2.5), q[:, 0], yerr=[q[:, 0] - q[:, 1], q[:, 2] - q[:, 0]], color=colours[m], marker="o", ms=4, capsize=2, label=labels[m])
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(x, [f"SNR {s}" for s in snrs])
        ax.set_ylabel("Tc bias on the new defect (mK)")
        ax.set_title("Tc estimate on the new defect minus the same sample without it\nmedian over samples, bars 25-75 %", fontsize=9)
    ax = axes[0, 2]
    for q, style in (("q2", "-"), ("q1", "--")):
        for v, c in (("absorb", "#2ca02c"), ("base", "#444444"), ("dead", "#ff7f0e")):
            z = np.array([S[s]["absorption"][q]["z"][v] for s in snrs], float)
            ax.errorbar(x + (0.03 if q == "q1" else -0.03), z[:, 0], yerr=[z[:, 0] - z[:, 1], z[:, 2] - z[:, 0]], color=c, ls=style, marker="o", ms=4, capsize=2,
                        label=("less absorption" if v == "absorb" else "no new defect" if v == "base" else "insensitive segment") if q == "q2" else None)
    ax.axhline(Z_LIMIT, color="k", lw=0.8, ls=":")
    ax.set_xticks(x, [f"SNR {s}" for s in snrs])
    ax.set_yscale("symlog", linthresh=5)
    ax.set_ylabel("absorption map: dip score z (robust sigmas)")
    ax.set_title("SYNTHETIC: dip of the coefficient at the new defect\nsolid |j|^2, dashed |j|; dotted: pre-set limit 3", fontsize=9)
    ax.legend(fontsize=7)
    ax = axes[1, 2]
    for q, style in (("q2", "-"), ("q1", "--")):
        for key, v, c in (("flag_rate", "absorb", "#2ca02c"), ("flag_rate", "base", "#444444"), ("flag_rate", "dead", "#ff7f0e")):
            ax.plot(x, [100 * S[s]["absorption"][q][key][v] for s in snrs], color=c, ls=style, marker="o", ms=4)
        tcr = [S[s]["absorption"][q]["flag_rate_tc_defects"] for s in snrs]
        ax.plot(x, [np.nan if v is None else 100 * v for v in tcr], color="#9467bd", ls=style, marker="s", ms=4,
                label="at true Tc defects" if q == "q2" else None)
    ax.axhline(100 * FALSE_LIMIT, color="k", lw=0.8, ls=":")
    ax.set_xticks(x, [f"SNR {s}" for s in snrs])
    ax.set_ylabel("flagged as absorption (z >= 3) (%)")
    ax.set_title("green: less absorption, grey: none, orange: insensitive, purple: Tc defects\nsolid |j|^2, dashed |j|; dotted: 5 %", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG / "m12_defects.png", dpi=120)
    print(OUT_FIG / "m12_defects.png")


if __name__ == "__main__":
    t0 = time.time()
    if STAGE == "data":
        dataset()
    elif STAGE == "synth":
        stage_synth()
    elif STAGE == "tables":
        stage_tables()
    elif STAGE == "figure":
        stage_figure()
    elif STAGE == "diag":
        stage_diag()
    elif STAGE == "diag_variants":
        stage_diag_variants()
    elif STAGE == "diag_converge":
        stage_diag_converge()
    else:
        raise SystemExit(f"不认识的阶段：{STAGE}")
    if STAGE in ("data", "synth"):
        print(f"完成（{STAGE}），用时 {time.time() - t0:.0f} s")

#!/usr/bin/env python
"""M6 入口：WP4 的合成数据、三条基线（逐点找峰、模型反卷积、U-Net）和评估。

用法：
  python scripts/run_m6.py data     生成合成数据，写到 data/wp4/（不入库；4 核约 30 分钟）
  python scripts/run_m6.py train    训练 U-Net，权重写到 models/（CPU）
  python scripts/run_m6.py eval     评估三条基线，写 reports/m6_results.json 和 figures/m6_*.png
  python scripts/run_m6.py seeds    另外训练两个随机种子的 U-Net 并评估，把结果补进 reports/m6_results.json（要先做 eval）
  python scripts/run_m6.py all      依次做以上四步
  python scripts/run_m6.py tables   把 reports/m6_results.json 里的数字排成报告用的表格（Markdown，打印到屏幕）
  加 --quick：用很少的样本和训练轮数把 train、eval 的流程走一遍（几分钟），结果写到 data/wp4/quick/，只用来检查代码。
只在本机 CPU 上运行，不使用外部算力。
"""
import os
import sys

STAGE = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "all"
QUICK = "--quick" in sys.argv
if STAGE == "data":                         # 数据生成按样本并行，每个进程只用一个线程
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import dataclasses
import hashlib
import json
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from boson.inverse import baselines as bl
from boson.inverse import metrics as mt
from boson.inverse import synth
from boson.params import load_config
from boson.thermal import healing_length

CFG = load_config()
INV = CFG["inverse"]
DATA = ROOT / "data" / "wp4"
MODELS = ROOT / "models"
OUT_FIG, OUT_REP = (DATA / "quick", DATA / "quick") if QUICK else (ROOT / "figures", ROOT / "reports")
SEED0 = {"train": 0, "val": 100_000, "test": 200_000}
SNRS = [float(v) for v in INV["noise"]["snr_eval"]]
LINE = float(INV["noise"]["line_fraction"])
TOL = 150e-9                                # m，检出的缺陷与真实缺陷配对的最大距离
TOL2 = 100e-9                               # m，更严的配对距离（另报一组数）
SIGMAS = (0.0, 1.0, 2.0, 3.0)               # 论文做法的平滑宽度（像素）候选
CUTOFFS = (40e-9, 50e-9, 65e-9, 85e-9, 115e-9, 155e-9, 210e-9, 290e-9, 400e-9)   # 反卷积的截止长度 l_c (m) 候选
DETECT = [(win, th, n) for win in (21, 31, 41) for th in (0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.1) for n in (2, 3, 5, 8)]   # 剖面检测器：窗口（列）、阈值 (K)、最少列数
PROBS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98)   # U-Net 缺陷概率的阈值候选
FIG2B_ZONE_HALF_UM = 1.25                   # μm，论文 Fig. 2(b) 低 Tc 区的半长（digitized，见 reports/m2_results.json）
D_SPAN = 0.07                               # K，缺陷把所在截面的转变压低超过它（约等于局部转变的半高全宽），记作"强"缺陷
D_BINS = (0.0, 0.05, 0.07, 0.10, 0.13, 0.17, np.inf)
MTF_PERIODS = (0.15e-6, 0.2e-6, 0.3e-6, 0.4e-6, 0.6e-6, 0.8e-6)
MTF_AMPLITUDES = (0.02, 0.05, 0.10)         # K
MTF_PHASES = (0.0, np.pi / 2, np.pi, 3 * np.pi / 2)
MTF_BASE = (8.35, 0.20, 100e-9)             # 分辨率测试的器件：展宽段 Tc (K)、桥区比它低多少 (K)、两者之间过渡的宽度 (m)
METHODS = ("paper", "deconv", "unet")
TAGS = ("", "_background", "_defect", "_annulus")
SEED_KEYS = ("tc_rmse_roi_background_mK", "tc_rmse_bridge_core_background_mK", "tc_rmse_bridge_ends_background_mK",
             "tc_rmse_taper_background_mK", "precision", "recall")
r4 = lambda x: None if x is None or not np.isfinite(x) else float(f"{x:.4g}")


def synth_config(**override):
    t = INV["temperatures"]
    temps = tuple(np.round(np.arange(float(t["start"]), float(t["stop"]) + 1e-9, float(t["step"])), 4))
    pair = lambda k: tuple(float(v) for v in INV[k])
    base = dict(**{k: float(v) for k, v in INV["geometry"].items()}, temperatures=temps, bias_current=float(INV["bias_current"]),
                tip_radius=float(CFG["tip"]["radius"]), tip_power=float(CFG["tip"]["power"]),
                tc_lead=pair("tc_lead"), bridge_offset=pair("bridge_offset"), field_rms=pair("field_rms"),
                field_corr=pair("field_corr"), n_defects=tuple(int(v) for v in INV["n_defects"]), defect_depth=pair("defect_depth"),
                defect_radius=pair("defect_radius"), defect_bridge_prob=float(INV["defect_bridge_prob"]))
    return synth.SynthConfig(**{**base, **override})


def wp4_film(**override):
    import dataclasses
    film = synth.wp4_film(CFG, float(INV["transition_width"]), float(INV["rho_n"]))
    if override:
        film = dataclasses.replace(film, **override)
    return film


def fingerprint(cfg, film, tc_options=None):
    """合成数据设定（器件、分布、温度序列、薄膜参数）的指纹。存进数据文件和模型文件，设定改了就能发现。"""
    items = [dataclasses.asdict(cfg), dataclasses.asdict(film)] + ([tc_options] if tc_options else [])
    return hashlib.sha256(json.dumps(items, sort_keys=True, default=float).encode()).hexdigest()[:16]


def _one(job):
    seed, cfg, film, tc_options = job
    return synth.make_sample(seed, cfg, film, **tc_options)


def generate(name, seeds, cfg=None, film=None, workers=4, tc_options=None):
    """生成一组样本并存成 data/wp4/<name>.npz；已有同名文件且种子和设定都相同就直接读。

    已有的文件与现在的设定（指纹）或种子不符时报错停下，不悄悄重新生成：生成一次要几十分钟，
    而且旧文件可能还被训练好的模型用着。tc_options 传给 synth.random_tc（只用于消融）。
    """
    cfg, film = cfg or synth_config(), film or wp4_film()
    path, mark = DATA / f"{name}.npz", fingerprint(cfg, film, tc_options)
    if path.exists():
        d = np.load(path, allow_pickle=False)
        if np.array_equal(d["seeds"], seeds) and "fingerprint" in d.files and str(d["fingerprint"]) == mark:
            return {k: d[k] for k in d.files}
        raise SystemExit(f"{path} 是用别的设定或种子生成的（params/default.yaml 的 inverse 段改过？）。"
                         "确认不再需要以后删掉它，再重新运行。")
    DATA.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(workers) as pool:
        samples = pool.map(_one, [(int(s), cfg, film, tc_options or {}) for s in seeds], chunksize=4)
    out = {"seeds": np.asarray(seeds), "fingerprint": np.array(mark), "temperatures": np.asarray(cfg.temperatures),
           "stack": np.stack([s["stack"] for s in samples]), "tc": np.stack([s["tc"] for s in samples]),
           "defect_mask": np.stack([s["defect_mask"] for s in samples]),
           "defects": np.array(json.dumps([s["defects"] for s in samples]))}
    np.savez(path, **out)
    print(f"  {name}: {len(seeds)} 个样本，{time.time() - t0:.0f} s")
    return out


def stage_data():
    for name, n in INV["dataset"].items():
        generate(name, SEED0[name] + np.arange(int(n)))


# ---------------------------------------------------------------- 评估用的工具
class Bench:
    """一个器件轮廓上的评估环境：几何、评估区域、反卷积算符。healing 是反卷积假设的热化长度（默认取薄膜的）。"""

    def __init__(self, cfg=None, film=None, healing=None):
        self.cfg, self.film = cfg or synth_config(), film or wp4_film()
        self.geom = self.cfg.geometry()
        self.mask = self.geom.mask
        self.temps = np.asarray(self.cfg.temperatures)
        self.reg = mt.regions({"roi_half_x": float(INV["roi_half_x"]), "bridge_length": self.cfg.bridge_length}, self.geom)
        self.dec = bl.ThermalDeconvolver(self.geom, healing or healing_length(self.film), self.cfg.tip_radius)
        self.xc, self.yc, self.h = self.geom.x.mean(), self.geom.y.mean(), self.geom.h

    def truth(self, d, i, width=None):
        """第 i 个样本的真值。

        tc：Tc 图；zone：缺陷影响区（各缺陷中心 2.5σ 以内，算"背景"误差时排除）；label：缺陷标注（1.18σ 以内）；
        defects：评估窗口内的缺陷 [(行, 列, 类别, D, 自己的标注区), …]。
        D 是缺陷把它所在截面的转变压低的量（只对窄桥里的缺陷算）。截面是缺陷那一列的 N 个薄膜单元并联，
        并联电阻降到正常值一半的温度是 T = w·ln[(1/N)·Σ exp(Tc_y/w)]（w 是局部转变宽度）。把缺陷自己的高斯凹陷
        δ_y 代进去：D = −w·ln[(1/N)·Σ exp(−δ_y/w)]。缺陷盖住整个截面时 D 等于它的深度；只剩一个单元没被盖住时
        D ≈ w·ln N。D ≥ D_SPAN 的记作 bridge_strong，其余记作 bridge_weak。width 是数据的局部转变宽度（默认取薄膜的）。
        """
        w = width or self.film.transition_width
        defects = json.loads(str(d["defects"]))[i]
        jj, ii = np.mgrid[:self.geom.ny, :self.geom.nx]
        zone, items = np.zeros(self.mask.shape, bool), []
        for x, y, depth, sig in defects:
            row, col = (y + self.yc) / self.h - 0.5, (x + self.xc) / self.h - 0.5
            r2 = (jj - row) ** 2 + (ii - col) ** 2
            zone |= r2 < (2.5 * sig / self.h) ** 2
            if abs(x) < float(INV["roi_half_x"]):
                in_bridge = abs(x) < self.cfg.bridge_length / 2
                D = 0.0
                if in_bridge:
                    rows = np.nonzero(self.mask[:, int(round(col))])[0]
                    delta = depth * np.exp(-((rows - row) * self.h) ** 2 / (2 * sig**2))
                    D = -w * np.log(np.mean(np.exp(-delta / w)))
                kind = "taper" if not in_bridge else "bridge_strong" if D >= D_SPAN else "bridge_weak"
                items.append((row, col, kind, float(D), self.mask & (r2 < 2 * np.log(2) * (sig / self.h) ** 2)))
        return {"tc": d["tc"][i].astype(float), "zone": zone, "label": d["defect_mask"][i], "defects": items}

    def in_roi(self, found):
        return [f for f in found if abs((f[1] + 0.5) * self.h - self.xc) < float(INV["roi_half_x"])]


def noisy(stack, snr, seed, line=None, ref=None):
    """加噪声。line：逐行偏移与白噪声的标准差之比（默认取参数文件的）；ref：信噪比的参考信号（默认是这一叠图自己的最大值）。"""
    return synth.add_noise(stack, snr, np.random.default_rng(seed), LINE if line is None else line, ref)[0]


class Tally:
    """逐样本记下误差的平方和、像素数和缺陷配对结果；汇总时给出数值和自助法（对样本重抽样）的标准差。"""

    def __init__(self):
        self.rows = []

    def add(self, est, found, t, bench):
        row = {}
        for name, sel in bench.reg.items():
            for tag, pix in (("", sel), ("_background", sel & ~t["zone"]), ("_defect", sel & t["label"]),
                             ("_annulus", sel & t["zone"] & ~t["label"])):
                d = (est - t["tc"])[pix]
                row["sq_" + name + tag], row["sm_" + name + tag], row["n_" + name + tag] = float(d @ d), float(d.sum()), d.size
        for _, _, kind, _, own in t["defects"]:                       # 每个缺陷自己标注区内的误差，按类别累加
            d = (est - t["tc"])[own]
            row["sq_in_" + kind] = row.get("sq_in_" + kind, 0.0) + float(d @ d)
            row["n_in_" + kind] = row.get("n_in_" + kind, 0) + d.size
        if found is not None:
            found = bench.in_roi(found)
            centres = [(r, c) for r, c, *_ in t["defects"]]
            n, nf, _, hit = mt.match_defects(found, centres, TOL / bench.h)
            row.update(match=n, found=nf, match2=mt.match_defects(found, centres, TOL2 / bench.h)[0])
            for (_, _, kind, D, _), ok in zip(t["defects"], hit):
                b = "bin%d" % (np.searchsorted(D_BINS, D, side="right") - 1) if kind != "taper" else None
                for key in filter(None, (kind, b)):
                    row["true_" + key] = row.get("true_" + key, 0) + 1
                    row["hit_" + key] = row.get("hit_" + key, 0) + int(ok)
        self.rows.append(row)

    def head(self, n):
        """只含前 n 个样本的记录（与样本数较少的消融配对比较时用）。"""
        out = Tally()
        out.rows = self.rows[:n]
        return out

    def col(self, key):
        return np.array([r.get(key, 0) for r in self.rows], float)

    def rmse(self, key, idx=slice(None)):
        n = self.col("n_" + key)[idx].sum()
        return np.sqrt(self.col("sq_" + key)[idx].sum() / n) if n else np.nan

    def detection(self, idx=slice(None), match="match"):
        kinds = ("bridge_strong", "bridge_weak", "taper")
        m, f = self.col(match)[idx].sum(), self.col("found")[idx].sum()
        true = sum(self.col("true_" + k)[idx].sum() for k in kinds)
        return (m / f if f else np.nan), (m / true if true else np.nan)

    def f1(self):
        p, r = self.detection()
        return 2 * p * r / (p + r) if np.isfinite(p) and np.isfinite(r) and p + r > 0 else 0.0

    def boot(self, fn, n_boot=1000):
        """统计量 fn(下标) 对样本做自助法重抽样的标准差。重抽样的随机数固定，不同方法之间是配对的。"""
        rng = np.random.default_rng(12345)
        n = len(self.rows)
        vals = np.array([fn(rng.integers(0, n, n)) for _ in range(n_boot)], float)
        vals = vals[np.isfinite(vals)]                         # 没有定义的重抽样（例如一个缺陷也没检出时的精确率）不参加统计
        return float(vals.std()) if len(vals) else np.nan

    def summary(self, sd=True):
        out, keys = {}, sorted({k[3:] for r in self.rows for k in r if k.startswith("sq_")})
        for k in keys:
            if self.col("n_" + k).sum():
                out[f"tc_rmse_{k}_mK"] = r4(1e3 * self.rmse(k))
                if sd and (k.endswith("_background") or k.startswith("in_")):
                    out[f"tc_rmse_{k}_sd_mK"] = r4(1e3 * self.boot(lambda i: self.rmse(k, i)))
        for k in ("roi_background", "bridge_background", "taper_background", "bridge_core_background"):
            out[f"tc_bias_{k}_mK"] = r4(1e3 * self.col("sm_" + k).sum() / self.col("n_" + k).sum())
        if any("found" in r for r in self.rows):
            p, r = self.detection()
            p2, r2 = self.detection(match="match2")
            out.update({"defects_found": int(self.col("found").sum()), "defects_matched": int(self.col("match").sum()),
                        "precision": r4(p), "recall": r4(r), "precision_100nm": r4(p2), "recall_100nm": r4(r2)})
            if sd:
                out["precision_sd"] = r4(self.boot(lambda i: self.detection(i)[0]))
                out["recall_sd"] = r4(self.boot(lambda i: self.detection(i)[1]))
            groups = {"recall_by_kind": ("bridge_strong", "bridge_weak", "taper"),
                      "recall_by_transition_drop": tuple("bin%d" % b for b in range(len(D_BINS) - 1))}
            for name, ks in groups.items():
                out[name] = {k: r4(self.col("hit_" + k).sum() / self.col("true_" + k).sum()) for k in ks if self.col("true_" + k).sum()}
                out[name.replace("recall", "true")] = {k: int(self.col("true_" + k).sum()) for k in ks}
            if sd:
                out["recall_by_kind_sd"] = {k: r4(self.boot(lambda i: self.col("hit_" + k)[i].sum() / max(self.col("true_" + k)[i].sum(), 1)))
                                            for k in groups["recall_by_kind"] if self.col("true_" + k).sum()}
        return out

    def difference(self, other, key):
        """本方法与另一方法在同一批样本上的方均根误差之差 (mK) 和它的自助法标准差（配对重抽样）。"""
        d = 1e3 * (self.rmse(key) - other.rmse(key))
        return [r4(d), r4(1e3 * self.boot(lambda i: self.rmse(key, i) - other.rmse(key, i)))]


def chance_level(found, truth, bench, shifts=10):
    """偶然配上的水平：把第 i 个样本检出的缺陷与第 i+s 个样本的真实缺陷配对（s = 1…shifts），取平均。
    返回 (偶然的精确率, 偶然的召回率)。检出的位置与缺陷无关时，得到的精确率和召回率就是这个水平。"""
    n = len(found)
    centres = [[(r, c) for r, c, *_ in t["defects"]] for t in truth]
    hits = np.mean([sum(mt.match_defects(bench.in_roi(found[i]), centres[(i + s) % n], TOL / bench.h)[0] for i in range(n))
                    for s in range(1, shifts + 1)])
    n_found, n_true = sum(len(bench.in_roi(f)) for f in found), sum(len(c) for c in centres)
    return (r4(hits / n_found) if n_found else None), (r4(hits / n_true) if n_true else None)


def estimates(bench, d, snr, method, param, seed0, model=None, sub=None, line=None, ref=None):
    """对数据集 d 的每个样本加噪声并给出 Tc 估计。method: paper / deconv / unet。

    噪声按完整的温度序列加（信噪比的参考信号是 20 个温度里的最大值），再按 sub 取出一部分温度。
    param：论文做法是平滑宽度（像素），反卷积是截止长度 (m)。snr = None 时不加噪声。
    line、ref 传给 noisy（消融和分辨率测试用）；ref 可以是一个数，也可以每个样本一个。
    返回 (Tc 估计 (N, ny, nx)，论文做法和反卷积的已填补；U-Net 的缺陷概率图或 None)。
    """
    from boson.inverse import unet
    temps = bench.temps if sub is None else bench.temps[sub]
    stacks = d["stack"] if snr is None else np.stack([noisy(s, snr, seed0 + i, line, ref[i] if np.ndim(ref) else ref) for i, s in enumerate(d["stack"])])
    if sub is not None:
        stacks = stacks[:, sub]
    if method == "unet":
        tc, prob = unet.predict(model, stacks, bench.mask)
        return np.where(bench.mask, tc, np.nan), prob
    one = (lambda st: bl.paper_method(st, temps, bench.mask, param)) if method == "paper" else \
        (lambda st: bl.deconvolution_method(st, temps, bench.dec, param))
    return np.stack([bl.fill_missing(one(st), bench.mask) for st in stacks]), None


def detections(method, est, prob, det):
    """按选定的检测参数给出每个样本检出的缺陷。"""
    if method == "unet":
        return [bl.detect(pr, det) for pr in prob]
    return [bl.profile_defects(e, np.isfinite(e), *det) for e in est]


def tune(bench, val, model, sub=None, methods=METHODS):
    """在验证集上选各方法的参数（每个信噪比分别选）。返回 {信噪比: {方法: 参数}}。

    先选平滑宽度（论文做法）或截止长度（反卷积）：评估窗口内背景 Tc 的方均根误差最小；
    再选缺陷检测的参数：F1 最大。论文做法和反卷积用同一个剖面检测器（窗口、阈值、最少列数），
    U-Net 用它自己的缺陷概率图，只选阈值。反卷积另存下误差随截止长度变化的曲线。
    """
    truth = [bench.truth(val, i) for i in range(len(val["tc"]))]
    chosen = {}
    for snr in SNRS:
        chosen[f"{snr:g}"] = {}
        for method, grid in (("paper", SIGMAS), ("deconv", CUTOFFS), ("unet", (None,))):
            if method not in methods or (method == "unet" and model is None):
                continue
            trials = []
            for param in grid:
                est, prob = estimates(bench, val, snr, method, param, 7_000_000, model, sub)
                tally = Tally()
                for e, t in zip(est, truth):
                    tally.add(e, None, t, bench)
                trials.append(({k: 1e3 * tally.rmse(k + "_background") for k in ("roi", "bridge", "taper")}, param, est, prob))
            err, param, est, prob = min(trials, key=lambda tr: tr[0]["roi"])
            best = None
            for det in (PROBS if method == "unet" else DETECT):
                tally, found = Tally(), detections(method, est, prob, det)
                for e, f, t in zip(est, found, truth):
                    tally.add(e, f, t, bench)
                if best is None or tally.f1() > best[0]:
                    best = (tally.f1(), det)
            chosen[f"{snr:g}"][method] = {"param": param, "detector": best[1]}
            if method == "deconv":
                chosen[f"{snr:g}"][method]["lambda"] = r4(bench.dec.lam(param))
                chosen[f"{snr:g}"][method]["validation_error_vs_cutoff_mK"] = [
                    [r4(c * 1e9), r4(tr[0]["roi"]), r4(tr[0]["bridge"]), r4(tr[0]["taper"])] for c, tr in zip(grid, trials)]
    return chosen


def reference_map(t, bench, names):
    """参照：只知道 names 里每个区域的平均 Tc（平均不含缺陷影响区）。"""
    flat = t["tc"].copy()
    for name in names:
        clean = bench.reg[name] & ~t["zone"]
        flat[bench.reg[name]] = t["tc"][clean if clean.any() else bench.reg[name]].mean()
    return flat


def test_with(bench, test, chosen, model, sub=None, label="", methods=METHODS, keep=False, main=None, line=None, truth_width=None,
              noise_ref=None):
    """用选定的参数在测试集上评估。返回 {信噪比: {方法: 指标}}；keep 为真时另返回各方法的估计图、检出结果、真值和逐样本记录。

    每个信噪比下另有：region_mean_reference（只知道窄桥和展宽段各自的平均 Tc；窄桥内部和两端的参照值按各自的平均算）、
    unet_minus_deconvolution（两种方法的误差之差和它的自助法标准差）。
    main 是主结果的逐样本记录 {(信噪比, 方法): Tally}：给了就对每种方法另算 difference_from_main_mK，即本情形减主结果的误差之差
    和它的配对自助法标准差。这要求 test 的第 i 个样本与主测试集的第 i 个样本同种子（只差被改动的那一项）。
    line：逐行偏移的比例（默认取参数文件的）；truth_width：数据的局部转变宽度（只影响缺陷的分类）。
    noise_ref：每个样本的噪声参考信号。默认是该样本自己的最大信号，即"信噪比相同"；物理条件变了以后最大信号也变，
    给主测试集同一个样本的最大信号，就是"噪声的绝对大小相同"。
    """
    truth = [bench.truth(test, i, truth_width) for i in range(len(test["tc"]))]
    results, maps, kept = {}, {}, {}
    for snr in SNRS:
        key = f"{snr:g}"
        results[key], tallies = {}, {}
        for method in methods:
            if method not in chosen[key] or (method == "unet" and model is None):
                continue
            c = chosen[key][method]
            est, prob = estimates(bench, test, snr, method, c["param"], 8_000_000, model, sub, line, noise_ref)
            found = detections(method, est, prob, c["detector"])
            tally = Tally()
            for e, f, t in zip(est, found, truth):
                tally.add(e, f, t, bench)
            results[key][method] = tally.summary()
            results[key][method]["chance_precision"], results[key][method]["chance_recall"] = chance_level(found, truth, bench)
            tallies[method] = kept[(key, method)] = tally
            if main is not None and (key, method) in main:
                results[key][method]["difference_from_main_mK"] = {
                    k: tally.difference(main[(key, method)].head(len(truth)), k + "_background") for k in ("roi", "bridge_core", "bridge_ends", "taper")}
            if keep:
                maps[(snr, method)] = (est, found)
        coarse, fine = Tally(), Tally()
        for t in truth:
            coarse.add(reference_map(t, bench, ("bridge", "taper")), None, t, bench)
            fine.add(reference_map(t, bench, ("bridge_core", "bridge_ends", "taper")), None, t, bench)
        ref = {k: v for k, v in coarse.summary(sd=False).items() if k.startswith("tc_rmse")}
        ref.update({k: v for k, v in fine.summary(sd=False).items() if k.startswith("tc_rmse_bridge_core") or k.startswith("tc_rmse_bridge_ends")})
        results[key]["region_mean_reference"] = ref
        if "unet" in tallies and "deconv" in tallies:
            results[key]["unet_minus_deconvolution_mK"] = {
                k: tallies["unet"].difference(tallies["deconv"], k + "_background") for k in ("roi", "bridge_core", "bridge_ends", "taper")}
        r = results[key]
        print(f"  {label}信噪比 {snr:g}：" + "；".join(
            f"{m} 背景 {r[m]['tc_rmse_roi_background_mK']} mK（桥内部 {r[m]['tc_rmse_bridge_core_background_mK']}，桥两端 "
            f"{r[m]['tc_rmse_bridge_ends_background_mK']}，展宽段 {r[m]['tc_rmse_taper_background_mK']}），P/R {r[m]['precision']}/{r[m]['recall']}"
            for m in methods if m in r) + f"；参照 {ref['tc_rmse_roi_background_mK']} mK")
    return (results, maps, truth, kept) if keep else results


# ---------------------------------------------------------------- U-Net
def load_split(name):
    d = generate(name, SEED0[name] + np.arange(int(INV["dataset"][name])))
    return head(d, 12) if QUICK else d


def head(d, n):
    """数据集的前 n 个样本（--quick 用）。"""
    out = {k: (v[:n] if k in ("seeds", "stack", "tc", "defect_mask") else v) for k, v in d.items()}
    out["defects"] = np.array(json.dumps(json.loads(str(d["defects"]))[:n]))
    return out


def train_unet(path, sub=None, epochs=None, seed=None):
    """训练并保存 U-Net；已有权重文件且设定相同就直接读。sub 是温度的下标（消融用），seed 是随机种子。

    只取一部分温度时，训练噪声仍按完整温度序列的最大信号定标（与评估一致）。
    训练期间在权重文件旁边放一个 .lock 文件；另一个进程要用同一个网络时等它训练完，不重复训练。
    """
    import torch

    from boson.inverse import unet
    u = INV["unet"]
    epochs = 2 if QUICK else int(epochs or u["epochs"])
    path = DATA / "quick" / Path(path).name if QUICK else path
    bench = Bench()
    temps = bench.temps if sub is None else bench.temps[sub]
    meta = {"temperatures": [float(t) for t in temps], "base_channels": int(u["base_channels"]), "epochs": epochs,
            "batch_size": int(u["batch_size"]), "learning_rate": float(u["learning_rate"]),
            "seed": int(u["seed"] if seed is None else seed),
            "n_train": 12 if QUICK else int(INV["dataset"]["train"]), "snr_train": [float(v) for v in INV["noise"]["snr_train"]],
            "line_fraction": LINE, "noise_reference": "maximum of the full temperature series",
            "data_fingerprint": fingerprint(bench.cfg, bench.film), "threads": 4}
    lock = Path(path).with_suffix(".lock")                     # 训练期间存在；进程被杀掉以后要手工删掉
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    told = False
    while True:
        saved = None
        if Path(path).exists():
            try:
                saved = torch.load(path, weights_only=False)
            except Exception:                                  # 另一个进程正在写这个文件
                saved = None
        if saved is not None and saved["meta"] == meta:
            model = unet.UNet(len(temps) + 1, meta["base_channels"])
            model.load_state_dict(saved["state"])
            return model, saved["history"], {**meta, "torch": saved.get("torch")}
        try:
            lock.touch(exist_ok=False)                         # 原子地占住：两个进程不会同时训练同一个网络
            break
        except FileExistsError:
            if not told:
                print(f"  {lock} 存在：另一个进程正在训练这个网络，等它写出权重。如果并没有进程在训练（上次被中断），请删掉这个文件")
                told = True
            time.sleep(30)
    try:
        if saved is not None:                                  # 文件在，但训练设定不同
            if not QUICK and Path(path).parent == MODELS:
                raise SystemExit(f"{path} 的训练设定与现在的不同。入库的权重是参照，不自动覆盖；确认要重新训练就先删掉它。")
            print(f"  {path} 的训练设定与现在的不同，重新训练并覆盖")
        torch.set_num_threads(meta["threads"])
        train, val = load_split("train"), load_split("val")
        full = lambda d: np.abs(d["stack"]).reshape(len(d["stack"]), -1).max(axis=1)
        pick = lambda d: {"stack": d["stack"] if sub is None else d["stack"][:, sub], "tc": d["tc"], "defect_mask": d["defect_mask"],
                          "ref": full(d)}
        t0 = time.time()
        model, history = unet.train(pick(train), pick(val), bench.mask, meta["snr_train"], LINE, meta["base_channels"], epochs,
                                    meta["batch_size"], meta["learning_rate"], meta["seed"])
        print(f"  训练 {len(temps)} 个温度的 U-Net（种子 {meta['seed']}）：{time.time() - t0:.0f} s")
        torch.save({"state": model.state_dict(), "meta": meta, "history": history, "torch": torch.__version__}, path)
    finally:
        lock.unlink(missing_ok=True)
    return model, history, {**meta, "torch": torch.__version__}


def stage_train():
    train_unet(MODELS / "wp4_unet.pt")


# ---------------------------------------------------------------- 有效分辨率
def mtf_data(bench):
    """沿桥的正弦 Tc 调制的无噪声图：各幅度 × 各周期 × 各相位，另加一个不带调制的参照器件。

    返回 (调制图样 (N, ny, nx)，图叠 (N+1, 20, ny, nx)，标签 [(幅度, 周期, 相位), …])；图叠的最后一个是参照器件。
    """
    cfg, g = bench.cfg, bench.geom
    labels = [(a, per, ph) for a in MTF_AMPLITUDES for per in MTF_PERIODS for ph in MTF_PHASES]
    key = np.array(labels).ravel()
    path = DATA / ("quick/mtf.npz" if QUICK else "mtf_v2.npz")
    if QUICK:
        labels = [(0.05, per, ph) for per in MTF_PERIODS[2:5] for ph in MTF_PHASES[:2]]
        key = np.array(labels).ravel()
    mark = fingerprint(cfg, bench.film, {"mtf_base": MTF_BASE})
    if path.exists():
        d = np.load(path)
        if np.array_equal(d["key"], key) and "fingerprint" in d.files and str(d["fingerprint"]) == mark:
            return d["pattern"], d["stack"], labels
        raise SystemExit(f"{path} 是用别的设定生成的。确认不再需要以后删掉它，再重新运行。")
    from scipy.ndimage import gaussian_filter
    X = np.broadcast_to(g.x - bench.xc, g.mask.shape)
    inside = gaussian_filter((np.abs(X) < cfg.bridge_length / 2).astype(float), MTF_BASE[2] / g.h)
    base = MTF_BASE[0] - MTF_BASE[1] * inside                     # 展宽段 8.35 K，桥区 8.15 K
    pattern = np.array([a * np.sin(2 * np.pi * X / per + ph) * inside for a, per, ph in labels])
    with Pool(4) as pool:
        stacks = pool.starmap(synth.forward_stack, [(cfg.geometry(tc), bench.film, cfg.temperatures, cfg.bias_current,
                                                      cfg.tip_radius, cfg.tip_power) for tc in [*(base + pattern), base]])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, key=key, fingerprint=np.array(mark), pattern=pattern.astype(np.float32), stack=np.array(stacks, np.float32))
    return pattern.astype(np.float32), np.array(stacks, np.float32), labels


def mtf_curves(bench, chosen, model, n_noise=2):
    """各方法在各信噪比下的调制还原比例和有效分辨率。

    还原比例：带调制与不带调制两个器件的 Tc 估计之差，对调制图样做回归的斜率（两者都先减去各自的平均，
    所以整体的偏移不算还原出来的调制）。两个器件加的是同一份噪声：随机数相同，绝对大小也相同，都按
    不带调制的器件的最大信号定标（调制把转变摊开，带调制的器件最大信号更小；按各自的最大值定标的话，
    调制越大噪声越小，会把还原比例抬高）。用差值是为了去掉桥两端 Tc 过渡的贡献；回归只用窄桥的内部（离桥端 0.2 μm 以上，现在是 |x| < 0.45 μm）。
    每个幅度、周期下对相位和噪声取平均，并记下各相位之间的最小值和最大值。
    有效分辨率：还原比例第一次达到一半时的半周期。stays_above_half 记录达到以后是否一直不低于一半；
    resolution_is_upper_bound 为真表示最短的周期就已经达到一半，给出的只是上限。
    """
    pattern, stack, labels = mtf_data(bench)
    n_noise = 1 if QUICK else n_noise
    sel = bench.reg["bridge_core"]
    ref = float(np.abs(stack[-1]).max())                          # 噪声按不带调制的器件的最大信号定标
    out = {}
    for snr in SNRS:
        key = f"{snr:g}"
        out[key] = {}
        for method in METHODS:
            if method not in chosen[key] or (method == "unet" and model is None):
                continue
            slopes = np.zeros((len(labels), n_noise))
            for r in range(n_noise):                                # 同一份噪声加在带调制和不带调制的器件上
                est = []
                for k in range(len(stack)):
                    e, _ = estimates(bench, {"stack": stack[k:k + 1]}, snr, method, chosen[key][method]["param"], 9_000_000 + r, model, ref=ref)
                    est.append(np.nan_to_num(e[0], nan=np.nanmedian(e[0])))
                for k in range(len(labels)):
                    slopes[k, r] = mt.modulation_transfer(est[k] - est[-1], pattern[k].astype(float), sel)
            res = {}
            for a in sorted({lab[0] for lab in labels}):
                rows = [[slopes[k].mean() for k, lab in enumerate(labels) if lab[0] == a and lab[1] == per]
                        for per in sorted({lab[1] for lab in labels})]
                periods = sorted({lab[1] for lab in labels})
                mtf = [float(np.mean(v)) for v in rows]
                half = mt.resolution_from_mtf(periods, mtf)
                res[f"{a:g} K"] = {"periods_um": [r4(per * 1e6) for per in periods], "mtf": [r4(v) for v in mtf],
                                   "mtf_min_over_phases": [r4(min(v)) for v in rows], "mtf_max_over_phases": [r4(max(v)) for v in rows],
                                   "resolution_half_period_nm": r4(half * 1e9) if half else None,
                                   "resolution_is_upper_bound": bool(mtf[0] >= 0.5), "stays_above_half": mt.stays_above(mtf)}
            out[key][method] = res
    return out


# ---------------------------------------------------------------- 其他检查
def noise_free_limit(bench, test, n=100):
    """反卷积这条路线在没有噪声时的误差：对无噪声的图做几乎不加正则化的反卷积（截止长度 5 nm），再逐像素找峰。
    这是一个算例，不是经过优化的下限（独立复核试过 0.5–5 nm，结果不变）。只用前 n 个测试样本。"""
    d = head(test, n)
    est, _ = estimates(bench, d, None, "deconv", 5e-9, 0)
    tally = Tally()
    for i, e in enumerate(est):
        tally.add(e, None, bench.truth(d, i), bench)
    return {k: v for k, v in tally.summary(sd=False).items() if k.startswith("tc_rmse") and "background" in k or k.startswith("tc_bias")}


def loop_gain_stats(bench, test, n=6):
    """前 n 个测试样本在各浴温下的电–热回路增益的最大值（恒流 10 μA）。"""
    from boson.coupling import loop_gain, solve
    peak = []
    for i in range(n):
        g = bench.cfg.geometry(test["tc"][i].astype(float))
        gains = []
        for T in bench.temps:
            sol = solve(g, bench.film, float(T), "current", bench.cfg.bias_current, max_dT=1.0, max_dF=0.25, max_iter=60)
            gains.append(loop_gain(sol, g, bench.film)[0])
        peak.append(max(gains))
    return {"samples": n, "max_over_temperatures": [r4(v) for v in peak], "median": r4(float(np.median(peak)))}


def defect_contrast(bench, test):
    """缺陷在原始的图上是亮还是暗（无噪声的图）。

    取窄桥里只有一个缺陷、它是强缺陷而且在窄桥内部的样本。在"桥上离缺陷 0.25 μm 以外的地方信号最大"的那个温度上，
    算缺陷所在那一列的信号（沿宽度平均）与那些远处的列的平均信号之比。小于 1 表示缺陷是暗的。
    """
    rows = np.nonzero(bench.mask[:, bench.geom.nx // 2])[0]
    cols = np.nonzero(bench.reg["bridge_core"][rows[0]])[0]
    ratios = []
    for i in range(len(test["tc"])):
        inside = [(c, k) for _, c, k, *_ in bench.truth(test, i)["defects"] if k != "taper"]
        if len(inside) != 1 or inside[0][1] != "bridge_strong":
            continue
        col = int(round(inside[0][0]))
        far = [c for c in cols if abs(c - col) * bench.h > 0.25e-6]
        if col not in cols or len(far) < 4:
            continue
        prof = test["stack"][i][:, rows, :].mean(axis=1)             # (温度, x)
        k = int(np.argmax(prof[:, far].mean(axis=1)))
        ratios.append(float(prof[k, col] / prof[k, far].mean()))
    ratios = np.array(ratios)
    return {"what": "无噪声的图上，桥上别处信号最大的那个温度，强缺陷所在位置的信号 / 别处的信号（只含一个窄桥缺陷的样本）",
            "n_samples": int(len(ratios)), "median": r4(float(np.median(ratios))),
            "quartiles": [r4(float(q)) for q in np.percentile(ratios, [25, 75])], "fraction_below_1": r4(float((ratios < 1).mean()))}


def smear_length(bench, est_all, min_step=0.05):
    """逐点找峰的图上，桥区偏低的 Tc 伸进展宽段多远：沿器件轴线，估计值越过"桥区水平与展宽段水平的中点"的位置
    减去窄桥端点的位置 (m)。每个样本两端各算一次；两个水平相差不到 min_step (K) 的不算。返回各端的结果。"""
    g = bench.geom
    x = g.x - bench.xc
    rows = slice(g.ny // 2 - 1, g.ny // 2 + 1)
    out = []
    for est in est_all:
        axis = np.nanmean(est[rows], axis=0)
        low = np.nanmedian(axis[np.abs(x) < 0.3e-6])
        for sign in (-1, 1):
            side = (sign * x > 0)
            high = np.nanmedian(axis[side & (np.abs(x) > 1.2e-6) & (np.abs(x) < 1.6e-6)])
            if high - low < min_step:
                continue
            xs, ys = np.abs(x[side]), axis[side]
            order = np.argsort(xs)
            cross = np.nonzero(ys[order] > 0.5 * (low + high))[0]
            if len(cross):
                out.append(xs[order][cross[0]] - bench.cfg.bridge_length / 2)
    return np.array(out)


# ---------------------------------------------------------------- 图
NAMES = {"paper": "pixel-wise peak (paper)", "deconv": "model deconvolution", "unet": "U-Net"}
COLORS = {"paper": "C0", "deconv": "C1", "unet": "C2"}
KIND_TEXT = {"bridge_strong": "defect lowers the transition of its cross-section by ≥ 0.07 K",
             "bridge_weak": "defect lowers the transition of its cross-section by < 0.07 K", "taper": "defect in a taper"}


def fig_examples(bench, maps, truth, snr=30.0):
    """测试集里每类缺陷的第一个样本（不按结果挑选）：真值和三种方法的 Tc 图，标出真实的和检出的缺陷。"""
    def first(kind):
        for i, t in enumerate(truth):
            kinds = [k for _, _, k, *_ in t["defects"]]
            if kinds == [kind]:                                   # 只有一个缺陷，而且是这一类
                return i
        return None
    pick = [(k, first(k)) for k in ("bridge_strong", "bridge_weak", "taper")]
    pick = [(k, i) for k, i in pick if i is not None] or [("", 0)]
    g = bench.geom
    ext = [1e6 * (g.x[0] - bench.xc - g.h / 2), 1e6 * (g.x[-1] - bench.xc + g.h / 2), 1e6 * (g.y[0] - bench.yc - g.h / 2), 1e6 * (g.y[-1] - bench.yc + g.h / 2)]
    um = lambda row, col: (1e6 * ((col + 0.5) * g.h - bench.xc), 1e6 * ((row + 0.5) * g.h - bench.yc))
    fig, axes = plt.subplots(len(pick), 4, figsize=(17, 2.7 * len(pick)), squeeze=False)
    for r, (kind, i) in enumerate(pick):
        t = truth[i]
        lo, hi = np.percentile(t["tc"][bench.reg["roi"]], [1, 99])
        panels = [(f"true $T_c$, test sample {i}", np.where(bench.mask, t["tc"], np.nan), [])] + \
                 [(NAMES[m], maps[(snr, m)][0][i], maps[(snr, m)][1][i]) for m in METHODS if (snr, m) in maps]
        for ax, (title, img, found) in zip(axes[r], panels):
            im = ax.imshow(img, origin="lower", extent=ext, cmap="viridis", vmin=lo, vmax=hi)
            for row, col, *_ in t["defects"]:
                ax.plot(*um(row, col), "o", mfc="none", mec="w", ms=11, mew=1.2)
            for row, col in bench.in_roi(found):
                ax.plot(*um(row, col), "x", color="r", ms=7, mew=1.5)
            ax.set_xlim(-1e6 * float(INV["roi_half_x"]), 1e6 * float(INV["roi_half_x"]))
            ax.set_title(title, fontsize=10)
            ax.set(xlabel="x (μm)", ylabel="y (μm)")
            plt.colorbar(im, ax=ax, fraction=0.025, pad=0.01).set_label("K", fontsize=8)
        axes[r, 0].text(0.0, 1.32, f"Row {r + 1}: {KIND_TEXT.get(kind, '')}", transform=axes[r, 0].transAxes, fontsize=10, weight="bold")
    fig.suptitle(f"M6 · SYNTHETIC test data, SNR {snr:g}. White circles: true defects; red crosses: detected defects. "
                 "Rows show the first test sample with a single defect of each type (not selected by result)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "m6_examples.png", dpi=110)
    plt.close(fig)
    return [i for _, i in pick]


def fig_metrics(results, mtf, ablation, limit, cases):
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10))
    snr = np.array(SNRS)
    get = lambda m, k: np.array([results[f"{x:g}"][m].get(k, np.nan) for x in SNRS], float)
    panels = ((axes[0, 0], "bridge_core", f"(a) $T_c$ error inside the bridge (|x| < {1e6 * (synth_config().bridge_length / 2 - 0.2e-6):.2f} μm)"),
              (axes[0, 1], "taper", "(b) $T_c$ error in the tapers"))
    for ax, region, title in panels:
        for m in METHODS:
            ax.errorbar(snr, get(m, f"tc_rmse_{region}_background_mK"), yerr=get(m, f"tc_rmse_{region}_background_sd_mK"),
                        fmt="o-", color=COLORS[m], capsize=3, label=NAMES[m])
        ax.semilogx(snr, get("region_mean_reference", f"tc_rmse_{region}_background_mK"), "k:", label="reference: region mean only")
        ax.axhline(limit[f"tc_rmse_{region}_background_mK"], color="C1", ls="--", lw=0.8, label="deconvolution without noise")
        ax.set(xscale="log", xlabel="signal-to-noise ratio", ylabel="rms error of $T_c$ (mK), defect zones excluded", title=title, ylim=(0, None))
        ax.legend(fontsize=8)
    ax = axes[0, 2]
    for m in METHODS:
        ax.errorbar(snr * 0.97, get(m, "recall"), yerr=get(m, "recall_sd"), fmt="o-", color=COLORS[m], capsize=3, label=NAMES[m] + ": recall")
        ax.errorbar(snr * 1.03, get(m, "precision"), yerr=get(m, "precision_sd"), fmt="s--", color=COLORS[m], mfc="none", capsize=3,
                    label=NAMES[m] + ": precision")
    ax.semilogx(snr, get("unet", "chance_precision"), "k:", lw=1, label="chance level (precision, U-Net detections)")
    ax.set(xscale="log", xlabel="signal-to-noise ratio", ylabel="fraction", title="(c) Defect detection, all defects in the window", ylim=(0, 1.02))
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    ax = axes[1, 0]
    edges = [f"{1e3 * a:.0f}–{1e3 * b:.0f}" if np.isfinite(b) else f"> {1e3 * a:.0f}" for a, b in zip(D_BINS[:-1], D_BINS[1:])]
    n_true = results["30"]["deconv"]["true_by_transition_drop"]
    for k, m in enumerate(METHODS):
        rec = results["30"][m]["recall_by_transition_drop"]
        ax.bar(np.arange(len(edges)) + 0.27 * (k - 1), [rec.get("bin%d" % b) or 0.0 for b in range(len(edges))], 0.27, color=COLORS[m], label=NAMES[m])
    ax.set_xticks(np.arange(len(edges)))
    ax.set_xticklabels([f"{e}\n(n = {n_true.get('bin%d' % b, 0)})" for b, e in enumerate(edges)], fontsize=8)
    ax.set(xlabel="how far the defect lowers the transition temperature of its cross-section (mK)", ylabel="recall",
           title="(d) Recall of bridge defects, SNR 30", ylim=(0, 1.02))
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    for m in METHODS:
        c = mtf["30"][m]["0.05 K"]
        per = np.array(c["periods_um"])
        ax.fill_between(per, c["mtf_min_over_phases"], c["mtf_max_over_phases"], color=COLORS[m], alpha=0.15)
        ax.semilogx(per, c["mtf"], "o-", color=COLORS[m], label=NAMES[m])
    ax.axhline(0.5, color="k", ls=":", lw=0.8)
    ax.set(xlabel="period of the $T_c$ modulation along the bridge (μm)", ylabel="recovered fraction of the modulation",
           title="(e) Modulation transfer, SNR 30, 0.05 K modulation\n(bands: range over four phases)")
    ax.legend(fontsize=8)
    ax = axes[1, 2]
    kept = lambda key: "%.2f–%.2f K" % (cases[key]["temperatures_K"][0], cases[key]["temperatures_K"][-1])
    shown = [("main", results["30"])] + [(label, ablation[key]["30"]) for label, key in (
        ("10 temp.\n" + (kept("10_temperatures") if "10_temperatures" in cases else ""), "10_temperatures"),
        ("5 temp.\n" + (kept("5_temperatures") if "5_temperatures" in cases else ""), "5_temperatures"),
        ("true $L_{th}$\n0.5 μm", "true_healing_length_0.5um"), ("true $L_{th}$\n1.5 μm", "true_healing_length_1.5um"),
        ("width\n0.04 K", "transition_width_0.04K"), ("boundary\n25 nm", "bridge_boundary_25nm"),
        ("boundary\nmoved 150 nm", "bridge_boundary_moved_150nm")) if key in ablation]
    for k, m in enumerate(METHODS):
        ax.bar(np.arange(len(shown)) + 0.27 * (k - 1), [c[m]["tc_rmse_roi_background_mK"] for _, c in shown], 0.27,
               yerr=[c[m].get("tc_rmse_roi_background_sd_mK") or 0.0 for _, c in shown], capsize=2, color=COLORS[m], label=NAMES[m])
    ax.plot(np.arange(len(shown)), [c["region_mean_reference"]["tc_rmse_roi_background_mK"] for _, c in shown], "k_", ms=22, mew=1.5,
            label="reference: region mean only")
    ax.set_xticks(np.arange(len(shown)))
    ax.set_xticklabels([c[0] for c in shown], fontsize=7)
    ax.set(ylabel="rms error of $T_c$ (mK), defect zones excluded",
           title="(f) Ablations, SNR 30, whole evaluation window\n(fewer temperatures: re-tuned and re-trained, all 200 test samples;\n"
                 "other cases: methods as in the main case, first 100 test seeds)")
    ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=0.3)
    fig.suptitle("M6 · Inversion baselines on SYNTHETIC data from the WP1 forward model (all distributions ASSUMED; no real data). "
                 "Error bars: bootstrap over test samples", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "m6_metrics.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- 评估
def stage_eval():
    bench = Bench()
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    val, test = load_split("val"), load_split("test")
    model, history, meta = train_unet(MODELS / "wp4_unet.pt")
    film = bench.film
    n_extra, n_val, pre = (8, 8, "quick_") if QUICK else (100, 50, "")
    print("主结果（20 个温度）")
    chosen = tune(bench, val, model)
    results, maps, truth, tallies = test_with(bench, test, chosen, model, keep=True)
    limit = noise_free_limit(bench, test, 12 if QUICK else 100)
    mtf = mtf_curves(bench, chosen, model)
    smear = smear_length(bench, maps[(30.0, "paper")][0])
    gains = loop_gain_stats(bench, test, 2 if QUICK else 6)

    ablation, extra, cases = {}, {}, {}

    def case(name, what, data, res, **more):
        """记下一个消融情形：结果、改了什么、用了哪些样本。"""
        ablation[name] = res
        cases[name] = {"what": what, "n_samples": int(len(data["tc"])), "seeds": [int(data["seeds"][0]), int(data["seeds"][-1])], **more}

    peak = lambda d: np.abs(d["stack"]).reshape(len(d["stack"]), -1).max(axis=1)
    main_peak = peak(test)

    def mismatch(name, what, data, **kw):
        """数据的物理条件与方法的假设不同（参数和 U-Net 沿用主结果的），算两遍。
        第一遍信噪比相同：噪声按这份数据自己的最大信号定标，是观测到的数据质量相同时的比较。
        第二遍噪声的绝对大小相同：噪声按主测试集同一个样本的最大信号定标，是同一台仪器上的比较，信号变弱或变强也算在内。"""
        ratio = peak(data) / main_peak[:len(data["tc"])]
        more = {"peak_signal_ratio_to_main": [r4(float(np.median(ratio))), r4(float(ratio.min())), r4(float(ratio.max()))]}
        case(name, what + "；信噪比相同（噪声按这份数据自己的最大信号定标）", data,
             test_with(bench, data, chosen, model, main=tallies, label=name + "，", **kw), **more)
        case(name + "_same_absolute_noise", what + "；噪声的绝对大小与主测试集的同一个样本相同", data,
             test_with(bench, data, chosen, model, main=tallies, label=name + "（噪声绝对大小相同），", noise_ref=main_peak[:len(data["tc"])], **kw),
             **more)

    keys = SEED_KEYS
    # 1. 温度点更少：各方法重新选参数，U-Net 重新训练（轮数与主结果相同）；噪声仍按 20 个温度的最大信号定标。
    #    隔几个取一个时从第一个温度取起，所以序列的上端变低（5 个温度时到 8.44 K，展宽段里有一部分 Tc 比它高）。
    #    两条不用训练的基线另外按其他起点各算一遍，给出结果随起点变化的范围；U-Net 只训练了从第一个温度取起的。
    span = lambda sub: f"{bench.temps[sub][0]:.2f}–{bench.temps[sub][-1]:.2f} K"
    for name, step in (("10_temperatures", 2), ("5_temperatures", 4)):
        sub = np.arange(0, len(bench.temps), step)
        model_sub, _, _ = train_unet(DATA / f"unet_{name}.pt", sub=sub)
        chosen_sub = tune(bench, val, model_sub, sub)
        res_sub = test_with(bench, test, chosen_sub, model_sub, sub, main=tallies, label=f"{name}（{span(sub)}），")
        others = {}
        for off in range(1, 2 if QUICK else step):
            sub_o = np.arange(off, len(bench.temps), step)
            res_o = test_with(bench, test, tune(bench, val, None, sub_o, methods=("paper", "deconv")), None, sub_o,
                              methods=("paper", "deconv"), label=f"{name}（{span(sub_o)}），")
            others[span(sub_o)] = {snr: {m: {k: res_o[snr][m][k] for k in keys[:4]} for m in ("paper", "deconv")} for snr in res_o}
        case(name, f"只用 {len(sub)} 个温度（{span(sub)}，间隔 {(bench.temps[1] - bench.temps[0]) * step:.2f} K）；各方法重新选参数，U-Net 重新训练",
             test, res_sub, temperatures_K=[float(t) for t in bench.temps[sub]], chosen=chosen_sub, other_offsets=others)

    # 2. 模型失配。测试数据与主测试集的前 n_extra 个样本同种子（随机数相同，只差被改动的那一项），所以可以配对比较。
    L0 = healing_length(film) * 1e6
    for L in (0.5e-6, 1.5e-6):                                # 热化长度比 0.86 μm 短或长
        tag, um = f"{L * 1e6:g}um", f"{L * 1e6:g} μm"
        film_l = dataclasses.replace(film, h_sub=film.kappa * film.thickness / L**2)
        bench_l = Bench(film=film_l)                          # 反卷积按热化长度 L 做
        val_l = generate(f"{pre}val_healing_{tag}", 350_000 + np.arange(n_val), film=film_l)
        test_l = generate(f"{pre}paired_healing_{tag}", SEED0["test"] + np.arange(n_extra), film=film_l)
        chosen_l = tune(bench_l, val_l, None, methods=("deconv",))    # 认为热化长度是 L 的人，会在按 L 生成的合成数据上选截止长度
        picked = {snr: {"cutoff_nm": r4(1e9 * c["deconv"]["param"]), "lambda": c["deconv"]["lambda"], "detector": c["deconv"]["detector"]}
                  for snr, c in chosen_l.items()}
        mismatch(f"true_healing_length_{tag}", f"数据的热化长度是 {um}，方法仍按 {L0:.2f} μm（参数和 U-Net 沿用主结果的）", test_l)
        case(f"true_healing_length_{tag}_deconvolution_knows_it",
             f"数据的热化长度是 {um}，反卷积也按 {um}；截止长度在同样设定的验证数据上重新选", test_l,
             test_with(bench_l, test_l, chosen_l, None, methods=("deconv",), main=tallies, label=f"真实热化长度 {tag}（反卷积也按 {tag}），"),
             chosen=picked)
        case(f"deconvolution_assumes_{tag}",
             f"数据的热化长度是 {L0:.2f} μm（主测试集的前 {n_extra} 个样本），反卷积按 {um}；截止长度在按 {um} 生成的验证数据上选",
             head(test, n_extra), test_with(bench_l, head(test, n_extra), chosen_l, None, methods=("deconv",), main=tallies,
                                            label=f"反卷积按热化长度 {tag}，"), chosen=picked)
    test_w = generate(f"{pre}paired_width_0.04K", SEED0["test"] + np.arange(n_extra), film=dataclasses.replace(film, transition_width=0.04))
    mismatch("transition_width_0.04K", "数据的局部转变宽度是 0.04 K，方法仍按 0.02 K（参数和 U-Net 沿用主结果的）", test_w, truth_width=0.04)
    for name, what, opts in (                                  # 桥区边界的形状和位置与训练数据不同
            ("bridge_boundary_25nm", "桥区与展宽段之间的 Tc 过渡宽 25 nm（主结果和训练数据是 100 nm）", {"offset_smooth": 25e-9}),
            ("bridge_boundary_moved_150nm", "Tc 偏低的区域向两侧各多伸出 150 nm", {"offset_half_length": bench.cfg.bridge_length / 2 + 150e-9})):
        test_b = generate(f"{pre}paired_{name}", SEED0["test"] + np.arange(n_extra), tc_options=opts)
        mismatch(name, what + "；参数和 U-Net 沿用主结果的", test_b)
    for lf in (0.0, 1.0):                                      # 3. 逐行偏移的大小与训练和选参数时不同
        case(f"line_noise_fraction_{lf:g}", f"逐行偏移的标准差是白噪声的 {lf:g} 倍（主结果、选参数和训练都是 {LINE:g} 倍）；参数和 U-Net 沿用主结果的",
             test, test_with(bench, test, chosen, model, main=tallies, line=lf, label=f"逐行偏移 {lf:g} 倍，"))
    extra["cases"] = cases                                     # U-Net 的训练随机性（另外两个种子）由 stage_seeds 补进结果文件
    extra["main_on_paired_samples"] = {
        "what": f"主结果只在前 {n_extra} 个测试样本上的背景误差 (mK)；模型失配的消融是与它配对比较的",
        "n_samples": n_extra,
        "errors": {snr: {m: {k: r4(1e3 * tallies[(snr, m)].head(n_extra).rmse(k + "_background")) for k in ("roi", "bridge_core", "bridge_ends", "taper")}
                         for m in METHODS if (snr, m) in tallies} for snr in results}}

    pick = fig_examples(bench, maps, truth)
    fig_metrics(results, mtf, ablation, limit, cases)
    g = bench.geom
    out = {
        "note": "全部是合成数据（WP1 正向模型生成），没有用到任何实测数据；随机分布的范围都是 ASSUMED。"
                "以 _sd 结尾的量是对测试样本做自助法重抽样得到的标准差，不含 U-Net 训练随机性",
        "device": {"pixel_nm": g.h * 1e9, "image_shape": list(g.mask.shape), "film_pixels": int(g.n),
                   "healing_length_um": r4(healing_length(film) * 1e6), "sheet_resistance_ohm": r4(film.rho_n / film.thickness),
                   "transition_width_K": film.transition_width, "bias_current_uA": bench.cfg.bias_current * 1e6,
                   "loop_gain": gains},
        "temperatures_K": [float(t) for t in bench.temps],
        "dataset": {k: int(v) for k, v in INV["dataset"].items()},
        "evaluation": {"roi_half_x_um": float(INV["roi_half_x"]) * 1e6, "pixels": {k: int(v.sum()) for k, v in bench.reg.items()},
                       "defect_match_tolerance_nm": TOL * 1e9, "second_tolerance_nm": TOL2 * 1e9,
                       "transition_drop": "D：缺陷把它所在截面（那一列薄膜单元并联）的转变压低的量，D = −w·ln[(1/N)·Σ exp(−δ_y/w)]",
                       "strong_defect_threshold_K": D_SPAN, "transition_drop_bins_K": [float(b) if np.isfinite(b) else None for b in D_BINS],
                       "snr_definition": "该样本 20 个温度的无噪声图叠里的最大信号 / 白噪声标准差；另加逐行偏移",
                       "line_noise_fraction": LINE},
        "unet": {**meta, "parameters": int(sum(p.numel() for p in model.parameters())), "history": history,
                 "history_note": "val_tc_rmse_all_film_K 是全部薄膜像素上的误差（含缺陷和评估窗口之外的展宽段），不是报告里的背景误差"},
        "chosen_parameters": chosen, "results": results,
        "deconvolution_noise_free_limit": limit,
        "modulation_transfer": mtf,
        "modulation_transfer_note": "带调制与不带调制的器件加同一份噪声（随机数和绝对大小都相同，按不带调制的器件的最大信号定标）；"
                                    "还原比例是两者 Tc 估计之差对调制图样回归的斜率（都先减去平均），只用窄桥内部",
        "paper_method_smear_beyond_bridge_end_um": {
            "what": "逐点找峰的图上，桥区偏低的 Tc 伸进展宽段的长度（信噪比 30，测试集，沿轴线越过两个水平中点的位置）",
            "n_ends": int(len(smear)), "median": r4(float(np.median(smear)) * 1e6) if len(smear) else None,
            "quartiles": [r4(float(q) * 1e6) for q in np.percentile(smear, [25, 75])] if len(smear) else None,
            "paper_fig2b_digitized": r4(FIG2B_ZONE_HALF_UM - bench.cfg.bridge_length / 2 * 1e6)},
        "defect_contrast_in_raw_maps": defect_contrast(bench, test),
        "ablation": ablation, "ablation_settings": extra, "example_samples": pick,
    }
    (OUT_REP / "m6_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))


def stage_seeds():
    """U-Net 的训练随机性：另外训练两个随机种子的网络（其余完全相同），各自在验证集上选阈值、在测试集上评估，
    把三个种子的结果写进 m6_results.json 的 ablation_settings.unet_seeds。要先运行 eval；eval 重跑以后这一步也要重跑
    （网络已经训练好的话只要几分钟）。训练要一个多小时，所以写之前重新读一遍结果文件，不覆盖这期间别的改动。"""
    path = OUT_REP / "m6_results.json"
    bench = Bench()
    val, test = load_split("val"), load_split("test")
    seeds = {}
    for seed in (1, 2):
        model_s, _, _ = train_unet(DATA / f"unet_seed{seed}.pt", seed=seed)
        seeds[str(seed)] = test_with(bench, test, tune(bench, val, model_s, methods=("unet",)), model_s, methods=("unet",), label=f"种子 {seed}，")
    out = json.loads(path.read_text())
    seeds = {"0": out["results"], **seeds}
    out["ablation_settings"]["unet_seeds"] = {snr: {k: [seeds[s][snr]["unet"][k] for s in seeds] for k in SEED_KEYS} for snr in out["results"]}
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False))


# ---------------------------------------------------------------- 报告用的表格
REGIONS = (("roi", "评估窗口"), ("bridge_core", "窄桥内部"), ("bridge_ends", "窄桥两端"), ("taper", "展宽段"))
LABELS = {"paper": "逐点找峰（论文做法）", "deconv": "模型反卷积", "unet": "U-Net"}


def stage_tables():
    """把 m6_results.json 里的数字排成报告用的 Markdown 表格。报告里的表格都由它生成，不手抄。"""
    out = json.loads((OUT_REP / "m6_results.json").read_text())
    res, abl = out["results"], out["ablation"]
    pm = lambda v, sd: "—" if v is None else f"{v:.3g}" if sd is None else f"{v:.3g} ± {sd:.2g}"
    f2 = lambda v: "—" if v is None else f"{v:.2f}"
    rmse = lambda r, region, sd=True: pm(r.get(f"tc_rmse_{region}_background_mK"), r.get(f"tc_rmse_{region}_background_sd_mK") if sd else None)
    snrs = list(res)

    print("### 表 1 背景 Tc 的方均根误差 (mK)，± 是对测试样本做自助法的标准差\n")
    print("| 信噪比 | 方法 | " + " | ".join(name for _, name in REGIONS) + " |\n|---|---|" + "---|" * len(REGIONS))
    for snr in snrs:
        for m in METHODS:
            print(f"| {snr} | {LABELS[m]} | " + " | ".join(rmse(res[snr][m], k) for k, _ in REGIONS) + " |")
    print("| — | 参照：只知道区域平均 | " + " | ".join(rmse(res[snrs[0]]["region_mean_reference"], k, False) for k, _ in REGIONS) + " |")
    print("| 无噪声 | 反卷积，截止长度 5 nm（前 100 个样本） | " + " | ".join(pm(out["deconvolution_noise_free_limit"].get(f"tc_rmse_{k}_background_mK"), None)
                                                     for k, _ in REGIONS) + " |")

    print("\n### 表 2 U-Net 减反卷积的误差之差 (mK)，配对自助法\n")
    print("| 信噪比 | " + " | ".join(name for _, name in REGIONS) + " |\n|---|" + "---|" * len(REGIONS))
    for snr in snrs:
        print(f"| {snr} | " + " | ".join(pm(*res[snr]["unet_minus_deconvolution_mK"][k]) for k, _ in REGIONS) + " |")

    print("\n### 表 3 U-Net 三个训练种子（0、1、2）\n")
    if "unet_seeds" in out["ablation_settings"]:
        print("| 信噪比 | 评估窗口 | 窄桥内部 | 窄桥两端 | 展宽段 | 精确率 | 召回率 |\n|---|---|---|---|---|---|---|")
        for snr in snrs:
            s3 = out["ablation_settings"]["unet_seeds"][snr]
            print(f"| {snr} | " + " | ".join(" / ".join(f"{v:.3g}" for v in s3[k]) for k in s3) + " |")
    else:
        print("（还没有运行 python scripts/run_m6.py seeds）")

    print("\n### 表 4 缺陷检出（配对距离 150 nm；括号里是 100 nm）\n")
    print("| 信噪比 | 方法 | 检出数 | 精确率 | 召回率 | 偶然水平（精确率 / 召回率） | 召回率：窄桥里 D ≥ 0.07 K 的 | 窄桥里 D < 0.07 K 的 | 展宽段里的 |\n|---|---|---|---|---|---|---|---|---|")
    for snr in snrs:
        for m in METHODS:
            r = res[snr][m]
            kinds = " | ".join(pm(r["recall_by_kind"].get(k), r["recall_by_kind_sd"].get(k)) + f"（{r['true_by_kind'][k]} 个）"
                               for k in ("bridge_strong", "bridge_weak", "taper"))
            print(f"| {snr} | {LABELS[m]} | {r['defects_found']} | {pm(r['precision'], r['precision_sd'])}（{f2(r['precision_100nm'])}） | "
                  f"{pm(r['recall'], r['recall_sd'])}（{f2(r['recall_100nm'])}） | {f2(r['chance_precision'])} / {f2(r['chance_recall'])} | {kinds} |")

    edges = out["evaluation"]["transition_drop_bins_K"]
    names = [f"{1e3 * a:.0f}–{1e3 * b:.0f}" if b is not None else f"> {1e3 * a:.0f}" for a, b in zip(edges[:-1], edges[1:])]
    print("\n### 表 5 窄桥缺陷的召回率，按 D（缺陷把所在截面的转变压低的量，mK）分组\n")
    n_true = res[snrs[0]]["deconv"]["true_by_transition_drop"]
    print("| 信噪比 | 方法 | " + " | ".join(f"{e}（{n_true.get('bin%d' % b, 0)} 个）" for b, e in enumerate(names)) + " |\n|---|---|" + "---|" * len(names))
    for snr in snrs:
        for m in METHODS:
            rec = res[snr][m]["recall_by_transition_drop"]
            print(f"| {snr} | {LABELS[m]} | " + " | ".join(f2(rec.get("bin%d" % b)) for b in range(len(names))) + " |")

    print("\n### 表 6 调制还原比例（相位平均，括号里是四个相位的范围）和有效分辨率（还原一半时的半周期，nm）\n")
    print("| 信噪比 | 方法 | 调制幅度 | 周期 0.3 μm | 0.4 μm | 0.6 μm | 0.8 μm | 有效分辨率 |\n|---|---|---|---|---|---|---|---|")
    for snr in snrs:
        for m in METHODS:
            for amp, c in out["modulation_transfer"][snr][m].items():
                cells = [f"{c['mtf'][i]:.2f}（{c['mtf_min_over_phases'][i]:.2f}–{c['mtf_max_over_phases'][i]:.2f}）"
                         for i, per in enumerate(c["periods_um"]) if per in (0.3, 0.4, 0.6, 0.8)]
                half = c["resolution_half_period_nm"]
                text = "达不到一半" if half is None else ("≤ " if c["resolution_is_upper_bound"] else "") + f"{half:.0f}" + (
                    "" if c["stays_above_half"] else "（之后又掉到一半以下）")
                print(f"| {snr} | {LABELS[m]} | {amp} | " + " | ".join(cells) + f" | {text} |")

    cases = out["ablation_settings"]["cases"]
    print("\n### 表 7 消融的各个情形\n")
    print("| 情形 | 改了什么 | 样本数（种子） |\n|---|---|---|")
    for name, c in cases.items():
        print(f"| {name} | {c['what']} | {c['n_samples']}（{c['seeds'][0]}–{c['seeds'][1]}） |")

    print("\n### 表 8 消融：背景 Tc 的方均根误差 (mK)，评估窗口 ± 自助法标准差 / 窄桥内部 / 窄桥两端 / 展宽段；缺陷的精确率 / 召回率\n")
    print("| 情形 | 信噪比 | " + " | ".join(LABELS[m] for m in METHODS) + " | 参照（评估窗口） |\n|---|---|---|---|---|---|")
    cell = lambda r: "—" if r is None else rmse(r, "roi") + " / " + " / ".join(rmse(r, k, False) for k, _ in REGIONS[1:]) \
        + f"；{f2(r.get('precision'))} / {f2(r.get('recall'))}"
    for name, case in [("主结果", res)] + list(abl.items()):
        for snr in snrs:
            print(f"| {name} | {snr} | " + " | ".join(cell(case[snr].get(m)) for m in METHODS)
                  + f" | {rmse(case[snr]['region_mean_reference'], 'roi', False)} |")
        if name == "主结果" and "main_on_paired_samples" in out["ablation_settings"]:
            mp = out["ablation_settings"]["main_on_paired_samples"]
            for snr in snrs:
                print(f"| 主结果（只算前 {mp['n_samples']} 个样本，模型失配的消融与它配对） | {snr} | "
                      + " | ".join(" / ".join(f"{mp['errors'][snr][m][k]:.3g}" for k, _ in REGIONS) for m in METHODS) + " | — |")

    print("\n### 表 9 消融减主结果的误差之差 (mK)，同一批样本上配对比较，± 是配对自助法的标准差：评估窗口 / 窄桥内部 / 窄桥两端 / 展宽段\n")
    print("| 情形 | 信噪比 | " + " | ".join(LABELS[m] for m in METHODS) + " |\n|---|---|---|---|---|")
    diff = lambda r: "—" if r is None or "difference_from_main_mK" not in r else " / ".join(pm(*r["difference_from_main_mK"][k]) for k, _ in REGIONS)
    for name, case in abl.items():
        for snr in snrs:
            print(f"| {name} | {snr} | " + " | ".join(diff(case[snr].get(m)) for m in METHODS) + " |")

    print("\n### 表 10 温度点更少时两条不用训练的基线：换一个起点，评估窗口内背景 Tc 的方均根误差 (mK)\n")
    print("| 情形 | 保留的温度范围 | 信噪比 | 逐点找峰 | 模型反卷积 |\n|---|---|---|---|---|")
    for name in ("10_temperatures", "5_temperatures"):
        t = cases[name]["temperatures_K"]
        for snr in snrs:
            print(f"| {name} | {t[0]:.2f}–{t[-1]:.2f} K（表 8 用的） | {snr} | {rmse(abl[name][snr]['paper'], 'roi', False)} | {rmse(abl[name][snr]['deconv'], 'roi', False)} |")
        for rng, r in cases[name]["other_offsets"].items():
            for snr in snrs:
                print(f"| {name} | {rng} | {snr} | {rmse(r[snr]['paper'], 'roi', False)} | {rmse(r[snr]['deconv'], 'roi', False)} |")

    print("\n### 表 11 在验证集上选出的参数\n")
    print("| 信噪比 | 论文做法：平滑宽度（像素）；检测器 | 反卷积：截止长度 (nm)，λ；检测器 | U-Net：概率阈值 | 反卷积的验证误差 (mK) 随截止长度 (nm) |\n|---|---|---|---|---|")
    for snr, c in out["chosen_parameters"].items():
        curve = "，".join(f"{row[0]:.0f}: {row[1]:.3g}" for row in c["deconv"]["validation_error_vs_cutoff_mK"])
        print(f"| {snr} | {c['paper']['param']:g}；{c['paper']['detector']} | {1e9 * c['deconv']['param']:.0f}，{c['deconv']['lambda']:.2g}；{c['deconv']['detector']} | "
              f"{c['unet']['detector']} | {curve} |")
    print("\n其他情形选出的截止长度 (nm)（信噪比 " + "、".join(snrs) + "）：")
    for name in ("10_temperatures", "5_temperatures"):
        ch = cases[name]["chosen"]
        print(f"- {name}：" + "、".join(f"{1e9 * ch[snr]['deconv']['param']:.0f}" for snr in ch) + "；论文做法的平滑宽度 "
              + "、".join(f"{ch[snr]['paper']['param']:g}" for snr in ch) + " 像素")
    for name in ("deconvolution_assumes_0.5um", "deconvolution_assumes_1.5um"):
        ch = cases[name]["chosen"]
        print(f"- {name}：" + "、".join(f"{ch[snr]['cutoff_nm']:.0f}（λ = {ch[snr]['lambda']:.2g}）" for snr in ch))
    sm, lg = out["paper_method_smear_beyond_bridge_end_um"], out["device"]["loop_gain"]
    print(f"\n逐点找峰的图上桥区伸进展宽段的长度：中位数 {sm['median']} μm（四分位 {sm['quartiles']}，{sm['n_ends']} 个桥端）；论文 Fig. 2(b) 数字化值 {sm['paper_fig2b_digitized']} μm")
    print(f"回路增益（各浴温里的最大值，{lg['samples']} 个样本）：{lg['max_over_temperatures']}")
    if "defect_contrast_in_raw_maps" in out:
        dc = out["defect_contrast_in_raw_maps"]
        print(f"强缺陷处的信号 / 桥上别处的信号（别处信号最大的温度上）：中位数 {dc['median']}（四分位 {dc['quartiles']}，{dc['n_samples']} 个样本，"
              f"{100 * dc['fraction_below_1']:.0f}% 小于 1）")


if __name__ == "__main__":
    t0 = time.time()
    if STAGE in ("data", "all"):
        stage_data()
    if STAGE in ("train", "all"):
        stage_train()
    if STAGE in ("eval", "all"):
        stage_eval()
    if STAGE in ("seeds", "all"):
        stage_seeds()
    if STAGE == "tables":
        stage_tables()
    if STAGE != "tables":
        print(f"完成（{STAGE}），用时 {time.time() - t0:.0f} s")

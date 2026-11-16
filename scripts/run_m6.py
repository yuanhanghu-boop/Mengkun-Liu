#!/usr/bin/env python
"""M6 入口：WP4 的合成数据、三条基线（逐点找峰、模型反卷积、U-Net）和评估。

用法：
  python scripts/run_m6.py data     生成合成数据，写到 data/wp4/（不入库；4 核约 30 分钟）
  python scripts/run_m6.py train    训练 U-Net，权重写到 models/（CPU）
  python scripts/run_m6.py eval     评估三条基线，写 reports/m6_results.json 和 figures/m6_*.png
  python scripts/run_m6.py all      依次做以上三步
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
SIGMAS = (0.0, 1.0, 2.0, 3.0)               # 论文做法的平滑宽度（像素）候选
LAMBDAS = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)   # 反卷积的正则化参数候选
MTF_PERIODS = (0.15e-6, 0.2e-6, 0.3e-6, 0.4e-6, 0.6e-6, 0.8e-6, 1.2e-6)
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


def _one(job):
    seed, cfg, film = job
    return synth.make_sample(seed, cfg, film)


def generate(name, seeds, cfg=None, film=None, workers=4):
    """生成一组样本并存成 data/wp4/<name>.npz；已有同名文件且种子相同就直接读。"""
    cfg, film = cfg or synth_config(), film or wp4_film()
    path = DATA / f"{name}.npz"
    if path.exists():
        d = np.load(path, allow_pickle=False)
        if np.array_equal(d["seeds"], seeds):
            return {k: d[k] for k in d.files}
    DATA.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(workers) as pool:
        samples = pool.map(_one, [(int(s), cfg, film) for s in seeds], chunksize=4)
    out = {"seeds": np.asarray(seeds), "temperatures": np.asarray(cfg.temperatures),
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
    """一个器件轮廓上的评估环境：几何、评估区域、反卷积算符。"""

    def __init__(self, cfg=None, film=None, healing=None):
        self.cfg, self.film = cfg or synth_config(), film or wp4_film()
        self.geom = self.cfg.geometry()
        self.mask = self.geom.mask
        self.temps = np.asarray(self.cfg.temperatures)
        self.reg = mt.regions({"roi_half_x": float(INV["roi_half_x"]), "bridge_length": self.cfg.bridge_length}, self.geom)
        self.dec = bl.ThermalDeconvolver(self.geom, healing or healing_length(self.film), self.cfg.tip_radius)
        self.xc, self.yc, self.h = self.geom.x.mean(), self.geom.y.mean(), self.geom.h
        self.in_bridge = self.mask & (np.abs(self.geom.x - self.xc)[None, :] < self.cfg.bridge_length / 2)   # 窄桥的全部像素

    def truth(self, d, i):
        """第 i 个样本的真值：Tc 图、缺陷（像素坐标和类别）、缺陷影响区（2.5σ 以内，算背景误差时排除）。"""
        defects = json.loads(str(d["defects"]))[i]
        jj, ii = np.mgrid[:self.geom.ny, :self.geom.nx]
        zone, items = np.zeros(self.mask.shape, bool), []
        for x, y, depth, sig in defects:
            row, col = (y + self.yc) / self.h - 0.5, (x + self.xc) / self.h - 0.5
            zone |= (jj - row) ** 2 + (ii - col) ** 2 < (2.5 * sig / self.h) ** 2
            if abs(x) < float(INV["roi_half_x"]):
                kind = "taper" if abs(x) >= self.cfg.bridge_length / 2 else \
                    "bridge_spanning" if 2.355 * sig >= self.cfg.bridge_width else "bridge_partial"
                items.append((row, col, kind))
        return {"tc": d["tc"][i].astype(float), "zone": zone, "label": d["defect_mask"][i], "defects": items}

    def in_roi(self, found):
        return [f for f in found if abs((f[1] + 0.5) * self.h - self.xc) < float(INV["roi_half_x"])]


def noisy(stack, snr, seed):
    return synth.add_noise(stack, snr, np.random.default_rng(seed), LINE)[0]


class Tally:
    """把逐样本的误差和缺陷配对结果累加起来。"""

    def __init__(self):
        self.sq, self.sm, self.n = {}, {}, {}
        self.match = self.found = 0
        self.true, self.hit = {}, {}

    def add_tc(self, est, t, bench):
        for name, sel in bench.reg.items():
            for tag, pix in (("", sel), ("_background", sel & ~t["zone"]), ("_defect", sel & t["label"])):
                d = (est - t["tc"])[pix]
                k = name + tag
                self.sq[k] = self.sq.get(k, 0.0) + float(d @ d)
                self.sm[k] = self.sm.get(k, 0.0) + float(d.sum())
                self.n[k] = self.n.get(k, 0) + d.size

    def add_defects(self, found, t, bench):
        found = bench.in_roi(found)
        n, nf, _, hit = mt.match_defects(found, [(r, c) for r, c, _ in t["defects"]], TOL / bench.h)
        self.match, self.found = self.match + n, self.found + nf
        for (_, _, kind), ok in zip(t["defects"], hit):
            self.true[kind] = self.true.get(kind, 0) + 1
            self.hit[kind] = self.hit.get(kind, 0) + int(ok)

    def f1(self):
        return mt.precision_recall(self.match, self.found, sum(self.true.values()))[2] or 0.0

    def summary(self):
        out = {f"tc_rmse_{k}_mK": r4(1e3 * np.sqrt(self.sq[k] / self.n[k])) for k in self.sq if self.n[k]}
        out.update({f"tc_bias_{k}_mK": r4(1e3 * self.sm[k] / self.n[k]) for k in ("roi_background", "bridge_background", "taper_background")
                    if self.n.get(k)})
        p, r, f1 = mt.precision_recall(self.match, self.found, sum(self.true.values()))
        out.update({"defects_found": self.found, "defects_true": sum(self.true.values()), "defects_matched": self.match,
                    "precision": r4(p), "recall": r4(r), "f1": r4(f1),
                    "recall_by_kind": {k: r4(self.hit[k] / self.true[k]) for k in sorted(self.true)},
                    "true_by_kind": dict(sorted(self.true.items()))})
        return out


def estimates(bench, d, snr, method, param, seed0, model=None, sub=None):
    """对数据集 d 的每个样本加噪声并给出 Tc 估计和缺陷得分图。method: paper / deconv / unet。

    sub 是温度的下标（做"温度点更少"的消融时用）。返回 (Tc 估计 (N, ny, nx)，已填补；得分或概率图)。
    """
    from boson.inverse import unet
    temps = bench.temps if sub is None else bench.temps[sub]
    stacks = d["stack"] if sub is None else d["stack"][:, sub]
    noisy_all = np.stack([noisy(s, snr, seed0 + i) for i, s in enumerate(stacks)])
    if method == "unet":
        tc, prob = unet.predict(model, noisy_all, bench.mask)
        return np.where(bench.mask, tc, np.nan), prob
    est = []
    for st in noisy_all:
        if method == "paper":
            e = bl.paper_method(st, temps, bench.mask, param)
        elif np.ndim(param) == 0:
            e = bl.deconvolution_method(st, temps, bench.dec, param)
        else:                                        # (窄桥的 λ, 展宽段的 λ)：两次反卷积，按区域拼起来
            lam_b, lam_t = param
            e = bl.deconvolution_method(st, temps, bench.dec, lam_t)
            if lam_b != lam_t:
                e = np.where(bench.in_bridge, bl.deconvolution_method(st, temps, bench.dec, lam_b), e)
        est.append(bl.fill_missing(e, bench.mask))
    return np.stack(est), None


def tune(bench, val, model, sub=None, methods=("paper", "deconv", "unet")):
    """在验证集上选各方法的参数（每个信噪比分别选）。返回 {信噪比: {方法: 参数}}。

    先选平滑宽度（论文做法）或正则化参数（反卷积）：背景 Tc 的方均根误差最小；
    再选缺陷检出的窗口和阈值：F1 最大。U-Net 只选缺陷概率的阈值。
    反卷积的正则化参数窄桥和展宽段各选一个：窄桥里信号强，可以少压一些；展宽段信号弱，要多压。
    """
    truth = [bench.truth(val, i) for i in range(len(val["tc"]))]
    chosen = {}
    for snr in SNRS:
        chosen[f"{snr:g}"] = {}
        for method, grid in (("paper", SIGMAS), ("deconv", LAMBDAS), ("unet", (None,))):
            if method not in methods or (method == "unet" and model is None):
                continue
            trials = []
            for param in grid:
                est, prob = estimates(bench, val, snr, method, param, 7_000_000, model, sub)
                tally = Tally()
                for e, t in zip(est, truth):
                    tally.add_tc(e, t, bench)
                trials.append(({k: tally.sq[k + "_background"] / tally.n[k + "_background"] for k in ("roi", "bridge", "taper")}, param, est, prob))
            if method == "deconv":
                lam_b = min(trials, key=lambda tr: tr[0]["bridge"])
                lam_t = min(trials, key=lambda tr: tr[0]["taper"])
                param, prob = (lam_b[1], lam_t[1]), None
                est = np.where(bench.in_bridge, lam_b[2], lam_t[2])
            else:
                _, param, est, prob = min(trials, key=lambda tr: tr[0]["roi"])
            if method == "unet":
                options, score = [(None, th) for th in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)], {None: prob}
            else:
                options = [(win, th) for win in (15, 25) for th in (0.02, 0.03, 0.04, 0.06, 0.08, 0.1, 0.13, 0.16, 0.2)]
                score = {win: np.stack([bl.defect_score(e, bench.mask, win) for e in est]) for win in (15, 25)}
            best_det = None
            for win, th in options:
                tally = Tally()
                for sc, t in zip(score[win], truth):
                    tally.add_defects(bl.detect(sc, th), t, bench)
                if best_det is None or tally.f1() > best_det[0]:
                    best_det = (tally.f1(), win, th)
            chosen[f"{snr:g}"][method] = {"param": list(param) if method == "deconv" else param,
                                          "defect_window_px": best_det[1], "defect_threshold": best_det[2]}
    return chosen


def test_with(bench, test, chosen, model, sub=None, label="", methods=("paper", "deconv", "unet"), keep=False):
    """用选定的参数在测试集上评估。返回 {信噪比: {方法: 指标}}；keep 为真时另返回各方法的估计图和检出结果。"""
    truth = [bench.truth(test, i) for i in range(len(test["tc"]))]
    results, maps = {}, {}
    for snr in SNRS:
        key = f"{snr:g}"
        results[key] = {}
        for method in methods:
            if method not in chosen[key] or (method == "unet" and model is None):
                continue
            c = chosen[key][method]
            est, prob = estimates(bench, test, snr, method, c["param"], 8_000_000, model, sub)
            tally, found = Tally(), []
            for k, (e, t) in enumerate(zip(est, truth)):
                sc = prob[k] if method == "unet" else bl.defect_score(e, bench.mask, c["defect_window_px"])
                found.append(bl.detect(sc, c["defect_threshold"]))
                tally.add_tc(e, t, bench)
                tally.add_defects(found[-1], t, bench)
            results[key][method] = tally.summary()
            if keep:
                maps[(snr, method)] = (est, found)
        tally = Tally()                              # 参照：只知道窄桥和展宽段各自的平均 Tc（平均不含缺陷影响区）
        for t in truth:
            flat = t["tc"].copy()
            for name in ("bridge", "taper"):
                clean = bench.reg[name] & ~t["zone"]
                flat[bench.reg[name]] = t["tc"][clean if clean.any() else bench.reg[name]].mean()
            tally.add_tc(flat, t, bench)
        results[key]["region_mean_reference"] = {k: v for k, v in tally.summary().items() if k.startswith("tc_rmse")}
        r = results[key]
        print(f"  {label}信噪比 {snr:g}：" + "；".join(
            f"{m} 背景 {r[m]['tc_rmse_roi_background_mK']} mK（桥 {r[m]['tc_rmse_bridge_background_mK']}，展宽段 {r[m]['tc_rmse_taper_background_mK']}），"
            f"P/R {r[m]['precision']}/{r[m]['recall']}" for m in methods if m in r)
              + f"；参照 {r['region_mean_reference']['tc_rmse_roi_background_mK']} mK")
    return (results, maps, truth) if keep else results


# ---------------------------------------------------------------- U-Net
def load_split(name):
    d = generate(name, SEED0[name] + np.arange(int(INV["dataset"][name])))
    return head(d, 12) if QUICK else d


def head(d, n):
    """数据集的前 n 个样本（--quick 用）。"""
    out = {k: (v[:n] if k in ("seeds", "stack", "tc", "defect_mask") else v) for k, v in d.items()}
    out["defects"] = np.array(json.dumps(json.loads(str(d["defects"]))[:n]))
    return out


def train_unet(path, sub=None, epochs=None):
    """训练并保存 U-Net；已有权重文件且设定相同就直接读。sub 是温度的下标（消融用）。"""
    import torch

    from boson.inverse import unet
    u = INV["unet"]
    epochs = 2 if QUICK else int(epochs or u["epochs"])
    path = DATA / "quick" / Path(path).name if QUICK else path
    bench = Bench()
    temps = bench.temps if sub is None else bench.temps[sub]
    meta = {"temperatures": [float(t) for t in temps], "base_channels": int(u["base_channels"]), "epochs": epochs,
            "batch_size": int(u["batch_size"]), "learning_rate": float(u["learning_rate"]), "seed": int(u["seed"]),
            "n_train": 12 if QUICK else int(INV["dataset"]["train"]), "snr_train": [float(v) for v in INV["noise"]["snr_train"]]}
    if Path(path).exists():
        saved = torch.load(path, weights_only=False)
        if saved["meta"] == meta:
            model = unet.UNet(len(temps) + 1, meta["base_channels"])
            model.load_state_dict(saved["state"])
            return model, saved["history"], meta
    torch.set_num_threads(4)
    train, val = load_split("train"), load_split("val")
    pick = lambda d: {"stack": d["stack"] if sub is None else d["stack"][:, sub], "tc": d["tc"], "defect_mask": d["defect_mask"]}
    t0 = time.time()
    model, history = unet.train(pick(train), pick(val), bench.mask, meta["snr_train"], LINE, meta["base_channels"], epochs,
                                meta["batch_size"], meta["learning_rate"], meta["seed"])
    print(f"  训练 {len(temps)} 个温度的 U-Net：{time.time() - t0:.0f} s")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "meta": meta, "history": history}, path)
    return model, history, meta


def stage_train():
    train_unet(MODELS / "wp4_unet.pt")


# ---------------------------------------------------------------- 有效分辨率
def mtf_data(bench, amplitude=0.05):
    """沿桥的正弦 Tc 调制（幅度 amplitude，周期 MTF_PERIODS，两个相位）的无噪声图。返回 (tc 图, 图叠)。"""
    cfg, g = bench.cfg, bench.geom
    path = DATA / "mtf.npz"
    key = np.r_[MTF_PERIODS, amplitude]
    if path.exists():
        d = np.load(path)
        if np.array_equal(d["key"], key):
            return d["tc"], d["stack"]
    from scipy.ndimage import gaussian_filter
    X = np.broadcast_to(g.x - bench.xc, g.mask.shape)
    inside = gaussian_filter((np.abs(X) < cfg.bridge_length / 2).astype(float), 100e-9 / g.h)
    tcs = [8.35 + inside * (-0.20 + amplitude * np.sin(2 * np.pi * X / per + ph)) for per in MTF_PERIODS for ph in (0.0, np.pi / 2)]
    with Pool(4) as pool:
        stacks = pool.starmap(synth.forward_stack, [(cfg.geometry(tc), bench.film, cfg.temperatures, cfg.bias_current,
                                                      cfg.tip_radius, cfg.tip_power) for tc in tcs])
    tc, stack = np.array(tcs, np.float32), np.array(stacks, np.float32)
    np.savez(path, key=key, tc=tc, stack=stack)
    return tc, stack


def mtf_curves(bench, chosen, model, n_noise=4):
    """各方法在各信噪比下的调制传递函数和有效分辨率（调制还原一半时的半周期）。"""
    tc, stack = mtf_data(bench)
    n_noise = 1 if QUICK else n_noise
    d = {"stack": np.repeat(stack, n_noise, axis=0), "tc": np.repeat(tc, n_noise, axis=0)}
    X = np.abs(np.broadcast_to(bench.geom.x - bench.xc, bench.mask.shape))
    sel = bench.mask & (X < bench.cfg.bridge_length / 2 - 100e-9)            # 窄桥内，离两端 100 nm 以上
    out = {}
    for snr in SNRS:
        key = f"{snr:g}"
        out[key] = {}
        for method in ("paper", "deconv", "unet"):
            if method not in chosen[key] or (method == "unet" and model is None):
                continue
            est, _ = estimates(bench, d, snr, method, chosen[key][method]["param"], 9_000_000, model)
            slope = np.array([mt.modulation_transfer(np.nan_to_num(e, nan=np.nanmedian(e)), t.astype(float), sel)
                              for e, t in zip(est, d["tc"])]).reshape(len(MTF_PERIODS), -1)
            mtf = slope.mean(axis=1)
            res = mt.resolution_from_mtf(MTF_PERIODS, mtf)
            out[key][method] = {"mtf": [r4(v) for v in mtf], "resolution_half_period_nm": r4(res * 1e9) if res else None}
    return out


# ---------------------------------------------------------------- 图
NAMES = {"paper": "pixel-wise peak (paper)", "deconv": "model deconvolution", "unet": "U-Net"}
COLORS = {"paper": "C0", "deconv": "C1", "unet": "C2"}


def fig_examples(bench, maps, truth, snr=30.0):
    """测试集里的三个样本：真值和三种方法的 Tc 图，标出真实的和检出的缺陷。"""
    kinds = [set(k for _, _, k in t["defects"]) for t in truth]
    first = lambda cond: next((i for i, k in enumerate(kinds) if cond(k)), None)
    pick = [first(lambda k: "bridge_spanning" in k), first(lambda k: "bridge_partial" in k and "bridge_spanning" not in k),
            first(lambda k: k == {"taper"})]
    pick = [i for i in pick if i is not None] or [0]
    g = bench.geom
    ext = [1e6 * (g.x[0] - bench.xc - g.h / 2), 1e6 * (g.x[-1] - bench.xc + g.h / 2), 1e6 * (g.y[0] - bench.yc - g.h / 2), 1e6 * (g.y[-1] - bench.yc + g.h / 2)]
    um = lambda row, col: (1e6 * ((col + 0.5) * g.h - bench.xc), 1e6 * ((row + 0.5) * g.h - bench.yc))
    fig, axes = plt.subplots(len(pick), 4, figsize=(17, 2.6 * len(pick)), squeeze=False)
    for r, i in enumerate(pick):
        t = truth[i]
        lo, hi = np.percentile(t["tc"][bench.reg["roi"]], [1, 99])
        panels = [("true $T_c$", np.where(bench.mask, t["tc"], np.nan), [])] + \
                 [(NAMES[m], maps[(snr, m)][0][i], maps[(snr, m)][1][i]) for m in ("paper", "deconv", "unet")]
        for ax, (title, img, found) in zip(axes[r], panels):
            im = ax.imshow(img, origin="lower", extent=ext, cmap="viridis", vmin=lo, vmax=hi)
            for row, col, kind in t["defects"]:
                ax.plot(*um(row, col), "o", mfc="none", mec="w", ms=11, mew=1.2)
            for row, col in bench.in_roi(found):
                ax.plot(*um(row, col), "x", color="r", ms=7, mew=1.5)
            ax.set_xlim(-1e6 * float(INV["roi_half_x"]), 1e6 * float(INV["roi_half_x"]))
            ax.set_title(title + (f" (sample {i})" if title.startswith("true") else ""), fontsize=10)
            ax.set_ylabel("y (μm)")
            plt.colorbar(im, ax=ax, fraction=0.025, pad=0.01).set_label("K", fontsize=8)
        for ax in axes[r]:
            ax.set_xlabel("x (μm)")
    fig.suptitle(f"M6 · SYNTHETIC test data, SNR {snr:g}: local $T_c$ maps. White circles: true defects; red crosses: detected defects", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "m6_examples.png", dpi=110)
    plt.close(fig)
    return pick


def fig_metrics(results, mtf, ablation):
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
    snr = np.array(SNRS)
    get = lambda m, k: [results[f"{x:g}"][m][k] for x in SNRS]
    for ax, region, title in ((axes[0, 0], "bridge", "(a) $T_c$ error in the bridge (defect zones excluded)"),
                              (axes[0, 1], "taper", "(b) $T_c$ error in the tapers (defect zones excluded)")):
        for m in ("paper", "deconv", "unet"):
            ax.semilogx(snr, get(m, f"tc_rmse_{region}_background_mK"), "o-", color=COLORS[m], label=NAMES[m])
        ax.semilogx(snr, get("region_mean_reference", f"tc_rmse_{region}_background_mK"), "k:", label="reference: region mean only")
        ax.set(xlabel="signal-to-noise ratio", ylabel="rms error of $T_c$ (mK)", title=title, ylim=(0, None))
        ax.legend(fontsize=8)
    ax = axes[0, 2]
    for m in ("paper", "deconv", "unet"):
        ax.semilogx(snr, [v if v is not None else np.nan for v in get(m, "recall")], "o-", color=COLORS[m], label=NAMES[m] + ", recall")
        ax.semilogx(snr, [v if v is not None else np.nan for v in get(m, "precision")], "s--", color=COLORS[m], mfc="none", label=NAMES[m] + ", precision")
    ax.set(xlabel="signal-to-noise ratio", ylabel="fraction", title="(c) Defect detection (all defects in the evaluation window)", ylim=(0, 1.02))
    ax.legend(fontsize=7)
    ax = axes[1, 0]
    kinds = ("bridge_spanning", "bridge_partial", "taper")
    for k, m in enumerate(("paper", "deconv", "unet")):
        rec = results["30"][m]["recall_by_kind"]
        ax.bar(np.arange(3) + 0.27 * (k - 1), [rec.get(kind) or 0.0 for kind in kinds], 0.27, color=COLORS[m], label=NAMES[m])
    n_true = results["30"]["unet"]["true_by_kind"]
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels([f"in bridge,\nspans its width\n(n = {n_true.get(kinds[0], 0)})", f"in bridge,\nnarrower than it\n(n = {n_true.get(kinds[1], 0)})",
                        f"in the tapers\n(n = {n_true.get(kinds[2], 0)})"], fontsize=8)
    ax.set(ylabel="recall", title="(d) Recall by defect type, SNR 30", ylim=(0, 1.02))
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    per = np.array(MTF_PERIODS) * 1e6
    for m in ("paper", "deconv", "unet"):
        ax.semilogx(per, mtf["30"][m]["mtf"], "o-", color=COLORS[m], label=NAMES[m])
    ax.axhline(0.5, color="k", ls=":", lw=0.8)
    ax.set(xlabel="period of the $T_c$ modulation along the bridge (μm)", ylabel="recovered fraction of the modulation",
           title="(e) Modulation transfer, SNR 30 (0.05 K modulation)")
    ax.legend(fontsize=8)
    ax = axes[1, 2]
    cases = [("20 temperatures\n(main)", results["30"])] + [(label, ablation[key]["30"]) for label, key in (
        ("10\ntemperatures", "10_temperatures"), ("5\ntemperatures", "5_temperatures"),
        ("healing length\n0.5 μm, model\nassumes 0.86", "healing_length_0.5um_model_assumes_0.86um"),
        ("transition width\n0.04 K, model\nassumes 0.02", "transition_width_0.04K_model_assumes_0.02K"))]
    for k, m in enumerate(("paper", "deconv", "unet")):
        ax.bar(np.arange(len(cases)) + 0.27 * (k - 1), [c[m]["tc_rmse_roi_background_mK"] for _, c in cases], 0.27, color=COLORS[m], label=NAMES[m])
    ax.set_xticks(np.arange(len(cases)))
    ax.set_xticklabels([c[0] for c in cases], fontsize=8)
    ax.set(ylabel="rms error of $T_c$ (mK)", title="(f) Ablations, SNR 30: whole window, defect zones excluded")
    ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=0.3)
    fig.suptitle("M6 · Inversion baselines on SYNTHETIC data from the WP1 forward model (all distributions ASSUMED; no real data)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "m6_metrics.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- 评估
def stage_eval():
    import dataclasses
    bench = Bench()
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    val, test = load_split("val"), load_split("test")
    model, history, meta = train_unet(MODELS / "wp4_unet.pt")
    print("主结果（20 个温度）")
    chosen = tune(bench, val, model)
    results, maps, truth = test_with(bench, test, chosen, model, keep=True)
    mtf = mtf_curves(bench, chosen, model)
    print("  有效分辨率（半周期，nm）：" + "；".join(f"信噪比 {k}: " + "、".join(f"{m} {v['resolution_half_period_nm']}" for m, v in r.items())
                                           for k, r in mtf.items()))
    ablation, extra = {}, {}
    for name, step in (("10_temperatures", 2), ("5_temperatures", 4)):           # 温度点更少：各方法重新选参数，U-Net 重新训练
        sub = np.arange(0, len(bench.temps), step)
        model_sub, _, _ = train_unet(DATA / f"unet_{name}.pt", sub=sub, epochs=30)
        chosen_sub = tune(bench, val, model_sub, sub)
        ablation[name] = test_with(bench, test, chosen_sub, model_sub, sub, label=name + "，")
        extra[name] = {"temperatures_K": [float(t) for t in bench.temps[sub]], "chosen": chosen_sub}
    # 模型失配：测试数据的热化长度或转变宽度与模型假设的不同；参数和 U-Net 都沿用主结果的
    film = bench.film
    film_l = dataclasses.replace(film, h_sub=film.kappa * film.thickness / (0.5e-6) ** 2)
    n_extra = 8 if QUICK else 100
    test_l = generate("quick_healing" if QUICK else "test_healing_0.5um", 300_000 + np.arange(n_extra), film=film_l)
    ablation["healing_length_0.5um_model_assumes_0.86um"] = test_with(bench, test_l, chosen, model, label="热化长度 0.5 μm，")
    # 对照：反卷积用对的热化长度，正则化参数在同一种薄膜的验证集上重新选
    bench_l = Bench(film=film_l)
    val_l = generate("quick_healing_val" if QUICK else "val_healing_0.5um", 350_000 + np.arange(8 if QUICK else 50), film=film_l)
    chosen_l = tune(bench_l, val_l, None, methods=("deconv",))
    ablation["healing_length_0.5um_deconvolution_with_correct_length"] = test_with(
        bench_l, test_l, chosen_l, None, methods=("deconv",), label="热化长度 0.5 μm（反卷积用对的长度，重新选参数），")
    extra["healing_length_0.5um_deconvolution_with_correct_length"] = {"chosen": chosen_l}
    test_w = generate("quick_width" if QUICK else "test_width_0.04K", 400_000 + np.arange(n_extra),
                      film=dataclasses.replace(film, transition_width=0.04))
    ablation["transition_width_0.04K_model_assumes_0.02K"] = test_with(bench, test_w, chosen, model, label="转变宽度 0.04 K，")

    pick = fig_examples(bench, maps, truth)
    fig_metrics(results, mtf, ablation)
    g = bench.geom
    out = {
        "note": "全部是合成数据（WP1 正向模型生成），没有用到任何实测数据；随机分布的范围都是 ASSUMED",
        "device": {"pixel_nm": g.h * 1e9, "image_shape": list(g.mask.shape), "film_pixels": int(g.n),
                   "healing_length_um": r4(healing_length(film) * 1e6), "sheet_resistance_ohm": r4(film.rho_n / film.thickness),
                   "transition_width_K": film.transition_width, "bias_current_uA": bench.cfg.bias_current * 1e6},
        "temperatures_K": [float(t) for t in bench.temps],
        "dataset": {k: int(v) for k, v in INV["dataset"].items()},
        "evaluation": {"roi_half_x_um": float(INV["roi_half_x"]) * 1e6, "pixels": {k: int(v.sum()) for k, v in bench.reg.items()},
                       "defect_match_tolerance_nm": TOL * 1e9, "snr_definition": "整叠图的最大信号 / 白噪声标准差；另加逐行偏移",
                       "line_noise_fraction": LINE},
        "unet": {**meta, "parameters": int(sum(p.numel() for p in model.parameters())), "history": history},
        "chosen_parameters": chosen, "results": results, "modulation_transfer": {"periods_um": [p * 1e6 for p in MTF_PERIODS], **mtf},
        "ablation": ablation, "ablation_settings": extra, "example_samples": pick,
    }
    (OUT_REP / "m6_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    t0 = time.time()
    if STAGE in ("data", "all"):
        stage_data()
    if STAGE in ("train", "all"):
        stage_train()
    if STAGE in ("eval", "all"):
        stage_eval()
    print(f"完成（{STAGE}），用时 {time.time() - t0:.0f} s")

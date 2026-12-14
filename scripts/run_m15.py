#!/usr/bin/env python
"""M15 入口：按假设的参数把真实数据的规程走一遍（演练）。真实数据没有到；这里的数据全部是合成的（SYNTHETIC）。

规程在 docs/phase4_plan.md 的 M15 一节和 docs/assumptions.md 第 14 节（主配置、替身数据的参数、"读得对"的判据），看结果之前定的（D111）。
替身数据由 WP1 的正向模型加上"沟槽和轮廓外的膜"（boson.inverse.outer）生成，采集条件、信号链、沟槽的参数都是 ASSUMED。

用法：
  python scripts/run_m15.py data       生成样本（各单元的灵敏度、密温度表上几个点的信号–温度曲线；data/wp4/m15_*.npz）
  python scripts/run_m15.py emulate    仿真集 E（规程第 4 步"仿真先过"）：各格 × 三种宽度，定出哪些量读得对
  python scripts/run_m15.py standin    替身数据 D*：写成实验室那样的文件夹，照规程第 1、2、5 步走一遍，出完结果再与真值比
  python scripts/run_m15.py tables     表格（写 reports/phase4/m15_tables.md，同时打印）
  python scripts/run_m15.py figure     画 figures/phase4/m15_rehearsal.png、m15_standin.png
  python scripts/run_m15.py all        上面各阶段按顺序跑一遍
  python scripts/run_m15.py lab 实验室的文件夹 --config import.yaml --out 输出的文件夹 [--invert]
                                       真数据的入口：导入、摆正、信号随温度怎么变（规程第 1、2 步）；加 --invert 才做反演（第 5 步）。
                                       这个入口只在合成的替身数据上跑过，没有在真数据上跑过；真数据要 Henry 说开始才用（D101）。
  加 --quick：每格 3 个样本（种子另取），结果写到 data/wp4/quick/，只为走通流程和量时间。
  加 --resume：每格、每种宽度算完都存在 data/wp4/m15_cache/ 里；中途断了，加这个选项重跑时已算完的直接读（代码改过就不要用）。
只用本机 CPU。默认的分析流程和入库的 M1–M14 结果都不动。
"""
import os
import sys

STAGE = next((a for a in sys.argv[1:] if not a.startswith("-")), "tables")
if STAGE in ("all", "data", "emulate", "standin", "lab"):               # 按样本并行，每个进程只用一个线程
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_v, "1")

import dataclasses
import gc
import hashlib
import json
import pickle
import time
import types
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import yaml
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import import_daisy  # noqa: E402
import run_m6 as m6  # noqa: E402
import run_m14 as m14  # noqa: E402
from boson.coupling import sensitivity, solve  # noqa: E402
from boson.electrical import sheet_conductance, solve_potential  # noqa: E402
from boson.inverse import daisy, labgeom as lg, labsignal as ls, labsim, measured as ms, outer as ou, selfcal as sc, synth  # noqa: E402
from boson.thermal import healing_length, tip_kernel  # noqa: E402

QUICK = m6.QUICK
RESUME = "--resume" in sys.argv
OUT_REP = (m6.DATA / "quick") if QUICK else (ROOT / "reports" / "phase4")
OUT_FIG = (m6.DATA / "quick") if QUICK else (ROOT / "figures" / "phase4")
CACHE = m6.DATA / ("quick" if QUICK else "") / "m15_cache"
STANDIN_DIR = m6.DATA / ("quick" if QUICK else "") / "m15_standin"
RESULTS = OUT_REP / "m15_results.json"
r4 = m6.r4

T7, WIDTHS, TAU_A, HEALING_TRUE = m14.T7, m14.WIDTHS, m14.TAU_A, m14.HEALING_TRUE
REG = m14.REG
# 各组样本：名字 → (样本的种子起点, 个数, lab_scan 的种子起点, 相位角的种子起点)。替身数据每种宽度一套，种子按宽度的序号往后排
SETS = ({"emulation": (1_295_600, 3, 16_900_600, 16_950_600), "standin": (1_295_700, 1, 16_900_700, 16_950_700)} if QUICK else
        {"emulation": (1_300_000, 40, 16_500_000, 16_550_000), "standin": (1_310_000, 1, 16_600_000, 16_650_000)})
BOOT_SEED, BOOT_N = 2026, 2000

# ---- 正向模型（14.2）。细网格横向每侧加 PAD 格；F0 只有器件，F1、F2 带沟槽和外侧的膜
PAD = 80
KAPPA_OX = 0.1                                          # W/(m·K)，ASSUMED（M10）
MODELS = {"F0": None,
          "F1": dict(trench=0.25e-6, t_ox=285e-9, outer=1.0),          # 沟槽宽、氧化层厚：课题组 2026-12-02 的说法；其余 ASSUMED（与 M12 的仿真相同）
          "F2": dict(trench=0.10e-6, t_ox=300e-9, outer=0.3)}          # M10"说得通的范围"里这种薄膜的上端
MODEL_NAMES = tuple(MODELS)
# ---- 规程第 2 步：取信号–温度曲线的点（器件坐标 u，都在轴线上）和方框的边长
POINTS = {"bridge centre": 0.0, "bridge u=-0.4": -0.4e-6, "bridge u=+0.4": 0.4e-6, "taper u=-1.0": -1.0e-6, "taper u=+1.0": 1.0e-6}
BOX = 100e-9
# 14.6 第 9 条：5.0–11.0 K（宽的转变下半高全宽也量得出），转变附近每 0.01 K
DENSE = tuple(sorted(set(np.round(np.r_[np.arange(5.0, 6.70 - 1e-9, 0.1), np.arange(6.70, 7.60 - 1e-9, 0.05), np.arange(7.60, 8.64 + 1e-9, 0.01),
                                        np.arange(8.70, 11.0 + 1e-9, 0.1), T7], 4).tolist())))
# ---- 轮廓外的三条带（离轮廓的距离，m）和窄桥中段的列
BANDS = ((0.0, 0.25e-6), (0.25e-6, 0.45e-6), (0.45e-6, 0.90e-6))
BRIDGE_COLUMNS = 0.5e-6
# ---- 主配置和并列的配置（14.1）；ideal 两种是理想参照 R 用的（热化长度给合成薄膜的真值）
CONFIGS = {"main": dict(healing=0.86e-6), "L 0.5": dict(healing=0.5e-6), "L 1.27": dict(healing=1.27e-6), "|j|": dict(healing=0.86e-6, settings={"prior_power": 1.0}),
           "ideal": dict(healing=HEALING_TRUE), "ideal |j|": dict(healing=HEALING_TRUE, settings={"prior_power": 1.0})}
REPORT_CONFIGS = ("main", "L 0.5", "L 1.27", "|j|")
HEALING_CONFIGS = ("main", "L 0.5", "L 1.27")           # 14.4 第 1 条：三个都过才算读得对
# ---- 采集条件（14.2）
ACQ = {"A1": dict(pixel=20e-9, bin=2, snr=45.0, level="G1", chain=dict(tau=TAU_A, baseline=1.0), phase=True),
       "A2": dict(pixel=20e-9, bin=2, snr=45.0, level="G2", chain=dict(tau=TAU_A, baseline=1.0, gain_sd=0.05, band=0.15), phase=True),
       "A3": dict(pixel=150e-9, bin=1, snr=45.0, level="G1", chain=dict(tau=TAU_A, baseline=1.0), phase=True),
       "ideal": dict(pixel=20e-9, bin=2, snr=1e9, level="G0", chain=None, phase=False)}
# ---- 仿真集的格子：名字 → (正向, 采集, 分析的配置)。参照先跑（别的格要用理想参照）
CELLS = {"reference F0": ("F0", "ideal", ("ideal", "ideal |j|", "main")),
         "reference F1": ("F1", "ideal", ("main",)),
         "reference F2": ("F2", "ideal", ("main",)),
         "main": ("F1", "A1", REPORT_CONFIGS),
         "model right": ("F0", "A1", ("main",)),
         "outer larger": ("F2", "A1", ("main",)),
         "harder": ("F1", "A2", ("main",)),
         "coarse": ("F1", "A3", ("main",))}
# ---- 判据（14.4）
LIMITS = {"scale": 0.03, "shift_px": 0.2, "shift_share": 0.9, "phase_deg": 3.0, "delay": 0.2, "width_share": 0.9, "interval": 0.9, "similarity": 0.9, "amplitude": (0.8, 1.25)}
STATUS = ("read", "depends on healing length", "not read", "not judged")
JUDGED = {"Q3": REG, "Q4": ("bridge_core",), "Q5": ("bridge_core",)}                 # 14.4：Q4、Q5 只判窄桥内部，别的区域另报
VERDICT_KEYS = ("Q1", "Q2") + tuple(f"{q} {k}" for q in ("Q3", "Q4", "Q5") for k in JUDGED[q])
FAIL_LIMIT = 0.1                                        # 14.6 第 11 条：主格里失败的样本超过这个比例，这种宽度不判
ENERGY_SHARE = 0.1                                      # 逐幅的相似度：只看参照的能量占 10% 以上的各幅

_W = {}


# ---------------------------------------------------------------- 样本：各单元的灵敏度、密温度表上的曲线
def cfg7():
    return m14.cfg7()


class PaddedConfig:
    """lab_scan 只用 cfg 的几样东西（网格的中心、间距、温度、设计尺寸）。这里把细网格换成横向加宽了的矩形，别的照原来的 cfg。"""

    def __init__(self, cfg, pad=PAD):
        self._cfg, self.pad = cfg, int(pad)

    def __getattr__(self, name):
        return getattr(self._cfg, name)

    def geometry(self, tc_map=None):
        g = self._cfg.geometry()
        ny = g.mask.shape[0] + 2 * self.pad
        return types.SimpleNamespace(h=g.h, x=g.x, y=(np.arange(ny) + 0.5) * g.h, mask=np.pad(g.mask, ((self.pad, self.pad), (0, 0))))


def domains(cfg=None, film=None):
    """三种正向模型在加宽的矩形上的热学算符（只与器件的轮廓和沟槽的参数有关，各样本共用）。"""
    cfg, film = cfg or cfg7(), film or m6.wp4_film()
    mask, L = cfg.geometry().mask, healing_length(film)
    dev = np.pad(mask, ((PAD, PAD), (0, 0)))
    out = {"F0": ou.OuterDomain(dev, cfg.h, L, 1.0, 0.0, 1.0, outer_factor=None, tip_radius=cfg.tip_radius)}      # 轮廓以外不吸收、不导热
    for name in MODEL_NAMES[1:]:
        m = MODELS[name]
        s_t, h_t, _, _ = ou.trench_equivalent(m["trench"], m["t_ox"], film.h_sub * L**2, film.h_sub, KAPPA_OX, outer_factor=m["outer"])
        out[name] = ou.OuterDomain(dev, cfg.h, L, m["trench"], s_t, h_t, outer_factor=m["outer"], tip_radius=cfg.tip_radius)
    return out


def unit_sensitivity(tc, cfg, film, temperatures):
    """各温度下各单元的灵敏度 w̃ = M̃·G（乘上针尖功率），(N_T, ny, nx)，薄膜以外是 0。写法照 synth.forward_stack 里 cell_factor 那一支。"""
    geom = cfg.geometry(tc)
    M = (sp.identity(geom.n) + (healing_length(film) / geom.h) ** 2 * geom.L).tocsr()
    out = np.zeros((len(temperatures), *geom.mask.shape))
    for k, T in enumerate(temperatures):
        s, _ = sheet_conductance(np.full(geom.n, float(T)), geom.rt, film)
        phi, V, _ = solve_potential(geom, s, current=cfg.bias_current)
        sol = solve(geom, film, float(T), "current", cfg.bias_current, x0=np.r_[phi, np.full(geom.n, float(T)), V], max_dT=1.0, max_dF=0.25, max_iter=60)
        out[k] = cfg.tip_power * geom.to_grid(M @ sensitivity(sol, geom, film), fill=0.0)
    return out


def stack_of(model, wt, doms=None):
    """单元灵敏度 (N_T, ny, nx) → 加宽的矩形上的信号图 (N_T, ny + 2·PAD, nx)。"""
    dom = (doms or _W["doms"])[model]
    return np.array([dom.response(np.pad(np.asarray(w, float), ((PAD, PAD), (0, 0)))) for w in wt])


def box_cells(cfg, u0, pad=PAD):
    """加宽的细网格上，以 (u0, 0) 为中心、边长 BOX 的方框里的格点。"""
    g = cfg.geometry()
    ny = g.mask.shape[0] + 2 * pad
    x, y = g.x - g.x.mean(), (np.arange(ny) + 0.5) * g.h - ny * g.h / 2
    return np.ix_(np.abs(y) <= BOX / 2 + 1e-12, np.abs(x - u0) <= BOX / 2 + 1e-12)


def _make(job):
    seed, width = job
    if "doms" not in _W:
        _W["doms"] = domains()
    cfg, film = cfg7(), m6.wp4_film(transition_width=width)
    tc, dmask, defects = synth.random_tc(cfg, np.random.default_rng(seed))
    temps = np.array(DENSE)
    wt = unit_sensitivity(tc, cfg, film, temps)
    boxes = [box_cells(cfg, u0) for u0 in POINTS.values()]
    curves = np.zeros((len(MODEL_NAMES), len(POINTS), len(temps)))
    for m, name in enumerate(MODEL_NAMES):
        for k in range(len(temps)):
            r = _W["doms"][name].response(np.pad(wt[k], ((PAD, PAD), (0, 0))))
            curves[m, :, k] = [r[b].mean() for b in boxes]
    keep = [int(np.argmin(np.abs(temps - T))) for T in T7]
    return {"tc": tc.astype(np.float32), "defect_mask": dmask, "defects": defects, "wt": wt[keep].astype(np.float32), "curves": curves}


def sample_seeds(group, width):
    seed0, n, scan0, phase0 = SETS[group]
    off = WIDTHS.index(width) if group == "standin" else 0
    return seed0 + off + np.arange(n), scan0 + off, phase0 + off


def data_fingerprint(width):
    items = [m6.fingerprint(cfg7(), m6.wp4_film(transition_width=width)), MODELS, PAD, KAPPA_OX, list(POINTS.items()), BOX, list(DENSE)]
    return hashlib.sha256(json.dumps(items, sort_keys=True, default=float).encode()).hexdigest()[:16]


def dataset(group, width, log=None):
    """一组样本（data/wp4/m15_<组>_w<宽度>.npz）；已有同名文件且种子和设定都相同就直接读，不同就报错停下。"""
    seeds, _, _ = sample_seeds(group, width)
    path, mark = m6.DATA / (("quick_" if QUICK else "") + f"m15_{group}_w{width:g}.npz"), data_fingerprint(width)
    if path.exists():
        d = np.load(path, allow_pickle=False)
        if np.array_equal(d["seeds"], seeds) and str(d["fingerprint"]) == mark:
            return {k: d[k] for k in d.files}
        raise SystemExit(f"{path} 是用别的设定或种子生成的。确认不再需要以后删掉它，再重新运行。")
    m6.DATA.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(4) as pool:
        got = pool.map(_make, [(int(s), width) for s in seeds], chunksize=1)
    out = {"seeds": np.asarray(seeds), "fingerprint": np.array(mark), "temperatures": np.asarray(T7), "dense": np.asarray(DENSE),
           "tc": np.stack([g["tc"] for g in got]), "defect_mask": np.stack([g["defect_mask"] for g in got]),
           "defects": np.array(json.dumps([g["defects"] for g in got])), "wt": np.stack([g["wt"] for g in got]), "curves": np.stack([g["curves"] for g in got])}
    np.savez(path, **out)
    (log or print)(f"  {path.name}: {len(seeds)} 个样本，{time.time() - t0:.0f} s")
    return out


def stage_data(log=print):
    for group in SETS:
        for w in WIDTHS:
            dataset(group, w, log)


def _init(group):
    cfg = cfg7()
    data = {w: dataset(group, w) for w in WIDTHS}
    _W.update(group=group, cfg=cfg, pcfg=PaddedConfig(cfg), data=data, doms=domains(cfg))
    m14._W.update(group="m15_" + group, cfg=cfg, bench=m6.Bench(cfg), data=data)          # 评分用 M14 的函数（区域、区间盖不盖住真值）


# ---------------------------------------------------------------- 造扫描
def phase_angle(group, width, i):
    return float(np.random.default_rng(sample_seeds(group, width)[2] + i).uniform(-60.0, 60.0))


def simulate(i, width, model, acq):
    """第 i 个样本在一种正向模型、一种采集条件下的扫描（labsim.lab_scan 的结果）。"""
    a, group = ACQ[acq], _W["group"]
    stack = stack_of(model, _W["data"][width]["wt"][i])
    chain = None if a["chain"] is None else {**a["chain"], **({"phase": phase_angle(group, width, i)} if a["phase"] else {})}
    return labsim.lab_scan({"stack": stack, "tc": _W["data"][width]["tc"][i]}, _W["pcfg"], pixel=a["pixel"], window=(4e-6, 6e-6), scale=(1.5, 1.5), angle=90.0,
                           frames=tuple(range(len(T7))), snr=a["snr"], seed=sample_seeds(group, width)[1] + i, chain=chain, **m14.LEVELS[a["level"]])


def write_daisy_full(root, sim):
    """写成实验室那样的文件夹，并补上 labsim.write_daisy 不写的通道：PC2X 的回程、PC2Y 的去程和回程（数组都按空间的顺序）。"""
    names = labsim.write_daisy(root, sim)
    truth, pixel = sim["truth"], sim["truth"]["pixel"]
    for n, (item, (folder, stem)) in enumerate(zip(sim["setup"]["images"], names)):
        common = dict(x_length=truth["window"][0], y_length=truth["window"][1], x_offset=1.0e-5, y_offset=1.0e-5, scanspeed=pixel / 0.02 * 1e9, date=f"2000-01-01T00:{n:02d}:00")
        for key, channel, direction in (("retrace", "PC2X", "bwd"), ("quadrature", "PC2Y", "fwd"), ("quadrature_retrace", "PC2Y", "bwd")):
            if item.get(key):
                daisy.write_asc(Path(root) / folder / f"{stem}-{channel}-{direction}.asc", sim["arrays"][item[key]], channel, direction, z_unit="V", **common)
    return names


def import_config(sim, label="SYNTHETIC"):
    """替身数据的 import.yaml（字典）。通道名、文件夹名的写法照 Scan_414。"""
    return {"signal": "PC2X", "quadrature": "PC2Y", "topography": "Z", "backward": "retrace", "temperature": {"pattern": r"c([0-9.]+)K", "calibrated": False},
            "unit": "V", "length_scale": "auto", "label": label, "tip_radius": float(sim["setup"]["tip_radius"]),
            "device": {"design": sim["setup"]["device"]["design"], "angle": 90.0, "centre": "auto", "topography": {"kind": "trench", "trench_width": 2.5e-7}}}


# ---------------------------------------------------------------- 规程第 1 步：摆正
class AlignmentRefused(Exception):
    """在形貌上认不出器件（对齐报错，或者换成实际的像素时被拒绝）。"""


def binning_for(scan):
    """14.1：名义像素不超过 25 nm 时按 2 × 2 合并，否则不合并。"""
    return 2 if max(scan.pixel) <= 25e-9 + 1e-15 else 1


def step1(scan, Y=None, Y_retrace=None, b=None, geo=None, scale=None, aligner=None):
    """相位 → 由去程和回程估延迟 → 合并 → 在形貌上对齐 → 换成实际的像素。返回 (摆正以后的 Scan, 各幅图的位移, 说明的字典, 对齐的结果)。
    geo：给了就不对齐（无噪声的参照用真值）。scale：课题组给的长度比例 (sx, sy)；不给就从形貌估。对齐认不出器件时报 AlignmentRefused。
    aligner：代替 lg.align_scan 的函数（仿真集里用带缓存的：形貌与信号无关，同一幅形貌只对齐一次）。"""
    b = binning_for(scan) if b is None else int(b)
    info = {"binning": b, "nominal_pixel_m": [float(v) for v in scan.pixel], "frames": int(len(scan.temps)), "temperatures_K": [float(t) for t in scan.temps]}
    if Y is not None:
        scan, ph = ls.apply_phase(scan, Y, Y_retrace)
        info["phase"] = {"common_deg": float(ph["common_deg"]), "spread_deg": None if ph["spread_deg"] is None else float(ph["spread_deg"]), "frames_used": int(np.sum(ph["frames_used"])),
                         "quadrature_excess": float(ph["quadrature_excess"]), "flags": list(ph["flags"])}
    delay = None
    if scan.retrace is not None:
        delay = ls.retrace_delay(scan.stack, scan.retrace)
        info["delay"] = {k: (float(delay[k]) if k != "at_edge" else bool(delay[k])) for k in ("tau_px", "delay_px", "offset_px", "spread_px", "at_edge")}
    scan_c, extra, how = ls.combine(scan, how="average", binning=b, delay=delay)
    info["retrace"] = how["how"]
    scan_b = m14.bin_scan(scan_c, b)
    if geo is None:
        try:
            geo = (aligner or lg.align_scan)(scan_b, scale=scale)
        except Exception as exc:                                         # noqa: BLE001  对齐里出的任何错都算认不出器件（M14 的做法）
            raise AlignmentRefused(f"{type(exc).__name__}: {exc}") from exc
    info["alignment"] = {"usable": bool(geo.get("usable", True)), "scale": [float(v) for v in geo["scale"]] if "scale" in geo else None,
                         "scale_sigma": [float(v) for v in geo["scale_sigma"]] if "scale_sigma" in geo else None,
                         "angle_deg": float(geo["angle"]) if "angle" in geo else None, "trench_width_m": float(geo["width"]) if "width" in geo else None,
                         "shifts_px": np.asarray(geo["shifts_px"], float).tolist() if "shifts_px" in geo else None,
                         "taper_m": geo.get("taper_m"), "flags": list(geo.get("flags", [])), "kinds": geo.get("kinds")}
    try:
        scan2, shifts = lg.apply(scan_b, geo)
    except ValueError as exc:
        raise AlignmentRefused(str(exc)) from exc
    info["pixel_m"] = [float(v) for v in scan2.pixel]
    return scan2, shifts + extra / b, info, geo


# ---------------------------------------------------------------- 规程第 2 步：不反演，信号随温度怎么变
def width_bracket(temps, y, se=None):
    """由几个温度上的信号 y 给"响应在温度上的半高全宽"的上下限（14.3）。se：各点的标准误差（判断单峰与否用）。
    返回字典；w_hi 是 None 表示没有上限（高于半高的那一段到了温度表的头）。信号最大的一点不到 3 倍标准误差时不给（"signal" 为 False）。"""
    temps, y = np.asarray(temps, float), np.asarray(y, float)
    se = np.zeros(len(y)) if se is None else np.asarray(se, float)
    k, n = int(np.argmax(y)), len(y)
    out = {"signal": bool(y[k] > 3 * se[k] and y[k] > 0), "peak_index": k, "peak_temperature_K": float(temps[k])}
    if not out["signal"]:
        return out
    half, lo, hi = y[k] / 2, k, k
    while lo > 0 and y[lo - 1] >= half:
        lo -= 1
    while hi < n - 1 and y[hi + 1] >= half:
        hi += 1
    pair = lambda j: 3 * float(np.hypot(se[j], se[j + 1]))
    out.update(frames_above_half=[lo, hi], w_lo=float(temps[hi] - temps[lo]), w_hi=None if lo == 0 or hi == n - 1 else float(temps[hi + 1] - temps[lo - 1]),
               open_low=bool(lo == 0), open_high=bool(hi == n - 1),
               unimodal=bool(all(y[j + 1] >= y[j] - pair(j) for j in range(k)) and all(y[j + 1] <= y[j] + pair(j) for j in range(k, n - 1))))
    return out


def fwhm(temps, y):
    """密的温度表上的半高全宽（线性插值；从最大值向两侧找第一次降到半高以下的位置）；有一侧在表里降不到半高就返回 None。写法照 run_m14b._fwhm。"""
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


def covers(bracket, truth):
    """上下限盖不盖住真的半高全宽。truth 是 None（量不出）时当作无穷大。返回 (两头都算, 只看上限)。"""
    if not bracket.get("signal"):
        return False, False
    upper = bracket["w_hi"] is None or (truth is not None and truth <= bracket["w_hi"] + 1e-9)
    lower = truth is None or truth >= bracket["w_lo"] - 1e-9
    return bool(upper and lower), bool(upper)


def frame_centre(p, k):
    """对齐以后第 k 幅图里窄桥中心的位置（m；分析时的取向）。"""
    return (p.reference[0] + p.rest[k][1] * p.h, p.reference[1] + p.rest[k][0] * p.h)


def step2(scan2, shifts, points=POINTS, box=BOX):
    """摆正以后（不反演）量：噪声、信号的最大值，几个点上信号随温度的曲线和宽度的上下限，轮廓外的信号。
    返回 (字典, Prepared)。各点的字典里 values 是各幅图上方框里的平均，signal 是"有没有信号"（width_bracket 的结果）。"""
    p = ms.prepare(scan2, shifts=shifts)
    tip = float(scan2.meta.get("tip_radius") or ms.DEFAULTS["tip_radius"])
    margin = len(tip_kernel(p.h, tip)) // 2 + 1 + max(int(np.ceil(np.abs(p.rest - p.rest.mean(axis=0)).max() - 0.5)), 0)      # 与 measured.analyze 里的取法相同
    fast = 1 if p.fast_axis is None else p.fast_axis
    noise = sc.estimate_noise(p.stack, p.mask, fast_axis=fast, margin_px=margin, valid=p.common)
    rf = float(noise.get("row_fraction") or 0.0)
    data = np.where(p.valid, p.stack, np.nan)
    out = {"noise": {"sigma": float(noise["sigma"]), "row_fraction": noise["row_fraction"], "source": noise["source"]},
           "max_over_sigma": float(np.nanmax(data) / noise["sigma"]), "points": {}}
    coords = [ms.device_coordinates(p.mask.shape, (p.h, p.h), frame_centre(p, k), p.angle) for k in range(len(p.temps))]
    for name, u0 in points.items():
        y, se, npx = [], [], []
        for k, (U, V) in enumerate(coords):
            sel = (np.abs(U - u0) <= box / 2) & (np.abs(V) <= box / 2) & p.valid[k]
            npx.append(int(sel.sum()))
            y.append(float(p.stack[k][sel].mean()) if sel.any() else np.nan)
            lines = len(np.unique(np.nonzero(sel)[0 if fast == 1 else 1])) if sel.any() else 1               # 方框里有几条扫描线
            se.append(float(noise["sigma"] * np.sqrt(1.0 / max(sel.sum(), 1) + rf**2 / lines)))               # 白噪声，加每条线各自的偏移
        ok = np.isfinite(y)
        br = width_bracket(p.temps[ok], np.array(y)[ok], np.array(se)[ok]) if ok.sum() >= 3 else {"signal": False}
        out["points"][name] = {"u_m": u0, "values": [None if not np.isfinite(v) else float(v) for v in y], "standard_error": se, "pixels": npx, **br}
    out["outside"] = outside_levels(p, coords, data)
    return out, p


def outside_levels(p, coords, data):
    """轮廓外三条带里的信号（窄桥中段的列；轴线上信号最强的那幅图；除以同一幅图里轴线上的平均）。两侧分开，按生成数据时 v 的正负叫 +v、-v。"""
    half = p.device["design"]["bridge_width"] / 2 if "design" in p.device else None
    if half is None:
        return None
    best = None
    for k, (U, V) in enumerate(coords):
        col = (np.abs(U) < BRIDGE_COLUMNS) & p.valid[k]
        axis = col & (np.abs(V) <= BOX / 2)
        if axis.any() and (best is None or data[k][axis].mean() > best[1]):
            best = (k, float(data[k][axis].mean()))
    if best is None or best[1] <= 0:
        return None
    k, a = best
    U, V = coords[k]
    v = -V if p.transposed else V                                       # 转置过的数据，V 与生成数据时反号（见 labsim.truth_on_grid）
    col, dist = (np.abs(U) < BRIDGE_COLUMNS) & p.valid[k], np.abs(V) - half
    out = {"frame": int(k), "axis": a}
    for side, sel in (("+v", v > 0), ("-v", v < 0)):
        out[side] = [float(data[k][col & sel & (dist > lo) & (dist <= hi)].mean() / a) if (col & sel & (dist > lo) & (dist <= hi)).any() else None for lo, hi in BANDS]
    return out


def outside_truth(stack, cfg):
    """同上，在无噪声的细网格图叠（加宽的矩形）上。"""
    g = cfg.geometry()
    ny = stack.shape[1]
    U, V = np.meshgrid(g.x - g.x.mean(), (np.arange(ny) + 0.5) * g.h - ny * g.h / 2)
    col, axis = np.abs(U) < BRIDGE_COLUMNS, (np.abs(U) < BRIDGE_COLUMNS) & (np.abs(V) <= BOX / 2)
    k = int(np.argmax([s[axis].mean() for s in stack]))
    a, dist = float(stack[k][axis].mean()), np.abs(V) - cfg.bridge_width / 2
    out = {"frame": k, "axis": a}
    for side, sel in (("+v", V > 0), ("-v", V < 0)):
        out[side] = [float(stack[k][col & sel & (dist > lo) & (dist <= hi)].mean() / a) for lo, hi in BANDS]
    return out


# ---------------------------------------------------------------- 分析和评分
def analyse(scan2, shifts, config, keep=False):
    c = CONFIGS[config]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return ms.analyze(scan2, mode="auto", healing=c["healing"], settings=c.get("settings"), shifts=shifts, keep=keep)


def resample(ref_w, ref_U, ref_V, U, V):
    """参照的图 ref_w (N, my, mx)（规则网格；器件坐标 ref_U、ref_V 是行列号的仿射函数）取到 (U, V) 这些点上，线性插值。
    参照在薄膜以外是 NaN。周围四个点里只要有有效的，就用有效的那几个按线性插值的权重取平均（薄膜边缘的格点取得到值）；
    一个有效的都没有才算无效。返回 (图, 有效与否, 四个点都有效与否)。"""
    my, mx = ref_U.shape
    jj, ii = np.mgrid[:my, :mx]
    A = np.c_[ref_U.ravel(), ref_V.ravel(), np.ones(ref_U.size)]
    cj, ci = np.linalg.lstsq(A, jj.ravel().astype(float), rcond=None)[0], np.linalg.lstsq(A, ii.ravel().astype(float), rcond=None)[0]
    snap = lambda X, n: np.where((X > n - 1) & (X < n - 1 + 1e-6), n - 1.0, np.where((X < 0) & (X > -1e-6), 0.0, X))      # 正好在边上的点，舍入误差不让它掉到外面
    J, I = snap(cj[0] * U + cj[1] * V + cj[2], my), snap(ci[0] * U + ci[1] * V + ci[2], mx)
    weight = map_coordinates(np.isfinite(ref_w[0]).astype(float), [J, I], order=1, mode="constant", cval=0.0)
    ok = weight > 1e-3
    out = np.array([map_coordinates(np.nan_to_num(np.asarray(w, float)), [J, I], order=1, mode="constant", cval=0.0) for w in ref_w])
    return np.where(ok, out / np.where(ok, weight, 1.0), 0.0), ok, weight > 0.999


def similarity_sums(w, w_ref, sel):
    """区域 sel 里、各幅图合起来的三个和：(Σ w·w_R, Σ w², Σ w_R², 格点数)。相似度、幅度比、相对差都由它们算。"""
    a, b = np.where(sel, np.nan_to_num(w), 0.0), np.where(sel, w_ref, 0.0)
    return [float((a * b).sum()), float((a * a).sum()), float((b * b).sum()), int(sel.sum())]


def frame_sums(w, w_ref, sel):
    """逐幅的三个和 (N, 3)：Σ w·w_R、Σ w²、Σ w_R²。另报用：合起来的相似度是不是只由一两幅图定的。"""
    a, b = np.where(sel, np.nan_to_num(w), 0.0), np.where(sel, w_ref, 0.0)
    return np.stack([(a * b).sum(axis=(1, 2)), (a * a).sum(axis=(1, 2)), (b * b).sum(axis=(1, 2))], axis=1).tolist()


def per_frame_similarity(frames, share=ENERGY_SHARE):
    """参照的能量占 share 以上的各幅各自的相似度的平均，和这样的幅数；一幅都没有时返回 (None, 0)。"""
    f = np.asarray(frames, float)
    total = f[:, 2].sum()
    if total <= 0:
        return None, 0
    use = (f[:, 2] >= share * total) & (f[:, 1] > 0)
    if not use.any():
        return None, 0
    return float(np.mean(f[use, 0] / np.sqrt(f[use, 1] * f[use, 2]))), int(use.sum())


def from_sums(s):
    """(相似度 c, 幅度比 a, 相对差 ρ)；参照在这个区域里全是 0 时返回 None。"""
    dot, ww, rr, _ = s
    if rr <= 0 or ww <= 0:
        return None
    return dot / np.sqrt(ww * rr), dot / rr, float(np.sqrt(max(ww - 2 * dot + rr, 0.0) / rr))


def ref_path(group, width, i, weight):
    return CACHE / f"ideal_{group}_w{width:g}_{weight}_{i:03d}.npz"


def interval_errors(res, truth, regions):
    """逐幅反卷积给的区间与真值的比较（写法照 run_m14.errors_F），另加不看空间位置的对照：
    每个格点都报同一幅图 k 是最强的（区间 T_{k−1}–T_{k+1}）时，真值落在区间里的格点数（null_inside[k]；按 u 的正负两侧分开记在
    null_neg[k]、null_pos[k]）和 (T_k − 真值)² 的和（null_sq[k]）；以及"都报这个区域里最常见的那一幅"的对照（mode_*、off_mode_*）。"""
    lo, hi = res["interval"]
    pk, temps, U = res["peak_frame_temperature"], np.asarray(res["temps"], float), np.asarray(res["grid"]["U"], float)
    n, out = len(temps), {}
    for name, sel in regions.items():
        clear = sel & np.isfinite(pk)
        inside = clear & (np.isnan(lo) | (truth >= lo)) & (np.isnan(hi) | (truth <= hi))
        t, neg = truth[clear], U[clear] < 0
        floor = np.abs(t[:, None] - temps[None, :]).min(axis=1) if clear.any() else np.zeros(0)
        within = [(((t >= temps[k - 1]) if k > 0 else np.ones(t.shape, bool)) & ((t <= temps[k + 1]) if k < n - 1 else np.ones(t.shape, bool))) for k in range(n)]
        out[name] = {"cells": int(sel.sum()), "clear": int(clear.sum()), "inside": int(inside.sum()), "peak_sq": float(((pk - truth) ** 2)[clear].sum()),
                     "floor_sq": float((floor**2).sum()), "null_inside": [int(v.sum()) for v in within], "null_neg": [int((v & neg).sum()) for v in within],
                     "null_pos": [int((v & ~neg).sum()) for v in within], "null_sq": [float(((temps[k] - t) ** 2).sum()) for k in range(n)]}
        # 这个区域里各格点报的那幅图里最常见的一幅（不用真值）：都报它时盖住多少；报的不是它的格点有多少、其中盖住多少、要是也报它能盖住多少
        kc = np.argmin(np.abs(pk[clear][:, None] - temps[None, :]), axis=1) if clear.any() else np.zeros(0, int)
        mode = int(np.bincount(kc, minlength=n).argmax()) if clear.any() else 0
        off = kc != mode
        out[name].update(mode_frame=mode, mode_inside=int(within[mode].sum()), off_mode=int(off.sum()), off_mode_inside=int(inside[clear][off].sum()),
                         off_mode_if_mode=int(within[mode][off].sum()))
    return out


def null_ref_path(group, width, i, weight):
    """对照用的"别的样本的理想参照"：仿真集里取下一个样本的；替身数据取仿真集第 0 个样本的。"""
    return ref_path("emulation", width, (i + 1) % SETS["emulation"][1] if group == "emulation" else 0, weight)


def score(res, i, width, weight, null=True):
    """一次分析的结果与真值、与理想参照的比较。weight：与哪一份理想参照比（"j2" 或 "j1"）。
    null=False：不算"与别的样本的参照比"的对照（reference F0 一格正在生成这些参照，别的样本的那一份可能还没有写出来）。"""
    truth, zone = m14._truth(res, i, width)
    regions = m14._regions(res, truth, zone)
    out = {"F": interval_errors(res, truth, regions), "vs_true_sensitivity": truth_similarity(res, i, width), **m14._info(res)}
    U, V, finite = np.asarray(res["grid"]["U"], float), np.asarray(res["grid"]["V"], float), np.isfinite(res["w"]).all(axis=0)
    for key, path in (("sim", ref_path(_W["group"], width, i, weight)), ("sim_null", null_ref_path(_W["group"], width, i, weight))):
        if key == "sim_null" and not null:
            continue
        if not path.exists():
            if key == "sim_null":
                continue
            raise FileNotFoundError(f"没有理想参照 {path.name}：先跑 reference F0 这一格")
        ref = np.load(path)
        w_ref, ok, full = resample(ref["w"], ref["U"], ref["V"], U, V)
        out[key] = {name: similarity_sums(res["w"], w_ref, sel & ok & finite) for name, sel in regions.items()}
        if key == "sim":                                                 # 另报：只用周围四个参照格点都在薄膜里的格点（不含薄膜的边缘）；逐幅的和
            out["sim_interior"] = {name: similarity_sums(res["w"], w_ref, sel & full & finite) for name, sel in regions.items()}
            out["sim_frames"] = {name: frame_sums(res["w"], w_ref, sel & ok & finite) for name, sel in regions.items()}
    return out


def truth_similarity(res, i, width):
    """分析给出的灵敏度图与真的单元灵敏度 w̃（按器件坐标取最近的细格点）比：各区域的三个和。另报，不是判据。"""
    cfg, d = _W["cfg"], _W["data"][width]
    mask = cfg.geometry().mask
    true_w = np.array([labsim.truth_on_grid(np.where(mask, w, np.nan), cfg, res) for w in d["wt"][i]])
    truth, zone = m14._truth(res, i, width)
    good = np.isfinite(true_w).all(axis=0) & np.isfinite(res["w"]).all(axis=0)
    return {name: similarity_sums(res["w"], np.nan_to_num(true_w), sel & good) for name, sel in m14._regions(res, truth, zone).items()}


def save_ideal(res, i, width, weight):
    """理想参照 R：存它的灵敏度图和器件坐标；另算它与真的 w̃ 的相似度（方法本身的分辨）。"""
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ref_path(_W["group"], width, i, weight), w=res["w"].astype(np.float32), U=np.asarray(res["grid"]["U"], np.float32), V=np.asarray(res["grid"]["V"], np.float32))
    return truth_similarity(res, i, width)


def cached_aligner(path):
    """带缓存的对齐。形貌只由 lab_scan 的种子、像素和漂移的档位决定，与正向模型、转变宽度、信号链无关，所以各格、各宽度共用。"""
    def run(scan_b, scale=None):
        if path.exists():
            return pickle.loads(path.read_bytes())
        geo = lg.align_scan(scan_b, scale=scale)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(geo))
        return geo
    return run


def wrap_deg(a):
    """角度差归到 (−180°, 180°]。相差 180° 是把信号的正负号弄反了，算错。"""
    return float(-((-a + 180.0) % 360.0 - 180.0))


def expected_sigma(truth, b, averaged):
    """合并、去程回程取平均以后每个像素上噪声的标准差该是多少：沿快轴相邻的两个像素相关（系数 lag1），相邻的行、去程和回程互相独立。"""
    rho = float((truth.get("chain") or {}).get("lag1", 0.0))
    return truth["sigma"] * float(np.sqrt(((1 + rho) / 2 if b == 2 else 1.0) / b / (2 if averaged else 1)))


def truth_geometry(sim, b):
    tr = sim["truth"]
    return {"usable": True, "scale": tr["scale"], "centre_m": tr["centre_m"], "angle": tr["angle"], "width": tr["trench_width"], "flags": [],
            "shifts_px": (np.array(tr["shifts_px"]) / b).tolist()}


def _run(cell, width, i):
    model, acq, configs = CELLS[cell]
    a, group = ACQ[acq], _W["group"]
    sim = simulate(i, width, model, acq)
    scan, Y, Yb = m14.load(sim)
    b, tr, out = a["bin"], sim["truth"], {}
    ideal = a["level"] == "G0"
    seed = sample_seeds(group, width)[1] + i
    aligner = cached_aligner(CACHE / f"align_{group}_{a['pixel'] * 1e9:.0f}nm_b{b}_{a['level']}_{seed}.pkl")
    try:
        scan2, shifts, info, geo = step1(scan, Y, Yb, b=b, geo=truth_geometry(sim, b) if ideal else None, aligner=aligner)
    except AlignmentRefused as exc:                                      # 对齐认不出器件：单独计数，不进误差的统计
        return {"failed": f"alignment refused: {exc}"[:200]}
    if not ideal:
        true_shift = np.array(tr["shifts_px"]) / b
        out["geometry"] = {"scale_error": (np.array(geo["scale"]) / np.array(tr["scale"]) - 1).tolist(),
                           "shift_error_px": np.abs(np.array(geo["shifts_px"]) - true_shift).max(axis=1)[1:].tolist(),
                           "flags": len(geo.get("flags", [])), "kinds": {k: (bool(v) if isinstance(v, bool) else len(v)) for k, v in (geo.get("kinds") or {}).items()}}
        if "phase" in info:
            out["phase"] = {"error_deg": wrap_deg(info["phase"]["common_deg"] - phase_angle(group, width, i)), "flagged": bool(info["phase"]["flags"])}
        if "delay" in info:
            out["delay"] = {"estimate_px": info["delay"]["delay_px"], "true_px": tr["chain"]["delay_px"], "tau_px": info["delay"]["tau_px"]}
    s2, p = step2(scan2, shifts)
    d = _W["data"][width]
    m = MODEL_NAMES.index(model)
    dense = np.asarray(d["dense"], float)
    out["step2"] = {"sigma_over_expected": s2["noise"]["sigma"] / expected_sigma(tr, b, scan.retrace is not None), "max_over_sigma": s2["max_over_sigma"], "points": {}}
    for n, (name, pt) in enumerate(s2["points"].items()):
        truth_w = fwhm(dense, d["curves"][i][m][n])
        both, upper = covers(pt, truth_w)
        out["step2"]["points"][name] = {"signal": bool(pt.get("signal")), "w_lo": pt.get("w_lo"), "w_hi": pt.get("w_hi"), "unimodal": pt.get("unimodal"),
                                        "peak_temperature_K": pt.get("peak_temperature_K"), "truth": truth_w, "covered": both, "covered_upper": upper}
    out["outside"] = {"measured": s2["outside"], "truth": outside_truth(stack_of(model, d["wt"][i]), _W["cfg"])}
    out["configs"] = {}
    for config in configs:
        res = analyse(scan2, shifts, config)
        if res["mode"] != "frames":
            raise RuntimeError(f"mode auto 给出的是 {res['mode']}，不是 frames")
        weight = "j1" if "|j|" in config else "j2"
        if config.startswith("ideal"):
            out["configs"][config] = {"vs_true_sensitivity": save_ideal(res, i, width, weight)}
        else:
            out["configs"][config] = score(res, i, width, weight, null=cell != "reference F0")
        del res
        gc.collect()
    return out


def _job(job):
    cell, width, i = job
    t0, row = time.time(), {"i": i}
    try:
        row.update(_run(cell, width, i))
    except Exception as exc:                                             # noqa: BLE001  一个样本失败不让整组停下；失败的原因记下来
        row["failed"] = f"{type(exc).__name__}: {exc}"[:300]
    row["seconds"] = time.time() - t0
    gc.collect()
    return row


# ---------------------------------------------------------------- 汇总
def _boot_ratio(pairs):
    """Σ a / Σ b 和对样本做自助法的 5%–95%。pairs：(n, 2)。"""
    pairs = np.asarray(pairs, float)
    if len(pairs) == 0 or pairs[:, 1].sum() <= 0:
        return None
    rng = np.random.default_rng(BOOT_SEED)
    pick = rng.integers(0, len(pairs), (BOOT_N, len(pairs)))
    num, den = pairs[:, 0][pick].sum(axis=1), pairs[:, 1][pick].sum(axis=1)
    boot = num[den > 0] / den[den > 0]
    return {"value": r4(pairs[:, 0].sum() / pairs[:, 1].sum()), "lo": r4(np.percentile(boot, 5)), "hi": r4(np.percentile(boot, 95))}


def _boot_diff(triples):
    """(Σ a − Σ b) / Σ c 和对样本做自助法的 5%–95%。triples：(n, 3)。"""
    t = np.asarray(triples, float)
    if len(t) == 0 or t[:, 2].sum() <= 0:
        return None
    pick = np.random.default_rng(BOOT_SEED).integers(0, len(t), (BOOT_N, len(t)))
    den = t[:, 2][pick].sum(axis=1)
    boot = ((t[:, 0] - t[:, 1])[pick].sum(axis=1))[den > 0] / den[den > 0]
    return {"value": r4((t[:, 0] - t[:, 1]).sum() / t[:, 2].sum()), "lo": r4(np.percentile(boot, 5)), "hi": r4(np.percentile(boot, 95))}


def _boot_median_diff(pairs):
    """两列各自的中位数之差（成对重抽样）和 5%–95%。pairs：(n, 2)，有缺的行去掉。"""
    t = np.asarray([q for q in pairs if q[0] is not None and q[1] is not None], float)
    if len(t) == 0:
        return None
    pick = np.random.default_rng(BOOT_SEED).integers(0, len(t), (BOOT_N, len(t)))
    boot = np.median(t[:, 0][pick], axis=1) - np.median(t[:, 1][pick], axis=1)
    return {"value": r4(np.median(t[:, 0]) - np.median(t[:, 1])), "lo": r4(np.percentile(boot, 5)), "hi": r4(np.percentile(boot, 95))}


def sample_value(h, q, k):
    """一个样本、一种配置下某个量在区域 k 的值（Q3 是区间盖住真值的比例，Q4 相似度，Q5 幅度比）；算不出时 None。"""
    if q == "Q3":
        return h["F"][k]["inside"] / h["F"][k]["clear"] if h["F"][k]["clear"] else None
    g = from_sums(h["sim"][k]) if "sim" in h else None
    return None if g is None else float(g[0] if q == "Q4" else g[1])


def sample_pass(q, v):
    lo, hi = LIMITS["amplitude"]
    return bool(v >= LIMITS["interval"] if q == "Q3" else v >= LIMITS["similarity"] if q == "Q4" else lo <= v <= hi)


def straddles(v, limits):
    """自助法的 5%–95% 区间跨不跨过门槛（跨过的判定标"临界"）。v：带 lo、hi 的字典；limits：一个或几个门槛。"""
    if not v or v.get("lo") is None or v.get("hi") is None:
        return False
    return bool(any(v["lo"] < x <= v["hi"] for x in np.atleast_1d(limits)))


def step2_frame(row, name):
    """第 2 步里一个点上信号最强的是第几幅图（按 T7 的序号）；没有信号时返回 None。"""
    pt = row["step2"]["points"][name]
    return int(np.argmin(np.abs(np.asarray(T7) - pt["peak_temperature_K"]))) if pt.get("signal") else None


def step2_null(row, config, region):
    """对照：每个格点都报第 2 步（不反演）里信号最强的那幅图。窄桥的两个区域用窄桥中心的点；展宽段两侧各用自己一侧的点（u = ∓1.0 μm）。
    返回真值落在这样的区间里的格点数；那个点上没有信号时算 0。"""
    f = row["configs"][config]["F"][region]
    if region == "taper":
        kn, kp = step2_frame(row, "taper u=-1.0"), step2_frame(row, "taper u=+1.0")
        return (f["null_neg"][kn] if kn is not None else 0) + (f["null_pos"][kp] if kp is not None else 0)
    k = step2_frame(row, "bridge centre")
    return f["null_inside"][k] if k is not None else 0


def _quantiles(values):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return None
    rng = np.random.default_rng(BOOT_SEED)
    boot = np.median(v[rng.integers(0, len(v), (BOOT_N, len(v)))], axis=1)
    return {"median": r4(np.median(v)), "q10": r4(np.percentile(v, 10)), "q90": r4(np.percentile(v, 90)), "lo": r4(np.percentile(boot, 5)), "hi": r4(np.percentile(boot, 95)), "n": int(len(v))}


def summarise(rows):
    """一格、一种宽度的汇总。"""
    ok = [r for r in rows if "failed" not in r]
    out = {"n": len(rows), "failed": len(rows) - len(ok), "failures": sorted({r["failed"][:80] for r in rows if "failed" in r}),
           "alignment_refused": int(sum(r.get("failed", "").startswith("alignment refused") for r in rows)),
           "seconds_per_sample": r4(float(np.median([r["seconds"] for r in rows])))}
    if not ok:
        return out
    geo = [r["geometry"] for r in ok if "geometry" in r]
    if geo:
        shift = np.concatenate([g["shift_error_px"] for g in geo])
        q1 = {"scale_error": _quantiles([float(np.abs(g["scale_error"]).max()) for g in geo]),
              "shift_within": _boot_ratio([(float(np.sum(np.asarray(g["shift_error_px"]) <= LIMITS["shift_px"])), len(g["shift_error_px"])) for g in geo]),
              "scale_error_median": r4(float(np.median([np.abs(g["scale_error"]).max() for g in geo]))),
              "shift_error_px_median": r4(float(np.median(shift))), "shift_within_limit_share": r4(float(np.mean(shift <= LIMITS["shift_px"]))),
              "alignment_flagged": int(sum(g["flags"] > 0 for g in geo)),
              "alignment_kinds": {k: int(sum(bool(g["kinds"].get(k)) for g in geo)) for k in sorted({k for g in geo for k in g["kinds"]})}}
        ph, dl = [r["phase"] for r in ok if "phase" in r], [r["delay"] for r in ok if "delay" in r]
        if ph:
            q1.update(phase_error=_quantiles([abs(x["error_deg"]) for x in ph]),
                      phase_error_median_deg=r4(float(np.median([abs(x["error_deg"]) for x in ph]))), phase_error_max_deg=r4(float(np.max([abs(x["error_deg"]) for x in ph]))),
                      phase_flagged=int(sum(x["flagged"] for x in ph)))
        if dl:
            q1.update(delay_error=_quantiles([abs(x["estimate_px"] / x["true_px"] - 1) for x in dl]),
                      delay_relative_error_median=r4(float(np.median([abs(x["estimate_px"] / x["true_px"] - 1) for x in dl]))), delay_px_median=r4(float(np.median([x["estimate_px"] for x in dl]))),
                      delay_true_px=r4(dl[0]["true_px"]))
        # 14.4 的四条门槛；相位、延迟估不出来的算不过。被拒绝的样本数另报，不进判据
        q1["passes"] = {"scale": bool(q1["scale_error_median"] <= LIMITS["scale"]), "shift": bool(q1["shift_within_limit_share"] >= LIMITS["shift_share"]),
                        "phase": bool(ph) and bool(q1["phase_error_median_deg"] <= LIMITS["phase_deg"]), "delay": bool(dl) and bool(q1["delay_relative_error_median"] <= LIMITS["delay"])}
        q1["passes"]["all"] = bool(all(q1["passes"].values()))
        q1["borderline"] = bool(straddles(q1["scale_error"], LIMITS["scale"]) or straddles(q1["shift_within"], LIMITS["shift_share"])
                                or straddles(q1.get("phase_error"), LIMITS["phase_deg"]) or straddles(q1.get("delay_error"), LIMITS["delay"]))
        out["Q1"] = q1
    s2 = [r["step2"] for r in ok]
    out["noise"] = {"sigma_over_expected_median": r4(float(np.median([s["sigma_over_expected"] for s in s2]))), "max_over_sigma_median": r4(float(np.median([s["max_over_sigma"] for s in s2])))}
    out["Q2"] = {}
    for name in POINTS:
        pts = [s["points"][name] for s in s2]
        have = [p for p in pts if p["signal"]]
        truth = [p["truth"] for p in pts]
        fin = np.array([t for t in truth if t is not None], float)
        vals = [np.inf if t is None else t for t in truth]                # 量不出的当作无穷大；10% 取不大于它的那个样本值，90% 取不小于它的（范围取宽的）
        tq = [np.percentile(vals, 10, method="lower"), np.percentile(vals, 90, method="higher")] if truth else [None, None]
        out["Q2"][name] = {"n": len(pts), "with_signal": len(have), "covered_share": r4(float(np.mean([p["covered"] for p in pts]))),
                           "covered": _boot_ratio([(float(p["covered"]), 1.0) for p in pts]),
                           "both_finite": int(sum(p["truth"] is not None and p["w_hi"] is not None for p in have)),
                           "covered_upper_share": r4(float(np.mean([p["covered_upper"] for p in pts]))),
                           "upper_limit_finite": int(sum(p["w_hi"] is not None for p in have)), "w_hi_median_K": r4(float(np.median([p["w_hi"] for p in have if p["w_hi"] is not None]))) if any(p["w_hi"] is not None for p in have) else None,
                           "w_lo_median_K": r4(float(np.median([p["w_lo"] for p in have]))) if have else None,
                           "unimodal_share": r4(float(np.mean([bool(p["unimodal"]) for p in have]))) if have else None,
                           "truth_not_measurable": int(sum(t is None for t in truth)), "truth_median_K": r4(float(np.median(fin))) if len(fin) else None,
                           "truth_q10_K": None if tq[0] is None or not np.isfinite(tq[0]) else r4(float(tq[0])), "truth_q90_K": None if tq[1] is None or not np.isfinite(tq[1]) else r4(float(tq[1])),
                           "truth_q10_infinite": bool(tq[0] is not None and not np.isfinite(tq[0])), "truth_q90_infinite": bool(tq[1] is not None and not np.isfinite(tq[1]))}
    out["Q2"]["passes"] = bool(out["Q2"]["bridge centre"]["covered_share"] >= LIMITS["width_share"])
    out["Q2"]["borderline"] = straddles(out["Q2"]["bridge centre"]["covered"], LIMITS["width_share"])
    side = lambda key, s: np.array([[np.nan if v is None else v for v in r["outside"][key][s]] for r in ok if r.get("outside") and r["outside"].get(key)], float)
    out["outside"] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for key in ("measured", "truth"):
            for s in ("+v", "-v"):
                v = side(key, s)
                if len(v):
                    out["outside"][f"{key} {s}"] = [r4(float(x)) for x in np.nanmedian(v, axis=0)]
                    out["outside"][f"{key} {s} minus far"] = [r4(float(x)) for x in np.nanmedian(v[:, :2] - v[:, 2:], axis=0)]      # 近的两条带各自减去最远的一条
    out["configs"] = {}
    for config in sorted({c for r in ok for c in r.get("configs", {})}):
        with_config = [r for r in ok if config in r.get("configs", {})]
        have = [r["configs"][config] for r in with_config]
        c = {"n": len(have)}
        vs_true = {k: [from_sums(h["vs_true_sensitivity"][k]) for h in have] for k in REG}          # 另报：与真的单元灵敏度比（相似度、幅度比）
        c["similarity_to_true_sensitivity"] = {k: _quantiles([g[0] if g else None for g in vs_true[k]]) for k in REG}
        c["amplitude_to_true_sensitivity"] = {k: _quantiles([g[1] if g else None for g in vs_true[k]]) for k in REG}
        if "F" not in have[0]:                                           # 理想参照：只有这一项
            out["configs"][config] = c
            continue
        tot = lambda k, f: sum(h["F"][k][f] for h in have)
        null = lambda k: np.array([h["F"][k]["null_inside"] for h in have], float)                     # (样本, 幅)
        null_sq = lambda k: np.array([h["F"][k]["null_sq"] for h in have], float)
        c["Q3"] = {k: {**(_boot_ratio([(h["F"][k]["inside"], h["F"][k]["clear"]) for h in have]) or {"value": None}),
                       # 对照：所有样本、所有格点都报同一幅图（取最有利的一幅）；每个样本各自取最有利的一幅
                       "null_same_frame": r4(null(k).sum(axis=0).max() / tot(k, "clear")) if tot(k, "clear") else None,
                       "null_same_frame_index": int(np.argmax(null(k).sum(axis=0))),
                       "null_per_sample_frame": r4(null(k).max(axis=1).sum() / tot(k, "clear")) if tot(k, "clear") else None,
                       "null_same_frame_rmse_mK": r4(1e3 * np.sqrt(null_sq(k).sum(axis=0).min() / tot(k, "clear"))) if tot(k, "clear") else None,
                       # 对照（不用真值就能做的）：每个格点都报第 2 步里信号最强的那幅图
                       "null_step2": r4(sum(step2_null(r, config, k) for r in with_config) / tot(k, "clear")) if tot(k, "clear") else None,
                       "above_step2": _boot_diff([(r["configs"][config]["F"][k]["inside"], step2_null(r, config, k), r["configs"][config]["F"][k]["clear"]) for r in with_config]),
                       "clear_share": r4(tot(k, "clear") / max(tot(k, "cells"), 1)),
                       "per_sample": _quantiles([h["F"][k]["inside"] / h["F"][k]["clear"] for h in have if h["F"][k]["clear"]]),       # 另报：逐样本的比例
                       # 对照（不用真值，用反演自己的结果但不用它的空间变化）：每个样本的这个区域里都报最常见的那一幅
                       "null_mode": r4(tot(k, "mode_inside") / tot(k, "clear")) if tot(k, "clear") else None,
                       "above_mode": _boot_diff([(h["F"][k]["inside"], h["F"][k]["mode_inside"], h["F"][k]["clear"]) for h in have]),
                       "off_mode_share": r4(tot(k, "off_mode") / tot(k, "clear")) if tot(k, "clear") else None,
                       "off_mode_covered": r4(tot(k, "off_mode_inside") / tot(k, "off_mode")) if tot(k, "off_mode") else None,
                       "off_mode_covered_if_mode": r4(tot(k, "off_mode_if_mode") / tot(k, "off_mode")) if tot(k, "off_mode") else None,
                       "peak_frame_rmse_mK": r4(1e3 * np.sqrt(tot(k, "peak_sq") / tot(k, "clear"))) if tot(k, "clear") else None,
                       "nearest_frame_floor_mK": r4(1e3 * np.sqrt(tot(k, "floor_sq") / tot(k, "clear"))) if tot(k, "clear") else None} for k in REG}
        if any("sim" in h for h in have):
            got = {k: [from_sums(h["sim"][k]) for h in have if "sim" in h] for k in REG}
            c["Q4"] = {k: _quantiles([g[0] if g else None for g in got[k]]) for k in REG}
            c["Q5"] = {k: _quantiles([g[1] if g else None for g in got[k]]) for k in REG}
            c["relative_difference"] = {k: _quantiles([g[2] if g else None for g in got[k]]) for k in REG}
            inner = {k: [from_sums(h["sim_interior"][k]) for h in have if "sim_interior" in h] for k in REG}              # 另报：不含薄膜边缘的格点
            c["Q4_interior"] = {k: _quantiles([g[0] if g else None for g in inner[k]]) for k in REG}
            c["Q5_interior"] = {k: _quantiles([g[1] if g else None for g in inner[k]]) for k in REG}
            c["cells_compared_share"] = {k: r4(sum(h["sim"][k][3] for h in have if "sim" in h) / max(sum(h["F"][k]["cells"] for h in have if "sim" in h), 1)) for k in REG}
            frames = {k: [per_frame_similarity(h["sim_frames"][k]) for h in have if "sim_frames" in h] for k in REG}        # 另报：逐幅的相似度
            c["Q4_per_frame"] = {k: _quantiles([f[0] for f in frames[k]]) for k in REG}
            c["Q4_frames_with_energy"] = {k: r4(float(np.median([f[1] for f in frames[k]]))) if frames[k] else None for k in REG}
        if any("sim_null" in h for h in have):                           # 对照：与别的样本的理想参照的相似度
            c["Q4_null"] = {k: _quantiles([(from_sums(h["sim_null"][k]) or [None])[0] for h in have if "sim_null" in h]) for k in REG}
            c["Q4_above_null"] = {k: _boot_median_diff([((from_sums(h["sim"][k]) or [None])[0], (from_sums(h["sim_null"][k]) or [None])[0]) for h in have if "sim_null" in h]) for k in REG}
        c["flagged_share"] = r4(float(np.mean([any(k != "stability" for k in h["flags"]) for h in have])))
        c["flag_kinds"] = {k: int(sum(k in h["flags"] for h in have)) for k in sorted({k for h in have for k in h["flags"]})}
        c["misfit_median"] = r4(float(np.median([h["misfit"] for h in have])))
        c["quiet_excess_median"] = r4(float(np.median([h["quiet_excess"] for h in have if h.get("quiet_excess") is not None]))) if any(h.get("quiet_excess") is not None for h in have) else None
        c["healing_um"] = r4(float(np.median([h["healing_um"] for h in have])))
        c["cutoff_nm"] = r4(float(np.median([h["cutoff_nm"] for h in have])))
        # 门槛在三个区域上都算出来；哪些是判定、哪些只是另报，由 decide 按 JUDGED 分（14.4：Q4、Q5 只判窄桥内部）
        c["passes"] = {"Q3": {k: bool(c["Q3"][k]["value"] is not None and c["Q3"][k]["value"] >= LIMITS["interval"]) for k in REG}}
        c["borderline"] = {"Q3": {k: straddles(c["Q3"][k], LIMITS["interval"]) for k in REG}}
        c["per_sample_pass"] = {}
        qs = ("Q3", "Q4", "Q5") if "Q4" in c else ("Q3",)
        if "Q4" in c:
            lo, hi = LIMITS["amplitude"]
            c["passes"]["Q4"] = {k: bool(c["Q4"][k] is not None and c["Q4"][k]["median"] >= LIMITS["similarity"]) for k in REG}
            c["passes"]["Q5"] = {k: bool(c["Q5"][k] is not None and lo <= c["Q5"][k]["median"] <= hi) for k in REG}
            c["borderline"]["Q4"] = {k: straddles(c["Q4"][k], LIMITS["similarity"]) for k in REG}
            c["borderline"]["Q5"] = {k: straddles(c["Q5"][k], LIMITS["amplitude"]) for k in REG}
        for q in qs:                                                     # 另报：单个样本过门槛的占多少
            c["per_sample_pass"][q] = {}
            for k in REG:
                v = [sample_value(h, q, k) for h in have]
                v = [x for x in v if x is not None]
                c["per_sample_pass"][q][k] = r4(float(np.mean([sample_pass(q, x) for x in v]))) if v else None
        out["configs"][config] = c
    if all(name in out["configs"] and "Q3" in out["configs"][name] for name in HEALING_CONFIGS):      # 另报：三个热化长度下都过门槛的样本占多少
        joint = {}
        for q in ("Q3", "Q4", "Q5"):
            joint[q] = {}
            for k in REG:
                flags = []
                for r in ok:
                    v = [sample_value(r["configs"][name], q, k) if name in r.get("configs", {}) else None for name in HEALING_CONFIGS]
                    if all(x is not None for x in v):
                        flags.append(all(sample_pass(q, x) for x in v))
                joint[q][k] = r4(float(np.mean(flags))) if flags else None
        out["per_sample_joint"] = joint
    return out


def decide(cells):
    """14.4"怎么算读得对"的第 1 条：由主格定每种宽度下各个量读得对与否。cells：{格: {宽度: 汇总}}。
    判的是 VERDICT_KEYS 这几个（Q4、Q5 只判窄桥内部）；Q4、Q5 在别的区域按同样的门槛算出来的放在 reported_only 里，不是判定，不决定给不给。
    主格里失败的样本超过 FAIL_LIMIT（或者一个都没算出来）时这种宽度不判（14.6 第 11 条）。"""
    out = {}
    for w in WIDTHS:
        m = cells["main"][f"{w:g}"]
        samples = {"n": m["n"], "failed": m["failed"], "alignment_refused": m["alignment_refused"]}     # 失败的样本不进统计；个数写在判定旁边
        if "configs" not in m or m["failed"] > FAIL_LIMIT * m["n"]:
            # 不判：与什么上下限都算相容（宽度的范围取 0 到无穷大），所以有它在就什么都不给
            out[f"{w:g}"] = {**{k: STATUS[3] for k in VERDICT_KEYS}, "reported_only": {}, "above_null": {}, "borderline": {}, "width_range_K": [0.0, None], "samples": samples,
                             "note": "主格里失败的样本太多，不判"}
            continue
        c = m["configs"]

        def status(q, k):
            ok = [bool(c[name]["passes"].get(q, {}).get(k)) for name in HEALING_CONFIGS if name in c]
            return STATUS[0] if len(ok) == len(HEALING_CONFIGS) and all(ok) else STATUS[1] if ok and ok[0] else STATUS[2]

        d = {"Q1": STATUS[0] if m.get("Q1", {}).get("passes", {}).get("all") else STATUS[2], "Q2": STATUS[0] if m["Q2"]["passes"] else STATUS[2]}
        for q in ("Q3", "Q4", "Q5"):
            for k in JUDGED[q]:
                d[f"{q} {k}"] = status(q, k)
        d["reported_only"] = {f"{q} {k}": status(q, k) for q in ("Q4", "Q5") for k in REG if k not in JUDGED[q]}
        # 标记（不改上面的判定，14.6）：主配置下比对照好不好（差的自助法区间的下端大于 0）。
        # Q3 两种：第 2 步的最强一幅；这个区域里都报最常见的那一幅（"空间上有没有增量"）。Q4：别的样本的理想参照
        above = {}
        for k in REG:
            a3, am, a4 = (c["main"]["Q3"][k].get("above_step2") or {}), (c["main"]["Q3"][k].get("above_mode") or {}), ((c["main"].get("Q4_above_null") or {}).get(k) or {})
            above[f"Q3 {k}"] = None if a3.get("lo") is None else bool(a3["lo"] > 0)
            above[f"Q3 {k} spatial"] = None if am.get("lo") is None else bool(am["lo"] > 0)
            above[f"Q4 {k}"] = None if a4.get("lo") is None else bool(a4["lo"] > 0)
        d["above_null"] = above
        # 临界：判定用到的那几个数里，有一个的自助法 5%–95% 区间跨过门槛
        d["borderline"] = {"Q1": bool(m.get("Q1", {}).get("borderline")), "Q2": bool(m["Q2"].get("borderline"))}
        for q in ("Q3", "Q4", "Q5"):
            for k in REG:
                d["borderline"][f"{q} {k}"] = bool(any((c[name].get("borderline", {}).get(q) or {}).get(k) for name in HEALING_CONFIGS if name in c))
        centre = m["Q2"]["bridge centre"]
        d["width_range_K"] = [None if centre["truth_q10_infinite"] else centre["truth_q10_K"], None if centre["truth_q90_infinite"] else centre["truth_q90_K"]]   # None = 无穷大（量不出）
        d["samples"] = samples
        out[f"{w:g}"] = d
    return out


def compatible_widths(bracket, decision):
    """14.4 第 4 条：第 2 步窄桥中心的 [W_lo, W_hi] 与哪几种宽度相容。"""
    if not bracket.get("signal"):
        return []
    lo, hi = bracket["w_lo"], np.inf if bracket["w_hi"] is None else bracket["w_hi"]
    out = []
    for w, d in decision.items():
        a, b = (np.inf if v is None else v for v in d["width_range_K"])
        if max(lo, a) <= min(hi, b):
            out.append(w)
    return out


def given(decision, widths):
    """在所有相容的宽度下都读得对的量才给。返回 {量: 给不给}（只有 VERDICT_KEYS 这几个判定的量）。"""
    return {k: bool(widths) and all(decision[w].get(k) == STATUS[0] for w in widths) for k in VERDICT_KEYS}


def gate_statistics(rows, decision):
    """14.4 第 4 条在仿真集主格的每个样本上各做一次（另报）：第 2 步窄桥中心的上下限与哪几种宽度相容、按规则会给哪些量。
    rows：{宽度: 主格的各行}。各宽度下 W* 的 10%–90% 范围也是由这同一批样本定的。"""
    out = {}
    for w, rws in rows.items():
        ok = [r for r in rws if "failed" not in r]
        sets, hit, giv = {}, 0, {}
        for r in ok:
            c = compatible_widths(r["step2"]["points"]["bridge centre"], decision)
            key = "、".join(c) or "none"
            sets[key] = sets.get(key, 0) + 1
            hit += int(f"{w:g}" in c)
            for q, v in given(decision, c).items():
                giv[q] = giv.get(q, 0) + int(v)
        out[f"{w:g}"] = {"n": len(ok), "compatible_sets": dict(sorted(sets.items())), "includes_true_width": int(hit), "given": giv}
    return out


def read_json(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write_results(key, value):
    out = read_json(RESULTS, {"note": "由 scripts/run_m15.py 生成。全部是合成数据（SYNTHETIC）；采集条件、信号链、沟槽的参数是 ASSUMED（docs/assumptions.md 第 14 节）。没有真实数据。"})
    out[key] = value
    OUT_REP.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def _slug(name):
    return "".join(ch if ch.isalnum() else "_" for ch in name)


def code_fingerprint():
    """这份脚本、它用到的另外两份脚本和 src/boson 下全部代码的散列：代码动过，缓存就不再用。"""
    h = hashlib.sha256()
    for f in [Path(__file__).resolve(), ROOT / "scripts" / "run_m14.py", ROOT / "scripts" / "run_m6.py", ROOT / "scripts" / "import_daisy.py"] + sorted((ROOT / "src" / "boson").rglob("*.py")):
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def settings_fingerprint(cell, width):
    acq = ACQ[CELLS[cell][1]]
    items = [cell, CELLS[cell], dict(acq), m14.LEVELS[acq["level"]], {c: CONFIGS[c] for c in CONFIGS}, MODELS, list(POINTS.items()), BOX, list(SETS["emulation"]),
             list(T7), BANDS, BRIDGE_COLUMNS, LIMITS, ENERGY_SHARE, data_fingerprint(width), code_fingerprint()]
    return hashlib.sha256(json.dumps(items, sort_keys=True, default=float).encode()).hexdigest()[:16]


def stage_emulate(log=print):
    CACHE.mkdir(parents=True, exist_ok=True)
    n = SETS["emulation"][1]
    for w in WIDTHS:
        dataset("emulation", w, log)
    stamp, code = CACHE / "emulation_code.txt", code_fingerprint()
    if not RESUME or not stamp.exists() or stamp.read_text() != code:    # 不接着上次跑，或者代码动过：上次留下的各格的结果、理想参照、对齐都不用
        for f in CACHE.glob("*emulation*"):
            f.unlink()
    stamp.write_text(code)
    refs_present = lambda w, rws: all(ref_path("emulation", w, r["i"], wt).exists() for r in rws if "failed" not in r for wt in ("j2", "j1"))
    rows, t0 = {}, time.time()
    with Pool(4, initializer=_init, initargs=("emulation",), maxtasksperchild=12) as pool:
        for cell in CELLS:
            rows[cell] = {}
            for w in WIDTHS:
                path, mark = CACHE / f"emulation_{_slug(cell)}_w{w:g}.pkl", settings_fingerprint(cell, w)
                old = pickle.loads(path.read_bytes()) if RESUME and path.exists() else {}
                if old.get("fingerprint") == mark and (cell != "reference F0" or refs_present(w, old["rows"])):
                    rows[cell][w] = old["rows"]
                else:
                    rows[cell][w] = pool.map(_job, [(cell, w, i) for i in range(n)], chunksize=1)
                    path.write_bytes(pickle.dumps({"fingerprint": mark, "rows": rows[cell][w]}))
            s = {w: summarise(rows[cell][w]) for w in WIDTHS}
            q3 = " / ".join(str((((s[w].get("configs") or {}).get("main") or {}).get("Q3") or {}).get("bridge_core", {}).get("value")) for w in WIDTHS)
            log(f"{cell}：窄桥内部区间盖住真值 {q3}；失败 " + " / ".join(str(s[w]["failed"]) for w in WIDTHS) + f"（累计 {time.time() - t0:.0f} s）")
    cells = {cell: {f"{w:g}": summarise(rows[cell][w]) for w in WIDTHS} for cell in CELLS}
    decision = decide(cells)
    seeds = SETS["emulation"]
    write_results("emulation", {"settings": {"n": n, "seeds": [seeds[0], seeds[0] + n - 1], "scan_seed0": seeds[2], "phase_seed0": seeds[3], "temperatures_K": T7, "widths_K": WIDTHS,
                                             "models": MODELS, "pad_cells": PAD, "acquisition": ACQ, "cells": {k: list(v[:2]) + [list(v[2])] for k, v in CELLS.items()},
                                             "configs": CONFIGS, "limits": LIMITS, "points_um": {k: v * 1e6 for k, v in POINTS.items()}, "box_nm": BOX * 1e9,
                                             "bootstrap": {"seed": BOOT_SEED, "n": BOOT_N}, "tau_A": r4(TAU_A), "seconds": r4(time.time() - t0),
                                             "judged": {q: list(v) for q, v in JUDGED.items()}, "fail_limit": FAIL_LIMIT, "energy_share": ENERGY_SHARE,
                                             "dense_K": [DENSE[0], DENSE[-1], len(DENSE)], "code_fingerprint": code},
                                "cells": cells, "decision": decision, "gate": gate_statistics(rows["main"], decision)})
    log(f"读得对与否：{json.dumps(decision, ensure_ascii=False)}")


# ---------------------------------------------------------------- 规程用在一个文件夹上（替身数据；以后的真数据）
def protocol_from_folder(source, cfg, out, invert=False, scale=None, log=print):
    """规程第 1、2 步（invert=True 时加第 5 步的反演）用在一个实验室的文件夹上。cfg：import.yaml 的内容（字典）。
    返回 (能写成 JSON 的字典, {配置: analyze 的结果})。数组存在 out 里（.npy）。不读真值。"""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "import.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    setup, notes = import_daisy.import_folder(source, out / "imported", import_daisy.load_config(out / "import.yaml"), log=log)
    scan = ms.load_scan(out / "imported")
    Y, Yb = (ls.load_quadrature(out / "imported", scan) if all(it.get("quadrature") for it in setup["images"]) else (None, None))
    if isinstance(cfg.get("length_scale"), (list, tuple)):
        scale = None                                                    # load_scan 已经换成了实际的像素，align_scan 不再估比例
    scan2, shifts, info, geo = step1(scan, Y, Yb, scale=scale)
    s2, p = step2(scan2, shifts)
    report = {"label": scan.label, "source": str(Path(source).name), "import_notes": notes, "step1": info, "step2": s2,
              "main_configuration": {k: CONFIGS[k] for k in REPORT_CONFIGS}, "configs": {}}
    results = {}
    if invert:
        for config in REPORT_CONFIGS:
            res = analyse(scan2, shifts, config)
            results[config] = res
            report["configs"][config] = {**m14._info(res), "mode": res["mode"], "frames_summary": res.get("frames_summary"), "all_flags": list(res["flags"])}
            tag = _slug(config)
            np.save(out / f"sensitivity_{tag}.npy", res["w"].astype(np.float32))
            if "interval" in res:
                np.save(out / f"interval_low_{tag}.npy", res["interval"][0].astype(np.float32))
                np.save(out / f"interval_high_{tag}.npy", res["interval"][1].astype(np.float32))
                np.save(out / f"peak_frame_temperature_{tag}.npy", res["peak_frame_temperature"].astype(np.float32))
        g = results["main"]["grid"]
        np.savez_compressed(out / "grid.npz", U=g["U"], V=g["V"], mask=g["mask"], h=g["h"])
    (out / "protocol.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return report, results


def memory_path_check(sim, report, res_file):
    """核对导入（另报）：同一组扫描不写成实验室的文件、走仿真集那条路（labsim.write_folder 写成分析用的数据文件夹再读回，
    不经过 .asc、参数文件和导入脚本），与走文件得到的结果差多少。两条路的温度差在原始读数的舍入（3 位小数）上。"""
    scan, Y, Yb = m14.load(sim)
    scan2, shifts, info, _ = step1(scan, Y, Yb, b=report["step1"]["binning"])
    s2, _ = step2(scan2, shifts)
    res = analyse(scan2, shifts, "main")
    al_f, al_m = report["step1"]["alignment"], info["alignment"]
    values = lambda pts: np.array([[np.nan if v is None else v for v in pt["values"]] for pt in pts.values()], float)
    a, b = values(s2["points"]), values(report["step2"]["points"])
    out = {"scale_diff": float(np.abs(np.array(al_m["scale"]) - np.array(al_f["scale"])).max()),
           "shift_diff_px": float(np.abs(np.array(al_m["shifts_px"]) - np.array(al_f["shifts_px"])).max()),
           "phase_diff_deg": abs(wrap_deg(info["phase"]["common_deg"] - report["step1"]["phase"]["common_deg"])),
           "delay_diff_px": abs(info["delay"]["delay_px"] - report["step1"]["delay"]["delay_px"]),
           "temperature_diff_K": float(np.abs(np.asarray(scan2.temps, float) - np.asarray(report["step1"]["temperatures_K"], float)).max()),
           "points_rel_diff": float(np.nanmax(np.abs(a - b)) / np.nanmax(np.abs(b))), "sensitivity_rel_diff": None, "peak_frame_cells_differing": None,
           "grid_shapes": [list(res["w"].shape), list(res_file["w"].shape)]}
    if res["w"].shape == res_file["w"].shape:
        wa, wb = np.nan_to_num(res["w"]), np.nan_to_num(res_file["w"])
        pa, pb = res["peak_frame_temperature"], res_file["peak_frame_temperature"]
        both = np.isfinite(pa) & np.isfinite(pb)
        out["sensitivity_rel_diff"] = float(np.abs(wa - wb).max() / np.abs(wb).max())
        out["peak_frame_cells_differing"] = int(np.sum(np.isfinite(pa) != np.isfinite(pb)) + np.sum(np.abs(pa[both] - pb[both]) > 0.01))      # 相邻两幅图至少差 0.08 K
        out["peak_frame_cells"] = int(both.sum())
    return out


def _standin_job(job):
    width, = job
    group, i = "standin", 0
    _init(group)
    sim = simulate(i, width, "F1", "A1")
    name = f"standin_w{width:g}"
    root = STANDIN_DIR / name
    if root.exists():
        import shutil
        shutil.rmtree(root)
    write_daisy_full(root / "lab", sim)
    t0 = time.time()
    try:
        report, results = protocol_from_folder(root / "lab", import_config(sim), root / "out", invert=True, log=lambda s: None)   # 到这里为止不读真值
    except AlignmentRefused as exc:                                      # 规程在第 1 步就停下：照实报，不往下做
        return {"name": name, "width_K": width, "refused": str(exc)[:300]}
    seconds = time.time() - t0
    # ---- 以下是对答案：理想参照、真值
    CACHE.mkdir(parents=True, exist_ok=True)
    ideal = simulate(i, width, "F0", "ideal")
    scan, _, _ = m14.load(ideal)
    scan2, shifts, _, _ = step1(scan, b=ACQ["ideal"]["bin"], geo=truth_geometry(ideal, ACQ["ideal"]["bin"]))
    for config, weight in (("ideal", "j2"), ("ideal |j|", "j1")):
        save_ideal(analyse(scan2, shifts, config), i, width, weight)
    tr, d = sim["truth"], _W["data"][width]
    b = report["step1"]["binning"]
    al = report["step1"]["alignment"]
    check = {"scale_error": (np.array(al["scale"]) / np.array(tr["scale"]) - 1).tolist(),
             "shift_error_px": np.abs(np.array(al["shifts_px"]) - np.array(tr["shifts_px"]) / b).max(axis=1)[1:].tolist(),
             "phase_error_deg": wrap_deg(report["step1"]["phase"]["common_deg"] - phase_angle(group, width, i)),
             "delay_px": [report["step1"]["delay"]["delay_px"], tr["chain"]["delay_px"]],
             "sigma_over_expected": report["step2"]["noise"]["sigma"] / expected_sigma(tr, b, True), "points": {}, "configs": {}}
    dense = np.asarray(d["dense"], float)
    for n, (pname, pt) in enumerate(report["step2"]["points"].items()):
        truth_w = fwhm(dense, d["curves"][i][MODEL_NAMES.index("F1")][n])
        both, upper = covers(pt, truth_w)
        check["points"][pname] = {"truth_K": truth_w, "covered": both, "covered_upper": upper}
    for config, res in results.items():
        s = score(res, i, width, "j1" if "|j|" in config else "j2")
        check["configs"][config] = {"Q3": {k: (r4(s["F"][k]["inside"] / s["F"][k]["clear"]) if s["F"][k]["clear"] else None) for k in REG},
                                    "clear_share": {k: r4(s["F"][k]["clear"] / max(s["F"][k]["cells"], 1)) for k in REG},
                                    "Q4": {k: (r4(from_sums(s["sim"][k])[0]) if from_sums(s["sim"][k]) else None) for k in REG},
                                    "Q4_null": {k: (r4(from_sums(s["sim_null"][k])[0]) if "sim_null" in s and from_sums(s["sim_null"][k]) else None) for k in REG},
                                    "Q4_true": {k: (r4(from_sums(s["vs_true_sensitivity"][k])[0]) if from_sums(s["vs_true_sensitivity"][k]) else None) for k in REG},
                                    "Q3_null_best_frame": {k: (r4(max(s["F"][k]["null_inside"]) / s["F"][k]["clear"]) if s["F"][k]["clear"] else None) for k in REG},
                                    "Q3_null_step2": {k: (r4(step2_null({"step2": report["step2"], "configs": {config: s}}, config, k) / s["F"][k]["clear"]) if s["F"][k]["clear"] else None) for k in REG},
                                    "Q3_null_mode": {k: (r4(s["F"][k]["mode_inside"] / s["F"][k]["clear"]) if s["F"][k]["clear"] else None) for k in REG},
                                    "Q5": {k: (r4(from_sums(s["sim"][k])[1]) if from_sums(s["sim"][k]) else None) for k in REG}}
    check["memory_path"] = memory_path_check(sim, report, results["main"])
    # 画图用：真的 Tc、主配置的结果、理想参照（都取到主配置的网格上）
    res = results["main"]
    truth_tc, zone = m14._truth(res, i, width)
    ref = np.load(ref_path(group, width, i, "j2"))
    w_ref, ok, _ = resample(ref["w"], ref["U"], ref["V"], np.asarray(res["grid"]["U"], float), np.asarray(res["grid"]["V"], float))
    np.savez_compressed(root / "figure_data.npz", U=res["grid"]["U"], V=res["grid"]["V"], mask=res["grid"]["mask"], truth_tc=truth_tc, zone=zone,
                        peak=res["peak_frame_temperature"], low=res["interval"][0], high=res["interval"][1], w=res["w"], w_ref=np.where(ok, w_ref, np.nan), temps=np.asarray(res["temps"]),
                        dense=dense, curves=d["curves"][i][MODEL_NAMES.index("F1")])
    return {"name": name, "width_K": width, "seconds": seconds, "report": report, "check": check}


def stage_standin(log=print):
    em = read_json(RESULTS, {}).get("emulation")
    if not em:
        raise SystemExit("先跑 emulate：替身数据上给哪些量，要由仿真集定")
    decision = em["decision"]
    for w in WIDTHS:
        dataset("standin", w, log)
    with Pool(3) as pool:
        rows = pool.map(_standin_job, [(w,) for w in WIDTHS], chunksize=1)
    out = {}
    for r in rows:
        seeds, scan0, phase0 = sample_seeds("standin", r["width_K"])
        r["seeds"] = {"sample": int(seeds[0]), "scan": int(scan0), "phase": int(phase0)}
        out[r["name"]] = r
        if "refused" in r:
            log(f"{r['name']}：对齐被拒绝（{r['refused']}），规程在第 1 步停下，什么量也不给")
            continue
        centre = r["report"]["step2"]["points"]["bridge centre"]
        widths = compatible_widths(centre, decision)
        r["compatible_widths"] = widths
        r["given"] = given(decision, widths)
        log(f"{r['name']}：第 2 步窄桥中心的上下限 {centre.get('w_lo')}–{centre.get('w_hi')} K，相容的宽度 {widths}；给的量 {[k for k, v in r['given'].items() if v]}")
    write_results("standin", json.loads(json.dumps(out, default=float)))


# ---------------------------------------------------------------- 表格
ZH = {"read": "读得对", "depends on healing length": "靠假设的热化长度", "not read": "读不对", "not judged": "不判（失败的样本太多）"}
ZH_REPORTED = {"read": "三个热化长度下都过门槛", "depends on healing length": "只在 0.86 μm 下过门槛", "not read": "不过门槛"}
REG_ZH = {"bridge_core": "窄桥内部", "bridge_ends": "窄桥两端", "taper": "展宽段"}


def name_of(k):
    """判定的键（"Q3 bridge_core"）→ 表里的写法。"""
    return k if " " not in k else f"{k.split()[0]} {REG_ZH[k.split()[1]]}"


def stage_tables(log=print):
    res = read_json(RESULTS, {})
    em, sd = res.get("emulation"), res.get("standin")
    lines = []
    P = lines.append
    P("# M15 的表格（由 `scripts/run_m15.py tables` 生成）")
    P("")
    P("全部是合成数据（SYNTHETIC）；采集条件、信号链、沟槽的参数是 ASSUMED（`docs/assumptions.md` 第 14 节）。没有真实数据。"
      "正演和反演出自同一套模型，表里的数只在这个前提下成立。没有另外说明时，一格里的三个数依次是局部转变宽度 0.02 / 0.3 / 1.0 K。")
    W = [f"{w:g}" for w in WIDTHS]
    tri = lambda f: " / ".join("—" if f(w) is None else str(f(w)) for w in W)
    pct = lambda x: None if x is None else f"{100 * x:.0f}%"
    f2 = lambda x: None if x is None else f"{x:.2f}"
    f3 = lambda x: None if x is None else f"{x:.3f}"
    ratio = lambda v: None if not v or v.get("value") is None else f"{100 * v['value']:.0f}% [{100 * v['lo']:.0f}–{100 * v['hi']:.0f}]"                 # 合计的比例［自助法 5%–95%］
    med = lambda v, f=f2: None if not v or v.get("median") is None else f"{f(v['median'])} [{f(v['lo'])}–{f(v['hi'])}]"                                # 中位数［中位数的自助法 5%–95%］
    medq = lambda v: None if not v or v.get("median") is None else f"{v['median']:.2f} [{v['lo']:.2f}–{v['hi']:.2f}] ({v['q10']:.2f}–{v['q90']:.2f})"    # 另加各样本的 10%–90% 分位
    pcm = lambda v, d=2: None if not v or v.get("median") is None else f"{100 * v['median']:.{d}f}% [{100 * v['lo']:.{d}f}–{100 * v['hi']:.{d}f}]"
    per_sample = lambda v: None if not v else f"{100 * v['median']:.0f}% ({100 * v['q10']:.0f}–{100 * v['q90']:.0f})"
    diff = lambda v, pc: None if not v or v.get("value") is None else (f"{100 * v['value']:+.0f} [{100 * v['lo']:+.0f}–{100 * v['hi']:+.0f}]" if pc else f"{v['value']:+.3f} [{v['lo']:+.3f}–{v['hi']:+.3f}]")
    reg3 = lambda f: "；".join(f"{REG_ZH[k]} " + tri(lambda w, k=k: f(w, k)) for k in REG)
    if em:
        cells = em["cells"]
        conf = lambda cell, w, config: (cells[cell][w].get("configs") or {}).get(config) or {}
        P("")
        P("方括号里是对样本做自助法的 5%–95%（种子 2026，2000 次）；圆括号里是各样本的 10%–90% 分位。每格 " + str(em["settings"]["n"]) + " 个样本。")
        P("")
        P("## 表 1　定位和处理（Q1；要对齐的各格）")
        P("")
        P("比例是拿交给分析的器件尺寸当尺子量的；这里交给分析的尺寸与生成数据的尺寸正好相等，针尖半径也给的是真值。真数据上比例的误差主要来自尺寸（M13：尺寸整体偏 5% 时约 3%，线宽单独错 20 nm 时横向约 5%），这张表不反映。"
          "三种宽度、main / model right / outer larger 三格共用同一批形貌的对齐（14.6 第 5 条），比例和位移的数相同。")
        P("")
        P("| 格 | 比例误差的中位数 | 位移误差不超过 0.2 个像素的帧 | 位移误差的中位数（像素） | 相位角误差的中位数（度）、最大 | 延迟的相对误差的中位数 | 对齐被拒绝 | 对齐报警的样本 | 噪声的估计 / 预期 | 信号最大值 / 噪声 | 四条门槛都过 |")
        P("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for cell in cells:
            if not any("Q1" in cells[cell][w] for w in W):
                continue
            q = lambda w, k: (cells[cell][w].get("Q1") or {}).get(k)
            nz = lambda w, k: (cells[cell][w].get("noise") or {}).get(k)
            P(f"| {cell} | {tri(lambda w: pcm(q(w, 'scale_error')))} | {tri(lambda w: ratio(q(w, 'shift_within')))} | {tri(lambda w: f3(q(w, 'shift_error_px_median')))} | "
              f"{tri(lambda w: None if q(w, 'phase_error') is None else med(q(w, 'phase_error')) + '、' + f2(q(w, 'phase_error_max_deg')))} | "
              f"{tri(lambda w: pcm(q(w, 'delay_error'), 0))} | {tri(lambda w: cells[cell][w]['alignment_refused'])} | "
              f"{tri(lambda w: q(w, 'alignment_flagged'))} | {tri(lambda w: f2(nz(w, 'sigma_over_expected_median')))} | {tri(lambda w: None if nz(w, 'max_over_sigma_median') is None else round(nz(w, 'max_over_sigma_median')))} | "
              f"{tri(lambda w: None if q(w, 'passes') is None else ('是' if q(w, 'passes')['all'] else '否'))} |")
        P("")
        P("## 表 2　响应在温度上的宽度（Q2；第 2 步，不反演）")
        P("")
        P("真值 W* 是没有噪声的信号在密的温度表（5.0–11.0 K）上的半高全宽。上限没有（高于半高的各幅到了七个温度的头）时，\"盖住\"只检验了下限；下限本来就不严格（14.3）。"
          "\"上下限都有限\"是上限有、真值也量得出的样本数。")
        P("")
        P("| 格 | 点 | 上下限盖住真值的样本 | 只看上限 | 有上限的样本数 | 上下限都有限的样本数 | 上限的中位数 (K) | 下限的中位数 (K) | 真值的中位数 (K) | 真值量不出的样本数 | 没有信号的样本数 | 单峰的比例 |")
        P("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for cell in ("main", "model right", "outer larger", "harder", "coarse"):
            for name in POINTS:
                q = lambda w, k: cells[cell][w]["Q2"][name].get(k) if "Q2" in cells[cell][w] else None
                P(f"| {cell} | {name} | {tri(lambda w: ratio(q(w, 'covered')))} | {tri(lambda w: pct(q(w, 'covered_upper_share')))} | {tri(lambda w: q(w, 'upper_limit_finite'))} | {tri(lambda w: q(w, 'both_finite'))} | "
                  f"{tri(lambda w: f2(q(w, 'w_hi_median_K')))} | {tri(lambda w: f2(q(w, 'w_lo_median_K')))} | {tri(lambda w: f3(q(w, 'truth_median_K')))} | {tri(lambda w: q(w, 'truth_not_measurable'))} | "
                  f"{tri(lambda w: None if q(w, 'n') is None else q(w, 'n') - q(w, 'with_signal'))} | {tri(lambda w: pct(q(w, 'unimodal_share')))} |")
        for q_name, title in (("Q3", "转变温度落在哪两幅图之间（Q3）：有区间的格点里真的 Tc 在区间里的比例（各样本合计）。三个区域都判，门槛 90%"),
                              ("Q4", "逐幅灵敏度图的图样（Q4）：与理想参照的相似度，各样本的中位数。只判窄桥内部（门槛 0.9），别的区域另报"),
                              ("Q5", "灵敏度的大小（Q5）：相对理想参照的幅度比，各样本的中位数。只判窄桥内部（0.8–1.25），别的区域另报")):
            P("")
            P(f"## 表 {3 + ('Q3', 'Q4', 'Q5').index(q_name)}　{title}")
            P("")
            P("| 格 | 配置 | 窄桥内部 | 窄桥两端 | 展宽段 |")
            P("| --- | --- | --- | --- | --- |")
            for cell in cells:
                for config in cells[cell][W[0]].get("configs", {}):
                    if q_name not in conf(cell, W[0], config):
                        continue
                    show = lambda w, k: (ratio if q_name == "Q3" else medq)(conf(cell, w, config).get(q_name, {}).get(k))
                    P(f"| {cell} | {config} | " + " | ".join(tri(lambda w, k=k: show(w, k)) for k in REG) + " |")
        P("")
        P("## 表 6　对照：不看空间位置能得到多少（主配置；看正式结果之前加的，不改判据，见 14.6）")
        P("")
        P("Q3 的对照都在\"有区间的格点\"上算。第 2 步的最强一幅：每个格点都报第 2 步（不反演）里信号最强的那幅图（窄桥用窄桥中心的点，展宽段两侧各用 u = ∓1.0 μm 的点；不用真值）。"
          "只报一幅：每个样本的这个区域里，所有格点都报反演结果里最常见的那一幅（不用真值；实际比它好，才说明各格点报得不一样这件事带来了信息）。"
          "都报同一幅：所有样本、所有格点报同一幅图，事后取最有利的一幅（用了真值）。每个样本各报一幅：每个样本各自取最有利的一幅（用了真值，是\"只报一幅\"的上限）。"
          "Q4 的对照：拿别的样本的理想参照来比（reference F0 一格不算）。")
        P("")
        P("| 格 | 区域 | Q3 实际 | 对照：第 2 步的最强一幅 | 实际 − 第 2 步 | 对照：只报一幅 | 实际 − 只报一幅 | 报的不是最常见那一幅的格点：占多少、其中盖住的、要是也报最常见的那一幅能盖住的 | 都报同一幅 | 每个样本各报一幅 | "
          "最强一幅的温度的误差 (mK)：实际、都报同一幅、下限 | Q4 实际 | Q4 与别的样本的参照 | Q4 实际 − 对照 |")
        P("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for cell in cells:
            if "Q3" not in conf(cell, W[0], "main"):
                continue
            for k in REG:
                q3 = lambda w, key: (conf(cell, w, "main").get("Q3") or {}).get(k, {}).get(key)
                q4 = lambda w, key: ((conf(cell, w, "main").get(key) or {}).get(k) or {}).get("median")
                rm = lambda w: None if q3(w, "peak_frame_rmse_mK") is None else "、".join(f"{q3(w, key):.0f}" for key in ("peak_frame_rmse_mK", "null_same_frame_rmse_mK", "nearest_frame_floor_mK"))
                off = lambda w: None if q3(w, "off_mode_share") is None else "、".join("—" if q3(w, key) is None else pct(q3(w, key)) for key in ("off_mode_share", "off_mode_covered", "off_mode_covered_if_mode"))
                P(f"| {cell} | {REG_ZH[k]} | {tri(lambda w: pct(q3(w, 'value')))} | {tri(lambda w: pct(q3(w, 'null_step2')))} | {tri(lambda w: diff(q3(w, 'above_step2'), True))} | "
                  f"{tri(lambda w: pct(q3(w, 'null_mode')))} | {tri(lambda w: diff(q3(w, 'above_mode'), True))} | {tri(off)} | "
                  f"{tri(lambda w: pct(q3(w, 'null_same_frame')))} | {tri(lambda w: pct(q3(w, 'null_per_sample_frame')))} | {tri(rm)} | "
                  f"{tri(lambda w: f2(q4(w, 'Q4')))} | {tri(lambda w: f2(q4(w, 'Q4_null')))} | {tri(lambda w: diff((conf(cell, w, 'main').get('Q4_above_null') or {}).get(k), False))} |")
        P("")
        P("## 表 7　另报：报警、没解释掉的信号、有区间的格点")
        P("")
        P("| 格 | 配置 | 报警的样本 | 报警的种类（样本数） | 没解释掉的信号的中位数 | 衬底像素上的起伏 / 噪声 | 有区间的格点（窄桥内部） | 相对差（窄桥内部） | Q3 逐样本的比例：中位数（10%–90% 分位）（窄桥内部） |")
        P("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for cell in cells:
            for config in cells[cell][W[0]].get("configs", {}):
                c = lambda w: conf(cell, w, config)
                if "Q3" not in c(W[0]):
                    continue
                P(f"| {cell} | {config} | {tri(lambda w: pct(c(w).get('flagged_share')))} | {tri(lambda w: json.dumps(c(w).get('flag_kinds', {}), ensure_ascii=False))} | {tri(lambda w: f3(c(w).get('misfit_median')))} | "
                  f"{tri(lambda w: f2(c(w).get('quiet_excess_median')) if (c(w).get('quiet_excess_median') or 0) < 100 else '很大')} | {tri(lambda w: pct(c(w)['Q3']['bridge_core']['clear_share']) if 'Q3' in c(w) else None)} | "
                  f"{tri(lambda w: f2(((c(w).get('relative_difference') or {}).get('bridge_core') or {}).get('median')))} | "
                  f"{tri(lambda w: per_sample(((c(w).get('Q3') or {}).get('bridge_core') or {}).get('per_sample')))} |")
        P("")
        P("## 表 8　轮廓外的信号（窄桥中段的列，轴线上信号最强的那幅图；带里的平均 / 轴线上的平均；各样本的中位数）")
        P("")
        P("三条带离轮廓 0–0.25（沟槽，含紧贴轮廓的像素）、0.25–0.45、0.45–0.9 μm。每条扫描线上有各自的偏移和慢漂移，所以看近的两条带各自减去最远的一条；"
          "每格两个数是 +v / −v 两侧。细网格的真值没有像素的平均；同样像素下无噪声的值见 reference 各行。")
        P("")
        P("| 格 | 宽度 (K) | 量到的：最近的带 − 最远的带 | 量到的：中间的带 − 最远的带 | 细网格的真值：最近 − 最远 | 细网格的真值：中间 − 最远 | 量到的最远的带 | 真值最远的带 |")
        P("| --- | --- | --- | --- | --- | --- | --- | --- |")
        two = lambda o, key, j: " / ".join("—" if o.get(f"{key} {side}") is None else f"{o[f'{key} {side}'][j]:.4f}" for side in ("+v minus far", "-v minus far"))
        far = lambda o, key: " / ".join("—" if o.get(f"{key} {side}") is None else f"{o[f'{key} {side}'][2]:.4f}" for side in ("+v", "-v"))
        for cell in cells:
            for w in W:
                o = cells[cell][w].get("outside") or {}
                if o:
                    P(f"| {cell} | {w} | {two(o, 'measured', 0)} | {two(o, 'measured', 1)} | {two(o, 'truth', 0)} | {two(o, 'truth', 1)} | {far(o, 'measured')} | {far(o, 'truth')} |")
        P("")
        P("## 表 9　读得对与否（14.4 第 1 条；由主格定；只在正演和反演出自同一套模型的前提下成立）")
        P("")
        P("\"读得对\"说的是 " + str(em["settings"]["n"]) + " 个样本合计的比例或中位数过门槛，不是说单个数据集读对了：单个数据集过门槛的机会见表 11。三种宽度用的是同一批 Tc 图和同一批扫描的随机数，各宽度、各配置之间是成对的，不是互相独立的重复。"
          "分号后面是标记（14.6，不改判定）。临界：判定用到的数里有一个的自助法区间跨过门槛。Q3 两个标记：与\"每个格点都报第 2 步的最强一幅\"比；与\"这个区域里只报最常见的那一幅\"比（空间上有没有增量）。"
          "Q4 的标记：与别的样本的理想参照比。差的自助法区间的下端大于 0 才记作\"好\"。"
          "Q5 按第 1 条事先就能断定不会是\"读得对\"：幅度随给定的热化长度近似成比例。")
        P("")
        dec = em["decision"]
        P("| 量 | " + " | ".join(f"宽度 {w} K" for w in W) + " |")
        P("| --- | " + " | ".join("---" for _ in W) + " |")

        def marks(w, k):
            d, out = dec[w], []
            if (d.get("borderline") or {}).get(k):
                out.append("临界")
            a = d.get("above_null") or {}
            if a.get(k) is not None:
                out.append(("比第 2 步的对照好" if a[k] else "不比第 2 步的对照好") if k.startswith("Q3") else ("比对照好" if a[k] else "不比对照好"))
            if a.get(f"{k} spatial") is not None:
                out.append("空间上有增量" if a[f"{k} spatial"] else "空间上没有增量")
            return "".join("；" + x for x in out)
        for k in VERDICT_KEYS:
            P(f"| {name_of(k)} | " + " | ".join(ZH.get(dec[w].get(k), str(dec[w].get(k))) + marks(w, k) for w in W) + " |")
        P("| 窄桥中心的半高全宽 W* 的 10%–90% 范围 (K；— 是量不出) | " + " | ".join("–".join("—" if v is None else f"{v:.2f}" for v in dec[w]["width_range_K"]) for w in W) + " |")
        P("| 主格的样本：总数、失败的、其中对齐被拒绝的 | " + " | ".join("、".join(str(dec[w]["samples"][key]) for key in ("n", "failed", "alignment_refused")) for w in W) + " |")
        P("")
        P("另报的区域（不是判定，不决定给不给；按同样的门槛和同样的三个热化长度）：")
        P("")
        P("| 量 | " + " | ".join(f"宽度 {w} K" for w in W) + " |")
        P("| --- | " + " | ".join("---" for _ in W) + " |")
        for k in sorted({k for w in W for k in (dec[w].get("reported_only") or {})}):
            P(f"| {name_of(k)} | " + " | ".join(ZH_REPORTED.get((dec[w].get("reported_only") or {}).get(k), "—") + marks(w, k) for w in W) + " |")
        P("")
        P("失败的样本不进上面各表的统计。失败的样本数（含对齐被拒绝的）：" + "；".join(f"{cell} " + tri(lambda w: cells[cell][w]["failed"]) for cell in cells)
          + "。其中对齐被拒绝的：" + "；".join(f"{cell} " + tri(lambda w: cells[cell][w]["alignment_refused"]) for cell in cells) + "。")
        P("")
        P("每格每个样本的计算时间（秒，中位数）：" + "；".join(f"{cell} " + tri(lambda w: round(cells[cell][w]["seconds_per_sample"], 1)) for cell in cells))
        P("")
        P("## 表 10　另报：灵敏度图与真的单元灵敏度比；Q4、Q5 不含薄膜边缘的格点时；逐幅的相似度（都不是判据）")
        P("")
        P("真的单元灵敏度 w̃ 按器件坐标取最近的细格点（三种正向模型的 w̃ 相同，差别在热怎么扩散）。理想参照 R 是 reference F0 一格的 ideal、ideal |j| 两行：它与真值的相似度是方法本身的分辨。"
          "\"不含边缘\"是只用周围四个参照格点都在薄膜里的格点。逐幅的相似度：参照的能量占 10% 以上的各幅各自算相似度再平均；后面是这样的幅数。"
          "各列是各样本的中位数；每个区域三个数是三种宽度。")
        P("")
        P("| 格 | 配置 | 与真的灵敏度的相似度 | 相对真的灵敏度的幅度比 | Q4 不含边缘 | Q5 不含边缘 | 参加 Q4 比较的格点 / 区域的格点 | 逐幅的相似度 | 能量占 10% 以上的幅数 |")
        P("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        mdn = lambda cell, w, config, key, k: ((conf(cell, w, config).get(key) or {}).get(k) or {}).get("median")
        for cell in cells:
            for config in cells[cell][W[0]].get("configs", {}):
                share = lambda w, k: pct((conf(cell, w, config).get("cells_compared_share") or {}).get(k))
                nfr = lambda w, k: (conf(cell, w, config).get("Q4_frames_with_energy") or {}).get(k)
                P(f"| {cell} | {config} | {reg3(lambda w, k: f2(mdn(cell, w, config, 'similarity_to_true_sensitivity', k)))} | {reg3(lambda w, k: f2(mdn(cell, w, config, 'amplitude_to_true_sensitivity', k)))} | "
                  f"{reg3(lambda w, k: f2(mdn(cell, w, config, 'Q4_interior', k)))} | {reg3(lambda w, k: f2(mdn(cell, w, config, 'Q5_interior', k)))} | {reg3(share)} | "
                  f"{reg3(lambda w, k: f2(mdn(cell, w, config, 'Q4_per_frame', k)))} | {reg3(nfr)} |")
        P("")
        P("## 表 11　另报：单个数据集过门槛的机会（各样本各自算，过门槛的样本占多少）")
        P("")
        P("真数据只有一组。这里把每个样本当成一组数据：它自己的 Q3（区间盖住真值的比例 ≥ 90%）、Q4（相似度 ≥ 0.9）、Q5（幅度比在 0.8–1.25）过不过。\"三个热化长度都过\"是同一个样本在 0.86、0.5、1.27 μm 下都过。")
        P("")
        P("| 格 | 配置 | Q3 | Q4 | Q5 |")
        P("| --- | --- | --- | --- | --- |")
        for cell in cells:
            for config in cells[cell][W[0]].get("configs", {}):
                psp = lambda w, q, k: pct(((conf(cell, w, config).get("per_sample_pass") or {}).get(q) or {}).get(k))
                if "per_sample_pass" not in conf(cell, W[0], config):
                    continue
                P(f"| {cell} | {config} | " + " | ".join(reg3(lambda w, k, q=q: psp(w, q, k)) for q in ("Q3", "Q4", "Q5")) + " |")
            joint = lambda w, q, k: pct((((cells[cell][w].get("per_sample_joint") or {}).get(q)) or {}).get(k))
            if cells[cell][W[0]].get("per_sample_joint"):
                P(f"| {cell} | 三个热化长度都过 | " + " | ".join(reg3(lambda w, k, q=q: joint(w, q, k)) for q in ("Q3", "Q4", "Q5")) + " |")
        gate = em.get("gate") or {}
        if gate:
            P("")
            P("## 表 12　另报：14.4 第 4 条在仿真集主格的每个样本上各做一次")
            P("")
            P("每个样本按它自己第 2 步窄桥中心的上下限，看与哪几种宽度相容、按规则会给哪些量（样本数）。各宽度下 W* 的范围也是由这同一批样本定的。"
              "相容只是说在仿真过的三种宽度里没有被排除；没有仿真过的宽度（例如 0.05–0.1 K）排除不了，也没有判定可用。")
            P("")
            P("| 真的宽度 (K) | 样本数 | 相容的宽度里有真的那一种 | 相容的宽度的各种组合（样本数） | 按规则会给的量（样本数） |")
            P("| --- | --- | --- | --- | --- |")
            for w in W:
                g = gate.get(w) or {}
                P(f"| {w} | {g.get('n')} | {g.get('includes_true_width')} | {'；'.join(f'{k}：{v}' for k, v in (g.get('compatible_sets') or {}).items())} | "
                  f"{'；'.join(f'{name_of(k)} {v}' for k, v in (g.get('given') or {}).items() if v) or '没有'} |")
    if sd:
        P("")
        P("## 表 13　替身数据（当作真数据走一遍；出完结果再与真值比）")
        P("")
        P("三套替身数据与主格同分布（F1 × A1），热化长度（0.862 μm）与主配置给的（0.86 μm）几乎相同：它们只能说明从实验室格式的文件到结果这条路走得通，再加三次抽样；不能检验热化长度给错、模型不符时的情形。"
          "比例后面的 ± 只是拟合的不确定度，不含器件尺寸不准带来的系统误差（见表 1 的说明）。")
        P("")
        P("| 替身 | 第 1 步：比例（两个方向）± 拟合的不确定度 | 相位角（度） | 延迟（合并前的像素） | 噪声 σ、逐行偏移 / σ | 信号最大值 / 噪声 | 第 2 步窄桥中心：最强的一幅、高于半高的各幅、上下限 (K) | 相容的宽度 | 按规则给的量 | 主配置的报警 |")
        P("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for name, r in sd.items():
            if "refused" in r:
                P(f"| {name} | 对齐被拒绝：{r['refused']} | | | | | | | 没有 | |")
                continue
            s1, s2 = r["report"]["step1"], r["report"]["step2"]
            c = s2["points"]["bridge centre"]
            al = s1["alignment"]
            rf = s2["noise"]["row_fraction"]
            hi_txt = "无上限" if c.get("w_hi") is None else f"{c['w_hi']:.2f}"
            P(f"| {name} | {al['scale'][0]:.3f}, {al['scale'][1]:.3f} ± {al['scale_sigma'][0]:.3f}, {al['scale_sigma'][1]:.3f} | {s1['phase']['common_deg']:.2f} | {s1['delay']['delay_px']:.2f} | "
              f"{s2['noise']['sigma']:.3g}、{'—' if rf is None else f'{rf:.2f}'} | {s2['max_over_sigma']:.0f} | "
              f"{c.get('peak_temperature_K'):.2f} K；第 {c.get('frames_above_half')} 幅；{c.get('w_lo'):.2f}–{hi_txt} | {'、'.join(r['compatible_widths']) or '没有'} | "
              f"{'、'.join(name_of(k) for k, v in r['given'].items() if v) or '没有'} | {'、'.join(r['report']['configs']['main']['flags']) or '没有'} |")
        P("")
        P("对答案（替身数据的真值）。Q3：有区间的格点里真的 Tc 在区间里的比例（括号里两个对照：每个格点都报第 2 步里信号最强的那幅图；这个区域里只报最常见的那一幅）；"
          "Q4：相似度（括号里是与别的样本的参照比）；Q5：幅度比；最后一列是灵敏度图与真的单元灵敏度的相似度（另报）。三个数是窄桥内部 / 窄桥两端 / 展宽段。")
        P("")
        P("| 替身 | 比例误差 | 位移误差（像素，最大） | 相位角误差（度） | 延迟：估计 / 真值 | 噪声的估计 / 预期 | 窄桥中心宽度的真值 (K)、盖住与否 | 配置 | Q3 | Q4 | Q5 | 与真的灵敏度的相似度 |")
        P("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        val = lambda x, pc: "—" if x is None else (f"{100 * x:.0f}%" if pc else f"{x:.2f}")
        for name, r in sd.items():
            if "refused" in r:
                continue
            ck = r["check"]
            pt = ck["points"]["bridge centre"]
            for n, (config, c) in enumerate(ck["configs"].items()):
                head = (f"{name} | {100 * max(abs(v) for v in ck['scale_error']):.2f}% | {max(ck['shift_error_px']):.2f} | {ck['phase_error_deg']:.2f} | {ck['delay_px'][0]:.2f} / {ck['delay_px'][1]:.2f} | "
                        f"{ck['sigma_over_expected']:.2f} | {'量不出' if pt['truth_K'] is None else round(pt['truth_K'], 3)}，{'盖住' if pt['covered'] else '没盖住'}") if n == 0 else " | | | | | | "
                q3 = " / ".join(f"{val(c['Q3'][k], True)} ({val(c['Q3_null_step2'][k], True)}；{val(c['Q3_null_mode'][k], True)})" for k in REG)
                q4 = " / ".join(f"{val(c['Q4'][k], False)} ({val(c['Q4_null'][k], False)})" for k in REG)
                P(f"| {head} | {config} | {q3} | {q4} | " + " / ".join(val(c["Q5"][k], False) for k in REG) + " | " + " / ".join(val(c["Q4_true"][k], False) for k in REG) + " |")
        P("")
        P("同一组替身数据不写成实验室的文件、走仿真集那条路（写成数据文件夹再读回）得到的结果，与走文件这条路的差（应当接近 0；核对导入用）：")
        P("")
        P("| 替身 | 比例之差 | 位移之差（像素，最大） | 相位角之差（度） | 延迟之差（像素） | 第 2 步各点信号之差 / 最大值 | 主配置的灵敏度图之差 / 最大值 | 最强一幅不同的格点数 |")
        P("| --- | --- | --- | --- | --- | --- | --- | --- |")
        g3 = lambda x: "—" if x is None else f"{x:.2g}"
        for name, r in sd.items():
            mp = (r.get("check") or {}).get("memory_path")
            if mp:
                P(f"| {name} | {g3(mp.get('scale_diff'))} | {g3(mp.get('shift_diff_px'))} | {g3(mp.get('phase_diff_deg'))} | {g3(mp.get('delay_diff_px'))} | {g3(mp.get('points_rel_diff'))} | "
                  f"{g3(mp.get('sensitivity_rel_diff'))} | {mp.get('peak_frame_cells_differing')} |")
    text = "\n".join(lines) + "\n"
    OUT_REP.mkdir(parents=True, exist_ok=True)
    (OUT_REP / "m15_tables.md").write_text(text, encoding="utf-8")
    log(text)


# ---------------------------------------------------------------- 真数据的入口
def stage_lab(log=print):
    import argparse
    ap = argparse.ArgumentParser(description="规程第 1、2 步（加 --invert 才做反演）用在一个实验室的文件夹上")
    ap.add_argument("stage")
    ap.add_argument("source")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--invert", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    report, results = protocol_from_folder(a.source, cfg, a.out, invert=a.invert, log=log)
    s1, s2 = report["step1"], report["step2"]
    log(f"标签 {report['label']}；{s1['frames']} 幅，温度 {s1['temperatures_K']}")
    log(f"对齐：比例 {s1['alignment']['scale']}（± {s1['alignment']['scale_sigma']}），报警 {s1['alignment']['flags']}")
    for name, pt in s2["points"].items():
        log(f"{name}：最强的一幅 {pt.get('peak_temperature_K')} K，宽度的上下限 {pt.get('w_lo')}–{'无上限' if pt.get('w_hi') is None else pt.get('w_hi')} K，单峰 {pt.get('unimodal')}")
    em = read_json(ROOT / "reports" / "phase4" / "m15_results.json", {}).get("emulation")
    if a.invert and em:
        widths = compatible_widths(s2["points"]["bridge centre"], em["decision"])
        log(f"与仿真集相容的宽度：{widths}；按仿真集可以给的量：{[k for k, v in given(em['decision'], widths).items() if v]}")
        log("注意：（1）相容只是说在仿真过的三种宽度（0.02、0.3、1.0 K）里没有被排除；没有仿真过的宽度（例如 0.05–0.1 K）排除不了，也没有判定可用。")
        log("（2）仿真集是按假设的采集条件跑的；真数据的条件（像素、温度、噪声、时间常数、漂移）不同，就要按量到的条件重跑仿真以后再判。")
        log("（3）仿真集的正演和反演出自同一套模型，交给分析的器件尺寸和针尖半径是真值；真数据上这些都不成立。")
    log(f"结果写在 {a.out}")


def main():
    log = print
    stages = {"data": stage_data, "emulate": stage_emulate, "standin": stage_standin, "tables": stage_tables, "lab": stage_lab}
    if STAGE == "figure":
        import m15_figures
        m15_figures.main(read_json(RESULTS, {}), OUT_FIG, STANDIN_DIR, log)
    elif STAGE == "all":
        for name in ("data", "emulate", "standin"):
            stages[name](log)
        import m15_figures
        m15_figures.main(read_json(RESULTS, {}), OUT_FIG, STANDIN_DIR, log)
        stage_tables(lambda s: None)
    elif STAGE in stages:
        stages[STAGE](log)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()

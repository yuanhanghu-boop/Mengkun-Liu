"""M10：沟槽和轮廓外的膜能解释多少（第三阶段第一个里程碑，推导和闸门）。

做三件事（`docs/phase3_plan.md` 的 M10 第一步）：
  1. 在垂直于沟槽的截面上解热方程（`boson.trench`），给出"热从轮廓外的膜过沟槽到器件"的比例，并在事先定的
     参数范围里扫描；
  2. 把预测与数字化的 Fig. 2(a) 上量到的三样东西比（窄桥旁边轮廓外的水平、信号边缘多出的宽度、远处的本底），
     图上的值用截断正态拟合，不确定度用相关、被截断的噪声仿真给；按事先定的判据给出闸门的结论；
  3. 用已有的数核对几种别的说法。

数据是数字化的论文图（digitized），只作定性判断；沟槽和衬底的参数全部 ASSUMED。

用法：
    python scripts/run_m10.py gate      # 约 2 分钟；要先有 data/fig2a/ 和 reports/m9_results.json
    python scripts/run_m10.py layer     # 第二步（闸门过了才做）：二维的预测；每个子进程约 5 GB 内存，不要同时跑别的分析
    python scripts/run_m10.py tables > reports/m10_tables.md
    python scripts/run_m10.py figure
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from boson import trench as tr  # noqa: E402

RESULTS = ROOT / "reports" / "m10_results.json"
M9_RESULTS = ROOT / "reports" / "m9_results.json"
FIGURE = ROOT / "figures" / "m10_trench.png"

# ---- 器件和薄膜（项目里已有的取值，ASSUMED）
BRIDGE_WIDTH = 0.2e-6                       # 窄桥宽度按项目的取值 0.2 μm（图上画的是 0.195 μm）；虚线轮廓的边缘在 ±0.1 μm
TIP_RADIUS = 20e-9
FILMS = {                                   # 名字: (h_sub W/(m²K), 热化长度 m)；面内热导 κd = h·L²
    "paper_film (M2-M5)": (1.0e5, 1.268e-6),
    "M6-M8 film": (2.0e5, 0.862e-6),
}
KAPPA_OX = 0.1                              # W/(m·K)，非晶 SiO₂ 在 5–10 K；ASSUMED（arXiv:2101.07071 转引）
G1_MAX = 6.1e5                              # W/(m²K)：界面热导的上限，取声子失配的 Kapitza 热导 4Σ_K·T³（Σ_K = 300 W/(K⁴m²)，8 K；
#                                             arXiv:2101.07071，别的金属与 SiO₂ 的值）。h_sub、氧化层厚度的组合推出的界面热导超过它就不自洽，去掉
# ---- 事先定的"说得通的范围"（docs/phase3_plan.md；M10 里不改）
TRENCH_WIDTHS = (0.1e-6, 0.2e-6, 0.3e-6, 0.4e-6)
OXIDE_THICKNESSES = (100e-9, 300e-9, 500e-9)
OUTER_FACTORS = (1.0, 0.3)
OUTLINE_READINGS = ("film edge", "trench centre line")
BASELINE = {"trench": 0.2e-6, "t_ox": 300e-9, "outer": 1.0, "film": "paper_film (M2-M5)", "outline": "film edge"}
# ---- 不在说得通的范围里、单独列出的情形
RESIDUALS = (0.04, 0.10)                    # 沟槽里残留 2 / 5 nm 的 Nb（按与薄膜相同的电阻率，是上限）
KAPPA_OX_FACTORS = (0.5, 2.0)               # 氧化层导热率的敏感性（只作参考）
BOTTOM_CONDUCTANCES = (1.0e6, 5.0e5, 3.0e5)  # W/(m²K)：氧化层与硅之间的界面热导。设计稿的模型里没有这一项（底面直接等温），评审指出后加的补充扫描；
#                                             ASSUMED，与薄膜/SiO₂ 界面同量级。总热导仍是 h_sub
# ---- 与图比较的窗口（看结果之前定；与 M9 的 beside_bridge 一致）
BRIDGE_COLUMNS = 0.5e-6                     # |u| 小于它的列算窄桥中段
BEYOND = (0.45e-6, 0.90e-6)                 # 离（按各幅图的偏移挪过的）虚线轮廓边缘这么远：再往外的水平
IN_TRENCH = (0.10e-6, 0.30e-6)              # 同上：沟槽所在的地方
FAR_OUTSIDE = 0.45e-6                       # 离轮廓这么远以外算远处（M9 的定义）
TAPER_U = (1.5e-6, 2.3e-6)                  # 展宽段：|u| 在这个范围、轮廓以内
# ---- 第二步：在 Fig. 2(a) 的几何上做二维的预测。每种薄膜一次 M9 主配置的分析（只改热化长度），再套上几组沟槽参数
LAYER_CASES = (   # (薄膜, ((名字, 沟槽宽, 氧化层厚, 外侧导热, 氧化层与硅之间的界面热导), ...))
    ("paper_film (M2-M5)", (
        ("baseline", 0.2e-6, 300e-9, 1.0, np.inf),
        ("upper end of the plausible range", 0.1e-6, 500e-9, 0.3, np.inf),
        ("trench 0.3 um, oxide 500 nm, outer x0.3", 0.3e-6, 500e-9, 0.3, np.inf),
        ("trench 0.4 um, oxide 500 nm, outer x0.3", 0.4e-6, 500e-9, 0.3, np.inf),
        ("trench 0.3 um, oxide 500 nm", 0.3e-6, 500e-9, 1.0, np.inf),
        ("trench 0.3 um, oxide 300 nm, oxide-silicon interface 3e5", 0.3e-6, 300e-9, 1.0, 3.0e5),
    )),
    ("M6-M8 film", (
        ("baseline trench and oxide", 0.2e-6, 300e-9, 1.0, np.inf),
        ("upper end for this film", 0.1e-6, 300e-9, 0.3, np.inf),
        ("trench 0.3 um, oxide 300 nm, outer x0.3", 0.3e-6, 300e-9, 0.3, np.inf),
    )),
)
N_SIM = 400                                 # 估计不确定度用的噪声仿真次数
TESTABLE_SE = 2.0                           # 图上的值离零不到这么多个标准误差就算检验不了
GATE_FRACTION = 0.5                         # 闸门：预测（说得通的范围的上端）达到图上的值的这个比例
EXPLAIN_FACTOR = 2.0                        # "能解释"：预测与图上的值相差不超过这个倍数


def r4(x):
    return None if x is None or not np.isfinite(x) else float(f"{x:.4g}")


def r4s(a):
    return [r4(x) for x in np.asarray(a, float).ravel()]


def film_sheet(name):
    h, healing = FILMS[name]
    return h, h * healing**2


def consistent(h, t_ox, kappa_ox, h_bottom=np.inf):
    """h_sub、氧化层和底面的界面推出的薄膜一侧的界面热导是不是正的、而且不超过 Kapitza 热导的上限。"""
    r = 1.0 / h - t_ox / kappa_ox - 1.0 / h_bottom
    return r > 0 and 1.0 / r <= G1_MAX


# ---------------------------------------------------------------- 1 截面上的模型
def bridge_profile(trench, t_ox, outer, film, outline, residual=0.0, kappa_ox=KAPPA_OX, tip=TIP_RADIUS, dx=5e-9, h_bottom=np.inf):
    """过窄桥的截面上，信号随针尖位置的剖面（除以针尖在窄桥中央时的信号）。

    outline = "film edge"：虚线轮廓就是膜的边缘，窄桥宽 0.2 μm。"trench centre line"：虚线是沟槽的中线，膜的边缘
    在虚线以内半个沟槽宽度处（窄桥比画的窄一个沟槽宽度；不到 50 nm 时这个读法不成立，返回 None）。
    返回 (离虚线轮廓边缘的距离 d，剖面，窄桥的实际宽度)。
    """
    h, sheet = film_sheet(film)
    width = BRIDGE_WIDTH if outline == "film edge" else BRIDGE_WIDTH - trench
    if width < 50e-9 or not consistent(h, t_ox, kappa_ox, h_bottom):
        return None
    try:
        sec = tr.bridge_section(width, trench, t_ox, sheet, h, kappa_ox, outer_factor=outer, residual=residual, h_bottom=h_bottom, dx=dx, dz=dx)
    except ValueError:
        return None
    d = np.arange(-0.1e-6, 1.6e-6 + 1e-12, 5e-9)
    x = 0.5 * BRIDGE_WIDTH + d                       # 针尖的位置；虚线轮廓的边缘在 x = 0.1 μm
    s = sec.signal(np.concatenate([[0.0], x]), tip)
    return d, s[1:] / s[0], width


def profile_numbers(d, s):
    """剖面上与图比较的几个数：再往外的水平、沟槽处的最小值和位置、信号的边缘比轮廓多出的宽度。"""
    beyond = (d >= BEYOND[0]) & (d <= BEYOND[1])
    in_trench = (d >= IN_TRENCH[0]) & (d <= IN_TRENCH[1])
    gap = (d >= 0.1e-6) & (d <= 0.45e-6)
    i = int(np.argmin(np.where(gap, s, np.inf)))
    base = float(np.median(s[(d >= 0.2e-6) & (d <= 0.35e-6)]))          # M9 的边缘定义：峰值与那一侧本底（0.2–0.35 μm）的中点
    half = 0.5 * (1.0 + base)
    inner = d < 0.2e-6
    j = int(np.nonzero(inner & (s >= half))[0].max())
    edge = d[j] + (s[j] - half) / (s[j] - s[j + 1]) * (d[j + 1] - d[j])
    return {"level_beyond": float(s[beyond].mean()), "level_in_trench": float(s[in_trench].mean()), "minimum": float(s[i]), "minimum_at_nm": float(d[i] * 1e9), "edge_beyond_outline_nm": float(edge * 1e9)}


def lead_numbers(trench, t_ox, outer, film, residual=0.0, kappa_ox=KAPPA_OX, tip=TIP_RADIUS, dx=5e-9, h_bottom=np.inf):
    """过宽引线边缘的截面：针尖在轮廓外时的信号，除以针尖在器件的膜上（离边缘很远）时的信号。

    返回 (紧靠沟槽外侧的比例，离膜的边缘 0.45–1.2 μm 的平均比例，两端口导纳)。
    """
    h, sheet = film_sheet(film)
    if not consistent(h, t_ox, kappa_ox, h_bottom):
        return None
    try:
        sec = tr.lead_section(trench, t_ox, sheet, h, kappa_ox, outer_factor=outer, residual=residual, h_bottom=h_bottom, dx=dx, dz=dx)
    except ValueError:
        return None
    far = np.arange(0.45e-6, 1.2e-6 + 1e-12, 25e-9)
    s = sec.signal(np.concatenate([[1.0e-6, -trench - 3 * tip], -far]), tip)
    a = int(np.argmin(np.abs(sec.x - (-trench - 0.5 * sec.dx.min()))))    # 外侧膜紧靠沟槽的一列
    b = int(np.argmin(np.abs(sec.x - 0.5 * sec.dx.min())))                 # 器件的膜紧靠沟槽的一列
    return float(s[1] / s[0]), float(s[2:].mean() / s[0]), sec.two_port(a, b)


def stage_model(log=print):
    out = {"what": "沟槽截面上的热学模型（boson.trench）：薄膜 + 界面热阻 + 二维氧化层 + 等温的硅；线源。全部参数 ASSUMED",
           "kappa_ox_W_per_mK": KAPPA_OX, "interface_conductance_maximum": G1_MAX, "tip_radius_nm": TIP_RADIUS * 1e9, "bridge_width_nm": BRIDGE_WIDTH * 1e9,
           "films": {k: {"h_sub": v[0], "healing_um": v[1] * 1e6, "sheet_W_per_K": r4(v[0] * v[1] ** 2)} for k, v in FILMS.items()}}
    b = BASELINE
    # 核对：一整片膜的衰减长度、氧化层里的衰减长度、能量守恒、网格
    h, sheet = film_sheet(b["film"])
    whole = tr.CrossSection([tr.Segment(-1.0, 1.0, sheet)], b["t_ox"], KAPPA_OX, h, tr.graded_grid(9e-6, 1.6e-6, 5e-9), 5e-9)
    q = np.zeros(len(whole.x)); q[int(np.argmin(np.abs(whole.x)))] = 1.0
    film, oxide = whole.solve(q)
    ia, ib = int(np.argmin(np.abs(whole.x - 0.5e-6))), int(np.argmin(np.abs(whole.x - 1.5e-6)))
    spot = tr.CrossSection([tr.Segment(-25e-9, 25e-9, sheet)], b["t_ox"], KAPPA_OX, h, tr.graded_grid(4e-6, 1.6e-6, 5e-9), 5e-9)
    q2 = np.zeros(len(spot.x)); q2[int(np.argmin(np.abs(spot.x)))] = 1.0
    _, ox2 = spot.solve(q2)
    ja, jb = int(np.argmin(np.abs(spot.x - 0.6e-6))), int(np.argmin(np.abs(spot.x - 1.2e-6)))
    checks = {"uniform_film_decay_length_um": r4((whole.x[ib] - whole.x[ia]) / np.log(film[ia] / film[ib]) * 1e6),
              "healing_length_um": r4(np.sqrt(sheet / h) * 1e6), "energy_in_over_out": r4(whole.heat_to_sink(oxide)),
              "oxide_decay_length_nm": r4((spot.x[jb] - spot.x[ja]) / np.log(ox2[0, ja] / ox2[0, jb]) * 1e9),
              "oxide_decay_length_analytic_nm": r4(tr.slab_decay_length(b["t_ox"]) * 1e9)}
    conv = []
    for dx in (10e-9, 5e-9, 2.5e-9):
        d, s, _ = bridge_profile(b["trench"], b["t_ox"], b["outer"], b["film"], b["outline"], dx=dx)
        near, far, _ = lead_numbers(b["trench"], b["t_ox"], b["outer"], b["film"], dx=dx)
        conv.append({"dx_nm": dx * 1e9, "bridge_level_beyond": r4(profile_numbers(d, s)["level_beyond"]), "lead_fraction_next_to_trench": r4(near), "lead_fraction_far": r4(far)})
    checks["grid_convergence"] = conv
    out["checks"] = checks
    log(f"  核对：一整片膜的衰减长度 {checks['uniform_film_decay_length_um']} μm（公式 {checks['healing_length_um']}），"
        f"氧化层 {checks['oxide_decay_length_nm']} nm（解析 {checks['oxide_decay_length_analytic_nm']}），能量 {checks['energy_in_over_out']}")

    # 说得通的范围里的扫描
    sweep, raw = [], {}
    for trench, t_ox, outer, film, outline in itertools.product(TRENCH_WIDTHS, OXIDE_THICKNESSES, OUTER_FACTORS, FILMS, OUTLINE_READINGS):
        got = bridge_profile(trench, t_ox, outer, film, outline)
        lead = lead_numbers(trench, t_ox, outer, film)
        if got is None or lead is None:
            continue
        d, s, width = got
        row = {"trench_um": r4(trench * 1e6), "t_ox_nm": r4(t_ox * 1e9), "outer_factor": outer, "film": film, "outline": outline, "bridge_width_nm": r4(width * 1e9),
               "interface_conductance": r4(tr.interface_conductance(FILMS[film][0], t_ox, KAPPA_OX))}
        raw[len(sweep)] = (trench, t_ox, outer, film, outline)
        row.update({k: r4(v) for k, v in profile_numbers(d, s).items()})
        row.update({"lead_fraction_next_to_trench": r4(lead[0]), "lead_fraction_far": r4(lead[1])})
        sweep.append(row)
    out["sweep"] = sweep
    is_base = lambda r: (abs(r["trench_um"] - b["trench"] * 1e6) < 1e-9 and abs(r["t_ox_nm"] - b["t_ox"] * 1e9) < 1e-9 and r["outer_factor"] == b["outer"]
                         and r["film"] == b["film"] and r["outline"] == b["outline"])
    base = next(r for r in sweep if is_base(r))
    out["baseline"] = base
    out["plausible_range"] = {k: {"baseline": base[k], "minimum": r4(min(r[k] for r in sweep)), "maximum": r4(max(r[k] for r in sweep)),
                                  "maximum_at": {q: r for q, r in max(sweep, key=lambda r: r[k]).items() if q in ("trench_um", "t_ox_nm", "outer_factor", "film", "outline")}}
                              for k in ("level_beyond", "edge_beyond_outline_nm", "lead_fraction_next_to_trench", "lead_fraction_far")}
    log(f"  扫描 {len(sweep)} 组：窄桥旁边再往外的水平（相对窄桥峰值）基准 {base['level_beyond']}，范围 "
        f"{out['plausible_range']['level_beyond']['minimum']}–{out['plausible_range']['level_beyond']['maximum']}")
    # 基准下的剖面（画图用）和几条对照的剖面
    d, s, _ = bridge_profile(b["trench"], b["t_ox"], b["outer"], b["film"], b["outline"])
    dt, st, _ = bridge_profile(*raw[max(range(len(sweep)), key=lambda i: sweep[i]["level_beyond"])])
    out["profiles"] = {"d_nm": r4s(d * 1e9), "baseline": r4s(s), "plausible_maximum": r4s(st)}
    # 残留的 Nb、氧化层导热率：不在说得通的范围里，单独列
    extra = []
    for residual in RESIDUALS:
        dr, sr, _ = bridge_profile(b["trench"], b["t_ox"], b["outer"], b["film"], b["outline"], residual=residual)
        lead = lead_numbers(b["trench"], b["t_ox"], b["outer"], b["film"], residual=residual)
        extra.append({"case": f"residual Nb, sheet x {residual}", **{k: r4(v) for k, v in profile_numbers(dr, sr).items()}, "lead_fraction_next_to_trench": r4(lead[0]), "lead_fraction_far": r4(lead[1])})
        if residual == max(RESIDUALS):
            out["profiles"]["residual_5nm"] = r4s(sr)
    for factor in KAPPA_OX_FACTORS:
        got = bridge_profile(b["trench"], b["t_ox"], b["outer"], b["film"], b["outline"], kappa_ox=KAPPA_OX * factor)
        lead = lead_numbers(b["trench"], b["t_ox"], b["outer"], b["film"], kappa_ox=KAPPA_OX * factor)
        if got is None or lead is None:
            extra.append({"case": f"kappa_ox x {factor}", "note": "氧化层的热导已经不大于 h_sub，取不出界面热导"})
            continue
        extra.append({"case": f"kappa_ox x {factor}", **{k: r4(v) for k, v in profile_numbers(got[0], got[1]).items()}, "lead_fraction_next_to_trench": r4(lead[0]), "lead_fraction_far": r4(lead[1])})
    for h_bottom in BOTTOM_CONDUCTANCES:
        got = bridge_profile(b["trench"], b["t_ox"], b["outer"], b["film"], b["outline"], h_bottom=h_bottom)
        lead = lead_numbers(b["trench"], b["t_ox"], b["outer"], b["film"], h_bottom=h_bottom)
        extra.append({"case": f"oxide-silicon interface {h_bottom:.0e} W/(m2K)", **{k: r4(v) for k, v in profile_numbers(got[0], got[1]).items()}, "lead_fraction_next_to_trench": r4(lead[0]), "lead_fraction_far": r4(lead[1])})
    out["outside_plausible_range"] = extra
    # 补充扫描：氧化层与硅之间有界面热阻（设计稿的模型里没有；只算"虚线 = 膜的边缘"）
    bottom = []
    for h_bottom, trench, t_ox, outer, film in itertools.product(BOTTOM_CONDUCTANCES, TRENCH_WIDTHS, OXIDE_THICKNESSES, OUTER_FACTORS, FILMS):
        got = bridge_profile(trench, t_ox, outer, film, "film edge", h_bottom=h_bottom)
        if got is None:
            continue
        row = {"h_bottom": h_bottom, "trench_um": r4(trench * 1e6), "t_ox_nm": r4(t_ox * 1e9), "outer_factor": outer, "film": film, "outline": "film edge",
               "interface_conductance": r4(tr.interface_conductance(FILMS[film][0], t_ox, KAPPA_OX, h_bottom))}
        row.update({k: r4(v) for k, v in profile_numbers(got[0], got[1]).items()})
        bottom.append(row)
    out["sweep_with_bottom_interface"] = bottom
    log(f"  补充扫描（氧化层与硅之间有界面热阻）{len(bottom)} 组：再往外的水平最大 {max(r['level_beyond'] for r in bottom):.4f}")
    # 针尖核更大、边缘吸收更强：只改针尖核，看信号的边缘挪多少
    edge = []
    for label, kw in (("tip radius 20 nm", {}), ("tip radius 40 nm", {"tip": 40e-9}), ("tip radius 60 nm", {"tip": 60e-9})):
        dd, ss, _ = bridge_profile(b["trench"], b["t_ox"], b["outer"], b["film"], b["outline"], **kw)
        edge.append({"case": label, "edge_beyond_outline_nm": r4(profile_numbers(dd, ss)["edge_beyond_outline_nm"])})
    out["edge_position_vs_tip"] = edge
    # 两端口导纳（留给第二步用；只给基准薄膜）
    ports = []
    h, sheet = film_sheet(b["film"])
    for trench, t_ox in itertools.product(TRENCH_WIDTHS, OXIDE_THICKNESSES):
        near, far, y = lead_numbers(trench, t_ox, 1.0, b["film"])
        ports.append({"trench_um": r4(trench * 1e6), "t_ox_nm": r4(t_ox * 1e9), "fraction_next_to_trench_2d": r4(near),
                      "cross_conductance_W_per_mK": r4(-y[0, 1]), "outer_edge_admittance_W_per_mK": r4(y[0, 0] + y[0, 1]), "device_edge_admittance_W_per_mK": r4(y[1, 1] + y[0, 1]),
                      "fin_admittance_W_per_mK": r4(np.sqrt(sheet * h))})
    out["two_port"] = {"what": "引线边缘的截面，基准薄膜：外侧膜紧靠沟槽处的热源传到器件的份额（相对同样的热源放在器件的膜上）；"
                               "两个膜边缘之间的两端口导纳（−Y12 是跨沟槽的等效热导；Y11 + Y12 是一侧的膜对浴的等效导纳，含边缘处氧化层的漏热）", "rows": ports}
    return out


# ---------------------------------------------------------------- 2 图上的三样东西
def beside_bridge_window(f, offsets, k, sign, lo, hi):
    """第 k 幅图里窄桥中段旁边的像素：离按这幅图的偏移挪过的虚线轮廓边缘 lo–hi，sign 是哪一侧。"""
    cols = np.abs(f.u) < BRIDGE_COLUMNS
    edge = float(np.mean(f.e_hi[cols] if sign > 0 else f.e_lo[cols])) + offsets[k]
    dist = sign * (f.v - edge)
    return ((dist >= lo) & (dist <= hi))[:, None] & cols[None, :] & f.valid[k]


def stage_data(model, seed=10, log=print):
    import run_m9 as m9
    from scipy.ndimage import distance_transform_edt

    f = m9.load()
    m9r = json.loads(M9_RESULTS.read_text())["simple"]
    rng = np.random.default_rng(seed)
    n = len(f.temps)
    offsets = np.array(m9r["frame_offset_nm"]["values"]) * 1e-9
    noise = m9r["noise"]
    cols = np.abs(f.u) < BRIDGE_COLUMNS
    far = f.outside > FAR_OUTSIDE

    window = lambda k, sign, lo, hi: beside_bridge_window(f, offsets, k, sign, lo, hi)

    def fit_with_error(k, select, fields):
        """截断正态拟合的平均值，和它在"同样大小的相关噪声、同样的截断和量化"下的标准差。fields：这幅图的若干份单位方差的相关噪声。"""
        vals = f.data[k][select]
        mu, sigma, zero = m9.censored_normal_fit(vals)
        if not np.isfinite(mu):
            return {"pixels": int(select.sum()), "zero_fraction": r4(zero), "fit_mean_nA": None, "standard_error_nA": None, "z": None}, np.full(len(fields), np.nan)
        sims = np.array([m9.censored_normal_fit(m9.digitize_like(mu + sigma * z, 0.0, f.valid[k])[select])[0] for z in fields])
        se = float(np.nanstd(sims)) if np.isfinite(sims).sum() > N_SIM // 2 else np.nan
        return {"pixels": int(select.sum()), "zero_fraction": r4(zero), "raw_mean_nA": r4(vals.mean()), "fit_mean_nA": r4(mu), "fit_sigma_nA": r4(sigma),
                "standard_error_nA": r4(se), "z": r4(mu / se) if np.isfinite(se) and se > 0 else None,
                # 截断点由 0.1 nA 改取 0.3、0.5 nA 时的平均值（数字化时插值过，0.1–0.4 nA 的值一部分其实是白色）
                "fit_mean_censored_at_0p3_0p5_nA": [r4(m9.censored_normal_fit(vals, c)[0]) for c in (0.3, 0.5)]}, sims

    frames = []
    t0 = time.time()
    for k in range(n):
        peak = m9r["beside_bridge"]["frames"][k]["bridge_peak_nA"]
        inside = f.mask & f.valid[k]
        taper = inside & (np.abs(f.U) >= TAPER_U[0]) & (np.abs(f.U) <= TAPER_U[1])
        row = {"T_K": r4(f.temps[k]), "bridge_peak_nA": peak, "taper_mean_nA": r4(f.data[k][taper].mean()), "inside_outline_mean_nA": r4(f.data[k][inside].mean()),
               "frame_offset_nm": r4(offsets[k] * 1e9)}
        fields = [m9.correlated_noise(f.mask.shape, noise["latent_correlation_x"][k], noise["latent_correlation_y"][k], rng) for _ in range(N_SIM)]
        to_hidden = distance_transform_edt(f.valid[k]) * f.h          # 离"被别的面板或标注遮住的像素"多远
        for name, sign in (("minus_v", -1), ("plus_v", +1)):
            side = (f.V < 0) if sign < 0 else (f.V > 0)
            far_sel = far & side & f.valid[k]
            beyond, sims_b = fit_with_error(k, window(k, sign, *BEYOND), fields)
            gap, sims_g = fit_with_error(k, window(k, sign, *IN_TRENCH), fields)
            rise = {"difference_nA": None, "standard_error_nA": None, "z": None}
            if beyond["fit_mean_nA"] is not None and gap["fit_mean_nA"] is not None:
                # "再往外"减"沟槽处"：两个窗口用的是同一批噪声场，差的标准差直接从成对的仿真里算（不受整幅图零点的影响）
                both = np.isfinite(sims_b) & np.isfinite(sims_g)
                se = float(np.std(sims_b[both] - sims_g[both])) if both.sum() > N_SIM // 2 else np.nan
                diff = beyond["fit_mean_nA"] - gap["fit_mean_nA"]
                rise = {"difference_nA": r4(diff), "standard_error_nA": r4(se), "z": r4(diff / se) if np.isfinite(se) and se > 0 else None}
            row[name] = {"beside_bridge_beyond": beyond, "beside_bridge_in_trench": gap, "beyond_minus_in_trench": rise,
                         "far": fit_with_error(k, far_sel, fields)[0],
                         # 远处的像素按离被遮住的像素的远近分开（看本底是不是集中在遮挡的边上）
                         "far_near_hidden_pixels": fit_with_error(k, far_sel & (to_hidden <= 0.1e-6), fields)[0],
                         "far_away_from_hidden_pixels": fit_with_error(k, far_sel & (to_hidden >= 0.2e-6), fields)[0]}
        frames.append(row)
        log(f"  {f.temps[k]:.2f} K：窄桥旁边再往外 −v {row['minus_v']['beside_bridge_beyond']['fit_mean_nA']} ± {row['minus_v']['beside_bridge_beyond']['standard_error_nA']}，"
            f"+v {row['plus_v']['beside_bridge_beyond']['fit_mean_nA']} ± {row['plus_v']['beside_bridge_beyond']['standard_error_nA']} nA（{time.time() - t0:.0f} s）")
    out = {"what": "数字化的 Fig. 2(a)（digitized）上的量：截断正态拟合的平均值（截断以前的值），不确定度是同样的拟合在"
                   f"相关、被截断、量化的噪声仿真上的标准差（{N_SIM} 次）。窗口：窄桥中段 |u| < {BRIDGE_COLUMNS * 1e6} μm，离按各幅图的偏移挪过的虚线轮廓边缘 "
                   f"{BEYOND[0] * 1e6}–{BEYOND[1] * 1e6} μm（再往外）和 {IN_TRENCH[0] * 1e6}–{IN_TRENCH[1] * 1e6} μm（沟槽处）；far：离轮廓 {FAR_OUTSIDE * 1e6} μm 以外",
           "frames": frames}
    # 信号边缘多出的宽度（M9 已量）
    def widening(t, reg):                                          # M9 的图里离散超过 25 nm 的格子不画（量不准），这里同样去掉
        r = m9r["edges"]["frames"][f"{t:.2f}"]["regions"][reg]
        ok = all(r.get(k) is not None and r[k] <= 25.0 for k in ("offset_err_nm", "widening_err_nm"))
        return r["widening_per_side_nm"] if ok else None

    out["edge_widening_nm"] = {reg: [widening(t, reg) for t in f.temps[:-1]] for reg in ("bridge", "right end", "right neck", "left neck", "left far taper", "right far taper")}
    # 没有信号的 8.48 K 那幅图上同样的拟合给多少：当作"零点"的参考
    last = frames[-1]
    out["zero_level_from_8p48K_nA"] = {"what": "8.48 K 那幅图没有信号，同样的窗口、同样的拟合给出的平均值；它不是零，说明拟合的零点有这么大的系统偏差（或色标的零点有偏移）",
                                       "values": [last[s_][w]["fit_mean_nA"] for s_ in ("minus_v", "plus_v") for w in ("beside_bridge_beyond", "far")]}
    # 远处的本底跟着什么走（描述性的：只有六七个点）
    T = [fr["T_K"] for fr in frames]
    track = {"T_K": T, "far_minus_v_nA": [fr["minus_v"]["far"]["fit_mean_nA"] for fr in frames], "far_plus_v_nA": [fr["plus_v"]["far"]["fit_mean_nA"] for fr in frames],
             "bridge_peak_nA": [fr["bridge_peak_nA"] for fr in frames], "taper_mean_nA": [fr["taper_mean_nA"] for fr in frames],
             "inside_outline_mean_nA": [fr["inside_outline_mean_nA"] for fr in frames]}
    y = np.array(track["far_minus_v_nA"][:-1], float)
    track["correlation_of_far_minus_v_with"] = {k: r4(np.corrcoef(y, np.array(track[k][:-1], float))[0, 1]) for k in ("bridge_peak_nA", "taper_mean_nA", "inside_outline_mean_nA")}
    track["what"] = "−v 一侧远处的本底与窄桥峰值、展宽段的平均信号、轮廓以内的平均信号的相关系数（6.70–8.33 K 六幅；只是描述）"
    out["far_background_tracks"] = track
    return out


def stage_verdict(model, data):
    """按事先定的判据给结论。预测 = 模型的比例 × 同一幅图的窄桥峰值（a）或相邻器件的信号（c）。"""
    rng = model["plausible_range"]
    shaped = lambda r: r["level_in_trench"] < 0.5 * r["level_beyond"]              # 模型里"暗带对"：沟槽处比再往外低一半以上
    keys = ("trench_um", "t_ox_nm", "outer_factor", "film", "outline")
    last = data["frames"][-1]                                                     # 8.48 K：没有信号，当零点的参考

    def matching(sweep, value, peak):
        """大小在两倍以内的参数组，和其中暗带也对的。"""
        lo, hi = value / EXPLAIN_FACTOR, value * EXPLAIN_FACTOR
        size = [r for r in sweep if lo <= r["level_beyond"] * peak <= hi]
        return size, [r for r in size if shaped(r)]

    rows = []
    for fr in data["frames"][:-1]:                                  # 8.48 K 没有信号
        for side in ("minus_v", "plus_v"):
            obs, gap, rise_ = fr[side]["beside_bridge_beyond"], fr[side]["beside_bridge_in_trench"], fr[side]["beyond_minus_in_trench"]
            peak = fr["bridge_peak_nA"]
            row = {"T_K": fr["T_K"], "side": side, "observed_nA": obs["fit_mean_nA"], "standard_error_nA": obs["standard_error_nA"], "z": obs["z"],
                   "in_trench_nA": gap["fit_mean_nA"], "in_trench_standard_error_nA": gap["standard_error_nA"],
                   "beyond_minus_in_trench_nA": rise_["difference_nA"], "beyond_minus_in_trench_z": rise_["z"],
                   "predicted_baseline_nA": r4(rng["level_beyond"]["baseline"] * peak), "predicted_maximum_nA": r4(rng["level_beyond"]["maximum"] * peak),
                   "predicted_maximum_with_dark_gap_nA": r4(max(r["level_beyond"] for r in model["sweep"] if shaped(r)) * peak)}
            testable = obs["z"] is not None and obs["z"] >= TESTABLE_SE
            row["testable"] = bool(testable)
            if testable:
                rise = rise_["z"] is not None and rise_["z"] >= TESTABLE_SE
                row["minimum_then_rise_seen"] = bool(rise)
                row["passes_gate"] = bool(row["predicted_maximum_nA"] >= GATE_FRACTION * obs["fit_mean_nA"])
                size, sets = matching(model["sweep"], obs["fit_mean_nA"], peak)
                row["parameter_sets_right_size"], row["parameter_sets_right_size_and_shape"] = len(size), len(sets)
                row["explained"] = bool(rise and sets)
                row["ratio_needed"] = r4(obs["fit_mean_nA"] / peak)
                if sets:
                    row["explaining_sets"] = [{k: r[k] for k in keys} for r in sets]
                # 零点的敏感性：把图上的值减去没有信号的 8.48 K 那幅图上同一窗口的拟合值（它是负的）
                zero = last[side]["beside_bridge_beyond"]["fit_mean_nA"]
                corrected = obs["fit_mean_nA"] - zero
                row["observed_zero_corrected_nA"] = r4(corrected)
                size0, sets0 = matching(model["sweep"], corrected, peak)
                row["zero_corrected_sets_right_size_and_shape"] = len(sets0)
                row["explained_zero_corrected"] = bool(rise and sets0)
                # 补充扫描：氧化层与硅之间有界面热阻
                sizeb, setsb = matching(model["sweep_with_bottom_interface"], obs["fit_mean_nA"], peak)
                sizeb0, setsb0 = matching(model["sweep_with_bottom_interface"], corrected, peak)
                row["bottom_interface_sets_right_size_and_shape"] = len(setsb)
                row["bottom_interface_zero_corrected_sets_right_size_and_shape"] = len(setsb0)
                row["bottom_interface_explaining_sets"] = [{**{k: r[k] for k in keys}, "h_bottom": r["h_bottom"]} for r in setsb]
            rows.append(row)
    a = {"what": "(a) 窄桥旁边、轮廓以外再往外的水平。预测 = 模型的比例 × 同一幅图的窄桥峰值",
         "model_ratio": {k: rng["level_beyond"][k] for k in ("baseline", "minimum", "maximum")}, "rows": rows,
         "testable": int(sum(r["testable"] for r in rows)), "pass_gate": int(sum(r.get("passes_gate", False) for r in rows)),
         "explained": int(sum(r.get("explained", False) for r in rows)), "explained_zero_corrected": int(sum(r.get("explained_zero_corrected", False) for r in rows)),
         "sweep_size": len(model["sweep"]), "bottom_interface_sweep_size": len(model["sweep_with_bottom_interface"]),
         "zero_reference_nA": {side: last[side]["beside_bridge_beyond"]["fit_mean_nA"] for side in ("minus_v", "plus_v")}}
    # 补充扫描里，哪些参数组对每一个算能解释的格子都对得上
    commonb = None
    for r in rows:
        if r.get("explained"):
            here = {json.dumps(x, sort_keys=True) for x in r.get("bottom_interface_explaining_sets", [])}
            commonb = here if commonb is None else commonb & here
    a["bottom_interface_sets_explaining_every_explained_cell"] = [json.loads(x) for x in sorted(commonb)] if commonb else []
    common = None
    for r in rows:
        if r.get("explained"):
            here = {json.dumps(x, sort_keys=True) for x in r["explaining_sets"]}
            common = here if common is None else common & here
    a["sets_explaining_every_explained_cell"] = [json.loads(x) for x in sorted(common)] if common else []
    wid = data["edge_widening_nm"]
    obs_all = [x for k, v in wid.items() if k != "bridge" for x in v[:5] if x is not None]      # 6.70–8.25 K；8.33 K 信号太弱，M9 也标为量不准
    edge = rng["edge_beyond_outline_nm"]
    b = {"what": "(b) 信号的边缘比虚线轮廓每侧多出的宽度 (nm)。模型：过窄桥的截面上同样的定义；没有轮廓外的膜时模型给的是针尖核造成的那一点",
         "observed_bridge_nm": wid["bridge"], "observed_other_regions_nm": {k: v for k, v in wid.items() if k != "bridge"}, "observed_range_nm": [r4(min(obs_all)), r4(max(obs_all))],
         "model_film_edge_reading_nm": {"baseline": edge["baseline"], "range": [r4(min(r["edge_beyond_outline_nm"] for r in model["sweep"] if r["outline"] == "film edge")),
                                                                         r4(max(r["edge_beyond_outline_nm"] for r in model["sweep"] if r["outline"] == "film edge"))]},
         "model_all_readings_range_nm": [edge["minimum"], edge["maximum"]],
         "passes_gate": bool(max(r["edge_beyond_outline_nm"] for r in model["sweep"]) >= GATE_FRACTION * 30.0)}
    c_rows = []
    for fr in data["frames"][:-1]:
        obs = fr["minus_v"]["far"]
        c_rows.append({"T_K": fr["T_K"], "far_minus_v_nA": obs["fit_mean_nA"], "standard_error_nA": obs["standard_error_nA"], "z": obs["z"],
                       "far_plus_v_nA": fr["plus_v"]["far"]["fit_mean_nA"], "far_plus_v_standard_error_nA": fr["plus_v"]["far"]["standard_error_nA"],
                       "ratio_to_bridge_peak": r4(obs["fit_mean_nA"] / fr["bridge_peak_nA"]) if obs["fit_mean_nA"] is not None else None,
                       "ratio_to_taper_mean": r4(obs["fit_mean_nA"] / fr["taper_mean_nA"]) if obs["fit_mean_nA"] is not None and fr["taper_mean_nA"] > 0 else None,
                       "model_maximum_ratio_to_adjacent_device_signal": rng["lead_fraction_far"]["maximum"]})
    c = {"what": "(c) −v 一侧远处的本底。模型关于窄桥的轴线对称，给不出只在一侧的东西；这里只列量级：图上的本底相对器件信号的比例，"
                 "和模型在说得通的范围里最多能给的比例（宽引线边缘的截面，离膜的边缘 0.45–1.2 μm）", "rows": c_rows}
    gate = bool(a["pass_gate"] > 0 or b["passes_gate"])
    return {"a": a, "b": b, "c": c, "gate_passed": gate,
            "gate_rule": f"至少一个检验得了的量（离零 {TESTABLE_SE} 个标准误差以上），在说得通的范围的上端，预测达到图上的值的 {GATE_FRACTION} 倍。(c) 不参加（对称的模型原则上给不出）"}


# ---------------------------------------------------------------- 3 第二步：二维的预测
def layer_child(film, sets):
    """子进程里：M9 的主配置分析（热化长度取这种薄膜的），拿反卷积出来的器件灵敏度，套上轮廓外的沟槽和膜，算整幅图的预测。"""
    import resource

    import scipy.sparse as sp

    import run_m9 as m9
    from boson.inverse import measured as ms, outer as ou

    f = m9.load()
    h_sub, healing = FILMS[film]
    sheet = h_sub * healing**2
    res = m9.analyse(f.scan, healing=healing, cutoff=m9.PRIMARY["cutoff"])
    dec, w = res["internal"]["dec"], res["internal"]["w"]
    (ny, nx), (my, mx), r = dec.data_shape, dec.mask.shape, dec.r
    sample = sp.kron(ms.overlap_matrix(ny, my, dec.origin[0], r), ms.overlap_matrix(nx, mx, dec.origin[1], r), format="csr")
    old = dec.blur(w)
    out = {"old": np.where(np.isfinite(old), old, 0.0).astype(np.float32), "reach": np.isfinite(old), "sets": {}, "cells": {"device": int(dec.mask.sum()), "rectangle": int(my * mx)}}
    for name, trench, t_ox, outer, h_bottom in sets:
        s_t, h_t, g_x, extra = ou.trench_equivalent(trench, t_ox, sheet, h_sub, KAPPA_OX, outer_factor=outer, h_bottom=h_bottom)
        t0 = time.time()
        dom = ou.OuterDomain(dec.mask, f.h / r, healing, trench, s_t, h_t, outer_factor=outer, tip_radius=TIP_RADIUS)
        pred = np.array([(sample @ dom.response(w[k]).ravel()).reshape(ny, nx) for k in range(len(w))])
        out["sets"][name] = {"prediction": pred.astype(np.float32), "trench_sheet_ratio": s_t, "trench_loss_ratio": h_t, "cross_conductance": g_x, "seconds": time.time() - t0}
    out["peak_memory_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    return out


def factor_memory_child(all_cells, healing, trench, s_t, h_t, outer):
    """子进程里：把反卷积那样的矩阵（KᵀK + λ·M̃ᵀM̃，K 是针尖核的卷积，λ 固定）分解一次，量时间和内存。

    all_cells = True：整个矩形都是未知数（带上沟槽和轮廓外的膜）；False：只有器件的格点（现在的做法）。两种用同一种量法，可以相比。
    这不是 measured.py 里带权重、带行偏移的那个矩阵，只用来比两种未知数个数的代价。
    """
    import resource

    import scipy.sparse as sp
    from scipy.sparse.linalg import splu

    import run_m9 as m9
    from boson.inverse import outer as ou
    from boson.thermal import tip_kernel

    f = m9.load()
    pad = int(round(1.5e-6 / f.h))                                    # 模型网格比数据网格沿桥每端多 1.5 μm（与 measured.analyze 一样）
    device = np.pad(f.mask, ((0, 0), (pad, pad)), mode="edge")
    my, mx = device.shape
    k1 = tip_kernel(f.h, TIP_RADIUS)
    half = len(k1) // 2
    band = lambda n: sp.diags([np.full(n - abs(o), k1[o + half]) for o in range(-half, half + 1)], range(-half, half + 1), format="csr")
    K = sp.kron(band(my), band(mx), format="csr")
    if all_cells:
        M = ou.OuterDomain(device, f.h, healing, trench, s_t, h_t, outer_factor=outer).matrix
    else:
        keep = np.nonzero(device.ravel())[0]
        K = K[:, keep]
        M = ou.OuterDomain(device, f.h, healing, 1.0, 0.0, 1.0, outer_factor=None).matrix[keep][:, keep]
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    t0 = time.time()
    lu = splu((K.T @ K + 1e-3 * (M.T @ M)).tocsc())
    return {"unknowns": int(M.shape[0]), "factor_seconds": time.time() - t0, "factor_nonzeros_million": (lu.L.nnz + lu.U.nnz) / 1e6,
            "peak_memory_GB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, "memory_before_GB": before}


def stage_layer(out, log=print):
    import run_m9 as m9

    f = m9.load()
    n = len(f.temps)
    unshifted = np.zeros(n)                     # 模型的器件照虚线轮廓建、没有挪动，所以预测在"离虚线轮廓多远"的窗口里取平均，不按各幅图的偏移挪
    far = f.outside > FAR_OUTSIDE
    cases, eq = [], None
    for film, sets in LAYER_CASES:
        t0 = time.time()
        got = m9.in_child(layer_child, film, sets)
        inside = got["reach"] & f.mask[None]
        for name, trench, t_ox, outer, h_bottom in sets:
            pred = got["sets"][name]["prediction"].astype(float)
            rows = []
            for k in range(n):
                row = {"T_K": r4(f.temps[k])}
                for side, sign in (("minus_v", -1), ("plus_v", +1)):
                    half = (f.V < 0) if sign < 0 else (f.V > 0)
                    mean = lambda sel: r4(pred[k][sel].mean()) if sel.any() else None
                    row[side] = {"beside_bridge_beyond_nA": mean(beside_bridge_window(f, unshifted, k, sign, *BEYOND)),
                                 "beside_bridge_in_trench_nA": mean(beside_bridge_window(f, unshifted, k, sign, *IN_TRENCH)), "far_nA": mean(far & half & f.valid[k])}
                rows.append(row)
            diff = pred - got["old"]
            cases.append({"film": film, "healing_um": FILMS[film][1] * 1e6, "set": name, "trench_um": r4(trench * 1e6), "t_ox_nm": r4(t_ox * 1e9), "outer_factor": outer,
                          "h_bottom": None if not np.isfinite(h_bottom) else h_bottom,
                          "trench_sheet_ratio": r4(got["sets"][name]["trench_sheet_ratio"]), "trench_loss_ratio": r4(got["sets"][name]["trench_loss_ratio"]),
                          "inside_change_over_signal": r4(np.sqrt((diff[inside] ** 2).mean() / (got["old"][inside] ** 2).mean())), "frames": rows})
            if eq is None:
                eq = (FILMS[film][1], trench, got["sets"][name]["trench_sheet_ratio"], got["sets"][name]["trench_loss_ratio"], outer)
        log(f"  {film}：分析加 {len(sets)} 组沟槽参数 {time.time() - t0:.0f} s，子进程内存峰值 {got['peak_memory_GB']:.1f} GB，器件格点 {got['cells']['device']}，整个矩形 {got['cells']['rectangle']}")
    memory = {"all_cells": m9.in_child(factor_memory_child, True, *eq), "device_cells_only": m9.in_child(factor_memory_child, False, *eq)}
    log("  分解一次的代价（同一种量法）：" + "；".join(f"{k} {v['unknowns']} 个未知数 {v['factor_seconds']:.0f} s 内存峰值 {v['peak_memory_GB']:.1f} GB" for k, v in memory.items()))
    layer = {"what": "第二步：在 Fig. 2(a) 的几何上，用 M9 主配置（只改热化长度）反卷积出来的器件灵敏度，套上轮廓外的沟槽和膜（boson.inverse.outer，"
                     "沟槽格点的系数取自截面解），算针尖在轮廓以外时的信号。预测没有噪声，直接在像素上取平均 (nA)；窗口相对没有挪动的虚线轮廓",
             "cases": cases, "factorisation": {k: {q: r4(x) for q, x in v.items()} for k, v in memory.items()}}
    # 判据 (a)：二维的预测与图上的值。大小：两倍以内；暗带：沟槽处比再往外低一半以上
    last = out["data"]["frames"][-1]
    rows = []
    for fr_i, fr in enumerate(out["data"]["frames"][:-1]):
        for side in ("minus_v", "plus_v"):
            obs = fr[side]["beside_bridge_beyond"]
            preds = {f"{c['film']} / {c['set']}": c["frames"][fr_i][side] for c in cases}
            best = max(v["beside_bridge_beyond_nA"] for v in preds.values())
            row = {"T_K": fr["T_K"], "side": side, "observed_nA": obs["fit_mean_nA"], "standard_error_nA": obs["standard_error_nA"],
                   "testable": bool(obs["z"] is not None and obs["z"] >= TESTABLE_SE), "predicted_nA": {k: v["beside_bridge_beyond_nA"] for k, v in preds.items()},
                   "predicted_in_trench_nA": {k: v["beside_bridge_in_trench_nA"] for k, v in preds.items()}, "predicted_maximum_nA": best}
            if row["testable"]:
                value = obs["fit_mean_nA"]
                corrected = value - last[side]["beside_bridge_beyond"]["fit_mean_nA"]
                fits = lambda x: [k for k, v in preds.items() if x / EXPLAIN_FACTOR <= v["beside_bridge_beyond_nA"] <= x * EXPLAIN_FACTOR
                                  and v["beside_bridge_in_trench_nA"] < 0.5 * v["beside_bridge_beyond_nA"]]
                row["passes_gate"] = bool(best >= GATE_FRACTION * value)
                row["cases_right_size"] = [k for k, v in preds.items() if value / EXPLAIN_FACTOR <= v["beside_bridge_beyond_nA"] <= value * EXPLAIN_FACTOR]
                row["cases_right_size_and_shape"] = fits(value)
                row["cases_right_size_and_shape_zero_corrected"] = fits(corrected)
                rise = fr[side]["beyond_minus_in_trench"]["z"]
                row["minimum_then_rise_seen"] = bool(rise is not None and rise >= TESTABLE_SE)        # 图上有没有"先暗再回升"
                row["explained"] = bool(row["minimum_then_rise_seen"] and row["cases_right_size_and_shape"])
                row["explained_zero_corrected"] = bool(row["minimum_then_rise_seen"] and row["cases_right_size_and_shape_zero_corrected"])
            rows.append(row)
    layer["a"] = {"rows": rows, "testable": int(sum(r["testable"] for r in rows)), "pass_gate": int(sum(r.get("passes_gate", False) for r in rows)),
                  "explained": int(sum(r.get("explained", False) for r in rows)), "explained_zero_corrected": int(sum(r.get("explained_zero_corrected", False) for r in rows))}
    return layer


# ---------------------------------------------------------------- 表格和图
def fmt(x, digits=3):
    return "—" if x is None else f"{x:.{digits}g}"


def stage_tables(out):
    M, D, V = out["model"], out["data"], out["verdict"]
    print("M10 的表格，由 `python scripts/run_m10.py tables` 生成。模型的参数全部 ASSUMED；图上的量来自数字化的 Fig. 2(a)（digitized），只作定性判断。\n")
    c = M["checks"]
    print("### 表 1 截面模型的核对\n")
    print(f"- 一整片膜上线源两侧的衰减长度 {c['uniform_film_decay_length_um']} μm，公式 √(κd/h) = {c['healing_length_um']} μm；流进硅的功率 / 沉积的功率 = {c['energy_in_over_out']}。")
    print(f"- 氧化层顶面的横向衰减长度 {c['oxide_decay_length_nm']} nm，解析值 2t/π = {c['oxide_decay_length_analytic_nm']} nm。")
    print("- 网格（基准参数）：\n\n| 网格 (nm) | 窄桥旁边再往外的水平 / 窄桥峰值 | 引线边缘：紧靠沟槽外侧的比例 | 离边缘 0.45–1.2 μm 的比例 |\n|---|---|---|---|")
    for r in c["grid_convergence"]:
        print(f"| {r['dx_nm']:g} | {fmt(r['bridge_level_beyond'])} | {fmt(r['lead_fraction_next_to_trench'])} | {fmt(r['lead_fraction_far'])} |")
    print("\n### 表 2 过沟槽的比例（引线边缘的截面，基准薄膜，外侧的膜与器件相同）；分号后是跨沟槽的等效热导 (W/(m·K))\n")
    print("| 沟槽宽 (μm) | " + " | ".join(f"氧化层 {t * 1e9:g} nm" for t in OXIDE_THICKNESSES) + " |\n|---|" + "---|" * len(OXIDE_THICKNESSES))
    for w in TRENCH_WIDTHS:
        cells = []
        for t in OXIDE_THICKNESSES:
            r = next(x for x in M["two_port"]["rows"] if abs(x["trench_um"] - w * 1e6) < 1e-9 and abs(x["t_ox_nm"] - t * 1e9) < 1e-9)
            cells.append(f"{fmt(r['fraction_next_to_trench_2d'], 2)}；{fmt(r['cross_conductance_W_per_mK'], 2)}")
        print(f"| {w * 1e6:g} | " + " | ".join(cells) + " |")
    first = M["two_port"]["rows"][0]
    print(f"\n没有沟槽时这个比例是 0.5。半无限长的膜自身的输入导纳 √(κd·h) = {fmt(first['fin_admittance_W_per_mK'])} W/(m·K)。")
    print("\n### 表 3 说得通的范围里的扫描（过窄桥的截面）\n")
    print("| 量 | 基准 | 最小 | 最大 | 最大出现在 |\n|---|---|---|---|---|")
    names = {"level_beyond": "窄桥旁边离轮廓 0.45–0.9 μm 的信号 / 窄桥峰值", "edge_beyond_outline_nm": "信号的边缘比虚线轮廓多出 (nm)",
             "lead_fraction_next_to_trench": "引线边缘：紧靠沟槽外侧的信号 / 器件上的信号", "lead_fraction_far": "引线边缘：离边缘 0.45–1.2 μm 的信号 / 器件上的信号"}
    for k, label in names.items():
        r = M["plausible_range"][k]
        at = r["maximum_at"]
        print(f"| {label} | {fmt(r['baseline'])} | {fmt(r['minimum'])} | {fmt(r['maximum'])} | 沟槽 {at['trench_um']:g} μm，氧化层 {at['t_ox_nm']:g} nm，外侧导热 ×{at['outer_factor']:g}，{at['film']}，{at['outline']} |")
    print(f"\n共 {len(M['sweep'])} 组（氧化层的热导不大于 h_sub、或窄桥不到 50 nm 宽的组合去掉了）。")
    print("\n### 表 4 不在说得通的范围里的情形（基准参数上只改一样）\n")
    print("| 情形 | 窄桥旁边再往外 / 峰值 | 信号边缘多出 (nm) | 引线边缘：紧靠沟槽 | 引线边缘：0.45–1.2 μm |\n|---|---|---|---|---|")
    for r in M["outside_plausible_range"]:
        if "note" in r:
            print(f"| {r['case']} | {r['note']} | | | |")
        else:
            print(f"| {r['case']} | {fmt(r['level_beyond'])} | {fmt(r['edge_beyond_outline_nm'])} | {fmt(r['lead_fraction_next_to_trench'])} | {fmt(r['lead_fraction_far'])} |")
    print("\n针尖核的大小对信号边缘的影响（基准参数）：" + "；".join(f"{r['case']} → {fmt(r['edge_beyond_outline_nm'])} nm" for r in M["edge_position_vs_tip"]) + "。")
    print("\n### 表 5 图上的量（digitized）：窄桥旁边，离轮廓 0.45–0.9 μm；截断正态拟合的平均值 ± 标准误差 (nA)，括号里是沟槽处（0.10–0.30 μm）\n")
    T = [fr["T_K"] for fr in D["frames"]]
    print("| | " + " | ".join(f"{t:.2f} K" for t in T) + " |\n|---|" + "---|" * len(T))
    for side in ("minus_v", "plus_v"):
        cells = []
        for fr in D["frames"]:
            o, g = fr[side]["beside_bridge_beyond"], fr[side]["beside_bridge_in_trench"]
            cells.append(f"{fmt(o['fit_mean_nA'], 2)} ± {fmt(o['standard_error_nA'], 2)}（{fmt(g['fit_mean_nA'], 2)} ± {fmt(g['standard_error_nA'], 2)}）")
        print(f"| {side} | " + " | ".join(cells) + " |")
    for side in ("minus_v", "plus_v"):
        print(f"| {side}：再往外 − 沟槽处 | " + " | ".join(f"{fmt(fr[side]['beyond_minus_in_trench']['difference_nA'], 2)} ± {fmt(fr[side]['beyond_minus_in_trench']['standard_error_nA'], 2)}" for fr in D["frames"]) + " |")
    print("| 窄桥峰值 | " + " | ".join(fmt(fr["bridge_peak_nA"]) for fr in D["frames"]) + " |")
    print("\n### 表 6 判据 (a)：窄桥旁边再往外的水平，预测与图上的值 (nA)\n")
    print("| 温度 | 侧 | 图上 ± 标准误差 | 检验得了 | 再往外 − 沟槽处（标准误差的倍数） | 预测：基准 / 最大 / 带暗带的参数组里最大 | 过闸门 | 大小对的参数组 / 大小和暗带都对的 | 能解释 | "
          "按 8.48 K 的零点修正以后：图上的值；大小和暗带都对的参数组 | 加上氧化层与硅的界面热阻：大小和暗带都对的参数组（修正零点以后） |\n|---|---|---|---|---|---|---|---|---|---|---|")
    yes = lambda x: "—" if x is None else ("是" if x else "否")
    for r in V["a"]["rows"]:
        print(f"| {r['T_K']:.2f} | {r['side']} | {fmt(r['observed_nA'], 2)} ± {fmt(r['standard_error_nA'], 2)} | {yes(r['testable'])} | {fmt(r['beyond_minus_in_trench_nA'], 2)}（{fmt(r['beyond_minus_in_trench_z'], 2)}） | "
              f"{fmt(r['predicted_baseline_nA'], 2)} / {fmt(r['predicted_maximum_nA'], 2)} / {fmt(r['predicted_maximum_with_dark_gap_nA'], 2)} | {yes(r.get('passes_gate'))} | "
              f"{r.get('parameter_sets_right_size', '—')} / {r.get('parameter_sets_right_size_and_shape', '—')} | {yes(r.get('explained'))} | "
              f"{fmt(r.get('observed_zero_corrected_nA'), 2)}；{r.get('zero_corrected_sets_right_size_and_shape', '—')} | "
              f"{r.get('bottom_interface_sets_right_size_and_shape', '—')}（{r.get('bottom_interface_zero_corrected_sets_right_size_and_shape', '—')}） |")
    A = V["a"]
    print(f"\n检验得了的 {A['testable']} 格，过闸门的 {A['pass_gate']} 格，算能解释的 {A['explained']} 格（按 8.48 K 的零点修正以后 {A['explained_zero_corrected']} 格）。"
          f"扫描共 {A['sweep_size']} 组参数；加上氧化层与硅的界面热阻的补充扫描 {A['bottom_interface_sweep_size']} 组。零点的参考（8.48 K 同一窗口）：−v {fmt(A['zero_reference_nA']['minus_v'], 2)}，+v {fmt(A['zero_reference_nA']['plus_v'], 2)} nA。")
    label = lambda x: f"沟槽 {x['trench_um']:g} μm、氧化层 {x['t_ox_nm']:g} nm、外侧导热 ×{x['outer_factor']:g}、{x['film']}" + (f"、底面界面 {x['h_bottom']:.0e}" if x.get("h_bottom") else "")
    both = A["sets_explaining_every_explained_cell"]
    if both:
        print("\n每一个算能解释的格子都对得上的参数组：" + "；".join(label(x) for x in both) + "。")
    bothb = A["bottom_interface_sets_explaining_every_explained_cell"]
    if bothb:
        print(f"\n补充扫描里每一个算能解释的格子都对得上的参数组（{len(bothb)} 组）：" + "；".join(label(x) for x in bothb) + "。")
    b = V["b"]
    print("\n### 表 7 判据 (b)：信号的边缘比轮廓每侧多出 (nm)\n")
    print(f"- 图上（M9 量的，离散超过 25 nm 的格子去掉）：窄桥中段 {[fmt(x, 2) for x in b['observed_bridge_nm']]}；两端、颈部、展宽段（6.70–8.25 K）{fmt(b['observed_range_nm'][0], 2)}–{fmt(b['observed_range_nm'][1], 2)}。")
    print(f"- 模型（虚线 = 膜的边缘）：基准 {fmt(b['model_film_edge_reading_nm']['baseline'])}，范围 {fmt(b['model_film_edge_reading_nm']['range'][0])}–{fmt(b['model_film_edge_reading_nm']['range'][1])}；"
          f"两种读法合起来 {fmt(b['model_all_readings_range_nm'][0])}–{fmt(b['model_all_readings_range_nm'][1])}。过闸门：{yes(b['passes_gate'])}。")
    print("\n### 表 8 (c) 远处的本底 (nA) 和它相对器件信号的比例\n")
    print("| 温度 | −v 远处 ± 标准误差 | +v 远处 ± 标准误差 | −v / 窄桥峰值 | −v / 展宽段平均 | 模型最多能给的比例 |\n|---|---|---|---|---|---|")
    for r in V["c"]["rows"]:
        print(f"| {r['T_K']:.2f} | {fmt(r['far_minus_v_nA'], 2)} ± {fmt(r['standard_error_nA'], 2)} | {fmt(r['far_plus_v_nA'], 2)} ± {fmt(r['far_plus_v_standard_error_nA'], 2)} | "
              f"{fmt(r['ratio_to_bridge_peak'], 2)} | {fmt(r['ratio_to_taper_mean'], 2)} | {fmt(r['model_maximum_ratio_to_adjacent_device_signal'], 2)} |")
    tr_ = D["far_background_tracks"]
    print("\n### 表 9 −v 远处的本底跟着什么走（只是描述）\n")
    print("| | " + " | ".join(f"{t:.2f} K" for t in tr_["T_K"]) + " |\n|---|" + "---|" * len(tr_["T_K"]))
    for k, label in (("far_minus_v_nA", "−v 远处的本底"), ("far_plus_v_nA", "+v 远处的本底"), ("bridge_peak_nA", "窄桥峰值"), ("taper_mean_nA", "展宽段的平均信号"), ("inside_outline_mean_nA", "轮廓以内的平均信号")):
        print(f"| {label} | " + " | ".join(fmt(x, 3) for x in tr_[k]) + " |")
    cc = tr_["correlation_of_far_minus_v_with"]
    print(f"\n相关系数（6.70–8.33 K 六幅）：与窄桥峰值 {fmt(cc['bridge_peak_nA'], 2)}，与展宽段的平均信号 {fmt(cc['taper_mean_nA'], 2)}，与轮廓以内的平均信号 {fmt(cc['inside_outline_mean_nA'], 2)}。")
    print("\n### 表 10 −v 远处的本底是不是集中在被遮住的像素旁边 (nA；离被遮住的像素 0.1 μm 以内 / 0.2 μm 以外)\n")
    print("| | " + " | ".join(f"{fr['T_K']:.2f} K" for fr in D["frames"]) + " |\n|---|" + "---|" * len(D["frames"]))
    for side in ("minus_v", "plus_v"):
        cells = []
        for fr in D["frames"]:
            a_, b_ = fr[side]["far_near_hidden_pixels"], fr[side]["far_away_from_hidden_pixels"]
            cells.append(f"{fmt(a_['fit_mean_nA'], 2)} ± {fmt(a_['standard_error_nA'], 2)} / {fmt(b_['fit_mean_nA'], 2)} ± {fmt(b_['standard_error_nA'], 2)}")
        print(f"| {side} | " + " | ".join(cells) + " |")
    if "layer" in out:
        Lr = out["layer"]
        name = lambda c: f"{c['film']}，沟槽 {c['trench_um']:g} μm、氧化层 {c['t_ox_nm']:g} nm、外侧导热 ×{c['outer_factor']:g}" + (f"、氧化层与硅的界面 {c['h_bottom']:.0e}" if c.get("h_bottom") else "")
        print("\n### 表 11 第二步：二维的预测。窄桥旁边离虚线轮廓 0.45–0.9 μm 的信号 (nA)，+v 一侧 / −v 一侧；括号里是沟槽所在的窗口（0.10–0.30 μm）\n")
        print("| 薄膜 / 沟槽参数 | " + " | ".join(f"{fr['T_K']:.2f} K" for fr in D["frames"][:-1]) + " |\n|---|" + "---|" * (len(D["frames"]) - 1))
        for c in Lr["cases"]:
            cells = [f"{fmt(fr['plus_v']['beside_bridge_beyond_nA'], 2)} / {fmt(fr['minus_v']['beside_bridge_beyond_nA'], 2)}（{fmt(fr['plus_v']['beside_bridge_in_trench_nA'], 2)} / {fmt(fr['minus_v']['beside_bridge_in_trench_nA'], 2)}）" for fr in c["frames"][:-1]]
            print(f"| {name(c)} | " + " | ".join(cells) + " |")
        print("| 图上（截断拟合 ± 标准误差） | " + " | ".join(f"{fmt(fr['plus_v']['beside_bridge_beyond']['fit_mean_nA'], 2)} ± {fmt(fr['plus_v']['beside_bridge_beyond']['standard_error_nA'], 2)} / "
                                                              f"{fmt(fr['minus_v']['beside_bridge_beyond']['fit_mean_nA'], 2)} ± {fmt(fr['minus_v']['beside_bridge_beyond']['standard_error_nA'], 2)}" for fr in D["frames"][:-1]) + " |")
        print("\n远处（离轮廓 0.45 μm 以外）的预测 (nA)，+v / −v：\n")
        print("| 薄膜 / 沟槽参数 | " + " | ".join(f"{fr['T_K']:.2f} K" for fr in D["frames"][:-1]) + " |\n|---|" + "---|" * (len(D["frames"]) - 1))
        for c in Lr["cases"]:
            print(f"| {name(c)} | " + " | ".join(f"{fmt(fr['plus_v']['far_nA'], 2)} / {fmt(fr['minus_v']['far_nA'], 2)}" for fr in c["frames"][:-1]) + " |")
        print("| 图上 | " + " | ".join(f"{fmt(fr['plus_v']['far']['fit_mean_nA'], 2)} / {fmt(fr['minus_v']['far']['fit_mean_nA'], 2)}" for fr in D["frames"][:-1]) + " |")
        print("\n二维的预测里，大小（两倍以内）和暗带（沟槽处比再往外低一半以上）都对的参数组；分号后是按 8.48 K 的零点修正图上的值以后：\n")
        print("| 温度 | 侧 | 图上 | 图上先暗再回升 | 大小对的 | 大小和暗带都对的 | 修正零点以后大小和暗带都对的 |\n|---|---|---|---|---|---|---|")
        short = lambda k: k.split(" / ", 1)[1] + ("（M6–M8 薄膜）" if k.startswith("M6") else "")
        for r in Lr["a"]["rows"]:
            if r["testable"]:
                print(f"| {r['T_K']:.2f} | {r['side']} | {fmt(r['observed_nA'], 2)} | {'是' if r['minimum_then_rise_seen'] else '否'} | {len(r['cases_right_size'])} 组 | {'；'.join(short(k) for k in r['cases_right_size_and_shape']) or '没有'} | "
                      f"{'；'.join(short(k) for k in r['cases_right_size_and_shape_zero_corrected']) or '没有'} |")
        print(f"\n共算了 {len(Lr['cases'])} 组。检验得了的 {Lr['a']['testable']} 格里，最大的预测达到图上的值一半的 {Lr['a']['pass_gate']} 格；"
              f"图上先暗再回升、又有参数组大小和暗带都对的 {Lr['a']['explained']} 格（修正零点以后 {Lr['a']['explained_zero_corrected']} 格）。")
        print("\n加上轮廓外的格点以后，器件内部的预测变了多少（方均根 / 信号的方均根）：" + "；".join(f"{c['set']}{'（M6–M8 薄膜）' if c['film'].startswith('M6') else ''} {fmt(c['inside_change_over_signal'], 2)}" for c in Lr["cases"]) + "。")
        m = Lr["factorisation"]
        print("\n反卷积那样的矩阵分解一次的代价（同一种量法；不是 measured.py 里带权重的那个矩阵）：" +
              "；".join(f"{'整个矩形都当未知数' if k == 'all_cells' else '只有器件的格点'} {v['unknowns']:.0f} 个未知数，{v['factor_seconds']:.0f} s，内存峰值 {v['peak_memory_GB']:.1f} GB（分解前 {v['memory_before_GB']:.1f} GB），非零元 {v['factor_nonzeros_million']:.0f} 百万" for k, v in m.items()) + "。")
    z = D["zero_level_from_8p48K_nA"]["values"]
    print(f"\n零点的参考：没有信号的 8.48 K 那幅图上，同样的拟合给出 {', '.join(fmt(x, 2) for x in z)} nA（窄桥旁边 −v、远处 −v、窄桥旁边 +v、远处 +v）。")
    print("\n截断点改取 0.3 / 0.5 nA 时，窄桥旁边再往外的水平 (nA)：")
    print("\n| | " + " | ".join(f"{fr['T_K']:.2f} K" for fr in D["frames"]) + " |\n|---|" + "---|" * len(D["frames"]))
    for side in ("minus_v", "plus_v"):
        print(f"| {side} | " + " | ".join(" / ".join(fmt(x, 2) for x in fr[side]["beside_bridge_beyond"].get("fit_mean_censored_at_0p3_0p5_nA", [None, None])) for fr in D["frames"]) + " |")
    print(f"\n**闸门：{'过' if V['gate_passed'] else '不过'}。** 规则：{V['gate_rule']}。")


def stage_figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    M, D, V = out["model"], out["data"], out["verdict"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0))
    fig.suptitle("M10: can the outer film across the trench explain the signal outside the outline?\n(model parameters ASSUMED; data digitized from Fig. 2(a) of Jing et al., qualitative only)", fontsize=11)
    ax = axes[0, 0]
    d = np.array(M["profiles"]["d_nm"])
    ax.semilogy(d, np.maximum(np.array(M["profiles"]["baseline"], float), 1e-6), "C0", label="baseline: trench 0.2 μm, oxide 300 nm")
    ax.semilogy(d, np.maximum(np.array(M["profiles"]["plausible_maximum"], float), 1e-6), "C1", label="upper end of the plausible range")
    if "residual_5nm" in M["profiles"]:
        ax.semilogy(d, np.maximum(np.array(M["profiles"]["residual_5nm"], float), 1e-6), "C3--", label="5 nm Nb left in the trench (not plausible: electrical shunt)")
    for fr, mk in zip(D["frames"][:-1], "ov^s<>"):
        for side, colour in (("plus_v", "0.35"), ("minus_v", "C2")):
            o = fr[side]["beside_bridge_beyond"]
            if o["fit_mean_nA"] is not None and o["standard_error_nA"] is not None:
                y = max(o["fit_mean_nA"], 0.0) / fr["bridge_peak_nA"]
                ax.errorbar(675 + (-12 if side == "plus_v" else 12), max(y, 2e-4), yerr=o["standard_error_nA"] / fr["bridge_peak_nA"], fmt=mk, color=colour, ms=4, lw=0.8, capsize=2)
    ax.plot([], [], "o", color="0.35", label="digitized, +v side (one point per temperature)")
    ax.plot([], [], "o", color="C2", label="digitized, −v side")
    ax.axvspan(BEYOND[0] * 1e9, BEYOND[1] * 1e9, color="0.92", zorder=0)
    ax.set_ylim(1e-4, 2.0); ax.set_xlim(-100, 1600)
    ax.set_xlabel("tip position beyond the dashed outline (nm)"); ax.set_ylabel("signal / signal on the bridge")
    ax.set_title("(a) Transverse profile beside the bridge: model vs digitized level 0.45–0.9 μm out", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower left")
    ax = axes[0, 1]
    rows = V["a"]["rows"]
    for side, colour, shift in (("minus_v", "C2", -0.008), ("plus_v", "0.35", 0.008)):
        sel = [r for r in rows if r["side"] == side and r["observed_nA"] is not None]
        ax.errorbar([r["T_K"] + shift for r in sel], [r["observed_nA"] for r in sel], yerr=[r["standard_error_nA"] or 0 for r in sel], fmt="o", color=colour, capsize=3,
                    label=f"digitized, {'−v' if side == 'minus_v' else '+v'} side (censored fit ± SE)")
    sel = [r for r in rows if r["side"] == "plus_v"]
    ax.plot([r["T_K"] for r in sel], [r["predicted_maximum_nA"] for r in sel], "C1-", label="model, upper end of the plausible range")
    ax.plot([r["T_K"] for r in sel], [r["predicted_baseline_nA"] for r in sel], "C0-", label="model, baseline")
    if "layer" in out:
        top = out["layer"]["cases"][1]
        ax.plot([fr["T_K"] for fr in top["frames"][:-1]], [fr["plus_v"]["beside_bridge_beyond_nA"] for fr in top["frames"][:-1]], "C1x", ms=7, label="2-D model on the device outline, upper end (+v side)")
    ax.axhline(0, color="0.6", lw=0.6)
    ax.set_xlabel("T (K)"); ax.set_ylabel("level 0.45–0.9 μm beyond the outline, beside the bridge (nA)")
    ax.set_title("(b) Observable (a): digitized vs predicted", fontsize=10); ax.legend(fontsize=7.5)
    ax = axes[1, 0]
    t = D["far_background_tracks"]
    ax.errorbar(t["T_K"], [x if x is not None else np.nan for x in t["far_minus_v_nA"]], yerr=[fr["minus_v"]["far"]["standard_error_nA"] or 0 for fr in D["frames"]], fmt="o-", color="C2", capsize=3, label="far background, −v side")
    ax.errorbar(t["T_K"], [x if x is not None else np.nan for x in t["far_plus_v_nA"]], yerr=[fr["plus_v"]["far"]["standard_error_nA"] or 0 for fr in D["frames"]], fmt="s-", color="0.35", capsize=3, label="far background, +v side")
    ax.plot(t["T_K"], np.array(t["taper_mean_nA"]) * 0.2, "C4--", label="0.2 × mean signal in the flared leads")
    ax.plot(t["T_K"], np.array(t["bridge_peak_nA"]) * 0.1, "C5:", label="0.1 × peak on the bridge")
    ax.axhline(0, color="0.6", lw=0.6)
    ax.set_xlabel("T (K)"); ax.set_ylabel("nA"); ax.set_title("(c) Far background (> 0.45 μm outside the outline) by side", fontsize=10); ax.legend(fontsize=7.5)
    ax = axes[1, 1]
    for t_ox, colour in zip(OXIDE_THICKNESSES, ("C0", "C1", "C2")):
        sel = [r for r in M["two_port"]["rows"] if abs(r["t_ox_nm"] - t_ox * 1e9) < 1e-9]
        ax.semilogy([r["trench_um"] for r in sel], [max(r["fraction_next_to_trench_2d"], 1e-7) for r in sel], "o-", color=colour, label=f"oxide {t_ox * 1e9:g} nm")
    ax.axhline(0.5, color="0.5", lw=0.8); ax.text(0.11, 0.55, "no trench: 0.5", fontsize=8, color="0.3")
    ax.set_ylim(1e-6, 1.0)
    ax.set_xlabel("trench width (μm)"); ax.set_ylabel("share of the heat that reaches the device\n(source in the outer film next to the trench)")
    ax.set_title("(d) Heat crossing the trench through the oxide", fontsize=10); ax.legend(fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    FIGURE.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE, dpi=130)
    print(FIGURE.relative_to(ROOT))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["gate", "layer", "tables", "figure"])
    a = ap.parse_args(argv)
    if a.stage == "gate":
        t0 = time.time()
        log = lambda s: print(s, flush=True)
        model = stage_model(log)
        log(f"模型：{time.time() - t0:.0f} s")
        data = stage_data(model, log=log)
        out = {"label": "M10：沟槽和轮廓外的膜能解释多少（推导和闸门）", "note": "模型参数全部 ASSUMED；图上的量来自数字化的 Fig. 2(a)（digitized），只作定性判断",
               "model": model, "data": data, "verdict": stage_verdict(model, data)}
        if RESULTS.exists() and "layer" in json.loads(RESULTS.read_text()):
            out["layer"] = json.loads(RESULTS.read_text())["layer"]              # 第二步的结果不依赖截面的扫描，留着
        RESULTS.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        log(f"gate：{time.time() - t0:.0f} s，闸门{'过' if out['verdict']['gate_passed'] else '不过'}，写入 {RESULTS.relative_to(ROOT)}")
        return
    out = json.loads(RESULTS.read_text())
    if a.stage == "layer":
        t0 = time.time()
        out["layer"] = stage_layer(out, log=lambda s: print(s, flush=True))
        RESULTS.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"layer：{time.time() - t0:.0f} s，写入 {RESULTS.relative_to(ROOT)}")
        return
    if a.stage == "tables":
        stage_tables(out)
    else:
        stage_figure(out)


if __name__ == "__main__":
    main()

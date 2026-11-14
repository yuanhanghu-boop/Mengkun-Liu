"""把数字化的器件 R(T) 拟合成若干 logistic 台阶之和，并分配给桥区和体区。

R(T) = R0 + Σ_k A_k/(1+exp(−(T−T_k)/w_k))，A_k ≥ 0，所以拟合结果光滑且单调。
中心温度低于 split_T 的台阶归桥区，其余归体区（ASSUMED，见 docs/assumptions.md）。
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.special import expit

from .electrical import LogisticSumLaw, solve_potential

ROOT = Path(__file__).resolve().parents[2]
FIT_FILE = ROOT / "params" / "rt_fit.yaml"


def load_curve(csv_path, curve):
    """读取数字化 CSV 中的一条曲线，返回按 T 排序的 (T, R)。"""
    rows = [l.strip().split(",") for l in Path(csv_path).read_text(encoding="utf-8").splitlines()
            if l and not l.startswith("#")][1:]
    a = np.array([[float(r[1]), float(r[2])] for r in rows if r[0] == curve])
    a = a[np.argsort(a[:, 0])]
    return a[:, 0], a[:, 1]


def _model(p, T, n):
    return p[0] + expit((T[:, None] - p[1 + n:1 + 2 * n]) / np.exp(p[1 + 2 * n:])) @ p[1:1 + n]


def fit_logistic_sum(T, R, centers, widths) -> dict:
    """最小二乘拟合。centers、widths 是各台阶中心和宽度的初值。"""
    n = len(centers)
    p0 = np.r_[R.min(), np.full(n, (R.max() - R.min()) / n), centers, np.log(widths)]
    lo = np.r_[-np.inf, np.zeros(n), np.full(n, T.min() - 1.0), np.full(n, np.log(2e-3))]
    hi = np.r_[np.inf, np.full(n, np.inf), np.full(n, T.max()), np.full(n, np.log(1.0))]
    res = least_squares(lambda p: _model(p, T, n) - R, p0, bounds=(lo, hi))
    p = res.x
    order = np.argsort(p[1 + n:1 + 2 * n])
    comps = [[float(p[1 + k]), float(p[1 + n + k]), float(np.exp(p[1 + 2 * n + k]))] for k in order]
    return {"R0_ohm": float(p[0]), "components": comps,
            "rms_ohm": float(np.sqrt(np.mean(res.fun**2)))}


def evaluate(fit, T):
    """拟合的 R(T) 和 dR/dT。"""
    c = np.array(fit["components"])
    f = expit((np.asarray(T, float)[:, None] - c[:, 1]) / c[:, 2])
    return fit["R0_ohm"] + f @ c[:, 0], (f * (1 - f) / c[:, 2]) @ c[:, 0]


def region_squares(geom, rid) -> float:
    """区域 rid 的方块数：该区域取单位面电阻、其余区域当作理想导体时的两端电阻。"""
    _, V, I = solve_potential(geom, np.where(geom.region == rid, 1.0, 1e9), current=1.0)
    return float(V / I)


def calibrate(geom, fit, film, scenario="shared", taper_scale=1.0):
    """把拟合的台阶分配给各区域。返回 (转变律, 校准后的 Film, 说明字典)。

    中心温度低于 fit["split_T"] 的台阶归桥区（区域 1），其余归体区。
    ρ_n 由"桥区台阶总阻值 = 桥区方块数 × ρ_n/d"确定，κ 随之由 Wiedemann–Franz 重算。
    scenario（两种都是 ASSUMED，见 docs/assumptions.md）：
      "shared"：展宽段（区域 0 和 2）共用全部体区台阶；taper_scale 是展宽段正常态
                电阻率相对桥区 ρ_n 的比值（1 = 同一种薄膜）。
      "window"：扫描窗口内的展宽段（区域 0）只取体区里温度最低的台阶，其电阻率按该台阶
                的阻值缩放；窗口外（区域 2）取其余体区台阶。
    """
    c = np.array(fit["components"])
    bridge, bulk = c[c[:, 1] < fit["split_T"]], c[c[:, 1] >= fit["split_T"]]
    norm = lambda comp, scale=1.0: np.c_[comp[:, 0] / comp[:, 0].sum() * scale, comp[:, 1:]]
    n_bridge = region_squares(geom, 1)
    rho_n = bridge[:, 0].sum() * film.thickness / n_bridge
    film = dataclasses.replace(film, rho_n=float(rho_n), kappa=None)
    info = {"scenario": scenario, "rho_n_ohm_m": float(rho_n), "squares_bridge": n_bridge,
            "R_bridge_ohm": float(bridge[:, 0].sum()), "R_bulk_ohm": float(bulk[:, 0].sum())}
    if scenario == "shared":
        comps = {1: norm(bridge), 0: norm(bulk, taper_scale), 2: norm(bulk, taper_scale)}
        info["taper_scale"] = float(taper_scale)
    else:
        n0 = region_squares(geom, 0)
        scale0 = bulk[0, 0] / (n0 * rho_n / film.thickness)
        comps = {1: norm(bridge), 0: norm(bulk[:1], scale0), 2: norm(bulk[1:])}
        info.update(squares_window_taper=n0, rho_ratio_window_taper=float(scale0))
    comps = {rid: v for rid, v in comps.items() if np.any(geom.region == rid)}
    return LogisticSumLaw(geom.region, comps), film, info


def save_fit(fit, path=FIT_FILE):
    header = ("# 由 scripts/run_m2.py 从 data/digitized/fig2c_RT.csv（light_off 曲线）拟合生成。\n"
              "# 这是数字化数据（digitized）的拟合，不是原始数据。components 每行：[A (Ω), T_k (K), w_k (K)]\n")
    Path(path).write_text(header + yaml.safe_dump(fit, allow_unicode=True, sort_keys=False), encoding="utf-8")


def load_fit(path=FIT_FILE) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))

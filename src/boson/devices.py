"""器件模型的构造：把参数文件、数字化数据和 M2 的校准组装成可以直接求解的对象。"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from .electrical import LogisticLaw, current_pattern
from .geometry import bowtie_geometry
from .params import make_film
from .rt_fit import calibrate, load_fit

ROOT = Path(__file__).resolve().parents[2]


def critical_current_fit(csv_path=ROOT / "data" / "digitized" / "fig4a_Ic.csv"):
    """对 Fig. 4(a) 的 I_c(T) 做线性拟合 I_c = β_I·(Tc* − T)。返回 (β_I (A/K), Tc* (K), 数据数组)。"""
    data = np.loadtxt(csv_path, delimiter=",", comments="#", skiprows=4)
    k, b = np.polyfit(data[:, 0], data[:, 1] * 1e-6, 1)
    return -k, -b / k, data


def paper_film(cfg):
    """M2–M5 用的未校准薄膜：materials.yaml 的默认值，再用 default.yaml 的 paper_film 段覆盖（现在只有 h_sub）。

    M1 和 M6–M8 用 make_film(cfg)，不受这一段影响（D82）。
    """
    return dataclasses.replace(make_film(cfg), **{k: float(v) for k, v in (cfg.get("paper_film") or {}).items()})


def m2_film(cfg):
    """M2 校准的薄膜参数（ρ_n 来自 Fig. 2(c) 的桥区台阶，κ 由 Wiedemann–Franz 重算；其余取 paper_film）。"""
    bt = cfg["bowtie"]
    g = bowtie_geometry(50e-9, float(bt["bridge_length"]), float(bt["bridge_width"]),
                        float(bt["taper_length"]), float(bt["taper_slope"]), 8.5, 7.8)
    return calibrate(g, load_fit(), paper_film(cfg))[1]


def fig4_device(cfg, width=None, thickness=None, h=25e-9, rho_scale=None, w=None,
                kappa_scale=1.0, hsub_scale=1.0):
    """Fig. 4 型器件：单一薄膜转变律（Tc*，宽度 w）+ 电流引起的转变平移。

    返回字典：geom、film、pattern（电流分布）、law（零电流转变律）、beta_j (A/(m²·K))、
    beta_Ic（该器件的 dI_c/dT，A/K）、tc。未给的参数取 params/default.yaml 的 fig4_device。
    """
    dev = cfg["fig4_device"]
    beta_I, tc, _ = critical_current_fit()
    w0, d0 = float(dev["bridge_width"]), float(cfg["film"]["thickness"])
    width, thickness = width or w0, thickness or d0
    f = m2_film(cfg)
    scale = float(dev["rho_scale"]) if rho_scale is None else rho_scale
    film = dataclasses.replace(f, thickness=thickness, rho_n=f.rho_n * scale,
                               kappa=f.kappa * kappa_scale, h_sub=f.h_sub * hsub_scale)
    geom = bowtie_geometry(h, float(dev["bridge_length"]), width, float(dev["taper_length"]),
                           float(dev["taper_slope"]), tc, tc)
    beta_j = beta_I / (w0 * d0)
    return {"geom": geom, "film": film, "pattern": current_pattern(geom),
            "law": LogisticLaw(tc, float(dev["transition_width"]) if w is None else w),
            "beta_j": beta_j, "beta_Ic": beta_j * width * thickness, "tc": tc}

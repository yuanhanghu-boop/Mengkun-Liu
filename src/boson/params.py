"""参数加载：合并 params/default.yaml 与 params/materials.yaml。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

LORENZ = 2.44e-8  # 洛伦兹常数 L0 (W·Ω/K²)
PARAMS_DIR = Path(__file__).resolve().parents[2] / "params"


@dataclass
class Film:
    """薄膜参数。字段含义与来源见 params/materials.yaml 和 docs/assumptions.md。"""

    thickness: float
    rho_n: float
    h_sub: float
    c_v: float
    tc_bulk: float
    tc_bridge: float
    transition_width: float
    rho_floor: float
    kappa: float | None = None

    def __post_init__(self):
        if self.kappa is None:  # Wiedemann–Franz：κ = L0·T/ρ_n，在体区 Tc 处取值
            self.kappa = LORENZ * self.tc_bulk / self.rho_n


def load_config(params_dir: Path = PARAMS_DIR) -> dict:
    cfg = {}
    for name in ("default.yaml", "materials.yaml"):
        cfg.update(yaml.safe_load((Path(params_dir) / name).read_text(encoding="utf-8")))
    return cfg


def make_film(cfg: dict) -> Film:
    return Film(**{k: None if v is None else float(v) for k, v in cfg["film"].items()})

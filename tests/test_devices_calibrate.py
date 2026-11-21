"""M4：器件构造（M3、M4 共用）和二维模型到集总模型的标定。"""
import numpy as np
import pytest

from boson.devices import critical_current_fit, fig4_device, m2_film, paper_film
from boson.geometry import strip_geometry
from boson.params import load_config, make_film
from boson.readout.calibrate import bridge_time_constant, lumped_from_2d
from boson.thermal import time_constant


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_critical_current_fit():
    beta_I, tc, data = critical_current_fit()
    assert np.isclose(beta_I, 503e-6, rtol=0.01, atol=0) and np.isclose(tc, 8.452, atol=0.005) and data.shape == (7, 2)


def test_fig4_device_defaults_and_scaling(cfg):
    """默认参数等于显式写出的 M3 基准（整片膜用桥区的校准值）；dI_c/dT 随截面积缩放；ρ 随 rho_scale 缩放。"""
    a = fig4_device(cfg)
    b = fig4_device(cfg, width=0.25e-6, thickness=50e-9, rho_scale=1.0, w=0.01)
    assert np.array_equal(a["geom"].mask, b["geom"].mask) and a["film"] == b["film"]
    assert a["law"].width == b["law"].width == 0.01 and a["beta_Ic"] == b["beta_Ic"]
    assert np.isclose(a["beta_Ic"], critical_current_fit()[0], rtol=1e-12, atol=0)        # 250 nm × 50 nm 就是拟合的器件
    c = fig4_device(cfg, width=0.1e-6, thickness=20e-9, h=12.5e-9, rho_scale=0.5)
    assert np.isclose(c["beta_Ic"] / a["beta_Ic"], (0.1 / 0.25) * (20 / 50), rtol=1e-12, atol=0)
    assert np.isclose(c["film"].rho_n / a["film"].rho_n, 0.5, rtol=1e-12, atol=0) and c["film"].thickness == 20e-9
    assert np.isclose(np.median(a["pattern"][a["geom"].region == 1]), 1 / 0.25e-6, rtol=0.01, atol=0)


def test_paper_film_overrides_only_the_paper_driven_models(cfg):
    """M2–M5 的薄膜用 default.yaml 的 paper_film 段覆盖传热系数；M1 和 M6–M8 用的 make_film 不受影响（D82）。"""
    base, paper, cal = make_film(cfg), paper_film(cfg), m2_film(cfg)
    assert base.h_sub == 2.0e5 and paper.h_sub == float(cfg["paper_film"]["h_sub"]) == 1.0e5 == cal.h_sub
    assert paper.thickness == base.thickness and paper.rho_n == base.rho_n
    # 桥长 1.30 μm、桥宽 0.2 μm：桥区 6.5 个方块，台阶 8.38 Ω → 方块电阻 1.29 Ω
    assert np.isclose(cal.rho_n / cal.thickness, 1.289, rtol=2e-3, atol=0) and fig4_device(cfg)["film"] == cal


def test_bridge_time_constant(cfg):
    """全片均匀加热时退化为薄膜热时间常数；窄桥能横向导热，所以更快。"""
    dev = fig4_device(cfg)
    film = dev["film"]
    g = strip_geometry(25e-9, 1e-6, 0.5e-6, 8.5)
    g.region = np.ones(g.n, int)
    assert np.isclose(bridge_time_constant({"geom": g, "film": film}), time_constant(film), rtol=1e-9, atol=0)
    assert 0.2 * time_constant(film) < bridge_time_constant(dev) < 0.8 * time_constant(film)


def test_lumped_calibration_matches_2d(cfg):
    """标定后集总模型在 T_ref 的最大回路增益等于二维模型的；二维的最大值在扫描范围内部。"""
    T_ref, fracs = float(cfg["fig4_device"]["check_temperature"]), np.linspace(0.72, 0.90, 10)
    lump, info = lumped_from_2d(cfg, fracs=fracs)
    assert info["T_ref_K"] == T_ref
    L = max(lump.loop_gain(*lump.operating_point(T_ref, f)) for f in np.linspace(0.05, 0.95, 91))
    assert np.isclose(L, info["L_max_2d"], rtol=1e-4, atol=0)
    assert fracs[0] < info["bias_over_Ic_at_L_max_2d"] < fracs[-1]
    assert np.isclose(lump.tau * 1e9, info["tau_bridge_ns"], rtol=1e-9, atol=0) and info["tau_bridge_ns"] < info["tau_film_ns"]

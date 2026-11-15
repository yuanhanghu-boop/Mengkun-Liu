"""WP2（M5）：ngspice 网表与 Python 集总模型、解析噪声预算的一致性。没有 ngspice 时跳过。"""
import shutil

import numpy as np
import pytest

from boson.readout import noise as nz
from boson.readout import spice as sp
from boson.readout.lumped import LumpedBridge

pytestmark = pytest.mark.skipif(shutil.which("ngspice") is None, reason="需要 ngspice")
AMP_V = sp.Amplifier("preamp", 0.69e-9, 2.6e-12, gbw=4e9, gain=100.0, r_in=1e3)
AMP_HI = sp.Amplifier("preamp, high input resistance", 0.69e-9, 2.6e-12, gbw=4e9, gain=100.0)   # r_in = 100 MΩ：不加载器件
AMP_T = sp.Amplifier("tia", 1.1e-9, 1.7e-12, gbw=45e6)


@pytest.fixture
def lump():
    return LumpedBridge(R_n=0.8265, tc=8.452, width=0.01, beta_I=503e-6, G=1.395e-7, C=1.713e-16)


def test_transient_matches_python(lump):
    """1 pW 台阶：恒流下失控、电压偏置下稳定，SPICE 与 Python 的终值一致。"""
    T_bath = 8.15
    T0, I0 = lump.operating_point(T_bath, 0.5)
    t_step = 5 * lump.tau
    for kind, R_L, w in (("current", 2000.0, sp.Wiring(l_lead=1e-12)), ("shunt", 0.02, sp.Wiring(r_shunt=0.02, r_series=1e9, l_lead=1e-12, l_loop=1e-12))):
        r = sp.transient(kind, lump, T_bath, 0.5, AMP_HI, w)
        t, T, I = lump.simulate(T0, 60 * lump.tau, T_bath, I0 * (R_L + lump.R(T0, I0)), R_L,
                                lambda tt: 1e-12 if tt > t_step else 0.0, t_breaks=[t_step])
        assert np.isclose(r["T"][-1] - T0, T[-1] - T0, rtol=2e-3, atol=0)
        assert np.isclose(r["I"][-1] - I0, I[-1] - I0, rtol=2e-3, atol=0)
    assert r["T"][-1] - T0 < 1e-4                                   # 电压偏置：温升只有 μK 量级


def test_inductance_limit(lump):
    """电压偏置下回路电感超过 τ·(R_L + R·(1+β))/(ℒ−1) 就振荡。"""
    T_bath, R_sh = 8.15, 0.02
    T0, I0 = lump.operating_point(T_bath, 0.5)
    L_max = lump.max_inductance(T0, I0, R_sh)
    assert 3e-9 < L_max < 7e-9
    swing = {}
    for scale in (0.6, 1.6):
        w = sp.Wiring(r_shunt=R_sh, r_series=1e9, l_lead=1e-12, l_loop=scale * L_max)
        r = sp.transient("shunt", lump, T_bath, 0.5, AMP_V, w, t_stop=400e-9)
        late = r["t"] > 0.5 * r["t"][-1]
        swing[scale] = r["T"][late].max() - r["T"][late].min()
    assert swing[0.6] < 1e-6 and swing[1.6] > 1e-2


@pytest.mark.parametrize("kind,T_bath,frac", [("current", 8.33, 0.54), ("shunt", 8.15, 0.5), ("tia", 8.15, 0.5)])
def test_responsivity_and_noise_match_analytic(lump, kind, T_bath, frac):
    """50 kHz 处的响应度和各噪声项：SPICE 的小信号分析 = 解析式。"""
    T, I = lump.operating_point(T_bath, frac)
    amp = AMP_T if kind == "tia" else AMP_V
    w = sp.Wiring(r_feedback=200.0) if kind == "tia" else sp.Wiring(r_sense=20.0)
    f, H, _ = sp.responsivity(kind, lump, T_bath, frac, amp, w)
    H50 = abs(H[np.argmin(abs(f - 5e4))])
    nb = sp.noise_breakdown(kind, lump, T_bath, frac, amp, w, freqs=(5e4,))
    if kind == "tia":
        ana, g = nz.tia_readout(lump, T, I, amp, w.r_series, w.r_shunt, w.r_feedback, t_shunt=w.t_cold), 1.0
    else:
        ana = nz.voltage_readout(lump, T, I, amp, w.r_series, r_shunt=w.r_shunt if kind == "shunt" else None, t_shunt=w.t_cold,
                                 r_sense=w.r_sense, t_lead=w.t_lead, f=5e4, c_couple=w.c_couple)
        g = amp.gain
    assert np.isclose(H50, g * abs(ana["responsivity"]), rtol=0.01, atol=0)
    for name, v in ana["noise"].items():                    # 每一项都比，不设绝对容差
        if v > 0:
            assert np.isclose(nb[name][0], g * v, rtol=0.02, atol=0), name
    assert np.isclose(nb["total"][0], g * ana["total"], rtol=0.02, atol=0)


def test_tia_needs_bypass_capacitor(lump):
    """跨阻放大器隔着 0.3 μH 引线：不加旁路电容振荡，芯片旁加 0.47 μF 后稳定。"""
    T_bath = 8.15
    T0, _ = lump.operating_point(T_bath, 0.5)
    line = dict(r_feedback=1e3, l_tia=0.3e-6, r_lead=1.0)
    kw = dict(t_step=1e-6, t_stop=8e-6, t_print=4e-9)
    bare = sp.transient("tia", lump, T_bath, 0.5, AMP_V, sp.Wiring(**line), **kw)
    byp = sp.transient("tia", lump, T_bath, 0.5, AMP_V, sp.Wiring(**line, c_bypass=0.47e-6), **kw)
    assert not sp.is_stable(bare, T0) and sp.is_stable(byp, T0)

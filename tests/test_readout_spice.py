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
AMP_D = sp.Amplifier("tia, design", 0.69e-9, 2.6e-12, gbw=4e9, a0=7.9e3, fc_e=900.0, fc_i=22e3)   # 跨阻设计点用的运放
DESIGN = dict(r_feedback=1e3, l_tia=0.3e-6, r_lead=1.0, c_bypass=0.47e-6)                         # 跨阻设计点的引线和旁路电容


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
        ana, g = nz.tia_readout(lump, T, I, amp, w.r_series, w.r_shunt, w.r_feedback, t_shunt=w.t_cold, f=5e4,
                                l_loop=w.l_loop), 1.0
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
    assert not sp.is_stable(bare) and sp.is_stable(byp)


@pytest.mark.parametrize("T_bath,f", [(8.15, 5e4), (8.15, 1e5), (8.03, 5e4)])
def test_tia_design_point_matches_analytic(lump, T_bath, f):
    """跨阻设计点（1 Ω / 0.3 μH 引线、0.47 μF 旁路电容、带 1/f 拐角的运放）：各噪声项和响应度 = 解析式。

    旁路电容在 50 kHz 是 6.8 Ω，与器件支路的阻抗相当，运放电压噪声和引线噪声的增益因此比无电容时高。
    """
    T, I = lump.operating_point(T_bath, 0.5)
    w = sp.Wiring(**DESIGN, r_sense=20.0)
    fr, H, _ = sp.responsivity("tia", lump, T_bath, 0.5, AMP_D, w)
    Hf = abs(np.interp(f, fr, H.real) + 1j * np.interp(f, fr, H.imag))
    nb = sp.noise_breakdown("tia", lump, T_bath, 0.5, AMP_D, w, freqs=(f,))
    ana = nz.tia_readout(lump, T, I, AMP_D, w.r_series, w.r_shunt, w.r_feedback, r_lead=w.r_lead, t_shunt=w.t_cold,
                         t_lead=w.t_lead, f=f, c_bypass=w.c_bypass, l_line=w.l_tia, l_loop=w.l_loop)
    bare = nz.tia_readout(lump, T, I, AMP_D, w.r_series, w.r_shunt, w.r_feedback, r_lead=w.r_lead, t_shunt=w.t_cold, f=f)
    assert ana["noise"]["amp_voltage"] > 1.05 * bare["noise"]["amp_voltage"]      # 电容确实抬高了噪声增益
    assert np.isclose(Hf, ana["responsivity"], rtol=0.02, atol=0)
    for name, v in ana["noise"].items():
        assert np.isclose(nb[name][0], v, rtol=0.02, atol=0), name
    assert np.isclose(nb["total"][0] / Hf, ana["nep"], rtol=0.02, atol=0)


def test_amplifier_corners_and_gain_network_enter_the_noise(lump):
    """2 kHz 处：1/f 拐角和增益电阻网络都要进到网表的噪声里（白噪声平台的网表 × 换算因子 = 解析式）。"""
    amp = sp.Amplifier("preamp", 0.69e-9, 2.6e-12, gbw=4e9, gain=100.0, r_in=1e3, fc_e=900.0, fc_i=5e3, r_fb=5.0)
    T_bath, f = 8.15, 2e3
    T, I = lump.operating_point(T_bath, 0.5)
    w = sp.Wiring(r_sense=20.0)
    nb = sp.noise_breakdown("shunt", lump, T_bath, 0.5, amp, w, freqs=(f,))
    ana = nz.voltage_readout(lump, T, I, amp, w.r_series, r_shunt=w.r_shunt, t_shunt=w.t_cold, r_sense=w.r_sense,
                             t_lead=w.t_lead, f=f, c_couple=w.c_couple)
    assert amp.e_n_at(f) > 1.2 * amp.e_n and amp.i_total(f) > 1.5 * amp.i_n       # 两个修正都不是小量
    for name in ("amp_voltage", "amp_current", "lead"):
        assert np.isclose(nb[name][0], amp.gain * ana["noise"][name], rtol=0.01, atol=0), name


@pytest.mark.parametrize("R_f", [100.0, 1e3])
def test_tia_input_inductance_acts_as_loop_inductance(lump, R_f):
    """没有引线、没有旁路电容时，跨阻放大器的输入电感 R_f/(2π·GBW) 加上回路电感超过上限就振荡。"""
    T_bath = 8.15
    T0, I0 = lump.operating_point(T_bath, 0.5)
    w = sp.Wiring(r_feedback=R_f)
    L_max = lump.max_inductance(T0, I0, w.r_shunt)
    stable = {}
    for s in (0.7, 1.3):                                    # GBW 是临界值的 s 倍：s < 1 时等效电感超过上限
        amp = sp.Amplifier("tia", 0.69e-9, 2.6e-12, gbw=s * R_f / (2 * np.pi * (L_max - w.l_loop)))
        assert np.isclose(nz.tia_input_inductance(amp, R_f) + w.l_loop, L_max / s, rtol=0.03, atol=0)
        stable[s] = sp.is_stable(sp.transient("tia", lump, T_bath, 0.5, amp, w, t_stop=400e-9))
        poles = nz.tia_poles(lump, T0, I0, amp, w.r_series, w.r_shunt, R_f, l_loop=w.l_loop)
        assert (poles.real.max() < 0) == stable[s]          # 线性化模型的极点给出同样的判断
    assert not stable[0.7] and stable[1.3]


def test_poles_agree_with_transients(lump):
    """跨阻设计点：线性化模型的极点与 ngspice 瞬态对稳定性的判断一致，包括器件–电容回路电感超限的情形。"""
    T_bath = 8.03
    T0, I0 = lump.operating_point(T_bath, 0.5)
    L_max = lump.max_inductance(T0, I0, 0.5)
    for extra, expect in (({}, True), ({"c_bypass": 0.0}, False), ({"l_loop": 0.7 * L_max}, True), ({"l_loop": 1.3 * L_max}, False)):
        w = sp.Wiring(**{**DESIGN, **extra})
        r = sp.transient("tia", lump, T_bath, 0.5, AMP_D, w, t_step=2e-6, t_stop=30e-6, t_print=1e-8)
        poles = nz.tia_poles(lump, T0, I0, AMP_D, w.r_series, w.r_shunt, w.r_feedback, r_lead=w.r_lead,
                             c_bypass=w.c_bypass, l_line=w.l_tia, l_loop=w.l_loop)
        assert sp.is_stable(r) == expect and (poles.real.max() < 0) == expect, extra


def test_aborted_run_is_rejected(lump, monkeypatch):
    """ngspice 中止（步长过小）或瞬态没有算到头时必须报错，不能把算出的那一段当结果。"""
    blow_up = "\n".join(["* dv/dt = v^2: finite-time blow-up at t = 1 s", "C1 a 0 1 ic=1", "B1 0 a I = v(a)*v(a)",
                         ".control", "tran 0.01 2 0 0.01 uic", "wrdata out.txt v(a)", ".endc", ".end", ""])
    with pytest.raises(RuntimeError):
        sp.run(blow_up)
    short = np.zeros((10, 8))
    short[:, 0] = np.linspace(0, 1e-9, 10)
    monkeypatch.setattr(sp, "run", lambda *a, **k: short)
    with pytest.raises(RuntimeError):
        sp.transient("shunt", lump, 8.15, 0.5, AMP_V, sp.Wiring())


def test_is_stable_each_condition():
    """稳定性判断的三个条件各自单独起作用（合成的波形，不需要 ngspice）。"""
    t = np.linspace(0, 30e-6, 3001)
    step = 12e-6 * (t > 2e-6)
    mk = lambda dT, **kw: {"t": t, "dT": dT, **kw}
    assert sp.is_stable(mk(step))
    assert not sp.is_stable(mk(0.05 * np.sin(2 * np.pi * (t - t[-1]) / 0.5e-6)))          # 极限环，最后一点正好过零：只有条件 1 拦得住
    assert not sp.is_stable(mk(0.047 * (t > 2e-6)))                                        # 失控后停在 47 mK：只有条件 2
    assert not sp.is_stable(mk(step + 1e-6 * np.exp(5e4 * t) * np.sin(2 * np.pi * 4e5 * t)))   # 缓慢增长、幅度还不到容差：只有条件 3
    assert sp.is_stable(mk(10 * step, power_step=1e-11)) and not sp.is_stable(mk(10 * step))   # 容差随台阶大小放大
    with pytest.raises(ValueError):
        sp.is_stable(mk(step, power_step=1e-9))                                            # 大台阶下分不清失控，拒绝判断
    with pytest.raises(ValueError):
        sp.is_stable(mk(step, t_step=20e-6))                                               # 台阶加得太晚


def test_inductance_threshold_is_sharp(lump):
    """回路电感在公式值的 −0.1% 稳定、+0.45% 不稳定（含前放输入支路的精确临界值是公式值的 1.003 倍）。

    有数值阻尼的积分方法（Gear，步长 τ/10）或者没有"摆幅不增长"这一条判断时，+0.45% 会被判成稳定。
    """
    T_bath, R_sh = 8.03, 0.05
    T0, I0 = lump.operating_point(T_bath, 0.5)
    L_max = lump.max_inductance(T0, I0, R_sh)
    verdict = {}
    for s in (0.999, 1.0045):
        w = sp.Wiring(r_shunt=R_sh, l_loop=s * L_max, r_sense=20.0)
        verdict[s] = sp.is_stable(sp.transient("shunt", lump, T_bath, 0.5, AMP_V, w, t_stop=400 * lump.tau))
    assert verdict[0.999] and not verdict[1.0045]


def test_poles_with_bypass_capacitor(lump):
    """线路电阻 10 Ω：直流负载 10.5 Ω 超过稳定上限 2.8 Ω，电容把失控拖慢但挡不住。极点和瞬态都应是不稳定。"""
    T_bath = 8.03
    T0, I0 = lump.operating_point(T_bath, 0.5)
    w = sp.Wiring(**{**DESIGN, "r_lead": 10.0})
    poles = nz.tia_poles(lump, T0, I0, AMP_D, w.r_series, w.r_shunt, w.r_feedback, r_lead=w.r_lead, c_bypass=w.c_bypass,
                         l_line=w.l_tia, l_loop=w.l_loop)
    assert poles.real.max() > 0
    assert not sp.is_stable(sp.transient("tia", lump, T_bath, 0.5, AMP_D, w, t_step=2e-6, t_stop=30e-6))
    # 设计点实部最大的极点是引线–电容的谐振：数值固定下来，矩阵里任何一个元素的符号错了都会改变它
    p = nz.tia_poles(lump, T0, I0, AMP_D, 2000.0, 0.5, 1e3, r_lead=1.0, c_bypass=0.47e-6, l_line=0.3e-6, l_loop=0.1e-9)
    lead = p[np.argmax(p.real)]
    assert np.isclose(lead.real, -1.197e6, rtol=0.01, atol=0) and np.isclose(abs(lead.imag), 1.329e6, rtol=0.01, atol=0)


def test_tia_netlist_rejects_gain_network(lump):
    """跨阻前端的反馈电阻单独建模：带增益电阻网络的放大器对象会让网表和解析式用不同的电压噪声，必须拒绝。"""
    amp = sp.Amplifier("preamp", 0.69e-9, 2.6e-12, gbw=4e9, r_fb=5.0)
    with pytest.raises(ValueError):
        sp.netlist("tia", lump, 8.15, 0.5, amp, sp.Wiring(**DESIGN), "noise")


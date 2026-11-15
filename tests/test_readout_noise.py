"""WP2（M5）：解析噪声预算里的小信号量，与集总模型的有限差分和 TES 公式对照。"""
import numpy as np
import pytest
from scipy.constants import k as K_B
from scipy.optimize import brentq

from boson.readout import noise as nz
from boson.readout import spice as sp
from boson.readout.lumped import LumpedBridge

AMP = sp.Amplifier("amp", 0.69e-9, 2.6e-12, gbw=4e9, fc_e=900.0, fc_i=5e3)


@pytest.fixture
def lump():
    return LumpedBridge(R_n=0.8265, tc=8.452, width=0.01, beta_I=503e-6, G=1.395e-7, C=1.713e-16)


def _steady(lump, T_bath, V_s, R_L, P, T_guess):
    T = brentq(lump.heat_balance, T_guess - 2e-3, T_guess + 2e-3, args=(T_bath, V_s, R_L, P), xtol=1e-14)
    I = lump.current(T, V_s, R_L)
    return I, I * lump.R(T, I)


@pytest.mark.parametrize("T_bath,frac,R_L", [(8.33, 0.5, 2000.0), (8.15, 0.5, 0.5), (8.03, 0.4, 2.0)])
def test_responsivity_matches_finite_difference(lump, T_bath, frac, R_L):
    """解析的电压、电流响应度 = 对稳态做有限差分（光功率改变 ±dP）。"""
    T, I = lump.operating_point(T_bath, frac)
    V_s, dP = I * (R_L + lump.R(T, I)), 1e-15
    (Ip, Vp), (Im, Vm) = (_steady(lump, T_bath, V_s, R_L, s * dP, T) for s in (1, -1))
    ss = nz.small_signal(lump, T, I)
    k = 1 / (ss["Z"] + R_L)
    assert np.isclose((Vp - Vm) / (2 * dP), ss["A_P"] * R_L * k, rtol=1e-4, atol=0)
    assert np.isclose((Ip - Im) / (2 * dP), -ss["A_P"] * k, rtol=1e-4, atol=0)
    assert np.isclose(-ss["A_P"] * k, lump.current_responsivity(T, I, R_L), rtol=1e-10, atol=0)   # Irwin & Hilton 的 s_I


def test_noise_terms_match_tes_formulas(lump):
    """电压偏置下折算到器件电流的 Johnson 噪声和热涨落噪声 = TES 理论的零频表达式。"""
    T, I = lump.operating_point(8.15, 0.5)
    R, b, L = lump.R(T, I), lump.beta(T, I), lump.loop_gain(T, I)
    r_sh, r_s = 0.5, 2000.0
    R_L = r_s * r_sh / (r_s + r_sh)
    out = nz.voltage_readout(lump, T, I, AMP, r_s, r_shunt=r_sh)
    s_I = abs(lump.current_responsivity(T, I, R_L))
    i_j = np.sqrt(4 * K_B * T * R * (1 + 2 * b)) * I * s_I / L           # S_I = 4kT·I²R·(1+2β)·|s_I|²/ℒ²
    # 放大器输入电阻 100 MΩ 的分压只有 10⁻⁸ 量级
    assert np.isclose(out["noise"]["device_johnson"], i_j * R_L, rtol=1e-7, atol=0)
    assert np.isclose(out["noise"]["thermal_fluctuation"], np.sqrt(4 * K_B * T**2 * lump.G) * s_I * R_L, rtol=1e-7, atol=0)
    assert np.isclose(out["nep"], out["total"] / (s_I * R_L), rtol=1e-7, atol=0)
    # 强反馈时负载电阻越接近稳定上限，响应度越高
    hi = nz.voltage_readout(lump, T, I, AMP, r_s, r_shunt=2.0)
    assert abs(hi["responsivity"]) > 3 * abs(out["responsivity"]) and hi["nep"] < out["nep"]


def test_amplifier_corner_and_gain_network():
    assert np.isclose(AMP.e_n_at(900.0), AMP.e_n * np.sqrt(2), rtol=1e-12, atol=0)
    assert AMP.e_n_at(None) == AMP.e_n and AMP.e_n_at(1e9) < 1.001 * AMP.e_n
    # 增益电阻网络 5 Ω：0.69 → 0.748 nV/√Hz（5 Ω 的热噪声 0.288 nV/√Hz 与 2.6 pA × 5 Ω 按功率相加）
    amp = sp.Amplifier("amp", 0.69e-9, 2.6e-12, r_fb=5.0)
    assert np.isclose(amp.e_n_at(), np.sqrt(0.69e-9**2 + 4 * K_B * 300.15 * 5.0 + (2.6e-12 * 5.0) ** 2), rtol=1e-12, atol=0)
    assert np.isclose(amp.e_n_at(), 0.7478e-9, rtol=1e-3, atol=0)


@pytest.mark.parametrize("T_bath", [8.15, 8.03])
def test_tia_input_inductance_from_poles(lump, T_bath):
    """跨阻放大器的输入端像一个电感 R_f/(2π·GBW)：极点模型里 GBW 降到使"它 + 回路电感"等于回路电感上限时失稳。"""
    T, I = lump.operating_point(T_bath, 0.5)
    r_s, r_sh, l_loop = 2000.0, 0.5, 0.1e-9
    L_max = lump.max_inductance(T, I, r_s * r_sh / (r_s + r_sh))
    for R_f in (100.0, 1e3):
        growth = lambda gbw: nz.tia_poles(lump, T, I, sp.Amplifier("a", 1e-9, 1e-12, gbw=gbw), r_s, r_sh, R_f,
                                          l_loop=l_loop).real.max()
        gbw_crit = brentq(growth, 1e9, 1e12)
        L_amp = nz.tia_input_inductance(sp.Amplifier("a", 1e-9, 1e-12, gbw=gbw_crit), R_f)
        assert np.isclose(L_amp + l_loop, L_max, rtol=0.05, atol=0)


def test_tia_readout_limits(lump):
    """跨阻解析式的两个极限：直流下回到 R_f·|s_I|；旁路电容把运放电压噪声的增益抬高 |1 + jωC·(Z + R_L)| 倍。"""
    T, I = lump.operating_point(8.15, 0.5)
    r_s, r_sh, R_f = 2000.0, 0.5, 1e3
    R_L = r_s * r_sh / (r_s + r_sh)
    ideal = sp.Amplifier("ideal", 1e-9, 1e-12, gbw=1e15, a0=1e12)
    dc = nz.tia_readout(lump, T, I, ideal, r_s, r_sh, R_f)
    assert np.isclose(dc["responsivity"], R_f * abs(lump.current_responsivity(T, I, R_L)), rtol=1e-6, atol=0)
    f, C = 5e4, 0.47e-6
    Z = nz.small_signal(lump, T, I)["Z"]
    a, b = (nz.tia_readout(lump, T, I, ideal, r_s, r_sh, R_f, f=f, c_bypass=c)["noise"]["amp_voltage"] for c in (0.0, C))
    # R_f 远大于源阻抗时噪声增益 ≈ R_f/Z_src，Z_src 由 Z + R_L 变成 (Z + R_L)/(1 + jωC·(Z + R_L))
    assert np.isclose(b / a, abs(1 + 2j * np.pi * f * C * (Z + R_L)), rtol=5e-3, atol=0)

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


def test_amplifier_corner_and_input_inductance():
    assert np.isclose(AMP.e_n_at(900.0), AMP.e_n * np.sqrt(2), rtol=1e-12, atol=0)
    assert AMP.e_n_at(None) == AMP.e_n and AMP.e_n_at(1e9) < 1.001 * AMP.e_n
    assert np.isclose(nz.tia_input_inductance(AMP, 1e3), 1e3 / (2 * np.pi * 4e9), rtol=1e-12, atol=0)

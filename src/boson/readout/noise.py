"""读出前端的解析小信号模型：噪声预算，以及跨阻前端的极点。

器件取零频小信号（热响应是 ns 量级，50–100 kHz 处可视为零频）；电路里的电容、电感按信号频率计入。

器件在工作点 (T, I) 附近线性化（推导见 docs/physics_notes.md 第 15 节）：
  δV = Z·δI + A_P·δP + e_J/(1 − ℒ)
  Z   = R·(1 + β) + R·ℒ·(2 + β)/(1 − ℒ)      器件的小信号阻抗
  A_P = ℒ/(I·(1 − ℒ))                         恒流下的电压响应度 (V/W)
偏置回路的戴维南电阻为 R_L 时，器件电流 δI = −(A_P·δP + …)/(Z + R_L)。
噪声项都按功率谱不相关相加；返回的是各项的方均根密度。
"""
from __future__ import annotations

import numpy as np
from scipy.constants import k as K_B


def small_signal(lump, T, I):
    """工作点的小信号量：R、β、回路增益 ℒ、阻抗 Z (Ω)、恒流电压响应度 A_P (V/W)。"""
    R, b, L = lump.R(T, I), lump.beta(T, I), lump.loop_gain(T, I)
    return {"R": R, "beta": b, "loop_gain": L, "Z": R * (1 + b) + R * L * (2 + b) / (1 - L), "A_P": L / (I * (1 - L))}


def _device_terms(lump, T, I, f_link):
    ss = small_signal(lump, T, I)
    e_j = np.sqrt(4 * K_B * T * ss["R"] * (1 + 2 * ss["beta"]))       # 器件 Johnson 噪声 (V/√Hz)
    p_tfn = np.sqrt(4 * K_B * T**2 * lump.G * f_link)                  # 热涨落噪声 (W/√Hz)
    return ss, e_j, p_tfn


def _finish(resp, terms):
    total = float(np.sqrt(sum(v**2 for v in terms.values())))
    return {"responsivity": float(resp), "noise": {k: float(v) for k, v in terms.items()}, "total": total,
            "nep": total / abs(resp)}


def voltage_readout(lump, T, I, amp, r_series, t_series=300.15, r_shunt=None, t_shunt=8.2, f_link=1.0, f=None,
                    r_sense=0.0, t_lead=150.0, c_couple=None):
    """电压前放读器件电压。r_shunt = None 是论文的恒流接法；给了 r_shunt 就是芯片上分流的电压偏置。

    f 是信号频率 (Hz)，只用来算放大器噪声的 1/f 部分；None 表示只取白噪声平台。
    r_sense 是电压引线的电阻（串在前放输入端，不流过偏置电流），t_lead 是它的等效噪声温度。
    c_couple 是隔直电容，给了 f 和 c_couple 时计入它的阻抗。放大器输入电阻 amp.r_in 与
    "器件 + 电压引线 + 隔直电容"分压，并贡献热噪声电流。
    返回字典：responsivity (V/W)、noise（各项 V/√Hz）、total，都折算到放大器输入端；nep (W/√Hz)。
    """
    ss, e_j, p_tfn = _device_terms(lump, T, I, f_link)
    Z, L = ss["Z"], ss["loop_gain"]
    e_s = np.sqrt(4 * K_B * t_series * r_series)
    if r_shunt is None:
        R_L, load = r_series, {"series": e_s}
    else:                                         # 两条支路并联的戴维南等效
        R_L = r_series * r_shunt / (r_series + r_shunt)
        e_sh = np.sqrt(4 * K_B * t_shunt * r_shunt)
        load = {"series": e_s * r_shunt / (r_series + r_shunt), "shunt": e_sh * r_series / (r_series + r_shunt)}
    k = 1.0 / (Z + R_L)
    z_c = 1 / (2j * np.pi * f * c_couple) if f is not None and c_couple else 0.0
    z_src = Z * R_L * k + r_sense + z_c                               # 从放大器输入端往回看的源阻抗
    D = abs(amp.r_in / (amp.r_in + z_src))                            # 输入电阻的分压
    terms = {name: abs(e * Z * k) * D for name, e in load.items()}    # 负载电阻的噪声电压分压到器件节点
    terms["device_johnson"] = abs(e_j * R_L * k / (1 - L)) * D
    terms["thermal_fluctuation"] = abs(p_tfn * ss["A_P"] * R_L * k) * D
    terms["lead"] = np.sqrt(4 * K_B * t_lead * r_sense) * D
    terms["amp_voltage"] = amp.e_n_at(f)
    terms["amp_current"] = amp.i_total(f) * abs(z_src) * D
    return _finish(ss["A_P"] * R_L * k * D, terms)


def _open_loop_gain(amp, f):
    """单极点运放的开环增益 A(f) = a0/(1 + j·f·a0/GBW)；f = None 取直流值 a0。"""
    return amp.a0 if f is None else amp.a0 / (1 + 1j * f * amp.a0 / amp.gbw)


def tia_readout(lump, T, I, amp, r_series, r_shunt, r_feedback, r_lead=0.0, t_series=300.15, t_shunt=8.2,
                t_lead=150.0, f_link=1.0, f=None, c_bypass=0.0, l_line=0.0, l_loop=0.0):
    """跨阻放大器读器件电流。器件用零频小信号模型；旁路电容、引线和运放的有限增益按频率 f 计入。

    电路：器件支路（阻抗 Z_d = Z + R_s∥R_sh + jωL_loop）接到旁路电容 C 所在的节点，再经引线
    （r_lead + jωL_line）到运放的反相端。从反相端往回看的源阻抗是
      Z_src = r_lead + jωL_line + Z_d/(1 + jωC·Z_d)，
    运放电压噪声的增益（噪声增益）是 NG = 1 + R_f/Z_src；开环增益 A 有限时所有项再乘 1/(1 + NG/A)。
    器件支路里的电压源 e 流进反馈电阻的电流是 e/[(1 + jωC·Z_d)·Z_src]：电容分走一部分信号电流。
    f = None 是直流（电容开路、电感短路）。responsivity（取模）和 noise 都折算到放大器输出端 (V)。
    """
    ss, e_j, p_tfn = _device_terms(lump, T, I, f_link)
    Z, L = ss["Z"], ss["loop_gain"]
    w = 0.0 if f is None else 2 * np.pi * f
    Z_d = Z + r_series * r_shunt / (r_series + r_shunt) + 1j * w * l_loop
    split = 1 + 1j * w * c_bypass * Z_d
    Z_src = r_lead + 1j * w * l_line + Z_d / split
    NG = 1 + r_feedback / Z_src
    cl = 1 / (1 + NG / _open_loop_gain(amp, f))
    g = abs(r_feedback * cl / (split * Z_src))                        # 器件支路的电压源 → 输出电压
    e_s = np.sqrt(4 * K_B * t_series * r_series) * r_shunt / (r_series + r_shunt)
    e_sh = np.sqrt(4 * K_B * t_shunt * r_shunt) * r_series / (r_series + r_shunt)
    terms = {
        "series": e_s * g, "shunt": e_sh * g,
        "lead": np.sqrt(4 * K_B * t_lead * r_lead) * abs(r_feedback * cl / Z_src),
        "feedback": np.sqrt(4 * K_B * 300.15 * r_feedback) * abs(cl),
        "device_johnson": abs(e_j / (1 - L)) * g,
        "thermal_fluctuation": abs(p_tfn * ss["A_P"]) * g,
        "amp_voltage": amp.e_n_at(f) * abs(NG * cl),
        "amp_current": amp.i_n_at(f) * r_feedback * abs(cl),
    }
    return _finish(abs(ss["A_P"]) * g, terms)


def tia_poles(lump, T, I, amp, r_series, r_shunt, r_feedback, r_lead=0.0, c_bypass=0.0, l_line=0.0, l_loop=0.0):
    """跨阻前端在工作点 (T, I) 线性化后的极点 (1/s)。有极点的实部为正即不稳定。

    状态量：器件支路电流 δI、桥区温度 δT、旁路电容电压 δV_c、引线电流 δI_l、运放输出 δV_o。
      L_loop·dδI/dt   = −(R_s∥R_sh + R(1+β))·δI − I·(∂R/∂T)·δT − δV_c
      C_th·dδT/dt     = I·R·(2+β)·δI + (ℒ − 1)·G·δT
      C·dδV_c/dt      = δI − δI_l
      L_line·dδI_l/dt = δV_c − (r_lead + R_f)·δI_l − δV_o
      dδV_o/dt        = −ω_u·(δV_o + R_f·δI_l) − (ω_u/a0)·δV_o，ω_u = 2π·GBW（单极点运放）
    不加旁路电容（c_bypass = 0）时器件支路和引线是同一条支路：δI_l = δI，两个电感相加，没有 δV_c。
    偏置引线的电感串在 2 kΩ 上，影响可以忽略，没有计入。
    """
    R, b, lg = lump.R(T, I), lump.beta(T, I), lump.loop_gain(T, I)
    a = r_series * r_shunt / (r_series + r_shunt) + R * (1 + b)
    kT, hI, hT = I * lump.dR_dT(T, I), I * R * (2 + b) / lump.C, (lg - 1) / lump.tau
    wu = 2 * np.pi * amp.gbw
    if c_bypass > 0:
        Ll, Lt = max(l_loop, 1e-15), max(l_line, 1e-15)
        A = [[-a / Ll, -kT / Ll, -1 / Ll, 0, 0],
             [hI, hT, 0, 0, 0],
             [1 / c_bypass, 0, 0, -1 / c_bypass, 0],
             [0, 0, 1 / Lt, -(r_lead + r_feedback) / Lt, -1 / Lt],
             [0, 0, 0, -wu * r_feedback, -wu * (1 + 1 / amp.a0)]]
    else:
        Lt = max(l_loop + l_line, 1e-15)
        A = [[-(a + r_lead + r_feedback) / Lt, -kT / Lt, -1 / Lt],
             [hI, hT, 0],
             [-wu * r_feedback, 0, -wu * (1 + 1 / amp.a0)]]
    return np.linalg.eigvals(np.array(A, float))


def tia_input_inductance(amp, r_feedback):
    """跨阻放大器输入端的等效电感 (H)：闭环输入阻抗 R_f/(1 + A(f)) ≈ j·2πf·R_f/(2π·GBW)。

    它串在器件的偏置回路里，与引线电感一样受回路电感上限的约束。
    """
    return r_feedback / (2 * np.pi * amp.gbw)

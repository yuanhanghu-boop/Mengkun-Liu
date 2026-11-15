"""读出前端的解析噪声预算（零频小信号；热响应是 ns 量级，50–100 kHz 处可视为零频）。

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


def tia_readout(lump, T, I, amp, r_series, r_shunt, r_feedback, r_lead=0.0, t_series=300.15, t_shunt=8.2,
                t_lead=150.0, f_link=1.0, f=None):
    """跨阻放大器读器件电流（理想虚地、带宽足够、旁路电容在信号频率下可忽略时）。

    r_lead 是器件到放大器之间的串联电阻，它算在器件的负载电阻里。
    responsivity 和 noise 都折算到放大器输出端 (V)。
    """
    ss, e_j, p_tfn = _device_terms(lump, T, I, f_link)
    Z, L = ss["Z"], ss["loop_gain"]
    r_par = r_series * r_shunt / (r_series + r_shunt)
    R_L = r_par + r_lead
    k = 1.0 / (Z + R_L)
    e_s = np.sqrt(4 * K_B * t_series * r_series) * r_shunt / (r_series + r_shunt)
    e_sh = np.sqrt(4 * K_B * t_shunt * r_shunt) * r_series / (r_series + r_shunt)
    terms = {
        "series": r_feedback * e_s * abs(k), "shunt": r_feedback * e_sh * abs(k),
        "lead": r_feedback * np.sqrt(4 * K_B * t_lead * r_lead) * abs(k),
        "feedback": np.sqrt(4 * K_B * 300.15 * r_feedback),
        "device_johnson": r_feedback * abs(e_j * k / (1 - L)),
        "thermal_fluctuation": r_feedback * abs(p_tfn * ss["A_P"] * k),
        "amp_voltage": amp.e_n_at(f) * abs(1 + r_feedback * k),        # 噪声增益 1 + R_f/(Z + R_L)
        "amp_current": amp.i_n_at(f) * r_feedback,
    }
    return _finish(r_feedback * ss["A_P"] * k, terms)


def tia_input_inductance(amp, r_feedback):
    """跨阻放大器输入端的等效电感 (H)：闭环输入阻抗 R_f/(1 + A(f)) ≈ j·2πf·R_f/(2π·GBW)。

    它串在器件的偏置回路里，与引线电感一样受回路电感上限的约束。
    """
    return r_feedback / (2 * np.pi * amp.gbw)

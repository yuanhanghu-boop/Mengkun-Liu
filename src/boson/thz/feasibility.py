"""THz 版 BOSON 的信号链与信噪比。

入射功率 P_src → 薄膜吸收 P_abs = P_src·η(f, 针尖)·A(f, T)
    η：正常态薄膜"每瓦入射功率吸收的功率"，来自针尖电磁仿真的 CSV
       （列：frequency_THz, tip_type, field_enhancement, absorbed_power_per_incident_W）
    A：超导态相对正常态的吸收比（Mattis–Bardeen，见 mattis_bardeen.py）
→ 一次谐波电压幅值 X_1 = c_1·ℜ·P_abs（ℜ：WP1 的响应度 V/W；c_1：解调系数）
→ 信噪比 SNR = (X_1/√2)/(e_n·√B)（e_n：电压噪声密度；B：等效噪声带宽）

针尖数据到位之前，η 用下面的占位模型（ASSUMED）：针尖下方的法向电场在薄膜上感应面电荷，
电荷随光频振荡需要径向面电流供给，面电流在薄膜面电阻上耗散。推导见 docs/physics_notes.md。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.constants import c as C_LIGHT, k as K_B
from scipy.integrate import quad

Z0 = 376.730313668          # 自由空间阻抗 (Ω)


def current_log_factor(cutoff_over_radius: float) -> float:
    """Λ = ∫_0^U [1 − (1+u²)^(−1/2)]²/u du：径向面电流耗散的几何因子，U = 截断半径/针尖半径。"""
    return quad(lambda u: (1 - (1 + u * u) ** -0.5) ** 2 / u, 0.0, cutoff_over_radius)[0]


def beam_waist(freq, numerical_aperture):
    """高斯光束束腰半径 w0 = λ/(π·NA) (m)。"""
    return C_LIGHT / np.asarray(freq, float) / (np.pi * numerical_aperture)


def placeholder_eta(freq, enhancement, sheet_resistance, tip_radius, numerical_aperture, cutoff):
    """占位模型：η = 4·(R_s/Z0)·(k·a)²·(a/w0)²·Λ·FE²。

    FE 是针尖下方电场相对入射场振幅的增强倍数；R_s 是该频率下薄膜的面电阻（Re Z_s）；
    a 是针尖半径；w0 是焦斑束腰；截断半径 cutoff 取薄膜的横向尺度。
    """
    k = 2 * np.pi * np.asarray(freq, float) / C_LIGHT
    w0 = beam_waist(freq, numerical_aperture)
    lam = current_log_factor(cutoff / tip_radius)
    return 4 * sheet_resistance / Z0 * (k * tip_radius) ** 2 * (tip_radius / w0) ** 2 * lam * np.asarray(enhancement) ** 2


def film_surface_resistance(freq, rho, thickness):
    """正常态薄膜的面电阻 Re(Z_s) (Ω)：膜厚小于趋肤深度时为 ρ/d，否则为 ρ/δ。"""
    freq = np.asarray(freq, float)
    delta = np.sqrt(2 * rho / (2 * np.pi * freq * 4e-7 * np.pi))
    return rho / np.minimum(thickness, delta)


def resonant_enhancement(freq, base, gain, f0, q):
    """谐振型长针尖的增强倍数（ASSUMED 的洛伦兹线型）。

    远离谐振时等于短针尖的 base；在谐振频率处是 base 的 gain 倍；品质因数 q。
    f0 可以是一个频率，也可以是多个谐振频率的列表（各阶谐振取最大的那个）。
    """
    freq = np.asarray(freq, float)
    lor = [1 / np.sqrt(1 + q**2 * (freq / f - f / freq) ** 2) for f in np.atleast_1d(f0)]
    return base * (1 + (gain - 1) * np.max(lor, axis=0))


def load_tip_table(path):
    """读取针尖 CSV。返回 {tip_type: (频率 Hz 数组, 增强倍数数组, η 数组)}，按频率排序。"""
    rows = [l.split(",") for l in Path(path).read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")][1:]
    out = {}
    for tip in sorted({r[1] for r in rows}):
        a = np.array(sorted((float(r[0]) * 1e12, float(r[2]), float(r[3])) for r in rows if r[1] == tip))
        out[tip] = (a[:, 0], a[:, 1], a[:, 2])
    return out


def check_coverage(table, freqs):
    """针尖表必须覆盖所有要用到的频率，否则 np.interp 会悄悄用端点值外推。"""
    for tip, (f, _, _) in table.items():
        lo, hi = np.min(freqs), np.max(freqs)
        if lo < f.min() or hi > f.max():
            raise ValueError(f"针尖 {tip} 的数据只覆盖 {f.min() / 1e12:g}–{f.max() / 1e12:g} THz，"
                             f"需要 {lo / 1e12:g}–{hi / 1e12:g} THz")


def noise_density(amp_noise, R, T, G, responsivity, johnson_factor=1.0):
    """电压噪声密度 (V/√Hz) 及各项：放大器、器件 Johnson 噪声、热涨落（声子）噪声。

    热涨落噪声的功率谱 4·k_B·T²·G (W²/Hz)，乘响应度折算成电压。
    johnson_factor：电阻随电流变化时 Johnson 噪声功率谱的修正 1 + 2β（一阶近似）。
    返回 (总和, 各项字典)。
    """
    parts = {"amplifier": amp_noise, "johnson": np.sqrt(4 * K_B * T * R * johnson_factor),
             "thermal_fluctuation": responsivity * np.sqrt(4 * K_B * T**2 * G)}
    return float(np.sqrt(sum(v**2 for v in parts.values()))), parts


def snr(p_src, eta, absorption_ratio, responsivity, c1, e_n, bandwidth):
    """一次谐波的信噪比（锁相输出的方均根值 / 带宽内的噪声）。"""
    return c1 * responsivity * p_src * eta * absorption_ratio / np.sqrt(2) / (e_n * np.sqrt(bandwidth))


def required_power(eta, absorption_ratio, responsivity, c1, e_n, bandwidth, target_snr=1.0):
    """达到 target_snr 所需的入射功率 (W)。"""
    return target_snr * np.sqrt(2) * e_n * np.sqrt(bandwidth) / (c1 * responsivity * eta * absorption_ratio)

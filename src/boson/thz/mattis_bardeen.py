"""Mattis–Bardeen 理论：超导薄膜在有限温度、有限频率下的复电导率 σ1 − iσ2（相对正常态 σ_n）。

记 Δ 为能隙，ħω 为光子能量，f(E) 为费米分布，
g(E) = (E² + Δ² + ħωE) / (√|E² − Δ²| · √((E + ħω)² − Δ²))，则

σ1/σ_n = (2/ħω) ∫_Δ^∞ [f(E) − f(E+ħω)]·g dE                      （热激发准粒子的吸收）
       + (1/ħω) ∫_{Δ−ħω}^{−Δ} [1 − 2f(E+ħω)]·|g| dE              （拆对吸收，仅当 ħω > 2Δ）
σ2/σ_n = (1/ħω) ∫_{max(Δ−ħω, −Δ)}^{Δ} [1 − 2f(E+ħω)]·g dE

积分端点有 1/√ 型奇点，用变量代换消去（E = Δ + x²，或 E = 中点 + 半宽·sin θ）。
内部能量以 k_B·Tc 为单位。适用于脏极限（平均自由程远小于相干长度）。
"""
from __future__ import annotations

import numpy as np
from scipy.constants import h as PLANCK, k as K_B

_XG, _WG = np.polynomial.legendre.leggauss(400)


def gap(T, tc, ratio=3.53):
    """能隙 Δ(T) (J)。Δ(0) = ratio/2·k_B·Tc；温度依赖取常用近似 tanh(1.74·√(Tc/T − 1))。"""
    T = np.asarray(T, float)
    x = np.sqrt(np.clip(tc / np.maximum(T, 1e-12) - 1.0, 0.0, None))
    return 0.5 * ratio * K_B * tc * np.tanh(1.74 * x)


def gap_frequency(T, tc, ratio=3.53):
    """能隙频率 2Δ(T)/h (Hz)。"""
    return 2 * gap(T, tc, ratio) / PLANCK


def _fermi(E, t):
    return 0.5 * (1.0 - np.tanh(E / (2.0 * t))) if t > 0 else np.where(E > 0, 0.0, 1.0)


def _quad(func, a, b):
    """[a, b] 上的 Gauss–Legendre 积分。"""
    x = 0.5 * (b - a) * _XG + 0.5 * (b + a)
    return 0.5 * (b - a) * np.sum(_WG * func(x))


def _sigma(w, t, d):
    """w = ħω/k_BTc，t = T/Tc，d = Δ/k_BTc。返回 (σ1/σ_n, σ2/σ_n)。"""
    num = lambda E: E * E + d * d + w * E

    # σ1 第一项：E = d + x²
    def i1(x):
        E = d + x * x
        return 2.0 * (_fermi(E, t) - _fermi(E + w, t)) * num(E) / (np.sqrt(x * x + 2 * d) * np.sqrt((E + w) ** 2 - d * d))
    s1 = 2.0 / w * _quad(i1, 0.0, np.sqrt(40.0 * t)) if t > 0 else 0.0

    # 两端都有 1/√ 奇点的积分：E = c + r·sin θ，dE/√((b−E)(E−a)) = dθ
    def ends(a, b, rest):
        c, r = 0.5 * (a + b), 0.5 * (b - a)
        return _quad(lambda th: rest(c + r * np.sin(th)), -np.pi / 2, np.pi / 2)

    if w > 2 * d:       # σ1 第二项：a = d − w，b = −d
        s1 += 1.0 / w * ends(d - w, -d, lambda E: (1 - 2 * _fermi(E + w, t)) * np.abs(num(E))
                             / (np.sqrt(d - E) * np.sqrt(E + w + d)))
        s2 = 1.0 / w * ends(-d, d, lambda E: (1 - 2 * _fermi(E + w, t)) * num(E)
                            / np.sqrt((E + w - d) * (E + w + d))) if d > 0 else 0.0
    else:
        s2 = 1.0 / w * ends(d - w, d, lambda E: (1 - 2 * _fermi(E + w, t)) * num(E)
                            / (np.sqrt(d + E) * np.sqrt(E + w + d)))
    return s1, s2


def sigma_ratio(freq, T, tc, ratio=3.53):
    """(σ1/σ_n, σ2/σ_n)，freq (Hz) 可以是数组。T ≥ Tc 时返回 (1, 0)。"""
    freq = np.atleast_1d(np.asarray(freq, float))
    if T >= tc:
        return np.ones(freq.size), np.zeros(freq.size)
    d, t = float(gap(T, tc, ratio)) / (K_B * tc), T / tc
    out = np.array([_sigma(PLANCK * f / (K_B * tc), t, d) for f in freq])
    return out[:, 0], out[:, 1]


def surface_resistance_ratio(freq, T, tc, ratio=3.53):
    """薄膜面电阻之比 Re(1/σ_s)/Re(1/σ_n) = (σ1/σ_n)/((σ1/σ_n)² + (σ2/σ_n)²)。

    薄膜面电阻远小于自由空间阻抗时，针尖在膜上感应的面电流由外场决定，
    吸收功率正比于 Re(1/σ)，所以这个比值就是超导态吸收相对正常态的比值。
    """
    s1, s2 = sigma_ratio(freq, T, tc, ratio)
    return s1 / (s1**2 + s2**2)

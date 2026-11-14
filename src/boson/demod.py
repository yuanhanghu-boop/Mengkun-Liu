"""针尖调制与谐波解调。

针尖高度 z(θ) = z_min + A·(1 − cos θ)，θ = Ωt，θ = 0 时针尖最低。薄膜吸收功率
P(θ) = P0·g(z)，g 是近场耦合随高度的衰减（形式是 ASSUMED）。热响应时间（ns）远小于
针尖周期（20 μs），所以信号 δV(θ) = f(P(θ))，f 是该针尖位置的静态响应曲线。
第 n 次谐波 X_n = (1/π)∫ δV(θ)·cos(nθ) dθ，即锁相放大器以针尖最低点为相位参考的同相分量。
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator


def coupling(z, decay, form="exp"):
    """近场耦合随针尖高度的衰减 g(z)，g(0) = 1。"""
    if form == "exp":
        return np.exp(-z / decay)
    if form == "power":
        return (1 + z / decay) ** -3.0
    raise ValueError(f"未知的耦合形式：{form}")


def power_waveform(p0, amplitude, decay, z_min=0.0, form="exp", n=256):
    """一个针尖周期内的吸收功率。返回 (θ, P(θ))。"""
    theta = 2 * np.pi * np.arange(n) / n
    return theta, p0 * coupling(z_min + amplitude * (1 - np.cos(theta)), decay, form)


def harmonics(theta, signal, orders=(1, 2)):
    """等间隔采样一个周期的信号，返回各次谐波的同相分量 X_n。"""
    return np.array([2 * np.mean(signal * np.cos(n * theta)) for n in orders])


def demodulate(powers, response, p0, amplitude, decay, orders=(1, 2), **kw):
    """由静态响应曲线 response(powers) 得到各次谐波。powers 递增且含 0，最大值 ≥ p0。"""
    theta, P = power_waveform(p0, amplitude, decay, **kw)
    return harmonics(theta, PchipInterpolator(powers, response)(P), orders)

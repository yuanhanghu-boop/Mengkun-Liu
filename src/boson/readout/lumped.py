"""集总电–热模型：把桥区当作一个热节点，分析偏置方式对稳定性的影响。

热学：C·dT/dt = I²·R(T, I) + P_opt − G·(T − T_bath)
电学（戴维南偏置，忽略电感）：I = V_s/(R_L + R(T, I))
  恒流偏置：R_L ≫ R（论文电路：电流源串 2 kΩ）；电压偏置：R_L ≪ R（小分流电阻）。
器件：R(T, I) = R_N·F(T + I/β_I − Tc*)，F 是宽度为 w 的 logistic 台阶。
  这是 WP1 的临界电流模型：电流 I 使转变温度降低 I/β_I。

转变边缘传感器 (TES) 的小信号理论（Irwin & Hilton 2005）：
  α = ∂lnR/∂lnT|_I，β = ∂lnR/∂lnI|_T，回路增益 ℒ = P_J·α/(G·T)，τ = C/G，
  τ_eff = τ·(1 + β + R_L/R)/(1 + β + R_L/R + (1 − R_L/R)·ℒ)。
  R_L → ∞：τ_eff = τ/(1 − ℒ)，ℒ > 1 时失稳；R_L → 0、β = 0：τ_eff = τ/(1 + ℒ)，总是稳定。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import expit, logit


class LumpedBolometer:
    """单热节点测辐射热计的通用部分。子类给出 R(T, I)、dR_dT(T, I)、beta(T, I)、r_min 以及 G、C。"""

    @property
    def tau(self):
        return self.C / self.G

    def alpha(self, T, I):
        return T * self.dR_dT(T, I) / self.R(T, I)

    def loop_gain(self, T, I):
        return I**2 * self.dR_dT(T, I) / self.G          # = P_J·α/(G·T)

    def tau_eff(self, T, I, R_L):
        """有效热时间常数（忽略电感）。负值表示不稳定。"""
        r, b, L = R_L / self.R(T, I), self.beta(T, I), self.loop_gain(T, I)
        return self.tau * (1 + b + r) / (1 + b + r + (1 - r) * L)

    def max_load_resistance(self, T, I):
        """保持稳定的最大负载电阻（忽略电感）：R·(1 + β + ℒ)/(ℒ − 1)；ℒ ≤ 1 时为无穷大。"""
        L = self.loop_gain(T, I)
        return self.R(T, I) * (1 + self.beta(T, I) + L) / (L - 1) if L > 1 else np.inf

    def max_inductance(self, T, I, R_L):
        """保持稳定的最大串联电感：τ_el·(ℒ − 1) < τ，τ_el = L/(R_L + R·(1 + β))；ℒ ≤ 1 时为无穷大。"""
        L = self.loop_gain(T, I)
        return self.tau * (R_L + self.R(T, I) * (1 + self.beta(T, I))) / (L - 1) if L > 1 else np.inf

    def ringing_inductance(self, T, I, R_L):
        """串联电感在 (L₋, L₊) 之间时小信号响应是振荡的（衰减或增长）；返回 (L₋, L₊)，不存在时返回 None。

        线性化的两个状态量 (δI, δT)：迹 = −a/L − (1 − ℒ)/τ，行列式 = D/(L·τ)，
        a = R_L + R·(1 + β)，D = R·(1 + β + ℒ) + R_L·(1 − ℒ)。迹² < 4·行列式时特征值为复数。
        L < L₋ 时响应单调（不振铃）；ℒ > 1 时稳定上限 max_inductance 落在 L₋ 与 L₊ 之间。
        """
        R, b, lg = self.R(T, I), self.beta(T, I), self.loop_gain(T, I)
        a, D = R_L + R * (1 + b), R * (1 + b + lg) + R_L * (1 - lg)
        # 以 x = 1/L 为未知数：a²x² + (2a(1 − ℒ) − 4D)·x/τ + (1 − ℒ)²/τ² = 0
        p, q = (2 * a * (1 - lg) - 4 * D) / self.tau, (1 - lg) ** 2 / self.tau**2
        disc = p * p - 4 * a * a * q
        if disc <= 0 or p >= 0:
            return None
        x1, x2 = (-p - np.sqrt(disc)) / (2 * a * a), (-p + np.sqrt(disc)) / (2 * a * a)
        return 1 / x2, (1 / x1 if x1 > 0 else np.inf)

    def current_responsivity(self, T, I, R_L):
        """零频电流响应度 dI/dP (A/W)：s_I = −(1/(I·R))·[1 − R_L/R + (1 + β + R_L/R)/ℒ]⁻¹。"""
        R, r = self.R(T, I), R_L / self.R(T, I)
        return -1.0 / (I * R * (1 - r + (1 + self.beta(T, I) + r) / self.loop_gain(T, I)))

    # ---- 一般偏置下的电流、稳态与时域 ----
    def current(self, T, V_s, R_L):
        """给定温度下电路方程 I·(R_L + R(T, I)) = V_s 的解。"""
        hi = V_s / (R_L + self.r_min)                   # R ≥ r_min，所以 I 不会超过它；R_L = 0 也成立
        return brentq(lambda I: I * (R_L + self.R(T, I)) - V_s, 0.0, hi)

    def heat_balance(self, T, T_bath, V_s, R_L, P_opt=0.0):
        """净加热功率 I²R + P_opt − G·(T − T_bath)；等于 C·dT/dt。"""
        I = self.current(T, V_s, R_L)
        return I**2 * self.R(T, I) + P_opt - self.G * (T - T_bath)

    def steady_states(self, T_bath, V_s, R_L, P_opt=0.0, T_max=None, n=4000):
        """所有稳态 [(T, I, 是否稳定), ...]。多于一个稳定态即电热双稳。"""
        Ts = np.linspace(T_bath, T_max or self.t_scan_max, n)
        g = np.array([self.heat_balance(T, T_bath, V_s, R_L, P_opt) for T in Ts])
        out = []
        for k in np.where(np.sign(g[:-1]) * np.sign(g[1:]) < 0)[0]:
            T = brentq(self.heat_balance, Ts[k], Ts[k + 1], args=(T_bath, V_s, R_L, P_opt))
            out.append((T, self.current(T, V_s, R_L), bool(g[k] > 0)))     # 由正变负 = 稳定
        return out

    def simulate(self, T0, t_end, T_bath, V_s, R_L, P_opt=lambda t: 0.0, n=400, t_breaks=()):
        """时域积分 C·dT/dt = …（电流瞬时跟随）。返回 (t, T, I)。

        P_opt(t) 有跳变时，把跳变时刻放进 t_breaks：积分在这些时刻分段，积分器不会跨越间断。
        """
        rhs = lambda t, y: [self.heat_balance(y[0], T_bath, V_s, R_L, P_opt(t)) / self.C]
        edges = [0.0, *sorted(b for b in t_breaks if 0.0 < b < t_end), t_end]
        ts, Ts, y0 = [], [], T0
        for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
            te = np.linspace(a, b, max(int(round(n * (b - a) / t_end)), 2))
            # 段内功率取区间中点的值：对分段常数的 P_opt 是精确的，且不受端点处取值歧义的影响
            seg = (lambda t, y, tm=0.5 * (a + b): [self.heat_balance(y[0], T_bath, V_s, R_L, P_opt(tm)) / self.C]) \
                if len(edges) > 2 else rhs
            sol = solve_ivp(seg, (a, b), [y0], t_eval=te, method="LSODA", rtol=1e-8, atol=1e-12)
            if not sol.success:
                raise RuntimeError(f"时域积分失败：{sol.message}")
            ts.append(sol.t if k == 0 else sol.t[1:])
            Ts.append(sol.y[0] if k == 0 else sol.y[0][1:])
            y0 = sol.y[0][-1]
        t, T = np.concatenate(ts), np.concatenate(Ts)
        return t, T, np.array([self.current(Ti, V_s, R_L) for Ti in T])


@dataclass
class LumpedBridge(LumpedBolometer):
    R_n: float       # 桥区正常态电阻 (Ω)
    tc: float        # 零电流转变温度 Tc* (K)
    width: float     # 转变宽度 w (K)
    beta_I: float    # 临界电流斜率 dI_c/dT 的绝对值 (A/K)
    G: float         # 到热沉的热导 (W/K)
    C: float         # 热容 (J/K)
    floor: float = 1e-4   # 超导态电阻下限（相对 R_n）

    @property
    def r_min(self):
        return self.R_n * self.floor

    @property
    def t_scan_max(self):
        return self.tc + 5.0

    def _f(self, T, I):
        return expit((T + np.abs(I) / self.beta_I - self.tc) / self.width)

    def R(self, T, I):
        return self.R_n * (self.floor + (1 - self.floor) * self._f(T, I))

    def dR_dT(self, T, I):
        f = self._f(T, I)
        return self.R_n * (1 - self.floor) * f * (1 - f) / self.width

    def beta(self, T, I):
        """∂lnR/∂lnI：电流的影响与温度的影响只差一个因子 1/β_I。"""
        return np.abs(I) * self.dR_dT(T, I) / (self.beta_I * self.R(T, I))

    # ---- 工作点 ----
    def operating_point(self, T_bath, fraction, P_opt=0.0):
        """电阻为 fraction·R_n 的稳态工作点 (T, I)；不存在（T_bath 太高）时返回 None。

        转变函数的取值固定了 T + I/β_I；再由能量平衡 G·(T − T_bath) = I²R + P_opt 解出 I。
        工作点本身与偏置方式无关，偏置方式只决定它是否稳定。
        """
        f = (fraction - self.floor) / (1 - self.floor)
        T_edge = self.tc + self.width * logit(f)         # T + I/β_I
        R = fraction * self.R_n
        a, b, c = R, self.G / self.beta_I, -(self.G * (T_edge - T_bath) - P_opt)
        if c >= 0:
            return None
        I = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
        return T_edge - I / self.beta_I, I


@dataclass
class PTCThermistor(LumpedBolometer):
    """室温台架上的"转变边缘"替身：开关型 PTC 热敏电阻。

    R(T) = R25·(1 + exp(a·(T − T_ref)))，再与 R_max 并联（高阻端饱和）。T_ref 是电阻升到
    最小值 2 倍的温度（厂商的定义）；a 是 T_ref 以上的温度系数 (1/K)。忽略电阻随电压的变化，
    所以 β = 0。参数应以实测为准。
    """

    R25: float        # 低温端电阻 (Ω)
    T_ref: float      # 参考（开关）温度 (K)
    a: float          # 温度系数 (1/K)
    G: float          # 耗散常数 (W/K)
    C: float          # 热容 (J/K)
    R_max: float = 1e6

    @property
    def r_min(self):
        return self.R25 * 0.5

    @property
    def t_scan_max(self):
        return self.T_ref + 150.0

    def _raw(self, T):
        return self.R25 * (1 + np.exp(np.clip(self.a * (T - self.T_ref), -50.0, 50.0)))

    def R(self, T, I=0.0):
        raw = self._raw(T)
        return raw * self.R_max / (raw + self.R_max)

    def dR_dT(self, T, I=0.0):
        raw = self._raw(T)
        return self.a * (raw - self.R25) * (self.R_max / (raw + self.R_max)) ** 2

    def beta(self, T, I=0.0):
        return 0.0

    def temperature(self, R):
        """由电阻反推温度（R(T) 单调）。"""
        raw = R * self.R_max / (self.R_max - R)
        return self.T_ref + np.log(raw / self.R25 - 1) / self.a

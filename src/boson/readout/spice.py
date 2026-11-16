"""ngspice 网表：电–热行为模型的器件 + 三种读出前端。经子进程调用 `ngspice -b`。

器件用行为源实现集总模型（lumped.LumpedBridge）：
  电学：V = I·R(T, I)，R = R_n·[ε + (1 − ε)·½(1 + tanh((T + |I|/β_I − Tc*)/(2w)))]
  热学：热节点的电压是温度减去工作点温度 T₀（单位 K）；电流代表功率，1 A = 1 nW（乘 KS），
        热导、热容同样乘 KS。C·dT/dt = I·V + P_opt − G·(T − T_bath)
        节点存的是 T − T₀ 而不是 T：信号只有 μK 量级，存绝对温度（约 8 K）时 ngspice 的相对容差
        （reltol × 8 K）比信号还大，步长控制不起作用。

三种前端：
  current：论文的接法，偏置源串 2 kΩ（恒流），电压前放经隔直电容读器件电压。
  shunt  ：芯片上的分流电阻与器件并联（电压偏置），仍用电压前放读器件电压。
  tia    ：分流电阻提供电压偏置，器件电流流进跨阻放大器。

噪声源：室温电阻（偏置串联电阻、反馈电阻）的热噪声由 ngspice 自己算（电路温度 300.15 K）；
其余的——低温分流电阻、跨温区的引线电阻、器件 Johnson 噪声、热涨落噪声、放大器的电压和电流噪声——
都用"1 Ω 参考电阻的噪声 × 受控源增益"注入，幅度在生成网表时算好。
"""
from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.constants import k as K_B

KS = 1e9                                        # 热学量的缩放：1 A 代表 1 nW
T_REF = 300.15                                  # ngspice 默认电路温度 27 °C
E_REF = np.sqrt(4 * K_B * T_REF * 1.0)          # 1 Ω 参考电阻的电压噪声 (V/√Hz)
SOURCES = ("series", "shunt", "lead", "feedback", "device_johnson", "thermal_fluctuation", "amp_voltage", "amp_current")


@dataclass
class Amplifier:
    """放大器的输入噪声和带宽。电压前放：gain 为电压增益；跨阻放大器：用 gbw 和反馈网络。"""

    name: str
    e_n: float                 # 输入电压噪声的白噪声平台 (V/√Hz)
    i_n: float                 # 输入电流噪声的白噪声平台 (A/√Hz)
    gbw: float = 45e6          # 增益带宽积 (Hz)
    gain: float = 100.0        # 电压前放的增益
    r_in: float = 100e6        # 电压前放输入端到地的电阻 (Ω)：给输入偏置电流提供直流回路；它的热噪声算在电流噪声里
    fc_e: float = 0.0          # 电压噪声的 1/f 拐角频率 (Hz)
    fc_i: float = 0.0          # 电流噪声的 1/f 拐角频率 (Hz)
    r_fb: float = 0.0          # 电压前放的增益电阻网络 R_F ∥ R_G (Ω)；它的热噪声和反相端电流噪声折算到输入端
    a0: float = 1e6            # 直流开环增益（只用于跨阻放大器；单极点模型的极点在 gbw/a0）

    def e_n_at(self, f=None):
        """折算到输入端的电压噪声：运放的 e_n·√(1 + fc_e/f)，加上增益电阻网络的贡献。

        增益电阻网络：4·k_B·T·r_fb 的热噪声，以及反相端电流噪声流过 r_fb。f = None 取白噪声平台
        （网表里电压前放用的就是它）。跨阻放大器的反馈电阻在网表里单独建模，用时取 r_fb = 0。
        """
        e2 = self.e_n**2 * (1 if f is None else 1 + self.fc_e / f)
        return np.sqrt(e2 + 4 * K_B * T_REF * self.r_fb + (self.i_n_at(f) * self.r_fb) ** 2)

    def i_n_at(self, f=None):
        return self.i_n if f is None else self.i_n * np.sqrt(1 + self.fc_i / f)

    def i_total(self, f=None):
        """电压前放输入端的总电流噪声：运放的电流噪声与输入电阻的热噪声电流（300.15 K）的方和根。"""
        return np.sqrt(self.i_n_at(f) ** 2 + 4 * K_B * T_REF / self.r_in)


@dataclass
class Wiring:
    """偏置和读出回路里的寄生参数与元件值。"""

    r_series: float = 2000.0       # 偏置源的串联电阻 (Ω)，室温
    l_lead: float = 1e-6           # 室温到低温端引线的电感 (H)
    r_shunt: float = 0.5           # 分流电阻 (Ω)，低温端
    l_loop: float = 0.1e-9         # 分流电阻–器件回路的电感 (H)
    r_sense: float = 0.0           # 电压引线的电阻 (Ω)，串在电压前放的输入端（current、shunt 前端）
    r_lead: float = 0.0            # 器件到跨阻放大器之间的引线电阻 (Ω)（只对 tia 前端有意义）
    l_tia: float = 0.0             # 器件到跨阻放大器之间的引线电感 (H)（只对 tia 前端有意义）
    c_bypass: float = 0.0          # 器件低端到地的旁路电容 (F)（只对 tia 前端有意义；0 = 不加）
    t_cold: float = 8.2            # 低温端元件的温度 (K)
    t_lead: float = 150.0          # 跨越室温和低温端的引线电阻的等效噪声温度 (K)
    c_couple: float = 1e-6         # 隔直电容 (F)
    r_feedback: float = 1e4        # 跨阻放大器的反馈电阻 (Ω)
    c_feedback: float = 0.0        # 反馈电容 (F)；0 = 不加
    f_link: float = 1.0            # 热涨落噪声的修正因子 F（0.43–1）
    noisy: dict = field(default_factory=lambda: {k: 1 for k in SOURCES})


def _noise_gen(tag, node_p, node_n, kind, amplitude, on):
    """用 1 Ω 参考电阻的噪声产生幅度为 amplitude 的噪声源。kind = 'v' 串联电压源，'i' 并联电流源。"""
    ref = f"Rn{tag} nz{tag} 0 1 noisy={on}"
    g = amplitude / E_REF
    src = (f"En{tag} {node_p} {node_n} nz{tag} 0 {g:.6e}" if kind == "v"
           else f"Gn{tag} {node_n} {node_p} nz{tag} 0 {g:.6e}")
    return [ref, src]


def _resistor_at(tag, n1, n2, value, temperature, on):
    """噪声温度为 temperature 的电阻：无噪声电阻串一个幅度 √(4·k_B·T·R) 的噪声电压源。

    不用电阻的实例参数 temp：ngspice-42 的噪声分析对它不起作用，仍按电路温度 300.15 K 计算。
    """
    mid = f"{n1}x{tag}"
    return [f"R{tag} {mid} {n2} {value:g} noisy=0",
            *_noise_gen(tag, n1, mid, "v", np.sqrt(4 * K_B * temperature * value), on)]


def device(lump, T, I, wiring, top="d", bottom="0"):
    """器件的行为模型（含 Johnson 噪声和热涨落噪声源）。(T, I) 是工作点，用来设初值和噪声幅度。"""
    R, beta = lump.R(T, I), lump.beta(T, I)
    e_j = np.sqrt(4 * K_B * T * R * (1 + 2 * beta))                 # 器件 Johnson 噪声，含 1 + 2β 修正
    p_tfn = np.sqrt(4 * K_B * T**2 * lump.G * wiring.f_link)        # 热涨落噪声 (W/√Hz)
    lines = [
        f".param rn={lump.R_n:.9g} tc={lump.tc:.9g} w={lump.width:.9g} betai={lump.beta_I:.9g} fl={lump.floor:.9g}",
        f".param gth={lump.G:.9g} cth={lump.C:.9g} ks={KS:g} t0={T:.9g}",
        f"Vsen {top} dj 0",
        *_noise_gen("j", "dj", "dm", "v", e_j, wiring.noisy["device_johnson"]),
        f"Bdev dm {bottom} V = I(Vsen)*rn*(fl + (1-fl)*0.5*(1+tanh((V(temp) + t0 + abs(I(Vsen))/betai - tc)/(2*w))))",
        # 焦耳热按器件端电压（含 Johnson 噪声电压）计算：这是电路实际交给器件的功率，
        # 噪声分析由此得到 TES 理论里电热反馈对 Johnson 噪声的放大（恒流）或抑制（电压偏置）
        f"Bheat 0 temp I = ks*(I(Vsen)*V(dj,{bottom}) + V(popt))",
        "Rth temp tbath {1/(ks*gth)} noisy=0",
        "Cth temp 0 {ks*cth} ic=0",
        *_noise_gen("t", "temp", "0", "i", KS * p_tfn, wiring.noisy["thermal_fluctuation"]),
    ]
    return lines


def _preamp(amp, wiring, node_in, v_dc):
    """电压前放：电压引线的电阻、隔直电容（初始电压 v_dc）、输入电阻、输入噪声、单极点增益。输出节点 out。"""
    f_pole = amp.gbw / amp.gain
    return [
        *_resistor_at("sl", node_in, "psl", max(wiring.r_sense, 1e-6), wiring.t_lead, wiring.noisy["lead"]),
        f"Cc psl pin {wiring.c_couple:g} ic={v_dc:.9g}",
        f"Rin pin 0 {amp.r_in:g} noisy={wiring.noisy['amp_current']}",
        *_noise_gen("e", "pin2", "pin", "v", amp.e_n_at(), wiring.noisy["amp_voltage"]),
        *_noise_gen("c", "pin", "0", "i", amp.i_n, wiring.noisy["amp_current"]),
        f"Gamp 0 px pin2 0 1m",
        f"Ramp px 0 {amp.gain / 1e-3:g} noisy=0",
        f"Camp px 0 {1e-3 / (2 * np.pi * f_pole * amp.gain):.6e}",
        "Eout out 0 px 0 1",
    ]


def frontend(kind, lump, T_bath, T, I, amp, wiring):
    """返回 (网表行, 初始条件说明)。偏置源电压取得使稳态工作点正好是 (T, I)。"""
    R = lump.R(T, I)
    w = wiring
    head = [f"* BOSON readout front end: {kind}; operating point T = {T:.5f} K, I = {I * 1e6:.3f} uA, R = {R:.4f} ohm",
            f"Vtb tbath 0 DC {T_bath - T:.9g}"]
    dev = device(lump, T, I, w)
    if kind == "current":
        Vb = I * (w.r_series + R)
        net = [f"Vb nb 0 DC {Vb:.9g} AC 0",
               f"Rs nb nl {w.r_series:g} noisy={w.noisy['series']}",
               f"Ll nl d {w.l_lead:g} ic={I:.9g}",
               *dev, *_preamp(amp, w, "d", I * R)]
    elif kind == "shunt":
        I_sh = I * R / w.r_shunt
        Vb = (I + I_sh) * w.r_series + I * R
        net = [f"Vb nb 0 DC {Vb:.9g} AC 0",
               f"Rs nb nl {w.r_series:g} noisy={w.noisy['series']}",
               f"Ll nl s {w.l_lead:g} ic={I + I_sh:.9g}",
               *_resistor_at("sh", "s", "0", w.r_shunt, w.t_cold, w.noisy["shunt"]),
               f"Lp s d {w.l_loop:g} ic={I:.9g}",
               *dev, *_preamp(amp, w, "d", I * R)]
    elif kind == "tia":
        if amp.r_fb != 0:
            raise ValueError("跨阻放大器的反馈电阻在网表里单独建模，放大器对象的 r_fb 必须为 0")
        a0 = amp.a0                                       # 运放的直流开环增益
        r_lead = max(w.r_lead, 1e-6)
        v_inv = I * w.r_feedback / (1 + a0)               # 反相端的直流电压（有限增益下不严格为 0）
        v_out = -a0 * v_inv
        V_node = I * (R + r_lead) + v_inv
        I_sh = V_node / w.r_shunt
        Vb = (I + I_sh) * w.r_series + V_node
        net = [f"Vb nb 0 DC {Vb:.9g} AC 0",
               f"Rs nb nl {w.r_series:g} noisy={w.noisy['series']}",
               f"Ll nl s {w.l_lead:g} ic={I + I_sh:.9g}",
               *_resistor_at("sh", "s", "0", w.r_shunt, w.t_cold, w.noisy["shunt"]),
               f"Lp s d {w.l_loop:g} ic={I:.9g}",
               *device(lump, T, I, w, top="d", bottom="dl"),
               *([f"Cbyp dl 0 {w.c_bypass:g} ic={v_inv + I * r_lead:.9g}"] if w.c_bypass > 0 else []),
               *_resistor_at("ld", "dl", "nlt", r_lead, w.t_lead, w.noisy["lead"]),
               f"Lt nlt ninv {max(w.l_tia, 1e-15):g} ic={I:.9g}",
               *_noise_gen("e", "ninv2", "ninv", "v", amp.e_n, w.noisy["amp_voltage"]),
               *_noise_gen("c", "ninv", "0", "i", amp.i_n, w.noisy["amp_current"]),
               "Gop 0 px 0 ninv2 1m",
               f"Rop px 0 {a0 / 1e-3:g} noisy=0",
               f"Cop px 0 {1e-3 / (2 * np.pi * amp.gbw):.6e} ic={v_out:.9g}",
               "Eout out 0 px 0 1",
               f"Rf out ninv {w.r_feedback:g} noisy={w.noisy['feedback']}",
               *([f"Cf out ninv {w.c_feedback:g} ic={v_out - v_inv:.9g}"] if w.c_feedback > 0 else [])]
    else:
        raise ValueError(f"未知的前端：{kind}")
    return head + net


def netlist(kind, lump, T_bath, frac, amp, wiring, analysis, *, power_step=1e-12, t_step=None, t_stop=None,
            t_print=None, f_range=(1e3, 1e9), out="out"):
    """完整网表（含 .control 段）。analysis = 'tran'（光功率台阶）、'ac'（光功率的小信号响应）或 'noise'。

    frac 是工作点 R/R_n。输出数据写到当前目录的 {out}.txt。瞬态：t_step 时刻加光功率台阶，算到 t_stop，
    内部步长不超过 τ/10，输出文件里是每个内部步长上的值（批处理模式下 wrdata 不按 t_print 抽点；
    t_print 只是 tran 命令要求的参数）。v(temp) 是 T − T₀（T₀ 为工作点温度）。
    """
    T, I = lump.operating_point(T_bath, frac)
    lines = frontend(kind, lump, T_bath, T, I, amp, wiring)
    # 容差：热节点存的是 T − T₀（μK 量级），电压的绝对容差取 0.1 nK；相对容差不能再小，否则在很小的步长下
    # 旁路电容的伴随电导 C/h 很大，牛顿迭代的收敛判断落到舍入误差以下，ngspice 报"Timestep too small"
    opts = ".options reltol=1e-4 abstol=1e-13 vntol=1e-10 method=trap"
    probe = "v(d) v(temp) i(Vsen) v(out)"
    if analysis == "tran":
        t_step = t_step if t_step is not None else 5 * lump.tau
        t_stop = t_stop if t_stop is not None else 60 * lump.tau
        t_print = t_print if t_print is not None else lump.tau / 50
        # 光功率台阶用光滑的 tanh（上升时间约 τ），不用 PWL：PWL 的拐点是断点，ngspice 在断点处把步长缩得很小
        lines += [f"Bp popt 0 V = {power_step:.6e}*0.5*(1 + tanh((time - {t_step:.6e})/{lump.tau / 5:.4e}))", opts,
                  # 只保存要输出的量：否则 ngspice 把所有节点和支路在每个内部步长上的值都留在内存里（长记录有几百万步）
                  f".save {probe}",
                  ".control", f"tran {t_print:.4e} {t_stop:.6e} 0 {lump.tau / 10:.4e} uic",
                  f"wrdata {out}.txt {probe}", ".endc"]
    else:
        lines += ["Vp popt 0 DC 0 AC 1", opts,
                  f".nodeset v(temp)=0 v(d)={I * lump.R(T, I):.9g}", ".control"]
        if analysis == "ac":
            lines += [f"ac dec 20 {f_range[0]:g} {f_range[1]:g}", f"wrdata {out}.txt v(out) v(d) i(Vsen)"]
        elif analysis == "noise":
            lines += [f"noise v(out) Vb dec 20 {f_range[0]:g} {f_range[1]:g}", "setplot noise1",
                      f"wrdata {out}.txt onoise_spectrum"]
        else:
            raise ValueError(f"未知的分析：{analysis}")
        lines += [".endc"]
    return "\n".join(lines + [".end", ""])


def run(text, out="out", timeout=900):
    """在临时目录里运行 ngspice，返回输出数据（二维数组）。

    仿真中止时抛出 RuntimeError：ngspice 在"Timestep too small"之后仍会把已算出的那一段写进输出文件，
    所以不能只看输出文件是否存在。
    """
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "run.cir").write_text(text)
        r = subprocess.run(["ngspice", "-b", "run.cir"], cwd=tmp, capture_output=True, text=True, timeout=timeout)
        log = r.stdout + r.stderr
        f = Path(tmp) / f"{out}.txt"
        bad = [l.strip() for l in log.splitlines() if "too small" in l or "aborted" in l or "rror" in l]
        if not f.exists() or "aborted" in log or "too small" in log:
            raise RuntimeError("ngspice 仿真中止或没有输出：" + " | ".join(bad[:3]))
        return np.loadtxt(f)


def transient(kind, lump, T_bath, frac, amp, wiring, **kw):
    """光功率台阶的瞬态响应。

    返回字典：t、器件电压 V、温度 T、温度变化 dT = T − T₀、器件电流 I、前端输出 out，以及台阶的时刻 t_step 和大小 power_step。
    """
    d = run(netlist(kind, lump, T_bath, frac, amp, wiring, "tran", **kw))
    t_stop = kw.get("t_stop") if kw.get("t_stop") is not None else 60 * lump.tau
    if d[-1, 0] < 0.999 * t_stop:
        raise RuntimeError(f"ngspice 瞬态只算到 {d[-1, 0]:.3e} s，没有到 {t_stop:.3e} s")
    T0 = lump.operating_point(T_bath, frac)[0]
    return {"t": d[:, 0], "V": d[:, 1], "T": T0 + d[:, 3], "dT": d[:, 3], "I": d[:, 5], "out": d[:, 7],
            "t_step": kw.get("t_step") if kw.get("t_step") is not None else 5 * lump.tau,
            "power_step": kw.get("power_step", 1e-12)}


def is_stable(result, tol=1e-4):
    """由光功率台阶的瞬态判断工作点是否稳定。三个条件都满足才算稳定：

    1. 记录的后 30% 里温度的摆幅小于 tol（没有持续振荡）；
    2. 结束时离工作点的距离小于 tol（没有失控到别的状态）；
    3. 后 30% 的摆幅不超过此前 30% 的 1.05 倍（没有缓慢增长的振荡；摆幅小于 1e-3·tol 时不判）。
    tol 的单位是 K，对应 1 pW 的台阶，按台阶大小成比例放大。

    适用范围（超出时报错或要另行判断）：
    - 只用于小信号：台阶不超过 10 pW（容差不超过 1 mK，转变宽度的十分之一）。更大的台阶下容差会大到分不清失控。
    - 台阶必须加在记录的前 40% 之内。
    - 增长率低于约 0.16/t_stop 的振荡分辨不出来（记录要够长，或者用线性化模型的极点判断）。
    - 稳定但直流响应超过 100 μK/pW 的工作点（τ_eff/τ 大于约 14，即离稳定边界很近）会被判成不稳定。
    """
    t, dT = result["t"], result["dT"]
    power_step = result.get("power_step", 1e-12)
    if power_step > 1e-11:
        raise ValueError("is_stable 只用于小信号：光功率台阶不能超过 10 pW")
    if result.get("t_step", 0.0) > 0.4 * t[-1]:
        raise ValueError("光功率台阶必须加在记录的前 40% 之内")
    tol = tol * power_step / 1e-12
    late, prev = dT[t > 0.7 * t[-1]], dT[(t > 0.4 * t[-1]) & (t <= 0.7 * t[-1])]
    growing = np.ptp(late) > 1.05 * np.ptp(prev) and np.ptp(late) > 1e-3 * tol
    return bool(np.ptp(late) < tol and abs(late[-1]) < tol and not growing)


def responsivity(kind, lump, T_bath, frac, amp, wiring, **kw):
    """前端输出对吸收功率的小信号响应 (V/W) 随频率的变化。返回 (f, 复数响应, 器件电流响应 A/W)。"""
    d = run(netlist(kind, lump, T_bath, frac, amp, wiring, "ac", **kw))
    return d[:, 0], d[:, 1] + 1j * d[:, 2], d[:, 7] + 1j * d[:, 8]


def output_noise(kind, lump, T_bath, frac, amp, wiring, **kw):
    """前端输出端的电压噪声密度 (V/√Hz) 随频率的变化。返回 (f, 噪声)。"""
    d = run(netlist(kind, lump, T_bath, frac, amp, wiring, "noise", **kw))
    return d[:, 0], d[:, 1]


def noise_breakdown(kind, lump, T_bath, frac, amp, wiring, freqs=(50e3, 100e3), **kw):
    """各噪声源单独打开时的输出噪声和它们的方和根。返回 {源: 各频点的噪声 (V/√Hz)}，另含 "total"。

    网表里放大器的噪声源是白噪声；这里把两个放大器项按 1/f 拐角换算到各频点。
    """
    freqs = np.asarray(freqs, float)
    out = {}
    for src in SOURCES:
        w = Wiring(**{**wiring.__dict__, "noisy": {k: int(src == k) for k in SOURCES}})
        f, n = output_noise(kind, lump, T_bath, frac, amp, w, **kw)
        out[src] = np.interp(freqs, f, n)
    out["amp_voltage"] = out["amp_voltage"] * amp.e_n_at(freqs) / amp.e_n_at()
    if kind == "tia":
        out["amp_current"] = out["amp_current"] * amp.i_n_at(freqs) / amp.i_n if amp.i_n > 0 else out["amp_current"]
    else:
        out["amp_current"] = out["amp_current"] * amp.i_total(freqs) / amp.i_total()
    out["total"] = np.sqrt(sum(v**2 for v in out.values()))
    return out

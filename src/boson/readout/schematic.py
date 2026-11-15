"""三种读出前端的原理图（schemdraw）。元件值由调用者给出，只用于标注。"""
from __future__ import annotations

import schemdraw
import schemdraw.elements as elm


def _bias(d, label_rs):
    """偏置源、串联电阻和引线电感；返回引线末端的元件。"""
    d += elm.Ground()
    d += elm.SourceV().up().label("$V_b$")
    d += elm.Resistor().right().label(label_rs)
    return d.add(elm.Inductor2().right().label("$L_{lead}$"))


def _preamp(d, at, label, rsl="$R_{lead}$\n(sense leads)", rin="$R_{in}$"):
    """电压前放的输入支路：电压引线的电阻、隔直电容、输入端到地的电阻（给输入偏置电流提供直流回路）。"""
    d += elm.Line().right().at(at).length(1.0)
    d += elm.Resistor().right().label(rsl)
    d += elm.Capacitor().right().label("$C_c$")
    n = d.add(elm.Dot())
    d += elm.Resistor().down().label(rin, "top")
    d += elm.Ground()
    d += elm.Line().right().at(n.center).length(1.8)
    amp = d.add(elm.Opamp(leads=False).anchor("in2").flip())
    d += elm.Line().right().at(amp.out).length(1.0).label("to lock-in", "right")
    d += elm.Line().left().at(amp.in1).length(0.5)
    d += elm.Ground()
    d += elm.Label().at((amp.center[0] + 0.3, amp.center[1] - 2.3)).label(label, fontsize=10)


def draw_current(ax, rs="2 kΩ (300 K)", amp="voltage preamp", **kw):
    """(a) 论文的接法：恒流偏置，电压前放读器件电压。"""
    d = schemdraw.Drawing(canvas=ax)
    d.config(unit=2.4, fontsize=11)
    end = _bias(d, rs)
    top = d.add(elm.Dot().at(end.end))
    d += elm.ResistorVar().down().label("bridge\n$R(T, I)$", "bottom")
    d += elm.Ground()
    _preamp(d, top.center, amp, **kw)
    d.draw(show=False)


def draw_shunt(ax, rs="2 kΩ (300 K)", rsh="$R_{sh}$ 0.5 Ω\n(on chip)", amp="voltage preamp", **kw):
    """(c) 芯片上的分流电阻给器件加电压偏置，仍用电压前放读器件电压。"""
    d = schemdraw.Drawing(canvas=ax)
    d.config(unit=2.4, fontsize=11)
    end = _bias(d, rs)
    s = d.add(elm.Dot().at(end.end))
    d += elm.Resistor().down().label(rsh, "bottom")
    d += elm.Ground()
    d += elm.Inductor2().right().at(s.center).label("$L_{loop}$")
    top = d.add(elm.Dot())
    d += elm.ResistorVar().down().label("bridge", "bottom")
    d += elm.Ground()
    _preamp(d, top.center, amp, **kw)
    d.draw(show=False)


def draw_tia(ax, rs="2 kΩ (300 K)", rsh="$R_{sh}$\n(on chip)", rf="$R_f$", cb="$C_{byp}$\n(at chip)", amp="op-amp"):
    """(b) 分流电阻给器件加电压偏置，器件电流经引线流进室温的跨阻放大器；芯片旁加旁路电容。"""
    d = schemdraw.Drawing(canvas=ax)
    d.config(unit=2.4, fontsize=11)
    end = _bias(d, rs)
    s = d.add(elm.Dot().at(end.end))
    d += elm.Resistor().down().label(rsh, "bottom")
    d += elm.Ground()
    d += elm.Inductor2().right().at(s.center).label("$L_{loop}$")
    d += elm.ResistorVar().right().label("bridge")
    n = d.add(elm.Dot())
    d += elm.Capacitor().down().label(cb, "bottom")
    d += elm.Ground()
    d += elm.Resistor().right().at(n.center).label("$R_{line}$")
    d += elm.Inductor2().right().label("$L_{line}$")
    inv = d.add(elm.Dot())
    op = d.add(elm.Opamp(leads=False).anchor("in1"))
    d += elm.Line().left().at(op.in2).length(0.5)
    d += elm.Ground()
    d += elm.Line().up().at(inv.center).length(1.8)
    d += elm.Resistor().right().label(rf).tox(op.out)
    d += elm.Line().down().toy(op.out)
    d += elm.Dot()
    d += elm.Line().right().length(1.0).label("to lock-in", "right")
    d += elm.Label().at((op.center[0], op.center[1] - 1.6)).label(amp, fontsize=10)
    d.draw(show=False)

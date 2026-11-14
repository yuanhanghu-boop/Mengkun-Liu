"""临界电流：偏置电流使转变向低温平移。

弱连接的临界电流在 Tc 附近随温度近似线性变化（Fig. 4(a)）：I_c(T) = β·(Tc − T)。
等价的局部说法：面电流密度为 K (A/m) 的地方，转变温度降低 ΔT = K/(β_j·d)，
β_j (A/(m²·K)) 是临界电流密度对温度的斜率，d 是膜厚。

简化（ASSUMED）：电流密度的空间分布取均匀电导率下的势流分布，不随局部电阻率重新分布。
这样恒流偏置下平移量是固定的逐单元偏移，求解器和雅可比矩阵都不用改。只支持恒流偏置。
"""
from __future__ import annotations

import copy

from .electrical import ShiftedLaw


def bias_shift(pattern, current, film, beta_j, ref_current=0.0):
    """偏置电流 current 相对 ref_current 引起的逐单元转变温度平移 (K)。

    pattern 来自 electrical.current_pattern。ref_current 是测量基础 R(T) 时的偏置：
    基础转变律已经包含了那个电流的影响，所以只加差值。
    """
    return pattern * (abs(current) - abs(ref_current)) / (beta_j * film.thickness)


def biased(geom, base_law, pattern, current, film, beta_j, ref_current=0.0):
    """返回几何的浅拷贝，其转变律按偏置电流平移。"""
    g = copy.copy(geom)
    g.law = ShiftedLaw(base_law, bias_shift(pattern, current, film, beta_j, ref_current))
    return g

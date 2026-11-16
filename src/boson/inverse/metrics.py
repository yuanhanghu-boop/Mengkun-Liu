"""WP4 的评估指标：Tc 的方均根误差、缺陷检出的精确率和召回率、有效分辨率。"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def regions(cfg, geom, core_margin=0.2e-6):
    """评估用的像素集合。

    roi：离计算域两端足够远的全部薄膜；bridge：窄桥；taper：roi 里的展宽段；
    bridge_core：窄桥里离两端 core_margin 以上的部分；bridge_ends：窄桥两端各 core_margin。
    窄桥两端是桥区 Tc 向展宽段过渡的地方，那里的 Tc 变化每个样本都是同一种形状，所以与桥的内部分开统计。
    """
    x = np.abs(geom.x - geom.x.mean())[None, :]
    roi = geom.mask & (x < cfg["roi_half_x"])
    bridge = roi & (x < cfg["bridge_length"] / 2)
    core = bridge & (x < cfg["bridge_length"] / 2 - core_margin)
    return {"roi": roi, "bridge": bridge, "taper": roi & ~bridge, "bridge_core": core, "bridge_ends": bridge & ~core}


def tc_errors(tc_est, tc_true, sel):
    """选定像素上的方均根误差和平均偏差 (K)。tc_est 里不能有 NaN（先用 fill_missing）。"""
    d = (tc_est - tc_true)[sel]
    return float(np.sqrt(np.mean(d**2))), float(np.mean(d))


def match_defects(found, truth, tol):
    """把检出的缺陷（质心）与真实缺陷一对一配对，距离不超过 tol 才能配。

    取配上的对数最多的配法，对数相同时取总距离最小的（指派问题，scipy 的 linear_sum_assignment）。
    found、truth 是 [(x, y), …]（同一单位）。返回 (配上的对数, 检出数, 真实数, 每个真实缺陷是否被配上)。
    """
    found, truth = list(found), list(truth)
    hit = [False] * len(truth)
    if not found or not truth:
        return 0, len(found), len(truth), hit
    d = np.hypot(*(np.array(found, float)[:, None, :] - np.array(truth, float)[None, :, :]).transpose(2, 0, 1))
    far = d > tol
    rows, cols = linear_sum_assignment(np.where(far, 1e6 + d, d))      # 超出 tol 的配对代价极大，只在别无选择时出现
    for a, b in zip(rows, cols):
        if not far[a, b]:
            hit[b] = True
    return sum(hit), len(found), len(truth), hit


def precision_recall(n_match, n_found, n_true):
    """精确率 = 配上的 / 检出的；召回率 = 配上的 / 真实的；F1 是两者的调和平均。分母为 0 时该项记为 None。"""
    p = n_match / n_found if n_found else None
    r = n_match / n_true if n_true else None
    f1 = 2 * p * r / (p + r) if p and r else (0.0 if (n_found or n_true) else None)
    return p, r, f1


def modulation_transfer(tc_est, tc_true, sel):
    """Tc 调制的还原比例：估计值对真值做最小二乘回归的斜率（都先减去各自的平均）。

    1 表示调制完全还原，0 表示完全抹平。用在沿桥的正弦 Tc 调制上，就是该周期的调制传递函数。
    """
    a, b = (tc_est[sel] - tc_est[sel].mean()), (tc_true[sel] - tc_true[sel].mean())
    return float(a @ b / (b @ b))


def resolution_from_mtf(periods, mtf, level=0.5):
    """有效分辨率：调制还原比例达到 level 时的半周期。periods 升序；mtf 全部高于 level 时返回最小半周期（上限），
    全部低于 level 时返回 None。在相邻两点之间按 log 周期线性插值。

    取的是从短周期往长周期第一次达到 level 的位置。曲线不单调（达到以后在更长的周期上又掉到 level 以下）时
    这个数没有通常的含义，调用者应当同时用 stays_above 检查并注明。
    """
    periods, mtf = np.asarray(periods, float), np.asarray(mtf, float)
    ok = mtf >= level
    if not ok.any():
        return None
    k = int(np.argmax(ok))                       # 第一个达到 level 的周期
    if k == 0:
        return float(periods[0] / 2)
    x0, x1 = np.log(periods[k - 1]), np.log(periods[k])
    return float(np.exp(x0 + (level - mtf[k - 1]) / (mtf[k] - mtf[k - 1]) * (x1 - x0)) / 2)


def stays_above(mtf, level=0.5):
    """还原比例第一次达到 level 以后是否一直不低于 level。假表示曲线不单调，"分辨率"要慎读。"""
    ok = np.asarray(mtf, float) >= level
    return bool(ok.any() and ok[int(np.argmax(ok)):].all())


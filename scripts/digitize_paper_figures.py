#!/usr/bin/env python
"""从论文图中数字化 R(T)、积分 NFPC 和器件轮廓，写入 data/digitized/。

数据来源：Jing et al., arXiv:2504.14547 的 Fig. 1(b)、Fig. 2(b)、Fig. 2(c)。
论文图片有版权，不放进仓库。先从 PDF 中提取内嵌图片：
    pdfimages -png -f 3 -l 4 2504.14547.pdf fig     # 得到 fig-000.png (Fig. 1)、fig-001.png (Fig. 2)
再运行：
    python scripts/digitize_paper_figures.py <图片所在目录>

方法：坐标轴刻度的像素位置由图像检测得到（写在下面的 AXES 里）；曲线按颜色提取，
每个像素列取曲线像素的中位数。所有输出都是数字化数据（digitized），不是原始数据。
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.signal import fftconvolve

OUT = Path(__file__).resolve().parents[1] / "data" / "digitized"
BLUE, ORANGE = (0, 114, 189), (217, 83, 25)      # MATLAB 默认前两种线色

# 每个坐标轴：两个刻度的 (像素, 数值)；frame = 绘图框的像素范围 (x0, x1, y0, y1)
AXES = {
    "fig1b_top": {"x": ((957.5, 8.0), (1597.5, 8.6)), "y": ((279.5, 0.0), (82.5, 30.0)),
                  "frame": (960, 1595, 53, 283)},
    "fig2c_top": {"x": ((2056.5, 7.0), (2514.5, 8.5)), "y": ((415.0, 60.0), (151.0, 90.0)),
                  "frame": (1937, 2633, 154, 456)},
    "fig2c_bot": {"x": ((2056.5, 7.0), (2514.5, 8.5)), "y": ((1022.5, 0.0), (512.5, 1.0)),
                  "frame": (1937, 2633, 490, 1045)},
    # Fig. 2(b)：刻度位置由标注读出，精度约 ±1.5 像素（±0.013 μm）
    "fig2b": {"x": ((1211.8, -1.0), (1449.4, 1.0)), "y": ((962.3, -3.0), (248.2, 3.0)),
              "frame": (1182, 1483, 226, 984)},
}


def _lin(p, axis):
    (p0, v0), (p1, v1) = axis
    return v0 + (np.asarray(p, float) - p0) * (v1 - v0) / (p1 - p0)


def _color_mask(im, color, tol=70):
    return np.sqrt(((im - np.array(color)) ** 2).sum(axis=2)) < tol


def extract_curves(im, ax, colors):
    """返回 {名称: (x, y, occluded)}。被另一条曲线遮住的列用遮挡它的曲线补上并标记。"""
    x0, x1, y0, y1 = ax["frame"]
    cols = np.arange(x0, x1)
    ypix = {}
    for name, color in colors.items():
        m = _color_mask(im[y0:y1, x0:x1], color)
        ypix[name] = np.array([np.median(np.where(m[:, k])[0]) + y0 if m[:, k].any() else np.nan
                               for k in range(m.shape[1])])
    out = {}
    for name in colors:
        y = ypix[name].copy()
        others = np.nanmean([ypix[o] for o in colors if o != name], axis=0) if len(colors) > 1 else y
        occ = np.isnan(y) & ~np.isnan(others)
        y[occ] = others[occ]
        ok = ~np.isnan(y)
        out[name] = (_lin(cols[ok], ax["x"]), _lin(y[ok], ax["y"]), occ[ok].astype(int))
    return out


def extract_markers(im, ax, color, radius=10, n=11, exclude=(1937, 2160, 490, 640)):
    """用环形模板匹配找空心圆标记的中心。exclude 是图例所在的像素区域。"""
    x0, x1, y0, y1 = ax["frame"]
    m = _color_mask(im, color).astype(float)
    ex0, ex1, ey0, ey1 = exclude
    m[ey0:ey1, ex0:ex1] = 0
    m = m[y0 - 15:y1 + 15, x0:x1 + 15]
    yy, xx = np.mgrid[-radius - 3:radius + 4, -radius - 3:radius + 4]
    rr = np.hypot(xx, yy)
    ring = ((rr > radius - 2.5) & (rr < radius + 2.5)).astype(float) - 0.6 * (rr < radius - 3.5)
    score = fftconvolve(m, ring[::-1, ::-1], mode="same")
    pts = []
    for _ in range(n):
        j, i = np.unravel_index(np.argmax(score), score.shape)
        pts.append((i + x0, j + y0 - 15))
        score[max(j - 2 * radius, 0):j + 2 * radius, max(i - 2 * radius, 0):i + 2 * radius] = -np.inf
    pts = np.array(sorted(pts))
    return _lin(pts[:, 0], ax["x"]), _lin(pts[:, 1], ax["y"])


def extract_outline(im, ax, ys):
    """Fig. 2(b) 黑色虚线轮廓：在每个 y 附近取最左、最右的暗像素，得到器件宽度。"""
    x0, x1, y0, y1 = ax["frame"]
    dark = im.max(axis=2) < 100
    rows = []
    for y in ys:
        py = int(round(_lin(y, (ax["y"][0][::-1], ax["y"][1][::-1]))))
        band = dark[max(py - 8, y0):min(py + 9, y1), x0:x1]
        xs = np.where(band.any(axis=0))[0] + x0
        if xs.size:
            left, right = _lin([xs.min(), xs.max()], ax["x"])
            rows.append((y, left, right, right - left))
    return np.array(rows)


def extract_te_axis(im, ax, ys, x_center=-0.02):
    """Fig. 2(b) 沿器件轴线的颜色：黄色 = 低转变温度区（约 7.79 K），橙色 = 约 8.25 K。"""
    px = int(round(_lin(x_center, (ax["x"][0][::-1], ax["x"][1][::-1]))))
    rows = []
    for y in ys:
        py = int(round(_lin(y, (ax["y"][0][::-1], ax["y"][1][::-1]))))
        r, g, b = np.median(im[py - 2:py + 3, px - 4:px + 5].reshape(-1, 3), axis=0)
        rows.append((y, r, g, b, "low" if g > 190 else "high"))
    return rows


def write_csv(name, header, columns, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [f"# {h}" for h in header] + [",".join(columns)]
    lines += [",".join(str(v) if isinstance(v, str) else f"{v:.5g}" for v in r) for r in rows]
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{name}: {len(rows)} 行")


def main(img_dir):
    fig1 = np.asarray(Image.open(Path(img_dir) / "fig-000.png").convert("RGB")).astype(float)
    fig2 = np.asarray(Image.open(Path(img_dir) / "fig-001.png").convert("RGB")).astype(float)
    src = "来源：Jing et al., arXiv:2504.14547"

    c = extract_curves(fig1, AXES["fig1b_top"], {"light_off": BLUE, "100uW": ORANGE})
    write_csv("fig1b_RT.csv",
              [f"{src}，Fig. 1(b) 上图；digitized（数字化数据，非原始数据）",
               "器件：8.5 μm 宽、50 nm 厚 Nb 桥，四端电阻；100uW 曲线为 1555 cm^-1 照明下",
               "分辨率：1 像素 = 0.94 mK、0.152 Ω；线宽约 5 像素。occluded=1 表示该点被另一条曲线遮住，取遮挡曲线的值"],
              ["curve", "T_K", "R_ohm", "occluded"],
              [(k, *row) for k, v in c.items() for row in zip(*v)])

    c = extract_curves(fig2, AXES["fig2c_top"], {"light_off": BLUE, "10uW": ORANGE})
    write_csv("fig2c_RT.csv",
              [f"{src}，Fig. 2(c) 上图；digitized（数字化数据，非原始数据）",
               "器件：Fig. 2 的 200 nm Nb 纳米桥；10uW 曲线为 880 cm^-1 照明下。论文未说明几端测量和偏置电流",
               "分辨率：1 像素 = 3.3 mK、0.114 Ω；线宽约 5 像素。occluded 含义同 fig1b_RT.csv"],
              ["curve", "T_K", "R_ohm", "occluded"],
              [(k, *row) for k, v in c.items() for row in zip(*v)])

    T, val = extract_markers(fig2, AXES["fig2c_bot"], ORANGE)
    write_csv("fig2c_integrated_nfpc.csv",
              [f"{src}，Fig. 2(c) 下图的圆圈标记；digitized（数字化数据，非原始数据）",
               "每幅 NFPC 图的积分信号，归一化到最大值（任意单位）；880 cm^-1，10 μW，偏置约 10 μA",
               "圆心由模板匹配得到，精度约 ±2 像素（±7 mK、±0.004）"],
              ["T_K", "integrated_nfpc_au"], list(zip(T, val)))

    ys = np.round(np.arange(-3.0, 3.01, 0.25), 2)
    write_csv("fig2b_outline.csv",
              [f"{src}，Fig. 2(b) 的黑色虚线（光刻轮廓）；digitized（数字化数据，非原始数据）",
               "坐标沿用论文图：y 沿电流方向，x 为横向；width = right - left",
               "精度约 ±0.03 μm；虚线有间断，个别行可能取到相邻虚线段"],
              ["y_um", "left_um", "right_um", "width_um"], extract_outline(fig2, AXES["fig2b"], ys))

    write_csv("fig2b_te_axis.csv",
              [f"{src}，Fig. 2(b) 转变温度图沿器件轴线 (x = -0.02 μm) 的颜色；digitized（数字化数据，非原始数据）",
               "zone：low = 黄色（色标约 7.8 K），high = 橙色（色标约 8.25 K）；按 G 通道 > 190 划分",
               "y 沿电流方向，0 为器件中心；边界位置精度约 ±0.05 μm"],
              ["y_um", "R", "G", "B", "zone"], extract_te_axis(fig2, AXES["fig2b"], np.round(np.arange(-3.0, 3.01, 0.05), 2)))


if __name__ == "__main__":
    main(sys.argv[1])

"""M15 的图（由 scripts/run_m15.py figure 调用）。图里的数据全部是合成的（SYNTHETIC），采集条件是 ASSUMED。

  m15_rehearsal.png  仿真集的主格：三个量（Q3 区间盖住真值、Q4 图样的相似度、Q5 幅度比）× 三个区域 × 三种宽度，主配置和并列的配置
  m15_cells.png      同样的三个量，主配置下换正向模型、换采集条件
  m15_standin.png    三套替身数据：第 2 步的信号–温度曲线、真的 Tc、最强的一幅的温度、区间盖不盖住真值、灵敏度图
图上的文字用英文。颜色的次序固定（与 run_m14b.py 的图相同），顺序量用单一色相由浅到深。
"""
from pathlib import Path

import numpy as np

INK, INK2, GRIDC = "#191919", "#666666", "#e3e3e3"
HALF = "#9a9a9a"
HUES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
MARKERS = ("o", "s", "^", "v", "D", "P")
REGIONS = (("bridge_core", "bridge interior"), ("bridge_ends", "bridge ends"), ("taper", "taper (to 1.6 um)"))
WIDTHS = ("0.02", "0.3", "1")
ROWS = (("Q3", "Q3: share of cells whose interval\ncontains the true Tc", (0.0, 1.05)),
        ("Q4", "Q4: pattern similarity to the\nideal reference (median)", (0.0, 1.05)),
        ("Q5", "Q5: amplitude relative to the\nideal reference (median)", (0.0, 1.7)))


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRIDC)
    ax.tick_params(colors=INK2, labelsize=8, length=3)
    ax.grid(axis="y", color=GRIDC, linewidth=0.6)
    ax.set_axisbelow(True)


def _value(cells, cell, config, q, region, w):
    """(值, 下端, 上端)；没有就返回 None。Q3 的区间是自助法的 5%–95%；Q4、Q5 是中位数和它的自助法区间。"""
    c = ((cells.get(cell) or {}).get(w) or {}).get("configs", {}).get(config, {})
    v = (c.get(q) or {}).get(region)
    if not v:
        return None
    mid = v.get("value") if q == "Q3" else v.get("median")
    return None if mid is None else (mid, v["lo"], v["hi"])


def _null(cells, cell, q, region, w):
    """对照（主配置）：Q3 是每个格点都报第 2 步里信号最强的那幅图时的比例（判"比对照好"用的那一种），Q4 是与别的样本的理想参照的相似度。"""
    c = ((cells.get(cell) or {}).get(w) or {}).get("configs", {}).get("main", {})
    if q == "Q3":
        return ((c.get("Q3") or {}).get(region) or {}).get("null_step2")
    if q == "Q4":
        return ((c.get("Q4_null") or {}).get(region) or {}).get("median")
    return None


def figure_quantities(plt, cells, series, limits, path, title, note, null_cell=None, judged=None):
    """series：[(图例, 格, 配置)]。null_cell：给了就画这一格的对照（灰色的短横线）。
    judged：{量: 判的区域}；不判的区域里门槛画成浅色的点线（只作参照，14.4：Q4、Q5 只判窄桥内部）。"""
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(3, 3, figsize=(11.0, 8.0), sharex=True, sharey="row")
    offs = np.linspace(-0.3, 0.3, len(series)) if len(series) > 1 else [0.0]
    for r, (q, ylabel, ylim) in enumerate(ROWS):
        for c, (region, rname) in enumerate(REGIONS):
            ax = axes[r, c]
            _style(ax)
            is_judged = judged is None or region in judged.get(q, ())
            if q == "Q5":
                if is_judged:
                    ax.axhspan(*limits["amplitude"], color="#f0f0f0", zorder=0)
                else:
                    for level in limits["amplitude"]:
                        ax.axhline(level, color=INK2, linewidth=0.7, linestyle=":", zorder=1)
                if c == 0:
                    ax.text(2.45, limits["amplitude"][1], " criterion 0.8-1.25", fontsize=7, color=INK2, va="bottom", ha="right")
            else:
                level = limits["interval"] if q == "Q3" else limits["similarity"]
                ax.axhline(level, color=INK if is_judged else INK2, linewidth=0.9 if is_judged else 0.7, linestyle="-" if is_judged else ":", zorder=1)
                if c == 0:
                    ax.text(2.45, level, f" criterion {level:g}", fontsize=7, color=INK2, va="bottom", ha="right")
            for k, (label, cell, config) in enumerate(series):
                xs, ys, lo, hi = [], [], [], []
                for j, w in enumerate(WIDTHS):
                    v = _value(cells, cell, config, q, region, w)
                    if v is not None:
                        xs.append(j + offs[k]); ys.append(v[0]); lo.append(max(v[0] - v[1], 0.0)); hi.append(max(v[2] - v[0], 0.0))
                if xs:
                    ax.errorbar(xs, ys, yerr=[lo, hi], fmt=MARKERS[k], color=HUES[k], markersize=5.5, markeredgecolor="white", markeredgewidth=0.6, elinewidth=1.0, capsize=0,
                                label=label if (r, c) == (0, 0) else None, zorder=3, clip_on=False)
            if null_cell:
                for j, w in enumerate(WIDTHS):
                    v = _null(cells, null_cell, q, region, w)
                    if v is not None:
                        ax.plot([j - 0.42, j + 0.42], [v, v], color=INK2, linewidth=1.3, linestyle=(0, (4, 2)), zorder=2)
            for j in (1, 2):
                ax.axvline(j - 0.5, color=GRIDC, linewidth=0.8)
            ax.set_ylim(*ylim)
            ax.set_xlim(-0.5, 2.5)
            if r == 0:
                ax.set_title(rname, fontsize=9, color=INK, loc="left")
            if c == 0:
                ax.set_ylabel(ylabel, fontsize=8, color=INK2)
            if r == 2:
                ax.set_xticks(range(3))
                ax.set_xticklabels([f"{w} K" for w in ("0.02", "0.3", "1.0")], fontsize=8, color=INK2)
                ax.set_xlabel("local transition width", fontsize=8, color=INK2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if null_cell:
        handles.append(Line2D([0], [0], color=INK2, linewidth=1.3, linestyle=(0, (4, 2))))
        labels.append("no spatial information, main cell: every cell reports the frame that is strongest in step 2 (top row); another sample's reference (middle row)")
    fig.legend(handles, labels, fontsize=7.5, frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0.01, 0.955), labelcolor=INK2)
    fig.suptitle(title, fontsize=9.5, color=INK, x=0.012, ha="left", y=0.985)
    fig.text(0.012, 0.008, note, fontsize=7, color=INK2, ha="left", va="bottom")
    fig.subplots_adjust(left=0.085, right=0.99, top=0.82, bottom=0.125, wspace=0.08, hspace=0.16)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def figure_standin(plt, standin, standin_dir, path):
    from matplotlib.colors import ListedColormap
    names = [n for n in standin if "report" in standin[n]]               # 对齐被拒绝的替身没有结果可画
    if not names:
        return
    fig = plt.figure(figsize=(12.6, 9.4))
    top = fig.add_gridspec(1, len(names), left=0.075, right=0.925, top=0.875, bottom=0.665, wspace=0.10)
    maps = fig.add_gridspec(5, len(names), left=0.075, right=0.925, top=0.575, bottom=0.055, wspace=0.10, hspace=0.62)
    rows = ("true Tc (K)", "temperature of the strongest frame (K): the reported interval runs from the frame below to the frame above",
            "is the true Tc inside the reported interval?", "sensitivity map of the strongest frame, main configuration (1 = 99th percentile of the ideal reference)",
            "same frame, ideal reference (no noise, ideal acquisition, device-only data)")
    handles = None
    for c, name in enumerate(names):
        r = standin[name]
        d = np.load(Path(standin_dir) / name / "figure_data.npz")
        U, V = d["U"] * 1e6, d["V"] * 1e6
        film = d["mask"] & (np.abs(d["U"]) < 1.6e-6)
        pt = r["report"]["step2"]["points"]["bridge centre"]
        temps = np.asarray(r["report"]["step1"]["temperatures_K"])
        # ---- 第 2 步：信号–温度
        ax = fig.add_subplot(top[0, c])
        _style(ax)
        dense, curve = d["dense"], d["curves"][0]
        norm = float(curve.max())
        ax.plot(dense, curve / norm, color=INK2, linewidth=1.2, label="noise-free signal on a dense temperature grid (not available in an experiment)", zorder=2)
        y = np.array([np.nan if v is None else v for v in pt["values"]], float) / norm
        se = np.array(pt["standard_error"], float) / norm
        ax.errorbar(temps, y, yerr=3 * se, fmt="o", color=HUES[0], markersize=5.5, markeredgecolor="white", markeredgewidth=0.6, elinewidth=1.0, capsize=0,
                    label="stand-in scan: mean in a 100 nm box at the bridge centre (bars: 3 standard errors)", zorder=3)
        if pt.get("signal"):
            ax.axhline(np.nanmax(y) / 2, color=HALF, linewidth=1.0, linestyle=(0, (4, 2)), zorder=1, label="half of the largest measured value")
            hi = "none" if pt["w_hi"] is None else f"{pt['w_hi']:.2f} K"
            truth = r["check"]["points"]["bridge centre"]["truth_K"]
            ax.text(0.02, 0.97, f"width bracket from the scan: {pt['w_lo']:.2f} K to {hi}\ntrue width (dense grid): " + ("not reached in 5.0-11.0 K" if truth is None else f"{truth:.3f} K"),
                    transform=ax.transAxes, fontsize=7.5, color=INK, va="top")
        ax.set_xlim(6.6, 8.7)
        ax.set_ylim(-0.08, 1.5)
        ax.set_title(f"stand-in {c + 1}: local transition width {r['width_K']:g} K", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("temperature (K)", fontsize=8, color=INK2)
        if c == 0:
            ax.set_ylabel("signal at the bridge centre\n(1 = noise-free maximum)", fontsize=8, color=INK2)
            handles = ax.get_legend_handles_labels()
        else:
            ax.tick_params(labelleft=False)
        # ---- 图
        k = int(np.nanargmax(np.where(np.isfinite(y), y, -np.inf)))
        tc, peak = np.where(film, d["truth_tc"], np.nan), np.where(film, d["peak"], np.nan)
        lo, hi_ = d["low"], d["high"]
        inside = np.where(film & np.isfinite(d["peak"]) & np.isfinite(d["truth_tc"]),
                          ((np.isnan(lo) | (d["truth_tc"] >= lo)) & (np.isnan(hi_) | (d["truth_tc"] <= hi_))).astype(float), np.nan)
        w_res, w_ref = np.where(film, d["w"][k], np.nan), np.where(film, d["w_ref"][k], np.nan)
        vmax = float(np.nanpercentile(w_ref, 99)) if np.isfinite(w_ref).any() else 1.0
        t_lo, t_hi = 7.9, 8.5
        fields = ((tc, "Blues", t_lo, t_hi), (peak, "Blues", t_lo, t_hi), (inside, ListedColormap(["#d9480f", "#cfd8e3"]), 0.0, 1.0),
                  (w_res / vmax, "Purples", 0.0, 1.0), (w_ref / vmax, "Purples", 0.0, 1.0))
        for j, (field, cmap, v0, v1) in enumerate(fields):
            ax = fig.add_subplot(maps[j, c])
            im = ax.pcolormesh(U, V, np.ma.masked_invalid(field), cmap=cmap, vmin=v0, vmax=v1, shading="nearest", rasterized=True)
            ax.set_xlim(-1.6, 1.6)
            ax.set_ylim(-0.42, 0.42)
            ax.set_aspect("equal")
            for side in ax.spines:
                ax.spines[side].set_color(GRIDC)
            ax.tick_params(colors=INK2, labelsize=7, length=2, labelbottom=(j == 4), labelleft=(c == 0))
            if c == 0:
                ax.set_title(rows[j], fontsize=7.5, color=INK, loc="left", pad=3)
                ax.set_ylabel("across (um)", fontsize=7, color=INK2)
            if j == 4:
                ax.set_xlabel("position along the bridge (um)", fontsize=8, color=INK2)
            if c == len(names) - 1:
                box = ax.get_position()
                cax = fig.add_axes([box.x1 + 0.008, box.y0, 0.008, box.height])
                if j == 2:
                    cb = fig.colorbar(im, cax=cax, ticks=[0.25, 0.75])
                    cb.ax.set_yticklabels(["no", "yes"])
                else:
                    cb = fig.colorbar(im, cax=cax)
                cb.ax.tick_params(labelsize=6.5, colors=INK2, length=2)
                cb.outline.set_edgecolor(GRIDC)
    fig.legend(*handles, fontsize=7.5, frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0.01, 0.955), labelcolor=INK2)
    fig.suptitle("SYNTHETIC stand-in data analysed as if measured (assumed acquisition: 7 temperatures, nominal 20 nm pixels, drift of +-1 um, lock-in chain, SNR 45); truth compared afterwards",
                 fontsize=9.5, color=INK, x=0.012, ha="left", y=0.985)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main(results, out_dir, standin_dir, log=print):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    em, sd = results.get("emulation"), results.get("standin")
    if em:
        n = em["settings"]["n"]
        # 两张图的注只差"正向模型"一句：主格的图都是 F1；别的格的图里各格的正向模型和采集条件不同（看图例）
        bars = "Bars: bootstrap 5-95% over samples. Regions exclude defect zones."
        judged_note = "Similarity and amplitude are judged in the bridge interior only (dotted lines in the other regions: the same thresholds, for reference)."
        note_main = f"SYNTHETIC data, {n} samples per width; forward model with trench (0.25 um) and outer film, acquisition and signal chain ASSUMED. {bars}\n{judged_note}"
        note_cells = (f"SYNTHETIC data, {n} samples per width; forward model and acquisition differ from cell to cell (see legend; the 'larger signal outside' cell also has 300 nm oxide "
                      f"instead of 285 nm), all ASSUMED.\n{bars} {judged_note}")
        judged = em["settings"].get("judged")
        figure_quantities(plt, em["cells"], [("main configuration: healing length 0.86 um given, weight |j|^2", "main", "main"), ("healing length 0.5 um given", "main", "L 0.5"),
                                             ("healing length 1.27 um given", "main", "L 1.27"), ("weight |j| (healing length 0.86 um)", "main", "|j|"),
                                             ("noise-free reference F1: no noise, no signal chain, no drift (same forward model, main configuration)", "reference F1", "main")],
                          em["settings"]["limits"], out_dir / "m15_rehearsal.png",
                          "Main cell (trench 0.25 um + outer film; nominal 20 nm pixels, +-1 um drift, SNR 45, seven temperatures): what the frame-by-frame analysis reads",
                          note_main, null_cell="main", judged=judged)
        figure_quantities(plt, em["cells"], [("main cell: trench 0.25 um, base acquisition", "main", "main"), ("no trench or outer film in the data (model right)", "model right", "main"),
                                             ("larger signal outside (trench 0.1 um, outer film x0.3)", "outer larger", "main"),
                                             ("harder acquisition: in-frame distortion, 5% gain, negative band", "harder", "main"),
                                             ("coarse pixels: 100 nm actual", "coarse", "main")],
                          em["settings"]["limits"], out_dir / "m15_cells.png", "Main configuration under other forward models and acquisition conditions",
                          note_cells, null_cell="main", judged=judged)
        log(f"图：{out_dir / 'm15_rehearsal.png'}、{out_dir / 'm15_cells.png'}")
    if sd:
        figure_standin(plt, sd, standin_dir, out_dir / "m15_standin.png")
        log(f"图：{out_dir / 'm15_standin.png'}")

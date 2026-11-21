#!/usr/bin/env python
"""分析一组多温度扫描图：读数据文件夹，做自校准的反卷积，出局部 Tc 图和诊断量。

用法：
  python scripts/analyze_scan.py 数据目录            分析真实（或数字化的）数据；结果写在 数据目录/analysis/ 里
  python scripts/analyze_scan.py --demo             用合成样本做成的"仿真的真实数据"走一遍流程（不是测量数据），不保留文件
  python scripts/analyze_scan.py --demo --keep 目录  同上，并把示例数据文件夹和结果留在该目录里看格式
  选项：--healing 0.86e-6   指定热化长度 (m)，不从数据里估
        --cutoff 115e-9     指定截止长度 (m)，不用稳定性规则
        --mode tc|frames    出 Tc 图，或只逐幅反卷积（默认按温度间隔自动选）
        --no-whiten         不按逐行偏移白化
数据文件夹的格式（setup.yaml 加每个温度一幅二维数组）见 reports/wp4_data_delivery.md。
输出：analysis/result.json（数据的来历、噪声、热化长度、截止长度、配准、诊断量、报警）、analysis/tc_map.npy
（白化时另有不白化的 tc_map_plain.npy；温度太稀时改出 interval_low.npy、interval_high.npy、peak_frame_temperature.npy）、
analysis/sensitivity.npy（各温度的单元灵敏度图）、analysis/figure.png。图都在模型网格上，取向与输入的图相同。
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from boson.inverse import measured as ms


OUTPUTS = ("result.json", "sensitivity.npy", "tc_map.npy", "tc_map_plain.npy", "interval_low.npy", "interval_high.npy", "peak_frame_temperature.npy", "figure.png")


def figure(res, path):
    """结果的总览图：信号最强的一幅原始图和掩模、Tc 图（或转变温度的区间）、稳定性曲线、诊断量。"""
    p = res["prepared"]
    turn = (lambda a: a.T) if p.transposed else (lambda a: a)           # 准备好的数据在"窄桥沿 x"的取向下；画图时转回输入的取向
    frame_mask = turn(p.mask)
    h_m, model_mask = res["grid"]["h"], res["grid"]["mask"]
    ext = [0, frame_mask.shape[1] * p.h * 1e6, frame_mask.shape[0] * p.h * 1e6, 0]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    k = int(np.argmax([np.abs(s[p.mask]).sum() for s in p.stack]))
    ax = axes[0, 0]
    im = ax.imshow(turn(np.where(p.valid[k], p.stack[k], np.nan)), extent=ext, cmap="viridis")
    ax.contour((np.arange(model_mask.shape[1]) + 0.5) * h_m * 1e6, (np.arange(model_mask.shape[0]) + 0.5) * h_m * 1e6, model_mask, [0.5], colors="w", linewidths=0.6)
    ax.set(title=f"aligned frame at {res['temps'][k]:.2f} K (white: film mask of the model)", xlabel="x (μm)", ylabel="y (μm)")
    fig.colorbar(im, ax=ax, label=f"signal ({res['unit']})", shrink=0.8)
    ax = axes[0, 1]
    if "tc" in res:
        im = ax.imshow(res["tc"], extent=ext, cmap="coolwarm")
        ax.set(title="local $T_c$ (self-calibrated deconvolution)")
        fig.colorbar(im, ax=ax, label="K", shrink=0.8)
    else:
        im = ax.imshow(res["peak_frame_temperature"], extent=ext, cmap="coolwarm")
        ax.set(title="temperature of the frame with the largest sensitivity\n(the transition lies between the neighbouring frames; blank: no clear peak)")
        fig.colorbar(im, ax=ax, label="K", shrink=0.8)
    ax.set(xlabel="x (μm)", ylabel="y (μm)")
    ax = axes[1, 0]
    c = res["cutoff"]
    if "stability_K" in c:
        ax.loglog(1e9 * np.array(c["candidates_m"]), 1e3 * np.array(c["stability_K"]), "o-")
        ax.axhline(1e3 * c["tolerance_K"], color="k", ls="-.", lw=0.8, label="tolerance")
        ax.axvline(1e9 * c["used_m"], color="C3", ls=":", label="chosen")
        ax.set(xlabel="cut-off length (nm)", ylabel="change of the $T_c$ map under extra noise (mK)", title="stability rule")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, which="both")
    else:
        total = [np.nansum(np.where(model_mask, w, 0.0)) for w in res["w"]]
        ax.plot(res["temps"], total, "o-")
        ax.set(xlabel="temperature (K)", ylabel="summed unit sensitivity (arb.)", title=f"cut-off {c['used_m'] * 1e9:.0f} nm ({c['from']})")
        ax.grid(alpha=0.3)
    ax = axes[1, 1]
    ax.axis("off")
    d, n, h = res["diagnostics"], res["noise"], res["healing"]
    rho = "not estimated" if n["row_fraction"] is None else f"{n['row_fraction']:.2f}"
    lines = [f"label: {res['label']}", f"pixel {p.h * 1e9:.1f} nm, {len(res['temps'])} temperatures, mode: {res['mode']}",
             f"noise: sigma = {n['sigma']:.3g} {res['unit']} ({n['source']}), line offset / sigma = {rho}", f"whitened: {res['whitened']}",
             f"healing length: {h['used_m'] * 1e6:.2f} um ({h['from']})", f"cut-off: {c['used_m'] * 1e9:.0f} nm ({c['from']})",
             f"residual within a line / sigma: {d['residual_within_line_over_sigma']:.2f}", f"misfit / signal: {d['misfit_over_signal']:.3f}"]
    for key, name in (("centroid_offset_px", "centroid offset (px)"), ("centroid_tilt_deg", "centroid tilt (deg)"), ("quiet_excess", "substrate rms / sigma"),
                      ("unmodelled_shift_max_px", "unmodelled shift (px)")):
        if d.get(key) is not None:
            lines.append(f"{name}: {d[key]:+.2f}")
    lines.append(f"flags: {len(res['flags'])}" + ("" if not res["flags"] else " (see result.json)"))
    ax.text(0.0, 1.0, "\n".join(lines), va="top", family="monospace", fontsize=9)
    fig.suptitle(f"{res['label']} · {res['source'][:110]}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run(folder, healing=None, cutoff=None, mode="auto", whiten=True):
    scan = ms.load_scan(folder)
    res = ms.analyze(scan, healing=healing, cutoff=cutoff, mode=mode, whiten=whiten)
    out = Path(folder) / "analysis"
    out.mkdir(exist_ok=True)
    for name in OUTPUTS:                                               # 上一次分析留下的文件先删掉，免得两种模式的结果混在一起
        (out / name).unlink(missing_ok=True)
    (out / "result.json").write_text(json.dumps(ms.summary(res), indent=2, ensure_ascii=False))
    np.save(out / "sensitivity.npy", res["w"])
    if "tc" in res:
        np.save(out / "tc_map.npy", res["tc"])
        if "tc_plain" in res:
            np.save(out / "tc_map_plain.npy", res["tc_plain"])
    else:
        np.save(out / "interval_low.npy", res["interval"][0])
        np.save(out / "interval_high.npy", res["interval"][1])
        np.save(out / "peak_frame_temperature.npy", res["peak_frame_temperature"])
    figure(res, out / "figure.png")
    return res, out


def report(res):
    p, n, h, c, d = res["prepared"], res["noise"], res["healing"], res["cutoff"], res["diagnostics"]
    print(f"数据：{res['label']}（{res['source']}）")
    print(f"  {len(res['temps'])} 个温度 {res['temps'][0]:.2f}–{res['temps'][-1]:.2f} K；数据像素 {p.h * 1e9:.1f} nm，图 {p.mask.shape[0]} × {p.mask.shape[1]}；"
          f"模型网格 {res['grid']['h'] * 1e9:.1f} nm；模式 {res['mode']}")
    rho = "没有估" if n["row_fraction"] is None else f"{n['row_fraction']:.2f}"
    print(f"  噪声：σ = {n['sigma']:.3g} {res['unit']}（{n['source']}），逐行偏移 / σ = {rho}；白化：{'是' if res['whitened'] else '否'}")
    print(f"  热化长度：{h['used_m'] * 1e6:.2f} μm（{h['from']}）；截止长度：{c['used_m'] * 1e9:.0f} nm（{c['from']}）")
    print(f"  配准：{p.registration['method']}；对齐以后各幅图之间还差最多 {p.registration.get('rest_spread_px', 0.0):.2f} 个像素（算进了模型）；窄桥中心由 {p.registration['centre_from']} 定")
    if "tc" in res:
        roi = res["roi"]
        print(f"  Tc（离窄桥中心 1.6 μm 以内的薄膜）：中位数 {np.nanmedian(res['tc'][roi]):.3f} K，范围 {np.nanmin(res['tc'][roi]):.3f}–{np.nanmax(res['tc'][roi]):.3f} K")
    else:
        print("  没有出 Tc 图（温度太稀）：给的是每个格点的转变温度所在的区间，见下面的说明")
    print(f"  诊断：线内残差 / σ = {d['residual_within_line_over_sigma']:.2f}，残差超出噪声的部分 / 信号 = {d['misfit_over_signal']:.3f}"
          + (f"，横向重心偏移 {d['centroid_offset_px']:+.2f} 个像素" if "centroid_offset_px" in d else ""))
    for note in res["notes"]:
        print(f"  说明：{note}")
    for flag in res["flags"]:
        print(f"  报警：{flag}")
    if not res["flags"]:
        print("  没有报警。")


def demo(keep=None):
    """由 WP1 的正向模型现生成一个合成样本（约 10 秒），做成数据文件夹再分析。"""
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_m6 as m6
    from boson.inverse import synth

    if keep and Path(keep).exists() and any(Path(keep).iterdir()):
        raise SystemExit(f"{keep} 已经存在而且不是空的：--keep 要一个新的或空的目录，免得盖掉里面的数据")
    cfg = m6.synth_config()
    sample = synth.make_sample(900_000, cfg, m6.wp4_film())
    tmp = Path(tempfile.mkdtemp())
    folder = Path(keep) if keep else tmp / "demo"
    info = ms.demo_scan(folder, sample, cfg, seed=0)
    print("SYNTHETIC：下面的数据是模型生成的演示数据，不是测量数据。")
    res, out = run(folder)
    report(res)
    p = res["prepared"]
    truth = ms.demo_truth(sample["tc"].astype(float), cfg.geometry().mask, info, res)
    ok, u = np.isfinite(truth) & np.isfinite(res["tc"]), np.abs(res["grid"]["U"])
    rms = lambda sel: 1e3 * np.sqrt(np.mean((res["tc"] - truth)[ok & sel] ** 2))
    print(f"  与真值比较（含缺陷处）：离窄桥中心 1.6 μm 以内 {rms(u < 1.6e-6):.1f} mK，窄桥内部 {rms(u < cfg.bridge_length / 2 - 0.2e-6):.1f} mK")
    if keep:
        print(f"示例数据文件夹和结果留在 {folder}（setup.yaml、各温度的 .npy、analysis/）。")
    else:
        shutil.rmtree(tmp, ignore_errors=True)
        print("示例文件、图和结果文件没有保留。要留下来看，加 --keep 目录。")


def main(argv=None):
    ap = argparse.ArgumentParser(description="多温度扫描图的自校准反卷积")
    ap.add_argument("folder", nargs="?", help="数据目录（里面有 setup.yaml）")
    ap.add_argument("--demo", action="store_true", help="用模型生成的数据演示")
    ap.add_argument("--keep", help="演示时把示例数据文件夹留在这个目录")
    ap.add_argument("--healing", type=float, help="热化长度 (m)")
    ap.add_argument("--cutoff", type=float, help="截止长度 (m)")
    ap.add_argument("--mode", default="auto", choices=("auto", "tc", "frames"))
    ap.add_argument("--no-whiten", action="store_true")
    a = ap.parse_args(argv)
    if a.demo:
        demo(a.keep)
    elif a.folder:
        res, out = run(a.folder, a.healing, a.cutoff, a.mode, not a.no_whiten)
        report(res)
        print(f"结果写在 {out}")
    else:
        ap.error("给出数据目录，或者用 --demo")


if __name__ == "__main__":
    main()

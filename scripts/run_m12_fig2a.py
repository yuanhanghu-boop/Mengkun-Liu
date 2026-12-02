#!/usr/bin/env python
"""M12 入口（Fig. 2(a) 的部分）：在数字化的 Fig. 2(a) 上重看。数据是 digitized，全部只作定性判断；仿真标 SYNTHETIC。

规程在 docs/phase3_plan.md 的 M12 一节和 docs/assumptions.md 第 10.2 节，看结果之前定的。
主配置是 M9 的主配置，两种权重（|j|²、|j|）并列；反演不带轮廓外的格点（D92）；另做带吸收图的一遍。
"仿真先过"：真值已知的仿真用带沟槽和轮廓外的膜的正向模型生成（D92、D96），做成和论文的图一样（噪声、截断、量化、无效像素），
照原样分析；在仿真上读不对的量，不在真的图上读。

用法（要先有 data/fig2a/ 和 reports/m9_results.json）：
  python scripts/run_m12_fig2a.py truths     生成仿真的真值，存 data/fig2a/m12_truths.npz（不入库）
  python scripts/run_m12_fig2a.py emulate    分析仿真，写 reports/phase3/m12_fig2a.json 的 emulations 一项
  python scripts/run_m12_fig2a.py real       分析真的图（要先跑 emulate），写 real 一项
  python scripts/run_m12_fig2a.py tables     表格（Markdown，打印到屏幕）
  python scripts/run_m12_fig2a.py figure     画 figures/phase3/m12_fig2a.png
  python scripts/run_m12_fig2a.py converge   事后的检查（Markdown，打印到屏幕）：真的图主配置和三份仿真各做 10 轮，看交替求解 5 轮以后还在变多少
  加 --quick：仿真只做 1 份噪声、真的图只做主配置，结果写到 data/fig2a/m12_quick.json，只为走通流程。
  加 --resume：每个分析做完都存在 data/fig2a/m12_partial_*.json 里；中途断了，加这个选项重跑时已做完的直接读（代码改过就不要用）。
每个分析放在单独的子进程里（约 3 GB），同时跑 3 个。默认的权重和入库的 M9 结果都不动。
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import time
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import distance_transform_edt

STAGE = next((a for a in sys.argv[1:] if not a.startswith("-")), "tables")
QUICK = "--quick" in sys.argv
RESUME = "--resume" in sys.argv
_argv, sys.argv = sys.argv, [sys.argv[0], "tables"]      # run_m9、run_m10 导入时不看我们的命令行
import run_m9 as m9
import run_m10 as m10
sys.argv = _argv
from boson.inverse import absorption as ab
from boson.inverse import measured as ms
from boson.inverse import outer as ou

FOLDER = m9.FOLDER
OUT_REP, OUT_FIG = ROOT / "reports" / "phase3", ROOT / "figures" / "phase3"
RESULTS = (FOLDER / "m12_quick.json") if QUICK else (OUT_REP / "m12_fig2a.json")
TRUTHS = FOLDER / "m12_truths.npz"
r4, r4s = m9.r4, m9.r4s

# ---- 规程（docs/assumptions.md 第 10.2 节，看结果之前定的）
PRIMARY = m9.PRIMARY                                    # 热化长度 0.86 μm、针尖核 20 nm、截止长度 155 nm
WEIGHTS = (("q2", 2.0), ("q1", 1.0))
CONFIGS = (("primary", {}), ("L 0.5 um", {"healing": 0.5e-6}), ("frame offsets", {"offsets": True}), ("widen 80 nm", {"widen": 80e-9}))
BRIDGE_HALF = 0.65e-6
FAR = 100e-9                                            # 展宽段里离轮廓边缘超过它的像素才估系数
DIP_HALF = 0.1e-6                                       # 看凹陷位置两侧这么远以内的列
REF_GAP = 0.2e-6                                        # 参照：离两个位置都超过它的窄桥的列
ROUNDS, MAX_ERROR = 5, 0.1
Z_LIMIT, DEPTH_LIMIT = 3.0, 0.1
KINDS = ("none", "absorption", "dead", "tc")
N_NOISE = 1 if QUICK else 4
NOISE_SEED = 20261202
NEEDED = 3 if not QUICK else 1                          # 4 份噪声里至少 3 份
DEFECT_HALF = m9.DEFECT_HALVES[0]                       # 缺陷沿桥的半长 0.1 μm（长 0.2 μm）
ZONE_TOL = 0.25e-6
TRENCH, T_OX, OUTER, FILM = 0.25e-6, 285e-9, 1.0, "M6-M8 film"
POOL = 3


def read_results():
    return json.loads(RESULTS.read_text()) if RESULTS.exists() else {
        "label": "digitized + SYNTHETIC", "note": "由 scripts/run_m12_fig2a.py 生成。数字化的 Fig. 2(a) 上的定性检验（digitized，不是原始数据）；仿真是 SYNTHETIC。"
                                                  "论文图片和二维数组不入库。"}


def write_results(out):
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def simple_block():
    return json.loads(m9.DEFAULT_RESULTS.read_text())["simple"]


def dip_positions(simple):
    return [float(np.median([r["position_nm"] for r in simple["dips"][side]])) * 1e-9 for side in ("left", "right")]


# ---------------------------------------------------------------- 分析（在子进程里）
def groups_for(mask, U, h):
    """吸收图的分组（数据网格）：窄桥每列一个系数；展宽段里离轮廓边缘（图的边也算）超过 FAR 的像素各一个。"""
    edge = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    return ab.bridge_groups(mask, np.round(U, 12), edge, BRIDGE_HALF, FAR / h)


def residuals(f, p, data, pred, E, regions):
    """固定的像素集 E 上的残差（模型够不着的像素预测算 0），与 run_m9.residual_summary 相同的算法，预测由调用的人给。"""
    whole = np.asarray(p.registration["applied_px"], int)
    resid = data - np.where(np.isfinite(pred), pred, 0.0)
    sse, sss, cnt = ({name: 0.0 for name in regions} for _ in range(3))
    for k in range(len(data)):
        ok = np.isfinite(data[k])
        for name, sel in regions.items():
            s = ms.shift_frame(sel, whole[k], False) & ok
            sse[name] += float((resid[k][s] ** 2).sum())
            sss[name] += float((data[k][s] ** 2).sum())
            cnt[name] += int(s.sum())
    total, total_signal = sum(sse.values()), sum(sss.values())
    return {"unexplained_over_signal": r4(np.sqrt(total / total_signal)),
            "residual_rms_by_region_nA": {name: r4(np.sqrt(sse[name] / max(cnt[name], 1))) for name in regions}}


def analyse_one(job):
    """一次分析：M9 的主配置（可以改一样）、给定的权重，不带和带吸收图各一遍。job["stack"] 给了就分析它（仿真），否则分析真的图。"""
    t0 = time.time()
    f = m9.load()
    simple = simple_block()
    m9.PRIOR_POWER = float(job["q"])
    scan = m9.with_outline(f.scan, job.get("widen", 0.0))
    if job.get("stack") is not None:
        scan = m9.with_stack(scan, job["stack"])
    kw = {"healing": job.get("healing", PRIMARY["healing"]), "cutoff": PRIMARY["cutoff"]}
    if job.get("offsets"):
        kw["shifts"] = np.c_[np.array(simple["frame_offset_nm"]["values"]) * 1e-9 / f.h, np.zeros(len(f.temps))]
    res = m9.analyse(scan, **kw)
    I, p = res["internal"], res["prepared"]
    U, _ = ms.device_coordinates(p.mask.shape, (p.h, p.h), p.reference, p.angle)
    groups, pin, cols = groups_for(p.mask, U, p.h)
    r = ab.estimate(I["dec"], I["data"], I["cutoff"], groups, pin, rounds=job.get("rounds", ROUNDS), row_fraction=I["rho"], fast_axis=I["fast_axis"], weights=I["weights"],
                    sigma=res["noise"]["sigma"], max_error=MAX_ERROR)
    c = r["coeff"][:len(cols)]
    positions = dip_positions(simple)
    ref = np.all([np.abs(cols - u0) > REF_GAP for u0 in positions], axis=0)
    dips = []
    for u0 in positions:
        at = np.abs(cols - u0) < DIP_HALF
        z, depth = ab.dip_score(c, at, ref), float(np.median(c[ref]) - c[at].min())
        dips.append({"position_um": r4(u0 * 1e6), "z": r4(z), "depth": r4(depth), "a_min": r4(c[at].min()),
                     "flag": bool(np.isfinite(z) and z >= Z_LIMIT), "flag_with_depth": bool(np.isfinite(z) and z >= Z_LIMIT and depth >= DEPTH_LIMIT)})
    E, regions = m9.regions_for_residual(f, simple["dips"]["arrow_targets_um"])       # 与 M9 相同的分区（凹陷窗口以论文的箭头位置为中心）
    plain_pred = I["dec"].blur(r["w_plain"])
    out = {"name": job["name"], "weight": job["wname"], "seconds": r4(time.time() - t0), "noise_sigma_nA": r4(res["noise"]["sigma"]),
           "plain": {**residuals(f, p, I["data"], plain_pred, E, regions), **{k: v for k, v in m9.model_summaries(res, f).items() if k in ("low_tc_zone_um", "negative_fraction")}},
           "with_map": residuals(f, p, I["data"], r["a"] * r["model"], E, regions),
           "absorption": {"dips": dips, "rounds": int(r["rounds"]), "change": r4(r["change"]), "reference_columns": int(ref.sum()),
                          "reference_spread": r4(1.4826 * np.median(np.abs(c[ref] - np.median(c[ref])))),
                          "bridge_columns_um": r4s(cols * 1e6), "bridge_coefficients": r4s(c),
                          "bridge_estimated": r4(r["estimated"][:len(cols)].mean()), "taper_estimated": r4(r["estimated"][len(cols):].mean()),
                          "taper_coefficients_quartiles": r4s(np.percentile(r["coeff"][len(cols):][r["estimated"][len(cols):]], [5, 25, 50, 75, 95]))
                          if r["estimated"][len(cols):].any() else None}}
    if job.get("converge"):                                             # 事后的检查：各轮之间系数还在变多少
        H, nb = r["history"], len(cols)
        step = np.abs(np.diff(H, axis=0))
        out["absorption"]["convergence"] = {
            "bridge_change": r4s(step[:, :nb].max(axis=1)), "taper_change": r4s(step[:, nb:].max(axis=1)) if H.shape[1] > nb else None,
            "taper_changed_over_0.05": [int(v) for v in (step[:, nb:] > 0.05).sum(axis=1)] if H.shape[1] > nb else None, "taper_groups": int(H.shape[1] - nb),
            "dip_minima": [r4s([h[:nb][np.abs(cols - u0) < DIP_HALF].min() for h in H]) for u0 in positions],
            "dip_depths": [r4s([np.median(h[:nb][ref]) - h[:nb][np.abs(cols - u0) < DIP_HALF].min() for h in H]) for u0 in positions],
            "bridge_coefficients_round5": r4s(H[min(ROUNDS, len(H)) - 1][:nb])}
    res_abs = {**res, "internal": {**I, "w": r["w"]}}
    out["with_map"].update({k: v for k, v in m9.model_summaries(res_abs, f).items() if k in ("low_tc_zone_um", "negative_fraction")})
    return out


def _target(send, job):
    try:
        send.send(analyse_one(job))
    except Exception as exc:                                             # 把出错的那一个报回来
        import traceback
        send.send({"name": job["name"], "weight": job["wname"], "error": f"{exc!r}\n{traceback.format_exc()[-1500:]}"})
    send.close()


def run_jobs(jobs, tag, log=print):
    """每个分析一个子进程（做完就退出，内存还给系统），同时最多 POOL 个。子进程被系统杀掉（内存不够）时记成出错，不会卡住。
    每做完一个就存进 data/fig2a/ 里的草稿文件；加 --resume 重跑时已做完的直接读（代码或设定改过就不要用）。"""
    from multiprocessing import connection
    partial = FOLDER / f"m12_partial_{tag}{'_quick' if QUICK else ''}.json"
    key = lambda j: f"{j['name']} / {j['wname']}"
    done = json.loads(partial.read_text()) if RESUME and partial.exists() else {}
    ctx = get_context("fork")
    pending, running, t0 = [j for j in jobs if key(j) not in done], {}, time.time()
    while pending or running:
        while pending and len(running) < POOL:
            job = pending.pop(0)
            recv, send = ctx.Pipe(duplex=False)
            proc = ctx.Process(target=_target, args=(send, job))
            proc.start()
            send.close()
            running[recv] = (proc, job)
        for conn in connection.wait(list(running)):
            proc, job = running.pop(conn)
            try:
                res = conn.recv()
            except EOFError:
                proc.join()
                res = {"name": job["name"], "weight": job["wname"], "error": f"子进程没有返回结果（退出码 {proc.exitcode}）：多半是内存不够被系统杀掉了"}
            proc.join()
            log(f"  {key(job)}：" + (f"出错 {res['error'][:300]}" if "error" in res else f"{res['seconds']:.0f} s") + f"（累计 {time.time() - t0:.0f} s）")
            if "error" not in res:
                done[key(job)] = res
                partial.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
            else:
                done.setdefault("__errors__", []).append(res)
    errors = done.pop("__errors__", [])
    if errors:
        raise SystemExit(f"{len(errors)} 个分析出错（做完的已存在 {partial.name}，修好以后加 --resume 重跑）：{errors[0]['error']}")
    return [done[key(j)] for j in jobs]


# ---------------------------------------------------------------- 仿真的真值
def truths_child(_):
    """两区真值加三种缺陷，用带沟槽和轮廓外的膜的正向模型生成整幅图的信号；另用不带的算一遍（模型误差）。"""
    import resource
    f = m9.load()
    simple = simple_block()
    m9.PRIOR_POWER = 2.0
    res = m9.analyse(f.scan, healing=PRIMARY["healing"], cutoff=PRIMARY["cutoff"])
    I = res["internal"]
    dec, Uc = I["dec"], I["Uc"]
    n, mask = len(f.temps), dec.mask
    bridge_pixels = f.mask & (np.abs(f.U) < 0.5e-6)
    inner, amps, w_true = m9.zone_truth(dec, Uc, I["data"], f.valid, bridge_pixels, I["prior_current"])
    positions = dip_positions(simple)
    section = mask & np.any([np.abs(Uc - u0) < DEFECT_HALF for u0 in positions], axis=0)
    low = np.array([a[0] for a in amps])
    shifted = np.interp(np.asarray(f.temps) + m9.DEFECT_TC_SHIFT, f.temps, low, right=0.0)
    p_map = np.zeros(mask.shape)
    p_map[mask] = I["prior_current"]
    w = {"none": w_true, "dead": np.where(section[None], 0.0, w_true),
         "tc": np.array([np.where(section, p_map * shifted[k], w_true[k]) for k in range(n)])}
    h_sub, healing = m10.FILMS[FILM]
    s_t, h_t, g_x, extra = ou.trench_equivalent(TRENCH, T_OX, h_sub * healing**2, h_sub, m10.KAPPA_OX, outer_factor=OUTER)
    t0 = time.time()
    dom = ou.OuterDomain(mask, f.h / dec.r, healing, TRENCH, s_t, h_t, outer_factor=OUTER, tip_radius=PRIMARY["tip_radius"])
    (ny, nx), (my, mx) = dec.data_shape, mask.shape
    sample = sp.kron(ms.overlap_matrix(ny, my, dec.origin[0], dec.r), ms.overlap_matrix(nx, mx, dec.origin[1], dec.r), format="csr")
    forward = lambda wk: np.array([(sample @ dom.response(wk[k]).ravel()).reshape(ny, nx) for k in range(n)])
    sig = {kind: forward(wk) for kind, wk in w.items()}
    over = np.any([np.abs(f.U - u0) < DEFECT_HALF for u0 in positions], axis=0)
    sig["absorption"] = sig["none"] * np.where(over, m9.DEFECT_ABSORPTION, 1.0)[None]
    inside = f.mask[None] & np.isfinite(dec.blur(w_true))
    diff = sig["none"] - inner
    info = {"trench_sheet_ratio": r4(s_t), "trench_loss_ratio": r4(h_t), "outer_seconds": r4(time.time() - t0),
            "model_error_inside_over_signal": r4(np.sqrt((diff[inside] ** 2).mean() / (inner[inside] ** 2).mean())),
            "outside_far_mean_nA": r4s([float(sig["none"][k][f.outside > m9.FAR_OUTSIDE].mean()) for k in range(n)]),
            "bridge_peak_nA": r4s([float(sig["none"][k][bridge_pixels].max()) for k in range(n)]),
            "zone_amplitudes": [r4s(a) for a in amps], "positions_um": r4s(np.array(positions) * 1e6),
            "peak_memory_GB": r4(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)}
    return sig, info


def stage_truths(log=print):
    t0 = time.time()
    sig, info = m9.in_child(truths_child, None)
    np.savez_compressed(TRUTHS, **{k: v.astype(np.float32) for k, v in sig.items()})
    out = read_results()
    out["truths"] = {"what": "仿真的真值（SYNTHETIC）：M9 的两区真值，正向用带沟槽和轮廓外的膜的模型（沟槽 0.25 μm、氧化层 285 nm 是课题组的说法；其余 ASSUMED）。"
                             "model_error_inside_over_signal：同一个真值用带和不带轮廓外的膜的正向模型各算一遍，轮廓内的差的方均根 / 信号的方均根（D92 说的模型误差）",
                     "settings": {"trench_um": TRENCH * 1e6, "oxide_nm": T_OX * 1e9, "outer_factor": OUTER, "film": FILM, "kappa_ox": m10.KAPPA_OX,
                                  "defect_length_um": 2e6 * DEFECT_HALF, "absorption_coefficient": m9.DEFECT_ABSORPTION, "tc_shift_K": m9.DEFECT_TC_SHIFT,
                                  "healing_um": r4(m10.FILMS[FILM][1] * 1e6), "h_sub": m10.FILMS[FILM][0]}, **info}
    write_results(out)
    log(f"truths：{time.time() - t0:.0f} s，模型误差 {info['model_error_inside_over_signal']}，内存峰值 {info['peak_memory_GB']} GB")


def emulated_stacks(f, simple):
    """每种真值 N_NOISE 份噪声，做成和论文的图一样。各种真值用同一组噪声（配对）。"""
    truths = np.load(TRUTHS)
    noise_fit = simple["noise"]
    sigma, rho = np.array(noise_fit["noise_sigma_used_nA"]), np.c_[noise_fit["latent_correlation_x"], noise_fit["latent_correlation_y"]]
    rng = np.random.default_rng(NOISE_SEED)
    noises = [np.array([sigma[k] * m9.correlated_noise(f.mask.shape, rho[k, 0], rho[k, 1], rng) for k in range(len(f.temps))]) for _ in range(N_NOISE)]
    return {(kind, i): m9.digitize_like(truths[kind].astype(float), noises[i], f.valid) for kind in KINDS for i in range(N_NOISE)}


def readable(rows):
    """读得对的标准（10.2）：rows 是 {(种类, 第几份噪声): 一次分析的结果}，同一种权重。"""
    out = {}
    for key in ("flag", "flag_with_depth"):
        both = lambda kind, want: sum(all(d[key] == want for d in rows[kind, i]["absorption"]["dips"]) for i in range(N_NOISE))
        counts = {"absorption_both_flagged": both("absorption", True), **{f"{k}_none_flagged": both(k, False) for k in ("none", "dead", "tc")}}
        out["absorption_map" + ("" if key == "flag" else "_with_depth")] = {**counts, "readable": bool(all(v >= NEEDED for v in counts.values()))}
    for which in ("plain", "with_map"):
        ok = 0
        for i in range(N_NOISE):
            z = rows["none", i][which]["low_tc_zone_um"]
            ok += int(z[0] is not None and z[1] is not None and abs(z[0] + m9.ZONE_HALF * 1e6) <= ZONE_TOL * 1e6 and abs(z[1] - m9.ZONE_HALF * 1e6) <= ZONE_TOL * 1e6)
        out["low_tc_zone_" + which] = {"within_tolerance": ok, "readings_um": [rows["none", i][which]["low_tc_zone_um"] for i in range(N_NOISE)], "readable": bool(ok >= NEEDED)}
    return out


def stage_emulate(log=print):
    if not TRUTHS.exists():
        raise SystemExit("先跑 python scripts/run_m12_fig2a.py truths")
    f, simple = m9.load(), simple_block()
    stacks = emulated_stacks(f, simple)
    jobs = [{"name": f"{kind} #{i}", "wname": wname, "q": q, "stack": stacks[kind, i]} for wname, q in WEIGHTS for kind in KINDS for i in range(N_NOISE)]
    res = run_jobs(jobs, "emulate", log)
    out = read_results()
    emu = {"what": "真值已知的仿真（SYNTHETIC），照主配置分析。每种真值 4 份噪声。readable：10.2 的标准过没过", "n_noise": N_NOISE, "weights": {}}
    for wname, _ in WEIGHTS:
        rows = {(r["name"].split(" #")[0], int(r["name"].split("#")[1])): r for r in res if r["weight"] == wname}
        emu["weights"][wname] = {"readable": readable(rows), "runs": {f"{kind} #{i}": rows[kind, i] for kind in KINDS for i in range(N_NOISE)}}
    out["emulations"] = emu
    write_results(out)
    for wname in emu["weights"]:
        log(f"{wname}: " + "; ".join(f"{k} {'读得对' if v['readable'] else '读不对'}" for k, v in emu["weights"][wname]["readable"].items()))


def stage_real(log=print):
    out = read_results()
    if "emulations" not in out:
        raise SystemExit("先跑 python scripts/run_m12_fig2a.py emulate（仿真先过）")
    configs = CONFIGS[:1] if QUICK else CONFIGS
    jobs = [{"name": name, "wname": wname, "q": q, **kw} for wname, q in WEIGHTS for name, kw in configs]
    res = run_jobs(jobs, "real", log)
    out["real"] = {"what": "数字化的 Fig. 2(a)（digitized，只作定性判断）。主配置和三个只改一样的配置，两种权重，不带和带吸收图",
                   "weights": {wname: {r["name"]: r for r in res if r["weight"] == wname} for wname, _ in WEIGHTS}}
    write_results(out)


def stage_converge(log=print):
    """事后的检查（评审提的）：交替求解 5 轮以后系数还在变吗。真的图主配置两种权重、|j| 下三种仿真各一份，各做 10 轮。"""
    f, simple = m9.load(), simple_block()
    stacks = emulated_stacks(f, simple)
    jobs = [{"name": "real primary", "wname": wname, "q": q, "rounds": 10, "converge": True} for wname, q in WEIGHTS]
    jobs += [{"name": f"emulation {kind} #0", "wname": "q1", "q": 1.0, "stack": stacks[kind, 0], "rounds": 10, "converge": True} for kind in ("none", "absorption", "dead")]
    res = run_jobs(jobs, "converge", log)
    (FOLDER / "m12_converge.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n## 4 交替求解收敛了没有（Fig. 2(a)；由 `python scripts/run_m12_fig2a.py converge` 生成）\n")
    print("正式的结果用 5 轮（规程定的上限）。这里同样的分析做 10 轮，看各轮之间系数的最大变化，和两个凹陷处系数的最小值、深度在第 5 轮和第 10 轮差多少。前 5 轮与正式的结果是同一个计算。\n")
    print("| 数据 | 权重 | 窄桥各列：第 2–5 轮的最大变化 | 第 6–10 轮 | 展宽段各像素：第 5 轮的最大变化（变了 0.05 以上的像素数 / 总数） | 第 10 轮 | 左：最小值 第 5 轮 → 第 10 轮（深度） | 右 |\n| --- | --- | --- | --- | --- | --- | --- | --- |")
    wn = {"q2": "\\|j\\|²", "q1": "\\|j\\|"}
    for r in res:
        c = r["absorption"]["convergence"]
        b, t, n = c["bridge_change"], c["taper_change"], c["taper_changed_over_0.05"]
        dip = lambda k: f"{c['dip_minima'][k][4]:.3f} → {c['dip_minima'][k][-1]:.3f}（{c['dip_depths'][k][4]:.3f} → {c['dip_depths'][k][-1]:.3f}）"
        print(f"| {r['name']} | {wn[r['weight']]} | {' / '.join(f'{v:.3f}' for v in b[:4])} | {' / '.join(f'{v:.3f}' for v in b[4:])} | "
              f"{t[3]:.2f}（{n[3]} / {c['taper_groups']}） | {t[-1]:.2f}（{n[-1]} / {c['taper_groups']}） | {dip(0)} | {dip(1)} |")


# ---------------------------------------------------------------- 表格和图
def stage_tables():
    out = read_results()
    num = lambda x, spec=".2f": "—" if x is None else format(x, spec)
    wn = {"q2": "\\|j\\|²", "q1": "\\|j\\|"}
    kn = {"none": "没有缺陷", "absorption": "吸收少", "dead": "不灵敏", "tc": "转变温度低"}
    print("# M12 的表格：在数字化的 Fig. 2(a) 上重看（由 `python scripts/run_m12_fig2a.py tables` 生成）\n")
    print("真的图是 digitized，只作定性判断；仿真是 SYNTHETIC，缺陷的大小和沟槽以外的参数是 ASSUMED。\n")
    if "truths" in out:
        t = out["truths"]
        print(f"仿真的真值用带沟槽和轮廓外的膜的正向模型生成（沟槽 {t['settings']['trench_um']:g} μm，氧化层 {t['settings']['oxide_nm']:g} nm）。"
              f"与不带的相比，轮廓内的差 / 信号 = {t['model_error_inside_over_signal']:.3f}（模型误差）。"
              f"轮廓外远处的平均信号（各幅图，nA）：{' / '.join(num(x, '.3f') for x in t['outside_far_mean_nA'])}；窄桥上的峰值：{' / '.join(num(x, '.1f') for x in t['bridge_peak_nA'])}。\n")
    if "emulations" in out:
        E = out["emulations"]["weights"]
        n = out["emulations"]["n_noise"]
        print(f"## 表 1 仿真上读得对吗（每种真值 {n} 份噪声；标准在 docs/assumptions.md 10.2）\n")
        print("| 权重 | 量 | 吸收少：两处都报出的份数 | 没有缺陷：两处都不报 | 不灵敏：两处都不报 | 转变温度低：两处都不报 | 结论 |\n| --- | --- | --- | --- | --- | --- | --- |")
        for w in E:
            for key, name in (("absorption_map", "吸收图，只看 z"), ("absorption_map_with_depth", "吸收图，带最小深度")):
                r = E[w]["readable"][key]
                print(f"| {wn[w]} | {name} | {r['absorption_both_flagged']} | {r['none_none_flagged']} | {r['dead_none_flagged']} | {r['tc_none_flagged']} | {'读得对' if r['readable'] else '读不对'} |")
        print("\n| 权重 | 量 | 没有缺陷的仿真上读出的范围 (μm)，真值是 ±1.25 | 在 0.25 μm 以内的份数 | 结论 |\n| --- | --- | --- | --- | --- |")
        for w in E:
            for key, name in (("low_tc_zone_plain", "低转变温度区，不带吸收图"), ("low_tc_zone_with_map", "低转变温度区，带吸收图")):
                r = E[w]["readable"][key]
                print(f"| {wn[w]} | {name} | " + "；".join(f"{num(z[0])} 到 {num(z[1])}" for z in r["readings_um"]) + f" | {r['within_tolerance']} | {'读得对' if r['readable'] else '读不对'} |")
        print("\n## 表 2 仿真上两个凹陷位置的吸收图：z（各份噪声），括号里是系数比参照低多少\n")
        print("| 权重 | 真值 | 左边的位置 | 右边的位置 |\n| --- | --- | --- | --- |")
        for w in E:
            for kind in KINDS:
                cell = lambda j: "；".join(f"{num(E[w]['runs'][f'{kind} #{i}']['absorption']['dips'][j]['z'], '.1f')}（{num(E[w]['runs'][f'{kind} #{i}']['absorption']['dips'][j]['depth'])}）" for i in range(n))
                print(f"| {wn[w]} | {kn[kind]} | {cell(0)} | {cell(1)} |")
        print("\n## 表 3 仿真上没解释掉的信号 / 信号（各份噪声的中位数），和展宽段内部、窄桥内部（凹陷窗口以外）的残差 (nA)\n")
        print("| 权重 | 真值 | 不带吸收图 | 带吸收图 | 展宽段内部：不带 / 带 | 窄桥内部：不带 / 带 | 负值的份额（各幅图的中位数）：不带 / 带 |\n| --- | --- | --- | --- | --- | --- | --- |")
        med = lambda v: float(np.median(v))
        for w in E:
            for kind in KINDS:
                rs = [E[w]["runs"][f"{kind} #{i}"] for i in range(n)]
                g = lambda which, key: med([r[which]["residual_rms_by_region_nA"][key] for r in rs])
                neg = lambda which: med([np.median(r[which]["negative_fraction"]) for r in rs])
                print(f"| {wn[w]} | {kn[kind]} | {med([r['plain']['unexplained_over_signal'] for r in rs]):.3f} | {med([r['with_map']['unexplained_over_signal'] for r in rs]):.3f} | "
                      f"{g('plain', 'taper interior'):.2f} / {g('with_map', 'taper interior'):.2f} | {g('plain', 'bridge interior, elsewhere'):.2f} / {g('with_map', 'bridge interior, elsewhere'):.2f} | "
                      f"{100 * neg('plain'):.1f}% / {100 * neg('with_map'):.1f}% |")
    if "real" in out:
        R = out["real"]["weights"]
        print("\n## 表 4 真的图（digitized）：没解释掉的信号 / 信号，各区域的残差 (nA)\n")
        print("| 权重 | 配置 | 不带吸收图 | 带吸收图 | 展宽段内部：不带 / 带 | 窄桥内部（凹陷窗口以外）：不带 / 带 | 凹陷窗口：不带 / 带 | 轮廓边缘：不带 / 带 | 轮廓外 40–100 nm |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for w in R:
            for name, r in R[w].items():
                g = lambda key: f"{r['plain']['residual_rms_by_region_nA'][key]:.2f} / {r['with_map']['residual_rms_by_region_nA'][key]:.2f}"
                print(f"| {wn[w]} | {name} | {r['plain']['unexplained_over_signal']:.3f} | {r['with_map']['unexplained_over_signal']:.3f} | {g('taper interior')} | {g('bridge interior, elsewhere')} | "
                      f"{g('bridge interior, defect windows')} | {g('edge band (within 40 nm of the outline)')} | {r['plain']['residual_rms_by_region_nA']['outside the outline (40-100 nm)']:.2f} |")
        print("\n## 表 5 真的图（digitized）：两个凹陷位置的吸收图\n")
        print("z、深度和系数是算出来的数，照列；\"报出\"是判断，只有表 1 里读得对的读法才给，读不对的写\"不读\"。\n")
        print("| 权重 | 配置 | 左：z（深度，最小的系数） | 报出 / 带深度 | 右：z（深度，最小的系数） | 报出 / 带深度 | 参照列数、起伏 | 展宽段估了的比例；系数的 5% / 50% / 95% |\n| --- | --- | --- | --- | --- | --- | --- | --- |")
        yes = lambda b: "是" if b else "否"
        rd = {w: out["emulations"]["weights"][w]["readable"] for w in R}
        said = lambda w, key, text: text if rd[w][key]["readable"] else "不读"       # 仿真上读不对的量，真的图上不给读数
        for w in R:
            for name, r in R[w].items():
                a = r["absorption"]
                d = lambda j: (f"{num(a['dips'][j]['z'], '.1f')}（{num(a['dips'][j]['depth'])}，{num(a['dips'][j]['a_min'])}）",
                               f"{said(w, 'absorption_map', yes(a['dips'][j]['flag']))} / {said(w, 'absorption_map_with_depth', yes(a['dips'][j]['flag_with_depth']))}")
                q = a["taper_coefficients_quartiles"]
                print(f"| {wn[w]} | {name} | {d(0)[0]} | {d(0)[1]} | {d(1)[0]} | {d(1)[1]} | {a['reference_columns']}，{num(a['reference_spread'], '.3f')} | "
                      f"{100 * a['taper_estimated']:.0f}%；" + ("—" if q is None else f"{q[0]:.2f} / {q[2]:.2f} / {q[4]:.2f}") + " |")
        print("\n## 表 6 真的图（digitized）：低转变温度区的读数 (μm) 和负值的份额\n")
        print("低转变温度区的读数只在仿真上读得对时才给（表 1），否则写\"不读\"。\n")
        print("| 权重 | 配置 | 低转变温度区：不带吸收图 | 带吸收图 | 负值的份额（各幅图）：不带 | 带 |\n| --- | --- | --- | --- | --- | --- |")
        for w in R:
            for name, r in R[w].items():
                z = lambda which: said(w, "low_tc_zone_" + which, f"{num(r[which]['low_tc_zone_um'][0])} 到 {num(r[which]['low_tc_zone_um'][1])}")
                ng = lambda which: " / ".join(f"{100 * x:.0f}%" for x in r[which]["negative_fraction"])
                print(f"| {wn[w]} | {name} | {z('plain')} | {z('with_map')} | {ng('plain')} | {ng('with_map')} |")


def stage_figure():
    out = read_results()
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    colours = {"none": "#444444", "absorption": "#2ca02c", "dead": "#ff7f0e", "tc": "#9467bd"}
    labels = {"none": "no defect", "absorption": "less absorption", "dead": "insensitive", "tc": "lower Tc"}
    for col, (w, wl) in enumerate((("q2", "|j|^2"), ("q1", "|j|"))):
        ax = axes[0, col]
        if "emulations" in out:
            E = out["emulations"]["weights"][w]["runs"]
            for kind in KINDS:
                for i in range(out["emulations"]["n_noise"]):
                    a = E[f"{kind} #{i}"]["absorption"]
                    ax.plot(a["bridge_columns_um"], a["bridge_coefficients"], color=colours[kind], lw=0.8, alpha=0.7, label=f"SYNTHETIC: {labels[kind]}" if i == 0 else None)
        if "real" in out:
            a = out["real"]["weights"][w]["primary"]["absorption"]
            ax.plot(a["bridge_columns_um"], a["bridge_coefficients"], "k-", lw=2.0, label="Fig. 2(a), digitized")
            for d in a["dips"]:
                ax.axvspan(d["position_um"] - DIP_HALF * 1e6, d["position_um"] + DIP_HALF * 1e6, color="0.85", zorder=0)
        ax.axhline(1.0, color="k", lw=0.5)
        ax.set_xlabel("position along the bridge u (um)")
        ax.set_ylabel("absorption-map coefficient (bridge median = 1)")
        ax.set_title(f"weight {wl}: coefficient along the bridge, primary configuration\ngrey bands: the two dip positions of M9", fontsize=9)
        ax.legend(fontsize=7)
        ax = axes[1, col]
        if "real" in out:
            R = out["real"]["weights"][w]
            names = list(R)
            regs = ("taper interior", "bridge interior, elsewhere", "bridge interior, defect windows", "edge band (within 40 nm of the outline)")
            x = np.arange(len(regs))
            for j, name in enumerate(names):
                ax.bar(x + 0.2 * (j - 1.5) - 0.05, [R[name]["plain"]["residual_rms_by_region_nA"][k] for k in regs], 0.1, color=f"C{j}", label=f"{name}")
                ax.bar(x + 0.2 * (j - 1.5) + 0.05, [R[name]["with_map"]["residual_rms_by_region_nA"][k] for k in regs], 0.1, color=f"C{j}", alpha=0.45)
            ax.set_xticks(x, ["taper interior", "bridge interior", "dip windows", "edge band"])
            ax.set_ylabel("residual rms (nA)")
            ax.set_title(f"weight {wl}: Fig. 2(a) digitized, residual by region\nsolid: no absorption map, pale: with absorption map", fontsize=9)
            ax.legend(fontsize=7)
    fig.tight_layout()
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    path = (FOLDER / "m12_quick.png") if QUICK else (OUT_FIG / "m12_fig2a.png")
    fig.savefig(path, dpi=120)
    print(path)


if __name__ == "__main__":
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    if STAGE == "truths":
        stage_truths(log)
    elif STAGE == "emulate":
        stage_emulate(log)
    elif STAGE == "real":
        stage_real(log)
    elif STAGE == "converge":
        stage_converge(log)
    elif STAGE == "tables":
        stage_tables()
    elif STAGE == "figure":
        stage_figure()
    else:
        raise SystemExit(f"不认识的阶段：{STAGE}")
    if STAGE in ("truths", "emulate", "real"):
        print(f"完成（{STAGE}），用时 {time.time() - t0:.0f} s")

"""M15（按假设的参数走一遍真实数据的规程）：脚本里新写的那些函数的测试。全部用现造的数据。"""
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

from boson.inverse import labsim, measured as ms, synth

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="module")
def m15():
    import run_m15
    return run_m15


@pytest.fixture(scope="module")
def sample(m15):
    """一个样本在两个温度上的单元灵敏度（转变宽度 0.3 K），和加宽的矩形上三种正向模型的算符。"""
    import run_m6 as m6
    cfg, film = m15.cfg7(), m6.wp4_film(transition_width=0.3)
    tc, dmask, defects = synth.random_tc(cfg, np.random.default_rng(7))
    temps = (8.25, 8.33)
    return {"cfg": cfg, "film": film, "tc": tc, "temps": temps, "wt": m15.unit_sensitivity(tc, cfg, film, temps), "doms": m15.domains(cfg, film)}


# ---------------------------------------------------------------- 第 2 步：宽度的上下限
def test_width_bracket_simple_cases(m15):
    T = np.array(m15.T7)
    b = m15.width_bracket(T, [0.0, 0.1, 0.2, 0.3, 1.0, 0.4, 0.1])
    assert b["signal"] and b["peak_index"] == 4 and b["frames_above_half"] == [4, 4]
    assert b["w_lo"] == 0.0 and b["w_hi"] == pytest.approx(T[5] - T[3]) and b["unimodal"]
    b = m15.width_bracket(T, [0.0, 0.1, 0.2, 0.6, 1.0, 0.7, 0.1])                    # 三幅高于半高
    assert b["frames_above_half"] == [3, 5] and b["w_lo"] == pytest.approx(T[5] - T[3]) and b["w_hi"] == pytest.approx(T[6] - T[2])
    b = m15.width_bracket(T, [0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 1.0])                    # 最强的一幅在表的头上：没有上限
    assert b["w_hi"] is None and b["open_high"] and not b["open_low"] and b["w_lo"] == pytest.approx(T[6] - T[5])
    b = m15.width_bracket(T, [0.6, 0.7, 0.8, 0.9, 1.0, 0.9, 0.8])                    # 到处都高于半高：两头都开
    assert b["w_hi"] is None and b["open_low"] and b["open_high"] and b["w_lo"] == pytest.approx(T[6] - T[0])
    b = m15.width_bracket(T, [0.0, 0.5, 0.1, 0.3, 1.0, 0.4, 0.1], se=np.full(7, 0.01))   # 有第二个峰：照样给上下限，另报不是单峰
    assert not b["unimodal"] and b["frames_above_half"] == [4, 4]
    assert not m15.width_bracket(T, [0.01, 0.0, 0.02, -0.01, 0.02, 0.0, 0.01], se=np.full(7, 0.02))["signal"]      # 没有信号：不给


def test_width_upper_bound_is_rigorous_for_unimodal_curves(m15):
    """无噪声、单峰的曲线：真的半高全宽不超过上限（14.3 的论证）；这里用不同位置、不同宽度、两侧不对称的峰来查。"""
    T, dense = np.array(m15.T7), np.array(m15.DENSE)
    shape = lambda t, c, a, b: np.where(t < c, np.exp(-0.5 * ((t - c) / a) ** 2), 1.0 / (1.0 + ((t - c) / b) ** 2))
    n = 0
    for c in np.arange(7.0, 8.6, 0.07):
        for a in (0.03, 0.1, 0.3, 0.8):
            for b_ in (0.02, 0.08, 0.25):
                br = m15.width_bracket(T, shape(T, c, a, b_))
                truth = m15.fwhm(dense, shape(dense, c, a, b_))
                if br["w_hi"] is not None:
                    assert truth is not None and truth <= br["w_hi"] + 1e-9
                    n += 1
                assert m15.covers(br, truth)[1]
    assert n > 20


def test_fwhm_and_covers(m15):
    t = np.arange(6.0, 9.0, 0.01)
    assert m15.fwhm(t, np.exp(-0.5 * ((t - 7.5) / 0.1) ** 2)) == pytest.approx(2.3548 * 0.1, rel=2e-3)
    assert m15.fwhm(t, np.exp(-0.5 * ((t - 8.95) / 0.1) ** 2)) is None                # 高温一侧在表里降不到半高
    br = {"signal": True, "w_lo": 0.08, "w_hi": 0.47}
    assert m15.covers(br, 0.1) == (True, True) and m15.covers(br, 0.05) == (False, True) and m15.covers(br, 0.6) == (False, False)
    assert m15.covers(br, None) == (False, False)                                    # 真值量不出（当作无穷大），有限的上限盖不住
    assert m15.covers({"signal": True, "w_lo": 0.69, "w_hi": None}, None) == (True, True)
    assert m15.covers({"signal": True, "w_lo": 0.69, "w_hi": None}, 0.3) == (False, True)
    assert m15.covers({"signal": False}, 0.1) == (False, False)


# ---------------------------------------------------------------- 与理想参照比
def test_resample_and_similarity(m15):
    jj, ii = np.mgrid[:20, :30]
    U, V = (ii - 14.5) * 25e-9, (jj - 9.5) * 25e-9
    field = np.array([1.0 + 2e6 * U + 3e6 * V, 0.5 - 1e6 * U])                        # 线性的场：线性插值是精确的
    out, ok, full = m15.resample(field, U, V, U, V)
    assert ok.all() and full.all() and np.allclose(out, field, atol=1e-12)
    U2, V2 = U[2:-2, 3:-3] + 7e-9, V[2:-2, 3:-3] - 4e-9                              # 另一张网格（平移过）
    out, ok, full = m15.resample(field, U, V, U2, V2)
    assert ok.all() and full.all() and np.allclose(out[0], 1.0 + 2e6 * U2 + 3e6 * V2, atol=1e-9)
    Ut, Vt = U.T.copy(), V.T.copy()                                                  # 同样的点按转置的次序存（窄桥竖着放的数据）：照器件坐标取，不看行列
    out, ok, full = m15.resample(field, U, V, Ut, Vt)
    assert ok.all() and np.allclose(out, field.transpose(0, 2, 1), atol=1e-9)
    holes = field.copy()
    holes[:, 5, 5] = np.nan
    out, ok, full = m15.resample(holes, U, V, U, V)
    assert not ok[5, 5] and ok[10, 10] and ok.sum() == ok.size - 1                    # 参照里没有值、周围也取不到的格点不算
    out, ok, full = m15.resample(field, U, V, U + 1e-6, V)
    assert not ok[:, -5:].any()                                                      # 参照的范围以外不算
    # 薄膜的边缘：参照只在一条带里有值（带以外是 NaN），分析的网格横向错开 0.3 格。带边上的格点仍取得到值（用带里的格点），不丢
    band = np.where(np.abs(V) < 100e-9, 2.0, np.nan)[None]
    V3 = V + 0.3 * 25e-9
    out, ok, full = m15.resample(band, U, V, U, V3)
    inside = np.abs(V3) < 100e-9
    assert ok[inside].all() and np.allclose(out[0][inside], 2.0) and not full[inside].all()
    assert not ok[np.abs(V3) > 100e-9 + 25e-9].any() and (out[0][~ok] == 0).all()     # 离带一格以外不算
    w_ref = np.abs(field)
    sel = np.ones(U.shape, bool)
    c, a, rho = m15.from_sums(m15.similarity_sums(2.0 * w_ref, w_ref, sel))
    assert c == pytest.approx(1.0) and a == pytest.approx(2.0) and rho == pytest.approx(1.0)
    assert m15.from_sums([0.0, 1.0, 0.0, 5]) is None


# ---------------------------------------------------------------- 正向模型
def test_device_only_domain_reproduces_forward_stack(m15, sample):
    """加宽的矩形上"只有器件"的算符（F0）在器件所在的行里与 synth.forward_stack 相同；带沟槽和外侧薄膜的两种在轮廓外有信号。"""
    cfg, film = sample["cfg"], sample["film"]
    ref = synth.forward_stack(cfg.geometry(sample["tc"]), film, sample["temps"], cfg.bias_current, cfg.tip_radius, cfg.tip_power)
    f0 = m15.stack_of("F0", sample["wt"], sample["doms"])
    assert f0.shape == (2, ref.shape[1] + 2 * m15.PAD, ref.shape[2])
    assert np.abs(f0[:, m15.PAD:-m15.PAD] - ref).max() < 1e-10 * ref.max()
    far = np.r_[0:m15.PAD - 8, f0.shape[1] - m15.PAD + 8:f0.shape[1]]                # 离器件所在的行 8 格以外
    assert np.abs(f0[:, far]).max() < 1e-9 * ref.max()
    f1, f2 = m15.stack_of("F1", sample["wt"], sample["doms"]), m15.stack_of("F2", sample["wt"], sample["doms"])
    mid = slice(ref.shape[2] // 2 - 8, ref.shape[2] // 2 + 8)                         # 窄桥中段的列
    out1, out2 = f1[1][far][:, mid].max() / ref.max(), f2[1][far][:, mid].max() / ref.max()
    assert 1e-4 < out1 < 0.05 and 1e-4 < out2 < 0.1                                   # 轮廓外有信号，但比器件上的小得多
    assert 0.7 < f1[:, m15.PAD:-m15.PAD].max() / ref.max() < 1.0                      # 热漏到外面：器件上的信号变小


def test_padded_config_and_boxes(m15, sample):
    cfg = sample["cfg"]
    g, p = cfg.geometry(), m15.PaddedConfig(cfg).geometry()
    assert p.mask.shape == (g.mask.shape[0] + 2 * m15.PAD, g.mask.shape[1]) and p.mask.sum() == g.mask.sum()
    assert p.y.mean() == pytest.approx(g.y.mean() + m15.PAD * g.h) and np.array_equal(p.x, g.x) and p.h == g.h
    assert m15.PaddedConfig(cfg).bridge_length == cfg.bridge_length                  # 别的属性照原来的 cfg
    box = m15.box_cells(cfg, 0.0)
    assert box[0].size == 4 and box[1].size == 4                                     # 100 nm 的方框，25 nm 的格
    assert p.mask[box].all()                                                         # 方框落在窄桥上
    assert p.mask[m15.box_cells(cfg, 1.0e-6)].all()                                  # 展宽段上的点也在薄膜里


# ---------------------------------------------------------------- 文件：写成实验室那样的文件夹再导入
@pytest.fixture(scope="module")
def small_sim(m15, sample):
    """一个小的带信号链的扫描（名义像素 60 nm，三幅图）。"""
    cfg = dataclasses.replace(sample["cfg"], temperatures=(8.01, 8.25, 8.33))
    wt = m15.unit_sensitivity(sample["tc"], cfg, sample["film"], cfg.temperatures)
    stack = m15.stack_of("F1", wt, sample["doms"])
    sim = labsim.lab_scan({"stack": stack, "tc": sample["tc"]}, m15.PaddedConfig(cfg), pixel=60e-9, window=(4e-6, 6e-6), scale=(1.5, 1.5), angle=90.0, frames=(0, 1, 2), snr=45.0, seed=5,
                          chain=dict(tau=m15.TAU_A, baseline=1.0, phase=25.0), drift="independent", drift_size=0.5e-6, shear_size=0.0, stretch_size=0.0)
    return sim


def test_daisy_folder_with_all_channels_imports_as_synthetic(m15, small_sim, tmp_path):
    import import_daisy
    names = m15.write_daisy_full(tmp_path / "lab", small_sim)
    assert len(names) == 3
    files = sorted(f.name for f in (tmp_path / "lab" / names[0][0]).iterdir())
    assert files == sorted(f"{names[0][1]}-{c}" for c in ("PC2X-fwd.asc", "PC2X-bwd.asc", "PC2Y-fwd.asc", "PC2Y-bwd.asc", "Z-fwd.asc", "Parameters.txt"))
    cfg = m15.import_config(small_sim)
    assert cfg["label"] == "SYNTHETIC"
    setup, _ = import_daisy.import_folder(tmp_path / "lab", tmp_path / "in", cfg, log=lambda s: None)
    assert setup["label"] == "SYNTHETIC" and all(k in setup["images"][0] for k in ("retrace", "quadrature", "quadrature_retrace", "topography"))
    scan = ms.load_scan(tmp_path / "in")
    assert scan.label == "SYNTHETIC" and scan.retrace is not None and scan.topo is not None
    item = small_sim["setup"]["images"][0]                                           # 数值与生成的相同（.asc 写 9 位有效数字）
    assert np.allclose(scan.stack[0], small_sim["arrays"][item["file"]], rtol=1e-8, atol=0)
    assert np.allclose(scan.retrace[0], small_sim["arrays"][item["retrace"]], rtol=1e-8, atol=0)
    assert np.allclose(scan.temps, [8.01, 8.25, 8.33], atol=2e-3)                    # 文件夹名里是原始读数（3 位小数），读入时校准回来
    # 默认仍是 measured；写了不认识的标签就报错
    import yaml
    (tmp_path / "a.yaml").write_text(yaml.safe_dump({k: v for k, v in cfg.items() if k != "label"}), encoding="utf-8")
    assert "label" not in import_daisy.load_config(tmp_path / "a.yaml")
    setup2, _ = import_daisy.import_folder(tmp_path / "lab", tmp_path / "in2", import_daisy.load_config(tmp_path / "a.yaml"), log=lambda s: None)
    assert setup2["label"] == "measured"
    (tmp_path / "b.yaml").write_text(yaml.safe_dump({**cfg, "label": "simulated"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="label"):
        import_daisy.load_config(tmp_path / "b.yaml")


def test_protocol_steps_on_a_folder_without_inversion(m15, small_sim, tmp_path):
    """规程第 1、2 步用在一个文件夹上（不反演）：相位、延迟、对齐、信号–温度的曲线都给出来，没有反演的结果。"""
    m15.write_daisy_full(tmp_path / "lab", small_sim)
    report, results = m15.protocol_from_folder(tmp_path / "lab", m15.import_config(small_sim), tmp_path / "out", invert=False, log=lambda s: None)
    assert results == {} and report["configs"] == {} and report["label"] == "SYNTHETIC"
    s1, s2, tr = report["step1"], report["step2"], small_sim["truth"]
    assert s1["binning"] == 1 and s1["retrace"] == "average"                         # 名义像素 60 nm：不合并
    assert abs(m15.wrap_deg(s1["phase"]["common_deg"] - 25.0)) < 1.0
    assert s1["alignment"]["usable"] and np.allclose(s1["alignment"]["scale"], tr["scale"], rtol=0.06)      # 像素粗（名义 60 nm）、只有三幅：比例只查个大概
    assert np.abs(np.array(s1["alignment"]["shifts_px"]) - np.array(tr["shifts_px"])).max() < 0.5
    assert s1["pixel_m"][0] == pytest.approx(60e-9 / np.sqrt(np.prod(s1["alignment"]["scale"])), rel=1e-9)
    centre = s2["points"]["bridge centre"]
    assert centre["signal"] and all(v is not None for v in centre["values"]) and min(centre["pixels"]) >= 1
    assert 0.5 < s2["noise"]["sigma"] / m15.expected_sigma(tr, 1, True) < 2.0
    assert (tmp_path / "out" / "protocol.json").exists() and not list((tmp_path / "out").glob("sensitivity_*.npy"))


def test_step1_fallbacks_without_retrace_or_quadrature(m15, small_sim):
    """没有回程、没有 Y 分量的文件夹：只用去程、不做相位的处理，照样走得通（真值的几何，不对齐）。"""
    import run_m14 as m14
    scan, Y, Yb = m14.load(small_sim)
    geo = m15.truth_geometry(small_sim, 1)
    only_x = dataclasses.replace(scan, retrace=None)
    scan2, shifts, info, _ = m15.step1(only_x, b=1, geo=geo)
    assert "phase" not in info and "delay" not in info and info["retrace"] == "forward, no shift" and shifts.shape == (3, 2)
    s2, _ = m15.step2(scan2, shifts)
    assert s2["points"]["bridge centre"]["signal"]
    with pytest.raises(ValueError, match="回程"):                                    # X 有回程而 Y 没有：报错，不猜
        m15.step1(scan, Y, None, b=1, geo=geo)
    scan3, _, info3, _ = m15.step1(scan, Y, Yb, b=1, geo=geo)
    assert "delay" in info3 and info3["retrace"] == "average" and abs(m15.wrap_deg(info3["phase"]["common_deg"] - 25.0)) < 1.0
    def broken(scan_b, scale=None):
        raise RuntimeError("拟合不收敛")
    with pytest.raises(m15.AlignmentRefused, match="拟合不收敛"):                    # 对齐里出的错都算认不出器件，单独成一类
        m15.step1(only_x, b=1, aligner=broken)
    assert m15.binning_for(scan) == 1
    assert m15.binning_for(dataclasses.replace(scan, pixel=(20e-9, 20e-9))) == 2 and m15.binning_for(dataclasses.replace(scan, pixel=(25e-9, 25e-9))) == 2


# ---------------------------------------------------------------- 怎么算读得对
REGS = ("bridge_core", "bridge_ends", "taper")


def _cell(q3, q4, q5, q1=True, q2=0.95, w_range=(0.08, 0.15), failed=1):
    region = lambda v, key: {k: ({"value": v, "lo": v, "hi": v} if key == "Q3" else {"median": v}) for k in REGS}
    lo, hi = (0.8, 1.25)
    conf = lambda a, b, c: {"Q3": region(a, "Q3"), "Q4": region(b, "Q4"), "Q5": region(c, "Q5"),
                            "passes": {"Q3": {k: a >= 0.9 for k in REGS}, "Q4": {k: b >= 0.9 for k in REGS}, "Q5": {k: lo <= c <= hi for k in REGS}}}
    return {"n": 40, "failed": failed, "alignment_refused": 1,
            "Q1": {"passes": {"all": q1}}, "Q2": {"passes": q2 >= 0.9, "bridge centre": {"truth_q10_K": w_range[0], "truth_q90_K": w_range[1],
                                                                                     "truth_q10_infinite": w_range[0] is None, "truth_q90_infinite": w_range[1] is None}},
            "configs": {name: conf(q3[k], q4[k], q5[k]) for k, name in enumerate(("main", "L 0.5", "L 1.27"))}}


def _cells():
    return {"main": {"0.02": _cell((0.95, 0.93, 0.92), (0.95, 0.95, 0.85), (1.0, 0.7, 1.4)),
                     "0.3": _cell((0.95, 0.95, 0.95), (0.95, 0.95, 0.95), (1.0, 1.0, 1.0), w_range=(1.1, None)),
                     "1": _cell((0.5, 0.95, 0.95), (0.95, 0.95, 0.95), (1.0, 1.0, 1.0), q1=False, q2=0.5, w_range=(None, None))}}


def test_decision_rule(m15):
    cells = _cells()
    cells["main"]["0.02"]["configs"]["main"]["passes"]["Q4"]["taper"] = False          # 只动展宽段：不影响判定（Q4 只判窄桥内部）
    d = m15.decide(cells)
    assert d["0.02"]["Q3 bridge_core"] == "read"                                     # 三个热化长度下都过
    assert d["0.02"]["Q4 bridge_core"] == "depends on healing length"                # 主配置过，并列的有一个不过
    assert d["0.02"]["Q5 bridge_core"] == "depends on healing length" and d["0.02"]["Q1"] == "read" and d["0.02"]["Q2"] == "read"
    assert d["1"]["Q3 bridge_core"] == "not read" and d["1"]["Q1"] == "not read" and d["1"]["Q2"] == "not read"      # 主配置不过
    # Q4、Q5 只判窄桥内部；别的区域按同样的门槛算出来另报，不是判定
    assert m15.VERDICT_KEYS == ("Q1", "Q2", "Q3 bridge_core", "Q3 bridge_ends", "Q3 taper", "Q4 bridge_core", "Q5 bridge_core")
    assert "Q4 taper" not in d["0.02"] and set(d["0.02"]["reported_only"]) == {"Q4 bridge_ends", "Q4 taper", "Q5 bridge_ends", "Q5 taper"}
    assert d["0.02"]["reported_only"]["Q4 taper"] == "not read" and d["0.02"]["reported_only"]["Q4 bridge_ends"] == "depends on healing length"
    assert d["0.02"]["width_range_K"] == [0.08, 0.15] and d["0.3"]["width_range_K"] == [1.1, None] and d["1"]["width_range_K"] == [None, None]
    # 第 2 步的上下限与哪几种宽度相容
    narrow, broad = {"signal": True, "w_lo": 0.0, "w_hi": 0.23}, {"signal": True, "w_lo": 0.69, "w_hi": None}
    assert m15.compatible_widths(narrow, d) == ["0.02"] and m15.compatible_widths(broad, d) == ["0.3", "1"]
    assert m15.compatible_widths({"signal": True, "w_lo": 0.3, "w_hi": 0.6}, d) == [] and m15.compatible_widths({"signal": False}, d) == []
    g = m15.given(d, ["0.02"])
    assert set(g) == set(m15.VERDICT_KEYS) and g["Q3 bridge_core"] and not g["Q4 bridge_core"] and g["Q1"]
    g = m15.given(d, ["0.3", "1"])                                                   # 两种宽度都相容：都读得对的才给
    assert g["Q4 bridge_core"] and not g["Q3 bridge_core"] and not g["Q1"]
    assert not any(m15.given(d, []).values())                                        # 没有相容的宽度：什么都不给
    assert d["0.02"]["samples"] == {"n": 40, "failed": 1, "alignment_refused": 1}     # 失败的样本数跟着判定走
    # 14.4 第 4 条在每个样本上各做一次（另报）
    row = lambda br: {"step2": {"points": {"bridge centre": br}}}
    rows = {0.02: [row(narrow), row(narrow), row({"signal": True, "w_lo": 0.3, "w_hi": 0.6}), {"failed": "x"}], 0.3: [row(broad)], 1.0: [row(broad), row(narrow)]}
    g = m15.gate_statistics(rows, d)
    assert g["0.02"] == {"n": 3, "compatible_sets": {"0.02": 2, "none": 1}, "includes_true_width": 2, "given": g["0.02"]["given"]} and g["0.02"]["given"]["Q3 bridge_core"] == 2
    assert g["0.3"]["compatible_sets"] == {"0.3、1": 1} and g["0.3"]["includes_true_width"] == 1 and g["0.3"]["given"]["Q3 bridge_core"] == 0
    assert g["1"]["includes_true_width"] == 1 and g["1"]["n"] == 2


def test_decision_not_judged_when_too_many_samples_fail(m15):
    cells = _cells()
    cells["main"]["0.3"] = _cell((0.95, 0.95, 0.95), (0.95, 0.95, 0.95), (1.0, 1.0, 1.0), w_range=(1.1, None), failed=5)       # 5 / 40 超过 10%
    d = m15.decide(cells)
    assert all(d["0.3"][k] == "not judged" for k in m15.VERDICT_KEYS) and d["0.3"]["width_range_K"] == [0.0, None] and d["0.3"]["samples"]["failed"] == 5
    narrow = {"signal": True, "w_lo": 0.0, "w_hi": 0.23}
    assert m15.compatible_widths(narrow, d) == ["0.02", "0.3"]                       # 不判的宽度与什么上下限都相容
    assert not any(m15.given(d, ["0.02", "0.3"]).values())                           # 所以有它在就什么都不给
    cells["main"]["0.3"]["failed"] = 4                                               # 正好 10%：不超过界限，照常判
    assert m15.decide(cells)["0.3"]["Q3 bridge_core"] == "read"
    cells["main"]["1"] = {"n": 40, "failed": 40, "alignment_refused": 40}            # 一个都没算出来
    assert m15.decide(cells)["1"]["Q1"] == "not judged"


def test_marks_do_not_change_verdicts(m15):
    cells = _cells()
    main = cells["main"]["0.02"]["configs"]["main"]
    main["Q3"]["bridge_core"].update(above_step2={"value": 0.1, "lo": 0.02, "hi": 0.2}, above_mode={"value": 0.0, "lo": -0.01, "hi": 0.01})
    main["Q4_above_null"] = {"bridge_core": {"value": 0.3, "lo": 0.1, "hi": 0.4}}
    cells["main"]["0.02"]["configs"]["L 0.5"]["borderline"] = {"Q3": {"bridge_core": True}}
    plain, d = m15.decide(_cells())["0.02"], m15.decide(cells)["0.02"]
    assert d["above_null"]["Q3 bridge_core"] is True and d["above_null"]["Q3 bridge_core spatial"] is False and d["above_null"]["Q4 bridge_core"] is True
    assert d["above_null"]["Q3 taper"] is None and d["above_null"]["Q3 taper spatial"] is None       # 没有算出来的不标
    assert d["borderline"]["Q3 bridge_core"] and not d["borderline"]["Q3 taper"] and not d["borderline"]["Q1"]
    assert all(d[k] == plain[k] for k in m15.VERDICT_KEYS)                           # 标记不改判定


def test_small_statistics(m15):
    assert m15.straddles({"lo": 0.85, "hi": 0.95}, 0.9) and not m15.straddles({"lo": 0.91, "hi": 0.95}, 0.9) and not m15.straddles({"lo": 0.7, "hi": 0.89}, 0.9)
    assert m15.straddles({"lo": 1.2, "hi": 1.3}, (0.8, 1.25)) and not m15.straddles({"lo": 0.9, "hi": 1.1}, (0.8, 1.25))
    assert not m15.straddles(None, 0.9) and not m15.straddles({"value": None}, 0.9)
    # 逐幅的相似度：只算参照的能量占 10% 以上的各幅
    c, n = m15.per_frame_similarity([[1.0, 1.0, 1.0], [0.0, 1.0, 0.01], [0.5, 1.0, 1.0]])
    assert c == pytest.approx(0.75) and n == 2
    assert m15.per_frame_similarity([[0.0, 1.0, 0.0]]) == (None, 0)
    # 成对的自助法：每个样本上两种做法的差都一样时，差的区间没有宽度（不成对地抽就会有）
    a = np.arange(10.0) * 3
    d = m15._boot_diff(np.c_[a, a - 2.0, np.full(10, 10.0)])
    assert d["value"] == pytest.approx(0.2) and d["lo"] == pytest.approx(0.2) and d["hi"] == pytest.approx(0.2)
    d = m15._boot_median_diff([(0.9, 0.5), (0.8, 0.4), (None, 0.3), (0.7, None), (0.95, 0.55)])
    assert d["value"] == pytest.approx(0.4) and d["lo"] <= 0.4 <= d["hi"]
    assert m15._boot_median_diff([(None, 0.3)]) is None and m15._boot_ratio([]) is None
    r = m15._boot_ratio([(9.0, 10.0)] * 5 + [(5.0, 10.0)] * 5)
    assert r["value"] == pytest.approx(0.7) and r["lo"] < 0.7 < r["hi"]
    # 判定用的门槛
    assert m15.sample_pass("Q3", 0.9) and not m15.sample_pass("Q3", 0.89) and m15.sample_pass("Q4", 0.95) and not m15.sample_pass("Q4", 0.5)
    assert m15.sample_pass("Q5", 0.8) and m15.sample_pass("Q5", 1.25) and not m15.sample_pass("Q5", 1.3) and not m15.sample_pass("Q5", 0.79)


def test_interval_errors_and_nulls(m15):
    """逐幅反卷积的区间与真值比，加两种不看空间位置的对照。一行六个格点，最后一个没有区间。"""
    T = np.array(m15.T7)
    pk = np.array([[T[4], T[4], T[4], T[3], T[3], np.nan]])
    lo = np.array([[T[3], T[3], T[3], T[2], T[2], np.nan]])
    hi = np.array([[T[5], T[5], T[5], T[4], T[4], np.nan]])
    truth = np.array([[8.20, 8.40, 8.02, 7.80, 8.30, 8.00]])
    res = {"interval": (lo, hi), "peak_frame_temperature": pk, "temps": T, "grid": {"U": np.array([[-3.0, -2.0, -1.0, 1.0, 2.0, 3.0]])}}
    e = m15.interval_errors(res, truth, {"all": np.ones((1, 6), bool)})["all"]
    assert (e["cells"], e["clear"], e["inside"]) == (6, 5, 3)
    assert e["null_inside"][4] == 3 and e["null_inside"][3] == 3 and e["null_inside"][0] == 0     # 都报第 4 幅：8.20、8.02、8.30 在 8.01–8.33 里
    assert e["null_neg"][4] == 2 and e["null_pos"][4] == 1
    assert (e["mode_frame"], e["mode_inside"], e["off_mode"], e["off_mode_inside"], e["off_mode_if_mode"]) == (4, 3, 2, 1, 1)
    assert e["peak_sq"] == pytest.approx(((pk - truth) ** 2)[0, :5].sum())
    # 两头的幅：区间只有一头
    res2 = {"interval": (np.array([[np.nan, T[5]]]), np.array([[T[1], np.nan]])), "peak_frame_temperature": np.array([[T[0], T[6]]]), "temps": T, "grid": {"U": np.array([[-1.0, 1.0]])}}
    e = m15.interval_errors(res2, np.array([[6.0, 9.5]]), {"all": np.ones((1, 2), bool)})["all"]
    assert e["inside"] == 2 and e["null_inside"][0] == 1 and e["null_inside"][6] == 1


def _row(m15, i, inside=95, clear=100, c=0.95, a=1.0, peak=8.25, w_true=0.1, covered=True, scale=0.01, shift=0.05, configs=("main", "L 0.5", "L 1.27", "|j|")):
    """_run 返回的一行（现造的数）。三个区域取同样的数。"""
    T = m15.T7
    k = int(np.argmin(np.abs(np.array(T) - peak)))
    null = [0] * len(T)
    null[k] = 80
    F = lambda: {r: {"cells": 120, "clear": clear, "inside": inside, "peak_sq": 0.01 * clear, "floor_sq": 0.001 * clear, "null_inside": list(null), "null_neg": [v // 2 for v in null],
                     "null_pos": [v - v // 2 for v in null], "null_sq": [0.02 * clear] * len(T), "mode_frame": k, "mode_inside": 85, "off_mode": 20, "off_mode_inside": 12,
                     "off_mode_if_mode": 4} for r in REGS}
    sums = lambda c_, a_: {r: [a_, (a_ / c_) ** 2, 1.0, 100] for r in REGS}          # 参照的平方和取 1：点积 = 幅度比
    frames = {r: [[a, (a / c) ** 2, 1.0] if j == k else [0.0, 0.0, 0.0] for j in range(len(T))] for r in REGS}
    conf = lambda: {"F": F(), "vs_true_sensitivity": sums(0.8, 1.1), "sim": sums(c, a), "sim_interior": sums(c, a), "sim_frames": frames, "sim_null": sums(0.5, 0.6),
                    "flags": ["stability"], "misfit": 0.05, "quiet_excess": 1.0, "healing_um": 0.86, "cutoff_nm": 155.0}
    point = {"signal": True, "w_lo": 0.08, "w_hi": 0.32, "unimodal": True, "peak_temperature_K": peak, "truth": w_true, "covered": covered, "covered_upper": True}
    return {"i": i, "seconds": 10.0, "geometry": {"scale_error": [scale, -scale / 2], "shift_error_px": [shift] * 6, "flags": 0, "kinds": {}},
            "phase": {"error_deg": 1.0, "flagged": False}, "delay": {"estimate_px": 4.2, "true_px": 4.0, "tau_px": 1.0},
            "step2": {"sigma_over_expected": 1.0, "max_over_sigma": 50.0, "points": {name: dict(point) for name in m15.POINTS}},
            "outside": {"measured": {"+v": [0.1, 0.05, 0.02], "-v": [0.1, 0.05, 0.02]}, "truth": {"+v": [0.08, 0.04, 0.01], "-v": [0.08, 0.04, 0.01]}},
            "configs": {name: conf() for name in configs}}


def test_summarise_counts_failures_and_applies_the_thresholds(m15):
    near = lambda v: pytest.approx(v, rel=2e-3)
    rows = [_row(m15, i) for i in range(10)] + [{"i": 10, "failed": "RuntimeError: x", "seconds": 1.0}, {"i": 11, "failed": "alignment refused: y", "seconds": 1.0}]
    s = m15.summarise(rows)
    assert (s["n"], s["failed"], s["alignment_refused"]) == (12, 2, 1)               # 失败的不进统计；对齐被拒绝的单独数
    q1 = s["Q1"]
    assert q1["passes"] == {"scale": True, "shift": True, "phase": True, "delay": True, "all": True} and not q1["borderline"]      # 被拒绝的样本数不进判据
    assert q1["scale_error"]["median"] == near(0.01) and q1["shift_within"]["value"] == 1.0 and q1["delay_error"]["median"] == near(0.05)
    c = s["configs"]["main"]
    q3 = c["Q3"]["bridge_core"]
    assert q3["value"] == near(0.95) and c["passes"]["Q3"]["bridge_core"] and c["passes"]["Q4"]["taper"] and c["passes"]["Q5"]["taper"]
    assert c["Q4"]["bridge_core"]["median"] == near(0.95) and c["Q5"]["bridge_core"]["median"] == near(1.0)
    assert q3["null_step2"] == near(0.8) and q3["above_step2"]["value"] == near(0.15) and q3["above_step2"]["lo"] == near(0.15)
    assert c["Q3"]["taper"]["null_step2"] == near(0.8)                               # 展宽段：两侧各用自己一侧的点（40 + 40）
    assert q3["null_mode"] == near(0.85) and q3["above_mode"]["value"] == near(0.10) and q3["off_mode_share"] == near(0.2)
    assert q3["off_mode_covered"] == near(0.6) and q3["off_mode_covered_if_mode"] == near(0.2)
    assert q3["null_same_frame"] == near(0.8) and q3["null_same_frame_index"] == 4 and q3["per_sample"]["median"] == near(0.95)
    assert c["Q4_null"]["bridge_core"]["median"] == near(0.5) and c["Q4_above_null"]["bridge_core"]["value"] == near(0.45)
    assert c["Q4_per_frame"]["bridge_core"]["median"] == near(0.95) and c["Q4_frames_with_energy"]["bridge_core"] == 1
    assert c["similarity_to_true_sensitivity"]["taper"]["median"] == near(0.8) and c["amplitude_to_true_sensitivity"]["taper"]["median"] == near(1.1)
    assert c["cells_compared_share"]["bridge_core"] == near(100 / 120)
    assert c["per_sample_pass"] == {q: {k: 1.0 for k in REGS} for q in ("Q3", "Q4", "Q5")} and s["per_sample_joint"]["Q4"]["taper"] == 1.0
    assert s["Q2"]["passes"] and s["Q2"]["bridge centre"]["both_finite"] == 10 and s["Q2"]["bridge centre"]["truth_q10_K"] == near(0.1)
    # 没有信号的点：第 2 步的对照算 0
    quiet = _row(m15, 0)
    quiet["step2"]["points"]["bridge centre"] = {"signal": False, "w_lo": None, "w_hi": None, "unimodal": None, "peak_temperature_K": 8.25, "truth": 0.1, "covered": False, "covered_upper": False}
    assert m15.step2_null(quiet, "main", "bridge_core") == 0 and m15.step2_null(quiet, "main", "taper") == 80 and m15.step2_null(_row(m15, 0), "main", "bridge_core") == 80


def test_summarise_mixed_samples_and_decision(m15):
    near = lambda v: pytest.approx(v, rel=2e-3)
    rows = [_row(m15, i, inside=95 if i < 5 else 80) for i in range(10)]
    for r in rows:
        r["configs"]["L 0.5"]["sim"] = {k: [0.6, (0.6 / 0.95) ** 2, 1.0, 100] for k in REGS}       # 热化长度给 0.5 μm：幅度比出界
    s = m15.summarise(rows)
    c = s["configs"]["main"]
    assert c["Q3"]["bridge_core"]["value"] == near(0.875) and not c["passes"]["Q3"]["bridge_core"] and c["borderline"]["Q3"]["bridge_core"]     # 合计不过门槛，区间跨过门槛
    assert c["per_sample_pass"]["Q3"]["bridge_core"] == near(0.5) and s["per_sample_joint"]["Q3"]["bridge_core"] == near(0.5)
    assert not s["configs"]["L 0.5"]["passes"]["Q5"]["bridge_core"] and s["configs"]["L 0.5"]["passes"]["Q4"]["bridge_core"] and s["per_sample_joint"]["Q5"]["bridge_core"] == 0.0
    d = m15.decide({"main": {f"{w:g}": s for w in m15.WIDTHS}})["0.02"]
    assert d["Q3 bridge_core"] == "not read" and d["Q4 bridge_core"] == "read" and d["Q5 bridge_core"] == "depends on healing length" and d["Q1"] == "read"
    assert d["borderline"]["Q3 bridge_core"] and d["above_null"]["Q4 bridge_core"] is True
    # Q1：相位估不出来的算不过；位移的门槛按帧数
    rows = [_row(m15, i) for i in range(5)]
    for r in rows:
        del r["phase"]
    q1 = m15.summarise(rows)["Q1"]
    assert not q1["passes"]["phase"] and not q1["passes"]["all"] and q1["passes"]["scale"]
    q1 = m15.summarise([_row(m15, i, shift=0.5 if i < 2 else 0.05) for i in range(10)])["Q1"]
    assert q1["shift_within"]["value"] == near(0.8) and not q1["passes"]["shift"] and not q1["passes"]["all"]
    q1 = m15.summarise([_row(m15, i, scale=0.05 if i < 6 else 0.01) for i in range(10)])["Q1"]
    assert not q1["passes"]["scale"] and q1["borderline"]
    # Q2：真值量不出的当作无穷大；范围取宽的（10% 向下取，90% 向上取）
    centre = m15.summarise([_row(m15, i, w_true=None if i == 9 else 0.1 + 0.01 * i) for i in range(10)])["Q2"]["bridge centre"]
    assert centre["truth_q10_K"] == near(0.10) and centre["truth_q90_infinite"] and centre["truth_q90_K"] is None and centre["truth_not_measurable"] == 1 and centre["both_finite"] == 9
    q2 = m15.summarise([_row(m15, i, covered=i < 8) for i in range(10)])["Q2"]
    assert not q2["passes"] and q2["bridge centre"]["covered"]["value"] == near(0.8)
    # 一个样本都没算出来：没有判据可算
    s = m15.summarise([{"i": 0, "failed": "alignment refused: y", "seconds": 1.0}])
    assert "configs" not in s and s["failed"] == 1 and s["alignment_refused"] == 1


def test_tables_render_from_summaries(m15, tmp_path, monkeypatch):
    """表格的函数在汇总的结构上跑得通（各列的键都对得上），判定的表里只有判定的量。"""
    import json
    rows = [_row(m15, i) for i in range(12)] + [{"i": 12, "failed": "alignment refused: y", "seconds": 1.0}]      # 13 个里失败 1 个：不到 10%，照常判
    ref = [_row(m15, i, configs=("main",)) for i in range(12)]
    for r in ref:                                                                    # reference F0：理想参照的两种配置只有与真值的比较，主配置没有"别的样本的参照"
        r["configs"]["ideal"] = r["configs"]["ideal |j|"] = {"vs_true_sensitivity": {k: [0.9, 1.0, 1.0, 100] for k in REGS}}
        del r["configs"]["main"]["sim_null"]
    cells = {cell: {f"{w:g}": m15.summarise(ref if cell == "reference F0" else rows) for w in m15.WIDTHS} for cell in m15.CELLS}
    decision = m15.decide(cells)
    results = {"emulation": {"settings": {"n": 13}, "cells": cells, "decision": decision, "gate": m15.gate_statistics({w: rows for w in m15.WIDTHS}, decision)},
               "standin": {"standin_w0.02": {"name": "standin_w0.02", "width_K": 0.02, "refused": "认不出器件"}}}
    (tmp_path / "r.json").write_text(json.dumps(results), encoding="utf-8")           # 汇总能直接写成 JSON
    monkeypatch.setattr(m15, "RESULTS", tmp_path / "r.json")
    monkeypatch.setattr(m15, "OUT_REP", tmp_path)
    out = []
    m15.stage_tables(out.append)
    text = out[0]
    assert all(f"## 表 {n}　" in text for n in range(1, 14)) and "对齐被拒绝：认不出器件" in text
    verdicts = text.split("## 表 9")[1].split("另报的区域")[0]
    assert "| Q3 窄桥内部 | 读得对" in verdicts and "| Q4 窄桥内部 | 读得对；比对照好" in verdicts and "Q4 展宽段" not in verdicts
    assert "| Q4 展宽段 | 三个热化长度下都过门槛" in text.split("另报的区域")[1]
    assert "| 主格的样本：总数、失败的、其中对齐被拒绝的 | 13、1、1 |" in verdicts
    assert (tmp_path / "m15_tables.md").read_text(encoding="utf-8") == text
    # 失败的样本太多：这种宽度不判，表里照实写
    many = rows[:6] + [{"i": 6, "failed": "alignment refused: y", "seconds": 1.0}]
    cells["main"] = {f"{w:g}": m15.summarise(many) for w in m15.WIDTHS}
    results["emulation"]["decision"] = m15.decide(cells)
    (tmp_path / "r.json").write_text(json.dumps(results), encoding="utf-8")
    out = []
    m15.stage_tables(out.append)
    assert "| Q3 窄桥内部 | 不判（失败的样本太多） |" in out[0]


def test_fingerprints(m15):
    a = m15.code_fingerprint()
    assert len(a) == 16 and a == m15.code_fingerprint()
    marks = {m15.settings_fingerprint("main", 0.02), m15.settings_fingerprint("main", 0.3), m15.settings_fingerprint("harder", 0.02)}
    assert len(marks) == 3                                                           # 格子、宽度不同，指纹不同

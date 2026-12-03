"""M13：Daisy 文件的读写和导入，沟槽形貌上的定位（boson.inverse.daisy、labgeom、labsim，scripts/import_daisy.py）。"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from boson.inverse import daisy, labgeom as lg, labsim, measured as ms, synth

ROOT = Path(__file__).resolve().parents[1]
DESIGN = {"bridge_length": 1.3e-6, "bridge_width": 2.0e-7, "taper_slope": 0.6}


def _importer():
    spec = importlib.util.spec_from_file_location("import_daisy", ROOT / "scripts" / "import_daisy.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["import_daisy"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def sim():
    """一个小的实验室条件的扫描：信号是"薄膜里是 1"的假样本，三幅图，窗口 3 × 4 μm，名义像素 50 nm。"""
    cfg = synth.SynthConfig()
    mask = cfg.geometry().mask
    sample = {"stack": np.broadcast_to(mask.astype(float), (len(cfg.temperatures), *mask.shape)).copy(), "tc": np.where(mask, 8.2, np.nan)}
    out = labsim.lab_scan(sample, cfg, pixel=50e-9, window=(3e-6, 4e-6), scale=(1.42, 1.58), angle=92.0, frames=(2, 9, 16), seed=3, trench_width=3.0e-7,
                          drift_size=0.6e-6, shear_size=100e-9, stretch_size=100e-9)
    out["cfg"] = cfg
    return out


# ---------------------------------------------------------------- 文件
def test_asc_round_trip_and_header(tmp_path):
    rng = np.random.default_rng(0)
    a = rng.normal(0.0, 0.05, (30, 20))
    daisy.write_asc(tmp_path / "Scan_7-PC2X-fwd.asc", a, "PC2X", "fwd", 4e-6, 6e-6, x_offset=1.229e-5, y_offset=9.559e-6)
    b, head = daisy.read_asc(tmp_path / "Scan_7-PC2X-fwd.asc")
    assert np.allclose(b, a, rtol=1e-8, atol=0) and b.shape == (30, 20)
    info = daisy.frame_info(head)
    assert (info["channel"], info["direction"], info["nx"], info["ny"]) == ("PC2X", "fwd", 20, 30)
    assert info["x_length"] == 4e-6 and info["y_offset"] == 9.559e-6 and info["z_unit"] == "V"
    assert np.array_equal(ms.read_array(tmp_path / "Scan_7-PC2X-fwd.asc"), b)       # 分析的读入也认 .asc，数值相同
    text = (tmp_path / "Scan_7-PC2X-fwd.asc").read_text().replace("# x-pixels:  20", "# x-pixels:  21")
    (tmp_path / "bad.asc").write_text(text)
    with pytest.raises(ValueError, match="x-pixels"):
        daisy.read_asc(tmp_path / "bad.asc")
    (tmp_path / "plain.asc").write_text("1 2\n3 4\n")
    with pytest.raises(ValueError, match="Start of Data"):
        daisy.read_asc(tmp_path / "plain.asc")


def test_parameters_and_units(tmp_path):
    daisy.write_parameters(tmp_path / "Scan_7-Parameters.txt", {
        "Written to": "C:\\somewhere\\run\\08_c2.79K_20nm_50uW\\Scan_7-Parameters.txt", "Scan Lines": "300 ", "Scan Columns": "200 ", "Pixel Size": "20 nm", "Scan Range X": "4000 nm",
        "Scan Range Y": "6000 nm", "Scan Offset X": "1.229e+04 nm", "Scan Rotation": "355.5 deg", "Sample Time": "2e+04 us", "Scan Speed": "1000 nm/s",
        "Excitation Frequency": "49.550921 kHz", "Odd": "3 furlongs"})
    p = daisy.read_parameters(tmp_path / "Scan_7-Parameters.txt")
    acq = daisy.acquisition(p)
    assert (acq["columns"], acq["lines"]) == (200, 300)
    assert np.isclose(acq["pixel_m"], 20e-9) and np.isclose(acq["range_y_m"], 6e-6) and np.isclose(acq["sample_time_s"], 0.02)
    assert np.isclose(acq["scan_speed_m_per_s"], 1e-6) and np.isclose(acq["excitation_frequency_Hz"], 49550.921) and acq["rotation_deg"] == 355.5
    assert acq["offset_y_m"] is None                                              # 没写的项是 None，不猜
    assert daisy.saved_folder(p) == "08_c2.79K_20nm_50uW"                         # 记的是参数文件的完整路径：取它所在的文件夹名
    assert daisy.saved_folder({"Written to": "D:/data/run/05_c3.10K"}) == "05_c3.10K"       # 最后一级不是文件名时就取它
    assert daisy.folder_temperature(daisy.saved_folder(p), r"c([0-9.]+)K") == 2.79
    assert np.isclose(ms.calibrate_temperature(2.79), 6.70, atol=0.005)           # 论文的校准：2.79 K 的读数是 6.70 K
    with pytest.raises(ValueError, match="单位"):
        daisy.parameter(p, "Odd")
    with pytest.raises(ValueError, match="找不到温度"):
        daisy.folder_temperature("no temperature here", r"c([0-9.]+)K")


def test_import_round_trip(sim, tmp_path):
    """导入再读回：数组与 .asc 里的数逐位相同；温度、像素、通道与造文件时写的一致。"""
    imp = _importer()
    names = labsim.write_daisy(tmp_path / "lab", sim)
    cfg = {"signal": "PC2X", "topography": "Z", "temperature": {"pattern": r"c([0-9.]+)K", "calibrated": False}, "unit": "V", "length_scale": "auto",
           "device": {"design": DESIGN, "angle": 90.0, "centre": "auto", "topography": {"kind": "trench", "trench_width": 2.5e-7}}}
    (tmp_path / "import.yaml").write_text(yaml.safe_dump(cfg))
    setup, notes = imp.import_folder(tmp_path / "lab", tmp_path / "out", imp.load_config(tmp_path / "import.yaml"), log=lambda s: None)
    scan = ms.load_scan(tmp_path / "out")
    assert scan.label == "measured" and scan.fast_axis == "x" and scan.meta["length_scale"] == "auto"
    assert np.allclose(scan.pixel, (50e-9, 50e-9), rtol=1e-9, atol=0)
    for k, (folder, stem) in enumerate(names):
        raw, _ = daisy.read_asc(tmp_path / "lab" / folder / f"{stem}-PC2X-fwd.asc")
        assert np.array_equal(scan.stack[k], raw)                                 # 逐位相同
        assert np.array_equal(scan.topo[k], daisy.read_asc(tmp_path / "lab" / folder / f"{stem}-Z-fwd.asc")[0])
        assert np.allclose(raw, sim["arrays"][sim["setup"]["images"][k]["file"]], rtol=1e-8, atol=1e-12)
    assert np.allclose(scan.temps, sim["truth"]["temperatures_K"], rtol=0, atol=2e-3)          # 文件夹名里的读数只有三位小数
    assert [r["scan"] for r in setup["acquisition"]] == [s for _, s in names] and np.isclose(setup["acquisition"][0]["sample_time_s"], 0.02)
    assert "synthetic" not in yaml.safe_dump(setup["acquisition"]).replace("software_version: synthetic", "")       # 保存路径没有往下传


def test_import_refuses_inconsistent_scans(sim, tmp_path):
    imp = _importer()
    names = labsim.write_daisy(tmp_path / "lab", sim)
    folder, stem = names[1]
    daisy.write_asc(tmp_path / "lab" / folder / f"{stem}-PC2X-fwd.asc", np.zeros((10, 12)), "PC2X", "fwd", 3e-6, 4e-6)
    cfg = {"signal": "PC2X", "temperature": {"pattern": r"c([0-9.]+)K", "calibrated": False}, "unit": "V", "device": {"design": DESIGN, "angle": 90.0}}
    with pytest.raises(SystemExit, match="行"):                                   # 与参数文件的像素数不符
        imp.import_folder(tmp_path / "lab", tmp_path / "out", cfg, log=lambda s: None)
    cfg["temperature"] = {"pattern": r"T=([0-9.]+)", "calibrated": False}
    with pytest.raises(SystemExit, match="找不到温度"):
        imp.import_folder(tmp_path / "lab", tmp_path / "out2", cfg, log=lambda s: None)


def test_import_backward_missing_channel_and_duplicate_temperature(sim, tmp_path):
    imp = _importer()
    names = labsim.write_daisy(tmp_path / "lab", sim)
    cfg = {"signal": "PC2X", "topography": "Z", "temperature": {"pattern": r"c([0-9.]+)K", "calibrated": False}, "unit": "V",
           "device": {"design": DESIGN, "angle": 90.0, "topography": {"kind": "trench"}}}
    back = {}
    for k, (folder, stem) in enumerate(names):                                    # 给每幅补一个回程的文件
        fwd, head = daisy.read_asc(tmp_path / "lab" / folder / f"{stem}-PC2X-fwd.asc")
        back[k] = fwd[:, ::-1] * 0.5
        daisy.write_asc(tmp_path / "lab" / folder / f"{stem}-PC2X-bwd.asc", back[k], "PC2X", "bwd", 3e-6, 4e-6)
    imp.import_folder(tmp_path / "lab", tmp_path / "out", cfg, log=lambda s: None)
    scan = ms.load_scan(tmp_path / "out")
    assert scan.retrace is not None and all(np.allclose(scan.retrace[k], back[k], rtol=1e-8, atol=1e-15) for k in back)      # 回程原样交给分析
    imp.import_folder(tmp_path / "lab", tmp_path / "out_no_back", {**cfg, "backward": "ignore"}, log=lambda s: None)
    assert ms.load_scan(tmp_path / "out_no_back").retrace is None
    folder, stem = names[2]
    (tmp_path / "lab" / folder / f"{stem}-Z-fwd.asc").unlink()                    # 有一幅没有形貌
    with pytest.raises(SystemExit, match="只有一部分扫描有 topography"):
        imp.import_folder(tmp_path / "lab", tmp_path / "out2", cfg, log=lambda s: None)
    del cfg["topography"]
    extra = tmp_path / "lab" / names[0][0]                                        # 同一个文件夹里再放一幅：同一个温度两幅
    daisy.write_asc(extra / "Scan_999-PC2X-fwd.asc", np.zeros((80, 60)), "PC2X", "fwd", 3e-6, 4e-6)
    with pytest.raises(SystemExit, match="同一个温度"):
        imp.import_folder(tmp_path / "lab", tmp_path / "out3", cfg, log=lambda s: None)


def test_import_with_listed_temperatures_and_windows_line_endings(sim, tmp_path):
    """温度逐个文件夹写；.asc 是 Windows 换行、带 BOM 也能读；参数文件里单位不认识的可选项不让导入停下。"""
    imp = _importer()
    names = labsim.write_daisy(tmp_path / "lab", sim)
    for folder, stem in names:
        path = tmp_path / "lab" / folder / f"{stem}-PC2X-fwd.asc"
        path.write_bytes(b"\xef\xbb\xbf" + path.read_text().replace("\n", "\r\n").encode())
    folder, stem = names[0]
    par = tmp_path / "lab" / folder / f"{stem}-Parameters.txt"
    par.write_text(par.read_text().replace("Scan Rotation:                  0 deg", "Scan Rotation:                  0 deg\nLine Frequency:                 3 furlongs"))
    cfg = {"signal": "PC2X", "temperature": {"values": {f: 3.0 + 0.5 * k for k, (f, _) in enumerate(names)}, "calibrated": False}, "unit": "V",
           "device": {"design": DESIGN, "angle": 90.0, "centre": [1.5e-6, 2.0e-6]}}
    setup, notes = imp.import_folder(tmp_path / "lab", tmp_path / "out", cfg, log=lambda s: None)
    scan = ms.load_scan(tmp_path / "out")
    assert np.allclose(scan.temps, ms.calibrate_temperature([3.0, 3.5, 4.0])) and scan.stack.shape == (3, 80, 60)
    assert np.allclose(scan.stack[1], sim["arrays"][sim["setup"]["images"][1]["file"]], rtol=1e-8, atol=1e-12)
    assert any("Line Frequency" in n for n in notes) and "line_frequency_Hz" not in setup["acquisition"][0]


def test_length_scale_in_setup(sim, tmp_path):
    labsim.write_folder(tmp_path / "a", sim)
    setup = yaml.safe_load((tmp_path / "a" / "setup.yaml").read_text())
    setup["length_scale"] = [1.5, 1.5]
    (tmp_path / "a" / "setup.yaml").write_text(yaml.safe_dump(setup))
    scan = ms.load_scan(tmp_path / "a")
    assert np.allclose(scan.pixel, (50e-9 / 1.5,) * 2) and scan.meta["nominal_pixel"] == [50e-9, 50e-9]
    setup["length_scale"] = [1.5]
    (tmp_path / "a" / "setup.yaml").write_text(yaml.safe_dump(setup))
    with pytest.raises(ValueError, match="length_scale"):
        ms.load_scan(tmp_path / "a")


# ---------------------------------------------------------------- 模板和定位
def test_coordinates_match_measured_when_unscaled():
    U, V = lg.sample_coordinates((7, 9), (40e-9, 40e-9), (1.1e-7, 2.3e-7), 17.0)
    U0, V0 = ms.device_coordinates((7, 9), (40e-9, 40e-9), (1.1e-7, 2.3e-7), 17.0)
    assert np.allclose(U, U0, rtol=0, atol=1e-18) and np.allclose(V, V0, rtol=0, atol=1e-18)


def test_trench_template_is_two_bands_outside_the_outline():
    shape, pixel = (80, 60), (25e-9, 25e-9)
    centre = (30 * 25e-9, 40 * 25e-9)
    t = lg.trench_template(shape, pixel, DESIGN, centre, 90.0, width=2.5e-7, blur=0.0)
    row = t[40]                                                                   # 过窄桥中心、垂直于窄桥的一条线
    x = (np.arange(60) + 0.5) * 25e-9 - centre[0]
    assert np.all(row[np.abs(x) < 0.08e-6] == 0) and np.all(row[np.abs(x) > 0.38e-6] == 0)       # 窄桥上和沟槽外侧都是膜
    assert np.all(row[(np.abs(x) > 0.13e-6) & (np.abs(x) < 0.32e-6)] == 1)                        # 0.1–0.35 μm 是沟槽
    assert np.isclose(row.sum() * 25e-9, 2 * 2.5e-7, rtol=0.02)                                   # 两条，各 250 nm 宽


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_fit_recovers_position_scale_angle(sign):
    """解析的沟槽形貌（另一套子像素和抹开的宽度）加倾斜、逐行跳变和噪声：位置、比例、转角、宽度都还原；Z 的正方向反过来也一样。"""
    shape, pixel = (100, 70), (50e-9, 50e-9)
    true = dict(centre=(1.86e-6, 2.37e-6), angle=92.0, scale=(1.45, 1.6), width=2.2e-7, shear=0.02)
    rng = np.random.default_rng(1)
    t = lg.trench_template(shape, pixel, DESIGN, sub=8, blur=30e-9, **true)
    z = sign * 60e-9 * t + 1e-9 * rng.standard_normal(shape) + 3e-9 * np.linspace(-1, 1, 70)[None, :] + 1e-9 * rng.standard_normal((100, 1))
    f = lg.fit_trench(z, pixel, DESIGN, 90.0)
    assert np.abs(np.array(f["centre"]) - true["centre"]).max() < 0.1 * 50e-9
    assert np.abs(np.array(f["scale"]) / true["scale"] - 1).max() < 0.01
    assert abs(f["angle"] - 92.0) < 0.3 and abs(f["width"] - 2.2e-7) < 15e-9 and abs(f["shear"] - 0.02) < 0.01
    assert np.sign(f["amplitude"]) == sign and abs(abs(f["amplitude"]) - 60e-9) < 3e-9 and f["r2"] > 0.98


def test_align_recovers_shifts_and_scale(sim):
    """实验室条件的合成扫描：各幅图的位移到 0.1 个像素，比例到 2%；窗口太小时报出展宽段不够。
    转角只要求到 1.5°：窄桥沿慢轴时，一幅图之内的剪切与转角几乎分不开，公共的转角里混着各幅图剪切的中位数。"""
    topo = np.array([sim["arrays"][item["topography"]] for item in sim["setup"]["images"]])
    truth = sim["truth"]
    r = lg.align(topo, (50e-9, 50e-9), sim["setup"]["device"]["design"], 90.0)
    assert np.abs(np.array(r["shifts_px"]) - np.array(truth["shifts_px"])).max() < 0.1
    assert np.abs(np.array(r["scale"]) / truth["scale"] - 1).max() < 0.02 and abs(r["angle"] - 92.0) < 1.5
    assert abs(r["width"] - 3.0e-7) < 25e-9 and r["amplitude"] < 0 and all(f["good"] for f in r["frames"])
    assert np.all(np.array(r["scale_sigma_with_tolerance"]) >= 0.05 * np.array(r["scale"]))       # 不确定度里有加工的公差
    cover = np.array([lg.axis_coverage(topo.shape[1:], (50e-9, 50e-9), c, truth["angle"], (truth["scale"][0], truth["scale"][1] * (1 + e)))
                      for c, e in zip(truth["centre_m"], truth["stretch"])])
    taper_true = min(-cover[:, 0].max() - 0.65e-6, cover[:, 1].min() - 0.65e-6)     # 按真值算的展宽段（窄桥半长 0.65 μm）
    assert abs(min(r["taper_m"]) - taper_true) < 0.05e-6 and abs(taper_true - 0.5e-6) > 0.05e-6
    assert any("展宽段" in f for f in r["flags"]) == (taper_true < 0.5e-6) and r["kinds"]["taper"] == (taper_true < 0.5e-6)
    json.dumps(r)                                                                 # 结果能直接写成 JSON（import_daisy --align 要用）
    cut = lg.align(topo[:, 22:58], (50e-9, 50e-9), sim["setup"]["device"]["design"], 90.0)        # 沿桥只留 1.8 μm（名义）：展宽段几乎没有了
    assert any("展宽段" in f for f in cut["flags"])
    given = lg.align(topo, (50e-9, 50e-9), sim["setup"]["device"]["design"], 90.0, scale=truth["scale"])
    assert given["scale_given"] and given["scale"] == truth["scale"] and np.abs(np.array(given["shifts_px"]) - np.array(truth["shifts_px"])).max() < 0.1


def test_apply_gives_square_pixels_and_shifts(sim, tmp_path):
    labsim.write_folder(tmp_path / "a", sim)
    scan = ms.load_scan(tmp_path / "a")
    r = lg.align_scan(scan)
    new, shifts = lg.apply(scan, r)
    mean = np.sqrt(r["scale"][0] * r["scale"][1])
    assert new.topo is None and np.allclose(new.pixel, (50e-9 / mean,) * 2) and shifts.shape == (3, 2)
    assert np.allclose(new.device["centre"], np.array(r["centre_m"][0]) / mean) and new.device["angle"] == r["angle"]
    assert abs(new.meta["alignment"]["anisotropy"] - (r["scale"][0] / r["scale"][1] - 1)) < 1e-12
    ms.prepare(new, shifts=shifts)                                                # 现有的准备步骤接得上（位移由调用者给）
    assert new.meta["length_scale"] == [mean, mean]
    with pytest.raises(ValueError, match="认不出沟槽"):                            # 参照的那幅不好时不让往下用
        lg.apply(scan, {**r, "usable": False})


def test_dead_topography_channel_is_flagged(sim):
    """形貌通道没有数据（常数）的那一幅算"不清楚"；它要是参照的第 0 幅，就不让往下用。"""
    topo = np.array([sim["arrays"][item["topography"]] for item in sim["setup"]["images"]])
    dead_last = topo.copy()
    dead_last[2] = 0.0
    r = lg.align(dead_last, (50e-9, 50e-9), sim["setup"]["device"]["design"], 90.0)
    assert r["kinds"]["unclear"] == [2] and not r["frames"][2]["good"] and r["usable"] and not r["kinds"]["reference_unclear"]
    dead_first = topo.copy()
    dead_first[0] = 0.0
    r = lg.align(dead_first, (50e-9, 50e-9), sim["setup"]["device"]["design"], 90.0)
    assert 0 in r["kinds"]["unclear"] and r["kinds"]["reference_unclear"] and not r["usable"] and any("参照" in f for f in r["flags"])


def test_analysis_refuses_an_undetermined_length_scale(sim, tmp_path):
    """length_scale 写 auto 的文件夹不能直接分析；对齐以后可以。给了两个数时，像素和 device.centre 一并换成实际长度，align_scan 不再估比例。"""
    labsim.write_folder(tmp_path / "a", sim)
    setup = yaml.safe_load((tmp_path / "a" / "setup.yaml").read_text())
    setup["length_scale"] = "auto"
    (tmp_path / "a" / "setup.yaml").write_text(yaml.safe_dump(setup))
    scan = ms.load_scan(tmp_path / "a")
    with pytest.raises(ValueError, match="length_scale"):
        ms.prepare(scan)
    new, shifts = lg.apply(scan, lg.align_scan(scan))
    ms.prepare(new, shifts=shifts)
    truth = sim["truth"]
    setup["length_scale"] = [float(v) for v in truth["scale"]]
    setup["device"]["centre"] = [float(v) for v in truth["centre_m"][0]]          # 名义坐标，图上量到的
    (tmp_path / "a" / "setup.yaml").write_text(yaml.safe_dump(setup))
    scan = ms.load_scan(tmp_path / "a")
    assert np.allclose(scan.device["centre"], np.array(truth["centre_m"][0]) / truth["scale"]) and np.allclose(scan.pixel, 50e-9 / np.array(truth["scale"]))
    r = lg.align_scan(scan)                                                       # 这时像素已经是实际的：比例固定为 1，不再估
    assert r["scale_given"] and r["scale"] == [1.0, 1.0]
    shifts_nominal_px = np.array(r["shifts_px"])                                  # 位移以像素计，与名义、实际无关
    assert np.abs(shifts_nominal_px - np.array(truth["shifts_px"])).max() < 0.15


def test_alignment_puts_the_mask_on_the_film_end_to_end(tmp_path):
    """从文件夹到 measured.prepare 的整条链：位移的符号、行列的次序、比例都对的话，各幅图对齐以后薄膜的掩模正好盖在信号上。
    （无噪声的信号在薄膜里是 1；各幅图漂了十几个像素，符号或行列弄反会差出许多像素。）"""
    cfg = synth.SynthConfig()
    mask = cfg.geometry().mask
    sample = {"stack": np.broadcast_to(mask.astype(float), (len(cfg.temperatures), *mask.shape)).copy(), "tc": np.where(mask, 8.2, np.nan)}
    sim = labsim.lab_scan(sample, cfg, pixel=50e-9, window=(3e-6, 4e-6), scale=(1.5, 1.5), angle=93.0, frames=(2, 9, 16), seed=11, snr=1e12,
                          drift_size=0.6e-6, shear_size=0.0, stretch_size=0.0)
    assert np.abs(np.array(sim["truth"]["shifts_px"])[1:]).max() > 5                # 漂移确实有好几个像素
    labsim.write_folder(tmp_path / "a", sim)
    scan = ms.load_scan(tmp_path / "a")
    new, shifts = lg.apply(scan, lg.align_scan(scan))
    p = ms.prepare(new, shifts=shifts)
    for k in range(3):
        film = (p.stack[k] > 0.5) & p.valid[k]
        both = p.mask & p.valid[k]
        assert (film & both).sum() / max((film | both).sum(), 1) > 0.8           # 掩模与信号重合


# ---------------------------------------------------------------- 合成的扫描
def test_lab_scan_is_reproducible_and_consistent(sim):
    cfg = sim["cfg"]
    mask = cfg.geometry().mask
    sample = {"stack": np.broadcast_to(mask.astype(float), (len(cfg.temperatures), *mask.shape)).copy(), "tc": np.where(mask, 8.2, np.nan)}
    kw = dict(pixel=50e-9, window=(3e-6, 4e-6), scale=(1.42, 1.58), angle=92.0, frames=(2, 9, 16), seed=3, trench_width=3.0e-7, drift_size=0.6e-6,
              shear_size=100e-9, stretch_size=100e-9)
    again = labsim.lab_scan(sample, cfg, **kw)
    assert all(np.array_equal(again["arrays"][k], sim["arrays"][k]) for k in sim["arrays"])       # 同样的种子，同样的数据
    truth = sim["truth"]
    c = np.array(truth["centre_m"])
    assert np.allclose(truth["shifts_px"], np.c_[c[:, 1] - c[0, 1], c[:, 0] - c[0, 0]] / 50e-9)
    # 无噪声的信号：薄膜里是 1。窄桥中心那个像素在窄桥上（实际像素 35 × 32 nm，窄桥宽 200 nm），远离器件的角上是 0
    clean = labsim.lab_scan(sample, cfg, **{**kw, "snr": 1e12})
    j, i = int(c[0, 1] / 50e-9), int(c[0, 0] / 50e-9)
    img = clean["arrays"][clean["setup"]["images"][0]["file"]]
    assert img[j, i] > 0.9 and abs(img[2, 2]) < 1e-6
    assert labsim.design_of(cfg, 0.05)["bridge_length"] == pytest.approx(cfg.bridge_length / 1.05) and labsim.design_of(cfg, 0.05)["taper_slope"] == cfg.taper_slope

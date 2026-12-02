"""M13：实验室条件的合成扫描（SYNTHETIC），用来检验导入和 labgeom 的对齐。M14 再往里加信号链（锁相的滤波、相位、增益）。

与 measured.demo_scan 的区别（那个函数不动）：
  - 形貌是"一片膜上两条沟槽"，不是凸起的领结；另有样品上固定的起伏、平面的倾斜、逐行的高度跳变；
  - 名义像素与实际像素不同（scale = 名义长度 / 实际长度，两个方向各一个）；
  - 窄桥可以沿任何方向（实验室的数据里快轴垂直于窄桥：angle 约 90°）；
  - 各幅图之间的漂移可以到半个窗口，独立或者累积；一幅图之内另有线性的漂移（剪切和慢轴的伸缩）；
  - 取样的位置相对生成数据的细网格是任意的（无噪声的图用线性插值取样、子像素平均，然后才加噪声）。
窗口比合成样本的计算域大的地方，信号当作零（实际器件在那里是隔着沟槽的、不通电的膜）。

全部参数是 ASSUMED 的取值，只为造出"像那么回事"的数据；每一项的取值范围记在 docs/assumptions.md 第 11 节。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

from . import daisy
from . import labgeom as lg
from . import measured as ms

FRAMES = (1, 4, 7, 10, 13, 16, 19)                     # 默认取 20 个温度里的这 7 个（论文 Fig. 2(a) 是 7 幅）


def design_of(cfg, error=0.0):
    """分析时用的设计尺寸。error：器件的实际尺寸相对设计偏了多少（实际 = 设计 × (1 + error)）；合成样本的尺寸是"实际"的，
    所以交给分析的设计尺寸是它除以 (1 + error)。斜率不变。"""
    return {"bridge_length": cfg.bridge_length / (1 + error), "bridge_width": cfg.bridge_width / (1 + error), "taper_slope": cfg.taper_slope}


def _sample(field, U, V, h, origin, sub):
    """在器件坐标 (U, V)（子像素）上对细网格的 field 取样（线性插值，域外是 0），再按 sub × sub 平均成像素。"""
    out = map_coordinates(field, [(V + origin[1]) / h - 0.5, (U + origin[0]) / h - 0.5], order=1, mode="constant", cval=0.0)
    return out.reshape(out.shape[0] // sub, sub, out.shape[1] // sub, sub).mean(axis=(1, 3))


def lab_scan(sample, cfg, pixel=50e-9, window=(4e-6, 6e-6), scale=(1.5, 1.5), angle=90.0, frames=FRAMES, snr=30.0, seed=0,
             topography="trench", trench_width=2.5e-7, trench_depth=60e-9, tip_blur=20e-9, roughness=1.0e-9, tilt=3e-9, row_jump=1.0e-9, height_noise=0.5e-9,
             drift="independent", drift_size=1.0e-6, shear_size=300e-9, stretch_size=300e-9, offset_size=0.3e-6, design_error=0.0, corner=50e-9, sub=3):
    """把一个合成样本做成实验室条件的扫描。返回字典 {"setup", "arrays", "truth"}（没有写文件；写文件用 write_folder、write_daisy）。

    sample：synth.make_sample 的结果，或者 {"stack": (N_T, ny, nx), "tc": (ny, nx)}，在 cfg 的细网格上（窄桥沿 x）。
    pixel、window：名义的像素大小和窗口 (宽 x, 高 y)，m。scale：名义长度 / 实际长度 (sx, sy)。angle：窄桥的轴线相对 x 轴的角度（度）。
    topography："trench"（膜上的沟槽）、"film"（M8 那样凸起的领结，对照用）或 None（不给形貌）。
    drift："independent"（各幅图独立，每个方向在 ±drift_size 里均匀取）、"walk"（随机游走，每步的标准差是 drift_size / 2，
    限制在 ±半个窗口以内）或 None。第 0 幅的位置在窗口中心附近 ±offset_size。长度都是名义的。
    shear_size、stretch_size：一幅图之内沿 x 的漂移（实际长度）和慢轴方向的伸缩（名义长度），换算成整幅图上的位移，各自在 ± 这个数里均匀取。
    tilt：每幅图一个平面，两个方向各在半个窗口上到 ±tilt（角上到 ±2·tilt）。roughness：样品上固定的起伏的标准差（高斯滤波 σ = 2 个细格）。
    design_error：见 design_of。快轴沿 x（数组的行），与 Daisy 的文件一致。
    corner：沟槽形貌的轮廓拐角被抹圆多少（高斯的标准差，实际长度）。生成时的沟槽是"抹圆以后的轮廓外侧、距离不超过沟槽宽度的一圈"
    （用距离变换算），与 labgeom 拟合用的模板（尖角、沿法向量距离的公式）不是同一种写法。

    随机数分两路：几何（第 0 幅的位置、漂移、剪切、伸缩、倾斜）一路，噪声（信号和形貌的噪声、逐行跳变、样品的起伏）一路；
    几何那一路不管选了什么都按固定的顺序抽，所以同一个 seed 下换像素、窗口、漂移的大小时，各幅图漂到哪里是成比例的同一组数。
    """
    rg, rng = np.random.default_rng([int(seed), 1]), np.random.default_rng([int(seed), 2])
    g = cfg.geometry()
    h = cfg.h
    origin = (float(g.x.mean()), float(g.y.mean()))                    # 窄桥中心在细网格里的位置
    nx, ny = int(round(window[0] / pixel)), int(round(window[1] / pixel))
    size = np.array([nx * pixel, ny * pixel])
    design_true = design_of(cfg)
    stack = np.asarray(sample["stack"], float)
    sigma = float(np.abs(stack).max()) / snr
    # 样品上固定的起伏：实际坐标里的一张大图（相关长度约 50 nm），各幅图在它上面取样
    reach = float(np.hypot(*(size / np.array(scale)))) + 2e-6
    n_r = int(np.ceil(2 * reach / h))
    rough = gaussian_filter(rng.standard_normal((n_r, n_r)), 2.0)
    rough *= roughness / max(rough.std(), 1e-30)
    if drift not in ("independent", "walk", None):
        raise ValueError("drift 应当是 independent、walk 或 None")
    c0 = size / 2 + offset_size * rg.uniform(-1, 1, 2)
    centres, shears, stretches, arrays, images = [], [], [], {}, []
    walk = np.zeros(2)
    for n, k in enumerate(frames):
        u_drift, g_drift, u_shear, u_stretch, u_tilt = rg.uniform(-1, 1, 2), rg.standard_normal(2), rg.uniform(-1, 1), rg.uniform(-1, 1), rg.uniform(-1, 1, 2)
        if drift == "independent":
            d = drift_size * u_drift if n else np.zeros(2)
        elif drift == "walk":
            walk = np.clip(walk + (drift_size / 2 * g_drift if n else 0.0), -size / 2, size / 2)
            d = walk.copy()
        else:
            d = np.zeros(2)
        centre = c0 + d
        shear = float(shear_size * u_shear) / (size[1] / scale[1])                                   # 沿慢轴每走单位实际长度，x 漂多少（实际长度）
        stretch = float(stretch_size * u_stretch) / size[1]                                          # 慢轴方向的比例多出多少（名义长度上的位移 / 窗口高度）
        s_k = (scale[0], scale[1] * (1 + stretch))
        U, V = lg.sample_coordinates((ny, nx), (pixel, pixel), centre, angle, s_k, shear, sub)
        T = float(cfg.temperatures[k])
        signal = _sample(stack[k], U, V, h, origin, sub) + sigma * rng.standard_normal((ny, nx))
        name = f"signal_{n:02d}_{T:.2f}K.npy"
        arrays[name] = signal
        item = {"temperature": float(ms.raw_temperature(T)), "file": name}
        if topography:
            blur = tip_blur * float(np.sqrt(scale[0] * scale[1])) / pixel * sub                 # 针尖的抹开，换成子像素
            if topography == "trench":
                inside = (np.abs(V) < lg.outline_half_width(U, design_true)).astype(float)
                step = (pixel / (sub * s_k[1]), pixel / (sub * s_k[0]))                              # 子像素在实际长度上的间距（行, 列）
                rounded = gaussian_filter(inside, [corner / step[0], corner / step[1]], mode="nearest") > 0.5 if corner else inside > 0.5
                dist = distance_transform_edt(~rounded, sampling=step)                              # 到（抹圆以后的）轮廓的距离，轮廓内是 0
                z = -trench_depth * ((dist > 0) & (dist < trench_width)).astype(float)
            elif topography == "film":
                z = 50e-9 * (np.abs(V) < lg.outline_half_width(U, design_true)).astype(float)
            else:
                raise ValueError("topography 应当是 trench、film 或 None")
            z = gaussian_filter(z, blur, mode="nearest").reshape(ny, sub, nx, sub).mean(axis=(1, 3))
            z = z + map_coordinates(rough, [(V[sub // 2::sub, sub // 2::sub] + reach) / h, (U[sub // 2::sub, sub // 2::sub] + reach) / h], order=1, mode="nearest")
            xn, yn = np.meshgrid(np.linspace(-1, 1, nx), np.linspace(-1, 1, ny))
            z = z + tilt * (u_tilt[0] * xn + u_tilt[1] * yn) + row_jump * rng.standard_normal((ny, 1)) + height_noise * rng.standard_normal((ny, nx))
            arrays[f"topography_{n:02d}_{T:.2f}K.npy"] = z
            item["topography"] = f"topography_{n:02d}_{T:.2f}K.npy"
        images.append(item)
        centres.append(centre.tolist())
        shears.append(shear)
        stretches.append(stretch)
    centres = np.array(centres)
    setup = {"label": "SYNTHETIC", "source": "generated by boson.inverse.labsim.lab_scan from the WP1 forward model; not measured",
             "pixel": [float(pixel), float(pixel)], "fast_axis": "x", "unit": "nA", "temperature": {"calibrated": False}, "images": images,
             "device": {"design": {k: float(v) for k, v in design_of(cfg, design_error).items()}, "centre": "auto", "angle": float(round(angle / 90.0) * 90.0),
                        "topography": {"kind": topography, "trench_width": 2.5e-7} if topography else None},
             "tip_radius": float(cfg.tip_radius), "bias_current": float(cfg.bias_current),
             "notes": "SYNTHETIC lab-condition scan: nominal pixels differ from actual ones, trench topography, large drift, in-frame drift"}
    truth = {"centre_m": centres.tolist(), "shifts_px": (np.c_[centres[:, 1] - centres[0, 1], centres[:, 0] - centres[0, 0]] / pixel).tolist(),
             "scale": [float(scale[0]), float(scale[1])], "angle": float(angle), "trench_width": float(trench_width), "shear": shears, "stretch": stretches,
             "design_error": float(design_error), "frames": [int(k) for k in frames], "temperatures_K": [float(cfg.temperatures[k]) for k in frames],
             "sigma": sigma, "pixel": float(pixel), "window": [float(size[0]), float(size[1])], "origin_fine_m": list(origin), "h_fine": float(h),
             "sub": int(sub), "seed": int(seed), "drift": drift}
    return {"setup": setup, "arrays": arrays, "truth": truth}


def write_folder(folder, sim):
    """写成 measured.load_scan 能读的数据文件夹（setup.yaml 加 .npy）。真值不写进去。"""
    ms.save_scan(folder, sim["setup"], sim["arrays"])


def write_daisy(root, sim, signal="PC2X", topography="Z", first_number=500, sample_time=0.02):
    """写成实验室那样的文件夹：每幅图一个子文件夹（名字里是温度计的原始读数），里面是参数快照和各通道的 .asc。
    返回 [(子文件夹名, 扫描的名字)]。表头的格式照 Scan_414；内容全是合成的。"""
    root = Path(root)
    setup, truth = sim["setup"], sim["truth"]
    nx_ny = next(iter(sim["arrays"].values())).shape[::-1]
    pixel = truth["pixel"]
    out = []
    for n, item in enumerate(setup["images"]):
        sub = root / f"{n + 1:02d}_c{item['temperature']:.3f}K_{pixel * 1e9:.0f}nm_50uW"
        sub.mkdir(parents=True, exist_ok=True)
        stem = f"Scan_{first_number + n}"
        common = dict(x_length=truth["window"][0], y_length=truth["window"][1], x_offset=1.0e-5, y_offset=1.0e-5, scanspeed=pixel / sample_time * 1e9,
                      date=f"2000-01-01T00:{n:02d}:00")
        daisy.write_asc(sub / f"{stem}-{signal}-fwd.asc", sim["arrays"][item["file"]], signal, "fwd", z_unit="V", **common)
        if item.get("topography"):
            daisy.write_asc(sub / f"{stem}-{topography}-fwd.asc", sim["arrays"][item["topography"]], topography, "fwd", z_unit="m", **common)
        daisy.write_parameters(sub / f"{stem}-Parameters.txt", {
            "Date": common["date"], "Written to": f"C:\\synthetic\\run\\{sub.name}\\{stem}-Parameters.txt", "Daisy Version": "synthetic", "Use Sensor Position": "off",
            "Scan Lines": f"{nx_ny[1]}", "Scan Columns": f"{nx_ny[0]}", "Pixel Size": f"{pixel * 1e9:.6g} nm",
            "Scan Range X": f"{truth['window'][0] * 1e9:.6g} nm", "Scan Range Y": f"{truth['window'][1] * 1e9:.6g} nm",
            "Scan Offset X": "1e+04 nm", "Scan Offset Y": "1e+04 nm", "Scan Rotation": "0 deg", "Sample Time": f"{sample_time * 1e6:.6g} us",
            "Scan Speed": f"{pixel / sample_time * 1e9:.6g} nm/s", "Excitation Frequency": "49.5 kHz", "Piezo Temperature": "20 K"})
        out.append((sub.name, stem))
    return out

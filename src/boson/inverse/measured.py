"""M8：真实（或数字化的）多温度扫描图的读入、配准、建掩模和分析。

数据先整理成一个文件夹：setup.yaml 加每个温度一幅二维数组（格式见 reports/wp4_data_delivery.md 和 load_scan）。
分析用的是 M7 的自校准反卷积（噪声、热化长度、截止长度都从数据里定），这里只做把数据接进去要做的事：
  1. 读文件、换单位、温度校准、像素合并成正方形；
  2. 各幅图之间的漂移：用形貌通道做相位相关，按整数像素对齐（不插值，噪声保持不相关）；
  3. 在数据自己的网格上按器件的设计尺寸或轮廓建薄膜掩模，不把数据重采样到模型网格；
  4. 计算域：薄膜伸出扫描窗口之外的部分也要算进热扩散，窗口之外的像素权重为零；
  5. 诊断量：掩模放得对不对、热化长度对不对、残差里有没有结构。

坐标：数组的行号是 y、列号是 x，像素 (j, i) 的中心在 ((i + 0.5)·dx, (j + 0.5)·dy)。器件坐标 (u, v)：
u 沿电流方向（窄桥的轴线），v 横向，原点在窄桥中心；angle 是 u 轴从 +x 朝 +y 转过的角度。y 朝行号增大的方向（显示出来朝下），
所以正的角度在显示出来的图上是顺时针；angle = 0 时 +v 就是 +y。
"""
from __future__ import annotations

import warnings
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import yaml
from matplotlib.path import Path as Polygon
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter
from scipy.ndimage import shift as _spline_shift

from ..geometry import Geometry
from ..thermal import tip_kernel
from . import baselines as bl
from . import selfcal as sc

LABELS = ("measured", "digitized", "SYNTHETIC")
ALPHA, DELTA_T = 1.398, 5.224          # 温度校准的参数（论文 SI 4；简介第 4 节）
GSF_MAGIC = b"Gwyddion Simple Field 1.0\n"


# ---------------------------------------------------------------- 温度校准
def calibrate_temperature(t_raw, alpha=ALPHA, dT=DELTA_T):
    """温度计读数 → 样品温度：T = (T_raw^α + ΔT^α)^(1/α)（论文 SI 4，α = 1.398，ΔT = 5.224 K）。"""
    return (np.asarray(t_raw, float) ** alpha + dT**alpha) ** (1 / alpha)


def raw_temperature(t_sample, alpha=ALPHA, dT=DELTA_T):
    """calibrate_temperature 的逆（只对高于 ΔT 的样品温度有定义）。"""
    return (np.asarray(t_sample, float) ** alpha - dT**alpha) ** (1 / alpha)


# ---------------------------------------------------------------- 读写二维数组
def write_gsf(path, array, xreal=None, yreal=None, zunits=None):
    """写 Gwyddion Simple Field（.gsf）：文本头、补零到 4 字节的整数倍、小端 32 位浮点，逐行从上到下。"""
    a = np.asarray(array, "<f4")
    head = GSF_MAGIC.decode() + f"XRes = {a.shape[1]}\nYRes = {a.shape[0]}\n"
    for key, val in (("XReal", xreal), ("YReal", yreal), ("ZUnits", zunits)):
        if val is not None:
            head += f"{key} = {val}\n"
    raw = head.encode()
    Path(path).write_bytes(raw + b"\0" * (4 - len(raw) % 4) + a.tobytes())


def read_gsf(path):
    """读 .gsf。返回 (数组, 文件头的字典)。"""
    raw = Path(path).read_bytes()
    if not raw.startswith(GSF_MAGIC):
        raise ValueError(f"{path} 不是 Gwyddion Simple Field 文件（开头应当是 'Gwyddion Simple Field 1.0'）")
    end = raw.index(b"\0")
    head = dict(line.split("=", 1) for line in raw[len(GSF_MAGIC):end].decode().splitlines() if "=" in line)
    head = {k.strip(): v.strip() for k, v in head.items()}
    nx, ny = int(head["XRes"]), int(head["YRes"])
    data = np.frombuffer(raw, "<f4", count=nx * ny, offset=(end // 4 + 1) * 4)
    return data.reshape(ny, nx).astype(float), head


def read_array(path, variable=None):
    """读一幅二维数组：.npy、文本矩阵（.txt / .csv / .dat / .asc，空白或逗号分隔，# 开头的是注释）、.gsf、.mat。
    .asc 是实验室的扫描软件导出的帧快照（M13 加的；它就是带 # 表头的文本矩阵，表头的含义见 boson.inverse.daisy）。

    .mat 里有不止一个二维数组时要用 variable 指明变量名。不认识的扩展名报错：厂商的专有格式先用它自己的软件
    （或 Gwyddion）导出成上面的一种。
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到 {path}（setup.yaml 里写的文件名相对数据文件夹）")
    ext = path.suffix.lower()
    if ext == ".npy":
        a = np.load(path)
    elif ext in (".txt", ".csv", ".dat", ".asc"):
        a = _read_text_matrix(path)
    elif ext == ".gsf":
        a = read_gsf(path)[0]
    elif ext == ".mat":
        items = {k: v for k, v in loadmat(path).items() if not k.startswith("__") and np.ndim(v) == 2 and np.issubdtype(np.asarray(v).dtype, np.number)}
        if variable is None and len(items) != 1:
            raise ValueError(f"{path} 里有 {len(items)} 个二维数组（{sorted(items)}），请在 setup.yaml 的这一项里写 variable: 变量名")
        if variable and variable not in items:
            raise ValueError(f"{path} 里没有名叫 {variable!r} 的二维数组（有的是 {sorted(items)}）")
        a = items[variable] if variable else next(iter(items.values()))
    else:
        raise ValueError(f"不认识 {path.name} 的格式：支持 .npy、.txt/.csv/.dat/.asc、.gsf、.mat")
    a = np.asarray(a)
    if a.ndim != 2:
        raise ValueError(f"{path.name} 不是二维数组（形状 {a.shape}）")
    return a


# ---------------------------------------------------------------- 文件夹格式
@dataclass
class Scan:
    """一组多温度扫描图。stack、valid、topo 都是 (N_T, ny, nx)，温度升序。"""

    label: str                     # measured | digitized | SYNTHETIC
    source: str
    pixel: tuple                   # (dx, dy)，m
    fast_axis: str | None          # "x"、"y"；数字化的图不知道快轴时是 None
    unit: str
    temps: np.ndarray              # 样品温度 (K)，已校准
    stack: np.ndarray              # 信号（已乘 scale）
    valid: np.ndarray              # 布尔：这个像素有没有数据
    topo: np.ndarray | None        # 形貌通道（没有就是 None）
    retrace: np.ndarray | None     # 回程的信号（没有就是 None）
    device: dict                   # 器件的描述：design 或 outline，centre，angle
    meta: dict = field(default_factory=dict)
    folder: Path | None = None


def _need(d, key, where, hint):
    if key not in d or d[key] is None:
        raise ValueError(f"setup.yaml 的{where}缺少 {key}：{hint}")
    return d[key]


def load_scan(folder) -> Scan:
    """读一个数据文件夹。缺了分析必需的元数据就报错，并说明该怎么写。

    setup.yaml（长度用 m，温度用 K）：
      label: measured | digitized | SYNTHETIC      数据的来历，会写进所有输出
      source: 文字说明                              数字化的数据必须写明图号
      pixel: [dx, dy]  或  size: [宽, 高]           像素大小，或整幅图的尺寸
      fast_axis: x | y                             扫描的快轴（x = 沿数组的一行）。只有 digitized 可以写 null
      unit: nA                                     乘上 scale 以后的单位
      scale: 1.0                                   可选，存的数乘它得到 unit（比如前放增益的倒数）
      length_scale: [sx, sy] | auto                可选（M13）：名义长度 / 实际长度（开环的扫描器）。给两个数时像素换成实际的大小
                                                   （pixel 除以它），device.centre 写的若是数，也当作名义坐标一并换算；
                                                   写 auto 表示还不知道：要先用 labgeom 从形貌估（align_scan、apply），直接分析会报错
      temperature: {calibrated: true | false}      false 时按论文 SI 4 的公式换成样品温度
      images:                                      每个温度一项
        - {temperature: 7.80, file: a.npy, topography: t.npy, retrace: r.npy, valid: v.npy, variable: 名字}
      device:
        design: {bridge_length, bridge_width, taper_slope, taper_length}   领结形；taper_length 可以不写（展宽段一直伸出窗口）
        outline: outline.csv                       或者给轮廓多边形（器件坐标 u, v，单位 m）；这时可另写 bridge_length
        centre: [x, y] | auto                      窄桥中心在温度最低的那幅图里的位置；auto 或不写：由形貌通道定
        angle: 0.0                                 窄桥轴线相对 x 轴的角度（度，必填；约定见模块开头）
      tip_radius、bias_current、harmonic、time_constant、notes …  可选，原样记下来
    """
    folder = Path(folder)
    path = folder / "setup.yaml"
    if not path.exists():
        raise FileNotFoundError(f"{folder} 里没有 setup.yaml（格式见 reports/wp4_data_delivery.md）")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    label = _need(cfg, "label", "顶层", "写 measured、digitized 或 SYNTHETIC")
    if label not in LABELS:
        raise ValueError(f"label 是 {label!r}，应当是 {LABELS} 之一")
    if label == "digitized":
        _need(cfg, "source", "顶层", "数字化的数据要写明论文和图号")
    images = _need(cfg, "images", "顶层", "每个温度一项：{temperature: …, file: …}")
    if len(images) < 2:
        raise ValueError("images 至少要有两个温度")
    if "fast_axis" not in cfg:
        raise ValueError("setup.yaml 的顶层缺少 fast_axis：写 x（快轴沿数组的一行）或 y；逐行偏移的处理依赖它")
    fast = cfg["fast_axis"]
    if fast not in ("x", "y") and not (fast is None and label == "digitized"):
        raise ValueError(f"fast_axis 是 {fast!r}，应当是 x 或 y（只有 digitized 的数据可以写 null）")
    _need(cfg, "unit", "顶层", "信号的单位，比如 nA 或 V")
    calibrated = _need(_need(cfg, "temperature", "顶层", "写 {calibrated: true} 或 {calibrated: false}"), "calibrated", " temperature 里",
                       "true：列出的是样品温度；false：是温度计读数，会按论文 SI 4 的公式换算")
    if not isinstance(calibrated, bool):
        raise ValueError(f"temperature.calibrated 是 {calibrated!r}，应当写 true 或 false")
    device = dict(_need(cfg, "device", "顶层", "器件的 design 或 outline，以及 centre、angle"))
    if ("design" in device) == ("outline" in device):
        raise ValueError("device 里要有 design（领结形的尺寸）或 outline（轮廓多边形的文件）其中一个，不能都有或都没有")
    try:
        device["angle"] = float(_need(device, "angle", " device 里", "窄桥的轴线相对图的 x 轴转过的角度，单位是度（行号朝下：正的角度在显示出来的图上是顺时针）"))
    except TypeError:
        raise ValueError("device.angle 应当是一个数（度）") from None
    if abs(device["angle"]) > 360:
        raise ValueError(f"device.angle = {device['angle']}：单位是度，应在 ±360 以内")
    centre = device.get("centre")
    if centre not in (None, "auto"):
        try:
            cx, cy = (float(v) for v in centre)
        except (TypeError, ValueError):
            raise ValueError("device.centre 应当写 auto，或者两个数 [x, y]（m，原点在图的左上角）") from None
        device["centre"] = [cx, cy]
    if "design" in device:
        design = dict(device["design"])
        for key in ("bridge_length", "bridge_width", "taper_slope"):
            _need(design, key, " device.design 里", "领结形的尺寸，单位 m（taper_slope 无量纲）")
        for key in ("bridge_length", "bridge_width", "taper_slope", "taper_length"):
            if design.get(key) is not None:
                try:
                    design[key] = float(design[key])
                except (TypeError, ValueError):
                    raise ValueError(f"device.design.{key} = {design[key]!r} 不是数（YAML 里科学计数法要写成 2.0e-7，不能写 2e-7）") from None
        for key in ("bridge_length", "bridge_width", "taper_length"):
            if design.get(key) is not None and not 1e-9 < design[key] < 1e-3:
                raise ValueError(f"device.design.{key} = {design[key]:g} 不像是器件的尺寸：长度的单位是 m（0.2 μm 写 2.0e-7）")
        if not 0 <= design["taper_slope"] < 20:
            raise ValueError(f"device.design.taper_slope = {design['taper_slope']:g}：它是无量纲的（宽度每沿桥方向走 1 增加多少），应在 0 到 20 之间")
        device["design"] = design
    else:
        device["outline_vertices"] = _read_text_matrix(folder / device["outline"])
        if device["outline_vertices"].shape[1] != 2 or len(device["outline_vertices"]) < 3:
            raise ValueError(f"{device['outline']} 应当是两列（u, v，单位 m）、至少三个顶点的多边形")
        if np.abs(device["outline_vertices"]).max() > 1e-2:
            raise ValueError(f"{device['outline']} 里的坐标到了 {np.abs(device['outline_vertices']).max():g}：单位是 m（1 μm 写 1.0e-6）")
        if device.get("bridge_length") is not None:
            device["bridge_length"] = float(device["bridge_length"])
    scale = float(cfg.get("scale", 1.0))
    frames = []
    for k, item in enumerate(images):
        t = float(_need(item, "temperature", f" images 第 {k + 1} 项", "这幅图的温度 (K)"))
        if not (np.isfinite(t) and t > 0):
            raise ValueError(f"images 第 {k + 1} 项的温度是 {t}：应当是正数 (K)")
        a = read_array(folder / _need(item, "file", f" images 第 {k + 1} 项", "这幅图的文件名"), item.get("variable"))
        if np.iscomplexobj(a):
            raise ValueError(f"{item['file']} 是复数数组：请存成实数（比如锁相的 X 分量，或幅度）")
        a = a.astype(float) * scale
        v = np.isfinite(a)
        if item.get("valid"):
            extra = read_array(folder / item["valid"], item.get("valid_variable"))
            if extra.shape != a.shape:
                raise ValueError(f"{item['valid']} 的形状 {extra.shape} 与 {item['file']} 的 {a.shape} 不同")
            v &= extra.astype(bool)
        topo = read_array(folder / item["topography"], item.get("topography_variable")).astype(float) if item.get("topography") else None
        back = read_array(folder / item["retrace"], item.get("retrace_variable", item.get("variable"))).astype(float) * scale if item.get("retrace") else None
        frames.append((t, a, v, topo, back))
    for name, col in (("topography", 3), ("retrace", 4)):
        have = [f[col] is not None for f in frames]
        if any(have) and not all(have):
            raise ValueError(f"只有一部分图给了 {name}：要么每幅图都给，要么都不给")
    shapes = {f[1].shape for f in frames} | {f[3].shape for f in frames if f[3] is not None} | {f[4].shape for f in frames if f[4] is not None}
    if len(shapes) != 1:
        raise ValueError(f"各幅图的形状不一致：{sorted(shapes)}")
    ny, nx = shapes.pop()
    if "pixel" in cfg:
        try:
            pixel = tuple(float(v) for v in cfg["pixel"])
        except (TypeError, ValueError):
            pixel = ()
        if len(pixel) != 2:
            raise ValueError("pixel 应当是两个数 [dx, dy]（m）")
    elif "size" in cfg:
        pixel = (float(cfg["size"][0]) / nx, float(cfg["size"][1]) / ny)
    else:
        raise ValueError("setup.yaml 的顶层缺少 pixel 或 size：写 pixel: [dx, dy]（每个像素的大小）或 size: [宽, 高]（整幅图的尺寸），单位 m")
    if not all(1e-10 < p < 1e-4 for p in pixel):
        raise ValueError(f"像素大小 {pixel} m 不像是扫描图的尺度（应在 0.1 nm 到 100 μm 之间）：长度的单位是 m")
    extra = {}
    if cfg.get("length_scale") is not None:                            # M13：名义长度 / 实际长度
        ls = cfg["length_scale"]
        if ls != "auto":
            try:
                ls = [float(v) for v in ls]
            except (TypeError, ValueError):
                ls = []
            if len(ls) != 2 or not all(0.2 < v < 5.0 for v in ls):
                raise ValueError("length_scale 应当写 auto，或者两个数 [sx, sy]（名义长度 / 实际长度，一般在 1 上下）")
            extra["nominal_pixel"] = list(pixel)
            pixel = (pixel[0] / ls[0], pixel[1] / ls[1])
            if isinstance(device.get("centre"), list):                 # 图上量到的位置是名义坐标
                device["centre"] = [device["centre"][0] / ls[0], device["centre"][1] / ls[1]]
        extra["length_scale"] = ls
    temps = np.array([f[0] for f in frames])
    if not calibrated:
        temps = calibrate_temperature(temps)
    (temps, signal), valid, topo, back = _merge_equal_temperatures(temps, frames)
    if len(temps) < 2:
        raise ValueError("至少要有两个不同的温度")
    known = {"label", "source", "pixel", "size", "fast_axis", "unit", "scale", "temperature", "images", "device", "length_scale"}
    return Scan(label, str(cfg.get("source", "")), pixel, fast, str(cfg["unit"]), temps, signal, valid, topo, back,
                device, {**{k: v for k, v in cfg.items() if k not in known}, **extra}, folder)


def _read_text_matrix(path):
    """文本矩阵：空白或逗号分隔；# 开头的行是注释，开头不是数字的行（列名）跳过。"""
    rows = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            rows.append([float(x) for x in line.replace(",", " ").split()])
        except ValueError:
            if rows:
                raise ValueError(f"{Path(path).name} 里有读不成数字的一行：{line[:60]!r}") from None
    if not rows or len({len(r) for r in rows}) != 1:
        raise ValueError(f"{Path(path).name} 不是规整的数字矩阵")
    return np.array(rows)


def _merge_equal_temperatures(temps, frames):
    """同一个温度有几幅图时取平均（找峰要求温度严格递增）。返回 ((温度, 信号), valid, topo, retrace)。"""
    keys = np.round(np.asarray(temps, float), 6)                       # 相差不到 1 μK 的算同一个温度
    uniq, sig, val, topo, back = [], [], [], [], []
    for t in np.unique(keys):
        uniq.append(float(np.mean(np.asarray(temps, float)[keys == t])))
        group = [f for key, f in zip(keys, frames) if key == t]
        v = np.all([g[2] for g in group], axis=0)
        sig.append(np.where(v, np.mean([np.where(g[2], g[1], 0.0) for g in group], axis=0), np.nan))
        val.append(v)
        topo.append(None if any(g[3] is None for g in group) else np.mean([g[3] for g in group], axis=0))
        back.append(None if any(g[4] is None for g in group) else np.mean([g[4] for g in group], axis=0))
    opt = lambda items: None if any(a is None for a in items) else np.array(items)
    return (np.array(uniq), np.array(sig)), np.array(val), opt(topo), opt(back)


def save_scan(folder, setup, arrays):
    """写一个数据文件夹：setup 是 setup.yaml 的内容，arrays 是 {文件名: 数组}（按扩展名选格式）。"""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, a in arrays.items():
        ext = Path(name).suffix.lower()
        if ext == ".npy":
            np.save(folder / name, a)
        elif ext == ".gsf":
            write_gsf(folder / name, a)
        elif ext in (".txt", ".csv", ".dat"):
            np.savetxt(folder / name, a, delimiter="," if ext == ".csv" else " ")
        else:
            raise ValueError(f"save_scan 不写 {ext} 格式")
    (folder / "setup.yaml").write_text(yaml.safe_dump(setup, allow_unicode=True, sort_keys=False), encoding="utf-8")


# ---------------------------------------------------------------- 配准
def _prepare(img):
    """配准前的处理：没有数据的像素填成中位数，减去平均，乘 Hann 窗（图不是周期的）。"""
    a = np.asarray(img, float)
    a = np.where(np.isfinite(a), a, np.nanmedian(a))
    a = a - a.mean()
    return a * np.hanning(a.shape[0] + 2)[1:-1, None] * np.hanning(a.shape[1] + 2)[None, 1:-1]


def register(ref, img, upsample=20, search=None, regularise=30.0, refine=True):
    """配准。返回 (dy, dx)：img 里的图样相对 ref 移动了多少个像素（亚像素）。

    两步：先用相位相关找到位移（下面一段）；refine 为真时再用 refine_shift 做最小二乘细化。相位相关要乘窗函数，
    图边缘的特征（比如展宽段的斜边）被压低，沿窄桥方向的位移定不准；细化那一步不加窗，把它补回来。

    互功率谱 F 归一化以后做逆变换，峰的位置就是位移；先在整数格点上找峰，再在峰附近 ±1.5 个像素内按 1/upsample
    的步长把逆变换直接算出来（不必把整幅图放大），最后用三点抛物线细化。search：只在 ±search 个像素内找峰。
    归一化用 F/(|F| + ε)，ε = regularise × |F| 的中位数：纯的相位相关（ε = 0）把只有噪声的高频分量也放大到与信号一样，
    有噪声时误差大；不归一化（ε → ∞）又被图边缘的缓变内容拖向零位移。ε 取中位数的 30 倍时两头都兼顾
    （演示数据的形貌上方均根误差 0.05 个像素以内）。
    """
    a, b = _prepare(ref), _prepare(img)
    F = np.fft.fft2(b) * np.conj(np.fft.fft2(a))
    F = F / (np.abs(F) + max(regularise * np.median(np.abs(F)), 1e-12 * np.abs(F).max()))
    c = np.fft.ifft2(F).real
    ny, nx = c.shape
    sy, sx = np.fft.fftfreq(ny, 1 / ny), np.fft.fftfreq(nx, 1 / nx)          # 每个格点对应的位移（含负的）
    if search is not None:
        c = np.where((np.abs(sy)[:, None] <= search) & (np.abs(sx)[None, :] <= search), c, -np.inf)
    j, i = np.unravel_index(np.argmax(c), c.shape)
    y0, x0 = sy[j], sx[i]
    fine = np.arange(-1.5, 1.5 + 0.5 / upsample, 1 / upsample)
    Ey = np.exp(2j * np.pi * (y0 + fine)[:, None] * np.fft.fftfreq(ny)[None, :])
    Ex = np.exp(2j * np.pi * np.fft.fftfreq(nx)[:, None] * (x0 + fine)[None, :])
    cf = (Ey @ F @ Ex).real
    jj, ii = np.unravel_index(np.argmax(cf), cf.shape)

    def vertex(v, k):
        if 0 < k < len(v) - 1 and v[k - 1] - 2 * v[k] + v[k + 1] < 0:
            return 0.5 * (v[k - 1] - v[k + 1]) / (v[k - 1] - 2 * v[k] + v[k + 1])
        return 0.0

    est = (float(y0 + fine[jj] + vertex(cf[:, ii], jj) / upsample), float(x0 + fine[ii] + vertex(cf[jj, :], ii) / upsample))
    return refine_shift(ref, img, est) if refine else est


def refine_shift(ref, img, start, smooth=1.0, iterations=8):
    """把位移的估计用最小二乘细化（Lucas–Kanade）：把 img 按当前的估计移回去，与 ref 的差对 ref 的梯度做回归。

    两幅图先各做 smooth 个像素的高斯平滑。移回去要插值（三次样条），但这只用来估位移，数据本身不动。
    每一步最多改 0.5 个像素，总共不离开 start 超过 1.5 个像素；方程病态（图里没有足够的边缘）时原样返回 start。
    """
    fill = lambda a: np.where(np.isfinite(a), a, np.nanmedian(a))
    r, m = gaussian_filter(fill(np.asarray(ref, float)), smooth), gaussian_filter(fill(np.asarray(img, float)), smooth)
    gy, gx = np.gradient(r)
    start = np.asarray(start, float)
    s = start.copy()
    for _ in range(iterations):
        b = int(np.ceil(np.abs(s).max())) + 2
        if min(r.shape) <= 2 * b + 4:
            return float(start[0]), float(start[1])
        inner = (slice(b, -b), slice(b, -b))
        d, Gy, Gx = (_spline_shift(m, -s, order=3, mode="nearest") - r)[inner], gy[inner], gx[inner]
        A = np.array([[np.sum(Gy * Gy), np.sum(Gy * Gx)], [np.sum(Gx * Gy), np.sum(Gx * Gx)]])
        if not np.all(np.isfinite(A)) or np.linalg.cond(A) > 1e8:
            return float(start[0]), float(start[1])
        delta = np.clip(-np.linalg.solve(A, [np.sum(Gy * d), np.sum(Gx * d)]), -0.5, 0.5)
        s = np.clip(s + delta, start - 1.5, start + 1.5)
        if np.abs(delta).max() < 1e-3:
            break
    return float(s[0]), float(s[1])


def integer_alignment(shifts):
    """把各幅图的位移分成整数部分（用平移数组来对齐，不插值）和剩下的亚像素部分。

    shifts 是 (N, 2)，第 0 幅是参考图。整数部分 n_k = round(s_k − c) − round(s_0 − c)，c 在 (−0.5, 0.5) 里选，
    使剩下的部分 s_k − n_k 最集中；一样集中时取 |c| 最小的（位移本来就接近整数时不多挪）。参考图不动（n_0 = 0）。
    返回 (n, residual, mean)：residual = s − n − mean 是对齐之后各幅图相对平均位置的偏差，mean 是对齐后的图
    相对参考图的平均位移；s − n = residual + mean 是对齐以后第 k 幅图里的图样相对参考图的位移。
    """
    s = np.atleast_2d(np.asarray(shifts, float))
    n = np.zeros(s.shape, int)
    for axis in range(2):
        best = None
        for c in sorted(np.linspace(-0.45, 0.45, 19), key=abs):
            cand = np.round(s[:, axis] - c).astype(int)
            cand = cand - cand[0]
            spread = np.std(s[:, axis] - cand)
            if best is None or spread < best[0] - 1e-9:
                best = (spread, cand)
        n[:, axis] = best[1]
    rest = s - n
    return n, rest - rest.mean(axis=0), rest.mean(axis=0)


def shift_frame(a, n, fill):
    """把数组平移整数个像素（n = (行, 列)；内容往行号、列号减小的方向移 n），移进来的边缘填 fill。"""
    out = np.full(a.shape, fill, dtype=a.dtype)
    ny, nx = a.shape
    dy, dx = int(n[0]), int(n[1])
    src = a[max(dy, 0):ny + min(dy, 0), max(dx, 0):nx + min(dx, 0)]
    out[max(-dy, 0):max(-dy, 0) + src.shape[0], max(-dx, 0):max(-dx, 0) + src.shape[1]] = src
    return out


# ---------------------------------------------------------------- 掩模和计算域
def device_coordinates(shape, pixel, centre, angle):
    """每个像素中心的器件坐标 (U, V)，m。centre 是窄桥中心在图里的位置，angle 是度。"""
    ny, nx = shape
    X, Y = np.meshgrid((np.arange(nx) + 0.5) * pixel[0] - centre[0], (np.arange(ny) + 0.5) * pixel[1] - centre[1])
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    return X * c + Y * s, -X * s + Y * c


def film_mask(shape, pixel, device, centre, angle=0.0):
    """在数据自己的网格上建薄膜掩模：像素中心落在轮廓里的算薄膜。

    device 里有 design（领结形：窄桥加两侧线性展宽，写法与 geometry.bowtie_geometry 相同）或 outline_vertices（多边形）。
    """
    U, V = device_coordinates(shape, pixel, centre, angle)
    if "design" in device:
        d = device["design"]
        half = d["bridge_width"] / 2 + d["taper_slope"] / 2 * np.clip(np.abs(U) - d["bridge_length"] / 2, 0, None)
        mask = np.abs(V) < half
        if d.get("taper_length") is not None:
            mask &= np.abs(U) < d["bridge_length"] / 2 + d["taper_length"]
        return mask
    return Polygon(np.asarray(device["outline_vertices"], float)).contains_points(np.c_[U.ravel(), V.ravel()]).reshape(shape)


def bridge_length_of(device):
    """窄桥的长度（没有就返回 None：轮廓多边形的器件要另写 bridge_length）。"""
    return float(device["design"]["bridge_length"]) if "design" in device else (float(device["bridge_length"]) if device.get("bridge_length") else None)


def scan_geometry(shape, h, device, centre, angle, pad, halo=0):
    """计算域：薄膜在扫描窗口里的部分，加上伸出窗口之外 pad 以内的部分。

    热量会沿薄膜流出扫描窗口，只算窗口里的薄膜等于在窗口边上放了一堵绝热的墙。计算域取薄膜的外接矩形，
    上下再各留 halo 行空的格点（针尖在薄膜之外、够得着薄膜的位置；取样的模型要用）。左右不留：最左、最右两列
    有薄膜，电流的先验按这两列接电极。返回 (Geometry, (oy, ox))：窗口的像素 (j, i) 在计算域里是 (j + oy, i + ox)；
    oy、ox 可以是负的（窗口比薄膜的外接矩形大）。
    """
    ny, nx = shape
    P = int(np.ceil(pad / h)) + halo
    big = film_mask((ny + 2 * P, nx + 2 * P), (h, h), device, (centre[0] + P * h, centre[1] + P * h), angle)
    if not big[P:P + ny, P:P + nx].any():
        raise ValueError("按给定的器件位置和角度，扫描窗口里没有薄膜：检查 device.centre（单位 m，原点在图的左上角）和 angle")
    rows, cols = np.nonzero(big.any(axis=1))[0], np.nonzero(big.any(axis=0))[0]
    r0, r1 = max(int(rows[0]) - halo, 0), min(int(rows[-1]) + halo, big.shape[0] - 1)
    mask = big[r0:r1 + 1, cols[0]:cols[-1] + 1]
    return Geometry(h, mask, np.zeros(mask.shape)), (P - r0, P - int(cols[0]))


def embed(a, shape, offset, fill):
    """把窗口网格上的数组（最后两维）放进计算域的网格，窗口之外填 fill。"""
    a = np.asarray(a)
    out = np.full(a.shape[:-2] + tuple(shape), fill, dtype=np.result_type(a.dtype, type(fill)))
    (j0, j1, J0), (i0, i1, I0) = _overlap(a.shape[-2], shape[0], offset[0]), _overlap(a.shape[-1], shape[1], offset[1])
    out[..., J0:J0 + j1 - j0, I0:I0 + i1 - i0] = a[..., j0:j1, i0:i1]
    return out


def extract(a, shape, offset, fill):
    """embed 的逆：从计算域的网格取回窗口网格，计算域之外填 fill。"""
    a = np.asarray(a)
    out = np.full(a.shape[:-2] + tuple(shape), fill, dtype=np.result_type(a.dtype, type(fill)))
    (j0, j1, J0), (i0, i1, I0) = _overlap(shape[0], a.shape[-2], offset[0]), _overlap(shape[1], a.shape[-1], offset[1])
    out[..., j0:j1, i0:i1] = a[..., J0:J0 + j1 - j0, I0:I0 + i1 - i0]
    return out


def _overlap(n_window, n_domain, offset):
    """窗口的 [j0, j1) 对应计算域的 [J0, …)。"""
    j0, j1 = max(0, -offset), min(n_window, n_domain - offset)
    return j0, max(j1, j0), j0 + offset


def bin_pixels(a, valid, by, bx):
    """整数合并像素：每 by × bx 个像素取平均（多出来的边缘丢掉）。合并后的像素只有全部子像素都有数据才算有数据。"""
    ny, nx = a.shape[-2] // by * by, a.shape[-1] // bx * bx
    cut = lambda v: v[..., :ny, :nx].reshape(*v.shape[:-2], ny // by, by, nx // bx, bx)
    ok = cut(valid).all(axis=(-3, -1))
    return np.where(ok, cut(np.where(valid, a, 0.0)).mean(axis=(-3, -1)), np.nan), ok


def locate_device(topo, shape, pixel, device, angle, guess=None):
    """由形貌通道定窄桥中心的位置：把按设计算的"薄膜盖住的比例"与形貌图做配准（薄膜比衬底高）。返回 (x, y)，m。

    形貌先减去中位数、按它的 5%–95% 范围归一，再限制在 0–1 之间，使它与模板可比。没有形貌数据的像素不填数：
    两幅图一起裁到都有数据的矩形（对齐以后只有边上的几行几列没有数据）。迭代三次，每次用上一次的结果重新建模板。
    """
    t = np.asarray(topo, float)
    ok = np.isfinite(t)
    rows, cols = np.nonzero(ok.all(axis=1))[0], np.nonzero(ok.all(axis=0))[0]
    if len(rows) < 8 or len(cols) < 8:                                  # 有整行整列之外的缺口：退到只去掉全空的行列，缺口填中位数
        rows, cols = np.nonzero(ok.any(axis=1))[0], np.nonzero(ok.any(axis=0))[0]
    box = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
    lo, hi = np.percentile(t[ok], [5, 95])
    t = np.clip((np.where(ok, t, np.nanmedian(t)) - lo) / max(hi - lo, 1e-30), 0, 1)[box]
    centre = np.array(guess if guess is not None else (shape[1] * pixel[0] / 2, shape[0] * pixel[1] / 2), float)
    for _ in range(3):
        dy, dx = register(film_coverage(shape, pixel, device, centre, angle)[box], t)
        centre = centre + np.array([dx * pixel[0], dy * pixel[1]])
    return float(centre[0]), float(centre[1])


def film_coverage(shape, pixel, device, centre, angle=0.0, sub=8):
    """每个像素被薄膜盖住的比例（0–1）：把像素分成 sub × sub 份分别判断。用来与形貌图比较，
    它随器件位置连续变化，不像按像素中心判断的掩模那样一格一格地跳。"""
    fine = film_mask((shape[0] * sub, shape[1] * sub), (pixel[0] / sub, pixel[1] / sub), device, centre, angle)
    return fine.reshape(shape[0], sub, shape[1], sub).mean(axis=(1, 3))


# ---------------------------------------------------------------- 准备：合并、对齐、建掩模
@dataclass
class Prepared:
    """analyze 要用的全部东西，都在"窄桥沿 x"的取向下（必要时整体转置过）。"""

    h: float
    temps: np.ndarray
    stack: np.ndarray              # (N, ny, nx)，对齐以后；没有数据的像素是 0
    valid: np.ndarray              # (N, ny, nx)
    common: np.ndarray             # (ny, nx)：每一幅图都有数据的像素
    mask: np.ndarray               # (ny, nx)：数据网格上的薄膜（放在各幅图的平均位置上；估噪声用）
    fast_axis: int | None          # 1：快轴沿 x；0：沿 y；None：不知道
    reference: tuple               # 窄桥中心在参考图（温度最低的那幅）里的位置，m
    rest: np.ndarray               # (N, 2)：对齐以后第 k 幅图里的图样相对参考图的位移（数据像素，行、列）
    angle: float                   # 度（转置以后的）
    transposed: bool
    device: dict                   # 转置以后的器件描述
    registration: dict
    notes: list


def prepare(scan: Scan, binning=None, shifts=None) -> Prepared:
    """读进来的数据 → 可以分析的形式。步骤见模块开头的说明。binning = (by, bx)；不给时只在像素不是正方形、
    而且长宽比是整数的时候自动合并成正方形。

    shifts：(N, 2)，各幅图里的图样相对 device.centre 所指位置的位移（合并以后的数据像素，行、列）。只在没有形貌通道时用：
    位移是用别的办法定的（比如信号的边缘，scripts/run_m9.py）。整数部分照样用平移数组去掉，亚像素部分交给模型。

    器件的位置：setup.yaml 里给的 device.centre 指的是参考图（温度最低的那幅）里窄桥中心的位置；写 auto 或不写时，
    在对齐以后各幅图平均的形貌上定位，再减去各幅图位移的平均，换算到参考图上。
    """
    if scan.meta.get("length_scale") == "auto":                       # M13：比例还没有定，不能按名义长度分析
        raise ValueError("setup.yaml 里 length_scale 写的是 auto：长度的比例还没有定。请先用 boson.inverse.labgeom 的 align_scan 和 apply 从形貌估，"
                         "或者写上课题组给的校准系数 [sx, sy]")
    notes = []
    stack, valid, topo = scan.stack, scan.valid, scan.topo
    if scan.retrace is not None:                                      # 有回程：去程和回程取平均
        both = valid & np.isfinite(scan.retrace)
        stack, valid = np.where(both, 0.5 * (np.where(both, stack, 0.0) + np.where(both, scan.retrace, 0.0)), np.nan), both
        notes.append("去程和回程的信号取了平均")
    dx, dy = scan.pixel
    if binning is None:
        ratio = max(dx, dy) / min(dx, dy)
        if abs(ratio - round(ratio)) > 1e-3:
            raise ValueError(f"像素不是正方形（dx = {dx:.4g} m，dy = {dy:.4g} m），长宽比也不是整数，没法靠合并像素变成正方形。"
                             "模型的网格是正方形的；这里不做插值（会让噪声相关）。请换一组像素是正方形的数据，或按整数比重新采集")
        r = int(round(ratio))
        binning = (r, 1) if dy < dx else (1, r)
    by, bx = binning
    if (by, bx) != (1, 1):
        stack, valid2 = bin_pixels(stack, valid, by, bx)
        topo = None if topo is None else bin_pixels(topo, np.isfinite(topo), by, bx)[0]      # 形貌按它自己有没有数据来合并
        valid, dx, dy = valid2, dx * bx, dy * by
        notes.append(f"像素按 {by} × {bx} 合并")
    if abs(dx - dy) > 1e-3 * dx:
        raise ValueError(f"合并以后像素仍不是正方形（{dx:.4g} × {dy:.4g} m）")
    h, angle = float(dx), float(scan.device["angle"])
    fast = None if scan.fast_axis is None else (1 if scan.fast_axis == "x" else 0)
    given = scan.device.get("centre")
    given = None if given in (None, "auto") else (float(given[0]), float(given[1]))
    device = scan.device
    transposed = 45.0 < angle % 180.0 < 135.0                           # 窄桥更接近竖直：整体转置，让它沿 x
    if transposed:
        stack, valid = stack.transpose(0, 2, 1), valid.transpose(0, 2, 1)
        topo = None if topo is None else topo.transpose(0, 2, 1)
        angle, fast = 90.0 - angle, None if fast is None else 1 - fast
        given = None if given is None else (given[1], given[0])
        if "outline_vertices" in device:                                # 转置是一次镜像：器件坐标的 v 反号
            device = {**device, "outline_vertices": np.asarray(device["outline_vertices"]) * np.array([1.0, -1.0])}
        notes.append("窄桥接近竖直，数组整体转置成窄桥沿 x 来分析（不插值）；输出的图转回原来的取向")
    n, shape = len(stack), stack.shape[1:]
    # 漂移：各幅图的形貌相对第一幅的位移，按整数像素对齐
    rest = np.zeros((n, 2))
    reg = {"method": "none", "shifts_px": rest.tolist(), "applied_px": np.zeros((n, 2), int).tolist(), "rest_px": rest.tolist()}
    if topo is not None:
        shifts = np.array([(0.0, 0.0)] + [register(topo[0], topo[k]) for k in range(1, n)])
        whole, _, _ = integer_alignment(shifts)
        rest = shifts - whole
        stack = np.array([shift_frame(np.where(valid[k], stack[k], np.nan), whole[k], np.nan) for k in range(n)])
        topo = np.array([shift_frame(topo[k], whole[k], np.nan) for k in range(n)])
        valid = np.isfinite(stack)
        reg = {"method": "phase correlation and least-squares refinement on the topography; whole-pixel part removed by shifting the arrays",
               "shifts_px": shifts.tolist(), "applied_px": whole.tolist(), "rest_px": rest.tolist(),
               "rest_spread_px": float(np.abs(rest - rest.mean(axis=0)).max())}
    elif shifts is not None:
        shifts = np.asarray(shifts, float)
        if shifts.shape != (n, 2) or not np.all(np.isfinite(shifts)):
            raise ValueError(f"shifts 要给每幅图一对有限的数（行, 列），形状 ({n}, 2)；给的是 {shifts.shape}")
        if transposed:
            shifts = shifts[:, ::-1]
        whole, _, _ = integer_alignment(shifts)
        rest = shifts - whole
        stack = np.array([shift_frame(np.where(valid[k], stack[k], np.nan), whole[k], np.nan) for k in range(n)])
        valid = np.isfinite(stack)
        reg = {"method": "shifts given by the caller (not measured on a topography channel); whole-pixel part removed by shifting the arrays",
               "shifts_px": shifts.tolist(), "applied_px": whole.tolist(), "rest_px": rest.tolist(),
               "rest_spread_px": float(np.abs(rest - rest.mean(axis=0)).max())}
        notes.append("没有形貌通道：各幅图之间的位移是调用者给的，不是在形貌上量出来的")
    else:
        notes.append("没有形貌通道：各幅图之间的漂移没有校正")
    common = valid.all(axis=0)
    mean_rest = rest.mean(axis=0)
    located = None
    if topo is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            topo_mean = np.nanmean(topo, axis=0)
        guess = None if given is None else (given[0] + mean_rest[1] * h, given[1] + mean_rest[0] * h)
        c_mean = locate_device(topo_mean, shape, (h, h), device, angle, guess=guess)
        located = (c_mean[0] - mean_rest[1] * h, c_mean[1] - mean_rest[0] * h)               # 换算到参考图
    if given is not None:
        reference, reg["centre_from"] = given, "setup.yaml"
        if located is not None:
            reg["centre_minus_topography_px"] = [(given[0] - located[0]) / h, (given[1] - located[1]) / h]
    elif located is not None:
        reference, reg["centre_from"] = located, "topography"
    else:
        raise ValueError("device.centre 没有给，又没有形貌通道可以用来定位：请在 setup.yaml 里写 device.centre: [x, y]"
                         "（m，原点在图的左上角；指温度最低的那幅图里窄桥中心的位置）")
    reg["reference_centre_m"] = [float(reference[0]), float(reference[1])]
    mask = film_mask(shape, (h, h), device, (reference[0] + mean_rest[1] * h, reference[1] + mean_rest[0] * h), angle)
    return Prepared(h, np.asarray(scan.temps, float), np.where(valid, stack, 0.0), valid, common, mask, fast, reference, rest, angle, transposed,
                    device, reg, notes)


# ---------------------------------------------------------------- 模型网格比数据细：每幅图按自己的亚像素位移取样
def tip_operator_full(geom, tip_radius):
    """针尖核的矩阵（全部格点 → 薄膜单元）：针尖在格点 p 上方（p 可以不在薄膜上）时，薄膜单元 q 吸收的功率份额。

    行按整幅网格行优先的顺序排。薄膜格点对应的那些行就是 baselines.tip_operator。
    """
    k = tip_kernel(geom.h, tip_radius)
    m = len(k) // 2
    idx = np.full(geom.mask.shape, -1)
    idx[geom.mask] = np.arange(geom.n)
    pos = np.arange(geom.ny * geom.nx).reshape(geom.ny, geom.nx)
    rows, cols, vals = [], [], []
    for dj in range(-m, m + 1):
        for di in range(-m, m + 1):
            wgt = k[dj + m] * k[di + m]
            if wgt < 1e-6:
                continue
            a = pos[max(0, -dj):geom.ny - max(0, dj), max(0, -di):geom.nx - max(0, di)]
            q = idx[max(0, dj):geom.ny - max(0, -dj), max(0, di):geom.nx - max(0, -di)]
            ok = q >= 0
            rows.append(a[ok]); cols.append(q[ok]); vals.append(np.full(int(ok.sum()), wgt))
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(geom.ny * geom.nx, geom.n))


def overlap_matrix(n_data, n_model, start, r):
    """一维的取样矩阵 (n_data × n_model)：第 J 个数据像素盖住模型坐标 [start + r·J, start + r·(J+1))，
    它的值是盖住的模型格点的平均（按重叠的长度加权）。start 可以带小数；落在模型网格之外的部分不计。"""
    rows, cols, vals = [], [], []
    for J in range(n_data):
        lo = start + r * J
        for m in range(int(np.floor(lo)), int(np.ceil(lo + r))):
            w = min(lo + r, m + 1) - max(lo, m)
            if 0 <= m < n_model and w > 1e-12:
                rows.append(J); cols.append(m); vals.append(w / r)
    return sp.csr_matrix((vals, (rows, cols)), shape=(n_data, n_model))


class SampledDeconvolver:
    """模型网格可以比数据细，各幅图可以有各自的亚像素位移的反卷积。

    数据不重采样。模型（薄膜掩模、热扩散、针尖核）建在间距 h/r 的网格上；第 k 幅图的像素值是它盖住的 r × r 个模型格点上
    信号的平均，位置按这幅图的位移 shifts[k]（数据像素）错开：S_k = A_k·K·M̃⁻¹·w̃ + 噪声，A_k 是取样矩阵。
    这样做是因为像素粗（窄桥只有几个像素宽）而各幅图之间差半个像素时，桥边缘的像素被薄膜盖住的比例各幅图不同，
    只按整数像素对齐会把它当成信号随温度的变化（确认集上窄桥内部的误差因此多 3–20 mK，随信噪比升高而变大；D77）。
    每幅图单独解广义最小二乘（逐行偏移、逐像素权重），算式与 ThermalDeconvolver 相同，只是 K 换成 A_k·K。
    位移取整到 quantum 个模型像素，位移相同、有效像素也相同的图共用一次分解；分解很占内存（每个几十 MB），只留最近用过的 cache 个。
    r = 1、位移都是零时就是 ThermalDeconvolver。
    接口与 ThermalDeconvolver 相同（mask、deconvolve、blur），所以 selfcal 里的稳定性规则可以直接用；
    不同的是 deconvolve 的输入在数据网格上、必须是整叠图 (N, ny, nx)，输出在模型网格上。
    """

    def __init__(self, base: bl.ThermalDeconvolver, geom, tip_radius, data_shape, refine, origin, shifts, quantum=0.25, cache=10):
        self.base, self.mask, self.M, self.p, self.lam = base, base.mask, base.M, base.p, base.lam
        self.Kfull = tip_operator_full(geom, tip_radius)
        self.data_shape, self.r, self.origin = tuple(data_shape), int(refine), tuple(origin)
        q = quantum / self.r
        self.shifts = np.round(np.atleast_2d(np.asarray(shifts, float)) / q) * q            # 数据像素
        self._ops, self._solvers, self._cache = {}, OrderedDict(), int(cache)
        self.phi = 0.0                                                  # 噪声沿快轴相邻像素的相关系数（M14，显式的选项）；0 是原来的做法

    def operator(self, k):
        """第 k 幅图的 (位移的键, A_k·K（用到的数据像素 × 薄膜单元）, 用到的数据像素)。用到的像素：盖住至少一点薄膜的。"""
        key = (float(self.shifts[k, 0]), float(self.shifts[k, 1]))
        if key not in self._ops:
            (ny, nx), (my, mx) = self.data_shape, self.mask.shape
            A = sp.kron(overlap_matrix(ny, my, self.origin[0] - self.r * key[0], self.r),
                        overlap_matrix(nx, mx, self.origin[1] - self.r * key[1], self.r), format="csr")
            used = np.asarray(A @ self.mask.ravel().astype(float)).ravel() > 1e-9
            self._ops[key] = ((A[used] @ self.Kfull).tocsr(), used.reshape(ny, nx))
        return (key, *self._ops[key])

    def _solver_correlated(self, key, Keff, used, om, cutoff, fast_axis):
        """同 _solver，但噪声沿快轴是一阶自回归的（相邻像素的相关系数 self.phi）：协方差 σ²(C + ρ²RRᵀ)，C 在每条线内是 φ^|距离|。
        C⁻¹ = WᵀW，W 是每条线上"减去前一个有数据的像素的 φ^间隔 倍、再归一"的双对角矩阵（缺数据的像素跳过去）。
        算式与 _solver 相同，只是对角的权重 Ω 换成 Q = WᵀW；RᵀQR 仍是对角的（各条线互不相关）。"""
        ckey = (key, om.tobytes(), cutoff, fast_axis, "ar1", float(self.phi))
        if ckey in self._solvers:
            self._solvers.move_to_end(ckey)
            return self._solvers[ckey]
        if np.any((om != 0) & (om != 1)):
            raise ValueError("沿快轴相关的噪声模型只支持 0 / 1 的权重")
        n_u = Keff.shape[0]
        jj, ii = np.nonzero(used)
        line_id, pos = (jj, ii) if fast_axis == 1 else (ii, jj)
        good = om > 0
        idx = np.nonzero(good)[0]
        order = idx[np.lexsort((pos[idx], line_id[idx]))]
        same = np.r_[False, line_id[order][1:] == line_id[order][:-1]]
        rr = np.where(same, self.phi ** np.r_[1.0, np.diff(pos[order]).astype(float)], 0.0)
        ss = 1.0 / np.sqrt(1.0 - rr**2)
        rows = np.arange(len(order))
        W = sp.csr_matrix((np.r_[ss, (-rr * ss)[1:]], (np.r_[rows, rows[1:]], np.r_[order, order[:-1]])), shape=(len(order), n_u))
        Q = (W.T @ W).tocsr()
        lu = spla.splu((Keff.T @ Q @ Keff + self.lam(cutoff) * (self.M @ sp.diags(self.p**-2) @ self.M)).tocsc())
        line = np.unique(line_id, return_inverse=True)[1]
        R = sp.csr_matrix((np.ones(n_u), (np.arange(n_u), line)), shape=(n_u, int(line.max()) + 1))
        QR = (Q @ R).tocsr()
        B = (Keff.T @ QR).toarray()
        Y = lu.solve(B)
        G, s = B.T @ Y, np.asarray((R.T @ QR).diagonal()).ravel()

        def solve(v, rho):
            wv = Q @ np.where(good & np.isfinite(v), v, 0.0)
            if rho > 0:
                d = 1.0 / (rho**-2 + s)
                wv = wv - QR @ (d * (R.T @ wv))
            x = lu.solve(Keff.T @ wv)
            if rho > 0:
                rd = np.sqrt(d)
                x = x + Y @ (rd * np.linalg.solve(np.eye(len(d)) - rd[:, None] * G * rd[None, :], rd * (B.T @ x)))
            return self.M @ x

        self._solvers[ckey] = solve
        if len(self._solvers) > self._cache:
            self._solvers.popitem(last=False)
        return solve

    def _solver(self, key, Keff, used, om, cutoff, fast_axis):
        if self.phi:
            return self._solver_correlated(key, Keff, used, om, cutoff, fast_axis)
        ckey = (key, om.tobytes(), cutoff, fast_axis)
        if ckey in self._solvers:
            self._solvers.move_to_end(ckey)
            return self._solvers[ckey]
        n_u = Keff.shape[0]
        lu = spla.splu((Keff.T @ sp.diags(om) @ Keff + self.lam(cutoff) * (self.M @ sp.diags(self.p**-2) @ self.M)).tocsc())
        line = np.unique(np.nonzero(used)[0 if fast_axis == 1 else 1], return_inverse=True)[1]
        R = sp.csr_matrix((np.ones(n_u), (np.arange(n_u), line)), shape=(n_u, int(line.max()) + 1))
        B = (Keff.T @ sp.diags(om) @ R).toarray()
        Y = lu.solve(B)
        G, s = B.T @ Y, np.asarray(R.T @ om).ravel()

        def solve(v, rho):
            wv = np.where(om > 0, om * np.where(np.isfinite(v), v, 0.0), 0.0)
            if rho > 0:
                d = 1.0 / (rho**-2 + s)
                wv = wv - om * (R @ (d * (R.T @ wv)))
            x = lu.solve(Keff.T @ wv)
            if rho > 0:
                rd = np.sqrt(d)
                x = x + Y @ (rd * np.linalg.solve(np.eye(len(d)) - rd[:, None] * G * rd[None, :], rd * (B.T @ x)))
            return self.M @ x

        self._solvers[ckey] = solve
        if len(self._solvers) > self._cache:
            self._solvers.popitem(last=False)
        return solve

    def deconvolve(self, stack, cutoff, row_fraction=0.0, fast_axis=1, weights=None):
        """数据网格上的整叠图 (N, ny, nx) → 模型网格上的单元灵敏度图 (N, my, mx)。weights：(ny, nx) 或 (N, ny, nx)。"""
        stack = np.asarray(stack, float)
        if stack.shape != (len(self.shifts), *self.data_shape):
            raise ValueError(f"deconvolve 要整叠图，形状 {(len(self.shifts), *self.data_shape)}，给的是 {stack.shape}")
        out = np.zeros((len(stack), *self.mask.shape))
        for k in range(len(stack)):
            key, Keff, used = self.operator(k)
            wk = None if weights is None else (np.asarray(weights)[k] if np.ndim(weights) == 3 else np.asarray(weights))
            v = stack[k][used]
            om = np.where(np.isfinite(v), 1.0 if wk is None else np.asarray(wk, float)[used], 0.0)
            out[k][self.mask] = self._solver(key, Keff, used, om, float(cutoff), fast_axis)(v, float(row_fraction))
        return out

    def blur(self, w):
        """正向：模型网格上的单元灵敏度图 (N, my, mx) → 数据网格上的信号 (N, ny, nx)；没有用到的数据像素是 NaN。"""
        out = np.full((len(w), *self.data_shape), np.nan)
        lu = self.base._factor(None)
        for k in range(len(w)):
            _, Keff, used = self.operator(k)
            out[k][used] = Keff @ lu.solve(np.asarray(w[k], float)[self.mask])
        return out


def sampled_healing_length(dec: SampledDeconvolver, geom, lengths, source, stack, valid, noise=None, fast_axis=1, min_signal=0.2, consistency=1.5):
    """热化长度的估计（selfcal.HealingLengthEstimator 的做法），数据按 SampledDeconvolver 的方式取样。

    source：模型网格上的源区（窄桥）。未知数是源区沿桥每一列一个非负的数。选哪些温度：盖住源区的数据像素上总信号最大的
    那幅图，以及比它冷、总信号不小于最大值 min_signal 倍的图。返回的字典与 HealingLengthEstimator.estimate 相同。
    """
    rho = (noise or {}).get("row_fraction") or 0.0
    src = source & geom.mask
    cols = np.nonzero(src.any(axis=0))[0]
    idx = np.full(geom.mask.shape, -1)
    idx[geom.mask] = np.arange(geom.n)
    E = np.zeros((geom.n, len(cols)))
    for j, c in enumerate(cols):
        E[idx[:, c][src[:, c]], j] = 1.0
    ops = [dec.operator(k) for k in range(len(stack))]
    over = [np.asarray(Keff @ src[geom.mask].astype(float)) > 1e-9 for _, Keff, _ in ops]            # 盖住源区的数据像素
    total = np.array([np.nansum(np.where(valid[k][used], stack[k][used], 0.0)[o]) for k, ((_, _, used), o) in enumerate(zip(ops, over))])
    kmax = int(np.argmax(total))
    picks = [k for k in range(kmax + 1) if total[k] >= min_signal * total[kmax]]
    spread = [spla.splu((sp.identity(geom.n) + (L / geom.h) ** 2 * geom.L).tocsc()).solve(E) for L in lengths]
    est, explained = [], []
    for k in picks:
        _, Keff, used = ops[k]
        ok = valid[k][used] & np.isfinite(stack[k][used])
        line = np.unique(np.nonzero(used)[0 if fast_axis == 1 else 1][ok], return_inverse=True)[1]
        y = sc.half_whiten(stack[k][used][ok], line, rho)
        L, expl = sc.fit_lengths([sc.half_whiten((Keff @ U)[ok], line, rho) for U in spread], y, lengths)
        est.append(L)
        explained.append(expl)
    return sc.combine_lengths(est, explained, picks, lengths, consistency)


# ---------------------------------------------------------------- 分析
DEFAULTS = {
    "cutoffs": (40e-9, 50e-9, 65e-9, 85e-9, 115e-9, 155e-9, 210e-9, 290e-9, 400e-9),   # 与 M6、M7 相同
    "tolerance_over_step": 0.5,          # 稳定性规则的容差 = 这个数 × 温度间隔的中位数（M7：0.04 K 的间隔下 20 mK）
    "n_draws": 2,
    "healing_grid": (3.0e-7, 2.5e-6, 15),
    "healing_default": 0.86e-6,          # ASSUMED；估不出来时用
    "roi_half": 1.6e-6,                  # 稳定性规则看的范围：离窄桥中心这么远以内的薄膜
    "tip_radius": 20e-9,                 # ASSUMED（论文 SI 1、SI 8）
    "transition_width": 0.02,            # K，ASSUMED；只用来判断温度间隔够不够密
    "frames_cutoff": 155e-9,             # 温度太稀、只能逐幅反卷积时用的固定截止长度（保守的取值，ASSUMED）
    "pad": 1.5e-6,                       # 计算域伸出扫描窗口多远
    "model_pixel": 30e-9,                # 模型网格的间距不超过它：数据像素更粗时模型网格按整数倍加密
    "quantum": 0.25,                     # 各幅图的亚像素位移取整到这么多个模型像素（位移相同的图共用一次分解）
    "seed": 0,
    "prior_power": 2.0,                  # 先验权重取 |j| 的几次方：2 是默认的 |j|²；别的值只在 M11 的比较里用
}
P_FLOOR = 1e-4                           # 先验权重 p = |j|²（窄桥里是 1）的下限
# 报警的界限，在验证集的前 20 个样本上定（D79，reports/m8_dev.json）。输入正确时各量的 5%–95% 范围：重心 −0.02 到 +0.04 个桥宽，
# 倾斜 ±0.4°，没解释掉的信号 0–0.06，指定的热化长度正确时估计与它之比 0.87–1.02；故意给错时见 reports/m8_tables.md 的表 2
FLAG_LIMITS = {"centroid_over_width": 0.08, "tilt_deg": 0.8, "quiet_excess": 1.3, "healing_ratio": 1.3, "misfit_over_signal": 0.10}


def analyze(scan: Scan, healing=None, cutoff=None, mode="auto", whiten=True, settings=None, binning=None, refine=None, shifts=None, keep=False):
    """对一组扫描图做自校准的反卷积。返回结果的字典：Tc 图等在模型网格上（间距 res["grid"]["h"]，覆盖扫描窗口），
    取向与输入的图相同。

    healing、cutoff：给了就用，不给就从数据里定（M7 的做法）。mode："tc" 出 Tc 图（逐像素找峰）；"frames" 只逐幅
    反卷积，给每幅图的单元灵敏度图和每个像素的转变温度所在的区间；"auto"：温度间隔的中位数不超过 4 个转变宽度时
    用 "tc"，否则用 "frames"。whiten：按逐行偏移白化（要知道快轴）。
    refine（参数，不在 settings 里）：模型网格比数据细几倍；默认取使模型间距不超过 settings["model_pixel"] 的最小整数。
    refine=1 再加 settings={"quantum": 很大的数}（各幅图的亚像素位移当成零）就退回"只按整数像素对齐"的做法。
    settings 里另有三个显式的选项（M14；不给就是原来的做法，DEFAULTS 里没有它们）：
      "fast_correlation"：给 "estimate" 时噪声按"沿快轴一阶自回归 + 逐行偏移"来估和白化（相关系数从衬底像素估）；给一个数就用这个数；
      "whiten_min_row_fraction"：快轴垂直于窄桥时，估出的逐行偏移（/σ）不到这个数就不白化；
      "quiet_distance"：估噪声用的衬底像素要离薄膜再远这么多（m）；轮廓外不远处有模型里没有的信号时用。
    shifts：没有形貌通道时由调用者给的各幅图的位移，见 prepare。
    keep：True 时结果里多一项 "internal"（反卷积算符、模型网格上的器件坐标、数据、噪声等），给事后的检查用（scripts/run_m9.py）；
    这些都在"窄桥沿 x"的取向下，占内存，summary 不读它。
    """
    cfg = {**DEFAULTS, **(settings or {})}
    tip_given = bool(scan.meta.get("tip_radius"))
    if tip_given:
        cfg["tip_radius"] = float(scan.meta["tip_radius"])
    p = prepare(scan, binning=binning, shifts=shifts)
    flags, notes = [], list(p.notes)
    if not tip_given:
        notes.append(f"setup.yaml 里没有 tip_radius：用了 {cfg['tip_radius'] * 1e9:.0f} nm（ASSUMED）")
    temps, h_d, device = p.temps, p.h, p.device
    n, (ny, nx) = len(temps), p.mask.shape
    r = int(refine) if refine else max(1, int(np.ceil(h_d / cfg["model_pixel"] - 1e-9)))
    h = h_d / r
    step = float(np.median(np.diff(temps)))
    if mode == "auto":
        mode = "tc" if step <= 4 * cfg["transition_width"] + 1e-9 else "frames"
        if mode == "frames":
            notes.append(f"温度间隔的中位数 {step:.3g} K 超过 4 个转变宽度（{4 * cfg['transition_width']:.3g} K）：不出 Tc 图，只逐幅反卷积")
    # 对齐以后第 k 幅图里的图样相对参考图移了 rest_k；模型里取整到 quantum 个模型像素（rq_k）。
    # 器件放在参考图里的位置加上取整误差的平均，使模型的位置与各幅图平均起来对得上。
    rest = p.rest
    rq = np.round(rest * r / cfg["quantum"]) * cfg["quantum"] / r
    centre = (p.reference[0] + float(np.mean((rest - rq)[:, 1])) * h_d, p.reference[1] + float(np.mean((rest - rq)[:, 0])) * h_d)
    reach = len(tip_kernel(h, cfg["tip_radius"])) // 2                  # 针尖核够得着的范围（模型格点）
    geom, origin = scan_geometry((ny * r, nx * r), h, device, centre, p.angle, cfg["pad"], halo=reach + r)
    U, V = device_coordinates((ny * r, nx * r), (h, h), centre, p.angle)                      # 模型网格（窗口部分）上的器件坐标
    back = lambda a, fill=np.nan: extract(a, (ny * r, nx * r), origin, fill)
    margin = len(tip_kernel(h_d, cfg["tip_radius"])) // 2 + 1 + max(int(np.ceil(np.abs(rest - rest.mean(axis=0)).max() - 0.5)), 0)   # 针尖核够得着的范围，再加各幅图的错位
    fa = p.fast_axis
    # 噪声：数据网格上离薄膜足够远的衬底像素
    quiet_px = margin + (int(np.ceil(float(cfg["quiet_distance"]) / h_d)) if cfg.get("quiet_distance") else 0)
    noise = sc.estimate_noise(p.stack, p.mask, fast_axis=1 if fa is None else fa, margin_px=quiet_px, valid=p.common)
    phi = 0.0
    if cfg.get("fast_correlation") is not None and fa is not None:      # M14：噪声沿快轴相关
        given = None if cfg["fast_correlation"] == "estimate" else float(cfg["fast_correlation"])
        noise = sc.estimate_noise_correlated(p.stack, p.mask, fast_axis=fa, margin_px=quiet_px, valid=p.common, phi=given)
        phi = float(noise.get("lag1") or 0.0)
        notes.append(f"噪声按沿快轴相关来处理：相邻像素的相关系数 {phi:.2f}（{'从衬底像素估的' if cfg['fast_correlation'] == 'estimate' else '指定的'}）")
    if cfg.get("quiet_distance"):
        notes.append(f"估噪声用的衬底像素离薄膜至少 {quiet_px} 个像素（指定了 quiet_distance）")
    if fa is None:
        noise["row_fraction"] = None
        notes.append("不知道快轴的方向：没有估逐行偏移，也没有白化")
    elif noise["row_fraction"] is None:
        notes.append("衬底像素不够，估不出逐行偏移：没有白化")
    use_whitening = bool(whiten and noise["row_fraction"] is not None)
    if use_whitening and fa == 0 and cfg.get("whiten_min_row_fraction") is not None and noise["row_fraction"] < float(cfg["whiten_min_row_fraction"]):
        use_whitening = False                                           # M14：快轴垂直于窄桥、逐行偏移又小，就不白化
        notes.append(f"快轴垂直于窄桥，估出的逐行偏移（{noise['row_fraction']:.2f}σ）不到 {float(cfg['whiten_min_row_fraction']):g}σ：没有白化")
    rho = noise["row_fraction"] if use_whitening else 0.0
    fa_fit = 1 if fa is None else fa
    if use_whitening and fa == 0:
        notes.append("快轴垂直于窄桥：M7 在合成数据上发现这时白化在评估窗口内比不白化差 0.8–3.5 mK；结果里另给了不白化的 Tc 图 tc_plain 供比较")
    data = np.where(p.valid, p.stack, np.nan)
    Uc, Vc = device_coordinates(geom.mask.shape, (h, h), (centre[0] + origin[1] * h, centre[1] + origin[0] * h), p.angle)
    blen = bridge_length_of(device)
    bridge = geom.mask & (np.abs(Uc) < blen / 2) if blen else None
    roi = geom.mask & (np.abs(Uc) < cfg["roi_half"]) & embed(np.ones((ny * r, nx * r), bool), geom.mask.shape, origin, False)
    lengths = np.geomspace(*cfg["healing_grid"][:2], int(cfg["healing_grid"][2]))
    prior, prior_from = current_prior(geom, Uc, bridge, p.angle, notes)
    prior_current = prior                                            # |j|² 的权重本身（造仿真真值用，不随 prior_power 变）
    if float(cfg["prior_power"]) != 2.0:
        prior = prior ** (0.5 * float(cfg["prior_power"]))
        prior_from = f"{prior_from}, |j|^{float(cfg['prior_power']):g}"
    patterns = len({(tuple(rq[k]), p.valid[k].tobytes()) for k in range(n)})
    def make(L):
        d = SampledDeconvolver(_deconvolver(geom, L, cfg["tip_radius"], prior), geom, cfg["tip_radius"], (ny, nx), r, origin, rq,
                               quantum=cfg["quantum"], cache=min(max(10, patterns + 1), 32))
        d.phi = phi
        return d

    probe = make(float(cfg["healing_default"]))
    est = None
    if bridge is not None and bridge.any():
        est = sampled_healing_length(probe, geom, lengths, bridge, data, p.valid, noise if use_whitening else None, fa_fit)
    if healing is not None:
        L, L_from = float(healing), "given"
    elif est is not None and est["lower"] is not None and est["consistent"]:
        L, L_from = float(lengths[max(int(np.searchsorted(lengths, est["lower"], side="right")) - 1, 0)]), "estimated from the signal tail"
    else:
        L, L_from = float(cfg["healing_default"]), "default (ASSUMED)"
        notes.append("热化长度从数据里估不出来（各温度不一致、落在候选范围的边上，或者不知道窄桥在哪里）：用了默认值，它是 ASSUMED")
    dec = make(L)
    dec._ops = probe._ops                                                                     # 取样矩阵与热化长度无关，接着用
    covered = sum(dec.operator(k)[2].sum() for k in range(n))
    if sum((dec.operator(k)[2] & p.valid[k]).sum() for k in range(n)) < 0.5 * covered:
        flags.append("盖住薄膜的像素有一半以上没有数据（缺行，或对齐后落在图外）")
    out = {"label": scan.label, "source": scan.source, "unit": scan.unit, "mode": mode, "temps": temps, "prepared": p, "noise": noise, "whitened": use_whitening,
           "healing": {"used_m": L, "from": L_from, "estimate": est}, "geom": geom, "refine": r, "prior": prior_from, "meta": scan.meta,
           "grid": {"h": h, "U": U, "V": V, "mask": back(geom.mask, False), "centre_m": [float(centre[0]), float(centre[1])]}, "roi": back(roi, False),
           "model_shift_px": rq.tolist()}
    cutoffs = np.asarray(cfg["cutoffs"], float)
    rng = np.random.default_rng(int(cfg["seed"]))
    weights = p.valid.astype(float)
    if mode == "tc":
        tol = cfg["tolerance_over_step"] * step
        if cutoff is None:
            curve, maps = sc.stability_curve(dec, data, temps, cutoffs, {"sigma": noise["sigma"], "row_fraction": noise["row_fraction"] if use_whitening else None,
                                                                         **({"lag1": phi} if phi else {})},
                                             rng, region=roi, n_draws=int(cfg["n_draws"]), whiten=use_whitening, fast_axis=fa_fit, weights=weights)
            k = sc.choose_cutoff(cutoffs, curve, tol)
            cut, tc = float(cutoffs[k]), maps[k]
            out["cutoff"] = {"used_m": cut, "from": "stability rule", "tolerance_K": tol, "candidates_m": cutoffs.tolist(), "stability_K": curve.tolist()}
            if abs(step - 0.04) > 1e-6:
                notes.append(f"稳定性规则的容差取温度间隔中位数的一半（{1e3 * tol:.3g} mK）；这个取法只在 0.04 K 的等间隔下验证过（M7）")
            if curve.min() > tol:
                flags.append("没有一个截止长度的稳定性达到容差：噪声太大或模型不对，Tc 图不可靠")
        else:
            cut, tc = float(cutoff), sc.tc_map(dec, data, temps, float(cutoff), rho, fa_fit, weights)
            out["cutoff"] = {"used_m": cut, "from": "given"}
        out["tc"] = back(tc)
        if use_whitening:
            out["tc_plain"] = back(sc.tc_map(dec, data, temps, cut, 0.0, fa_fit, weights))
    else:
        cut = float(cutoff) if cutoff is not None else float(cfg["frames_cutoff"])
        out["cutoff"] = {"used_m": cut, "from": "given" if cutoff is not None else "fixed (ASSUMED)"}
    w = dec.deconvolve(data, cut, row_fraction=rho, fast_axis=fa_fit, weights=weights)
    if mode == "frames":
        # 每个格点灵敏度最大的那幅图 k：转变温度在 T_{k−1} 和 T_{k+1} 之间。k 在序列的头或尾时那一端是开的（NaN）。
        # 灵敏度的峰不到噪声的 3 倍的格点不给区间：噪声的大小由一份按估计水平生成的纯噪声反卷积以后逐格点的方均根估。
        kmax = np.argmax(w, axis=0)
        peak = np.take_along_axis(w, kmax[None], 0)[0]
        pure = sc.draw_noise(data.shape, noise["sigma"], noise["row_fraction"] if use_whitening else None, rng, fa_fit, lag1=phi)
        w_noise = np.sqrt(np.mean(dec.deconvolve(pure, cut, row_fraction=rho, fast_axis=fa_fit, weights=weights) ** 2, axis=0))
        clear = geom.mask & (peak > 3 * w_noise)
        lo = np.where(clear & (kmax > 0), temps[np.clip(kmax - 1, 0, n - 1)], np.nan)
        hi = np.where(clear & (kmax < n - 1), temps[np.clip(kmax + 1, 0, n - 1)], np.nan)
        out["interval"] = (back(lo), back(hi))
        out["peak_frame_temperature"] = back(np.where(clear, temps[kmax], np.nan))
        in_window = geom.mask & embed(np.ones((ny * r, nx * r), bool), geom.mask.shape, origin, False)
        out["frames_summary"] = {"cells_in_window": int(in_window.sum()), "without_clear_peak": int((in_window & ~clear).sum()),
                                 "peak_in_first_frame": int((in_window & clear & (kmax == 0)).sum()),
                                 "peak_in_last_frame": int((in_window & clear & (kmax == n - 1)).sum())}
        fs = out["frames_summary"]
        notes.append(f"窗口里 {fs['cells_in_window']} 个薄膜格点：{fs['without_clear_peak']} 个的灵敏度没有明显高出噪声（不给区间）；"
                     f"{fs['peak_in_first_frame']} 个在最冷的一幅图上最大（转变温度可能低于它，区间的下端空着），"
                     f"{fs['peak_in_last_frame']} 个在最热的一幅图上最大（上端空着）")
    out["w"] = back(np.where(geom.mask, w, np.nan))
    if keep:
        out["internal"] = {"dec": dec, "w": w, "data": data, "weights": weights, "rho": rho, "fast_axis": fa_fit, "cutoff": cut, "Uc": Uc, "Vc": Vc,
                           "bridge": bridge, "lengths": lengths, "origin": origin, "margin": margin, "quiet_margin": quiet_px, "noise_for_fit": noise if use_whitening else None,
                           "prior_current": prior_current}
    out["diagnostics"] = diagnostics(p, dec, data, w, noise, fa_fit, est, L, healing is not None, device, margin, rq, centre)
    flags += out["diagnostics"].pop("flags")
    out["flags"], out["notes"], out["settings"] = flags, notes, {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}
    if p.transposed:                                                    # 输出转回输入的取向（x、y 对调）
        swap = lambda a: np.swapaxes(a, -1, -2)
        for key in ("tc", "tc_plain", "w", "roi", "peak_frame_temperature"):
            if key in out:
                out[key] = swap(out[key])
        if "interval" in out:
            out["interval"] = tuple(swap(a) for a in out["interval"])
        g = out["grid"]
        g.update(U=swap(g["U"]), V=swap(g["V"]), mask=swap(g["mask"]), centre_m=g["centre_m"][::-1])
        out["model_shift_px"] = [s[::-1] for s in out["model_shift_px"]]
    return out


def current_prior(geom, Uc, bridge, angle, notes):
    """正则化用的先验权重 p = |j|²（窄桥里归一成 1），每个薄膜格点一个数。返回 (p, 来历)。

    窄桥沿网格的 x 方向时用均匀电导下的势流解（与 M6、M7 相同）：电极接在计算域最左、最右两列的薄膜上。
    器件转过一个角度时这两列只剩几个角上的格点，势流解没有意义；这时用"电流密度反比于局部宽度"：把薄膜格点按
    沿桥的位置 u 分成一格一格，p = (最窄处的格点数 / 该处的格点数)²。势流解算不出来（薄膜不连通之类）时也退到它。
    """
    if abs(np.sin(np.deg2rad(angle))) < 0.02:
        try:
            dec = bl.ThermalDeconvolver(geom, 1e-6, 20e-9)                # 只取它算的 p（与热化长度、针尖无关）
            if np.all(np.isfinite(dec.p)) and dec.p.max() < 1e3:
                return np.maximum(dec.p, P_FLOOR), "potential flow"
        except Exception:                                               # noqa: BLE001
            pass
        notes.append("电流分布的势流解算不出来（薄膜不连通之类），先验改按局部宽度估")
    else:
        notes.append("器件相对网格转了角度：电流的先验按局部宽度估（电流密度反比于宽度），不用势流解")
    col = np.round(Uc[geom.mask] / geom.h).astype(int)
    col -= col.min()
    count = np.bincount(col).astype(float)
    smooth = np.array([np.median(count[max(k - 1, 0):k + 2]) for k in range(len(count))])       # 去掉一格一格的锯齿
    ref = np.median(smooth[np.unique(col[bridge[geom.mask]])]) if bridge is not None and bridge.any() else smooth[smooth > 0].min()
    return np.maximum((ref / np.maximum(smooth[col], 1.0)) ** 2, P_FLOOR), "local width"


def _deconvolver(geom, L, tip_radius, prior):
    """热化长度 L 的反卷积算符，先验权重用给定的 prior。"""
    dec = bl.ThermalDeconvolver(geom, L, tip_radius, prior="flat")
    dec.p = np.asarray(prior, float)
    return dec


def diagnostics(p: Prepared, dec, data, w, noise, fast_axis, est, L, healing_given, device, margin, model_shift, centre):
    """不靠真值能查的几件事。返回的字典里 flags 是超出界限的项的文字说明（界限见 FLAG_LIMITS）。

    1. 残差 S − A·K·M̃⁻¹·w̃：扣掉每条扫描线的平均以后的方均根 / σ（模型对的时候接近 1）；其中超出噪声的部分与信号的
       方均根之比 misfit_over_signal（模型没解释掉的信号的比例，不随信噪比变）；沿快轴相邻像素的相关系数。
    2. 掩模的横向位置：窄桥信号最强的三幅图里，信号沿横向的重心相对掩模中线的偏移，和它沿桥的变化（角度）。
       每幅图按模型给它的位置（器件位置加这幅图的位移）来量，三幅取平均。
    3. 衬底上有没有信号：衬底像素（扣掉线平均）的方均根 / 由二阶差分估的 σ。掩模放错了，薄膜的信号会落在"衬底"上。
    4. 热化长度：从尾巴估出来的值与实际用的值之比。
    5. 配准：模型没有算进去的亚像素位移（取整剩下的）。
    """
    flags, out = [], {}
    sigma = noise["sigma"]
    resid = data - dec.blur(w)                                           # 没有用到或没有数据的像素是 NaN
    line = resid if fast_axis == 1 else resid.transpose(0, 2, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        means = np.nanmean(line, axis=2, keepdims=True)
    within = line - means
    ok = np.isfinite(within)
    out["residual_within_line_over_sigma"] = float(np.sqrt(np.mean(within[ok] ** 2)) / sigma)
    out["residual_line_mean_over_sigma"] = float(np.sqrt(np.nanmean(means**2)) / sigma)
    signal = float(np.sqrt(np.mean(data[np.isfinite(resid)] ** 2)))
    out["misfit_over_signal"] = float(np.sqrt(max(np.mean(within[ok] ** 2) - sigma**2, 0.0)) / max(signal, 1e-300))
    a, b = within[:, :, :-1], within[:, :, 1:]
    pair = np.isfinite(a) & np.isfinite(b)
    out["residual_lag1_along_fast_axis"] = float(np.sum(a[pair] * b[pair]) / max(np.sum(within[ok] ** 2), 1e-300))
    if out["misfit_over_signal"] > FLAG_LIMITS["misfit_over_signal"]:
        flags.append(f"拟合没有解释掉的信号是信号方均根的 {100 * out['misfit_over_signal']:.0f}%（残差是噪声的 {out['residual_within_line_over_sigma']:.2f} 倍）："
                     "掩模、热化长度或针尖核可能不对")
    # 横向重心：每幅图用模型给它的器件位置
    blen = bridge_length_of(device)
    if blen and "design" in device:
        width = device["design"]["bridge_width"]
        base = device_coordinates(p.mask.shape, (p.h, p.h), centre, p.angle)[0]
        core = (np.abs(base) < blen / 2 - 0.1e-6) & p.common
        best = np.argsort([np.abs(s[core & p.mask]).sum() for s in p.stack])[-3:]
        offsets, tilts = [], []
        for k in best:
            ck = (centre[0] + model_shift[k][1] * p.h, centre[1] + model_shift[k][0] * p.h)
            Ud, Vd = device_coordinates(p.mask.shape, (p.h, p.h), ck, p.angle)
            band = (np.abs(Ud) < blen / 2 - 0.1e-6) & (np.abs(Vd) < width / 2 + margin * p.h) & p.valid[k]
            S = np.clip(p.stack[k], 0, None)
            col = np.round(Ud / p.h).astype(int)
            u_c, v_c = [], []
            for c in np.unique(col[band]):
                sel = band & (col == c)
                if S[sel].sum() > 0:
                    u_c.append(c * p.h)
                    v_c.append(float((Vd[sel] * S[sel]).sum() / S[sel].sum()))
            if len(v_c) >= 4:
                offsets.append(float(np.median(v_c)))
                tilts.append(float(np.rad2deg(np.arctan(np.polyfit(u_c, v_c, 1)[0]))))
        if offsets:
            out["centroid_offset_px"] = float(np.mean(offsets) / p.h)
            out["centroid_offset_over_width"] = float(np.mean(offsets) / width)
            out["centroid_tilt_deg"] = float(np.mean(tilts))
            if abs(out["centroid_offset_over_width"]) > FLAG_LIMITS["centroid_over_width"]:
                flags.append(f"窄桥信号的横向重心偏离掩模中线 {out['centroid_offset_px']:+.2f} 个像素（桥宽的 {100 * out['centroid_offset_over_width']:+.0f}%）："
                             "掩模的位置（device.centre）可能不对")
            if abs(out["centroid_tilt_deg"]) > FLAG_LIMITS["tilt_deg"]:
                flags.append(f"信号的重心沿桥倾斜 {out['centroid_tilt_deg']:+.1f}°：掩模的角度（device.angle）可能不对")
    # 衬底上的信号
    quiet = sc.quiet_pixels(p.mask, margin) & p.common
    st = p.stack if fast_axis == 1 else p.stack.transpose(0, 2, 1)
    q = quiet if fast_axis == 1 else quiet.T
    ok2 = p.common if fast_axis == 1 else p.common.T
    d2 = (st[:, :, :-2] - 2 * st[:, :, 1:-1] + st[:, :, 2:])[:, ok2[:, :-2] & ok2[:, 1:-1] & ok2[:, 2:]]
    sigma_d2 = float(1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6.0)) if d2.size else np.nan
    out["sigma_from_second_difference"] = sigma_d2
    rows = np.nonzero(q.sum(axis=1) >= 4)[0]
    if len(rows) and np.isfinite(sigma_d2) and sigma_d2 > 0:
        dev = np.concatenate([(st[:, j, q[j]] - st[:, j, q[j]].mean(axis=1, keepdims=True)).ravel() for j in rows])
        out["quiet_excess"] = float(np.sqrt((dev**2).sum() / (sum(q[j].sum() - 1 for j in rows) * st.shape[0])) / sigma_d2)
        if out["quiet_excess"] > FLAG_LIMITS["quiet_excess"]:
            flags.append(f"衬底像素上的起伏是噪声的 {out['quiet_excess']:.2f} 倍：那里可能有薄膜的信号，掩模的位置、角度或尺寸可能不对")
    if est is not None and est["lower"] is not None:
        out["healing_estimate_over_used"] = float(est["lower"] / L)
        ratio = out["healing_estimate_over_used"]
        if healing_given and est["consistent"] and not 1 / FLAG_LIMITS["healing_ratio"] < ratio < FLAG_LIMITS["healing_ratio"]:
            flags.append(f"指定的热化长度 {L * 1e6:.2f} μm 与从信号的尾巴估出来的 {est['lower'] * 1e6:.2f} μm 相差 {max(ratio, 1 / ratio):.2f} 倍")
    unmodelled = p.rest - np.asarray(model_shift, float)
    out["unmodelled_shift_max_px"] = float(np.abs(unmodelled - unmodelled.mean(axis=0)).max())
    if out["unmodelled_shift_max_px"] >= 0.25:
        flags.append(f"各幅图之间有 {out['unmodelled_shift_max_px']:.2f} 个像素的错位没有算进模型（settings 里的 quantum 太大）")
    off = p.registration.get("centre_minus_topography_px")
    if off is not None and max(abs(off[0]), abs(off[1])) > 1.0:
        flags.append(f"setup.yaml 里的 device.centre 与形貌通道定出来的位置相差 ({off[0]:+.1f}, {off[1]:+.1f}) 个像素")
    out["flags"] = flags
    return out


def summary(res):
    """结果里能写进 JSON 的部分（标量和小数组；大的图另存）。长度的单位是 m，温度是 K；*_px 是数据像素。
    registration 和 model_shift_px 里的位移是（行，列），在分析时的取向下（窄桥竖直的数据转置过，见 transposed）。"""
    p = res["prepared"]

    def clean(v):
        if isinstance(v, dict):
            return {str(k): clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        return v

    est = res["healing"]["estimate"]
    roi = res["roi"]
    out = {"label": res["label"], "source": res["source"], "unit": res["unit"], "mode": res["mode"], "temperatures_K": res["temps"].tolist(),
           "data_pixel_m": p.h, "data_shape": list(p.mask.shape), "model_pixel_m": res["grid"]["h"], "refine": res["refine"], "transposed": p.transposed,
           "fast_axis_along_bridge": None if p.fast_axis is None else bool(p.fast_axis == 1), "noise": res["noise"], "whitened": res["whitened"],
           "healing_length": {"used_m": res["healing"]["used_m"], "from": res["healing"]["from"],
                              "estimate_m": None if est is None else {**{k: est[k] for k in ("length", "lower", "upper", "per_temperature", "consistent", "explained")},
                                                                      "temperatures_used_K": [float(res["temps"][k]) for k in est["temps_used"]]}},
           "cutoff": res["cutoff"], "prior": res["prior"], "registration": p.registration, "model_shift_px": res["model_shift_px"],
           "device_centre_m": res["grid"]["centre_m"], "diagnostics": res["diagnostics"], "flags": res["flags"], "notes": res["notes"],
           "film_cells_in_model": int(res["geom"].n), "metadata": res["meta"], "settings": res["settings"]}
    if "tc" in res:
        out["tc_K"] = {"median_in_roi": float(np.nanmedian(res["tc"][roi])), "min_in_roi": float(np.nanmin(res["tc"][roi])), "max_in_roi": float(np.nanmax(res["tc"][roi]))}
    if "frames_summary" in res:
        out["frames_summary"] = res["frames_summary"]
    return clean(out)


# ---------------------------------------------------------------- 演示数据
def demo_scan(folder, sample, cfg, snr=30.0, line=0.5, binning=2, drift=3, drop=(1, 3, 16, 18), missing_rows=2, crop_half=2.0e-6,
              seed=0, raw_temperatures=True, topography=True, give_centre=False):
    """把一个合成样本做成"仿真的真实数据"文件夹（label: SYNTHETIC），用来演练读入和分析的全过程。

    sample：synth.make_sample 的结果（无噪声的图叠和真值）；cfg：生成它的 SynthConfig。做的事：
      1. 扫描窗口比器件短（沿桥只取中间 ±crop_half），上下各多扫 12 个像素的衬底；
      2. 每幅图有一个随机的漂移（细网格上 ±drift 个像素以内的整数），形貌通道跟着一起漂；
      3. 加噪声（白噪声，信噪比 snr；逐行偏移，标准差是白噪声的 line 倍；快轴沿 x），然后每 binning × binning 个像素合并，
         所以合并以后的漂移是半个像素的整数倍；
      4. 去掉下标在 drop 里的温度（间隔变得不相等）；随机挑 missing_rows 行在某一幅图里没有数据；
      5. 存的数是信号的 2 倍、scale 写 0.5（演示换单位）；温度存成温度计读数（calibrated: false）。
    真值另存成 truth_tc.npy（原始细网格、未裁剪），setup.yaml 里不提它。返回 {"window": 窗口在细网格上的位置, …}。
    """
    rng = np.random.default_rng(seed)
    g = cfg.geometry()
    h, (ny, nx) = cfg.h, g.mask.shape
    extra = 12
    clean = np.pad(np.asarray(sample["stack"], float), ((0, 0), (extra, extra), (0, 0)))
    film = np.pad(g.mask, ((extra, extra), (0, 0)))
    full_width = crop_half is None or int(round(crop_half / h)) >= nx // 2      # 不裁剪：窗口取器件的全长，沿 x 没有余量，不能漂移
    half = nx // 2 if full_width else int(round(crop_half / h))
    i0, j0, wy, wx = nx // 2 - half, extra // 2, ny + extra, 2 * half
    wy, wx = wy // binning * binning, wx // binning * binning
    keep = [k for k in range(len(cfg.temperatures)) if k not in set(drop)]
    sigma = float(np.abs(sample["stack"]).max()) / snr
    height = 50e-9 * gaussian_filter(film.astype(float), 1.0)                                # 形貌：50 nm 厚的膜，边缘被针尖抹开一个像素
    images, arrays, shifts = [], {}, []
    for k in keep:
        d = rng.integers(-drift, drift + 1, 2) if drift else np.zeros(2, int)
        if full_width:
            d[1] = 0
        win = (slice(j0 + d[0], j0 + d[0] + wy), slice(i0 + d[1], i0 + d[1] + wx))           # 窗口相对样品移了 d：图样在图里移了 −d
        s = clean[k][win] + sigma * rng.standard_normal((wy, wx)) + line * sigma * rng.standard_normal((wy, 1))
        t = height[win] + 0.5e-9 * rng.standard_normal((wy, wx)) + 1e-9 * rng.standard_normal((wy, 1))
        s, _ = bin_pixels(s, np.ones(s.shape, bool), binning, binning)
        t, _ = bin_pixels(t, np.ones(t.shape, bool), binning, binning)
        T = float(cfg.temperatures[k])
        name = f"nfpc_{T:.2f}K.npy"
        arrays[name] = 2.0 * s
        item = {"temperature": float(raw_temperature(T)) if raw_temperatures else T, "file": name}
        if topography:
            arrays[f"topo_{T:.2f}K.npy"] = t
            item["topography"] = f"topo_{T:.2f}K.npy"
        images.append(item)
        shifts.append((-d / binning).tolist())
    for _ in range(missing_rows):                                                              # 缺行
        name = images[rng.integers(len(images))]["file"]
        arrays[name][rng.integers(arrays[name].shape[0])] = np.nan
    centre_fine = (nx * h / 2 - i0 * h, (ny + 2 * extra) * h / 2 - j0 * h)                     # 没有漂移时窄桥中心在窗口里的位置
    setup = {"label": "SYNTHETIC", "source": "generated by boson.inverse.measured.demo_scan from the WP1 forward model; not measured",
             "pixel": [h * binning, h * binning], "fast_axis": "x", "unit": "V", "scale": 0.5,
             "temperature": {"calibrated": not raw_temperatures}, "images": images,
             "device": {"design": {"bridge_length": cfg.bridge_length, "bridge_width": cfg.bridge_width, "taper_slope": cfg.taper_slope,
                                   "taper_length": cfg.taper_length}, "centre": [float(centre_fine[0]), float(centre_fine[1])] if give_centre else "auto", "angle": 0.0},
             "tip_radius": cfg.tip_radius, "bias_current": cfg.bias_current,
             "notes": "SYNTHETIC demo: drift between frames, binned pixels, unequal temperature steps, missing rows, raw thermometer readings"}
    arrays["truth_tc.npy"] = np.asarray(sample["tc"], float)
    save_scan(folder, setup, arrays)
    return {"window": (j0, i0, wy, wx), "extra": extra, "binning": binning, "kept": keep, "sigma": sigma, "true_shifts_px": shifts,
            "centre_without_drift_m": [float(centre_fine[0]), float(centre_fine[1])]}


def demo_blocks(fine, info, applied_px, fill, refine=1, model_shift=None):
    """把细网格上的一幅图（真值之类）裁成演示数据的窗口，放在分析结果所在的位置，按模型网格的间距分块。

    对齐以后第 k 幅图里图样的位置是（真实的位移 − 对齐时平移的整数）；模型认为它相对器件移了 model_shift[k]。两者之差的
    平均就是模型里器件相对"没有漂移时的窗口"的位置，取整到细网格的一个像素。模型网格的间距是数据像素的 1/refine，
    细网格是数据像素的 1/binning，所以每个模型格点是 binning/refine 个细像素见方。返回 (ny, m, nx, m) 的数组。
    """
    j0, i0, wy, wx = info["window"]
    e, b = info["extra"], info["binning"]
    if b % refine:
        raise ValueError("模型网格要与生成数据的细网格对得上：binning 必须是 refine 的整数倍")
    m = b // refine
    shift = np.zeros((len(applied_px), 2)) if model_shift is None else np.asarray(model_shift, float)
    D = np.mean(np.asarray(info["true_shifts_px"], float) - np.asarray(applied_px, float) - shift, axis=0)        # 数据像素
    dj, di = (int(v) for v in np.round(D * b))
    a = np.pad(np.asarray(fine), ((e, e), (0, 0)), constant_values=fill)
    return a[j0 - dj:j0 - dj + wy, i0 - di:i0 - di + wx].reshape(wy // m, m, wx // m, m)


def demo_truth(tc_fine, mask_fine, info, res):
    """演示数据的真值 Tc 图，与分析结果 res["tc"] 在同一网格上：每个模型格点里薄膜像素的平均；没有薄膜的是 NaN。"""
    blocks = demo_blocks(np.where(mask_fine, tc_fine, np.nan), info, res["prepared"].registration["applied_px"], np.nan, res["refine"], res["model_shift_px"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(blocks, axis=(1, 3))

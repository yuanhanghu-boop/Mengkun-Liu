"""M13：读写 Daisy（实验室的扫描控制软件）导出的文件。

格式是照 Henry 2026-11-30 上传的一幅扫描（Scan_414）的两个文件定的。只有这一个样例，所以读不懂的地方一律报错，不猜。
两种文件：
  1. 帧的快照 `<名字>-<通道>-<方向>.asc`：若干行 `# 键: 值` 的表头，一行 `# Start of Data:`，然后是空白分隔的数字矩阵，
     每行一条扫描线（沿 x）。表头里有 display（"channel PC2X fwd"）、x-pixels、y-pixels、x-length、y-length、x-offset、
     y-offset（单位见 x-unit、y-unit）、z-unit、scanspeed。
  2. 参数快照 `<名字>-Parameters.txt`：每行 `键:   值 单位`。

这里只管文件本身：读、写（写是为了造测试用的合成文件）、在一个文件夹里找出各幅扫描。怎样把它们变成分析用的数据文件夹，
在 scripts/import_daisy.py 里。
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

ASC_KEYS = ("display", "x-pixels", "y-pixels", "x-length", "y-length", "x-offset", "y-offset", "x-unit", "y-unit", "z-unit", "scanspeed")
START = "Start of Data:"
FRAME_NAME = re.compile(r"^(?P<stem>.+)-(?P<channel>[^-]+)-(?P<direction>fwd|bwd)\.asc$", re.IGNORECASE)
PARAMETER_NAME = re.compile(r"^(?P<stem>.+)-Parameters\.txt$", re.IGNORECASE)
LENGTH = {"m": 1.0, "mm": 1e-3, "um": 1e-6, "µm": 1e-6, "μm": 1e-6, "nm": 1e-9}
UNITS = {**LENGTH, "s": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "μs": 1e-6, "Hz": 1.0, "kHz": 1e3, "mHz": 1e-3, "deg": 1.0, "V": 1.0, "mV": 1e-3,
         "nm/s": 1e-9, "um/s": 1e-6, "K": 1.0, "%": 1.0}


# ---------------------------------------------------------------- 帧的快照（.asc）
def read_asc(path):
    """读一幅 .asc。返回 (数组, 表头的字典)。数组的行是扫描线（y），列沿 x；形状与表头里的像素数不符就报错。"""
    path = Path(path)
    head, rows, started = {}, [], False
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        text = line.strip()
        if not text:
            continue
        if text.startswith("#"):
            body = text[1:].strip()
            if body.startswith(START):
                started = True
            elif re.fullmatch(r"\d{4}-\d{2}-\d{2}T[\d:.]+", body) and not started:
                head["date"] = body                                     # 第二行是时间戳，不是"键: 值"
            elif ":" in body and not started:
                key, value = body.split(":", 1)
                head[key.strip()] = value.strip()
            continue
        try:
            rows.append(np.array(text.split(), float))
        except ValueError:
            raise ValueError(f"{path.name} 里有读不成数字的一行：{text[:60]!r}") from None
    if not started:
        raise ValueError(f"{path.name} 里没有 '# {START}' 这一行，不像 Daisy 导出的帧快照")
    if not rows or len({len(r) for r in rows}) != 1:
        raise ValueError(f"{path.name} 的数据不是规整的矩阵")
    a = np.array(rows)
    for key, n in (("x-pixels", a.shape[1]), ("y-pixels", a.shape[0])):
        if key in head and int(float(head[key])) != n:
            raise ValueError(f"{path.name}：表头写 {key} = {head[key]}，数据是 {a.shape[0]} 行 × {a.shape[1]} 列")
    return a, head


def frame_info(head, name=""):
    """把 .asc 的表头整理成数字（长度一律换成 m）。缺了必需的键就报错。"""
    def need(key):
        if key not in head:
            raise ValueError(f"{name} 的表头里没有 {key}（有的是 {sorted(head)}）")
        return head[key]

    def length(key, unit_key):
        unit = head.get(unit_key, "m")
        if unit not in LENGTH:
            raise ValueError(f"{name} 的表头：{unit_key} = {unit!r}，不认识的长度单位")
        return float(need(key)) * LENGTH[unit]

    words = need("display").split()
    if len(words) < 3 or words[0] != "channel" or words[-1].lower() not in ("fwd", "bwd"):
        raise ValueError(f"{name} 的表头：display = {head['display']!r}，应当是 'channel <通道名> fwd|bwd'")
    out = {"channel": " ".join(words[1:-1]), "direction": words[-1].lower(), "nx": int(float(need("x-pixels"))), "ny": int(float(need("y-pixels"))),
           "x_length": length("x-length", "x-unit"), "y_length": length("y-length", "y-unit"),
           "x_offset": length("x-offset", "x-unit") if "x-offset" in head else None, "y_offset": length("y-offset", "y-unit") if "y-offset" in head else None,
           "z_unit": head.get("z-unit", ""), "scanspeed": float(head["scanspeed"]) if "scanspeed" in head else None}
    if out["nx"] < 2 or out["ny"] < 2 or not (out["x_length"] > 0 and out["y_length"] > 0):
        raise ValueError(f"{name} 的表头：像素数或尺寸不合理（{out['nx']} × {out['ny']}，{out['x_length']} × {out['y_length']} m）")
    return out


def write_asc(path, array, channel, direction, x_length, y_length, x_offset=0.0, y_offset=0.0, z_unit="V", scanspeed=1000.0, date="2000-01-01T00:00:00"):
    """按同样的表头格式写一幅 .asc（造合成的测试文件用）。数字写 9 位有效数字，与样例一致。"""
    a = np.asarray(array, float)
    if direction not in ("fwd", "bwd"):
        raise ValueError("direction 应当是 fwd 或 bwd")
    lines = ["# Daisy frame view snapshot", f"# {date}", f"# display:   channel {channel} {direction}", f"# x-pixels:  {a.shape[1]}", f"# y-pixels:  {a.shape[0]}",
             f"# x-length:  {x_length:.9g}", f"# y-length:  {y_length:.9g}", f"# x-offset:  {x_offset:.9g}", f"# y-offset:  {y_offset:.9g}",
             "# x-unit:    m", "# y-unit:    m", f"# z-unit:    {z_unit}", f"# scanspeed: {scanspeed:.9g}", f"# {START}"]
    lines += ["  ".join(f"{v:.9g}" for v in row) for row in a]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- 参数快照
def read_parameters(path):
    """读参数快照。返回 {键: 值的原文}（不换算；换算用 parameter）。同一个键出现两次时留第一次的。"""
    out = {}
    for line in Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        out.setdefault(key.strip(), value.strip())
    if not out:
        raise ValueError(f"{Path(path).name} 里没有 '键: 值' 这样的行")
    return out


def parameter(params, key, required=True):
    """参数快照里的一个数，换成 SI 单位（长度 m、时间 s、频率 Hz；角度是度）。没有这个键：required 时报错，否则返回 None。"""
    if key not in params:
        if required:
            raise ValueError(f"参数文件里没有 {key!r}")
        return None
    words = params[key].split()
    try:
        value = float(words[0])
    except (IndexError, ValueError):
        raise ValueError(f"参数文件里 {key} = {params[key]!r}，开头不是数") from None
    unit = words[1] if len(words) > 1 else ""
    if unit and unit not in UNITS:
        raise ValueError(f"参数文件里 {key} = {params[key]!r}：不认识的单位 {unit!r}")
    return value * UNITS.get(unit, 1.0)


def acquisition(params):
    """分析要用的采集参数（SI 单位）。读不到的项是 None；像素数和尺寸必须有。可选的项读不成数或者单位不认识时也是 None，
    键名记在 "not_parsed" 里（不因为一个用不上的参数让整个导入停下）。"""
    bad = []

    def get(key):
        try:
            return parameter(params, key, required=False)
        except ValueError:
            bad.append(key)
            return None

    out = {"columns": int(parameter(params, "Scan Columns")), "lines": int(parameter(params, "Scan Lines")),
           "range_x_m": parameter(params, "Scan Range X"), "range_y_m": parameter(params, "Scan Range Y"),
           "pixel_m": get("Pixel Size"), "offset_x_m": get("Scan Offset X"), "offset_y_m": get("Scan Offset Y"), "rotation_deg": get("Scan Rotation"),
           "sample_time_s": get("Sample Time"), "line_frequency_Hz": get("Line Frequency"), "frame_time_s": get("Frame Time"), "scan_speed_m_per_s": get("Scan Speed"),
           "excitation_frequency_Hz": get("Excitation Frequency"), "piezo_temperature_K": get("Piezo Temperature"),
           "use_sensor_position": params.get("Use Sensor Position"), "date": params.get("Date"), "software_version": params.get("Daisy Version")}
    if bad:
        out["not_parsed"] = bad
    return out


def saved_folder(params):
    """参数快照里记的保存位置的文件夹名（Scan_414 的是 "08_c2.79K_20nm_50uW"；温度写在这里）。没有就返回 None。
    "Written to" 记的是参数文件自己的完整路径，所以取倒数第二级（最后一级是文件名）；最后一级不像文件名时就取它。
    只取这一级：完整的路径里有实验室电脑的用户名，不往下传。"""
    written = params.get("Written to")
    if not written:
        return None
    parts = [p for p in re.split(r"[\\/]", written) if p]
    if len(parts) >= 2 and re.search(r"\.[A-Za-z0-9]{1,5}$", parts[-1]) and PARAMETER_NAME.match(parts[-1]):
        return parts[-2]
    return parts[-1] if parts else None


def write_parameters(path, values):
    """按 `键:   值` 的格式写一个参数快照（造合成的测试文件用）。values 是 {键: 值的原文}。"""
    lines = ["Daisy Parameter Snapshot", ""] + [f"{key + ':':<32}{value}" for key, value in values.items()]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- 在文件夹里找出各幅扫描
def find_scans(root):
    """在 root 下面（含子文件夹）找出各幅扫描：同一个文件夹里、同一个名字（stem）的 .asc 和参数文件算一幅。

    返回按 (文件夹, 名字) 排序的列表，每项 {"folder": Path, "stem": 名字, "frames": {(通道, 方向): Path}, "parameters": Path 或 None}。
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} 不是文件夹")
    found = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        m = FRAME_NAME.match(path.name)
        if m:
            item = found.setdefault((path.parent, m["stem"]), {"folder": path.parent, "stem": m["stem"], "frames": {}, "parameters": None})
            item["frames"][(m["channel"], m["direction"].lower())] = path
            continue
        m = PARAMETER_NAME.match(path.name)
        if m:
            found.setdefault((path.parent, m["stem"]), {"folder": path.parent, "stem": m["stem"], "frames": {}, "parameters": None})["parameters"] = path
    scans = [found[key] for key in sorted(found, key=lambda k: (str(k[0]), k[1])) if found[key]["frames"]]
    if not scans:
        raise FileNotFoundError(f"{root} 下面没有 '<名字>-<通道>-fwd.asc' 这样的文件")
    return scans


def folder_temperature(name, pattern):
    """从文件夹名里按正则取温度（第一个括号里的数）。取不出来就报错，不猜。"""
    m = re.search(pattern, name)
    if not m or not m.groups():
        raise ValueError(f"文件夹名 {name!r} 里按 {pattern!r} 找不到温度：请改 import.yaml 的 temperature.pattern，或者在 temperature.values 里逐个写")
    try:
        return float(m.group(1))
    except ValueError:
        raise ValueError(f"文件夹名 {name!r} 里按 {pattern!r} 取到的 {m.group(1)!r} 不是数") from None

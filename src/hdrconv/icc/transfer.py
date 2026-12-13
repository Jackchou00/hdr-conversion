import struct
from pathlib import Path
from typing import Any

import numpy as np

from ._profile import decode_tags, s15f16


def _u16(data: bytes, offset: int) -> int:
    return struct.unpack_from(">H", data, offset)[0]


def _parse_curv(data: bytes, offset: int, size: int) -> dict[str, Any]:
    count = struct.unpack_from(">I", data, offset + 8)[0]
    if count == 1:
        return {"type": "curv", "count": 1, "gamma": _u16(data, offset + 12) / 256.0}
    values = [_u16(data, offset + 12 + i * 2) / 65535.0 for i in range(count)]
    return {"type": "curv", "count": count, "values": values}


def _parse_para(data: bytes, offset: int, size: int) -> dict[str, Any]:
    func_type = _u16(data, offset + 8)
    param_counts = {0: 1, 1: 3, 2: 4, 3: 5, 4: 7}
    count = param_counts.get(func_type, 0)
    params = [s15f16(data, offset + 12 + index * 4) for index in range(count)]
    return {"type": "para", "function_type": func_type, "params": params}


def decode_icc(icc_source: bytes | str | Path) -> dict[str, Any]:
    return decode_tags(icc_source, {b"curv": _parse_curv, b"para": _parse_para})


def _linearize_array_with_icc_para(trc_dict, img_array):
    if trc_dict.get("type") != "para":
        raise ValueError("function only handles type 'para'")
    func_type = trc_dict["function_type"]
    params = trc_dict["params"]
    X = np.asarray(img_array, dtype=np.float32)

    if func_type == 0:
        return np.power(np.maximum(X, 0), params[0])
    elif func_type == 1:
        g, a, b = params[:3]
        base = a * X + b
        return np.where(base >= 0, np.power(np.maximum(base, 0), g), 0.0)
    elif func_type == 2:
        g, a, b, c = params[:4]
        base = a * X + b
        return np.where(base >= 0, np.power(np.maximum(base, 0), g) + c, c)
    elif func_type == 3:
        g, a, b, c, d = params[:5]
        return np.where(X >= d, np.power(np.maximum(a * X + b, 0), g), c * X)
    elif func_type == 4:
        g, a, b, c, d, e, f = params[:7]
        return np.where(X >= d, np.power(np.maximum(a * X + b, 0), g) + e, c * X + f)
    else:
        raise ValueError(f"unsupported function_type: {func_type}")


def _linearize_array_with_icc_curv(trc_dict, img_array):
    if trc_dict.get("type") != "curv":
        raise ValueError("function only handles type 'curv'")
    count = trc_dict["count"]
    X = np.asarray(img_array, dtype=np.float32)

    if count == 0:
        return X
    elif count == 1:
        return np.power(np.maximum(X, 0), trc_dict["gamma"])
    else:
        values = trc_dict["values"]
        xp = np.linspace(0.0, 1.0, count)
        yp = np.array(values, dtype=np.float32)
        return np.interp(X, xp, yp).astype(np.float32)


def linearize_array_with_icc(
    icc_file: bytes | str | Path, img_array: np.ndarray
) -> np.ndarray:
    """Apply the first usable ICC tone curve (red, green, then blue) to all channels.

    This assumes a shared curve and returns linear float32 samples.
    """
    tag_data = decode_icc(icc_file)["tag_data"]
    errors = []
    for sig in ("rTRC", "gTRC", "bTRC"):
        if sig not in tag_data:
            errors.append(f"{sig}: tag missing")
            continue
        trc = tag_data[sig]
        if trc is None:
            errors.append(f"{sig}: unsupported TRC type")
            continue
        if trc.get("type") == "para":
            return _linearize_array_with_icc_para(trc, img_array)
        elif trc.get("type") == "curv":
            return _linearize_array_with_icc_curv(trc, img_array)
        else:
            errors.append(f"{sig}: unsupported TRC type '{trc.get('type')}'")
    raise ValueError("no usable TRC tag in ICC profile ({})".format("; ".join(errors)))

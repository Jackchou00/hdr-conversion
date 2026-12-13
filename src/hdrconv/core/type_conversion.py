"""Convert normalised float32 samples to and from integer codes, rounding ties to even."""

from __future__ import annotations

import numpy as np


def _validate_float01(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.dtype != np.float32:
        raise TypeError(f"expected float32 array, got {arr.dtype}")
    if arr.size == 0:
        return arr
    if not np.isfinite(arr).all():
        raise ValueError("input contains NaN or Inf")
    lo, hi = arr.min(), arr.max()
    if lo < 0.0 or hi > 1.0:
        raise ValueError(f"input range [{lo}, {hi}] outside [0, 1]")
    return arr


def _validate_bitdepth(bitdepth: int) -> int:
    if not isinstance(bitdepth, (int, np.integer)):
        raise TypeError(f"bitdepth must be an integer, got {type(bitdepth).__name__}")
    bitdepth = int(bitdepth)
    if not 1 <= bitdepth <= 16:
        raise ValueError(f"bitdepth must be in [1, 16], got {bitdepth}")
    return bitdepth


def float32_to_uint8(arr: np.ndarray) -> np.ndarray:
    """Quantize float32 samples in ``[0, 1]`` to uint8 codes."""
    arr = _validate_float01(arr)
    return np.rint(arr * np.float32(255.0)).astype(np.uint8)


def uint8_to_float32(arr: np.ndarray) -> np.ndarray:
    """Convert uint8 codes to float32 samples in ``[0, 1]``."""
    arr = np.asarray(arr)
    if arr.dtype != np.uint8:
        raise TypeError(f"expected uint8 array, got {arr.dtype}")
    return arr.astype(np.float32) / np.float32(255.0)


def float32_to_uint16(arr: np.ndarray, bitdepth: int) -> np.ndarray:
    """Quantize float32 samples in ``[0, 1]`` to ``bitdepth``-bit uint16 codes."""
    bitdepth = _validate_bitdepth(bitdepth)
    arr = _validate_float01(arr)
    max_val = np.float32((1 << bitdepth) - 1)
    return np.rint(arr * max_val).astype(np.uint16)


def uint16_to_float32(arr: np.ndarray, bitdepth: int) -> np.ndarray:
    """Convert ``bitdepth``-bit uint16 codes to float32 samples in ``[0, 1]``.

    Higher bits than ``bitdepth`` are masked out.
    """
    bitdepth = _validate_bitdepth(bitdepth)
    arr = np.asarray(arr)
    if arr.dtype != np.uint16:
        raise TypeError(f"expected uint16 array, got {arr.dtype}")
    if bitdepth < 16:
        arr = arr & np.uint16((1 << bitdepth) - 1)
    return arr.astype(np.float32) / np.float32((1 << bitdepth) - 1)


def samples_to_float32(arr: np.ndarray, bit_depth: int | None = None) -> np.ndarray:
    """Normalise uint8, uint16 or float samples to float32 in ``[0, 1]``.

    Only uint16 requires an explicit bit depth. Float samples are clipped.
    """
    arr = np.asarray(arr)
    if arr.dtype == np.uint8:
        return uint8_to_float32(arr)
    if arr.dtype == np.uint16:
        if bit_depth is None:
            raise ValueError("bit_depth is required for uint16 samples")
        return uint16_to_float32(arr, bit_depth)
    if np.issubdtype(arr.dtype, np.floating):
        return np.clip(np.asarray(arr, dtype=np.float32), 0.0, 1.0)
    raise TypeError(f"unsupported sample dtype: {arr.dtype}")


__all__ = [
    "float32_to_uint8",
    "float32_to_uint16",
    "samples_to_float32",
    "uint8_to_float32",
    "uint16_to_float32",
]

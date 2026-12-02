"""Strict, deterministic conversions between float32 and integer samples.

The conventions here are intentionally narrow:

- float32 samples are always in ``[0, 1]``, finite, and exactly ``float32``;
- integer samples are ``uint8`` or ``uint16`` with an explicit bit depth;
- quantization uses ``numpy.rint`` (round-half-to-even).

These helpers are shared by the conversion and I/O layers so that rounding,
clipping and validation behave the same everywhere.
"""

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
    if arr.size == 0:
        return arr.astype(np.uint8)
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
    if arr.size == 0:
        return arr.astype(np.uint16)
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


__all__ = [
    "float32_to_uint8",
    "float32_to_uint16",
    "uint8_to_float32",
    "uint16_to_float32",
]

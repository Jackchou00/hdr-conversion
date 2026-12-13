"""Shared gainmap metadata conversions."""

from __future__ import annotations

import numpy as np

from hdrconv.core.types import ChannelValues


def as_triplet(values: ChannelValues, field_name: str) -> np.ndarray:
    """Broadcast a one- or three-value metadata field to three float32 values."""
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if arr.size == 1:
        return np.repeat(arr, 3)
    if arr.size == 3:
        return arr
    raise ValueError(
        f"invalid metadata field {field_name!r}: expected 1 or 3 values, got {arr.size}"
    )


__all__ = ["as_triplet"]

"""Image array with explicit color and sample metadata."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

import colour
import numpy as np

from .type_conversion import uint16_to_float32, uint8_to_float32

_REFERENCE_WHITE_NITS = 203.0

_PRIMARY_TO_COLOURSPACE = {
    "srgb_709": "sRGB",
    "p3_d65": "Display P3",
    "bt2020": "ITU-R BT.2020",
}

_EOTF_NAMES = {
    "srgb": "sRGB",
    "pq": "ITU-R BT.2100 PQ",
    "hlg": "ITU-R BT.2100 HLG",
}


class Primaries(StrEnum):
    SRGB_709 = "srgb_709"
    P3_D65 = "p3_d65"
    BT2020 = "bt2020"


class Transfer(StrEnum):
    LINEAR = "linear"
    SRGB = "srgb"
    PQ = "pq"
    HLG = "hlg"


class Usage(StrEnum):
    SDR = "sdr"
    HDR = "hdr"
    GAINMAP = "gainmap"


@dataclass(frozen=True, slots=True, kw_only=True)
class Image:
    """Array plus the metadata needed to interpret its samples."""

    data: np.ndarray
    usage: Usage
    bit_depth: int | None = None
    primaries: Primaries | None = None
    transfer: Transfer = Transfer.LINEAR
    icc_profile: bytes | None = None

    def __post_init__(self) -> None:
        data = np.asarray(self.data)
        object.__setattr__(self, "data", data)

        if self.bit_depth is not None:
            if not isinstance(self.bit_depth, (int, np.integer)):
                raise TypeError("bit_depth must be an integer or None")
            if not 1 <= int(self.bit_depth) <= 16:
                raise ValueError("bit_depth must be in [1, 16]")
        elif data.ndim > 0 and np.issubdtype(data.dtype, np.integer):
            raise ValueError("bit_depth is required for integer samples")

    def as_colourspace(self) -> Any | None:
        if self.primaries is None:
            return None
        return colour.RGB_COLOURSPACES[_PRIMARY_TO_COLOURSPACE[self.primaries.value]]

    def to_linear(self) -> Image:
        data = self.data
        if np.issubdtype(data.dtype, np.integer):
            if data.dtype == np.uint8:
                values = uint8_to_float32(data)
            elif data.dtype == np.uint16 and self.bit_depth is not None:
                values = uint16_to_float32(data, self.bit_depth)
            else:
                raise TypeError("integer samples need uint8 or uint16 with bit_depth")
        else:
            values = np.asarray(data, dtype=np.float32)

        if self.transfer is Transfer.LINEAR:
            return replace(self, data=values, transfer=Transfer.LINEAR)

        linear = colour.eotf(values, _EOTF_NAMES[self.transfer.value]).astype(
            np.float32
        )
        if self.transfer in (Transfer.PQ, Transfer.HLG):
            linear /= np.float32(_REFERENCE_WHITE_NITS)
        return replace(self, data=linear, transfer=Transfer.LINEAR)

    def to_transfer(self, transfer: Transfer) -> Image:
        linear = self.to_linear()
        if transfer is Transfer.LINEAR:
            return linear

        values = linear.data
        if transfer in (Transfer.PQ, Transfer.HLG):
            values = values * np.float32(_REFERENCE_WHITE_NITS)
        encoded = colour.eotf_inverse(values, _EOTF_NAMES[transfer.value]).astype(
            np.float32
        )
        return replace(linear, data=encoded, transfer=transfer)

    def to_primaries(self, primaries: Primaries) -> Image:
        if self.transfer is not Transfer.LINEAR:
            raise ValueError("primaries conversion requires linear samples")
        if self.primaries is primaries:
            return self
        if self.primaries is None:
            raise ValueError("source primaries are unknown")

        source = colour.RGB_COLOURSPACES[_PRIMARY_TO_COLOURSPACE[self.primaries.value]]
        target = colour.RGB_COLOURSPACES[_PRIMARY_TO_COLOURSPACE[primaries.value]]
        matrix = colour.matrix_RGB_to_RGB(
            source, target, chromatic_adaptation_transform=None
        )
        data = np.tensordot(
            np.asarray(self.data, dtype=np.float32),
            matrix.T,
            axes=([-1], [0]),
        ).astype(np.float32, copy=False)
        return replace(self, data=data, primaries=primaries)


__all__ = ["Image", "Primaries", "Transfer", "Usage"]

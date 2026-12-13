"""Calibrated colour image with explicit transfer and primaries."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

import colour
import numpy as np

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


@dataclass(frozen=True, slots=True, kw_only=True)
class ColourImage:
    """Floating-point samples with a transfer function and optional primaries.

    The source ICC stays on EncodedImage because colour transforms can invalidate it.
    """

    data: np.ndarray
    transfer: Transfer
    primaries: Primaries | None = None

    def __post_init__(self) -> None:
        data = np.asarray(self.data)
        if not np.issubdtype(data.dtype, np.floating):
            raise TypeError(
                "ColourImage samples must be floating point; use EncodedImage "
                "for integer/file samples and resolve it first."
            )
        object.__setattr__(self, "data", data)

    def as_colourspace(self) -> Any | None:
        if self.primaries is None:
            return None
        return colour.RGB_COLOURSPACES[_PRIMARY_TO_COLOURSPACE[self.primaries.value]]

    def to_linear(self) -> ColourImage:
        """Decode the transfer function, returning linear-light samples.

        PQ and HLG values are scaled so that ``1.0`` corresponds to the
        library's 203-nit reference white.
        """
        values = np.asarray(self.data, dtype=np.float32)
        if self.transfer is Transfer.LINEAR:
            return replace(self, data=values, transfer=Transfer.LINEAR)

        linear = colour.eotf(values, _EOTF_NAMES[self.transfer.value]).astype(
            np.float32
        )
        if self.transfer in (Transfer.PQ, Transfer.HLG):
            linear /= np.float32(_REFERENCE_WHITE_NITS)
        return replace(self, data=linear, transfer=Transfer.LINEAR)

    def to_transfer(self, transfer: Transfer) -> ColourImage:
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

    def to_primaries(self, primaries: Primaries) -> ColourImage:
        """Convert primaries through linear values, restoring the transfer."""
        if self.primaries is primaries:
            return self
        source = self.as_colourspace()
        if source is None:
            raise ValueError("source primaries are unknown")
        target = colour.RGB_COLOURSPACES[_PRIMARY_TO_COLOURSPACE[primaries.value]]
        linear = self.to_linear()
        matrix = colour.matrix_RGB_to_RGB(
            source, target, chromatic_adaptation_transform=None
        )
        data = np.tensordot(linear.data, matrix.T, axes=([-1], [0])).astype(
            np.float32, copy=False
        )
        converted = replace(linear, data=data, primaries=primaries)
        return (
            converted
            if self.transfer is Transfer.LINEAR
            else converted.to_transfer(self.transfer)
        )

    def scale(self, factor: float) -> ColourImage:
        """Scale luminance by ``factor``, preserving transfer and primaries.

        The scaling is applied in linear light. For PQ/HLG sources the linear
        samples are normalised so that ``1.0`` is the 203-nit reference white,
        so ``factor`` is relative to that reference.
        """
        linear = self.to_linear()
        data = (linear.data * np.float32(factor)).astype(np.float32, copy=False)
        scaled = replace(linear, data=data)
        if self.transfer is Transfer.LINEAR:
            return scaled
        return scaled.to_transfer(self.transfer)


__all__ = ["ColourImage", "Primaries", "Transfer"]

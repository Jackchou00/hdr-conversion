"""Coded images, gainmap planes and file metadata."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NotRequired, TypedDict, Union

import numpy as np

from .type_conversion import samples_to_float32

ChannelValues = Union[tuple[float], tuple[float, float, float]]

#: Adobe Gain Map 1.0 / ISO 21496-1 default for the SDR/HDR offsets.
DEFAULT_GAINMAP_OFFSET = 1.0 / 64.0


def _validate_bit_depth(data: np.ndarray, bit_depth: int | None) -> int | None:
    if bit_depth is not None:
        if not isinstance(bit_depth, (int, np.integer)):
            raise TypeError("bit_depth must be an integer or None")
        bit_depth = int(bit_depth)
        if not 1 <= bit_depth <= 16:
            raise ValueError("bit_depth must be in [1, 16]")

    if not np.issubdtype(data.dtype, np.integer):
        return bit_depth

    if data.dtype not in (np.uint8, np.uint16):
        raise TypeError(f"integer samples must be uint8 or uint16, got {data.dtype}")
    if bit_depth is None:
        raise ValueError("bit_depth is required for integer samples")
    return bit_depth


def _channel_tuple(values: object, field_name: str) -> tuple[float, ...]:
    if isinstance(values, (int, float, np.integer, np.floating)):
        seq = (float(values),)
    else:
        seq = tuple(float(v) for v in values)  # type: ignore[arg-type]

    if len(seq) not in (1, 3):
        raise ValueError(f"{field_name} must contain 1 or 3 values, got {len(seq)}.")
    if not all(math.isfinite(v) for v in seq):
        raise ValueError(f"{field_name} must contain finite values.")
    return seq


@dataclass(frozen=True, slots=True, kw_only=True)
class EncodedImage:
    """Coded samples with an optional ICC profile.

    Integer samples require a bit depth. Floats are normalised to [0, 1].
    """

    data: np.ndarray
    bit_depth: int | None = None
    icc_profile: bytes | None = None

    def __post_init__(self) -> None:
        data = np.asarray(self.data)
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "bit_depth", _validate_bit_depth(data, self.bit_depth))

    def normalized(self) -> np.ndarray:
        """Return float32 samples normalised to ``[0, 1]``."""
        return samples_to_float32(self.data, self.bit_depth)


@dataclass(frozen=True, slots=True, kw_only=True)
class GainmapPlane:
    """Gain codes whose mapping to log2 gain is defined by GainmapMetadata."""

    data: np.ndarray
    bit_depth: int | None = None

    def __post_init__(self) -> None:
        data = np.asarray(self.data)
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "bit_depth", _validate_bit_depth(data, self.bit_depth))
        if data.ndim == 2:
            return
        if data.ndim == 3 and data.shape[2] in (1, 3):
            return
        raise ValueError(
            "gainmap samples must have shape (H, W), (H, W, 1) or (H, W, 3)"
        )

    @property
    def channels(self) -> int:
        if self.data.ndim == 2:
            return 1
        return int(self.data.shape[2])

    def normalized(self) -> np.ndarray:
        """Return float32 gainmap codes normalised to ``[0, 1]``."""
        return samples_to_float32(self.data, self.bit_depth)


@dataclass(frozen=True, slots=True, kw_only=True)
class GainmapMetadata:
    """ISO 21496-1 metadata with one or three values per channel field.

    ``channels`` counts stored values; ``is_multichannel`` signals the file format.
    """

    minimum_version: int = 0
    writer_version: int = 0
    baseline_hdr_headroom: float = 0.0
    alternate_hdr_headroom: float = 0.0
    is_multichannel: bool = False
    use_base_colour_space: bool = True
    gainmap_min: ChannelValues = (0.0,)
    gainmap_max: ChannelValues = (1.0,)
    gainmap_gamma: ChannelValues = (1.0,)
    baseline_offset: ChannelValues = (DEFAULT_GAINMAP_OFFSET,)
    alternate_offset: ChannelValues = (DEFAULT_GAINMAP_OFFSET,)

    def __post_init__(self) -> None:
        channel_fields = (
            "gainmap_min",
            "gainmap_max",
            "gainmap_gamma",
            "baseline_offset",
            "alternate_offset",
        )
        lengths: set[int] = set()
        for name in channel_fields:
            seq = _channel_tuple(getattr(self, name), name)
            object.__setattr__(self, name, seq)
            lengths.add(len(seq))

        if len(lengths) != 1:
            raise ValueError(
                "all channel-valued metadata fields must use the same "
                f"cardinality, got lengths {sorted(lengths)}"
            )

        if any(value <= 0.0 for value in self.gainmap_gamma):
            raise ValueError("gainmap_gamma values must be positive")

        for name in ("baseline_hdr_headroom", "alternate_hdr_headroom"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, value)

        for name in ("minimum_version", "writer_version"):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
            object.__setattr__(self, name, int(value))

    @property
    def channels(self) -> int:
        return len(self.gainmap_min)


@dataclass(frozen=True, slots=True, kw_only=True)
class GainmapPayload:
    """File-level ISO 21496-1 payload: two coded streams plus metadata.

    Samples may be float when the encoder has not quantised yet; file writers
    quantise them to the container's bit depth.

    ``gainmap_icc`` is the ICC profile carried by the gainmap stream. Per ISO
    21496-1 it describes the alternate (HDR) image when
    ``metadata.use_base_colour_space`` is false; it never describes the
    gainmap samples themselves.
    """

    baseline: EncodedImage
    gainmap: GainmapPlane
    metadata: GainmapMetadata
    gainmap_icc: bytes | None = None

    def __post_init__(self) -> None:
        if self.metadata.is_multichannel and self.gainmap.channels != 3:
            raise ValueError(
                "metadata.is_multichannel requires a 3-channel gainmap plane"
            )


class AppleHeicData(TypedDict):
    """Apple HEIC samples and peak brightness multiplier.

    The base is uint8 RGB. The uint8 gainmap has shape (H, W) or (H, W, 1)
    and may have lower resolution. The optional ICC describes the base.
    """

    base: np.ndarray
    gainmap: np.ndarray
    headroom: float
    icc_profile: NotRequired[bytes | None]


__all__ = [
    "AppleHeicData",
    "ChannelValues",
    "DEFAULT_GAINMAP_OFFSET",
    "EncodedImage",
    "GainmapMetadata",
    "GainmapPayload",
    "GainmapPlane",
]

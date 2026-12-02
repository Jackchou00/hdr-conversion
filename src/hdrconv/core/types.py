"""Core data structures for HDR conversion.

This module contains the TypedDict-based structures used across the library.
"""

from __future__ import annotations

from typing import NotRequired, TypedDict, Union

import numpy as np

ChannelValues = Union[tuple[float], tuple[float, float, float]]


class GainmapMetadata(TypedDict, total=False):
    """ISO 21496-1 Gainmap metadata structure.

    Contains transformation parameters for converting between baseline
    and alternate representations as defined in ISO 21496-1.

    Attributes:
        minimum_version: Minimum decoder version required. Should be 0.
        writer_version: Version of the encoder that created the metadata.
        baseline_hdr_headroom: HDR headroom of baseline image in log2 stops,
            typically 0.0 for an SDR baseline.
        alternate_hdr_headroom: HDR headroom of alternate image in log2 stops
            (e.g., log2(4.5) ~= 2.17 for a 4.5x linear headroom).
        is_multichannel: True if gainmap has separate RGB channels, False for single channel.
        use_base_colour_space: True to compute in baseline color space, False for alternate.
        gainmap_min: Minimum gainmap values, tuple of 1 or 3 floats.
        gainmap_max: Maximum gainmap values, tuple of 1 or 3 floats.
        gainmap_gamma: Gamma values for gainmap decoding, tuple of 1 or 3 floats.
        baseline_offset: Offset added to baseline before multiplication, tuple of 1 or 3 floats.
        alternate_offset: Offset subtracted from result, tuple of 1 or 3 floats.

    """

    # Version information
    minimum_version: int
    writer_version: int

    # HDR headroom values
    baseline_hdr_headroom: float
    alternate_hdr_headroom: float

    # Channel configuration
    is_multichannel: bool
    use_base_colour_space: bool

    # Gainmap transformation parameters
    gainmap_min: ChannelValues
    gainmap_max: ChannelValues
    gainmap_gamma: ChannelValues

    # Offset parameters
    baseline_offset: ChannelValues
    alternate_offset: ChannelValues


class GainmapImage(TypedDict):
    """ISO 21496-1 Gainmap image structure.

    Contains the baseline image, gainmap, and metadata.

    Attributes:
        baseline: numpy array, shape (H, W, 3).
        gainmap: numpy array, shape (H, W, 3) or (H, W, 1).
        metadata: GainmapMetadata dict containing transformation parameters.
        baseline_icc: Optional ICC profile bytes for baseline image color space.
        gainmap_icc: Optional ICC profile bytes for gainmap color space.
        baseline_bit_depth: Optional integer sample bit depth read from the source file.
        gainmap_bit_depth: Optional integer sample bit depth read from the source file.
    """

    baseline: np.ndarray
    gainmap: np.ndarray
    metadata: GainmapMetadata
    baseline_icc: bytes | None
    gainmap_icc: bytes | None
    baseline_bit_depth: NotRequired[int]
    gainmap_bit_depth: NotRequired[int]


class AppleHeicData(TypedDict):
    """Apple HEIC HDR image data structure.

    Contains the base (SDR) image, single-channel gainmap, and headroom value
    used by Apple's proprietary HDR gain map format in iPhone photos.

    The HDR reconstruction formula is:
        hdr_rgb = sdr_rgb * (1.0 + (headroom - 1.0) * gainmap)

    Attributes:
        base: numpy image array, uint8, shape (H, W, 3), range [0, 255].
        gainmap: numpy array, uint8, shape (H, W, 1), range [0, 255].
        headroom: Peak luminance headroom value, typically 2.0-8.0.
            Represents the maximum brightness multiplier for HDR highlights.
        icc_profile: Optional ICC profile bytes for the base image color space.

    See Also:
        - `read_apple_heic`: Read AppleHeicData from HEIC file.
        - `apple_heic_to_hdr`: Convert AppleHeicData to linear Image.
    """

    base: np.ndarray
    gainmap: np.ndarray
    headroom: float
    icc_profile: NotRequired[bytes | None]

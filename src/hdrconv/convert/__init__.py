"""Resolve colour spaces and convert between gainmaps and linear HDR."""

from hdrconv.convert.apple import apple_heic_to_hdr
from hdrconv.convert.gainmap import gainmap_to_hdr, hdr_to_gainmap
from hdrconv.convert.resolve import (
    AlternateColourPolicy,
    ColourSpace,
    InferencePolicy,
    ResolvedGainmap,
    resolve_colour_image,
    resolve_gainmap,
)

__all__ = [
    "AlternateColourPolicy",
    "ColourSpace",
    "InferencePolicy",
    "ResolvedGainmap",
    "apple_heic_to_hdr",
    "gainmap_to_hdr",
    "hdr_to_gainmap",
    "resolve_colour_image",
    "resolve_gainmap",
]

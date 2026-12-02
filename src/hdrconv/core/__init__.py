"""Core data types and strict sample conversions for HDR conversion.

This module contains the TypedDict-based structures shared across the library
for representing HDR images, gainmaps, and associated metadata, plus strict
helpers for converting between float32 and integer samples.

Public Types:
    - `Image`: Array with explicit color and sample metadata
    - `GainmapImage`: ISO 21496-1 gainmap container
    - `GainmapMetadata`: Gainmap transformation parameters
    - `HDRImage`: Linear or transfer-encoded HDR image
    - `AppleHeicData`: Apple HEIC gainmap container

Sample conversions:
    - `float32_to_uint8` / `uint8_to_float32`
    - `float32_to_uint16` / `uint16_to_float32`
"""

from .image import Image, Primaries, Transfer, Usage
from .type_conversion import (
    float32_to_uint8,
    float32_to_uint16,
    uint8_to_float32,
    uint16_to_float32,
)
from .types import AppleHeicData, GainmapImage, GainmapMetadata, HDRImage

__all__ = [
    "AppleHeicData",
    "GainmapImage",
    "GainmapMetadata",
    "HDRImage",
    "Image",
    "Primaries",
    "Transfer",
    "Usage",
    "float32_to_uint8",
    "float32_to_uint16",
    "uint8_to_float32",
    "uint16_to_float32",
]

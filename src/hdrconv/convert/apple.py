"""Reconstruct linear HDR from Apple's 8-bit HEIC gainmap format."""

import numpy as np
from PIL import Image

from hdrconv.core import (
    AppleHeicData,
    ColourImage,
    Primaries,
    Transfer,
    uint8_to_float32,
)


def apple_heic_to_hdr(data: AppleHeicData) -> ColourImage:
    """Apply a bicubically resized Rec. 709 gainmap to an sRGB-encoded P3 base."""
    base = data["base"]
    gainmap = data["gainmap"]
    if base is None or gainmap is None:
        raise ValueError("Both base_image and gain_map must be provided.")
    if gainmap.ndim == 3 and gainmap.shape[-1] == 1:
        gainmap = gainmap[..., 0]

    resized = Image.fromarray(gainmap).resize(
        (base.shape[1], base.shape[0]), Image.Resampling.BICUBIC
    )
    gain = uint8_to_float32(np.asarray(resized))
    linear_gain = np.where(
        gain <= 0.08145, gain / 4.5, np.power((gain + 0.099) / 1.099, 1 / 0.45)
    )
    rgb = uint8_to_float32(base)
    linear_rgb = np.where(
        rgb <= 0.04045, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4)
    )
    return ColourImage(
        data=linear_rgb * (1.0 + (data["headroom"] - 1.0) * linear_gain[..., None]),
        transfer=Transfer.LINEAR,
        primaries=Primaries.P3_D65,
    )

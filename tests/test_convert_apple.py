import colour
import numpy as np
import pytest

from hdrconv.convert.apple import apple_heic_to_hdr


def test_srgb_matches_colour_eotf_across_range():
    # Probe every uint8 code value, which covers [0, 1] at the input
    # granularity the function actually receives.
    codes = np.arange(256, dtype=np.uint8)
    base = np.stack([codes] * 3, axis=-1)[np.newaxis, ...]  # (1, 256, 3)
    gainmap = np.zeros((1, 256), dtype=np.uint8)
    hdr = apple_heic_to_hdr({"base": base, "gainmap": gainmap, "headroom": 2.0})
    expected = colour.eotf(base / 255.0, "sRGB")
    np.testing.assert_allclose(hdr.data, expected, atol=1e-6)


@pytest.mark.parametrize("single_channel_axis", [False, True])
def test_rec709_gainmap_scales_linear_rgb(single_channel_axis):
    base = np.full((2, 3, 3), [255, 128, 32], dtype=np.uint8)
    codes = np.array([[0, 10, 64], [128, 192, 255]], dtype=np.uint8)
    gainmap = codes[..., None] if single_channel_axis else codes
    hdr = apple_heic_to_hdr({"base": base, "gainmap": gainmap, "headroom": 4.0})
    gain = colour.models.oetf_inverse_BT709(codes / 255.0)
    expected = colour.eotf(base / 255.0, "sRGB") * (1 + 3 * gain[..., None])
    np.testing.assert_allclose(hdr.data, expected, atol=1e-6)

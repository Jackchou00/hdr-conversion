import numpy as np
import pytest

import hdrconv.io.apple_heic as apple_heic_io
import hdrconv.io.ios_hdr_screenshot as ios_io
from hdrconv.io.apple_heic import (
    _heif_image_to_uint8_array,
    get_headroom,
)
from hdrconv.io.ios_hdr_screenshot import (
    _split_ids_into_groups,
    read_ios_hdr_screenshot,
)


class _FakeHeifImage:
    """Minimal stand-in for a pillow_heif image (mode/size/data/stride)."""

    def __init__(self, mode, size, data, stride):
        self.mode = mode
        self.size = size
        self.data = data
        self.stride = stride


def _make_16bit_fake(mode, channels, width=4, height=3, pad_samples=2):
    rng = np.random.default_rng(7)
    row_samples = width * channels
    padded = rng.integers(
        0, 65536, size=(height, row_samples + pad_samples), dtype=np.uint16
    )
    stride = (row_samples + pad_samples) * 2
    image = _FakeHeifImage(mode, (width, height), padded.tobytes(), stride)
    expected16 = padded[:, :row_samples]
    if channels > 1:
        expected16 = expected16.reshape(height, width, channels)
    return image, (expected16 >> 8).astype(np.uint8)


@pytest.mark.parametrize(
    ("mode", "channels"), [("RGB;16", 3), ("RGBA;16", 4), ("L;16", 1)]
)
def test_heif_16bit_downshifts_padded_rows(mode, channels):
    image, expected = _make_16bit_fake(mode, channels)
    np.testing.assert_array_equal(
        _heif_image_to_uint8_array(image), expected, strict=True
    )


def test_heif_unsupported_16bit_mode_raises():
    image = _FakeHeifImage("I;16", (2, 2), b"\x00" * 8, 4)
    with pytest.raises(ValueError, match="Unsupported HEIF image mode"):
        _heif_image_to_uint8_array(image)


def test_heif_8bit_ignores_row_padding():
    rng = np.random.default_rng(3)
    width, height, pad = 5, 4, 3
    padded = rng.integers(0, 256, size=(height, width * 3 + pad), dtype=np.uint8)
    image = _FakeHeifImage("RGB", (width, height), padded.tobytes(), width * 3 + pad)
    expected = padded[:, : width * 3].reshape(height, width, 3)
    np.testing.assert_array_equal(_heif_image_to_uint8_array(image), expected)


def _patch_exiftool(monkeypatch, metadata):
    class FakeHelper:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get_tags(self, file_path, tags):
            return [dict(metadata)]

    monkeypatch.setattr(apple_heic_io, "ExifToolHelper", FakeHelper)
    monkeypatch.setattr(apple_heic_io, "_check_exiftool_installed", lambda: None)


def test_get_headroom_makernote_preferred_falls_back_to_xmp(monkeypatch):
    _patch_exiftool(monkeypatch, {"XMP:HDRGainMapHeadroom": 4.0})
    assert get_headroom("dummy.heic", use_makernote=True) == pytest.approx(4.0)


def test_get_headroom_makernote_used_when_present(monkeypatch):
    _patch_exiftool(
        monkeypatch,
        {
            "XMP:HDRGainMapHeadroom": 4.0,
            "MakerNotes:HDRHeadroom": 1.5,
            "MakerNotes:HDRGain": 0.5,
        },
    )
    expected = 2.0 ** (-0.303 * 0.5 + 2.303)
    assert get_headroom("dummy.heic", use_makernote=True) == pytest.approx(expected)


def test_get_headroom_raises_when_no_metadata(monkeypatch):
    _patch_exiftool(monkeypatch, {})
    with pytest.raises(ValueError, match="Cannot extract HDR headroom"):
        get_headroom("dummy.heic", use_makernote=True)


def test_split_ids_into_groups():
    assert _split_ids_into_groups([1, 2, 3, 7, 8]) == [[1, 2, 3], [7, 8]]
    assert _split_ids_into_groups([1, 2, 3]) == [[1, 2, 3]]
    assert _split_ids_into_groups([]) == []


def test_single_group_error_names_group_sizes(monkeypatch, tmp_path):
    dummy = tmp_path / "dummy.heic"
    dummy.write_bytes(b"")
    monkeypatch.setattr(ios_io, "_check_dependencies", lambda: (True, []))
    monkeypatch.setattr(ios_io, "_get_hvc1_ids", lambda path: [1, 2, 3])
    with pytest.raises(ValueError, match=r"1 group\(s\) with sizes \[3\]"):
        read_ios_hdr_screenshot(str(dummy))

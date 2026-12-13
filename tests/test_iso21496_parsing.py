import shutil
import struct
import warnings

import numpy as np
import pytest

from hdrconv.io import iso21496
from hdrconv.io.iso21496 import (
    ISO21496_URN,
    ISO21496_URN_ALT,
    _align_uint16_to_bit_depth,
    _extract_icc,
    _parse_iso21496_metadata,
    _probe_video_item,
)

APP2 = 0xFFE2


def _metadata_body(channels: int = 1) -> bytes:
    """Build a raw ISO 21496-1 binary metadata block (no URN prefix)."""
    body = bytearray()
    flags = 0x80 if channels == 3 else 0x00
    body += struct.pack(">HHB", 0, 0, flags)
    body += struct.pack(">II", 0, 1)
    body += struct.pack(">II", 4, 1)
    for _ in range(channels):
        body += struct.pack(">iI", -1, 2)
        body += struct.pack(">iI", 5, 2)
        body += struct.pack(">II", 1, 1)
        body += struct.pack(">iI", 1, 64)
        body += struct.pack(">iI", 1, 64)
    return bytes(body)


# -----------------------------------------------------------------------------
# Null-less URN (confirmed #0)
# -----------------------------------------------------------------------------


def test_nullless_urn_with_leading_zero_metadata_byte_parses():
    meta = _parse_iso21496_metadata(ISO21496_URN_ALT + _metadata_body())
    assert meta.alternate_hdr_headroom == pytest.approx(4.0)
    assert meta.gainmap_min == (pytest.approx(-0.5),)


def test_nullless_urn_multichannel_parses():
    meta = _parse_iso21496_metadata(ISO21496_URN_ALT + _metadata_body(3))
    assert meta.is_multichannel is True
    assert meta.gainmap_max == (2.5, 2.5, 2.5)


def test_null_terminated_urn_still_parses():
    for channels in (1, 3):
        meta = _parse_iso21496_metadata(ISO21496_URN + _metadata_body(channels))
        assert meta.alternate_hdr_headroom == pytest.approx(4.0)


# -----------------------------------------------------------------------------
# Bit depth alignment (confirmed #6)
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("depth", [None, 16, 10])
def test_align_uint16_preserves_dark_codes_and_white(depth):
    samples = np.array([0, 832, 32768, 65535], dtype=np.uint16)
    expected = [0, 13, 512, 1023] if depth == 10 else samples.copy()
    np.testing.assert_array_equal(_align_uint16_to_bit_depth(samples, depth), expected)


# -----------------------------------------------------------------------------
# Zero-denominator rationals (confirmed #4)
# -----------------------------------------------------------------------------


def test_zero_denominator_gamma_fails_parse():
    body = bytearray(_metadata_body())
    # gamma rational of channel 0 sits at offset 5 + 16 + 16.
    body[37:45] = struct.pack(">II", 1, 0)
    with pytest.raises(ValueError):
        _parse_iso21496_metadata(ISO21496_URN + bytes(body))


# -----------------------------------------------------------------------------
# ffprobe/ffmpeg failures raise RuntimeError with diagnostics (confirmed #7)
# -----------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe not installed")
def test_probe_video_item_failure_raises_runtimeerror(tmp_path):
    garbage = tmp_path / "garbage.bin"
    garbage.write_bytes(b"not a video at all")
    with pytest.raises(RuntimeError, match="ffprobe failed"):
        _probe_video_item(str(garbage))


# -----------------------------------------------------------------------------
# ISOBMFF candidate errors surface in the final error (confirmed #5)
# -----------------------------------------------------------------------------


def test_isobmff_read_reports_candidate_errors(monkeypatch):
    monkeypatch.setattr(iso21496, "_check_mp4box_installed", lambda: None)
    monkeypatch.setattr(iso21496, "_check_ffmpeg_installed", lambda: None)
    monkeypatch.setattr(
        iso21496, "_parse_isobmff_structure", lambda filepath, temp_dir: {}
    )
    monkeypatch.setattr(
        iso21496, "_select_isobmff_tmap_items", lambda structure: [(3, 1, 2)]
    )

    def boom(filepath, item_id, temp_dir):
        raise RuntimeError("ffmpeg exploded: no codec")

    monkeypatch.setattr(iso21496, "_dump_isobmff_item_bytes", boom)

    with pytest.raises(RuntimeError, match="tmap item 3: ffmpeg exploded: no codec"):
        iso21496._read_21496_isobmff("dummy.avif")


# -----------------------------------------------------------------------------
# Incomplete ICC chunks (plausible #0)
# -----------------------------------------------------------------------------


def test_extract_icc_incomplete_chunks_warns_and_returns_none():
    seg1 = b"ICC_PROFILE\x00" + bytes([1, 3]) + b"chunk1"
    seg3 = b"ICC_PROFILE\x00" + bytes([3, 3]) + b"chunk3"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _extract_icc([(APP2, seg1), (APP2, seg3)])
    assert result is None
    assert any("Incomplete ICC profile" in str(w.message) for w in caught)


def test_extract_icc_reorders_chunks_by_sequence_number():
    seg1 = b"ICC_PROFILE\x00" + bytes([1, 2]) + b"chunk1"
    seg2 = b"ICC_PROFILE\x00" + bytes([2, 2]) + b"chunk2"
    assert _extract_icc([(APP2, seg2), (APP2, seg1)]) == b"chunk1chunk2"

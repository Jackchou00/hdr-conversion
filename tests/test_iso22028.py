import struct

import numpy as np
import pytest
from imagecodecs import avif_encode

from hdrconv.convert.resolve import resolve_colour_image
from hdrconv.core import ColourImage, Primaries, Transfer
from hdrconv.io.iso22028 import read_22028, write_22028


def _encode_avif(array, bits, primaries=9):
    return avif_encode(
        array,
        level=90,
        speed=8,
        bitspersample=bits,
        primaries=primaries,
        transfer=16,
        numthreads=-1,
    )


def _parse_nclx(avif_bytes):
    idx = avif_bytes.find(b"colrnclx")
    assert idx >= 0, "no nclx colr box found"
    return struct.unpack(">HHH", avif_bytes[idx + 8 : idx + 14])


@pytest.mark.parametrize("bits", [8, 10, 12])
def test_read_scales_white_by_actual_bit_depth(tmp_path, bits):
    max_code = (1 << bits) - 1
    dtype = np.uint8 if bits == 8 else np.uint16
    array = np.full((16, 16, 3), max_code, dtype=dtype)
    path = tmp_path / f"white_{bits}.avif"
    path.write_bytes(_encode_avif(array, bits))

    encoded = read_22028(str(path))
    img = resolve_colour_image(
        encoded, primaries=Primaries.BT2020, transfer=Transfer.PQ
    )

    np.testing.assert_allclose(img.data, 1.0, atol=0.01)


def test_write_tags_explicit_cicp(tmp_path):
    encoded = ColourImage(
        data=np.full((8, 8, 3), 0.5, dtype=np.float32),
        transfer=Transfer.PQ,
        primaries=Primaries.BT2020,
    )
    path = tmp_path / "out.avif"
    write_22028(encoded, path)

    primaries, transfer, matrix = _parse_nclx(path.read_bytes())
    assert (primaries, transfer, matrix) == (9, 16, 9)


def test_write_rounds_quantization(tmp_path, monkeypatch):
    captured = {}

    def fake_encode(array, **kwargs):
        captured["array"] = array
        return b"avif"

    monkeypatch.setattr("hdrconv.io.iso22028.avif_encode", fake_encode)
    # 0.2 * 1023 = 204.6 -> must round to 205, not truncate to 204.
    encoded = ColourImage(
        data=np.full((4, 4, 3), 0.2, dtype=np.float32),
        transfer=Transfer.PQ,
        primaries=Primaries.BT2020,
    )
    write_22028(encoded, tmp_path / "out.avif")

    assert captured["array"].dtype == np.uint16
    assert int(captured["array"][0, 0, 0]) == 205

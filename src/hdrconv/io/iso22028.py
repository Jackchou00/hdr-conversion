"""Read and write PQ-encoded ISO 22028 images."""

import inspect
import struct
import zlib
from pathlib import Path

import numpy as np
from imagecodecs import avif_decode, avif_encode, imread, png_encode, tiff_encode
from PIL import Image

from hdrconv.core import (
    ColourImage,
    EncodedImage,
    Primaries,
    Transfer,
    float32_to_uint8,
    float32_to_uint16,
)
from hdrconv.icc._builtin import builtin_icc

_PRIMARIES_TO_CODE = {
    Primaries.SRGB_709: 1,
    Primaries.P3_D65: 12,
    Primaries.BT2020: 9,
}
_PRIMARIES_TO_MATRIX = {
    Primaries.SRGB_709: 1,
    Primaries.P3_D65: 1,
    Primaries.BT2020: 9,
}
_PQ_TRANSFER_CODE = 16
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_MATRIX_IDENTITY = 0
_PNG_FULL_RANGE = 1

try:
    _AVIF_ENCODE_SUPPORTS_MATRIX = "matrix" in inspect.signature(avif_encode).parameters
except (TypeError, ValueError):  # pragma: no cover - signature not introspectable
    _AVIF_ENCODE_SUPPORTS_MATRIX = False


def _iter_boxes(data: bytes, start: int, end: int):
    """Yield (box_type, payload_start, payload_end) for ISOBMFF boxes in [start, end)."""
    pos = start
    while pos + 8 <= end:
        size = struct.unpack(">I", data[pos : pos + 4])[0]
        box_type = data[pos + 4 : pos + 8]
        header = 8
        if size == 1:
            if pos + 16 > end:
                return
            size = struct.unpack(">Q", data[pos + 8 : pos + 16])[0]
            header = 16
        elif size == 0:
            size = end - pos
        if size < header or pos + size > end:
            return
        yield box_type, pos + header, pos + size
        pos += size


def _find_ipco(avif_bytes: bytes) -> tuple[int, int] | None:
    """Locate the ipco (item property container) box payload in an AVIF file."""
    for box_type, start, end in _iter_boxes(avif_bytes, 0, len(avif_bytes)):
        if box_type == b"meta":
            # meta is a FullBox: skip 4 bytes of version/flags
            for sub_type, sub_start, sub_end in _iter_boxes(avif_bytes, start + 4, end):
                if sub_type == b"iprp":
                    for prop_type, prop_start, prop_end in _iter_boxes(
                        avif_bytes, sub_start, sub_end
                    ):
                        if prop_type == b"ipco":
                            return prop_start, prop_end
    return None


def _parse_avif_bit_depth(avif_bytes: bytes) -> int | None:
    """Parse the coded bit depth from the av1C box, or None if not found."""
    ipco = _find_ipco(avif_bytes)
    if ipco is None:
        return None
    for box_type, start, end in _iter_boxes(avif_bytes, ipco[0], ipco[1]):
        if box_type == b"av1C" and end - start >= 3:
            flags = avif_bytes[start + 2]
            high_bitdepth = (flags >> 6) & 1
            twelve_bit = (flags >> 5) & 1
            if not high_bitdepth:
                return 8
            return 12 if twelve_bit else 10
    return None


def _parse_avif_icc_profile(avif_bytes: bytes) -> bytes | None:
    """Return an embedded ICC profile from an AVIF colr property, if present."""
    ipco = _find_ipco(avif_bytes)
    if ipco is None:
        return None
    for box_type, start, end in _iter_boxes(avif_bytes, ipco[0], ipco[1]):
        if box_type != b"colr" or end - start < 4:
            continue
        colour_type = avif_bytes[start : start + 4]
        if colour_type in (b"prof", b"rICC") and end - start > 4:
            return avif_bytes[start + 4 : end]
    return None


def _read_avif(path: Path) -> tuple[np.ndarray, int, bytes | None]:
    avif_bytes = path.read_bytes()
    image_array = avif_decode(avif_bytes, numthreads=-1)
    icc_profile = _parse_avif_icc_profile(avif_bytes)
    if image_array.dtype == np.uint8:
        return image_array, 8, icc_profile
    if image_array.dtype != np.uint16:
        raise TypeError(f"Unexpected AVIF sample dtype: {image_array.dtype}.")
    bit_depth = _parse_avif_bit_depth(avif_bytes)
    if bit_depth not in (10, 12):
        # Fall back to the most common HDR AVIF depth.
        bit_depth = 10
    return image_array, bit_depth, icc_profile


def _read_generic(path: Path) -> tuple[np.ndarray, int]:
    image_array = imread(str(path))
    if image_array.dtype == np.uint8:
        return image_array, 8
    if image_array.dtype == np.uint16:
        return image_array, 16
    raise TypeError(f"Unexpected sample dtype: {image_array.dtype}.")


def _read_icc_profile(path: Path) -> bytes | None:
    try:
        with Image.open(path) as image:
            icc_profile = image.info.get("icc_profile")
            if icc_profile is None and path.suffix.lower() in {".tif", ".tiff"}:
                icc_profile = image.tag_v2.get(34675)
    except (OSError, ValueError):
        return None
    return bytes(icc_profile) if icc_profile else None


def read_22028(filepath: str | Path) -> EncodedImage:
    """Read AVIF, PNG or TIFF samples, preserving an embedded ICC profile.

    AVIF depth comes from av1C; PNG and TIFF use the decoded integer width.
    """
    path = Path(filepath)
    suffix = path.suffix.lower()
    if suffix == ".avif":
        image_array, bit_depth, icc_profile = _read_avif(path)
    elif suffix in {".png", ".tif", ".tiff"}:
        image_array, bit_depth = _read_generic(path)
        icc_profile = _read_icc_profile(path)
    else:
        raise ValueError(
            f"Unsupported ISO 22028 container suffix: {suffix!r}. "
            "Expected .avif, .png, .tif, or .tiff."
        )

    return EncodedImage(
        data=image_array,
        bit_depth=bit_depth,
        icc_profile=icc_profile,
    )


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    chunk_data = chunk_type + data
    return (
        struct.pack(">I", len(data))
        + chunk_data
        + struct.pack(">I", zlib.crc32(chunk_data) & 0xFFFFFFFF)
    )


def _embed_png_colour_metadata(
    png_bytes: bytes, primaries: Primaries, icc_profile: bytes
) -> bytes:
    """Insert cICP and iCCP colour metadata after the PNG IHDR chunk."""
    if not png_bytes.startswith(_PNG_SIGNATURE) or len(png_bytes) < 33:
        raise ValueError("PNG encoder returned an invalid image")
    ihdr_size = struct.unpack_from(">I", png_bytes, 8)[0]
    if png_bytes[12:16] != b"IHDR" or ihdr_size != 13:
        raise ValueError("PNG encoder returned an invalid IHDR chunk")

    ihdr_end = 8 + 12 + ihdr_size
    cicp_data = bytes(
        (
            _PRIMARIES_TO_CODE[primaries],
            _PQ_TRANSFER_CODE,
            _PNG_MATRIX_IDENTITY,
            _PNG_FULL_RANGE,
        )
    )
    profile_data = b"hdrconv\x00\x00" + zlib.compress(icc_profile)
    colour_chunks = _png_chunk(b"cICP", cicp_data) + _png_chunk(b"iCCP", profile_data)
    return png_bytes[:ihdr_end] + colour_chunks + png_bytes[ihdr_end:]


def _quantize_pq_samples(data: ColourImage, bit_depth: int) -> np.ndarray:
    if bit_depth == 8:
        return float32_to_uint8(np.asarray(data.data, dtype=np.float32))
    return float32_to_uint16(
        np.asarray(data.data, dtype=np.float32), bitdepth=bit_depth
    )


def write_22028(
    data: ColourImage,
    filepath: str | Path,
    *,
    bit_depth: int | None = None,
) -> None:
    """Write PQ-encoded RGB samples to AVIF, PNG or TIFF with colour metadata.

    AVIF defaults to 10-bit output. PNG and TIFF default to 16-bit output and
    embed an ICC profile; PNG also writes a cICP chunk. Other transfer functions
    are not currently supported.
    """
    if not isinstance(data, ColourImage):
        raise TypeError("data must be a ColourImage")
    if data.transfer is not Transfer.PQ:
        raise ValueError(
            f"write_22028 currently supports only PQ transfer, got {data.transfer!r}"
        )
    if data.primaries is None:
        raise ValueError("write_22028 requires known colour primaries")
    if data.data.ndim != 3 or data.data.shape[2] != 3:
        raise ValueError("write_22028 requires an RGB image with shape (H, W, 3)")

    path = Path(filepath)
    suffix = path.suffix.lower()
    if suffix not in {".avif", ".png", ".tif", ".tiff"}:
        raise ValueError(
            f"Unsupported ISO 22028 output suffix: {suffix!r}. "
            "Expected .avif, .png, .tif, or .tiff."
        )

    if bit_depth is None:
        bit_depth = 10 if suffix == ".avif" else 16
    elif not isinstance(bit_depth, (int, np.integer)):
        raise TypeError("bit_depth must be an integer or None")
    bit_depth = int(bit_depth)
    supported_depths = {8, 10, 12} if suffix == ".avif" else {8, 16}
    if bit_depth not in supported_depths:
        supported = ", ".join(str(depth) for depth in sorted(supported_depths))
        raise ValueError(
            f"Unsupported {suffix} bit depth {bit_depth}; expected one of {supported}"
        )

    quantized = _quantize_pq_samples(data, bit_depth)

    if suffix == ".avif":
        encode_kwargs = dict(
            level=90,
            speed=8,
            bitspersample=bit_depth,
            primaries=_PRIMARIES_TO_CODE[data.primaries],
            transfer=_PQ_TRANSFER_CODE,
            numthreads=-1,
        )
        if _AVIF_ENCODE_SUPPORTS_MATRIX:
            encode_kwargs["matrix"] = _PRIMARIES_TO_MATRIX[data.primaries]
        path.write_bytes(avif_encode(quantized, **encode_kwargs))
    elif suffix == ".png":
        icc_profile = builtin_icc(data.primaries, Transfer.PQ)
        png_bytes = png_encode(quantized)
        path.write_bytes(
            _embed_png_colour_metadata(png_bytes, data.primaries, icc_profile)
        )
    else:
        icc_profile = builtin_icc(data.primaries, Transfer.PQ)
        path.write_bytes(
            tiff_encode(
                quantized,
                photometric="rgb",
                bitspersample=bit_depth,
                iccprofile=icc_profile,
            )
        )

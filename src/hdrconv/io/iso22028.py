"""ISO 22028-5 pure HDR image I/O operations.

ISO 22028-5 specifies encoding of HDR images using BT.2100 transfer
characteristics (PQ or HLG). The encoded samples can be carried by several
containers, not only AVIF; the reader dispatches by file suffix.

Public APIs:
    - `read_22028`: Read a pure HDR image (AVIF/PNG/TIFF) to HDRImage
    - `write_22028_pq`: Write HDRImage to PQ AVIF
"""

import inspect
import struct
from pathlib import Path

import numpy as np
from imagecodecs import avif_decode, avif_encode, imread

from hdrconv.core import (
    HDRImage,
    float32_to_uint16,
    uint8_to_float32,
    uint16_to_float32,
)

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


def _normalize_samples(image_array: np.ndarray, bit_depth: int) -> np.ndarray:
    if image_array.dtype == np.uint8:
        return uint8_to_float32(image_array)
    if image_array.dtype == np.uint16:
        return uint16_to_float32(image_array, bit_depth)
    raise TypeError(f"Unexpected sample dtype: {image_array.dtype}.")


def _read_avif(path: Path) -> np.ndarray:
    avif_bytes = path.read_bytes()
    image_array = avif_decode(avif_bytes, numthreads=-1)
    if image_array.dtype == np.uint8:
        return _normalize_samples(image_array, 8)
    if image_array.dtype != np.uint16:
        raise TypeError(f"Unexpected AVIF sample dtype: {image_array.dtype}.")
    bit_depth = _parse_avif_bit_depth(avif_bytes)
    if bit_depth not in (10, 12):
        # Fall back to the most common HDR AVIF depth.
        bit_depth = 10
    return _normalize_samples(image_array, bit_depth)


def _read_generic(path: Path) -> np.ndarray:
    # imagecodecs.imread exposes the decoded dtype but not the coded bit depth.
    # PNG/TIFF HDR samples are overwhelmingly 16-bit; uint8 inputs are 8-bit.
    image_array = imread(str(path))
    return _normalize_samples(image_array, 16)


def read_22028(
    filepath: str | Path, *, color_space: str, transfer_function: str
) -> HDRImage:
    """Read a pure HDR image carried by an ISO 22028-compatible container.

    Args:
        filepath: Input file. Supported suffixes are ``.avif``, ``.png``,
            ``.tif`` and ``.tiff``.
        color_space: Required color primaries of the encoded samples
            ('bt709', 'p3', or 'bt2020').
        transfer_function: Required transfer function of the encoded samples
            ('linear', 'pq', 'hlg', or 'srgb').

    Returns:
        HDRImage dict containing float32 samples in ``[0, 1]`` plus the
        caller-supplied color metadata.

    Note:
        Color space and transfer function are intentionally caller-supplied:
        they are not reliably inferable from every container. AVIF bit depth
        is parsed from ``av1C`` (10/12-bit); PNG/TIFF bit depth is inferred
        from the decoded dtype (uint8 -> 8-bit, uint16 -> 16-bit).
    """
    if color_space not in {"bt709", "p3", "bt2020"}:
        raise ValueError(f"Unsupported color_space: {color_space!r}.")
    if transfer_function not in {"linear", "pq", "hlg", "srgb"}:
        raise ValueError(f"Unsupported transfer_function: {transfer_function!r}.")

    path = Path(filepath)
    suffix = path.suffix.lower()
    if suffix == ".avif":
        image_array = _read_avif(path)
    elif suffix in {".png", ".tif", ".tiff"}:
        image_array = _read_generic(path)
    else:
        raise ValueError(
            f"Unsupported ISO 22028 container suffix: {suffix!r}. "
            "Expected .avif, .png, .tif, or .tiff."
        )

    return HDRImage(
        data=image_array,
        color_space=color_space,
        transfer_function=transfer_function,
        icc_profile=None,
    )


def write_22028_pq(data: HDRImage, filepath: str) -> None:
    """Write ISO 22028-5 PQ AVIF file.

    Encodes an HDR image to AVIF format with Perceptual Quantizer (PQ)
    transfer function as specified in ISO 22028-5 and SMPTE ST 2084.

    Args:
        data: HDRImage dict with PQ-encoded data. Must contain:
            - ``data``: float32 array, shape (H, W, 3), range [0, 1].
            - ``transfer_function``: Transfer function ('pq', 'hlg', etc.).
            May contain:
            - ``color_space``: Color primaries ('bt709', 'p3', 'bt2020').
                Defaults to 'bt2020'.
        filepath: Output path for the AVIF file.

    Note:
        Output is encoded at 10-bit depth with quality level 90.
        Color primaries and transfer characteristics are embedded in AVIF metadata.

    See Also:
        - `read_22028`: Read a pure HDR image from AVIF/PNG/TIFF.
        - ``colour.eotf_inverse(data, 'ITU-R BT.2100 PQ')``: Convert linear
            HDR to PQ-encoded values (see ``examples/gainmap_to_pq.py``).
    """
    # Map color primaries to numeric codes
    primaries_map = {"bt709": 1, "bt2020": 9, "p3": 12}

    # Map transfer characteristics to numeric codes
    transfer_map = {"bt709": 1, "linear": 8, "pq": 16, "hlg": 18}

    primaries_code = primaries_map.get(data.get("color_space", "bt2020"), 9)
    transfer_code = transfer_map.get(data["transfer_function"], 16)

    # Writer always emits 10-bit PQ samples.
    pq_f32 = np.clip(np.asarray(data["data"], dtype=np.float32), 0.0, 1.0)
    np_array = float32_to_uint16(pq_f32, bitdepth=10)

    encode_kwargs = dict(
        level=90,
        speed=8,
        bitspersample=10,
        primaries=primaries_code,
        transfer=transfer_code,
        numthreads=-1,
    )
    if _AVIF_ENCODE_SUPPORTS_MATRIX:
        # BT.2020 non-constant luminance (CICP matrix 9), per ISO 22028-5.
        encode_kwargs["matrix"] = 9

    avif_bytes: bytes = avif_encode(np_array, **encode_kwargs)

    # Write the AVIF bytes to the output file
    with open(filepath, "wb") as f:
        f.write(avif_bytes)

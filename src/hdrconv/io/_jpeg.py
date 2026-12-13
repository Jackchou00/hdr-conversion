"""JPEG segments, ICC chunks and MPF containers shared by ISO 21496-1 and UltraHDR."""

from __future__ import annotations

import io
import struct
import warnings
from collections.abc import Iterator, Sequence

import numpy as np
from imagecodecs import jpeg_encode
from PIL import Image

from hdrconv.core import GainmapPayload, float32_to_uint8, samples_to_float32

SOI = b"\xff\xd8"
APP1 = 0xFFE1
APP2 = 0xFFE2
ICC_PROFILE_LABEL = b"ICC_PROFILE\x00"

# Segment length field is 2 bytes and includes itself.
_MAX_SEGMENT_PAYLOAD = 65535 - 2
# Each ICC chunk carries the label plus 1-byte sequence/total counters.
_MAX_ICC_CHUNK = _MAX_SEGMENT_PAYLOAD - len(ICC_PROFILE_LABEL) - 2

MPF_LABEL = b"MPF\x00"
# Big-endian TIFF header: byte order, magic 42, offset to first IFD.
_MPF_TIFF_HEADER = b"MM\x00\x2a" + struct.pack(">I", 8)


def _header_segments(data: bytes) -> Iterator[tuple[int, int, bytes]]:
    """Yield marker, absolute payload offset and bytes up to the first scan."""
    if not data.startswith(SOI):
        return
    pos = len(SOI)
    while pos < len(data):
        pos = data.find(b"\xff", pos)
        if pos < 0:
            return
        while pos < len(data) and data[pos] == 0xFF:
            pos += 1
        if pos == len(data):
            return
        marker = 0xFF00 | data[pos]
        pos += 1
        if marker == 0xFFDA:
            yield marker, pos, b""
            return
        if marker == 0xFFD9:
            return
        if 0xFFD0 <= marker <= 0xFFD7 or marker == 0xFF01:
            continue
        if pos + 2 > len(data):
            return
        length = struct.unpack_from(">H", data, pos)[0]
        if length < 2 or pos + length > len(data):
            return
        yield marker, pos + 2, data[pos + 2 : pos + length]
        pos += length


def _yield_jpeg_segments(data: bytes) -> Iterator[tuple[int, bytes]]:
    for marker, _, payload in _header_segments(data):
        yield marker, payload


def _extract_icc(segments: Sequence[tuple[int, bytes]]) -> bytes | None:
    """Reassemble ICC chunks in sequence order, ignoring incomplete profiles."""
    chunks = {}
    expected_total = None
    for marker, payload in segments:
        if (
            marker != APP2
            or not payload.startswith(ICC_PROFILE_LABEL)
            or len(payload) < 14
        ):
            continue
        sequence, total = payload[12:14]
        if expected_total is None:
            expected_total = total
        if total == expected_total:
            chunks[sequence] = payload[14:]
    if not chunks:
        return None
    if expected_total and len(chunks) != expected_total:
        warnings.warn(
            f"Incomplete ICC profile: expected {expected_total} chunks, "
            f"got {len(chunks)}; ignoring profile."
        )
        return None
    return b"".join(chunks[index] for index in sorted(chunks))


def _second_image_offset(tiff: bytes) -> int:
    """Read the offset field of the second 16-byte MP entry, relative to TIFF."""
    endian = {b"MM": ">", b"II": "<"}.get(tiff[:2])
    if endian is None:
        return 0
    directory = struct.unpack_from(f"{endian}I", tiff, 4)[0]
    count = struct.unpack_from(f"{endian}H", tiff, directory)[0]
    for index in range(count):
        position = directory + 2 + index * 12
        tag, _, _, offset = struct.unpack_from(f"{endian}HHII", tiff, position)
        if tag == 0xB002 and offset:
            return struct.unpack_from(f"{endian}I", tiff, offset + 16 + 8)[0]
    return 0


def _split_mpf_container(data: bytes) -> tuple[bytes, bytes]:
    """Split at the second MP entry, or return the entire input and an empty gainmap."""
    for marker, start, payload in _header_segments(data):
        if marker != APP2 or not payload.startswith(MPF_LABEL):
            continue
        try:
            offset = _second_image_offset(payload[len(MPF_LABEL) :])
        except struct.error:
            break
        split = start + len(MPF_LABEL) + offset
        if offset and split < len(data):
            return data[:split], data[split:]
        break
    return data, b""


def decode_jpeg_streams(
    primary: bytes, gainmap: bytes, *, preserve_gray: bool
) -> tuple[np.ndarray, np.ndarray]:
    if not gainmap:
        raise ValueError("No gainmap found in container (MPF missing or invalid).")
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Image appears to be a malformed MPO file",
            category=UserWarning,
        )
        with Image.open(io.BytesIO(primary)) as base:
            rgb = np.array(base.convert("RGB"))
        with Image.open(io.BytesIO(gainmap)) as gain:
            if preserve_gray and gain.mode == "L":
                return rgb, np.array(gain)[..., None]
            return rgb, np.array(gain.convert("RGB"))


def normalize_to_uint8(img_arr: np.ndarray, bit_depth: int | None = None) -> np.ndarray:
    """Scale floats or integer codes to uint8. Unspecified uint16 depth defaults to 16."""
    img_arr = np.asarray(img_arr)
    if img_arr.dtype == np.uint8:
        return img_arr
    depth = 16 if bit_depth is None else bit_depth
    return float32_to_uint8(samples_to_float32(img_arr, depth))


def encode_jpeg(img_arr: np.ndarray, quality: int = 100) -> bytes:
    """Encode a numpy array as baseline JPEG with 4:4:4 chroma subsampling.

    Accepts uint8, float ([0, 1] range) or uint16 (assumed full-range unless
    `normalize_to_uint8` is called first with the true bit depth), shaped
    (H, W), (H, W, 1), (H, W, 3) or (H, W, 4); single-channel input becomes
    grayscale JPEG and an alpha channel is dropped. No metadata segments are
    embedded — callers add ICC/MPF/XMP segments via `insert_segments`.
    """
    img_arr = normalize_to_uint8(img_arr)

    if img_arr.ndim == 3:
        if img_arr.shape[2] == 1:
            img_arr = img_arr[:, :, 0]
        elif img_arr.shape[2] == 4:
            img_arr = img_arr[:, :, :3]

    img_arr = np.ascontiguousarray(img_arr)

    return jpeg_encode(img_arr, level=quality, subsampling="444")


def build_segment(marker: int, payload: bytes) -> bytes:
    """Build a JPEG marker segment including its two-byte length field."""
    if len(payload) > _MAX_SEGMENT_PAYLOAD:
        raise ValueError(
            f"JPEG segment payload too large: {len(payload)} > {_MAX_SEGMENT_PAYLOAD}"
        )
    return struct.pack(">HH", marker, len(payload) + 2) + payload


def build_icc_segments(icc: bytes | None) -> list[bytes]:
    """Split an ICC profile into chunked APP2 segments (ICC.1 Annex B).

    Returns an empty list when `icc` is None or empty, so results can be
    spliced unconditionally into a segment list.
    """
    if not icc:
        return []

    chunks = [icc[i : i + _MAX_ICC_CHUNK] for i in range(0, len(icc), _MAX_ICC_CHUNK)]
    if len(chunks) > 255:
        raise ValueError(f"ICC profile too large to embed: {len(icc)} bytes")

    total = len(chunks)
    return [
        build_segment(APP2, ICC_PROFILE_LABEL + bytes((seq, total)) + chunk)
        for seq, chunk in enumerate(chunks, start=1)
    ]


def _header_insert_pos(jpeg: bytes) -> int:
    """Return the offset just past SOI and any leading APP0/APP1 segments.

    Inserting there keeps JFIF (APP0) and Exif (APP1) first, as their
    specifications require.
    """
    if jpeg[:2] != SOI:
        raise ValueError("Not a JPEG stream (missing SOI marker)")

    pos = 2
    while pos + 4 <= len(jpeg) and jpeg[pos] == 0xFF and jpeg[pos + 1] in (0xE0, 0xE1):
        pos += 2 + int.from_bytes(jpeg[pos + 2 : pos + 4], "big")
    return pos


def insert_segments(jpeg: bytes, segments: Sequence[bytes]) -> bytes:
    """Insert prebuilt marker segments into a JPEG stream's header area."""
    pos = _header_insert_pos(jpeg)
    return b"".join([jpeg[:pos], *segments, jpeg[pos:]])


def _mpf_tag(tag: int, type_: int, count: int, value: bytes) -> bytes:
    """Pack one 12-byte MPF IFD tag entry."""
    return struct.pack(">HHI", tag, type_, count) + value


def build_mpf_minimal_payload(num_images: int) -> bytes:
    """Build minimal MPF payload with Version and NumberOfImages only.

    Some implementations expect a minimal MPF APP2 in the gainmap stream.
    """
    ifd = (
        _mpf_tag(0xB000, 7, 4, b"0100")  # MPF Version, type UNDEFINED
        + _mpf_tag(0xB001, 4, 1, struct.pack(">I", num_images))  # type LONG
    )
    return b"".join(
        [
            MPF_LABEL,
            _MPF_TIFF_HEADER,
            struct.pack(">H", 2),  # tag count
            ifd,
            struct.pack(">I", 0),  # no next IFD
        ]
    )


def build_mpf_payload(
    primary_size: int, gainmap_size: int, gainmap_offset: int
) -> bytes:
    """Build MPF (Multi-Picture Format) index payload with 2 image entries.

    `gainmap_offset` is relative to the MPF TIFF header ("MM" bytes), per
    CIPA DC-007.
    """
    # MP Entry list: Attribute, Size, Offset, Dependent (16 bytes each).
    # Attributes are CIPA DC-007 type codes: 0x030000 primary, 0x050000 gainmap.
    entries = struct.pack(">IIII", 0x00030000, primary_size, 0, 0) + struct.pack(
        ">IIII", 0x00050000, gainmap_size, gainmap_offset, 0
    )
    ifd = (
        _mpf_tag(0xB000, 7, 4, b"0100")  # MPF Version
        + _mpf_tag(0xB001, 4, 1, struct.pack(">I", 2))  # NumberOfImages
        # MP Entry data sits right after the IFD:
        # TIFF header (8) + tag count (2) + 3 tags (36) + next-IFD (4) = 50.
        + _mpf_tag(0xB002, 7, len(entries), struct.pack(">I", 50))
    )
    return b"".join(
        [
            MPF_LABEL,
            _MPF_TIFF_HEADER,
            struct.pack(">H", 3),  # tag count
            ifd,
            struct.pack(">I", 0),  # no next IFD
            entries,
        ]
    )


def encode_gainmap_stream(data: GainmapPayload, quality: int, metadata: bytes) -> bytes:
    plane = data.gainmap
    jpeg = encode_jpeg(normalize_to_uint8(plane.data, plane.bit_depth), quality)
    return insert_segments(
        jpeg,
        [
            build_segment(APP2, build_mpf_minimal_payload(2)),
            metadata,
            *build_icc_segments(data.gainmap_icc),
        ],
    )


def encode_mpf_container(
    data: GainmapPayload, quality: int, gainmap_stream: bytes, primary_metadata: bytes
) -> bytes:
    base = data.baseline
    return assemble_mpf_file(
        primary_jpeg=encode_jpeg(
            normalize_to_uint8(base.data, base.bit_depth), quality
        ),
        gainmap_stream=gainmap_stream,
        segments_before_mpf=[primary_metadata],
        segments_after_mpf=build_icc_segments(base.icc_profile),
    )


def assemble_mpf_file(
    primary_jpeg: bytes,
    gainmap_stream: bytes,
    segments_before_mpf: Sequence[bytes],
    segments_after_mpf: Sequence[bytes],
) -> bytes:
    """Assemble a two-image MPF file: primary with MPF index, then gainmap.

    Inserts `segments_before_mpf`, the MPF index APP2 and
    `segments_after_mpf` into the primary stream's header area, then
    appends the (already finalized) gainmap stream. MPF offsets are
    computed exactly from the part lengths in a single pass; the MPF
    payload size does not depend on the values stored in it.
    """
    pos = _header_insert_pos(primary_jpeg)
    before = b"".join(segments_before_mpf)
    after = b"".join(segments_after_mpf)

    mpf_segment_len = len(build_segment(APP2, build_mpf_payload(0, 0, 0)))
    total_primary_len = len(primary_jpeg) + len(before) + mpf_segment_len + len(after)
    # MPF TIFF header sits after marker (2) + length (2) + "MPF\0" (4).
    mpf_header_offset = pos + len(before) + 8

    mpf_segment = build_segment(
        APP2,
        build_mpf_payload(
            primary_size=total_primary_len,
            gainmap_size=len(gainmap_stream),
            gainmap_offset=total_primary_len - mpf_header_offset,
        ),
    )
    return b"".join(
        [
            primary_jpeg[:pos],
            before,
            mpf_segment,
            after,
            primary_jpeg[pos:],
            gainmap_stream,
        ]
    )

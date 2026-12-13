"""Read and write UltraHDR JPEG gainmaps with Adobe XMP metadata."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from hdrconv.core import (
    DEFAULT_GAINMAP_OFFSET,
    EncodedImage,
    GainmapMetadata,
    GainmapPayload,
    GainmapPlane,
)
from hdrconv.io._jpeg import (
    APP1,
    SOI,
    _extract_icc,
    _split_mpf_container,
    _yield_jpeg_segments,
    build_segment,
    decode_jpeg_streams,
    encode_gainmap_stream,
    encode_mpf_container,
)

XMP_HEADER = b"http://ns.adobe.com/xap/1.0/\x00"
HDRGM_NS = "http://ns.adobe.com/hdr-gain-map/1.0/"
RDF_NS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"

# Fields that carry actual gain-map data. hdrgm:Version alone (always present
# in the primary stream's GContainer XMP) does not qualify as metadata.
_HDRGM_DATA_FIELDS = (
    "GainMapMin",
    "GainMapMax",
    "Gamma",
    "OffsetSDR",
    "OffsetHDR",
    "HDRCapacityMin",
    "HDRCapacityMax",
)


def _extract_xmp_payload(app1_payload: bytes) -> str | None:
    if app1_payload.startswith(XMP_HEADER):
        xml_bytes = app1_payload[len(XMP_HEADER) :]
    else:
        start = app1_payload.find(b"<")
        if start == -1:
            return None
        xml_bytes = app1_payload[start:]

    return xml_bytes.decode("utf-8", errors="ignore")


def _parse_hdrgm_value(value: str) -> Any:
    text = value.strip()
    if text.lower() == "true":
        return True
    if text.lower() == "false":
        return False
    try:
        if "." in text or "e" in text.lower():
            return float(text)
        return int(text)
    except ValueError:
        return text


def _parse_hdrgm_metadata(xmp_xml: str) -> dict[str, Any]:
    try:
        root = ET.fromstring(xmp_xml)
    except ET.ParseError:
        return {}

    namespaces = {"rdf": RDF_NS}
    prefix = "{" + HDRGM_NS + "}"
    path = (
        "rdf:Description"
        if root.tag == f"{{{RDF_NS}}}RDF"
        else "rdf:RDF/rdf:Description"
    )
    metadata: dict[str, Any] = {}
    for description in root.findall(path, namespaces):
        for key, value in description.attrib.items():
            if key.startswith(prefix):
                clean_key = key.removeprefix(prefix)
                metadata[clean_key] = _parse_hdrgm_value(value)

        for child in description:
            if not child.tag.startswith(prefix):
                continue
            clean_key = child.tag.removeprefix(prefix)
            seq = child.find("rdf:Seq", namespaces)
            if seq is None:
                if child.text and child.text.strip():
                    metadata[clean_key] = _parse_hdrgm_value(child.text)
                continue
            values: list[float] = []
            for li in seq.findall("rdf:li", namespaces):
                if li.text:
                    try:
                        values.append(float(li.text.strip()))
                    except ValueError:
                        continue
            if values:
                metadata[clean_key] = values

    return metadata


def _hdrgm_to_gainmap_metadata(
    hdrgm: dict[str, Any], gainmap_channels: int
) -> GainmapMetadata:
    """Use the JPEG channel count because XMP has no multichannel flag."""

    def channel_values(key: str, default: float) -> tuple[float, ...]:
        value = hdrgm.get(key)
        if isinstance(value, (list, tuple)) and len(value) in (1, 3):
            values = tuple(float(component) for component in value)
        elif isinstance(value, (int, float, np.integer, np.floating)):
            values = (float(value),)
        else:
            values = (default,)
        if gainmap_channels == 3:
            return values * 3 if len(values) == 1 else values
        return values[:1]

    gainmap_max = channel_values("GainMapMax", 1.0)
    capacity_min = hdrgm.get("HDRCapacityMin")
    capacity_max = hdrgm.get("HDRCapacityMax")
    return GainmapMetadata(
        baseline_hdr_headroom=0.0 if capacity_min is None else float(capacity_min),
        alternate_hdr_headroom=max(gainmap_max)
        if capacity_max is None
        else float(capacity_max),
        is_multichannel=gainmap_channels == 3,
        gainmap_min=channel_values("GainMapMin", 0.0),
        gainmap_max=gainmap_max,
        gainmap_gamma=channel_values("Gamma", 1.0),
        baseline_offset=channel_values("OffsetSDR", DEFAULT_GAINMAP_OFFSET),
        alternate_offset=channel_values("OffsetHDR", DEFAULT_GAINMAP_OFFSET),
    )


def _format_float(value: float) -> str:
    if abs(value) < 1e-6:
        return "0"
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _build_hdrgm_xmp(metadata: GainmapMetadata) -> bytes:
    fields = {
        "GainMapMin": metadata.gainmap_min,
        "GainMapMax": metadata.gainmap_max,
        "Gamma": metadata.gainmap_gamma,
        "OffsetSDR": metadata.baseline_offset,
        "OffsetHDR": metadata.alternate_offset,
    }
    attrs = {"Version": "1.0"}
    children = []
    for tag, values in fields.items():
        if all(abs(value - values[0]) < 1e-6 for value in values):
            attrs[tag] = _format_float(values[0])
        else:
            items = "".join(
                f"<rdf:li>{_format_float(value)}</rdf:li>" for value in values
            )
            children.append(f"<hdrgm:{tag}><rdf:Seq>{items}</rdf:Seq></hdrgm:{tag}>")
    attrs["HDRCapacityMin"] = _format_float(max(metadata.baseline_hdr_headroom, 0.0))
    attrs["HDRCapacityMax"] = _format_float(max(metadata.alternate_hdr_headroom, 0.0))
    attrs["BaseRenditionIsHDR"] = "False"
    attr_str = " ".join(f'hdrgm:{key}="{value}"' for key, value in attrs.items())
    children_xml = "".join(children)

    xmp = (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        f'<rdf:Description xmlns:hdrgm="{HDRGM_NS}" {attr_str}>'
        f"{children_xml}"
        "</rdf:Description>"
        "</rdf:RDF>"
        "</x:xmpmeta>"
    )

    return XMP_HEADER + xmp.encode("utf-8")


def _build_gcontainer_xmp(gainmap_length: int) -> bytes:
    xmp = (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        "<rdf:Description "
        'xmlns:Container="http://ns.google.com/photos/1.0/container/" '
        'xmlns:Item="http://ns.google.com/photos/1.0/container/item/" '
        f'xmlns:hdrgm="{HDRGM_NS}" '
        'hdrgm:Version="1.0">'
        "<Container:Directory>"
        "<rdf:Seq>"
        '<rdf:li rdf:parseType="Resource">'
        '<Container:Item Item:Semantic="Primary" Item:Mime="image/jpeg"/>'
        "</rdf:li>"
        '<rdf:li rdf:parseType="Resource">'
        f'<Container:Item Item:Semantic="GainMap" Item:Mime="image/jpeg" Item:Length="{gainmap_length}"/>'
        "</rdf:li>"
        "</rdf:Seq>"
        "</Container:Directory>"
        "</rdf:Description>"
        "</rdf:RDF>"
        "</x:xmpmeta>"
    )
    return XMP_HEADER + xmp.encode("utf-8")


def _find_jpeg_eoi(data: bytes) -> int:
    """Return the offset just past the first JPEG stream's EOI marker.

    Walks marker segments up to SOS, then scans entropy-coded data skipping
    stuffed 0xFF00 bytes and RSTn markers, so an FFD9FFD8 byte sequence
    inside a marker payload (EXIF, ICC, ...) cannot be mistaken for the end
    of the stream. Returns -1 if no EOI is found.
    """
    if data[:2] != SOI:
        return -1

    pos = 2
    length = len(data)
    in_scan = False

    while pos + 1 < length:
        if data[pos] != 0xFF:
            if not in_scan:
                return -1  # malformed marker structure
            nxt = data.find(b"\xff", pos)
            if nxt == -1:
                return -1
            pos = nxt
            continue

        marker = data[pos + 1]
        if marker == 0xFF:  # fill byte before a marker
            pos += 1
            continue
        if marker == 0x00:  # stuffed data byte in entropy-coded data
            pos += 2
            continue
        if 0xD0 <= marker <= 0xD7:  # RSTn
            pos += 2
            continue
        if marker == 0xD9:  # EOI
            return pos + 2
        if marker in (0x01, 0xD8):  # TEM / SOI: standalone
            pos += 2
            continue

        # Marker segment with a length field (also ends the current scan
        # for progressive JPEGs).
        in_scan = False
        if pos + 4 > length:
            return -1
        seg_len = int.from_bytes(data[pos + 2 : pos + 4], "big")
        if seg_len < 2:
            return -1
        if marker == 0xDA:  # SOS: entropy-coded data follows the header
            in_scan = True
        pos += 2 + seg_len

    return -1


def _find_hdrgm_metadata(
    segments: list[tuple[int, bytes]], channels: int
) -> GainmapMetadata:
    for marker, payload in segments:
        if marker != APP1:
            continue
        xml = _extract_xmp_payload(payload)
        if xml:
            parsed = _parse_hdrgm_metadata(xml)
            if any(key in parsed for key in _HDRGM_DATA_FIELDS):
                return _hdrgm_to_gainmap_metadata(parsed, channels)
    raise ValueError("UltraHDR gainmap metadata (XMP) not found.")


def read_ultrahdr(filepath: str) -> GainmapPayload:
    """Read an UltraHDR JPEG using MPF or two consecutive JPEG streams."""
    raw_data = Path(filepath).read_bytes()
    primary_data, gainmap_data = _split_mpf_container(raw_data)

    # Fallback: split at the primary stream's true EOI if MPF is missing
    if not gainmap_data:
        eoi_end = _find_jpeg_eoi(raw_data)
        if eoi_end != -1 and raw_data[eoi_end : eoi_end + 2] == SOI:
            primary_data = raw_data[:eoi_end]
            gainmap_data = raw_data[eoi_end:]

    base_arr, gain_arr = decode_jpeg_streams(
        primary_data, gainmap_data, preserve_gray=True
    )
    base_segments = list(_yield_jpeg_segments(primary_data))
    gain_segments = list(_yield_jpeg_segments(gainmap_data))

    base_icc = _extract_icc(base_segments)
    gain_icc = _extract_icc(gain_segments)

    metadata = _find_hdrgm_metadata(gain_segments + base_segments, gain_arr.shape[2])
    return GainmapPayload(
        baseline=EncodedImage(data=base_arr, bit_depth=8, icc_profile=base_icc),
        gainmap=GainmapPlane(data=gain_arr, bit_depth=8),
        metadata=metadata,
        gainmap_icc=gain_icc,
    )


def write_ultrahdr(
    data: GainmapPayload,
    filepath: str,
    baseline_quality: int = 100,
    gainmap_quality: int = 100,
) -> None:
    """Write an UltraHDR MPF JPEG with separate baseline and gainmap qualities (1-100)."""
    try:
        gainmap_stream = encode_gainmap_stream(
            data, gainmap_quality, build_segment(APP1, _build_hdrgm_xmp(data.metadata))
        )
        container = build_segment(APP1, _build_gcontainer_xmp(len(gainmap_stream)))
        Path(filepath).write_bytes(
            encode_mpf_container(data, baseline_quality, gainmap_stream, container)
        )
    except Exception as e:
        raise RuntimeError(f"Failed to write UltraHDR file: {filepath}") from e

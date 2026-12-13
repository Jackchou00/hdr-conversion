"""Read ISO 21496-1 gainmaps from JPEG or HEIF/AVIF and write MPF JPEG."""

from __future__ import annotations

import shutil
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Generator
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pillow_heif

from hdrconv.core import (
    EncodedImage,
    GainmapMetadata,
    GainmapPayload,
    GainmapPlane,
    float32_to_uint16,
    uint16_to_float32,
)
from hdrconv.io._jpeg import (
    APP2,
    SOI,
    _extract_icc,
    _split_mpf_container,
    _yield_jpeg_segments,
    build_segment,
    decode_jpeg_streams,
    encode_gainmap_stream,
    encode_mpf_container,
)
from hdrconv.io._jpeg import MPF_LABEL as MPF_LABEL

ISO21496_URN = b"urn:iso:std:iso:ts:21496:-1\x00"
ISO21496_URN_ALT = b"urn:iso:std:iso:ts:21496:-1"  # Some writers omit null
JPEG_21496_EXTENSIONS = {".jpg", ".jpeg", ".jpe"}
ISOBMFF_21496_EXTENSIONS = {".heic", ".heif", ".hif", ".avif", ".avifs"}


def _read_rational(data: bytes, offset: int, signed: bool = False) -> float:
    fmt = ">iI" if signed else ">II"
    num, den = struct.unpack_from(fmt, data, offset)
    if den == 0:
        raise ValueError("zero denominator in ISO 21496-1 rational")
    return num / den


def _iter_iso21496_binary_candidates(payload: bytes) -> Generator[bytes, None, None]:
    """A leading zero can be a URN terminator or the first version byte."""
    if payload.startswith(ISO21496_URN_ALT):
        if payload.startswith(ISO21496_URN):
            yield payload[len(ISO21496_URN) :]
        yield payload[len(ISO21496_URN_ALT) :]
    else:
        yield payload
        if len(payload) > 1:
            yield payload[1:]


_CHANNEL_FIELDS = (
    ("gainmap_min", True),
    ("gainmap_max", True),
    ("gainmap_gamma", False),
    ("baseline_offset", True),
    ("alternate_offset", True),
)


def _parse_iso21496_binary_payload(payload: bytes) -> GainmapMetadata:
    """Parse the standard ISO 21496-1 binary metadata block."""

    minimum, writer, flags = struct.unpack_from(">HHB", payload)
    channel_count = 3 if flags & 0x80 else 1
    expected_length = 21 + channel_count * len(_CHANNEL_FIELDS) * 8
    if len(payload) != expected_length:
        raise ValueError(
            "Invalid ISO 21496-1 metadata length: "
            f"expected {expected_length} bytes, got {len(payload)}."
        )

    baseline_headroom = _read_rational(payload, 5)
    alternate_headroom = _read_rational(payload, 13)
    offset = 21
    fields = {name: [] for name, _ in _CHANNEL_FIELDS}
    for _ in range(channel_count):
        for name, signed in _CHANNEL_FIELDS:
            fields[name].append(_read_rational(payload, offset, signed))
            offset += 8

    return GainmapMetadata(
        minimum_version=minimum,
        writer_version=writer,
        baseline_hdr_headroom=baseline_headroom,
        alternate_hdr_headroom=alternate_headroom,
        is_multichannel=channel_count == 3,
        use_base_colour_space=bool(flags & 0x40),
        **{name: tuple(values) for name, values in fields.items()},
    )


def _parse_iso21496_metadata(payload: bytes) -> GainmapMetadata:
    """Parse ISO 21496-1 metadata from JPEG APP2 or raw HEIF/AVIF tmap bytes."""

    last_error: Exception | None = None
    for candidate in _iter_iso21496_binary_candidates(payload):
        try:
            return _parse_iso21496_binary_payload(candidate)
        except (ValueError, struct.error) as e:
            last_error = e

    raise ValueError("Invalid ISO 21496-1 metadata payload.") from last_error


def _find_iso21496_metadata(
    segment_groups: list[list[tuple[int, bytes]]],
) -> GainmapMetadata | None:
    for segments in segment_groups:
        for code, payload in segments:
            if code != APP2 or not payload.startswith(ISO21496_URN_ALT):
                continue
            try:
                return _parse_iso21496_metadata(payload)
            except ValueError:
                continue
    return None


def _check_mp4box_installed() -> None:
    if shutil.which("MP4Box") is None:
        raise RuntimeError(
            "MP4Box is not installed or not found in PATH. "
            "Please install GPAC and ensure MP4Box is available."
        )


def _run_mp4box(args: list[str]) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"MP4Box command failed: {' '.join(args)}\n{detail}")
    return result


def _dump_isobmff_item_bytes(filepath: str, item_id: int, temp_dir: str) -> bytes:
    output_path = Path(temp_dir) / f"item_{item_id}.bin"
    param = f"{item_id}:path={output_path}"
    _run_mp4box(["MP4Box", "-dump-item", param, filepath])

    if not output_path.exists():
        raise RuntimeError(f"MP4Box did not dump item {item_id} from {filepath}.")

    return output_path.read_bytes()


def _check_ffmpeg_installed() -> None:
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        raise RuntimeError(
            f"Missing required external tools: {', '.join(missing)}. "
            "Please install FFmpeg and ensure ffmpeg/ffprobe are available."
        )


def _local_xml_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _parse_isobmff_structure(filepath: str, temp_dir: str) -> dict[str, Any]:
    xml_path = Path(temp_dir) / "isobmff_info.xml"
    _run_mp4box(["MP4Box", "-diso", filepath, "-out", str(xml_path)])

    root = ET.parse(xml_path).getroot()
    namespace = ""
    if root.tag.startswith("{"):
        namespace = root.tag.split("}", 1)[0][1:]
    ns = {"m": namespace} if namespace else {}
    prefix = ".//m:" if namespace else ".//"
    child_prefix = "./m:" if namespace else "./"

    primary_box = root.find(f"{prefix}PrimaryItemBox", ns)
    primary_id = int(primary_box.attrib["item_ID"]) if primary_box is not None else None

    items: dict[int, dict[str, Any]] = {}
    for entry in root.findall(f"{prefix}ItemInfoEntryBox", ns):
        item_id = int(entry.attrib["item_ID"])
        flags = int(entry.attrib.get("Flags", "0"))
        items[item_id] = {
            "type": entry.attrib.get("item_type"),
            "flags": flags,
            "hidden": bool(flags & 1),
            "content_type": entry.attrib.get("content_type"),
            "name": entry.attrib.get("item_name"),
        }

    refs: dict[tuple[str, int], list[int]] = {}
    for ref in root.findall(f"{prefix}ItemReferenceBox", ns):
        ref_type = ref.attrib.get("Type")
        from_item_id = ref.attrib.get("from_item_id")
        if not from_item_id or ref_type == "iref":
            continue
        refs[(ref_type, int(from_item_id))] = [
            int(entry.attrib["ItemID"])
            for entry in ref.findall(f"{child_prefix}ItemReferenceBoxEntry", ns)
        ]

    groups: list[tuple[str, int, list[int]]] = []
    for group in root.findall(f"{prefix}EntityToGroupTypeBox", ns):
        groups.append(
            (
                group.attrib.get("Type", ""),
                int(group.attrib.get("group_id", "0")),
                [
                    int(entry.attrib["EntityID"])
                    for entry in group.findall(
                        f"{child_prefix}EntityToGroupTypeBoxEntry", ns
                    )
                ],
            )
        )

    properties: list[tuple[str, dict[str, str], list[int]]] = []
    property_container = root.find(f"{prefix}ItemPropertyContainerBox", ns)
    if property_container is not None:
        for child in property_container:
            bits = [
                int(bit.attrib["bits_per_channel"])
                for bit in child.findall(f"{child_prefix}BitPerChannel", ns)
            ]
            properties.append((_local_xml_tag(child.tag), child.attrib, bits))

    associations: dict[int, list[int]] = {}
    for entry in root.findall(f"{prefix}AssociationEntry", ns):
        item_id = int(entry.attrib["item_ID"])
        associations[item_id] = [
            int(prop.attrib["index"])
            for prop in entry.findall(f"{child_prefix}Property", ns)
        ]

    return {
        "primary_id": primary_id,
        "items": items,
        "refs": refs,
        "groups": groups,
        "properties": properties,
        "associations": associations,
    }


def _get_isobmff_item_property(
    structure: dict[str, Any], item_id: int, property_type: str
) -> tuple[dict[str, str], list[int]] | None:
    properties = structure["properties"]
    for property_index in structure["associations"].get(item_id, []):
        if not 1 <= property_index <= len(properties):
            continue
        tag, attrs, bits = properties[property_index - 1]
        if tag == property_type:
            return attrs, bits
    return None


def _get_isobmff_item_bit_depth(structure: dict[str, Any], item_id: int) -> int | None:
    prop = _get_isobmff_item_property(structure, item_id, "PixelInformationPropertyBox")
    if prop is None:
        return None
    _, bits = prop
    return max(bits) if bits else None


def _require_isobmff_item_bit_depth(
    structure: dict[str, Any], item_id: int, field_name: str
) -> int:
    bit_depth = _get_isobmff_item_bit_depth(structure, item_id)
    if bit_depth is None:
        raise ValueError(
            f"Missing bit depth for {field_name} item {item_id} in ISOBMFF properties."
        )
    return bit_depth


def _get_isobmff_item_channel_count(structure: dict[str, Any], item_id: int) -> int:
    prop = _get_isobmff_item_property(structure, item_id, "PixelInformationPropertyBox")
    if prop is None:
        return 3
    _, bits = prop
    if len(bits) in (1, 3, 4):
        return len(bits)
    return 3


def _select_isobmff_tmap_items(
    structure: dict[str, Any],
) -> list[tuple[int, int, int]]:
    selected = []
    items = structure["items"]
    refs = structure["refs"]
    altr_groups = [
        entities
        for group_type, _, entities in structure["groups"]
        if group_type == "altr"
    ]

    for tmap_id, info in items.items():
        if info.get("type") != "tmap":
            continue
        derived_items = refs.get(("dimg", tmap_id), [])
        if len(derived_items) < 2:
            continue
        baseline_id, gainmap_id = derived_items[:2]

        # altr should contain tmap and baseline. Treat it as validation when present.
        if altr_groups and not any(
            tmap_id in group and baseline_id in group for group in altr_groups
        ):
            continue

        selected.append((tmap_id, baseline_id, gainmap_id))

    return selected


def _align_uint16_to_bit_depth(arr: np.ndarray, bit_depth: int | None) -> np.ndarray:
    if bit_depth is None or bit_depth >= 16:
        return arr

    # pillow_heif expands 10/12-bit data to the full uint16 range.
    linear = uint16_to_float32(arr, 16)
    return float32_to_uint16(linear, bit_depth)


def _heif_image_to_array(image: Any, bit_depth: int | None = None) -> np.ndarray:
    width, height = image.size
    mode = image.mode
    channels = {"L": 1, "RGB": 3, "RGBA": 4, "L;16": 1, "RGB;16": 3}.get(mode)
    if channels is None:
        raise ValueError(f"Unsupported HEIF image mode: {mode}")
    dtype = np.uint16 if mode.endswith(";16") else np.uint8
    samples = np.frombuffer(image.data, dtype=dtype)
    rows = samples.reshape(height, image.stride // samples.itemsize)
    pixels = rows[:, : width * channels].reshape(height, width, channels)
    result = pixels[..., :3].copy()
    if dtype == np.uint16:
        return _align_uint16_to_bit_depth(result, bit_depth)
    return result


def _read_isobmff_primary_image(
    filepath: str, bit_depth: int | None
) -> tuple[np.ndarray, bytes | None, int]:
    heif_file = pillow_heif.read_heif(filepath, convert_hdr_to_8bit=False)
    actual_bit_depth = bit_depth
    if actual_bit_depth is None:
        decoder_bit_depth = heif_file.info.get("bit_depth")
        if decoder_bit_depth is not None:
            actual_bit_depth = int(decoder_bit_depth)
    if actual_bit_depth is None:
        raise ValueError(f"Missing decoder bit depth for primary image: {filepath}")

    return (
        _heif_image_to_array(heif_file, actual_bit_depth),
        heif_file.info.get("icc_profile"),
        actual_bit_depth,
    )


def _try_read_isobmff_aux_image(
    filepath: str, item_id: int, bit_depth: int
) -> tuple[np.ndarray, bytes | None] | None:
    heif_file = pillow_heif.read_heif(filepath, convert_hdr_to_8bit=False)
    aux_items = heif_file.info.get("aux", {})
    if not any(item_id in ids for ids in aux_items.values()):
        return None

    aux_image = heif_file.get_aux_image(item_id)
    return (
        _heif_image_to_array(aux_image, bit_depth),
        aux_image.info.get("icc_profile"),
    )


def _probe_video_item(path: str) -> tuple[int, int, str]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,pix_fmt",
            "-of",
            "csv=p=0",
            path,
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"ffprobe failed for {path}\n{detail}")
    width, height, pix_fmt = result.stdout.strip().split(",")
    return int(width), int(height), pix_fmt


def _select_rawvideo_pix_fmt(channel_count: int, bit_depth: int) -> str:
    if channel_count == 1:
        if bit_depth <= 8:
            return "gray"
        return f"gray{bit_depth}le"
    if bit_depth <= 8:
        return "rgb24"
    return f"gbrp{bit_depth}le"


def _decode_video_item_to_array(
    path: str,
    channel_count: int,
    bit_depth: int,
) -> np.ndarray:
    width, height, _ = _probe_video_item(path)
    pix_fmt = _select_rawvideo_pix_fmt(channel_count, bit_depth)
    result = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            path,
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            pix_fmt,
            "-",
        ],
        capture_output=True,
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg decode failed for {path}\n{detail}")

    dtype = np.uint8 if bit_depth <= 8 else np.uint16
    samples = np.frombuffer(result.stdout, dtype=dtype)
    if pix_fmt.startswith("gbrp"):
        green, blue, red = samples.reshape(3, height, width)
        return np.stack((red, green, blue), axis=-1)
    channels = 1 if channel_count == 1 else 3
    return samples.reshape(height, width, channels).copy()


def _parse_grid_item_payload(data: bytes) -> tuple[int, int, int, int]:
    """Use payload length because some version-zero grids use 32-bit dimensions."""
    if len(data) not in (8, 12):
        raise ValueError(f"Unsupported grid item payload length: {len(data)}")
    dimensions = ">HH" if len(data) == 8 else ">II"
    width, height = struct.unpack_from(dimensions, data, 4)
    return data[2] + 1, data[3] + 1, width, height


def _read_isobmff_grid_image(
    filepath: str,
    item_id: int,
    structure: dict[str, Any],
    temp_dir: str,
) -> np.ndarray:
    tile_ids = structure["refs"].get(("dimg", item_id), [])
    if not tile_ids:
        raise ValueError(f"Grid image item {item_id} has no dimg tile references.")

    grid_data = _dump_isobmff_item_bytes(filepath, item_id, temp_dir)
    rows, cols, output_width, output_height = _parse_grid_item_payload(grid_data)
    if rows * cols != len(tile_ids):
        raise ValueError(
            f"Grid item {item_id} expects {rows * cols} tiles, got {len(tile_ids)}."
        )

    channel_count = _get_isobmff_item_channel_count(structure, item_id)
    bit_depth = _require_isobmff_item_bit_depth(structure, item_id, "grid")
    tile_arrays = []

    for tile_id in tile_ids:
        tile_path = Path(temp_dir) / f"tile_{tile_id}.bitstream"
        param = f"{tile_id}:path={tile_path}"
        _run_mp4box(["MP4Box", "-dump-item", param, filepath])
        tile_arrays.append(
            _decode_video_item_to_array(str(tile_path), channel_count, bit_depth)
        )

    tile_height, tile_width = tile_arrays[0].shape[:2]
    channels = tile_arrays[0].shape[2]
    canvas = np.zeros(
        (rows * tile_height, cols * tile_width, channels),
        dtype=tile_arrays[0].dtype,
    )

    for index, tile in enumerate(tile_arrays):
        row = index // cols
        col = index % cols
        y = row * tile_height
        x = col * tile_width
        canvas[y : y + tile_height, x : x + tile_width] = tile

    return canvas[:output_height, :output_width].copy()


def _read_isobmff_item_image(
    filepath: str,
    item_id: int,
    structure: dict[str, Any],
    temp_dir: str,
) -> np.ndarray:
    item = structure["items"].get(item_id)
    if item is None:
        raise ValueError(f"Image item {item_id} not found.")

    item_type = item.get("type")
    if item_type == "grid":
        return _read_isobmff_grid_image(filepath, item_id, structure, temp_dir)

    item_path = Path(temp_dir) / f"image_item_{item_id}.bitstream"
    param = f"{item_id}:path={item_path}"
    _run_mp4box(["MP4Box", "-dump-item", param, filepath])
    channel_count = _get_isobmff_item_channel_count(structure, item_id)
    bit_depth = _require_isobmff_item_bit_depth(structure, item_id, "image")
    return _decode_video_item_to_array(str(item_path), channel_count, bit_depth)


def _encode_iso21496_metadata(meta: GainmapMetadata) -> bytes:
    """Encode canonical metadata into a binary APP2 payload."""

    def pack_rational(value: float, signed: bool = False) -> bytes:
        fraction = Fraction(value).limit_denominator(100_000)
        lower, upper = (-(2**31), 2**31 - 1) if signed else (0, 2**32 - 1)
        numerator = max(lower, min(upper, fraction.numerator))
        return struct.pack(">iI" if signed else ">II", numerator, fraction.denominator)

    fields = [(getattr(meta, name), signed) for name, signed in _CHANNEL_FIELDS]
    multichannel = meta.is_multichannel or any(
        len(set(values)) > 1 for values, _ in fields
    )
    flags = (0x80 if multichannel else 0) | (0x40 if meta.use_base_colour_space else 0)
    out = bytearray(ISO21496_URN)
    out.extend(struct.pack(">HHB", meta.minimum_version, meta.writer_version, flags))
    out.extend(pack_rational(meta.baseline_hdr_headroom))
    out.extend(pack_rational(meta.alternate_hdr_headroom))
    for channel in range(3 if multichannel else 1):
        for values, signed in fields:
            value = values[0] if len(values) == 1 else values[channel]
            out.extend(pack_rational(value, signed))
    return bytes(out)


def _read_21496_jpeg(filepath: str) -> GainmapPayload:
    """Read both MPF streams, preferring ISO metadata from the gainmap."""
    primary_data, gainmap_data = _split_mpf_container(Path(filepath).read_bytes())
    base_arr, gain_arr = decode_jpeg_streams(
        primary_data, gainmap_data, preserve_gray=False
    )
    base_segments = list(_yield_jpeg_segments(primary_data))
    gain_segments = list(_yield_jpeg_segments(gainmap_data))

    base_icc = _extract_icc(base_segments)
    gain_icc = _extract_icc(gain_segments)

    iso_meta = _find_iso21496_metadata([gain_segments, base_segments])

    if not iso_meta:
        raise ValueError("ISO 21496-1 metadata segment not found.")

    return GainmapPayload(
        baseline=EncodedImage(data=base_arr, bit_depth=8, icc_profile=base_icc),
        gainmap=GainmapPlane(data=gain_arr, bit_depth=8),
        metadata=iso_meta,
        gainmap_icc=gain_icc,
    )


def _read_21496_isobmff(filepath: str) -> GainmapPayload:
    """Read ISO 21496-1 Gainmap HEIF/AVIF file."""
    _check_mp4box_installed()
    _check_ffmpeg_installed()

    last_error: Exception | None = None
    candidate_errors: list[str] = []
    with tempfile.TemporaryDirectory(prefix="hdrconv_21496_") as temp_dir:
        structure = _parse_isobmff_structure(filepath, temp_dir)
        tmap_items = _select_isobmff_tmap_items(structure)
        if not tmap_items:
            raise ValueError(
                f"No tmap item with baseline/gainmap dimg references found: {filepath}"
            )

        for tmap_id, baseline_id, gainmap_id in tmap_items:
            try:
                tmap_data = _dump_isobmff_item_bytes(filepath, tmap_id, temp_dir)
                metadata = _parse_iso21496_metadata(tmap_data)
                baseline_bit_depth = _get_isobmff_item_bit_depth(structure, baseline_id)
                gainmap_bit_depth = _require_isobmff_item_bit_depth(
                    structure, gainmap_id, "gainmap"
                )

                primary = None
                if baseline_id == structure["primary_id"]:
                    try:
                        primary = _read_isobmff_primary_image(
                            filepath, baseline_bit_depth
                        )
                    except Exception:
                        # Fall back to ffmpeg when pillow_heif lacks the codec.
                        primary = None
                if primary is not None:
                    baseline, baseline_icc, baseline_bit_depth = primary
                else:
                    baseline_bit_depth = _require_isobmff_item_bit_depth(
                        structure, baseline_id, "baseline"
                    )
                    baseline = _read_isobmff_item_image(
                        filepath, baseline_id, structure, temp_dir
                    )
                    baseline_icc = None

                gainmap_icc = None
                try:
                    aux_image = _try_read_isobmff_aux_image(
                        filepath, gainmap_id, gainmap_bit_depth
                    )
                except Exception:
                    aux_image = None
                if aux_image is None:
                    gainmap = _read_isobmff_item_image(
                        filepath, gainmap_id, structure, temp_dir
                    )
                else:
                    gainmap, gainmap_icc = aux_image

                return GainmapPayload(
                    baseline=EncodedImage(
                        data=baseline,
                        bit_depth=baseline_bit_depth,
                        icc_profile=baseline_icc,
                    ),
                    gainmap=GainmapPlane(data=gainmap, bit_depth=gainmap_bit_depth),
                    metadata=metadata,
                    gainmap_icc=gainmap_icc,
                )
            except (RuntimeError, ValueError, struct.error) as e:
                last_error = e
                candidate_errors.append(f"tmap item {tmap_id}: {e}")

    raise RuntimeError(
        "Failed to read ISO 21496-1 gainmap from HEIF/AVIF container: "
        f"{filepath}. Candidate errors: {'; '.join(candidate_errors)}"
    ) from last_error


def _detect_21496_container(filepath: str) -> str:
    suffix = Path(filepath).suffix.lower()
    if suffix in JPEG_21496_EXTENSIONS:
        return "jpeg"
    if suffix in ISOBMFF_21496_EXTENSIONS:
        return "isobmff"

    with open(filepath, "rb") as f:
        header = f.read(12)

    if header.startswith(SOI):
        return "jpeg"
    if len(header) >= 12 and header[4:8] == b"ftyp":
        return "isobmff"

    raise ValueError(f"Unsupported ISO 21496-1 container format: {filepath}")


def read_21496(filepath: str) -> GainmapPayload:
    """Read ISO 21496-1 JPEG or HEIF/AVIF. The latter requires MP4Box, ffmpeg and ffprobe."""
    container = _detect_21496_container(filepath)
    if container == "jpeg":
        return _read_21496_jpeg(filepath)
    return _read_21496_isobmff(filepath)


def write_21496(
    data: GainmapPayload,
    filepath: str,
    baseline_quality: int = 100,
    gainmap_quality: int = 100,
) -> None:
    """Write an MPF JPEG with ISO 21496-1 APP2 metadata and separate JPEG qualities (1-100)."""
    try:
        gainmap_stream = encode_gainmap_stream(
            data,
            gainmap_quality,
            build_segment(APP2, _encode_iso21496_metadata(data.metadata)),
        )
        urn_stub = build_segment(APP2, ISO21496_URN + bytes(4))
        Path(filepath).write_bytes(
            encode_mpf_container(data, baseline_quality, gainmap_stream, urn_stub)
        )
    except Exception as e:
        raise RuntimeError(f"Failed to write ISO 21496-1 file: {filepath}") from e

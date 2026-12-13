from pathlib import Path

import numpy as np

from ._profile import decode_tags, s15f16


def _parse_xyz(data: bytes, offset: int, size: int) -> dict[str, object]:
    value_count = max((size - 8) // 12, 0)
    values = [
        [s15f16(data, position + delta) for delta in (0, 4, 8)]
        for position in range(offset + 8, offset + 8 + value_count * 12, 12)
    ]

    return {"type": "XYZ", "count": value_count, "values": values}


def decode_icc_colorants(icc_source: bytes | str | Path) -> dict[str, object]:
    return decode_tags(icc_source, {b"XYZ ": _parse_xyz})


def _require_xyz_triplet(tag_data: dict[str, object], tag_name: str) -> np.ndarray:
    xyz_tag = tag_data.get(tag_name)
    if xyz_tag is None:
        raise ValueError(f"tag not found in ICC profile: {tag_name}")

    if xyz_tag.get("type") != "XYZ" or xyz_tag.get("count") < 1:
        raise ValueError(f"unsupported ICC tag format: {tag_name}")

    return np.asarray(xyz_tag["values"][0], dtype=np.float64)


def read_icc_primaries_matrix(icc_source: bytes | str | Path) -> np.ndarray:
    result = decode_icc_colorants(icc_source)
    tag_data = result["tag_data"]
    red_xyz = _require_xyz_triplet(tag_data, "rXYZ")
    green_xyz = _require_xyz_triplet(tag_data, "gXYZ")
    blue_xyz = _require_xyz_triplet(tag_data, "bXYZ")

    return np.column_stack([red_xyz, green_xyz, blue_xyz]).astype(np.float64)


def read_icc_whitepoint(icc_source: bytes | str | Path) -> np.ndarray:
    result = decode_icc_colorants(icc_source)
    return _require_xyz_triplet(result["tag_data"], "wtpt")


def build_icc_conversion_matrix(
    source_icc: bytes | str | Path, target_icc: bytes | str | Path
) -> np.ndarray:
    """Map linear RGB between profiles using their XYZ colourants."""
    source_matrix = read_icc_primaries_matrix(source_icc)
    target_matrix = read_icc_primaries_matrix(target_icc)
    return np.linalg.inv(target_matrix) @ source_matrix


def convert_array_with_icc_matrix(
    source_icc: bytes | str | Path,
    target_icc: bytes | str | Path,
    img_array: np.ndarray,
) -> np.ndarray:
    """Convert linear RGB samples without applying either profile's tone curve."""
    conversion_matrix = build_icc_conversion_matrix(source_icc, target_icc)
    img_array = np.asarray(img_array, dtype=np.float32)
    return np.tensordot(img_array, conversion_matrix.T, axes=([-1], [0]))

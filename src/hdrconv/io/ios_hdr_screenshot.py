"""Read tiled iOS HDR screenshots using MP4Box and ffmpeg."""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
import tempfile

import cv2
import numpy as np
import pillow_heif

from hdrconv.core import (
    EncodedImage,
    GainmapMetadata,
    GainmapPayload,
    GainmapPlane,
)


def _check_dependencies() -> tuple[bool, list[str]]:
    """Return tool availability and the names of missing tools."""
    missing = []
    if shutil.which("MP4Box") is None:
        missing.append("MP4Box (from GPAC package)")
    if shutil.which("ffmpeg") is None:
        missing.append("ffmpeg")
    return len(missing) == 0, missing


def _get_original_resolution(filepath: str) -> tuple[int, int]:
    """Read the uncropped display dimensions without decoding tiles."""
    return pillow_heif.open_heif(filepath, convert_hdr_to_8bit=False).size


def _item_ids(file_path: str, item_type: str) -> list[int]:
    result = subprocess.run(
        ["MP4Box", "-info", file_path], capture_output=True, text=True
    )
    ids = []
    for line in result.stderr.splitlines() + result.stdout.splitlines():
        if item_type == "tmap" and "Item #" not in line:
            continue
        if f"type {item_type}" in line and (match := re.search(r"ID\s+(\d+)", line)):
            ids.append(int(match[1]))
    return ids


def _get_hvc1_ids(file_path: str) -> list[int]:
    return sorted(_item_ids(file_path, "hvc1"))


def _split_ids_into_groups(ids: list[int]) -> list[list[int]]:
    """Split non-contiguous IDs into separate groups."""
    groups: list[list[int]] = []
    for item_id in ids:
        if not groups or item_id > groups[-1][-1] + 1:
            groups.append([])
        groups[-1].append(item_id)
    return groups


def _dump_item(filepath: str, item_id: int, path: str) -> None:
    subprocess.run(
        ["MP4Box", "-dump-item", f"{item_id}:path={path}", filepath],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _decode_tile_to_png16(raw_path: str, png_path: str) -> None:
    """Decode a raw HEVC tile to a lossless 16-bit RGB PNG with ffmpeg."""
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            raw_path,
            "-c:v",
            "png",
            "-pix_fmt",
            "rgb48be",
            png_path,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _load_png16_rgb(path: str) -> np.ndarray:
    """Load a 16-bit RGB PNG tile as a uint16 numpy array.

    Uses cv2 because PIL truncates 16-bit-per-channel RGB PNGs to 8 bits.
    """
    arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ValueError(f"Failed to load tile image: {path}")
    return arr[:, :, ::-1]  # BGR -> RGB


def _read_tile(filepath: str, temp_dir: str, item_id: int) -> np.ndarray:
    raw_path = os.path.join(temp_dir, f"{item_id}.hvc")
    png_path = os.path.join(temp_dir, f"{item_id}.png")
    _dump_item(filepath, item_id, raw_path)
    if not os.path.isfile(raw_path) or os.path.getsize(raw_path) == 0:
        raise ValueError(f"Failed to extract HEVC tile {item_id}")
    _decode_tile_to_png16(raw_path, png_path)
    tile = _load_png16_rgb(png_path)
    os.remove(raw_path)
    os.remove(png_path)
    return tile


def _decode_triplet(integer: int, fraction: int, denominator: int) -> float:
    return (integer + fraction / 65535.0) / denominator


def _parse_gainmapmax_from_tmap_u16(u16: list[int]) -> float:
    """iOS repeats the gain triplet eight words after its first occurrence."""
    for start in (7, 8):
        repeat_start = start + 8
        if repeat_start + 2 >= len(u16):
            continue

        triplet = u16[start : start + 3]
        repeated_triplet = u16[repeat_start : repeat_start + 3]
        if triplet != repeated_triplet:
            continue

        if triplet[2] == 0:
            continue

        return _decode_triplet(*triplet)

    raise ValueError(
        "Unable to parse gainmapmax from tmap data: unsupported iOS tmap layout"
    )


def _dump_tmap_bytes(file_path: str, temp_dir: str) -> bytes | None:
    ids = _item_ids(file_path, "tmap")
    if not ids:
        return None
    tmp_path = os.path.join(temp_dir, "tmap.tmp")
    _dump_item(file_path, ids[0], tmp_path)
    if not os.path.exists(tmp_path):
        return None
    with open(tmp_path, "rb") as stream:
        return stream.read()


def _parse_gainmapmax_offset_from_tmap(tmap_data: bytes) -> tuple[float, float]:
    """Read the maximum gain and combine the two offset fields in the iOS tmap."""
    if len(tmap_data) % 2:
        raise ValueError(f"tmap data length is not multiple of 2: {len(tmap_data)}")
    u16 = [word for (word,) in struct.iter_unpack(">H", tmap_data)]

    if len(u16) <= 29:
        raise ValueError(
            f"tmap data too short: expected at least 30 u16 values, got {len(u16)}"
        )

    gainmapmax = _parse_gainmapmax_from_tmap_u16(u16)
    offset_1 = _decode_triplet(*u16[23:26])
    offset_2 = _decode_triplet(*u16[27:30])
    if abs(offset_1 - offset_2) < 1e-9:
        return gainmapmax, offset_1
    return gainmapmax, (offset_1 + offset_2) / 2.0


def _select_grid_layout(
    tile_count: int,
    tile_size: int,
    real_width: int | None = None,
    real_height: int | None = None,
) -> tuple[int, int]:
    """Select the tile grid that best matches the real image dimensions."""
    candidates = []

    for cols in range(1, tile_count + 1):
        if tile_count % cols != 0:
            continue

        rows = tile_count // cols
        canvas_w = cols * tile_size
        canvas_h = rows * tile_size

        if real_width is not None and canvas_w < real_width:
            continue
        if real_height is not None and canvas_h < real_height:
            continue

        if real_width is not None and real_height is not None:
            aspect_error = abs((canvas_w / canvas_h) - (real_width / real_height))
            orientation_mismatch = int(
                (canvas_w >= canvas_h) != (real_width >= real_height)
            )
        else:
            aspect_error = abs(cols - rows)
            orientation_mismatch = 0

        candidates.append(
            (
                orientation_mismatch,
                aspect_error,
                abs(cols - rows),
                cols,
                rows,
            )
        )

    if candidates:
        _, _, _, cols, rows = min(candidates)
        return cols, rows

    raise ValueError(f"Unable to infer grid layout for tile_count={tile_count}")


def read_ios_hdr_screenshot(
    filepath: str,
    grid_cols: int | None = None,
    grid_rows: int | None = None,
    tile_size: int = 512,
    real_width: int | None = None,
    real_height: int | None = None,
) -> GainmapPayload:
    """Decode the first two HEVC tile groups as a 16-bit baseline and RGB gainmap.

    Missing image dimensions come from HEIC metadata. When either grid
    dimension is omitted, the first tile determines the square tile size.
    The baseline has no ICC profile; supply ``Primaries.P3_D65`` when resolving it.
    Requires MP4Box and ffmpeg on PATH.
    """
    available, missing = _check_dependencies()
    if not available:
        raise RuntimeError(
            f"Missing required external tools: {', '.join(missing)}. "
            "Please install them and ensure they are in PATH."
        )

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    with tempfile.TemporaryDirectory(
        prefix="ios_hdr_", ignore_cleanup_errors=True
    ) as temp_dir:
        all_ids = _get_hvc1_ids(filepath)
        if not all_ids:
            raise ValueError("No hvc1 streams found in file")

        groups = _split_ids_into_groups(all_ids)
        if len(groups) < 2:
            group_sizes = [len(g) for g in groups]
            raise ValueError(
                "Expected at least 2 image groups (main + gainmap), "
                f"found {len(groups)} group(s) with sizes {group_sizes} "
                f"from hvc1 item IDs {all_ids}"
            )

        main_ids, gainmap_ids = groups[:2]
        if real_width is None or real_height is None:
            orig_width, orig_height = _get_original_resolution(filepath)
            real_width = real_width or orig_width
            real_height = real_height or orig_height

        first_tile = None
        if grid_cols is None or grid_rows is None:
            first_tile = _read_tile(filepath, temp_dir, main_ids[0])
            tile_size = first_tile.shape[1]
            detected_cols, detected_rows = _select_grid_layout(
                len(main_ids), tile_size, real_width, real_height
            )
            grid_cols = grid_cols or detected_cols
            grid_rows = grid_rows or detected_rows

        def assemble(ids: list[int], first: np.ndarray | None = None) -> np.ndarray:
            expected_tiles = grid_cols * grid_rows
            if len(ids) != expected_tiles:
                raise ValueError(
                    f"Expected {expected_tiles} tiles but extracted {len(ids)}"
                )
            canvas = np.zeros(
                (grid_rows * tile_size, grid_cols * tile_size, 3), dtype=np.uint16
            )
            for index, item_id in enumerate(ids):
                tile = (
                    first
                    if index == 0 and first is not None
                    else _read_tile(filepath, temp_dir, item_id)
                )
                row, col = divmod(index, grid_cols)
                top, left = row * tile_size, col * tile_size
                canvas[top : top + tile.shape[0], left : left + tile.shape[1]] = tile
            return canvas[:real_height, :real_width].copy()

        main_image = assemble(main_ids, first_tile)
        gainmap_image = assemble(gainmap_ids)
        tmap_data = _dump_tmap_bytes(filepath, temp_dir)
        if tmap_data is None:
            raise ValueError("No tmap metadata found in file")

        gainmapmax, offset = _parse_gainmapmax_offset_from_tmap(tmap_data)

        metadata = GainmapMetadata(
            alternate_hdr_headroom=gainmapmax,
            is_multichannel=True,
            gainmap_min=(0.0,) * 3,
            gainmap_max=(gainmapmax,) * 3,
            gainmap_gamma=(1.0,) * 3,
            baseline_offset=(offset,) * 3,
            alternate_offset=(offset,) * 3,
        )
        # ffmpeg expands the HEVC samples to the full 16-bit PNG range.
        return GainmapPayload(
            baseline=EncodedImage(data=main_image, bit_depth=16),
            gainmap=GainmapPlane(data=gainmap_image, bit_depth=16),
            metadata=metadata,
        )

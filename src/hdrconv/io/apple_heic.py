"""Read Apple HEIC base images, auxiliary gainmaps and headroom."""

import shutil
from pathlib import Path

import numpy as np
import pillow_heif
from exiftool import ExifToolHelper
from PIL import Image

from hdrconv.core import AppleHeicData
from hdrconv.identify.apple_heic import HDR_GAIN_MAP_URN


def _heif_image_to_uint8_array(image) -> np.ndarray:
    """Decode padded HEIF rows, keeping the high byte of 16-bit samples.

    Pillow cannot decode pillow_heif raw 16-bit RGB modes directly.
    """
    mode = image.mode
    if mode.endswith(";16"):
        channels = {"RGB;16": 3, "RGBA;16": 4, "L;16": 1}.get(mode)
        if channels is None:
            raise ValueError(f"Unsupported HEIF image mode: {mode}")
        width, height = image.size
        arr = np.frombuffer(image.data, dtype=np.uint16).reshape(
            height, image.stride // 2
        )[:, : width * channels]
        if channels > 1:
            arr = arr.reshape(height, width, channels)
        return (arr >> 8).astype(np.uint8)

    pil_image = Image.frombytes(
        mode,
        image.size,
        image.data,
        "raw",
        mode,
        image.stride,
    )
    return np.array(pil_image)


def _read_base_gain_map_and_icc(
    input_path: str,
) -> tuple[np.ndarray, np.ndarray | None, bytes | None]:
    """Read the Apple HEIC base image, gain map, and embedded ICC profile."""
    heif_file = pillow_heif.read_heif(input_path, convert_hdr_to_8bit=False)
    base_image_np = _heif_image_to_uint8_array(heif_file)

    gain_map_np = None
    gain_map_ids = heif_file.info.get("aux", {}).get(HDR_GAIN_MAP_URN)
    if gain_map_ids:
        gain_map_id = gain_map_ids[0]
        try:
            gain_map_np = _heif_image_to_uint8_array(
                heif_file.get_aux_image(gain_map_id)
            )
        except Exception as error:
            print(f"Warning: Unable to extract gain map with ID {gain_map_id}: {error}")

    return base_image_np, gain_map_np, heif_file.info.get("icc_profile")


def read_base_and_gain_map(input_path: str) -> tuple[np.ndarray, np.ndarray | None]:
    """Read the base and optional gainmap without ICC or headroom metadata."""
    base, gainmap, _ = _read_base_gain_map_and_icc(input_path)
    return base, gainmap


def _check_exiftool_installed() -> None:
    """Require exiftool on PATH."""
    if shutil.which("exiftool") is None:
        raise RuntimeError(
            "exiftool is not installed or not found in PATH. "
            "Please install exiftool:\n"
            "  - macOS: brew install exiftool\n"
            "  - Ubuntu/Debian: sudo apt-get install libimage-exiftool-perl\n"
            "  - Windows: Download from https://exiftool.org/"
        )


def get_headroom(file_path: str | Path, use_makernote: bool = False) -> float:
    """Read the peak brightness multiplier with exiftool.

    Prefer XMP unless ``use_makernote`` is true. Fall back to the other
    source when the preferred metadata is missing.

    See https://developer.apple.com/documentation/appkit/applying-apple-hdr-effect-to-your-photos
    """
    _check_exiftool_installed()

    target_tags = [
        "XMP:HDRGainMapHeadroom",
        "MakerNotes:HDRHeadroom",
        "MakerNotes:HDRGain",
    ]

    try:
        with ExifToolHelper() as et:
            metadata = et.get_tags(file_path, tags=target_tags)[0]
    except FileNotFoundError as e:
        raise RuntimeError(
            "exiftool executable not found. Please ensure exiftool is installed "
            "and accessible in your PATH."
        ) from e

    headroom = metadata.get("MakerNotes:HDRHeadroom")
    gain = metadata.get("MakerNotes:HDRGain")
    missing_notes = headroom is None or gain is None
    if "XMP:HDRGainMapHeadroom" in metadata and (not use_makernote or missing_notes):
        return float(metadata["XMP:HDRGainMapHeadroom"])
    if missing_notes:
        raise ValueError(
            "Cannot extract HDR headroom: neither XMP:HDRGainMapHeadroom nor "
            "MakerNotes:HDRHeadroom/HDRGain found in file metadata."
        )

    if headroom < 1.0:
        stops = 1.8 - 20.0 * gain if gain <= 0.01 else 1.601 - 0.101 * gain
    else:
        stops = 3.0 - 70.0 * gain if gain <= 0.01 else 2.303 - 0.303 * gain
    return 2.0 ** max(stops, 0.0)


def read_apple_heic(filepath: str) -> AppleHeicData:
    """Read the base, ICC profile, gainmap and headroom. Requires exiftool."""

    base, gainmap, icc_profile = _read_base_gain_map_and_icc(filepath)
    headroom = get_headroom(filepath)

    if base is None or gainmap is None or headroom is None:
        raise ValueError(f"Failed to read Apple HEIC data from {filepath}")

    return AppleHeicData(
        base=base, gainmap=gainmap, headroom=headroom, icc_profile=icc_profile
    )

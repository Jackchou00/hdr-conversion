"""Identify Apple HEIC gainmaps without decoding pixels."""

import pillow_heif

HDR_GAIN_MAP_URN = "urn:com:apple:photo:2020:aux:hdrgainmap"


def has_gain_map(input_path: str) -> bool:
    """Check for the Apple gainmap URN without validating the auxiliary image."""
    heif_file = pillow_heif.open_heif(input_path, convert_hdr_to_8bit=False)
    return HDR_GAIN_MAP_URN in heif_file.info.get("aux", {})

"""HDR format I/O operations.

This module provides functions for reading and writing various HDR formats:

- ISO 21496-1 (Adaptive Gainmap): `read_21496`, `write_21496`
- ISO 22028-5 (pure HDR): `read_22028` (AVIF/PNG/TIFF), `write_22028_pq`
- Apple HEIC with gainmap: `read_apple_heic`
- iOS HDR screenshot: `read_ios_hdr_screenshot`

JPEG building blocks (encode a plain JPEG and embed ICC/APPn segments
without PIL): `encode_jpeg`, `build_icc_segments`, `insert_segments`.
"""

from ._jpeg import build_icc_segments, encode_jpeg, insert_segments
from .apple_heic import read_apple_heic
from .ios_hdr_screenshot import read_ios_hdr_screenshot
from .iso21496 import read_21496, write_21496
from .iso22028 import read_22028, write_22028_pq
from .ultrahdr import read_ultrahdr, write_ultrahdr

__all__ = [
    "build_icc_segments",
    "encode_jpeg",
    "insert_segments",
    "read_21496",
    "read_22028",
    "read_apple_heic",
    "read_ios_hdr_screenshot",
    "read_ultrahdr",
    "write_21496",
    "write_22028_pq",
    "write_ultrahdr",
]

"""Read and write HDR files without inferring colour spaces."""

from ._jpeg import build_icc_segments, encode_jpeg, insert_segments
from .apple_heic import read_apple_heic
from .ios_hdr_screenshot import read_ios_hdr_screenshot
from .iso21496 import read_21496, write_21496
from .iso22028 import read_22028, write_22028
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
    "write_22028",
    "write_ultrahdr",
]

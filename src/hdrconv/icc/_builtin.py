"""Canonical profiles for gainmap encoding."""

from functools import cache
from importlib.resources import files
from pathlib import Path

from hdrconv.core import Primaries, Transfer

_SPACES = {
    Primaries.SRGB_709: "srgb",
    Primaries.P3_D65: "p3",
    Primaries.BT2020: "bt2020",
}
_TRANSFERS = {Transfer.SRGB: "sdr", Transfer.PQ: "pq", Transfer.HLG: "hlg"}


@cache
def builtin_icc(primaries: Primaries, transfer: Transfer) -> bytes:
    """Load a packaged profile, or its source file in an editable checkout."""
    profiles = files("hdrconv.icc").joinpath("profiles")
    if not profiles.is_dir():
        profiles = Path(__file__).resolve().parents[3] / "icc"
    filename = f"{_SPACES[primaries]}_{_TRANSFERS[transfer]}.icc"
    return profiles.joinpath(filename).read_bytes()

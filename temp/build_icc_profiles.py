"""Generate the repository's ICC v4.4 RGB profiles without source assets."""

from __future__ import annotations

import argparse
import io
import struct
from hashlib import md5
from pathlib import Path

import colour
import numpy as np
from colour.adaptation import matrix_chromatic_adaptation_VonKries
from PIL import ImageCms

OUT = Path(__file__).resolve().parents[1] / "icc"
D50 = np.array([0.9642, 1.0, 0.8249])  # ICC PCS illuminant
D65_XY = (0.3127, 0.3290)
D65 = colour.xy_to_XYZ(D65_XY)
CHAD = matrix_chromatic_adaptation_VonKries(D65, D50, transform="Bradford")

SPACES = {
    "srgb": ("sRGB", 1),
    "p3": ("Display P3", 12),
    "bt2020": ("ITU-R BT.2020", 9),
}
TRANSFERS = {"sdr": ("sRGB transfer", None), "pq": ("PQ", 16), "hlg": ("HLG", 18)}


def fixed(values: np.ndarray | tuple[float, ...]) -> bytes:
    return b"".join(struct.pack(">i", round(float(value) * 65536)) for value in values)


def mluc(text: str) -> bytes:
    encoded = text.encode("utf-16-be")
    return (
        b"mluc\0\0\0\0"
        + struct.pack(">II4sII", 1, 12, b"enUS", len(encoded), 28)
        + encoded
    )


def xyz(values: np.ndarray) -> bytes:
    return b"XYZ \0\0\0\0" + fixed(values)


def sdr_curve() -> bytes:
    # Keep an sRGB fallback for readers that do not handle the cicp tag.
    # ICC parametricCurveType 3: (a*x+b)**g above d, c*x below.
    return (
        b"para\0\0\0\0"
        + struct.pack(">HH", 3, 0)
        + fixed((2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045))
    )


def build_profile(space: str, transfer: str) -> bytes:
    space_name, primaries_code = SPACES[space]
    transfer_name, transfer_code = TRANSFERS[transfer]
    primaries = colour.RGB_COLOURSPACES[space_name].primaries
    colorants = CHAD @ colour.normalised_primary_matrix(primaries, D65_XY)
    trc = sdr_curve()
    tags = {
        b"desc": mluc(f"{space_name} ({transfer_name})"),
        b"cprt": mluc("MIT License (hdr-conversion contributors)"),
        b"wtpt": xyz(D50),
        b"chad": b"sf32\0\0\0\0" + fixed(CHAD.ravel()),
        b"rXYZ": xyz(colorants[:, 0]),
        b"gXYZ": xyz(colorants[:, 1]),
        b"bXYZ": xyz(colorants[:, 2]),
        b"rTRC": trc,
        b"gTRC": trc,
        b"bTRC": trc,
    }
    if transfer_code is not None:
        # CICP matrix 0 and range 1 describe full-range RGB.
        tags[b"cicp"] = b"cicp\0\0\0\0" + bytes((primaries_code, transfer_code, 0, 1))

    header = bytearray(128)
    struct.pack_into(">I4s4s4s", header, 8, 0x04400000, b"mntr", b"RGB ", b"XYZ ")
    struct.pack_into(">6H", header, 24, 2026, 1, 1, 0, 0, 0)  # deterministic date
    header[36:40] = b"acsp"
    header[68:80] = fixed(D50)

    table = bytearray(struct.pack(">I", len(tags)))
    body = bytearray()
    body_start = 128 + 4 + 12 * len(tags)
    offsets = {}
    for signature, payload in tags.items():
        if payload not in offsets:
            offsets[payload] = body_start + len(body)
            body.extend(payload)
            body.extend(bytes(-len(payload) % 4))
        table.extend(struct.pack(">4sII", signature, offsets[payload], len(payload)))

    profile = header + table + body
    struct.pack_into(">I", profile, 0, len(profile))
    # Profile flags, rendering intent and ID are already zero for the ICC ID hash.
    profile[84:100] = md5(profile, usedforsecurity=False).digest()
    return bytes(profile)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    out = parser.parse_args().output_dir
    profiles = {
        f"{space}_{transfer}.icc": build_profile(space, transfer)
        for space in SPACES
        for transfer in (TRANSFERS if space != "srgb" else ("sdr",))
    }
    for data in profiles.values():
        ImageCms.getOpenProfile(io.BytesIO(data))

    out.mkdir(parents=True, exist_ok=True)
    for name, data in profiles.items():
        path = out / name
        path.write_bytes(data)
        print(f"{path}: {len(data)} bytes")


if __name__ == "__main__":
    main()

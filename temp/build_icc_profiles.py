"""Build clean ICC fixtures for the project's icc/ directory."""

from __future__ import annotations

import io
import struct
import sys
from pathlib import Path

import numpy as np
from colour.adaptation import matrix_chromatic_adaptation_VonKries
from PIL import ImageCms

sys.path.insert(0, str(Path(__file__).resolve().parent))
import icc_infer_probe as probe  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "icc"

D50 = np.array([0.96422, 1.0, 0.82521])
D65 = np.array([0.95047, 1.0, 1.08883])
CHAD = matrix_chromatic_adaptation_VonKries(D50, D65, transform="Bradford")
CHAD_PAYLOAD = (
    b"sf32"
    + bytes(4)
    + struct.pack(">9i", *(int(round(v * 65536)) for v in CHAD.ravel()))
)

KEEP_TAGS = {"rXYZ", "gXYZ", "bXYZ", "wtpt", "chad", "rTRC", "gTRC", "bTRC"}


def entries(icc: bytes) -> list[tuple[str, int, int]]:
    count = struct.unpack_from(">I", icc, 128)[0]
    result = []
    for i in range(count):
        off = 132 + i * 12
        sig = icc[off : off + 4].decode("ascii", errors="replace")
        data_off, size = struct.unpack_from(">II", icc, off + 4)
        result.append((sig, data_off, size))
    return result


def build(
    source: bytes,
    cicp: tuple[int, int, int, int] | None,
    trc_source: bytes | None = None,
) -> bytes:
    """Rebuild a minimal profile from `source`; `trc_source` overrides the TRC tags."""
    kept = [(sig, off, size) for sig, off, size in entries(source) if sig in KEEP_TAGS]
    sigs = [sig for sig, _, _ in kept]
    payloads = {sig: source[off : off + size] for sig, off, size in kept}

    payloads["chad"] = CHAD_PAYLOAD
    if "chad" not in sigs:
        sigs.append("chad")

    if trc_source is not None:
        for sig, off, size in entries(trc_source):
            if sig in {"rTRC", "gTRC", "bTRC"}:
                payloads[sig] = trc_source[off : off + size]

    if cicp is not None:
        payloads["cicp"] = b"cicp" + bytes(4) + bytes(cicp)
        if "cicp" not in sigs:
            sigs.append("cicp")

    table_size = 4 + 12 * len(sigs)
    body = bytearray()
    table = bytearray(struct.pack(">I", len(sigs)))

    for sig in sigs:
        while (128 + table_size + len(body)) % 4:
            body.append(0)
        offset = 128 + table_size + len(body)
        payload = payloads[sig]
        table += sig.encode("ascii") + struct.pack(">II", offset, len(payload))
        body += payload

    out = bytearray(source[:128]) + table + body
    struct.pack_into(">I", out, 0, len(out))
    return bytes(out)


def main() -> None:
    OUT.mkdir(exist_ok=True)

    srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    p3 = probe.extract_icc(Path("images/appleheic.HEIC"))["baseline"]
    bt2020 = Path("temp/iso21496_gainmap.icc").read_bytes()
    assert p3 is not None

    srgb_profile = build(srgb, None)
    p3_profile = build(p3, None)
    profiles = {
        "srgb_sdr.icc": srgb_profile,
        "p3_sdr.icc": p3_profile,
        # BT.2020 SDR = BT.2020 primaries + sRGB (709) TRC.
        "bt2020_sdr.icc": build(bt2020, None, trc_source=srgb_profile),
        "p3_hlg.icc": build(p3, (12, 18, 1, 1)),
        "p3_pq.icc": build(p3, (12, 16, 1, 1)),
        "bt2020_hlg.icc": build(bt2020, (9, 18, 9, 1)),
        "bt2020_pq.icc": build(bt2020, (9, 16, 9, 1)),
    }

    for name, data in profiles.items():
        profile = ImageCms.ImageCmsProfile(io.BytesIO(data))
        _ = profile.profile  # force Pillow to parse the profile
        path = OUT / name
        path.write_bytes(data)
        print(f"{path}: {len(data)} bytes")


if __name__ == "__main__":
    main()

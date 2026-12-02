"""Probe ICC profiles in images/ and test tag inference heuristics."""

from __future__ import annotations

import struct
import warnings
from pathlib import Path

import colour
import numpy as np
import pillow_heif

warnings.filterwarnings("ignore")

from hdrconv.icc.colorconvert import read_icc_primaries_matrix, read_icc_whitepoint
from hdrconv.icc.transfer import decode_icc, linearize_array_with_icc
from hdrconv.io.iso21496 import _extract_icc, _split_mpf_container, _yield_jpeg_segments

IMAGES = Path("images")

TARGET_PRIMARIES = {
    "SRGB_709": colour.RGB_COLOURSPACES["sRGB"].primaries,
    "P3_D65": colour.RGB_COLOURSPACES["Display P3"].primaries,
    "BT2020": colour.RGB_COLOURSPACES["ITU-R BT.2020"].primaries,
}

CICP_PRIMARIES = {1: "SRGB_709", 9: "BT2020", 12: "P3_D65"}
CICP_TRANSFER = {1: "SRGB", 6: "SRGB", 13: "SRGB", 16: "PQ", 18: "HLG"}

# ICC rXYZ/gXYZ/bXYZ are PCS D50 values; compare against D65 colourspaces.
D50_XYZ = np.array([0.96422, 1.0, 0.82521])
D65_XYZ = np.array([0.95047, 1.0, 1.08883])


def xy_from_xyz_matrix(matrix: np.ndarray) -> np.ndarray:
    xyz = np.asarray(matrix, dtype=np.float64).T  # rows are R/G/B
    return xyz[:, :2] / xyz.sum(axis=1, keepdims=True)


def xy_from_xyz(xyz: np.ndarray) -> np.ndarray:
    xyz = np.asarray(xyz, dtype=np.float64)
    return xyz[:2] / xyz.sum()


def tag_table(icc: bytes) -> dict[str, tuple[int, int, bytes]]:
    count = struct.unpack(">I", icc[128:132])[0]
    tags: dict[str, tuple[int, int, bytes]] = {}
    for i in range(count):
        off = 132 + i * 12
        sig = icc[off : off + 4].decode("ascii", errors="replace")
        data_off, size = struct.unpack(">II", icc[off + 4 : off + 12])
        tags[sig] = (data_off, size, icc[data_off : data_off + min(size, 32)])
    return tags


def parse_cicp(icc: bytes, tags: dict[str, tuple[int, int, bytes]]) -> dict | None:
    if "cicp" not in tags:
        return None
    off, size, preview = tags["cicp"]
    payload = icc[off : off + size]
    if payload[:4] == b"cicp":
        vals = payload[8:12]
    else:
        vals = payload[:4]
    if len(vals) < 4:
        return None
    return {
        "primaries_code": vals[0],
        "transfer_code": vals[1],
        "matrix_code": vals[2],
        "range_code": vals[3],
        "preview": preview.hex(),
    }


def infer_primaries_from_icc(icc: bytes) -> tuple[str | None, dict[str, float]]:
    matrix = read_icc_primaries_matrix(icc)  # columns are PCS D50 colorants
    adapted = colour.chromatic_adaptation(
        matrix.T, D50_XYZ, D65_XYZ, method="Von Kries", transform="Bradford"
    )
    observed = xy_from_xyz_matrix(adapted.T)
    distances: dict[str, float] = {}
    for name, target in TARGET_PRIMARIES.items():
        distances[name] = float(np.abs(observed - target).max())
    best = min(distances, key=distances.get)
    # All three primaries must be close in xy.
    return (best if distances[best] < 0.005 else None), distances


def infer_transfer_from_trc(icc: bytes) -> tuple[str | None, dict[str, object]]:
    decoded = decode_icc(icc)
    trc = next(
        (decoded["tag_data"][sig] for sig in ("rTRC", "gTRC", "bTRC") if sig in decoded["tag_data"]),
        None,
    )
    info: dict[str, object] = {"trc": trc}

    x = np.linspace(0.0, 1.0, 101, dtype=np.float32)
    try:
        actual = linearize_array_with_icc(icc, x)
    except Exception as exc:
        info["linearize_error"] = repr(exc)
        return None, info

    candidates = {
        "LINEAR": x,
        "SRGB": colour.eotf(x, "sRGB").astype(np.float32),
        "PQ": (colour.eotf(x, "ITU-R BT.2100 PQ") / 10000.0).astype(np.float32),
    }
    rmse = {
        name: float(np.sqrt(np.mean((actual - values) ** 2)))
        for name, values in candidates.items()
    }
    info["rmse"] = rmse
    best = min(rmse, key=rmse.get)
    return (best if rmse[best] < 0.01 else None), info


def extract_jpeg_icc(path: Path) -> dict[str, bytes | None]:
    raw = path.read_bytes()
    try:
        primary, gainmap = _split_mpf_container(raw)
    except Exception:
        primary, gainmap = raw, b""
    if not gainmap:
        primary, gainmap = raw, b""
    return {
        "baseline": _extract_icc(list(_yield_jpeg_segments(primary))),
        "gainmap": _extract_icc(list(_yield_jpeg_segments(gainmap))) if gainmap else None,
    }


def extract_heif_icc(path: Path) -> dict[str, bytes | None]:
    try:
        heif = pillow_heif.read_heif(str(path), convert_hdr_to_8bit=False)
        return {"baseline": heif.info.get("icc_profile"), "gainmap": None}
    except Exception as exc:
        return {"baseline": None, "gainmap": None, "error": repr(exc)}  # type: ignore[dict-item]


def extract_icc(path: Path) -> dict[str, bytes | None]:
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        return extract_jpeg_icc(path)
    return extract_heif_icc(path)


def main() -> None:
    for path in sorted(IMAGES.iterdir()):
        if not path.is_file():
            continue
        print(f"\n=== {path.name} ===")
        profiles = extract_icc(path)
        for role, icc in profiles.items():
            if role == "error" or not icc:
                print(f"  {role}: none" + (f" ({profiles['error']})" if role == "error" else ""))
                continue
            tags = tag_table(icc)
            cicp = parse_cicp(icc, tags)
            primaries, distances = infer_primaries_from_icc(icc)
            transfer, trc_info = infer_transfer_from_trc(icc)

            cicp_primaries = None
            cicp_transfer = None
            if cicp:
                cicp_primaries = CICP_PRIMARIES.get(cicp["primaries_code"])
                cicp_transfer = CICP_TRANSFER.get(cicp["transfer_code"])

            try:
                wp = xy_from_xyz(read_icc_whitepoint(icc))
                wp_text = f"wp=({wp[0]:.4f},{wp[1]:.4f})"
            except Exception:
                wp_text = "wp=?"

            print(
                f"  {role}: {len(icc)} bytes, tags={sorted(tags)}, {wp_text}"
            )
            print(f"    cicp={cicp}")
            print(f"    primaries: xy={distances}, inferred={primaries}, cicp={cicp_primaries}")
            print(f"    transfer : trc={trc_info}, inferred={transfer}, cicp={cicp_transfer}")


if __name__ == "__main__":
    main()

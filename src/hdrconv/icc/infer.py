"""Infer color tags from ICC profiles."""

from __future__ import annotations

import struct
from dataclasses import dataclass

import colour
import numpy as np
from colour.adaptation import matrix_chromatic_adaptation_VonKries

from hdrconv.core import Primaries, Transfer, Usage
from hdrconv.icc.colorconvert import read_icc_primaries_matrix
from hdrconv.icc.transfer import linearize_array_with_icc

_D50 = np.array([0.96422, 1.0, 0.82521])
_D65 = np.array([0.95047, 1.0, 1.08883])
_FIXED_ADAPTATION = matrix_chromatic_adaptation_VonKries(
    _D50, _D65, transform="Bradford"
)

_PRIMARY_TARGETS = {
    Primaries.SRGB_709: colour.RGB_COLOURSPACES["sRGB"].primaries,
    Primaries.P3_D65: colour.RGB_COLOURSPACES["Display P3"].primaries,
    Primaries.BT2020: colour.RGB_COLOURSPACES["ITU-R BT.2020"].primaries,
}
_CICP_PRIMARIES = {1: Primaries.SRGB_709, 9: Primaries.BT2020, 12: Primaries.P3_D65}
_CICP_TRANSFER = {
    1: Transfer.SRGB,
    6: Transfer.SRGB,
    13: Transfer.SRGB,
    16: Transfer.PQ,
    18: Transfer.HLG,
}
_PRIMARY_THRESHOLD = 0.005
_TRANSFER_THRESHOLD = 0.01


@dataclass(frozen=True, slots=True)
class CICP:
    colour_primaries: int
    transfer_characteristics: int
    matrix_coefficients: int
    video_full_range: bool


@dataclass(frozen=True, slots=True)
class ICCInference:
    primaries: Primaries | None
    transfer: Transfer | None
    primaries_source: str = "unknown"
    transfer_source: str = "unknown"
    primaries_error: float | None = None
    transfer_error: float | None = None


def _tag_payload(icc: bytes, signature: str) -> bytes | None:
    if len(icc) < 132:
        return None
    count = struct.unpack_from(">I", icc, 128)[0]
    for i in range(count):
        offset = 132 + i * 12
        if offset + 12 > len(icc):
            break
        if icc[offset : offset + 4].decode("ascii", errors="replace") != signature:
            continue
        data_offset, size = struct.unpack_from(">II", icc, offset + 4)
        return icc[data_offset : data_offset + size]
    return None


def read_cicp(icc: bytes) -> CICP | None:
    payload = _tag_payload(icc, "cicp")
    if payload is None or len(payload) < 12 or payload[:4] != b"cicp":
        return None
    colour_primaries, transfer, matrix, full_range = payload[8:12]
    return CICP(colour_primaries, transfer, matrix, bool(full_range))


def _read_chad(icc: bytes) -> np.ndarray | None:
    payload = _tag_payload(icc, "chad")
    if payload is None or len(payload) < 44 or payload[:4] != b"sf32":
        return None
    values = struct.unpack_from(">9i", payload, 8)
    matrix = np.asarray(values, dtype=np.float64).reshape(3, 3) / 65536.0
    if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-6:
        return None
    return matrix


def _xy_from_columns(matrix: np.ndarray) -> np.ndarray:
    xyz = np.asarray(matrix, dtype=np.float64).T
    return xyz[:, :2] / xyz.sum(axis=1, keepdims=True)


def infer_primaries(icc: bytes) -> tuple[Primaries | None, str, float | None]:
    cicp = read_cicp(icc)
    if cicp is not None:
        primaries = _CICP_PRIMARIES.get(cicp.colour_primaries)
        if primaries is not None:
            return primaries, "cicp", 0.0

    pcs = read_icc_primaries_matrix(icc)
    candidates = [("pcs", pcs)]
    chad = _read_chad(icc)
    if chad is not None:
        candidates.append(("chad", np.linalg.inv(chad) @ pcs))
    candidates.append(("bradford", _FIXED_ADAPTATION @ pcs))

    best: tuple[float, Primaries, str] | None = None
    for source, matrix in candidates:
        observed = _xy_from_columns(matrix)
        for primaries, target in _PRIMARY_TARGETS.items():
            error = float(np.abs(observed - target).max())
            if best is None or error < best[0]:
                best = (error, primaries, source)

    if best is None:
        return None, "unknown", None
    error, primaries, source = best
    if error <= _PRIMARY_THRESHOLD:
        return primaries, source, error
    return None, "unknown", error


def infer_transfer(icc: bytes) -> tuple[Transfer | None, str, float | None]:
    cicp = read_cicp(icc)
    if cicp is not None:
        transfer = _CICP_TRANSFER.get(cicp.transfer_characteristics)
        if transfer is not None:
            return transfer, "cicp", 0.0

    samples = np.linspace(0.0, 1.0, 65, dtype=np.float32)
    try:
        actual = linearize_array_with_icc(icc, samples)
    except Exception:  # noqa: BLE001
        return None, "unknown", None

    candidates = {
        Transfer.LINEAR: samples,
        Transfer.SRGB: colour.eotf(samples, "sRGB").astype(np.float32),
        Transfer.PQ: (colour.eotf(samples, "ITU-R BT.2100 PQ") / 10000.0).astype(
            np.float32
        ),
    }
    errors = {
        transfer: float(np.sqrt(np.mean((actual - values) ** 2)))
        for transfer, values in candidates.items()
    }
    transfer = min(errors, key=errors.get)
    error = errors[transfer]
    if error <= _TRANSFER_THRESHOLD:
        return transfer, "trc", error
    return None, "unknown", error


def infer_from_icc(icc: bytes, *, usage: Usage = Usage.SDR) -> ICCInference:
    primaries, primaries_source, primaries_error = infer_primaries(icc)
    if usage is Usage.GAINMAP:
        transfer, transfer_source, transfer_error = Transfer.LINEAR, "usage", None
    else:
        transfer, transfer_source, transfer_error = infer_transfer(icc)
    return ICCInference(
        primaries=primaries,
        transfer=transfer,
        primaries_source=primaries_source,
        transfer_source=transfer_source,
        primaries_error=primaries_error,
        transfer_error=transfer_error,
    )


__all__ = [
    "CICP",
    "ICCInference",
    "infer_from_icc",
    "infer_primaries",
    "infer_transfer",
    "read_cicp",
]

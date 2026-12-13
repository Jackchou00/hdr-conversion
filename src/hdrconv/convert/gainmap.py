"""Convert between ISO 21496-1 gainmaps and linear HDR."""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

from hdrconv.convert.resolve import (
    AlternateColourPolicy,
    InferencePolicy,
    ResolvedGainmap,
    resolve_gainmap,
)
from hdrconv.core import (
    DEFAULT_GAINMAP_OFFSET,
    ColourImage,
    EncodedImage,
    GainmapMetadata,
    GainmapPayload,
    GainmapPlane,
    Primaries,
    Transfer,
    float32_to_uint8,
    float32_to_uint16,
    samples_to_float32,
)
from hdrconv.icc._builtin import builtin_icc
from hdrconv.metadata import as_triplet

GainmapResizeMethod = Literal["shepard", "lanczos4", "linear", "nearest"]


def _quantize_samples(data: np.ndarray, bit_depth: int) -> np.ndarray:
    """Quantize float samples in [0, 1] to the target code depth."""
    values = np.clip(np.asarray(data, dtype=np.float32), 0.0, 1.0)
    if bit_depth == 8:
        return float32_to_uint8(values)
    return float32_to_uint16(values, bit_depth)


def _prepare_gainmap_for_resize(gainmap: np.ndarray) -> np.ndarray:
    gainmap = np.asarray(gainmap, dtype=np.float32)

    if gainmap.ndim == 2:
        gainmap = gainmap[:, :, np.newaxis]
    elif gainmap.ndim != 3:
        raise ValueError(
            f"Invalid gainmap shape for resize: expected 2D or 3D array, got {gainmap.shape}."
        )

    return gainmap


def _resize_gainmap_shepard(gainmap: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize a gainmap using libultrahdr-style 4-neighbour Shepard IDW."""
    gainmap = _prepare_gainmap_for_resize(gainmap)
    src_h, src_w = gainmap.shape[:2]
    dst_w, dst_h = size

    if dst_w <= 0 or dst_h <= 0:
        raise ValueError(f"Invalid resize target size: {size}.")

    scale_x = dst_w / src_w
    scale_y = dst_h / src_h

    x_map = np.arange(dst_w, dtype=np.float32) / np.float32(scale_x)
    x_lower = np.floor(x_map).astype(np.intp)
    x_upper = np.minimum(x_lower + 1, src_w - 1)
    x_lower = np.minimum(x_lower, src_w - 1)

    dx_lower = x_map - x_lower.astype(np.float32)
    dx_upper = x_map - x_upper.astype(np.float32)

    y_map = (np.arange(dst_h) / scale_y).astype(np.float32)
    y_lower_all = np.minimum(np.floor(y_map).astype(np.intp), src_h - 1)
    y_upper_all = np.minimum(y_lower_all + 1, src_h - 1)

    dy_lower_all = (y_map - y_lower_all.astype(np.float32))[:, np.newaxis]
    dy_upper_all = (y_map - y_upper_all.astype(np.float32))[:, np.newaxis]

    # Channel-first layout keeps the per-channel arithmetic on contiguous 2D planes.
    planes = np.ascontiguousarray(np.moveaxis(gainmap, 2, 0))
    cols_lower = np.take(planes, x_lower, axis=2)
    cols_upper = np.take(planes, x_upper, axis=2)

    out = np.empty((gainmap.shape[2], dst_h, dst_w), dtype=np.float32)

    # Limit temporary planes to about one million pixels per block.
    block_rows = max(1, (1 << 20) // dst_w)
    for y0 in range(0, dst_h, block_rows):
        y1 = min(y0 + block_rows, dst_h)
        y_lower = y_lower_all[y0:y1]
        y_upper = y_upper_all[y0:y1]
        dy_lower = dy_lower_all[y0:y1]
        dy_upper = dy_upper_all[y0:y1]

        d1 = np.hypot(dx_lower, dy_lower)
        d2 = np.hypot(dx_lower, dy_upper)
        d3 = np.hypot(dx_upper, dy_lower)
        d4 = np.hypot(dx_upper, dy_upper)

        w1 = np.divide(1.0, d1, out=np.zeros_like(d1), where=d1 != 0.0)
        w2 = np.divide(1.0, d2, out=np.zeros_like(d2), where=d2 != 0.0)
        w3 = np.divide(1.0, d3, out=np.zeros_like(d3), where=d3 != 0.0)
        w4 = np.divide(1.0, d4, out=np.zeros_like(d4), where=d4 != 0.0)
        total = w1 + w2 + w3 + w4
        total[total == 0] = 1.0

        v1 = np.take(cols_lower, y_lower, axis=1)
        v2 = np.take(cols_lower, y_upper, axis=1)
        v3 = np.take(cols_upper, y_lower, axis=1)
        v4 = np.take(cols_upper, y_upper, axis=1)

        resized = v1 * w1
        resized += v2 * w2
        resized += v3 * w3
        resized += v4 * w4
        resized /= total

        for dx, dy, v in (
            (dx_lower, dy_lower, v1),
            (dx_lower, dy_upper, v2),
            (dx_upper, dy_lower, v3),
            (dx_upper, dy_upper, v4),
        ):
            rows = np.flatnonzero(dy == 0.0)
            cols = np.flatnonzero(dx == 0.0)
            if rows.size and cols.size:
                resized[:, rows[:, np.newaxis], cols] = v[:, rows[:, np.newaxis], cols]

        out[:, y0:y1] = resized

    return np.ascontiguousarray(np.moveaxis(out, 0, 2))


def _resize_gainmap_cv2(
    gainmap: np.ndarray, size: tuple[int, int], interpolation: int
) -> np.ndarray:
    gainmap = _prepare_gainmap_for_resize(gainmap)

    resized = cv2.resize(gainmap, dsize=size, interpolation=interpolation)
    if resized.ndim == 2:
        resized = resized[:, :, np.newaxis]

    return resized.astype(np.float32, copy=False)


def _resize_gainmap_array(
    gainmap: np.ndarray,
    size: tuple[int, int],
    method: GainmapResizeMethod = "shepard",
) -> np.ndarray:
    if method == "shepard":
        return _resize_gainmap_shepard(gainmap, size)
    if method == "lanczos4":
        return _resize_gainmap_cv2(gainmap, size, cv2.INTER_LANCZOS4)
    if method == "linear":
        return _resize_gainmap_cv2(gainmap, size, cv2.INTER_LINEAR)
    if method == "nearest":
        return _resize_gainmap_cv2(gainmap, size, cv2.INTER_NEAREST)

    raise ValueError(
        "Invalid gainmap resize method: "
        f"{method!r}. Expected one of 'shepard', 'lanczos4', 'linear', or 'nearest'."
    )


def _sdr_baseline(image: ColourImage) -> ColourImage:
    """Allow float32 transfer round-off at reference white, not HDR clipping."""
    if not np.isfinite(image.data).all() or image.data.min() < 0:
        raise ValueError("baseline samples must be finite and non-negative")
    if image.transfer is Transfer.SRGB:
        if image.data.max() > 1.0:
            raise ValueError("sRGB baseline must be in [0, 1]")
        return image
    linear = image.to_linear()
    if not np.isfinite(linear.data).all() or linear.data.max() > 1.0 + 1e-6:
        raise ValueError("baseline exceeds SDR white (203 nits); tone-map it first")
    return linear.to_transfer(Transfer.SRGB)


def gainmap_to_hdr(
    data: GainmapPayload | ResolvedGainmap,
    gainmap_resize_method: GainmapResizeMethod = "shepard",
    *,
    baseline_policy: InferencePolicy = InferencePolicy.ASSUME_SRGB,
    alternate_policy: AlternateColourPolicy = AlternateColourPolicy.STRICT,
    baseline_primaries: Primaries | None = None,
    baseline_transfer: Transfer | None = None,
) -> ColourImage:
    """Reconstruct the alternate (HDR) image from an ISO 21496-1 payload.

    The reconstruction formula is:

    - ``G' = (G ** (1 / gamma)) * (max - min) + min``
    - ``L = 2 ** G'``
    - ``HDR = L * (baseline + baseline_offset) - alternate_offset``

    Args:
        data: A file-level payload or an already resolved gainmap pair.
        gainmap_resize_method: Method used when gainmap and baseline dimensions
            differ. ``"shepard"`` matches libultrahdr's 4-neighbour IDW.
        baseline_policy: Resolution policy for the baseline stream.
        alternate_policy: Resolution policy for the alternate colour space when
            ``use_base_colour_space`` is false.
        baseline_primaries: Explicit override for the baseline primaries.
        baseline_transfer: Explicit override for the baseline transfer.

    Returns:
        Linear HDR samples. The output primaries are the alternate primaries
        when ``use_base_colour_space`` is false, otherwise the baseline
        primaries. The output transfer is always linear; encode it with
        :meth:`ColourImage.to_transfer` if a file needs PQ or HLG.
    """
    resolved = (
        data
        if isinstance(data, ResolvedGainmap)
        else resolve_gainmap(
            data,
            baseline_policy=baseline_policy,
            alternate_policy=alternate_policy,
            baseline_primaries=baseline_primaries,
            baseline_transfer=baseline_transfer,
        )
    )

    baseline_image = resolved.baseline
    linear_baseline_image = baseline_image.to_linear()
    linear_baseline = linear_baseline_image.data
    metadata = resolved.metadata

    gainmap = resolved.gainmap
    h, w = linear_baseline.shape[:2]
    if gainmap.shape[:2] != (h, w):
        gainmap = _resize_gainmap_array(gainmap, (w, h), gainmap_resize_method)

    if gainmap.ndim == 2:
        gainmap = gainmap[:, :, np.newaxis]

    gainmap_min = as_triplet(metadata.gainmap_min, "gainmap_min")
    gainmap_max = as_triplet(metadata.gainmap_max, "gainmap_max")
    gainmap_gamma = as_triplet(metadata.gainmap_gamma, "gainmap_gamma")
    baseline_offset = as_triplet(metadata.baseline_offset, "baseline_offset")
    alternate_offset = as_triplet(metadata.alternate_offset, "alternate_offset")

    gainmap = np.clip(gainmap, 0.0, 1.0)
    gainmap_decoded = (gainmap ** (1.0 / gainmap_gamma)) * (
        gainmap_max - gainmap_min
    ) + gainmap_min
    gainmap_linear = np.exp2(gainmap_decoded)

    output_primaries = baseline_image.primaries
    if not metadata.use_base_colour_space:
        alternate_primaries = resolved.alternate.primaries
        if alternate_primaries is None:
            raise ValueError(
                "cannot reconstruct the alternate image: its primaries are unknown"
            )
        if linear_baseline_image.primaries is None:
            raise ValueError(
                "cannot convert the baseline into the alternate colour space: "
                "the baseline primaries are unknown"
            )
        if linear_baseline_image.primaries != alternate_primaries:
            linear_baseline = linear_baseline_image.to_primaries(
                alternate_primaries
            ).data
        output_primaries = alternate_primaries

    hdr_linear = gainmap_linear * (linear_baseline + baseline_offset) - alternate_offset
    hdr_linear = np.clip(hdr_linear, 0.0, None).astype(np.float32, copy=False)

    return ColourImage(
        data=hdr_linear,
        transfer=Transfer.LINEAR,
        primaries=output_primaries,
    )


def hdr_to_gainmap(
    hdr: ColourImage,
    baseline: ColourImage | None = None,
    *,
    gamma: float = 1.0,
    baseline_bit_depth: int = 8,
    gainmap_bit_depth: int = 8,
) -> GainmapPayload:
    """Encode an HDR image and an optional SDR baseline as an ISO 21496-1 payload.

    An explicit baseline must fit SDR (0-203 nits). Its primaries are retained
    and its transfer is converted to sRGB. Without one, the linear HDR image
    is clipped to SDR. Match both bit depths to the writer (8 for JPEG).

    Both images require known primaries. Built-in ICC profiles describe the
    baseline and, when primaries differ, the alternate image (PQ for linear
    HDR). Custom profiles belong on the returned payload, not the encoder.
    """
    if not isinstance(hdr, ColourImage):
        raise TypeError("hdr must be a ColourImage.")
    if baseline is not None and not isinstance(baseline, ColourImage):
        raise TypeError("baseline must be a ColourImage or None.")
    if gamma <= 0:
        raise ValueError("gamma must be positive")

    hdr_primaries = hdr.primaries
    base_primaries = hdr_primaries if baseline is None else baseline.primaries
    if hdr_primaries is None or base_primaries is None:
        raise ValueError("known primaries are required for HDR and baseline images")
    hdr_data = hdr.to_linear().data

    if baseline is None:
        base_image = ColourImage(
            data=np.clip(hdr_data, 0.0, 1.0),
            transfer=Transfer.LINEAR,
            primaries=hdr_primaries,
        ).to_transfer(Transfer.SRGB)
    else:
        base_image = _sdr_baseline(baseline)

    use_base_colour_space = base_primaries == hdr_primaries
    baseline_icc = builtin_icc(base_primaries, Transfer.SRGB)
    baseline_codes = _quantize_samples(base_image.data, baseline_bit_depth)
    baseline_decoded = samples_to_float32(baseline_codes, baseline_bit_depth)
    decoded_linear_image = ColourImage(
        data=baseline_decoded,
        transfer=Transfer.SRGB,
        primaries=base_primaries,
    ).to_linear()

    gainmap_icc = None
    if not use_base_colour_space:
        decoded_linear_image = decoded_linear_image.to_primaries(hdr_primaries)
        alternate_transfer = (
            Transfer.PQ if hdr.transfer is Transfer.LINEAR else hdr.transfer
        )
        gainmap_icc = builtin_icc(hdr_primaries, alternate_transfer)
    ratio_baseline = np.clip(decoded_linear_image.data, 0.0, 1.0)

    alt_headroom = max(0.01, float(np.log2(float(np.max(hdr_data)) + 1e-6)))
    alt_offset = DEFAULT_GAINMAP_OFFSET
    base_offset = DEFAULT_GAINMAP_OFFSET

    ratio = (hdr_data + alt_offset) / (ratio_baseline + base_offset)
    ratio = np.clip(ratio, 1e-6, None)
    gainmap_log = np.log2(ratio)

    gainmap_min_val = np.min(gainmap_log, axis=(0, 1))
    gainmap_max_val = np.max(gainmap_log, axis=(0, 1))
    gainmap_norm = np.zeros_like(gainmap_log)
    for i in range(3):
        diff = gainmap_max_val[i] - gainmap_min_val[i]
        gainmap_norm[:, :, i] = (
            (gainmap_log[:, :, i] - gainmap_min_val[i]) / diff if diff else 0.0
        )
    gainmap_norm = np.clip(gainmap_norm**gamma, 0.0, 1.0).astype(np.float32)

    metadata = GainmapMetadata(
        minimum_version=0,
        writer_version=0,
        baseline_hdr_headroom=0.0,
        alternate_hdr_headroom=alt_headroom,
        is_multichannel=True,
        use_base_colour_space=use_base_colour_space,
        gainmap_min=tuple(float(v) for v in gainmap_min_val),
        gainmap_max=tuple(float(v) for v in gainmap_max_val),
        gainmap_gamma=(gamma, gamma, gamma),
        baseline_offset=(base_offset, base_offset, base_offset),
        alternate_offset=(alt_offset, alt_offset, alt_offset),
    )

    gainmap_codes = _quantize_samples(gainmap_norm, gainmap_bit_depth)

    return GainmapPayload(
        baseline=EncodedImage(
            data=baseline_codes,
            bit_depth=baseline_bit_depth,
            icc_profile=baseline_icc,
        ),
        gainmap=GainmapPlane(
            data=gainmap_codes,
            bit_depth=gainmap_bit_depth,
        ),
        metadata=metadata,
        gainmap_icc=gainmap_icc,
    )

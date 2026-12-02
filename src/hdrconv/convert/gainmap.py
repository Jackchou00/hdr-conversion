"""ISO 21496-1 Gainmap conversion utilities.

This module provides functions for converting between ISO 21496-1 Gainmap
format and linear HDR representation.

Public APIs:
    - `gainmap_to_hdr`: Reconstruct HDR from gainmap
    - `hdr_to_gainmap`: Create gainmap from HDR

See Also:
    ISO/TS 21496-1: Adaptive gain map for HDR still image
"""

from __future__ import annotations

import warnings
from typing import Any, Literal

import cv2
import numpy as np

from hdrconv.core import (
    GainmapImage,
    GainmapMetadata,
    HDRImage,
    Image,
    Primaries,
    Transfer,
    Usage,
    float32_to_uint8,
    uint8_to_float32,
    uint16_to_float32,
)
from hdrconv.icc.infer import infer_from_icc

GainmapResizeMethod = Literal["shepard", "lanczos4", "linear", "nearest"]


def _as_triplet(values: object, field_name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if arr.size == 1:
        return np.repeat(arr, 3)
    if arr.size == 3:
        return arr
    raise ValueError(
        f"Invalid metadata field '{field_name}': expected 1 or 3 values, got {arr.size}."
    )


def _normalize_sample_array(
    arr: np.ndarray,
    bit_depth: int | None,
    field_name: str,
) -> np.ndarray:
    arr = np.asarray(arr)

    if np.issubdtype(arr.dtype, np.floating):
        return np.clip(arr.astype(np.float32), 0.0, 1.0)

    if bit_depth is None:
        raise ValueError(f"{field_name}_bit_depth is required for integer samples.")
    if arr.dtype == np.uint8:
        return uint8_to_float32(arr)
    if arr.dtype == np.uint16:
        return uint16_to_float32(arr, bit_depth)
    raise TypeError(f"{field_name} must be uint8, uint16 or float, got {arr.dtype}.")


_PRIMARIES_FROM_COLOUR_SPACE = {
    "bt709": Primaries.SRGB_709,
    "srgb": Primaries.SRGB_709,
    "p3": Primaries.P3_D65,
    "bt2020": Primaries.BT2020,
}
_COLOUR_SPACE_FROM_PRIMARIES = {
    Primaries.SRGB_709: "bt709",
    Primaries.P3_D65: "p3",
    Primaries.BT2020: "bt2020",
}


def _as_image(value: Any, usage: Usage) -> Image:
    """Coerce an `Image` or `HDRImage` dict, requiring an explicit transfer."""
    if isinstance(value, Image):
        return value

    if "transfer_function" not in value:
        raise ValueError(
            "HDR input must declare transfer_function ('linear', 'pq', 'hlg' or "
            "'srgb'); it cannot be assumed."
        )

    primaries_name = value.get("color_space")
    return Image(
        data=value["data"],
        usage=usage,
        transfer=Transfer(value["transfer_function"]),
        primaries=(
            _PRIMARIES_FROM_COLOUR_SPACE.get(primaries_name) if primaries_name else None
        ),
        icc_profile=value.get("icc_profile"),
    )


def _decode_baseline(data: GainmapImage) -> Image:
    baseline = _normalize_sample_array(
        data["baseline"], data.get("baseline_bit_depth"), "baseline"
    )
    icc = data.get("baseline_icc")
    inference = infer_from_icc(icc) if icc else None
    return Image(
        data=baseline,
        usage=Usage.SDR,
        transfer=(inference.transfer or Transfer.SRGB) if inference else Transfer.SRGB,
        primaries=inference.primaries if inference else None,
        icc_profile=icc,
    )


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

    # Process destination rows in blocks: the fully vectorized form
    # materializes ~16 destination-size planes at once, which peaks at
    # gigabytes for 48MP upscales. ~1M elements per plane bounds the
    # temporaries while keeping the inner math vectorized.
    block_rows = max(1, (1 << 20) // max(dst_w, 1))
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
        # d_i == 0 exactly when both fraction components are 0
        # (hypot(x, y) >= max(|x|, |y|)).
        exact_any = ((dy_lower == 0.0) | (dy_upper == 0.0)) & (
            (dx_lower == 0.0) | (dx_upper == 0.0)
        )
        total = np.where(exact_any, 1.0, total)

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

    # Anti-aliasing prefilter from next-work/imresize_aa.py, intentionally disabled for now.
    # h, w = gainmap.shape[:2]
    # w2, h2 = size
    # scale_x = w2 / w
    # scale_y = h2 / h
    # if scale_x < 1.0 or scale_y < 1.0:
    #     sigma = 0.3 / min(scale_x, scale_y)
    #     ksize = int(6 * sigma + 1)
    #     if ksize % 2 == 0:
    #         ksize += 1
    #     gainmap = cv2.GaussianBlur(gainmap, (ksize, ksize), sigmaX=sigma)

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


def gainmap_to_hdr(
    data: GainmapImage,
    gainmap_resize_method: GainmapResizeMethod = "shepard",
) -> HDRImage:
    """Convert ISO 21496-1 Gainmap to linear HDR image.

    Applies the gainmap to the baseline image to reconstruct the alternate
    (HDR) representation using the ISO 21496-1 formula:

    - G' = (G^(1/gamma)) * (max - min) + min
    - L = 2^G'
    - HDR = L * (baseline + baseline_offset) - alternate_offset

    Args:
        data: GainmapImage dict containing baseline, gainmap, and metadata.
        gainmap_resize_method: Method used when gainmap and baseline dimensions differ.
            ``"shepard"`` matches libultrahdr's 4-neighbour inverse-distance weighting.
    Returns:
        HDRImage dict with the following keys:
        - ``data`` (np.ndarray): Linear HDR array, float32, shape (H, W, 3).
        - ``transfer_function`` (str): Always 'linear'.
        - ``icc_profile`` (bytes | None): ICC profile describing the working
          color space of the reconstruction. ``color_space`` is set when the
          profile's primaries can be inferred.

    See Also:
        - `hdr_to_gainmap`: Inverse operation, create gainmap from HDR.
    """

    baseline_image = _decode_baseline(data)
    linear_baseline_image = baseline_image.to_linear()
    linear_baseline = linear_baseline_image.data

    gainmap = _normalize_sample_array(
        data["gainmap"], data.get("gainmap_bit_depth"), "gainmap"
    )
    metadata = data["metadata"]

    # Resize gainmap to match baseline if needed
    h, w = linear_baseline.shape[:2]
    if gainmap.shape[:2] != (h, w):
        gainmap = _resize_gainmap_array(gainmap, (w, h), gainmap_resize_method)

    # Ensure gainmap is 3-channel for calculations
    if gainmap.ndim == 2:
        gainmap = gainmap[:, :, np.newaxis]
    if gainmap.shape[2] == 1:
        gainmap = np.repeat(gainmap, 3, axis=2)

    # TODO: Move metadata channel normalization to a shared helper across I/O paths.
    gainmap_min = _as_triplet(metadata["gainmap_min"], "gainmap_min")
    gainmap_max = _as_triplet(metadata["gainmap_max"], "gainmap_max")
    gainmap_gamma = _as_triplet(metadata["gainmap_gamma"], "gainmap_gamma")
    baseline_offset = _as_triplet(metadata["baseline_offset"], "baseline_offset")
    alternate_offset = _as_triplet(metadata["alternate_offset"], "alternate_offset")

    gainmap = np.clip(gainmap, 0.0, 1.0)

    # Decode gainmap: apply gamma, scale, and offset
    gainmap_decoded = (gainmap ** (1 / gainmap_gamma)) * (
        gainmap_max - gainmap_min
    ) + gainmap_min

    # Convert to linear multiplier
    gainmap_linear = np.exp2(gainmap_decoded)

    output_icc = data.get("baseline_icc")
    output_primaries = baseline_image.primaries
    if not metadata["use_base_colour_space"]:
        alternate_icc = data.get("gainmap_icc")
        if alternate_icc is None:
            warnings.warn(
                "use_base_colour_space is False but gainmap_icc is missing; "
                "keeping baseline color space.",
                stacklevel=2,
            )
        else:
            alternate = infer_from_icc(alternate_icc, usage=Usage.GAINMAP)
            output_icc = alternate_icc
            output_primaries = alternate.primaries or output_primaries
            if (
                alternate.primaries is not None
                and alternate.primaries is not baseline_image.primaries
            ):
                if baseline_image.primaries is None:
                    warnings.warn(
                        "baseline primaries are unknown; skipping alternate conversion.",
                        stacklevel=2,
                    )
                else:
                    linear_baseline = linear_baseline_image.to_primaries(
                        alternate.primaries
                    ).data

    # Reconstruct alternate image
    hdr_linear = gainmap_linear * (linear_baseline + baseline_offset) - alternate_offset
    hdr_linear = np.clip(hdr_linear, 0.0, None).astype(np.float32, copy=False)

    result = HDRImage(
        data=hdr_linear,
        transfer_function="linear",
        icc_profile=output_icc,
    )
    if output_primaries is not None:
        result["color_space"] = _COLOUR_SPACE_FROM_PRIMARIES[output_primaries]
    return result


def hdr_to_gainmap(
    hdr: Image | HDRImage,
    baseline: Image | np.ndarray | None = None,
    icc_profile: bytes | None = None,
    gamma: float = 1.0,
) -> GainmapImage:
    """Convert HDR to gainmap, converting primaries when needed.

    Encoded samples (``pq``, ``hlg``, ``srgb``) are linearized internally;
    ``linear`` is used as-is. 1.0 = 203 nit reference white.

    Args:
        hdr: ``Image`` or ``HDRImage``; dicts must set ``transfer_function``.
        baseline: Optional SDR baseline. Omitted means the clipped HDR image.
        icc_profile: ICC profile to embed for the generated baseline.
        gamma: Gainmap encoding gamma.

    Raises:
        ValueError: A dict input omits ``transfer_function`` or names an
            unknown transfer function.
    """
    hdr_image = _as_image(hdr, Usage.HDR)
    hdr_data = hdr_image.to_linear().data

    if baseline is None:
        base_image = Image(
            data=np.clip(hdr_data, 0.0, 1.0),
            usage=Usage.SDR,
            primaries=hdr_image.primaries,
            transfer=Transfer.LINEAR,
            icc_profile=icc_profile or hdr_image.icc_profile,
        )
    elif isinstance(baseline, Image):
        base_image = baseline
    else:
        base_image = Image(
            data=np.asarray(baseline, dtype=np.float32),
            usage=Usage.SDR,
            primaries=hdr_image.primaries,
            transfer=Transfer.LINEAR,
            icc_profile=icc_profile or hdr_image.icc_profile,
        )

    base_transfer = base_image.transfer
    storage_transfer = (
        base_transfer if base_transfer is not Transfer.LINEAR else Transfer.SRGB
    )
    base_linear = base_image.to_linear()
    if base_linear.primaries is None:
        base_linear = Image(
            data=base_linear.data,
            usage=Usage.SDR,
            primaries=hdr_image.primaries,
            transfer=Transfer.LINEAR,
            icc_profile=base_image.icc_profile,
        )

    base_icc = icc_profile or base_image.icc_profile
    if not isinstance(baseline, Image) and base_icc is not None:
        # Generated baselines are encoded with `storage_transfer` but keep the
        # input ICC, so an HDR profile (PQ/HLG) cannot describe them.
        inferred_transfer = infer_from_icc(base_icc, usage=Usage.SDR).transfer
        if inferred_transfer is not None and inferred_transfer is not storage_transfer:
            warnings.warn(
                f"Dropping {inferred_transfer.value!r} ICC profile: the "
                f"generated baseline is encoded with "
                f"{storage_transfer.value!r}. Pass a matching SDR profile or "
                "an explicit baseline.",
                stacklevel=2,
            )
            base_icc = None
    target_primaries = hdr_image.primaries or base_linear.primaries
    use_base_colour_space = True
    alternate_icc = base_icc
    ratio_baseline = np.clip(base_linear.data, 0.0, 1.0)

    if (
        target_primaries is not None
        and base_linear.primaries is not None
        and base_linear.primaries is not target_primaries
    ):
        ratio_baseline = np.clip(
            base_linear.to_primaries(target_primaries).data, 0.0, 1.0
        )
        use_base_colour_space = False
        alternate_icc = hdr_image.icc_profile
        if alternate_icc is None:
            warnings.warn(
                "HDR and baseline primaries differ but HDR has no ICC profile; "
                "gainmap_icc will be missing.",
                stacklevel=2,
            )

    alt_headroom = max(0.01, float(np.log2(hdr_data.max() + 1e-6)))
    alt_offset = float(1 / 64)
    base_offset = float(1 / 64)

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
    gainmap_norm = np.clip(gainmap_norm**gamma, 0.0, 1.0)

    baseline_encoded = Image(
        data=base_linear.data,
        usage=Usage.SDR,
        primaries=base_linear.primaries,
        transfer=Transfer.LINEAR,
        icc_profile=base_icc,
    ).to_transfer(storage_transfer)
    baseline_uint8 = float32_to_uint8(
        np.clip(np.asarray(baseline_encoded.data, dtype=np.float32), 0.0, 1.0)
    )
    gainmap_uint8 = float32_to_uint8(np.asarray(gainmap_norm, dtype=np.float32))

    metadata = GainmapMetadata(
        minimum_version=0,
        writer_version=0,
        baseline_hdr_headroom=0.0,
        alternate_hdr_headroom=alt_headroom,
        is_multichannel=True,
        use_base_colour_space=use_base_colour_space,
        gainmap_min=tuple(gainmap_min_val.tolist()),
        gainmap_max=tuple(gainmap_max_val.tolist()),
        gainmap_gamma=(gamma, gamma, gamma),
        baseline_offset=(base_offset, base_offset, base_offset),
        alternate_offset=(alt_offset, alt_offset, alt_offset),
    )

    return GainmapImage(
        baseline=baseline_uint8,
        gainmap=gainmap_uint8,
        metadata=metadata,
        baseline_icc=base_icc,
        gainmap_icc=alternate_icc if not use_base_colour_space else base_icc,
        baseline_bit_depth=8,
        gainmap_bit_depth=8,
    )

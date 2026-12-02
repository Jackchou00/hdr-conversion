# /// script
# requires-python = ">=3.13"
# dependencies = ["hdr-conversion==0.1.6"]
# ///

"""Replace baseline (byte-level) and recompute gainmap to keep HDR unchanged.

Strategy
--------
1. Decode the ORIGINAL ISO 21496-1 file to a linear HDR image (the "target").
2. Obtain the new baseline one of two ways:
   a. If ``SDR`` points to a readable file, embed its raw JPEG bytes directly
      (byte-level, no re-encode).
   b. If ``SDR`` is None or reading it fails, generate a baseline from the
      [0, 1] portion of the linear HDR (clip + sRGB OETF encode), encoded as a
      quality-100 JPEG.
3. Linearize the new baseline with the SAME ICC profile the original baseline
   uses (Display P3) so the reconstruction stays in the same colour space.
4. Recompute the gainmap from the exact ISO 21496-1 inverse formula, keeping
   the ORIGINAL per-channel gamma and offsets, so the reconstructed HDR of the
   new file matches the target as closely as the 8-bit gainmap allows.
5. Re-encode only the gainmap at quality 100 (4:4:4).
"""

import io as stdio
import sys

import colour
import numpy as np
from PIL import Image

from hdrconv.convert.gainmap import gainmap_to_hdr
from hdrconv.icc import linearize_array_with_icc
from hdrconv.io._jpeg import (
    assemble_mpf_file,
    build_icc_segments,
    build_mpf_minimal_payload,
    build_segment,
    encode_jpeg,
    insert_segments,
)
from hdrconv.io.iso21496 import (
    APP2,
    ISO21496_URN,
    _encode_iso21496_metadata,
    read_21496,
)

ORIG = "hdr.jpg"
SDR = None  # set to None (or any unreadable path) to derive from HDR
OUT = "new-hdr.jpg"

BASELINE_QUALITY = 100  # used only when the baseline is generated from HDR


def recompute_gainmap(hdr_linear, linear_sdr, meta):
    """Compute 8-bit gainmap + per-channel min/max from the ISO inverse formula."""
    base_off = np.asarray(meta["baseline_offset"], dtype=np.float32).reshape(1, 1, 3)
    alt_off = np.asarray(meta["alternate_offset"], dtype=np.float32).reshape(1, 1, 3)
    gamma = np.asarray(meta["gainmap_gamma"], dtype=np.float32).reshape(1, 1, 3)

    ratio = (hdr_linear.astype(np.float32) + alt_off) / (
        linear_sdr.astype(np.float32) + base_off
    )
    ratio = np.clip(ratio, 1e-6, None)
    gainmap_log = np.log2(ratio)  # == the "decoded" gainmap in log2 stops

    gm_min = np.min(gainmap_log, axis=(0, 1))
    gm_max = np.max(gainmap_log, axis=(0, 1))
    diff = gm_max - gm_min

    gainmap_norm = np.zeros_like(gainmap_log)
    for i in range(3):
        if diff[i] == 0:
            gainmap_norm[:, :, i] = 0.0
        else:
            gainmap_norm[:, :, i] = (gainmap_log[:, :, i] - gm_min[i]) / diff[i]

    gainmap_norm = np.clip(gainmap_norm, 0.0, 1.0)
    gainmap_norm = gainmap_norm**gamma
    gainmap_uint8 = np.round(gainmap_norm * 255.0).astype(np.uint8)

    return gainmap_uint8, gm_min, gm_max


def _generate_baseline_from_hdr(hdr_linear):
    """Encode the [0, 1] portion of linear HDR as an sRGB-encoded uint8 baseline."""
    baseline_linear = np.clip(hdr_linear.astype(np.float32), 0.0, 1.0)
    baseline_srgb = colour.eotf_inverse(baseline_linear, function="sRGB").astype(
        np.float32
    )
    return np.round(baseline_srgb * 255.0).astype(np.uint8)


def _load_baseline(orig, hdr_target):
    """Return (primary_jpeg, baseline_uint8, linear_sdr, generated).

    ``baseline_uint8`` is the exact pixel array a decoder reads back from
    ``primary_jpeg``, and ``linear_sdr`` is its ICC-linearized form used for the
    gainmap computation — so the two are always self-consistent.
    """
    if SDR:
        try:
            with open(SDR, "rb") as f:
                sdr_raw = f.read()
            sdr_uint8 = np.array(Image.open(stdio.BytesIO(sdr_raw)).convert("RGB"))
            linear_sdr = linearize_array_with_icc(
                orig["baseline_icc"], sdr_uint8.astype(np.float32) / 255.0
            )
            return sdr_raw, sdr_uint8, linear_sdr, False
        except Exception as e:
            print(
                f"[fallback] reading SDR failed ({type(e).__name__}: {e}); "
                "generating baseline from HDR linear 0-1 clip",
                file=sys.stderr,
            )

    ideal = _generate_baseline_from_hdr(hdr_target)
    primary_jpeg = encode_jpeg(ideal, quality=BASELINE_QUALITY)
    # Linearize the ACTUAL post-JPEG pixels so the gainmap compensates for the
    # baseline's own JPEG encoding exactly.
    sdr_uint8 = np.array(Image.open(stdio.BytesIO(primary_jpeg)).convert("RGB"))
    linear_sdr = linearize_array_with_icc(
        orig["baseline_icc"], sdr_uint8.astype(np.float32) / 255.0
    )
    return primary_jpeg, sdr_uint8, linear_sdr, True


def main() -> None:
    # --- 1. target linear HDR from the original file ---
    orig = read_21496(ORIG)
    hdr_target = gainmap_to_hdr(orig)["data"]

    # --- 2. baseline: byte-level file OR generated from HDR ---
    primary_jpeg, sdr_uint8, linear_sdr, generated = _load_baseline(orig, hdr_target)

    # --- 3. recompute gainmap with the ORIGINAL gamma/offsets ---
    gainmap_u8, gm_min, gm_max = recompute_gainmap(
        hdr_target, linear_sdr, orig["metadata"]
    )

    metadata = {
        "minimum_version": orig["metadata"]["minimum_version"],
        "writer_version": orig["metadata"]["writer_version"],
        "baseline_hdr_headroom": orig["metadata"]["baseline_hdr_headroom"],
        "alternate_hdr_headroom": orig["metadata"]["alternate_hdr_headroom"],
        "is_multichannel": True,
        "use_base_colour_space": True,
        "gainmap_min": tuple(float(v) for v in gm_min),
        "gainmap_max": tuple(float(v) for v in gm_max),
        "gainmap_gamma": orig["metadata"]["gainmap_gamma"],
        "baseline_offset": orig["metadata"]["baseline_offset"],
        "alternate_offset": orig["metadata"]["alternate_offset"],
    }

    # --- 4. assemble MPF file ---
    gainmap_stream = insert_segments(
        encode_jpeg(gainmap_u8, quality=100),
        [
            build_segment(APP2, build_mpf_minimal_payload(2)),
            build_segment(APP2, _encode_iso21496_metadata(metadata)),
            # gainmap_icc is None in the original -> no ICC segments
        ],
    )

    urn_stub = build_segment(APP2, ISO21496_URN + b"\x00\x00\x00\x00")
    file_bytes = assemble_mpf_file(
        primary_jpeg=primary_jpeg,
        gainmap_stream=gainmap_stream,
        segments_before_mpf=[urn_stub],
        # A generated baseline is a bare JPEG with no ICC; embed the original's.
        segments_after_mpf=build_icc_segments(orig["baseline_icc"])
        if generated
        else [],
    )

    with open(OUT, "wb") as f:
        f.write(file_bytes)

    print(f"wrote {OUT} ({len(file_bytes):,} bytes)")
    print("baseline source:", "generated from HDR" if generated else f"file {SDR}")
    print("new gainmap_min:", tuple(float(v) for v in gm_min))
    print("new gainmap_max:", tuple(float(v) for v in gm_max))
    print("orig gainmap_min:", orig["metadata"]["gainmap_min"])
    print("orig gainmap_max:", orig["metadata"]["gainmap_max"])

    # --- 5. verification ---
    new = read_21496(OUT)
    hdr_new = gainmap_to_hdr(new)["data"]

    base_equal = np.array_equal(new["baseline"], sdr_uint8)
    print(
        "\nbaseline byte-level identical to embedded pixels:",
        base_equal,
        "(generated)" if generated else "(file)",
    )

    diff = np.abs(hdr_new.astype(np.float64) - hdr_target.astype(np.float64))
    mask = hdr_target > 0.01
    rel = diff / np.maximum(hdr_target, 1e-3)
    print("HDR recon error:")
    print(f"  max abs diff      : {diff.max():.6f}")
    print(f"  mean abs diff     : {diff.mean():.6f}")
    print(f"  RMSE              : {float(np.sqrt((diff**2).mean())):.6f}")
    print(f"  mean abs (lit>0.01): {diff[mask].mean():.6f}")
    print(f"  mean rel error    : {rel[mask].mean() * 100:.4f}%")
    print(f"  max rel error     : {rel[mask].max() * 100:.4f}%")
    print(f"  target range      : [{hdr_target.min():.4f}, {hdr_target.max():.4f}]")


if __name__ == "__main__":
    main()

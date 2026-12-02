"""Create P3-only and P3/BT.2020 brightness patch test images."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image as PILImage
from PIL import ImageDraw, ImageFont

from hdrconv.convert.gainmap import gainmap_to_hdr, hdr_to_gainmap
from hdrconv.core import Image, Primaries, Transfer, Usage
from hdrconv.io import read_21496, write_21496

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 720, 520
PATCH_W, PATCH_H = 120, 120
VALUES = (1.0, 2.0, 4.0, 8.0, 16.0, 20.0)
FONT_PATH = Path("/System/Library/Fonts/STHeiti Medium.ttc")


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_PATH), size)


def patch_position(index: int) -> tuple[int, int]:
    row, col = divmod(index, 3)
    return 60 + col * 220, 60 + row * 220


def patch_centers() -> list[tuple[int, int]]:
    centers = []
    for i in range(len(VALUES)):
        x, y = patch_position(i)
        centers.append((x + PATCH_W // 2, y + PATCH_H // 2))
    return centers


def build_layers() -> tuple[np.ndarray, np.ndarray]:
    baseline = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    hdr = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)

    for i, value in enumerate(VALUES):
        x, y = patch_position(i)
        baseline[y : y + PATCH_H, x : x + PATCH_W] = 1.0
        hdr[y : y + PATCH_H, x : x + PATCH_W] = value

    mask = PILImage.new("L", (WIDTH, HEIGHT), 0)
    draw = ImageDraw.Draw(mask)
    for i, value in enumerate(VALUES):
        x, y = patch_position(i)
        label = f"{int(value)}x"
        size = 34
        draw.text(
            (
                x + (PATCH_W - draw.textlength(label, font=font(size))) / 2,
                y + PATCH_H + 12,
            ),
            label,
            fill=255,
            font=font(size),
        )
    label_mask = np.asarray(mask, dtype=np.float32) / 255.0
    baseline = np.maximum(baseline, label_mask[..., None])
    hdr = np.maximum(hdr, label_mask[..., None])
    return baseline, hdr


def build_images(
    baseline_lin: np.ndarray,
    hdr_lin: np.ndarray,
    baseline_icc: bytes,
    alternate_primaries: Primaries,
    alternate_icc: bytes | None,
) -> tuple[Image, Image]:
    baseline = Image(
        data=baseline_lin,
        usage=Usage.SDR,
        primaries=Primaries.P3_D65,
        transfer=Transfer.LINEAR,
        icc_profile=baseline_icc,
    )
    hdr = Image(
        data=hdr_lin,
        usage=Usage.HDR,
        primaries=alternate_primaries,
        transfer=Transfer.LINEAR,
        icc_profile=alternate_icc,
    )
    return baseline, hdr


def write_variant(
    baseline: Image,
    hdr: Image,
    output: Path,
    gamma: float,
    clear_gainmap_icc: bool,
) -> None:
    gainmap = hdr_to_gainmap(hdr, baseline, gamma=gamma)
    if clear_gainmap_icc:
        gainmap["gainmap_icc"] = None

    output.parent.mkdir(parents=True, exist_ok=True)
    write_21496(gainmap, str(output))

    back = read_21496(str(output))
    reconstructed = gainmap_to_hdr(back)["data"]
    values = [float(reconstructed[y, x].mean()) for x, y in patch_centers()]
    print(f"output: {output}")
    print(f"use_base_colour_space: {back['metadata']['use_base_colour_space']}")
    print(
        f"gainmap_icc: {None if back['gainmap_icc'] is None else len(back['gainmap_icc'])}"
    )
    print("patch luminance:", [round(value, 2) for value in values])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "images")
    parser.add_argument("--gamma", type=float, default=1.0)
    args = parser.parse_args()

    baseline_icc = (ROOT / "icc" / "p3_sdr.icc").read_bytes()
    bt2020_icc = (ROOT / "icc" / "bt2020_pq.icc").read_bytes()
    baseline_lin, hdr_lin = build_layers()

    p3_baseline, p3_hdr = build_images(
        baseline_lin, hdr_lin, baseline_icc, Primaries.P3_D65, None
    )
    bt_baseline, bt_hdr = build_images(
        baseline_lin, hdr_lin, baseline_icc, Primaries.BT2020, bt2020_icc
    )

    write_variant(
        p3_baseline,
        p3_hdr,
        args.out_dir / "brightness_patches_p3.jpg",
        args.gamma,
        clear_gainmap_icc=True,
    )
    write_variant(
        bt_baseline,
        bt_hdr,
        args.out_dir / "brightness_patches_p3_bt2020.jpg",
        args.gamma,
        clear_gainmap_icc=False,
    )


if __name__ == "__main__":
    main()

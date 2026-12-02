"""Create an HDR headroom ruler test image with explicit gainmap metadata."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import colour
import numpy as np
from PIL import Image as PILImage
from PIL import ImageDraw, ImageFont

from hdrconv.convert.gainmap import gainmap_to_hdr
from hdrconv.core import GainmapImage, GainmapMetadata
from hdrconv.io import read_ultrahdr, write_ultrahdr

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 1440, 1920
BAR_X0, BAR_X1 = 90, 1350
BAR_Y0, BAR_Y1 = 820, 980
FONT_PATH = Path("/System/Library/Fonts/STHeiti Medium.ttc")


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_PATH), size)


def mask_from(draw_fn) -> np.ndarray:
    mask = PILImage.new("L", (WIDTH, HEIGHT), 0)
    draw_fn(ImageDraw.Draw(mask))
    return np.asarray(mask, dtype=np.float32) / 255.0


def draw_ticks(draw: ImageDraw.ImageDraw, max_tick: int) -> None:
    count = (max_tick - 1) * 5 + 1
    for i, x in enumerate(np.linspace(BAR_X0, BAR_X1, count)):
        top = 990 if i % 5 == 0 else 1005
        draw.line((int(round(x)), top, int(round(x)), 1040), fill=255, width=3)

    for i, x in enumerate(np.linspace(BAR_X0, BAR_X1, max_tick)):
        label = f"{i + 1}×"
        size = 38 if max_tick > 10 else 44
        draw.text(
            (int(round(x)) - draw.textlength(label, font=font(size)) / 2, 1055),
            label,
            fill=255,
            font=font(size),
        )


def draw_text(draw: ImageDraw.ImageDraw) -> None:
    draw.text((90, 120), "HDR 亮度余量测试", fill=255, font=font(42))
    draw.text((85, 220), "你的手机", fill=255, font=font(108))
    draw.text((85, 350), "能看到几倍?", fill=255, font=font(108))
    draw.text((90, 600), "同一张图，不同手机读数不同?", fill=255, font=font(50))
    draw.text(
        (90, 1210),
        "满条请看下一张，确认 HDR 是否生效",
        fill=255,
        font=font(42),
    )


def build_layers(max_tick: int, gainmap_max: float) -> tuple[np.ndarray, np.ndarray]:
    baseline = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    gainmap = np.full((HEIGHT, WIDTH), round(255.0 / gainmap_max), dtype=np.uint8)

    bar_mask = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    for x in range(BAR_X0, BAR_X1 + 1):
        t = 1.0 + (x - BAR_X0) / (BAR_X1 - BAR_X0) * (max_tick - 1.0)
        baseline[BAR_Y0 : BAR_Y1 + 1, x] = 1.0 / t
        bar_mask[BAR_Y0 : BAR_Y1 + 1, x] = 1.0

    gainmap[bar_mask > 0] = 255

    overlay = mask_from(lambda draw: (draw_ticks(draw, max_tick), draw_text(draw)))
    baseline = np.maximum(baseline, overlay[..., None])
    return baseline, gainmap


def build_gainmap_image(
    baseline: np.ndarray,
    gainmap: np.ndarray,
    baseline_icc: bytes,
    max_tick: int,
) -> GainmapImage:
    headroom = math.log2(max_tick)
    metadata: GainmapMetadata = {
        "minimum_version": 0,
        "writer_version": 0,
        "baseline_hdr_headroom": 0.0,
        "alternate_hdr_headroom": headroom,
        "is_multichannel": False,
        "use_base_colour_space": True,
        "gainmap_min": (0.0,),
        "gainmap_max": (headroom,),
        "gainmap_gamma": (1.0,),
        "baseline_offset": (0.0,),
        "alternate_offset": (1.0,),
    }
    baseline_encoded = colour.eotf_inverse(np.clip(baseline, 0.0, 1.0), "sRGB")
    return GainmapImage(
        baseline=np.round(baseline_encoded * 255).astype(np.uint8),
        gainmap=gainmap[:, :, None],
        metadata=metadata,
        baseline_icc=baseline_icc,
        gainmap_icc=None,
        baseline_bit_depth=8,
        gainmap_bit_depth=8,
    )


def save_preview(baseline: np.ndarray, path: Path) -> None:
    encoded = colour.eotf_inverse(np.clip(baseline, 0.0, 1.0), "sRGB")
    PILImage.fromarray(np.round(encoded * 255).astype(np.uint8)).save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "images" / "hdr_headroom_test_16x.jpg",
    )
    parser.add_argument("--preview", type=Path, default=None)
    parser.add_argument("--range", type=int, default=16)
    args = parser.parse_args()

    baseline_icc = (ROOT / "icc" / "p3_sdr.icc").read_bytes()
    gainmap_max = math.log2(args.range)
    baseline_lin, gainmap = build_layers(args.range, gainmap_max)
    image = build_gainmap_image(baseline_lin, gainmap, baseline_icc, args.range)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_ultrahdr(image, str(args.output))

    if args.preview is None:
        args.preview = args.output.with_suffix(".png")
    save_preview(baseline_lin, args.preview)

    back = read_ultrahdr(str(args.output))
    reconstructed = gainmap_to_hdr(back)["data"]
    samples = []
    for i in range(args.range):
        x = int(round(BAR_X0 + i * (BAR_X1 - BAR_X0) / (args.range - 1)))
        y = (BAR_Y0 + BAR_Y1) // 2
        samples.append(float(reconstructed[y, x].mean()))

    print(f"output: {args.output}")
    print(f"preview: {args.preview}")
    print(f"range: 1x..{args.range}x")
    print(f"alternate_hdr_headroom: {back['metadata']['alternate_hdr_headroom']}")
    print(f"baseline_offset: {back['metadata']['baseline_offset']}")
    print(f"alternate_offset: {back['metadata']['alternate_offset']}")
    print(f"gainmap_icc: {back['gainmap_icc']}")
    print("file-referred samples:", [round(value, 2) for value in samples])


if __name__ == "__main__":
    main()

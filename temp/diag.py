"""Break down HDR reconstruction error: quantization vs JPEG re-encode."""

import io as stdio

import numpy as np
from PIL import Image

from hdrconv.convert.gainmap import gainmap_to_hdr
from hdrconv.icc import linearize_array_with_icc
from hdrconv.io._jpeg import encode_jpeg
from hdrconv.io.iso21496 import read_21496

ORIG = "/Users/jackchou/Desktop/Code/hdr-conversion/temp/R0002881-hdr.jpg"
SDR = "/Users/jackchou/Desktop/Code/hdr-conversion/temp/R0002881-sdr.jpg"

orig = read_21496(ORIG)
hdr_target = gainmap_to_hdr(orig)["data"]

sdr_raw = open(SDR, "rb").read()
sdr_uint8 = np.array(Image.open(stdio.BytesIO(sdr_raw)).convert("RGB"))
linear_sdr = linearize_array_with_icc(
    orig["baseline_icc"], sdr_uint8.astype(np.float32) / 255.0
)

meta = orig["metadata"]
base_off = np.asarray(meta["baseline_offset"], np.float32).reshape(1, 1, 3)
alt_off = np.asarray(meta["alternate_offset"], np.float32).reshape(1, 1, 3)
gamma = np.asarray(meta["gainmap_gamma"], np.float32).reshape(1, 1, 3)

ratio = (hdr_target.astype(np.float32) + alt_off) / (linear_sdr + base_off)
gm_log = np.log2(np.clip(ratio, 1e-6, None))
gm_min = np.min(gm_log, axis=(0, 1))
gm_max = np.max(gm_log, axis=(0, 1))
diff = gm_max - gm_min

norm = np.zeros_like(gm_log)
for i in range(3):
    norm[:, :, i] = (gm_log[:, :, i] - gm_min[i]) / diff[i] if diff[i] else 0.0
norm = np.clip(norm, 0, 1) ** gamma


# (a) ideal float (no quantization, no jpeg)
def decode(norm_float):
    g = (np.clip(norm_float, 0, 1) ** (1.0 / gamma)) * (gm_max - gm_min) + gm_min
    return np.exp2(g) * (linear_sdr + base_off) - alt_off


hdr_ideal = decode(norm)
# (b) uint8 quantization only
u8 = np.round(norm * 255).astype(np.uint8)
hdr_quant = decode(u8.astype(np.float32) / 255.0)
# (c) uint8 + jpeg q100 round-trip
jpeg = encode_jpeg(u8, quality=100)
u8_jpeg = np.array(Image.open(stdio.BytesIO(jpeg)).convert("RGB"))
hdr_jpeg = decode(u8_jpeg.astype(np.float32) / 255.0)


def rep(name, arr):
    d = np.abs(arr.astype(np.float64) - hdr_target.astype(np.float64))
    m = hdr_target > 0.01
    print(
        f"{name:20s} meanAbs={d.mean():.6f}  maxAbs={d.max():.6f}  "
        f"meanRel%={(d[m] / hdr_target[m]).mean() * 100:.4f}  maxRel%={(d[m] / hdr_target[m]).max() * 100:.4f}"
    )


rep("ideal float", hdr_ideal)
rep("uint8 quant", hdr_quant)
rep("uint8 + jpeg100", hdr_jpeg)

"""Inspect original ISO 21496-1 HDR and the replacement SDR."""

import io as stdio

import hdrconv.io as hio
from hdrconv.io.iso21496 import _yield_jpeg_segments

ORIG = "/Users/jackchou/Desktop/Code/hdr-conversion/temp/R0002881-hdr.jpg"
SDR = "/Users/jackchou/Desktop/Code/hdr-conversion/temp/R0002881-sdr.jpg"

data = hio.read_21496(ORIG)
print(
    "baseline_icc:",
    None if data["baseline_icc"] is None else len(data["baseline_icc"]),
    "bytes",
)
print(
    "gainmap_icc :",
    None if data["gainmap_icc"] is None else len(data["gainmap_icc"]),
    "bytes",
)

print("=" * 60)
print("NEW SDR")
with open(SDR, "rb") as f:
    sdr_raw = f.read()
print("size:", len(sdr_raw), "bytes")
from PIL import Image

img = Image.open(stdio.BytesIO(sdr_raw))
print("mode:", img.mode, "size:", img.size, "format:", img.format)
iccp = img.info.get("icc_profile")
print("icc_profile (pillow info):", None if iccp is None else len(iccp), "bytes")

# Compare ICC bytes
if iccp is not None and data["baseline_icc"] is not None:
    print("new SDR ICC == original baseline ICC:", iccp == data["baseline_icc"])

print("--- new SDR leading JPEG segments ---")
for code, payload in list(_yield_jpeg_segments(sdr_raw))[:20]:
    code_hex = hex(code)
    preview = payload[:32]
    label = ""
    if code == 0xFFE2 and payload.startswith(b"MPF\x00"):
        label = "MPF"
    elif code == 0xFFE2 and payload.startswith(b"ICC_PROFILE"):
        label = "ICC"
    elif code == 0xFFE2 and payload.startswith(b"urn:iso:std:iso:ts:21496"):
        label = "ISO21496"
    print(f"   {code_hex} len={len(payload):5d} {label} {preview!r}")


# ICC description strings
def icc_desc(tag):
    if not tag:
        return None
    try:
        from PIL import ImageCms

        p = ImageCms.ImageCmsProfile(stdio.BytesIO(tag))
        return ImageCms.getProfileDescription(p)
    except Exception as e:
        return f"(err {e})"


print("orig baseline_icc desc:", icc_desc(data["baseline_icc"]))
print("new SDR icc desc      :", icc_desc(iccp))

"""Byte-level extract baseline and gainmap from an ISO 21496-1 JPEG.

Temporary script. Reads the two JPEG streams out of the MPF container
without any decode/re-encode, and writes them to two standalone .jpg files.
Only the MPF byte split is used; pixels are never touched.
"""

import io
import sys

from PIL import Image

from hdrconv.io.iso21496 import _split_mpf_container

INPUT = "/Users/jackchou/Desktop/hdr-replace-sdr/DSC00491-new-hdr.jpg"
OUT_BASELINE = "baseline.jpg"
OUT_GAINMAP = "gainmap.jpg"


def main() -> None:
    with open(INPUT, "rb") as f:
        raw = f.read()

    primary, gainmap = _split_mpf_container(raw)

    if not gainmap:
        print("ERROR: no gainmap found (MPF split failed).", file=sys.stderr)
        sys.exit(1)

    with open(OUT_BASELINE, "wb") as f:
        f.write(primary)
    with open(OUT_GAINMAP, "wb") as f:
        f.write(gainmap)

    print(f"input          : {INPUT}")
    print(f"input size     : {len(raw):,} bytes")
    print(f"baseline       : {OUT_BASELINE}  ({len(primary):,} bytes)")
    print(f"gainmap        : {OUT_GAINMAP}   ({len(gainmap):,} bytes)")

    # Verify both streams decode as standalone JPEGs (decode only for the
    # report; the files on disk are still the raw byte streams).
    for name, blob in ((OUT_BASELINE, primary), (OUT_GAINMAP, gainmap)):
        img = Image.open(io.BytesIO(blob))
        print(f"{name:14s}: mode={img.mode} size={img.size} format={img.format}")


if __name__ == "__main__":
    main()

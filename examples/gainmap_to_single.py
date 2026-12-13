"""Decode a gainmap JPEG to 16-bit PQ baseline and HDR TIFFs."""

from hdrconv.convert import gainmap_to_hdr, resolve_gainmap
from hdrconv.core import Transfer
from hdrconv.io import read_21496, write_22028


def main() -> None:
    payload = read_21496("images/gainmap.jpg")
    resolved = resolve_gainmap(payload)

    baseline = resolved.baseline.to_transfer(Transfer.PQ)
    hdr = gainmap_to_hdr(resolved).to_transfer(Transfer.PQ)

    outputs = (
        ("images/baseline.png", baseline),
        ("images/hdr.png", hdr),
    )
    for filepath, image in outputs:
        write_22028(image, filepath, bit_depth=16)
        print(f"Saved {filepath}")


if __name__ == "__main__":
    main()

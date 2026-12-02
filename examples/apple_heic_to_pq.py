"""
Example: Apple HEIC to PQ AVIF conversion

Demonstrates reading Apple's HDR format and converting to standard PQ AVIF.
"""

import argparse
from dataclasses import replace

import numpy as np

from hdrconv import convert, identify, io
from hdrconv.core import Primaries, Transfer


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("input_path", help="Input Apple HEIC")
    parser.add_argument("output_path", help="PQ AVIF output")
    args = parser.parse_args()

    # Step 0: Identify input file
    print("Identifying input file...")
    ident = identify.has_gain_map(args.input_path)
    print(f"  Has gain map: {ident}")

    # Step 1: Read Apple HEIC
    print("Reading Apple HEIC file...")
    heic_data = io.read_apple_heic(args.input_path)

    print(f"  Base image shape: {heic_data['base'].shape}")
    print(f"  Gainmap shape: {heic_data['gainmap'].shape}")
    print(f"  Headroom: {heic_data['headroom']:.4f}")

    # Step 2: Convert to linear HDR
    print("\nApplying Apple gain map...")
    hdr = convert.apple_heic_to_hdr(heic_data)

    print(f"  HDR shape: {hdr.data.shape}")
    print(f"  Color space: {hdr.primaries}")  # Display P3

    # Step 3 + 4: Convert P3 -> BT.2020 and apply PQ
    print("\nConverting P3 -> BT.2020 and applying PQ...")
    hdr = replace(hdr, data=np.clip(hdr.data, 0.0, None))
    pq_image = hdr.to_primaries(Primaries.BT2020).to_transfer(Transfer.PQ)

    # Step 5: Write as PQ AVIF
    print("\nWriting PQ AVIF...")
    io.write_22028_pq(pq_image, args.output_path)

    print("✓ Conversion complete!")
    print(f"\nOutput: {args.output_path}")


if __name__ == "__main__":
    main()

"""Encode aligned P3 and BT.2020 PQ TIFFs as an ISO 21496-1 gainmap JPEG."""

from hdrconv.convert import hdr_to_gainmap, resolve_colour_image
from hdrconv.core import Primaries, Transfer
from hdrconv.io import read_22028, write_21496


def main() -> None:
    p3 = resolve_colour_image(
        read_22028("images/p3.tif"), primaries=Primaries.P3_D65, transfer=Transfer.PQ
    )
    hdr = resolve_colour_image(
        read_22028("images/bt2020.tif"),
        primaries=Primaries.BT2020,
        transfer=Transfer.PQ,
    )

    payload = hdr_to_gainmap(hdr, baseline=p3)
    output = "images/gainmap.jpg"
    write_21496(payload, str(output))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

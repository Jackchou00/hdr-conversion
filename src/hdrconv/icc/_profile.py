"""ICC tag directory and fixed-point decoding."""

import struct
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any


def s15f16(data: bytes, offset: int) -> float:
    return struct.unpack_from(">i", data, offset)[0] / 65536.0


def iter_tags(data: bytes) -> Iterator[tuple[str, int, int]]:
    count = struct.unpack_from(">I", data, 128)[0]
    for position in range(132, 132 + count * 12, 12):
        signature, offset, size = struct.unpack_from(">4sII", data, position)
        yield signature.decode("ascii", errors="replace").rstrip("\x00"), offset, size


def decode_tags(
    source: bytes | str | Path,
    parsers: dict[bytes, Callable[[bytes, int, int], dict[str, Any]]],
) -> dict[str, Any]:
    if isinstance(source, bytes):
        data, name = source, "<bytes>"
    else:
        path = Path(source)
        data, name = path.read_bytes(), path.name

    tags = {}
    count = 0
    for count, (signature, offset, size) in enumerate(iter_tags(data), start=1):
        parser = parsers.get(data[offset : offset + 4])
        tags[signature] = parser(data, offset, size) if parser else None
    return {"file_name": name, "tag_count": count, "tag_data": tags}

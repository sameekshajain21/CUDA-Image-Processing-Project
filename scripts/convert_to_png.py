#!/usr/bin/env python3
"""Converts every TIFF under SRC_DIR (recursively) into PNG files in DST_DIR.

Usage: python3 scripts/convert_to_png.py SRC_DIR DST_DIR
Requires Pillow (pip install pillow).
"""

import pathlib
import sys

from PIL import Image


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 1
    src = pathlib.Path(sys.argv[1])
    dst = pathlib.Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    converted = 0
    for path in sorted(src.rglob("*")):
        if path.suffix.lower() not in (".tif", ".tiff"):
            continue
        with Image.open(path) as image:
            mode = "L" if image.mode in ("1", "L", "I;16", "I") else "RGB"
            image.convert(mode).save(dst / f"sipi_{path.stem}.png")
        converted += 1
    print(f"Converted {converted} images into {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

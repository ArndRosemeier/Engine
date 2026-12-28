#!/usr/bin/env python3
"""Pack the jungle plants' skins into their row of the vegetation atlas.

    python tools/plants/skins.py <out folder of grow.mjs>

Each skin (a pale picture of stalk, veined leaf, petal and fruit, which the plant's own colours multiply) is
one 512 px cell of `engine/assets/plants/skins.webp`; its relief goes to `skins_relief.webp`. Two of the
four cells are still free.
"""
import sys
from pathlib import Path

from PIL import Image

OUT = Path(__file__).resolve().parents[2] / "engine/assets/plants"
CELL, COLS = 512, 4


def main():
    made = Path(sys.argv[1])
    for name in ("color", "relief"):
        sheet = Image.new("RGBA", (CELL * COLS, CELL), (0, 0, 0, 0) if name == "color" else (128, 128, 255, 255))
        for path in sorted(made.glob(f"skin-*-{name}.rgba")):
            skin = Image.frombytes("RGBA", (CELL, CELL), path.read_bytes())
            if name == "relief":
                # The generator's leaves grow down the picture; the atlas' relief has +y up it.
                r, g, b, a = skin.split()
                skin = Image.merge("RGBA", (r, g.point(lambda v: 255 - v), b, a))
            sheet.paste(skin, (int(path.name.split("-")[1]) * CELL, 0))
        sheet.save(OUT / ("skins.webp" if name == "color" else "skins_relief.webp"), quality=90, method=6, exact=True)


if __name__ == "__main__":
    main()

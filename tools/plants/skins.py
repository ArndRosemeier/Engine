#!/usr/bin/env python3
"""Pack what the wild plants wear into their rows of the vegetation atlas.

    python tools/plants/skins.py <out folder of grow.mjs> <folder of sprigs>

Three rows of 512 px cells, `engine/assets/plants/skins.webp` with their relief in `skins_relief.webp`. The
first four and the last are skins of the generator's (pale pictures of stalk, leaf, petal and fruit, which the
plants' own colours multiply; the two cacti and the log bring their colours). Between them stand pictured
sprigs of shrubs, cut out like the trees' twigs: `<folder of sprigs>` holds `gorse.webp`, `gorse-normal.png`,
`gorse-height.png` and so on (`tools/twig_sheet.py` says how such pictures are made, `made.json` with what words).
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import twig_sheet  # noqa: E402
from leaf_sheet import cut_out  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "engine/assets/plants"
CELL, COLS, ROWS = 512, 4, 3
SPRIGS = {4: "gorse", 5: "broom", 6: "heather", 7: "bilberry", 8: "sagebrush", 9: "rockrose", 10: "juniper"}


def main():
    made, sprigs = Path(sys.argv[1]), Path(sys.argv[2])
    sheets = {
        "color": Image.new("RGBA", (CELL * COLS, CELL * ROWS), (0, 0, 0, 0)),
        "relief": Image.new("RGB", (CELL * COLS, CELL * ROWS), (128, 128, 255)),
    }

    def put(name, cell, picture):
        sheets[name].paste(picture, (cell % COLS * CELL, cell // COLS * CELL))

    for name in sheets:
        for path in sorted(made.glob(f"skin-*-{name}.rgba")):
            skin = Image.frombytes("RGBA", (CELL, CELL), path.read_bytes())
            if name == "relief":
                # The generator's leaves grow down the picture; the atlas' relief has +y up it.
                r, g, b, _ = skin.split()
                skin = Image.merge("RGB", (r, g.point(lambda v: 255 - v), b))
            put(name, int(path.name.split("-")[1]), skin)
    # Airy as they are: nothing of them is left out.
    twig_sheet.CLOSED |= set(SPRIGS.values())
    for cell, name in SPRIGS.items():
        rgb, alpha = cut_out(sprigs / f"{name}.webp")
        mean = tuple(rgb[alpha > 0.5].mean(0) * 255)
        colour, relief = (Image.fromarray(np.uint8(np.clip(p, 0, 1) * 255 + 0.5)) for p in twig_sheet.cell(sprigs, name, mean, ""))
        put("color", cell, colour)
        put("relief", cell, relief)
    sheets["color"].save(OUT / "skins.webp", quality=90, method=6, exact=True)
    sheets["relief"].save(OUT / "skins_relief.webp", quality=88, method=6)


if __name__ == "__main__":
    main()

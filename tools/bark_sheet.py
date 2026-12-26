#!/usr/bin/env python3
"""Pack pictures of bark into the trees' bark sheet (colour, and relief).

    python tools/bark_sheet.py <folder>

`<folder>` holds one set per kind, tiling both ways, 1024 x 2048: `oak-basecolor.png`, `oak-normal.png` and
`oak-height.png`. Most are photographs an image model made (`TO_THE_EDGE`), grown together at their edges, with
the relief fal.ai Patina reads from a picture; the others come from Patina's material model whole, which turns
furrowed bark into heaps of sticks. Written to `engine/assets/vegetation/barks.webp`
and `barks_relief.webp`, in the strips `engine/src/vegetation/atlas.rs` names (0.55 m round the trunk,
2.2 m up it). `cut-1.png` to `cut-4.png` are sawn trunks seen from above, square: the cut ends of stumps and logs,
one above the other in strip 15.

A picture is as wide as a strip and half as tall, so it stands in it twice, the second time mirrored and
moved round, the two grown together at both joints. The shader keeps clear of the strips next door by a margin
(`MARGIN`, its `at` in `engine/src/render/pipeline.rs`), so the picture stands within the margins, and goes on
round its own edges in them. Each strip keeps the mean colour given in `STRIPS`: the
kinds' wood tints were chosen for it.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from twig_sheet import OUT, to_linear, to_srgb

W, H, COLS, JOINT = 256, 1024, 8, 40
MARGIN = (0.012, 0.004)  # the share of a strip left out on each side, and at each end
# strip: (picture, mean colour, how strong its relief is[, how far its light and dark are drawn apart])
STRIPS = {
    0: ("linden", (86, 80, 70), 1.1),
    1: ("oak", (56, 52, 44), 1.1),
    2: ("birch", (177, 170, 155), 1.2, 2.6),
    3: ("plane", (155, 152, 121), 1.3),
    4: ("pine", (61, 47, 37), 1.1),
    5: ("palm", (111, 99, 82), 1.1),
    6: ("cypress", (87, 68, 60), 1.3),
    7: ("ginkgo", (84, 77, 69), 1.1),
    8: ("spruce", (71, 55, 46), 1.1),
    9: ("fir", (109, 106, 105), 1.4, 1.5),
    10: ("olive", (94, 92, 82), 1.1),
    14: ("char", (105, 103, 100), 1.1),
}
# Pictures that tile to their very edges. The others do so by a bare band down their sides.
TO_THE_EDGE = {"linden", "oak", "pine", "cypress", "ginkgo", "spruce", "olive"}
# Long upright strips would break off where a mirrored copy begins: the same picture again.
REPEATED = {"cypress"}
# Cut wood: its strip, its mean lightness (linear) and how much of its colour is kept.
CUT_STRIP, CUT_LIGHT, CUT_COLOUR = 15, 0.17, 0.8


def grown(n):
    k = np.linspace(0, 1, n, dtype=np.float32)
    return k * k * (3 - 2 * k)


def strip(folder, name, mean, strong, bold=1.2):
    def read(which):
        pic = Image.open(folder / f"{name}-{which}.png").convert("RGB")
        # A bare band down the sides: leave it out and grow the new edges together.
        if name in TO_THE_EDGE:
            return np.asarray(pic.resize((W, H // 2), Image.LANCZOS), np.float32) / 255
        band, w = pic.width // 9, W + JOINT
        pic = pic.crop((band, 0, pic.width - band, pic.height)).resize((w, H // 2), Image.LANCZOS)
        a = np.asarray(pic, np.float32) / 255
        k = grown(JOINT)[None, :, None]
        return np.concatenate([a[:, W:] * (1 - k) + a[:, :JOINT] * k, a[:, JOINT:W]], axis=1)

    colour, normal = to_linear(read("basecolor")), read("normal") * 2 - 1
    normal[..., :2] *= strong
    light = colour.mean(-1, keepdims=True)
    colour = colour * np.clip(light / np.median(light), 0.02, 2) ** (bold - 1)
    # The picture's own glaring spots (a pine's orange scales) are taken half back.
    grey = colour.mean(-1, keepdims=True)
    tone = colour / np.maximum(grey, 1e-4)
    usual = np.median(tone, axis=(0, 1))
    far = np.linalg.norm(tone - usual, axis=-1, keepdims=True)
    colour = grey * (usual + (tone - usual) * np.minimum(1, 0.35 / np.maximum(far, 1e-4)))
    # Cracks see less of the sky.
    height = read("height")[..., :1]
    lo, hi = np.percentile(height, (2, 70))
    colour = colour * (0.45 + 0.55 * np.clip((height - lo) / max(hi - lo, 0.05), 0, 1))

    def twice(a, turn=(1, 1, 1)):
        other = np.roll(a[:, ::-1] * turn, W * 3 // 8, axis=1)
        both = np.concatenate([a, other])
        # Either picture tiles upwards, so it goes on past its end.
        k = grown(JOINT)[:, None, None]
        half = H // 2
        both[half : half + JOINT] = a[:JOINT] * (1 - k) + other[:JOINT] * k
        both[:JOINT] = other[:JOINT] * (1 - k) + a[:JOINT] * k
        return both

    if name in REPEATED:
        colour, normal = np.concatenate([colour] * 2), np.concatenate([normal] * 2)
    else:
        colour, normal = twice(colour), twice(normal, (-1, 1, 1))
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-4)
    for _ in range(4):
        colour = to_linear(to_srgb(colour) * (np.array(mean) / 255 / to_srgb(colour).mean((0, 1))))
    return let_in(to_srgb(colour)), let_in(normal * 0.5 + 0.5)


def cuts(folder):
    """The four pictures of cut wood, each brought to the same lightness, with relief from their light and dark."""
    colour, relief = [], []
    for i in range(1, 5):
        pic = Image.open(folder / f"cut-{i}.png").convert("RGB")
        grey = np.asarray(pic.resize((2 * W, 2 * W), Image.LANCZOS).convert("L"), np.float32) / 255
        dy, dx = np.gradient(grey)
        n = np.stack([-dx, dy, np.full_like(grey, 0.09)], -1)
        n = n.reshape(W, 2, W, 2, 3).mean((1, 3))
        relief.append(n / np.linalg.norm(n, axis=-1, keepdims=True) * 0.5 + 0.5)
        c = to_linear(np.asarray(pic.resize((W, W), Image.LANCZOS), np.float32) / 255)
        light = c.mean(-1, keepdims=True)
        c = light + (c - light) * CUT_COLOUR
        colour.append(to_srgb(c * CUT_LIGHT / light.mean()))
    return np.concatenate(colour).clip(0, 1), np.concatenate(relief)


def let_in(a):
    """A tiling picture drawn within the margins and going on in them: where one round of the trunk ends,
    the next begins with the very next speck."""
    (mx, my), (h, w, _) = MARGIN, a.shape
    out = w * mx / (1 - 2 * mx), h * my / (1 - 2 * my)
    box = (w - out[0], h - out[1], 2 * w + out[0], 2 * h + out[1])
    bands = [Image.fromarray(np.tile(a[..., c], (3, 3)).astype(np.float32)) for c in range(3)]
    return np.stack([np.asarray(b.resize((w, h), Image.BICUBIC, box)) for b in bands], axis=-1).clip(0, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    a = ap.parse_args()
    colour = np.zeros((2 * H, COLS * W, 3), np.uint8)
    relief = np.full((2 * H, COLS * W, 3), (128, 128, 255), np.uint8)
    with ThreadPoolExecutor(4) as pool:
        sets = [*pool.map(lambda s: (s[0], strip(a.folder, *s[1])), STRIPS.items()), (CUT_STRIP, cuts(a.folder))]
        for i, made in sets:
            at = slice(i // COLS * H, (i // COLS + 1) * H), slice(i % COLS * W, (i % COLS + 1) * W)
            colour[at], relief[at] = ((m * 255 + 0.5).astype(np.uint8) for m in made)
    for name, sheet in (("barks.webp", colour), ("barks_relief.webp", relief)):
        Image.fromarray(sheet, "RGB").save(OUT / name, quality=84, method=4)
        print(f"{name}: {(OUT / name).stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()

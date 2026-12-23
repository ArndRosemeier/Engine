#!/usr/bin/env python3
"""Pack pictures of leafy twigs into the trees' leaf sheet (colour with alpha, and relief).

    python tools/twig_sheet.py <folder>

`<folder>` holds one picture per kind (`oak.webp`), its relief as `oak-normal.png` and
`oak-height.png` (fal.ai Patina reads both from the picture). Every twig stands on a flat blue ground with
its stem at the bottom centre; strands (`hangs`) hang from the picture's top and are turned over, because a
card's foot is where it holds on. Written to `engine/assets/vegetation/twigs.webp` and
`twigs_relief.webp`, in the cells `engine/src/vegetation/atlas.rs` names.

Each cell keeps the mean colour given in `CELLS`: the kinds' tints, autumn colours and far crowns were
chosen for it. The height map makes a crown of many sprays readable: leaves that lie deep are darkened,
and the deepest are left out until no more of the cell than `AIRY` (0.3) is covered (a pressed twig is far
denser than one on a tree). Light and dark from leaf to leaf are drawn apart (`BOLD`).
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from leaf_sheet import cut_out  # noqa: E402  (one cutter for both sheets)

OUT = Path(__file__).resolve().parent.parent / "engine/assets/vegetation"
CELL, COLS, ROWS, MARGIN = 512, 4, 9, 6
BOLD = 1.5
# Big leaves stay whole, so their twigs stay fuller.
AIRY = {"plane": 0.45, "linden": 0.42, "oak": 0.38, "oak_b": 0.38, "maple_b": 0.37, "chestnut": 0.4, "ponderosa": 0.42}
# These are meant to close, or are thin as they are.
CLOSED = {"palm", "palmdead", "bank", "moss", "moss_far", "willow", "hawthorn", "hazel", "ivy", "fern"}
# Strands that close up into a slab from afar unless they hang well apart.
SLIM = {"moss": 0.72, "moss_far": 0.6}
# A clump's mean colour (`atlas::CLUMP_TONE`): light, for a far tree's own colour multiplies it.
CLUMP = (150, 158, 140)
# cell: (picture, mean colour, how: "", "wide" (two cells, stem at the left),
# "hangs" or "fills" (stretched to fill the cell)
CELLS = {
    0: ("plane", (77, 104, 47), ""),
    1: ("linden", (74, 97, 44), ""),
    2: ("maple", (68, 98, 41), ""),
    3: ("oak", (74, 90, 45), ""),
    4: ("birch", (90, 111, 49), ""),
    5: ("chestnut", (74, 100, 45), ""),
    6: ("ginkgo", (133, 145, 56), ""),
    7: ("shrub", (89, 113, 57), ""),
    8: ("pine", (56, 82, 50), ""),
    9: ("cypress", (40, 63, 34), ""),
    10: ("spruce", (54, 71, 47), ""),
    11: ("box", (68, 96, 49), ""),
    12: ("palm", (89, 110, 48), "wide"),
    14: ("palmdead", (131, 101, 60), "wide"),
    16: ("willow", (89, 112, 56), "hangs"),
    17: ("hawthorn", (76, 103, 49), ""),
    18: ("hazel", (92, 116, 56), ""),
    19: ("bank", (85, 108, 51), ""),
    20: ("moss", (72, 76, 64), "hangs"),
    21: ("moss_far", (66, 70, 59), "hangs"),
    22: ("olive", (132, 139, 114), ""),
    23: ("worn", (83, 87, 52), ""),
    24: ("oak_b", (74, 90, 45), ""),
    25: ("ponderosa", (74, 92, 48), ""),
    26: ("fir", (50, 76, 50), ""),
    27: ("baldcypress", (90, 108, 50), ""),
    28: ("fern", (82, 110, 48), ""),
    29: ("birch_b", (90, 111, 49), ""),
    30: ("maple_b", (68, 98, 41), ""),
    31: ("ivy", (62, 90, 42), ""),
    # Whole masses of foliage for distant crowns.
    32: ("clump_leaf", CLUMP, "fills"),
    33: ("clump_fine", CLUMP, "fills"),
    34: ("clump_needle", CLUMP, "fills"),
    35: ("clump_spruce", CLUMP, "fills"),
}


def to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def scaled(plane, w, h):
    return np.asarray(Image.fromarray(plane.astype(np.float32), "F").resize((w, h), Image.BOX), dtype=np.float32)


def spread_under(colour, cover, h, w):
    """The colours round about carried under the clear texels, near ones first."""
    out, left = np.zeros((h, w, 3), np.float32), np.ones((h, w, 1), np.float32)
    pics = [Image.fromarray(p, "F") for p in (*np.moveaxis(colour, -1, 0), cover)]
    for r in (1, 2, 4, 8, 16, 32, 64, 128):
        planes = [np.asarray(p.resize((w // r, h // r), Image.BOX).resize((w, h), Image.BILINEAR)) for p in pics]
        share = left * np.clip(planes[3][..., None] * 4, 0, 1)
        out += share * np.stack(planes[:3], -1) / np.maximum(planes[3][..., None], 1e-4)
        left = left - share
    return out + left * colour.sum((0, 1)) / max(cover.sum(), 1e-4)


def slimmed(alpha, share):
    """The columns to read so that each hanging strand is only `share` as wide (-1: none)."""
    w = alpha.shape[1]
    cover = np.convolve(alpha.sum(0), np.ones(w // 60) / (w // 60), "same")
    cuts = [0]
    for i in range(1, 6):  # six strands: the clearest gap near each sixth
        a, b = int(w * (i - 0.4) / 6), int(w * (i + 0.4) / 6)
        cuts.append(a + int(cover[a:b].argmin()))
    x = np.arange(w)
    for a, b in zip(cuts, cuts[1:] + [w]):
        mid = (a + b - 1) / 2
        x[a:b] = np.round(mid + (x[a:b] - mid) / share)
        x[a:b][(x[a:b] < a) | (x[a:b] >= b)] = -1
    return x


def tapered(alpha):
    """The rows and columns to read so that the strands lean together and the outer ones hang half as long
    (row -1: none): from afar they run together, and a tuft must still end in a tip, not a square tab."""
    h, w = alpha.shape
    down = np.arange(h)[:, None] / h
    x = np.linspace(-1, 1, w)[None] / (1 - 0.7 * down)
    y = np.round(np.arange(h)[:, None] / np.maximum(1 - 0.55 * np.abs(x) ** 1.3, 0.05)).astype(int)
    cols = np.clip(np.round((x + 1) / 2 * (w - 1)), 0, w - 1).astype(int)
    return np.where((y < h) & (np.abs(x) <= 1), y, -1), cols


def cell(folder, name, mean, how):
    rgb, alpha, box = cut_out(folder / f"{name}.webp", with_box=True)
    relief = np.asarray(Image.open(folder / f"{name}-normal.png").convert("RGB"), np.float32)[box] / 127.5 - 1
    height = np.asarray(Image.open(folder / f"{name}-height.png").convert("L"), np.float32)[box] / 255
    if name == "willow":  # less of the bare stems at the top
        rgb, alpha, relief, height = (p[len(p) // 12 :] for p in (rgb, alpha, relief, height))
    if name in SLIM:
        keep = slimmed(alpha, SLIM[name])
        rgb, alpha, relief, height = (p[:, keep] for p in (rgb, alpha, relief, height))
        alpha = alpha * (keep >= 0)
        rows, cols = tapered(alpha)
        rgb, alpha, relief, height = (p[rows, cols] for p in (rgb, alpha, relief, height))
        alpha = alpha * (rows >= 0)
    if how == "hangs":
        rgb, alpha, relief, height = (p[::-1] for p in (rgb, alpha, relief, height))
        relief = relief * (1, -1, 1)
    w = CELL * (2 if how == "wide" else 1)
    h = CELL
    # The stem's foot goes to the middle of the cell's bottom edge.
    bh, bw = alpha.shape
    if how == "":
        rows = alpha[-max(bh // 40, 4):]
        foot = (rows.sum(0) * np.arange(bw)).sum() / max(rows.sum(), 1e-4)
        if name == "bank":
            foot = bw / 2
        half = max(foot, bw - foot)
        k = min((w / 2 - MARGIN) / half, (h - 2 * MARGIN) / bh)
        x0 = round(w / 2 - foot * k)
    else:
        k = None
        x0 = MARGIN
    nw, nh = (w - 2 * MARGIN, h - 2 * MARGIN) if k is None else (round(bw * k), round(bh * k))
    x0 = min(max(x0, 0), w - nw)
    y0 = h - MARGIN - nh
    # Nothing in a tree is bluer than it is green or red: that is the ground shining through.
    linear = to_linear(np.dstack([rgb[..., :2], np.minimum(rgb[..., 2], rgb[..., :2].max(-1))]))
    if mean == CLUMP:
        linear = np.repeat(linear[..., :2].mean(-1, keepdims=True), 3, -1)
    if name not in CLOSED and mean != CLUMP:
        most = AIRY.get(name, 0.3) * w * h / (k * k)
        height = np.asarray(Image.fromarray(np.uint8(height * 255)).filter(ImageFilter.GaussianBlur(3)), np.float32) / 255
        inside = height[alpha > 0.5]
        if inside.size > most:
            low = np.quantile(inside, 1 - most / inside.size)
            alpha = alpha * np.clip((height - low) / 0.02 + 0.5, 0, 1)
    # What lies deep in the twig sees less of the sky.
    lo, hi = np.quantile(height[alpha > 0.5], (0.03, 0.75))
    deep = np.clip((height - lo) / max(hi - lo, 0.05), 0, 1)
    linear = linear * (0.45 + 0.55 * deep)[..., None]
    light = np.maximum(linear.mean(-1, keepdims=True), 1e-4)
    usual = light[alpha > 0.5].mean()
    linear = linear * np.clip(light / usual, 0.15, 3) ** (BOLD - 1)
    small = scaled(alpha, nw, nh)
    colour, cover = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
    normal = np.zeros((h, w, 3), np.float32)
    at = slice(y0, y0 + nh), slice(x0, x0 + nw)
    cover[at] = small
    for c in range(3):
        colour[(*at, c)] = scaled(linear[..., c] * alpha, nw, nh)
        normal[(*at, c)] = scaled(relief[..., c] * alpha, nw, nh)
    # The spray as a whole lies flat: only its leaves lean.
    normal[..., :2] -= cover[..., None] * normal[..., :2].sum((0, 1)) / cover.sum()
    normal[..., 2] += 1 - cover
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-4)
    full = spread_under(colour, cover, h, w)
    solid = cover > 0.5
    # sRGB mean, as the kinds' tints were chosen by eye.
    for _ in range(3):
        full = to_linear(to_srgb(full) * (np.array(mean) / 255 / to_srgb(full[solid]).mean(0)))
    rgba = np.dstack([to_srgb(full), np.clip(cover * 1.2, 0, 1)])
    print(f"{name}: covers {solid.mean():.2f}")
    return rgba, normal * 0.5 + 0.5


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    a = ap.parse_args()
    colour = np.zeros((ROWS * CELL, COLS * CELL, 4), np.uint8)
    relief = np.full((ROWS * CELL, COLS * CELL, 3), (128, 128, 255), np.uint8)
    with ThreadPoolExecutor(4) as pool:
        made = pool.map(lambda c: (c[0], cell(a.folder, *c[1])), CELLS.items())
        for i, (rgba, n) in made:
            y, x = i // COLS * CELL, i % COLS * CELL
            colour[y : y + CELL, x : x + rgba.shape[1]] = (rgba * 255 + 0.5).astype(np.uint8)
            relief[y : y + CELL, x : x + rgba.shape[1]] = (n * 255 + 0.5).astype(np.uint8)
    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(colour, "RGBA").save(OUT / "twigs.webp", quality=86, alpha_quality=90, exact=True, method=4)
    Image.fromarray(relief, "RGB").save(OUT / "twigs_relief.webp", quality=84, method=4)
    for f in ("twigs.webp", "twigs_relief.webp"):
        print(f"{f}: {(OUT / f).stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Pack pictures of sprays and blossoms on a plain background into a town's leaf sheet.

    python tools/leaf_sheet.py <picture> x 8 [--out sheet.webp] [--width 512]

Written to `engine/assets/surfaces/leaf/sheet.webp` (colour with alpha), two cells across and four down in
the order given, as `engine/src/settlement/building/greenery.rs` reads them: rose shoot, rose blossoms,
window-box leaves, window-box blossoms, climbing beans, cabbage leaf, leek, herbs. Each picture stands on one flat colour; it is cut out, cropped to what is
left and fitted into its cell. The colour of the edges is carried outwards under the clear texels, so
nothing of the background shows when the sheet is drawn small.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent.parent / "engine/assets/surfaces/leaf/sheet.webp"
MARGIN = 6


def cut_out(path, with_box=False):
    """Colour and coverage of what stands on the blue ground, cropped (`with_box`: and where)."""
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255
    h, w, _ = rgb.shape
    rim = np.concatenate([rgb[:8].reshape(-1, 3), rgb[-8:].reshape(-1, 3), rgb[:, :8].reshape(-1, 3), rgb[:, -8:].reshape(-1, 3)])
    back = np.median(rim, axis=0)
    # A blue ground: what is bluer than it is red or green belongs to it.
    ground = (rgb[..., 2] - rgb[..., :2].max(-1)) / max(back[2] - back[:2].max(), 0.05)
    alpha = np.clip((0.75 - ground) / 0.5, 0, 1)
    # Take the ground's share out of the edge, and what blue is left over.
    a = np.maximum(alpha, 0.05)[..., None]
    rgb = np.clip((rgb - back * (1 - a)) / a, 0, 1)
    rgb[..., 2] = np.minimum(rgb[..., 2], rgb[..., :2].max(-1))
    ys, xs = np.where(alpha > 0.5)
    box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
    return (rgb[box], alpha[box], box) if with_box else (rgb[box], alpha[box])


def shrink(plane, w, h):
    return np.asarray(Image.fromarray(plane.astype(np.float32), "F").resize((w, h), Image.BOX), dtype=np.float32)


def cell(path, size):
    rgb, alpha = cut_out(path)
    n = size - 2 * MARGIN
    small = shrink(alpha, n, n)
    colour = np.stack([shrink(rgb[..., k] * alpha, n, n) for k in range(3)], -1)
    full, cover = np.zeros((size, size, 3), np.float32), np.zeros((size, size), np.float32)
    full[MARGIN:-MARGIN, MARGIN:-MARGIN], cover[MARGIN:-MARGIN, MARGIN:-MARGIN] = colour, small
    # Under the clear texels: the colours round about, near ones first.
    out = np.zeros_like(full)
    left = np.ones((size, size, 1), np.float32)
    pic = [Image.fromarray(p, "F") for p in (*np.moveaxis(full, -1, 0), cover)]
    for r in (0, 1, 2, 4, 8, 16, 32, 64, 128):
        planes = [np.asarray(p.resize((size // max(r, 1),) * 2, Image.BOX).resize((size, size), Image.BILINEAR)) for p in pic]
        c = planes[3][..., None]
        share = left * np.clip(c * 4, 0, 1)
        out += share * np.stack(planes[:3], -1) / np.maximum(c, 1e-4)
        left = left - share
    out += left * full.sum((0, 1)) / max(cover.sum(), 1e-4)
    # A little fuller than the picture: thin stems outlive the smaller mips.
    return np.dstack([np.clip(out, 0, 1), np.clip(cover * 1.25, 0, 1)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pictures", type=Path, nargs=8)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--width", type=int, default=512)
    a = ap.parse_args()
    c = [cell(p, a.width // 2) for p in a.pictures]
    sheet = np.vstack([np.hstack(c[i:i + 2]) for i in range(0, 8, 2)])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((sheet * 255 + 0.5).astype(np.uint8), "RGBA").save(a.out, quality=88, alpha_quality=95, exact=True, method=6)
    print(f"{a.out}: {a.out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Make a photograph of bark tile both ways, for `tools/bark_sheet.py`.

    python tools/bark_tile.py <photo> <out.png>

Evens out the light across the photograph, lays opposite edges over each other and grows them together along
the line where they differ least, so no soft band shows. Its relief comes from fal.ai Patina
(`fal-ai/patina`, maps basecolor, normal and height): give it the picture with a rim of 128 px of its own
other side round it and cut that off again, else the relief breaks at the edges.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

SIZE = (1024, 2048)


def closed(a, band):
    """`a` (rows, columns, colours) tiling from side to side: its last `band` columns lie over its first."""
    left, right = a[:, :band], a[:, -band:]
    cost = gaussian_filter(((left - right) ** 2).sum(-1), 2)
    for y in range(1, len(cost)):
        above = np.pad(cost[y - 1], 1, constant_values=np.inf)
        cost[y] += np.minimum(np.minimum(above[:-2], above[1:-1]), above[2:])
    x, own = 20 + int(cost[-1, 20:-20].argmin()), np.zeros(cost.shape, np.float32)
    for y in range(len(cost) - 1, -1, -1):
        own[y, x:] = 1
        if y:
            lo = max(x - 1, 8)
            x = lo + int(cost[y - 1, lo : min(x + 2, band - 8)].argmin())
    own = gaussian_filter(own, (1.5, 2.5))[..., None]
    out = a[:, :-band].copy()
    out[:, :band] = left * own + right * (1 - own)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    pic = np.asarray(Image.open(a.photo).convert("RGB").resize(SIZE, Image.LANCZOS), np.float32)
    light = gaussian_filter(pic.mean(-1), 160, mode="reflect")
    pic = pic * (light.mean() / light)[..., None]
    pic = closed(closed(pic, 150).transpose(1, 0, 2), 220).transpose(1, 0, 2)
    Image.fromarray(pic.clip(0, 255).astype(np.uint8)).resize(SIZE, Image.LANCZOS).save(a.out)


if __name__ == "__main__":
    main()

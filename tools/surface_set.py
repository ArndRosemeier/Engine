#!/usr/bin/env python3
"""Turn PBR maps of a tiling surface into a set the engine ships (`engine/assets/surfaces`).

    python tools/surface_set.py <maps dir> <name> --mean 150,120,96 --rough 0.8,0.1 [--turn] [--size 512]

`<maps dir>` holds `basecolor.png`, `normal.png` (+y up the image), `height.png` and `roughness.png`,
as an image-to-material model or a scan gives them, already tiling. Written into
`engine/assets/surfaces/<name>/`:

    albedo.jpg   sRGB colour, broad light and shade taken out, its mean moved to --mean
    normal.jpg   tangent-space normal
    detail.jpg   occlusion (r), roughness (g), relief height (b, 0 deepest)

`--mean` keeps a surface's average colour where the tints of `settlement` expect it; `--sat` scales
how colourful it is about its own grey. `--rough mean,spread` replaces the level of the roughness map
(models guess it badly) and keeps its pattern. `--relief` and `--contrast` calm a set that also
serves for cloth and paint (plaster). `--turn` turns the picture by 90 degrees (planks along u).
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent.parent / "engine/assets/surfaces"
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def blur(a, sigma):
    """Gaussian blur that wraps round the edges (the surface tiles)."""
    h, w = a.shape
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :]
    g = np.exp(-2 * (np.pi * sigma) ** 2 * (fx**2 + fy**2))
    return np.fft.irfft2(np.fft.rfft2(a) * g, s=(h, w)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("maps", type=Path)
    ap.add_argument("name")
    pair = lambda t: [float(x) for x in t.split(",")]
    ap.add_argument("--mean", type=pair, required=True, help="sRGB 0..255 the colour averages to")
    ap.add_argument("--rough", type=pair, default=[0.85, 0.08])
    ap.add_argument("--sat", type=float, default=1.0)
    ap.add_argument("--even", type=float, default=0.6, help="how much of the broad light and shade is taken out")
    ap.add_argument("--relief", type=float, default=1.0, help="how steep the relief is, 1 as in the maps")
    ap.add_argument("--contrast", type=float, default=1.0, help="how far the colour strays from its mean")
    ap.add_argument("--turn", action="store_true")
    ap.add_argument("--size", type=int, default=512)
    a = ap.parse_args()

    def read(name, mode):
        im = Image.open(a.maps / f"{name}.png").convert(mode).resize((a.size, a.size), Image.LANCZOS)
        if a.turn:
            im = im.transpose(Image.ROTATE_90)
        return np.asarray(im, dtype=np.float32) / 255

    lin = read("basecolor", "RGB") ** 2.2
    lum = lin @ LUMA
    lin *= ((lum.mean() / np.maximum(blur(lum, a.size / 6), 1e-4)) ** a.even)[..., None]
    lum = (lin @ LUMA)[..., None]
    lin = np.maximum(lum + (lin - lum) * a.sat, 0)
    lin = np.maximum(lin.mean((0, 1)) + (lin - lin.mean((0, 1))) * a.contrast, 0)
    want = (np.array(a.mean, dtype=np.float32) / 255) ** 2.2
    for _ in range(4):  # clipping moves the mean a little
        lin = np.clip(lin * want / np.maximum(lin.mean((0, 1)), 1e-4), 0, 1)
    albedo = lin ** (1 / 2.2)

    n = read("normal", "RGB") * 2 - 1
    if a.turn:  # the picture's x axis is now its old -y, its y axis the old x
        n = np.stack([-n[..., 1], n[..., 0], n[..., 2]], -1)
    n[..., :2] *= a.relief
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-4)

    height = read("height", "L")
    lo, hi = np.percentile(height, [1, 99])
    height = np.clip((height - lo) / max(hi - lo, 1e-3), 0, 1)
    height = 1 + (height - 1) * min(a.relief, 1)
    # Hollows see less of the sky than what stands round them.
    hollow = sum(np.maximum(blur(height, s) - height, 0) for s in (a.size / 128, a.size / 40))
    occlusion = np.clip(1 - 1.1 * hollow, 0.25, 1)
    rough = read("roughness", "L")
    rough = np.clip(a.rough[0] + (rough - rough.mean()) / max(rough.std(), 1e-3) * a.rough[1] / 2, 0.2, 1)

    d = OUT / a.name
    d.mkdir(parents=True, exist_ok=True)
    q = lambda x: Image.fromarray(np.clip(np.round(x * 255), 0, 255).astype(np.uint8))
    q(albedo).save(d / "albedo.jpg", quality=91, subsampling=0)
    q(n * 0.5 + 0.5).save(d / "normal.jpg", quality=93, subsampling=0)
    q(np.dstack([occlusion, rough, height])).save(d / "detail.jpg", quality=90, subsampling=0)
    print(a.name, [round(float(v)) for v in (albedo.mean((0, 1)) * 255)], sum(f.stat().st_size for f in d.iterdir()) // 1024, "KB")


if __name__ == "__main__":
    main()

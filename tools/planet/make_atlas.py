#!/usr/bin/env python3
"""Turn a drawing of a planet into its map: land and sea, mountains worn down
by rivers, rain blown in from the sea, and every river from its spring to its
mouth.

    python make_atlas.py drawing.json out_folder [--small]

The drawing says where continents and mountain belts lie (spines: lists of
[latitude, longitude] with a width in km). The rest follows from it. The same
drawing gives the same map. Needs numpy, scipy, numba, pillow. Three minutes
on four cores; `--small` takes twenty seconds and is for trying a drawing out.

Written: `atlas.bin` for `engine::globe::Atlas`, `map.png` to look at, and
`check.npz` with the numbers. Start from `example.json` beside this file.
`land`, `water` (gulfs cut into it), `mountains` and `tables` (where
`Atlas::marked` is high) are spines; `bend` and `ragged` fray the coasts;
`least_river` is the flow in m3/s from which a river is drawn.
"""
import json, sys, heapq, math, struct, zlib
from pathlib import Path
import numpy as np
from numba import njit, prange
from scipy import ndimage as ndi


@njit(cache=True)
def _hash(x, y, z, s):
    h = (x * 374761393 + y * 668265263 + z * 1274126177 + s * 982451653) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 2246822519) & 0xFFFFFFFF
    return h ^ (h >> 13)


@njit(cache=True)
def _noise(x, y, z, s):
    xi, yi, zi = math.floor(x), math.floor(y), math.floor(z)
    fx, fy, fz = x - xi, y - yi, z - zi
    u = fx * fx * fx * (fx * (fx * 6 - 15) + 10)
    v = fy * fy * fy * (fy * (fy * 6 - 15) + 10)
    w = fz * fz * fz * (fz * (fz * 6 - 15) + 10)
    r = 0.0
    for k in range(2):
        for j in range(2):
            for i in range(2):
                h = _hash(int(xi) + i, int(yi) + j, int(zi) + k, s)
                g = ((h & 1023) / 511.5 - 1) * (fx - i) + ((h >> 10 & 1023) / 511.5 - 1) * (fy - j) \
                    + ((h >> 20 & 1023) / 511.5 - 1) * (fz - k)
                r += g * (u if i else 1 - u) * (v if j else 1 - v) * (w if k else 1 - w)
    return r * 1.35


@njit(parallel=True, cache=True)
def fbm(P, freq, octaves, gain, seed):
    H, W, _ = P.shape
    out = np.zeros((H, W), np.float32)
    for y in prange(H):
        for x in range(W):
            a, f, s, t = 1.0, freq, 0.0, 0.0
            for o in range(octaves):
                s += a * _noise(P[y, x, 0] * f, P[y, x, 1] * f, P[y, x, 2] * f, seed + o * 7919)
                t += a
                a *= gain
                f *= 2.03
            out[y, x] = 1.6 * s / t
    return out


def sphere(W, H):
    """Unit places of the middles of the map's cells. +Y north; mirrored: only the noise is read off them."""
    lat = (0.5 - (np.arange(H) + 0.5) / H) * np.pi
    lon = ((np.arange(W) + 0.5) / W - 0.5) * 2 * np.pi
    c = np.cos(lat)[:, None]
    return np.stack([-c * np.sin(lon)[None], np.repeat(np.sin(lat)[:, None], W, 1), c * np.cos(lon)[None]], -1)


def place(latlon):
    la, lo = np.radians(latlon[0]), np.radians(latlon[1])
    return np.array([-np.cos(la) * np.sin(lo), np.sin(la), np.cos(la) * np.cos(lo)])


@njit(parallel=True, cache=True)
def spine_distance(P, pts, wid):
    """Distance to a spine as a share of its width there, and how far along (0..1)."""
    H, W, _ = P.shape
    n = len(pts)
    out = np.full((H, W), 1e9, np.float32)
    for y in prange(H):
        for x in range(W):
            p = P[y, x]
            best = 1e9
            for i in range(max(n - 1, 1)):
                a = pts[i]
                b = pts[min(i + 1, n - 1)]
                ab = b - a
                l2 = (ab * ab).sum()
                t = 0.0 if l2 == 0 else min(1.0, max(0.0, ((p - a) * ab).sum() / l2))
                q = a + ab * t
                q = q / math.sqrt((q * q).sum())
                d = math.sqrt(((p - q) ** 2).sum()) / (wid[i] * (1 - t) + wid[min(i + 1, n - 1)] * t)
                best = min(best, d)
            out[y, x] = best
    return out


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def spines(P, items, R, bent, in_km=False):
    """For each item its closeness: 1 on the spine, 0 at its width, below beyond."""
    for it in items:
        pts = np.array([place(p) for p in densify(it["spine"])])
        w = np.interp(np.linspace(0, 1, len(pts)), np.linspace(0, 1, len(it["km"])), it["km"]) / R
        # Counted in thousands of km, so that the same noise frays a wide
        # continent and a narrow island alike.
        size = min(float(np.mean(it["km"])), 1000) / 1000 if in_km else 1.0
        yield it, (1 - spine_distance(bent, pts, w)) * size


def densify(spine):
    if len(spine) == 1:
        return spine
    out = []
    for a, b in zip(spine, spine[1:]):
        for t in np.linspace(0, 1, 6)[:-1]:
            east = (b[1] - a[1] + 180) % 360 - 180  # the short way round
            out.append([a[0] + (b[0] - a[0]) * t, a[1] + east * t])
    return out + [spine[-1]]


DX = np.array([1, 1, 0, -1, -1, -1, 0, 1])
DY = np.array([0, 1, 1, 1, 0, -1, -1, -1])


@njit(cache=True)
def flood(h, sea, jit):
    """Receivers of every land cell, pits filled; and an order from the sea upward."""
    H, W = h.shape
    rec = np.full(H * W, -1, np.int32)
    f = h.copy().ravel()
    done = sea.copy().ravel()
    order = np.empty(H * W, np.int32)
    n = 0
    heap = [(0.0, 0)]
    heap.pop()
    dx = np.array([1, 1, 0, -1, -1, -1, 0, 1])
    dy = np.array([0, 1, 1, 1, 0, -1, -1, -1])
    for y in range(H):
        for x in range(W):
            if not sea[y, x]:
                continue
            for k in range(8):
                yy, xx = y + dy[k], (x + dx[k]) % W
                if 0 <= yy < H and not sea[yy, xx]:
                    heapq.heappush(heap, (0.0, y * W + x))
                    break
    while heap:
        z, i = heapq.heappop(heap)
        y, x = divmod(i, W)
        if not sea[y, x]:
            order[n] = i
            n += 1
        for k in range(8):
            yy, xx = y + dy[k], (x + dx[k]) % W
            if not (0 <= yy < H):
                continue
            j = yy * W + xx
            if done[j]:
                continue
            done[j] = True
            f[j] = max(f[j], z + 0.02 + 0.02 * jit[yy, xx])
            rec[j] = i
            heapq.heappush(heap, (f[j], j))
    # Steepest way down on the filled ground.
    for m in range(n):
        i = order[m]
        y, x = divmod(i, W)
        c = max(math.cos((0.5 - (y + 0.5) / H) * math.pi), 0.05)
        best, to = 0.0, rec[i]
        for k in range(8):
            yy, xx = y + dy[k], (x + dx[k]) % W
            if not (0 <= yy < H):
                continue
            j = yy * W + xx
            d = math.sqrt((dx[k] * c) ** 2 + dy[k] ** 2)
            s = (f[i] - (0.0 if sea[yy, xx] else f[j])) / d * (0.6 + 0.8 * jit[yy, xx])
            if s > best and (sea[yy, xx] or f[j] < f[i]):
                best, to = s, j
        rec[i] = to
    return f.reshape(H, W), rec, order[:n]


@njit(cache=True)
def gather(rec, order, a):
    a = a.copy()
    for m in range(len(order) - 1, -1, -1):
        i = order[m]
        if rec[i] >= 0:
            a[rec[i]] += a[i]
    return a


@njit(cache=True)
def wear(h, rec, order, area, U, K, dt, m, cell, H, W):
    """One implicit step of stream power: rivers cut, the land rises."""
    h = h.ravel().copy()
    for q in range(len(order)):
        i = order[q]
        r = rec[i]
        y, x = divmod(i, W)
        yr, xr = divmod(r, W)
        c = max(math.cos((0.5 - (y + 0.5) / H) * math.pi), 0.05)
        ddx = abs(x - xr)
        ddx = min(ddx, W - ddx)
        L = cell * math.sqrt((ddx * c) ** 2 + (y - yr) ** 2)
        F = K[i] * dt * area[i] ** m / L
        hr = max(h[r], 0.0)
        h[i] = (h[i] + dt * U[i] + F * hr) / (1 + F)
        if h[i] < hr + 0.05:
            h[i] = hr + 0.05
    return h.reshape(H, W)


@njit(parallel=True, cache=True)
def blow(h, land, warm, lat):
    """Rain: wind carries moisture from the sea; rising ground wrings it out."""
    H, W = h.shape
    rain = np.zeros((H, W), np.float32)
    for y in prange(H):
        la = abs(lat[y])
        step = 1 if la > 0.55 else -1  # west winds beyond 32 degrees, trades within
        reach = max(math.cos(lat[y]), 0.1) * W / 4096.0
        wet = 0.7
        for n in range(2 * W):
            x = (n * step) % W
            b = (x - step) % W
            if not land[y, x]:
                wet += (1.0 - wet) * 0.02 / reach * 0.25 * 4 * reach
                r = 0.55 * wet
            else:
                up = max(0.0, max(h[y, x], 0) - max(h[y, b], 0))
                give = wet * (0.0035 + min(0.00016 * up, 0.12))
                # The wood breathes most of it out again.
                wet = wet - give * 0.55 + (0.42 - wet) * 0.0010
                r = give / 0.0068
            rain[y, x] = r
    return rain


def main():
    drawing = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    R = drawing["radius_km"]
    seed = drawing["seed"]
    small = "--small" in sys.argv
    sizes = [(512, 60), (1024, 40)] + ([] if small else [(2048, 22), (4096, 9)])
    h = None
    for W, steps in sizes:
        H = W // 2
        P = sphere(W, H)
        cell = math.pi * R / H  # km
        def warped(freq, gain, by, salt):
            b = P + by * np.stack([fbm(P, freq, 8, gain, seed + salt + k) for k in range(3)], -1)
            return b / np.linalg.norm(b, axis=-1, keepdims=True)
        bent = warped(1.6, 0.55, drawing.get("bend", 0.13), 11)
        # Ranges run crooked, in strands.
        folded = warped(4.5, 0.62, 0.11, 21)
        c = np.full((H, W), -1.0, np.float32)
        for it, near in spines(P, drawing["land"], R, bent, True):
            near = np.maximum(near, -1) * it.get("weight", 1)
            k = 0.07  # soft maximum, so continents grow together
            c = k * np.logaddexp(c / k, near / k)
        for it, near in spines(P, drawing.get("water", []), R, bent):
            c = np.minimum(c, c - 1.1 * smooth(-0.1, 0.8, near))
        rag = fbm(P, 3.1, 12, 0.56, seed + 1)
        c = c + rag * drawing.get("ragged", 0.42)
        sea = c <= 0
        # Ponds are land, specks are not.
        lab, n = ndi.label(sea)
        sizes_ = np.bincount(lab.ravel())
        sea = np.isin(lab, np.flatnonzero(sizes_ > (W / 4096) ** 2 * 900)) & sea
        c = np.where(sea, np.minimum(c, -1e-4), np.maximum(c, 1e-4))
        land = ~sea
        inland = smooth(0, 0.6, c)
        belt = np.zeros((H, W), np.float32)
        broken = fbm(P, 9, 8, 0.55, seed + 2)
        strands = 1 - smooth(0.0, 0.34, np.abs(fbm(folded, 11, 4, 0.5, seed + 9)))
        for it, near in spines(P, drawing["mountains"], R, folded):
            b = smooth(-0.25, 0.95, near + broken * 0.9 - 0.15) * it["high"] * (0.45 + 0.55 * strands)
            belt = np.maximum(belt, b)
        soft = fbm(P, 5, 7, 0.5, seed + 3)
        U = (0.045 + 0.10 * inland + 0.13 * smooth(-0.2, 0.6, soft) * inland + 1.0 * belt) * smooth(0, 0.05, c)
        U = U.astype(np.float64).ravel() * 400  # m per step
        K = (0.055 * (1 + 0.8 * fbm(P, 14, 4, 0.5, seed + 4))).clip(0.012, 1).astype(np.float64).ravel()
        lat = (0.5 - (np.arange(H) + 0.5) / H) * np.pi
        jit = np.random.default_rng(seed).random((H, W))
        if h is None:
            h = np.where(land, 40 + 500 * inland + 1800 * belt + 60 * jit, -1).astype(np.float64)
        else:
            h = ndi.zoom(h, 2, order=1, mode="grid-wrap", grid_mode=True)
            h = np.where(land, np.maximum(h, 1) + 30 * broken * inland, -1)
            h = np.where(land, np.maximum(h, 0.5), -1)
        size = (cell * cell * np.cos(lat))[:, None].repeat(W, 1).ravel()
        rain = blow(h, land, None, lat)
        for s in range(steps):
            if s % 6 == 5:
                rain = blow(h, land, None, lat)
                rain = ndi.gaussian_filter(rain, [W / 180, W / 300], mode=["nearest", "wrap"])
            f, rec, order = flood(h, sea, jit)
            area = gather(rec, order, size * np.clip(rain.ravel(), 0.15, 3))
            h = wear(f, rec, order, area, U * 0.10, K, 1.0, 0.45, cell, H, W)
            # Hillsides creep.
            g = ndi.gaussian_filter(h, 0.8, mode=["nearest", "wrap"])
            high = smooth(50, 800, h)
            h = np.where(land, h + (g - h) * 0.10 * high, -1)
        print(W, "land %.2f" % (land.sum(1) * np.cos(lat)).sum().__truediv__((np.cos(lat) * W).sum()),
              "highest %.0f" % h.max(), "mean %.0f" % h[land].mean(), flush=True)
    rain = blow(h, land, None, lat)
    rain = ndi.gaussian_filter(rain, [W / 180, W / 260], mode=["nearest", "wrap"])
    bands = 0.16 * np.cos(6 * lat)[:, None]
    rain = np.clip(0.30 + 0.34 * rain + bands + 0.16 * fbm(P, 6, 6, 0.5, seed + 6), 0, 1)
    f, rec, order = flood(h, sea, jit)
    h = np.where(land, f, h)
    # Cubic metres a second: rain of up to 4.5 m a year, half of it runs off.
    flow = gather(rec, order, size * 1e6 * rain.ravel() * 4.5 * 0.5 / 3.156e7)
    # The sea's floor by distance from the coast: shelf, slope, deep.
    off = ndi.distance_transform_edt(np.concatenate([sea, sea, sea], 1))[:, W:2 * W] * cell
    shelf = 90 + 150 * smooth(-0.5, 0.5, fbm(P, 4, 4, 0.5, seed + 7))
    deep = 3 + 70 * smooth(0, shelf * 0.7, off) + 3600 * smooth(shelf * 0.7, shelf * 3, off)
    deep = deep * (1 + 0.25 * fbm(P, 12, 7, 0.5, seed + 8))
    h = np.where(sea, -deep, h)
    # How rough the ground is between the map's cells: metres.
    rise = ndi.generic_gradient_magnitude(np.maximum(h, 0), ndi.sobel, mode="nearest") / 8
    rough = ndi.gaussian_filter(np.where(land, rise, 0), 2.0, mode=["nearest", "wrap"])
    rough = np.clip(rough * 1.5 + 900 * belt, 0, 2600) * land
    table = np.zeros((H, W), np.float32)
    for it, near in spines(P, drawing.get("tables", []), R, bent):
        table = np.maximum(table, smooth(0.0, 0.45, near + broken * 0.4))
    write(out, W, H, h, rain, rough, table, rec, order, flow, drawing, sea)


def write(out, W, H, h, rain, rough, table, rec, order, flow, drawing, sea, given=None, levels=None):
    """`given`, for a map made of measured heights: how warm each cell is at the sea's level (degrees
    Celsius) and the level of the lake in or by it (metres, NaN far from any). `levels`: how high the
    rivers' water stands, if not as high as the ground."""
    from PIL import Image
    least = drawing.get("least_river", 150.0)
    flat = (h if levels is None else levels).ravel()
    wet = np.flatnonzero((flow > least) & ~sea.ravel())
    idx = np.full(W * H, -1, np.int64)
    idx[wet] = np.arange(len(wet))
    ends = np.unique(rec[wet][idx[rec[wet]] < 0])
    ends = ends[ends >= 0]
    idx[ends] = len(wet) + np.arange(len(ends))
    nodes = np.concatenate([wet, ends])
    y, x = np.divmod(nodes, W)
    rng = np.random.default_rng(drawing["seed"] + 5)
    px, py = x + 0.5 + rng.uniform(-0.28, 0.28, len(x)), y + 0.5 + rng.uniform(-0.28, 0.28, len(x))
    down = np.full(len(nodes), -1, np.int64)
    down[:len(wet)] = idx[rec[wet]]
    # Draw each river's line smoother than the cells it came from.
    for _ in range(3):
        sx, sy, n = px * 2, py * 2, np.full(len(px), 2.0)
        i = np.flatnonzero(down >= 0)
        d = down[i]
        big = flow[nodes[i]] > 0.55 * flow[nodes[d]]  # the main stem above
        dx = (px[d] - px[i] + W / 2) % W - W / 2
        sx[i] += px[i] + dx
        sy[i] += py[d]
        n[i] += 1
        j, k = i[big], d[big]
        sx[k] += px[k] - dx[big]
        sy[k] += py[j]
        n[k] += 1
        keep = np.arange(len(px)) >= len(wet)
        px, py = np.where(keep, px, sx / n), np.where(keep, py, sy / n)
    lat = (0.5 - py / H) * np.pi
    lon = (px / W - 0.5) * 2 * np.pi
    level = np.where(h.ravel()[nodes] < 0, 0.0, np.maximum(flat[nodes], 0.0))
    q = flow[nodes].copy()
    src = np.zeros(len(nodes))
    np.maximum.at(src, down[:len(wet)], q[:len(wet)])
    q[len(wet):] = src[len(wet):]
    wide = 4.2 * np.sqrt(q)
    name = out / "atlas.bin"
    def i16(a):
        return np.clip(np.round(a), -32768, 32767).astype("<i2")
    scale = 4 if np.abs(h).max() < 8000 else 2
    hh = i16(h * scale)
    def rows(a):  # differences pack better
        d = a.copy()
        d[:, 1:] = a[:, 1:] - a[:, :-1]
        return d.tobytes()
    small = lambda a: np.clip(a[::2, ::2] * 255 + 0.5, 0, 255).astype(np.uint8)
    body = rows(hh) + small(ndi.uniform_filter(rain, 2, origin=-1)).tobytes() + \
        small(ndi.uniform_filter(rough / 2600, 2, origin=-1)).tobytes() + \
        small(ndi.uniform_filter(table, 2, origin=-1)).tobytes()
    if given:
        warmth, lakes = given
        lakes = np.where(np.isfinite(lakes), np.round(lakes * 4), -32768)[::2, ::2].astype("<i2")
        body += np.clip(np.round((ndi.uniform_filter(warmth, 2, origin=-1)[::2, ::2] + 60) * 2), 0, 255).astype(
            np.uint8).tobytes() + lakes.tobytes()
    riv = np.zeros(len(nodes), dtype=[("lat", "<f4"), ("lon", "<f4"), ("level", "<f4"), ("wide", "<f4"), ("down", "<i4")])
    riv["lat"], riv["lon"], riv["level"], riv["wide"], riv["down"] = lat, lon, level, wide, down
    body += b"".join(riv[k].tobytes() for k in riv.dtype.names)
    head = struct.pack("<4sIIIId", b"ATL2" if given else b"ATL1", W, H, scale, len(nodes), drawing["radius_km"] * 1000)
    name.write_bytes(head + zlib.compress(body, 9))
    print("rivers:", len(nodes), "points, widest %.0f m," % wide.max(), "file %.1f MB" % (name.stat().st_size / 1e6))
    np.savez_compressed(out / "check.npz", h=h[::2, ::2].astype(np.float32), rain=rain[::2, ::2].astype(np.float32),
                        table=table[::2, ::2], lat=lat, lon=lon, wide=wide, down=down)
    # A picture of the map.
    W2, H2 = W // 2, H // 2
    a = h[::2, ::2]
    col = np.zeros((H2, W2, 3))
    t = np.clip(a / 4500, 0, 1)[..., None]
    wetc = np.array([46, 92, 44.])
    dryc = np.array([150, 148, 84.])
    r = smooth(0.25, 0.6, rain[::2, ::2])[..., None]
    col = dryc * (1 - r) + wetc * r
    col = col * (1 - t) + np.array([170, 150, 125.]) * t
    s = np.clip(-a / 3600, 0, 1)[..., None] ** 0.5
    col = np.where((a < 0)[..., None], np.array([104, 168, 150.]) * (1 - s) + np.array([22, 74, 84.]) * s, col)
    gy, gx = np.gradient(np.maximum(a, 0))
    sh = np.clip(1 + (gx * 0.7 + gy * 0.7) / 420, 0.45, 1.5)[..., None]
    col *= np.where((a < 0)[..., None], 1, sh)
    im = Image.fromarray(np.clip(col, 0, 255).astype(np.uint8)).resize((W2, H2))
    from PIL import ImageDraw
    d = ImageDraw.Draw(im)
    for i in np.flatnonzero(down >= 0):
        if wide[i] < 130:
            continue
        j = down[i]
        x0, y0, x1, y1 = px[i] / 2, py[i] / 2, px[j] / 2, py[j] / 2
        if abs(x0 - x1) < 20:
            d.line([x0, y0, x1, y1], fill=(150, 190, 170), width=1 + int(wide[i] > 500) + int(wide[i] > 1300))
    im.save(out / "map.png")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Bake particle_masks.r8 from analytic density fields. Offline only, requires NumPy.

Run python tools/bake_particle_masks.py [--check]. R8 array, level-major from
64x64 to 1x1, then effect, then 12 poses in increasing age. Row zero faces
down on the billboard. The shader interpolates poses and handles lifetime fade.
"""

import argparse
import hashlib
from math import cos, sin, tau
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "engine/src/render/particle_masks.r8"
SIZE, FRAMES, SAMPLES = 64, 12, 3
N = SIZE * SAMPLES
grid = (np.arange(N) + 0.5) * (2 / N) - 1
X, Y = np.meshgrid(grid, grid)


def ease(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def bell(x):
    return np.exp(-x * x)


def spot(x, y, rx, ry):
    return bell(x / rx) * bell(y / ry)


def turn(theta):
    return X * cos(theta) + Y * sin(theta), Y * cos(theta) - X * sin(theta)


def glint(t):
    # Long north ray, a short lateral flare and drifting pin lights.
    x, y = turn(0.13 - 0.32 * t)
    pulse = sin(1.58 * tau * t - 0.45)
    a = 0.91 + 0.14 * pulse
    r = np.hypot(x, y)
    core = 0.4 * bell(r / (0.32 * a)) + 0.97 * bell(r / (0.16 * a))
    vertical = np.where(y > 0, 0.84, 0.66) * a
    horizontal = np.where(x < 0, 0.57, 0.71) * (0.94 - 0.13 * pulse)
    rays = bell(x / (0.028 + 0.108 * bell(y / 0.31))) * ease(1.1 - abs(y) / vertical)
    rays += bell(y / (0.026 + 0.105 * bell(x / 0.27))) * ease(1.1 - abs(x) / horizontal)
    pins = spot(x - 0.38 + 0.08*t, y - 0.24 - 0.18*t, 0.058, 0.064)
    pins += 0.72 * spot(x + 0.39 + 0.09*t, y + 0.26 - 0.1*t, 0.04, 0.046)
    return core + 1.35 * rays + (0.84 - 0.14 * pulse) * pins


def cinder(t):
    # Each lick is broad below the bend, pinched to a hot trailing thread.
    def tongue(x, y, width, sway, phase):
        u = np.clip(y, 0, 1)
        bend = sway * (0.22 + u) * np.sin(7 * u - phase)
        w = width * 3.2 * np.sqrt(u * (1 - u)**3)
        d = (x - bend) / (0.008 + w)
        return ease(1.75 - d*d) * ease((1 - y)*8) * ease(y*10)

    phase = 7.7*t
    body = tongue(X + 0.069, (Y + 0.66)/1.49, 0.31, 0.169, phase)
    fork = tongue(X - 0.21, (Y + 0.52)/1.11, 0.117, 0.091, phase + 1.3)
    lick = tongue(X + 0.094, (Y + 0.54)/0.99, 0.153, 0.105, phase - 1.2)
    heart = spot(X + 0.069 + 0.062*sin(phase), Y + 0.28, 0.16, 0.31)
    flame = 0.44*body + 0.43*fork + 0.29*lick + 0.39*heart
    for side, v in [(-1, t), (1, (t + 0.52) % 1), (-1, (t + 0.33) % 1)]:
        x = X - side * (0.47 + 0.085*sin(6*v))
        y = Y + 0.36 - 1.16*v
        flame += sin(v * tau/2)**2 * spot(x + side*0.23*y, y, 0.044, 0.086)
    return flame + 0.115 * spot(X, Y + 0.14, 0.45, 0.61)


def crystal(t):
    # Orthographic hexagonal prism, cut to unequal tips. Project the three
    # visible faces, interpolating their crown and pavilion edges separately.
    x, y = turn(0.27 - 0.47*t)
    value = np.zeros_like(x)
    for k in range(6):
        a = 0.2 + k*tau/6 + t*1.52
        b = a + tau/6
        if sin(b) <= sin(a):
            continue
        lo, hi = 0.38*sin(a), 0.38*sin(b)
        s = (x - lo) / (hi - lo)
        depth = cos(a) + (cos(b) - cos(a))*s
        crown = 0.39 - 0.18*depth
        base = -0.39 + 0.13*depth
        light = 0.39 + 0.42*max(0, cos(a + tau/12 + 0.62))**5
        facet = light + 0.09*s + 0.35*bell((s - 0.035)*18)
        value = np.where((s >= 0) & (s < 1) & (y <= crown) & (y >= base), facet, value)
        for tip, cap, bevel, shine in [(0.87, 0.39, -0.18, 0.26), (-0.83, -0.39, 0.13, -0.1)]:
            # At any height, the cut lies between two edges meeting at the tip.
            left = lo * (tip - y) / (tip - cap - bevel*cos(a))
            right = hi * (tip - y) / (tip - cap - bevel*cos(b))
            inside = ((y - tip)*tip <= 0) & (x >= left) & (x < right)
            inside &= (y > crown) if tip > 0 else (y < base)
            value = np.where(inside, light + shine, value)
    sweep = bell((y - 0.47*x - 0.71 + 1.42*t) / 0.084)
    return value * (1 + 0.52*sweep) + 0.11*spot(x, y, 0.43, 0.65)


def leaf(t):
    # The two faces roll through the wind at slightly different rates.
    x, y = turn(0.29*sin(5.2*t - 1))
    u = np.clip((y + 0.58)/1.45, 0, 1)
    mid = 0.22*y*y + 0.093*np.sin(4*u - 5*t)
    dx = x - mid
    roll = np.sin(6.7*t + 1.8*u)
    width = 0.47 * np.sin(np.pi*u)**0.78 * (1.14 - 0.43*u)
    width *= 0.83 + np.sign(dx)*0.16*roll
    blade = ease((width - abs(dx)) / 0.036)
    side = np.sign(dx) * roll
    rib = bell((dx / 0.032)) * ease((y + 0.86)*8) * ease((0.82 - y)*3)
    branch = (y - 0.66*abs(dx) - 0.52*dx*dx + 0.038*np.sign(dx)) / 0.225
    veins = bell((branch - np.round(branch)) / 0.086)
    return blade * (0.64 - 0.22*side + 0.18*veins) + rib*0.68


def wisp(t):
    # Differential rotation curls a bundle of thin smoke ribbons. Their
    # broader envelope should still carry the gesture in the smallest mips.
    r = np.hypot(X, Y)
    theta = 3.75*bell(r/(0.48 + 0.19*t)) - 0.69 - 0.8*t
    x = X*np.cos(theta) + Y*np.sin(theta)
    y = Y*np.cos(theta) - X*np.sin(theta)
    s = x + 0.089*np.sin(7*y - 5.2*t) - 0.12
    wave = 0.58 + 0.42*np.sin(4*y - 4.2*t)
    width = 0.09 + 0.10*wave
    field = 0.32*bell(s/(2.3*width)) + 0.48*bell(s/width)
    field += 0.37*bell((s - 0.148*wave)/0.042)
    field += 0.52*bell((s + 0.25 - 0.048*np.cos(8*y + 4*t))/0.072)
    field += 0.21*bell((s + 0.34 + 0.04*np.sin(11*y - 6*t))/0.026)
    return field * ease((0.94 - r)/0.63)


def bead(x, y, radius):
    x, y = x/radius, y/radius
    r = np.hypot(x, y)
    rim = 0.33*bell((r - 0.86)/0.105)
    reflected = spot(x + 0.38, y - 0.44, 0.28, 0.17)
    caustic = 0.42*spot(x - 0.18, y + 0.44, 0.55, 0.3)
    return ease((1 - r)/0.14)*(0.47 + rim + 0.81*reflected + caustic)


def droplet(t):
    # The neck stretches, pinches off, and leaves two smaller beads behind.
    stretch = 0.093*sin(6.7*t)
    x = X - 0.12*Y*np.sin(5.1*t + 1.8*Y)
    y = Y + 0.21 - 0.052*sin(6.7*t)
    body = bead(x, y*(1 - stretch), 0.45 - 0.4*stretch)
    w = 0.355*ease(1.07 - y) * (1 - ease(3.1*t - 0.3)*bell((y - 0.55)/0.22))
    neck = 0.59*ease((w - abs(x))/0.04)*ease((0.9 - y)*6)*ease(y*6)
    body = np.maximum(body, neck)
    body += bead(x + 0.53 + 0.07*t, Y - 0.08 - 0.47*t, 0.115)
    body += bead(x - 0.47 - 0.13*t, Y - 0.21 - 0.37*t, 0.085)
    return np.maximum(body, bead(x, Y - 0.195 - 0.57*t, 0.112))


def feather(t):
    # A bent shaft with combed vanes, parted into fans by the passing wave.
    x, y = turn(-0.41 + 0.22*t)
    u = np.clip((y + 0.58)/1.44, 0, 1)
    bend = 0.42*y*y + 0.063*np.sin(5*y - 4*t) - 0.09
    dx = x - bend
    span = abs(dx)
    shaft = ease((y + 0.91)*9) * ease((0.86 - y)*4) * bell(dx/(0.052 - 0.027*u))
    root = y - span*(0.78 + 0.16*np.sin(4*y - 3*t)) - 0.57*span*span
    vane = ease((root + 0.59)*4.5) * ease((0.8 - root)*3)
    width = np.where(dx < 0, 0.41, 0.29) * (1.23 - 0.5*u)
    vane *= ease((width - span - 0.34*np.maximum(y - 0.17, 0))/0.09)
    strands = 0.55 + 0.12*np.cos(69*root + 0.86*np.sign(dx))
    splits = 1 - 0.84*ease((span - 0.044)*5.7)*bell(np.sin(9.3*root + 0.54*np.sign(dx))*4.3)
    return shaft + vane*strands*splits + 0.19*spot(dx, y, 0.25, 0.6)


def glyph(t):
    # A broad nib lifts through a hook, a sweeping cross stroke and the
    # flourish below. Each stroke shifts as the high point of pressure passes.
    field = np.zeros_like(X)
    lift = 0.11*sin(t*4.86 - 0.43)

    def stroke(a, b, c, d, width, phase):
        for s in np.linspace(0, 1, 84):
            z = (1-s)**3*a + 3*s*(1-s)**2*b + 3*s*s*(1-s)*c + s**3*d
            x, y = z.real, z.imag
            weight = 0.35 + 0.76*sin(s*tau/2)**0.7
            surge = 0.5 + 0.5*cos(6*s + phase - t*6)
            r = width*weight*(0.81 + 0.37*surge)
            box = np.s_[np.searchsorted(grid, y-r):np.searchsorted(grid, y+r),
                        np.searchsorted(grid, x-r):np.searchsorted(grid, x+r)]
            dab = ease((r - np.hypot(X[box] - x, Y[box] - y))/0.027)
            np.maximum(field[box], dab*(0.69 + 0.31*surge), out=field[box])

    stroke(-0.34+0.58j, -0.17+1.02j, 0.53+0.35j, -0.14-0.8j, 0.092, 0)
    stroke(-0.68+0.02j, -0.22-0.23j, 0.28+0.44j, 0.72+(0.22+lift)*1j, 0.101, 2)
    stroke(-0.09-0.53j, 0.27-0.69j, 0.58-0.35j, 0.44+lift-0.18j, 0.069, 3)
    gem = abs(X + 0.43 - 0.075*t) + 0.71*abs(Y + 0.37 + lift)
    return field + ease((0.121 - gem)/0.032) + 0.11*spot(X, Y, 0.51, 0.52)


# Texture array contract with particles_gpu.rs. No file header or row padding.
BOOKS = (glint, cinder, crystal, leaf, wisp, droplet, feather, glyph)


def bake():
    border = ease((0.963 - np.maximum(abs(X), abs(Y)))/0.13)
    layers = []
    for field in BOOKS:
        for index in range(FRAMES):
            mask = border * np.clip(field(index/(FRAMES - 1)), 0, 1)
            pixels = mask.reshape(SIZE, SAMPLES, SIZE, SAMPLES).mean(axis=(1, 3))
            layers.append(np.rint(pixels * 255).astype(np.uint8))
    level = np.stack(layers)
    packed = bytearray(level.tobytes())
    while level.shape[-1] > 1:
        n = level.shape[-1] // 2
        taps = level.reshape(len(layers), n, 2, n, 2)
        level = ((taps.sum(axis=(2, 4), dtype=np.uint16) + 2) // 4).astype(np.uint8)
        packed.extend(level.tobytes())
    return bytes(packed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare without writing")
    args = parser.parse_args()
    data = bake()
    if args.check:
        if data != OUT.read_bytes():
            raise SystemExit(f"{OUT.name} is stale")
    else:
        OUT.write_bytes(data)
    print(OUT.name, len(data), "bytes", hashlib.sha256(data).hexdigest())

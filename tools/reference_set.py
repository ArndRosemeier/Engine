#!/usr/bin/env python3
"""Shoot a fixed set of examples and tell whether the pictures changed.

    python tools/reference_set.py --save refs-main         # on main, before a change
    python tools/reference_set.py --against refs-main      # on the branch, after it
    python tools/reference_set.py --against refs-main --only starter,glass

For changes that must not alter the picture at all (moving code, changing
who owns what): a refactor is right when every picture is the same, pixel
for pixel. Each example runs as a verify run (fixed time step, so the same
program gives the same frames) at 640x360, and two frames are kept: one
halfway and the last. An example in `NOISE` may differ by what is written
there and no more: its pictures are not the same from run to run, for the
reason given.

Pictures are only the same on the same machine and driver: save and compare
in one place (a software driver such as Mesa lavapipe is fine and steady).
`--save` twice into two folders and `--against` between them shows which
examples are steady there at all.

This is a slow suite (about half an hour on four cores without a GPU): it
runs only when asked for.

The exit code is 0 when every picture is the same, 1 otherwise.
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (example, frames): between them they draw every part the renderer has.
SET = [
    ("starter", 120),          # painted ground, long grass, a wood, a lake, clouds, shafts
    ("open_world", 240),       # streamed ground, grass, trees in batches, water
    ("characters", 120),       # skinned characters, outfits, foot IK
    ("particles", 120),        # particles and ribbons
    ("spell_fx", 240),         # volumes, liquids, lines, body looks, lamps of spells
    ("lamps", 120),            # lamps and their shadows
    ("glass", 60),             # see-through things
    ("portal_world", 240),     # doorways with a far side, spaces
    ("village", 240),          # a town: batches, rooms, decals, farmland
    ("crowds", 120),           # many people
    ("shadows", 240),          # cascades, contact shadows
    ("local_fog", 120),        # fog volumes
    ("water", 120),            # the water surface
    ("ui_skin", 120),          # the skinned UI
]

# example: (steps of 255, pixels, why two runs of one build differ that much).
ADDED_LIGHT = ("sprites that add their light are blended in the order the GPU's threads finish, "
               "and adding in another order rounds differently")
NOISE = {
    # Runs of one build of Engine 0.371 against its own pictures: 392 to 461 pixels.
    "particles": (1, 600, ADDED_LIGHT),
    "lamps": (1, 100, ADDED_LIGHT + " (its camp fire)"),
}


def commit() -> str:
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    return out.stdout.strip() + ("+changes" if dirty else "")


def shoot(name: str, frames: int, out: Path) -> tuple[bool, float]:
    """Run one example; its pictures land in `out`. (passed, seconds)."""
    start = time.time()
    run = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "verify.py"), name, "--frames", str(frames),
         "--shots", str(frames // 2), "--width", "640", "--height", "360", "--out", str(out)],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if run.returncode != 0:
        tail = "\n".join(run.stdout.splitlines()[-12:])
        print(f"  {name}: the verify run failed\n{tail}", file=sys.stderr)
    return run.returncode == 0, time.time() - start


def pictures(name: str, frames: int) -> list[tuple[str, str]]:
    """(file a verify run writes, name in the reference folder)."""
    return [(f"shot-{frames // 2}.png", f"{name}-mid.png"), ("screenshot.png", f"{name}-last.png")]


def difference(a: Path, b: Path, name: str) -> tuple[bool, str] | None:
    """None when the two pictures are the same, else (within the example's
    allowance, what differs)."""
    if a.read_bytes() == b.read_bytes():
        return None
    try:
        import numpy
        from PIL import Image
    except ImportError:
        return False, "differs (install pillow and numpy to see by how much)"
    x, y = (numpy.asarray(Image.open(p).convert("RGBA"), dtype=numpy.int16) for p in (a, b))
    if x.shape != y.shape:
        return False, f"size {x.shape[1]}x{x.shape[0]} against {y.shape[1]}x{y.shape[0]}"
    d = numpy.abs(x - y).max(axis=2)
    most, pixels = int(d.max()), int((d > 0).sum())
    if most == 0:
        return None  # the same pixels, written differently
    steps, area, _ = NOISE.get(name, (0, 0, ""))
    return most <= steps and pixels <= area, f"{pixels} pixels differ, by up to {most} of 255"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--save", metavar="DIR", help="shoot the set and keep the pictures here")
    mode.add_argument("--against", metavar="DIR", help="shoot the set and compare with the pictures here")
    ap.add_argument("--only", help="examples to run, e.g. starter,glass (default: all)")
    args = ap.parse_args()

    chosen = SET
    if args.only:
        wanted = args.only.split(",")
        unknown = [w for w in wanted if w not in dict(SET)]
        if unknown:
            sys.exit(f"reference_set: not in the set: {', '.join(unknown)}")
        chosen = [(n, f) for n, f in SET if n in wanted]

    refs = Path(args.save or args.against).resolve()
    if args.against and not refs.is_dir():
        sys.exit(f"reference_set: no folder {refs}")
    refs.mkdir(parents=True, exist_ok=True)
    work = ROOT / "target" / "reference_set"
    failed, changed = [], []
    for name, frames in chosen:
        out = work / name
        if out.exists():
            shutil.rmtree(out)
        passed, seconds = shoot(name, frames, out)
        if not passed:
            failed.append(name)
            print(f"{name}: FAILED ({seconds:.0f} s)", flush=True)
            continue
        notes, allowed = [], []
        for made, kept in pictures(name, frames):
            if args.save:
                shutil.copyfile(out / made, refs / kept)
            elif not (refs / kept).exists():
                notes.append(f"{kept}: no reference")
            elif (found := difference(out / made, refs / kept, name)) is not None:
                within, why = found
                (allowed if within else notes).append(f"{kept}: {why}")
                if not within:
                    shutil.copyfile(out / made, refs / kept.replace(".png", ".new.png"))
        if notes:
            changed.append(name)
        word = "saved" if args.save else ("CHANGED" if notes else "same")
        if allowed and not notes:
            steps, area, why = NOISE[name]
            word = f"same within its allowance of {steps} of 255 on {area} pixels: {why}"
        print(f"{name}: {word} ({seconds:.0f} s)" + "".join(f"\n  {n}" for n in notes + allowed), flush=True)

    if args.save:
        # A later `--save --only` adds to the set already there.
        note = refs / "set.json"
        examples = json.loads(note.read_text())["examples"] if note.exists() and args.only else {}
        made_at = commit()
        examples.update({n: {"frames": f, "commit": made_at} for n, f in chosen if n not in failed})
        note.write_text(json.dumps({"size": [640, 360], "examples": examples}, indent=2) + "\n")
    if failed:
        print(f"reference_set: {len(failed)} could not run: {', '.join(failed)}", file=sys.stderr)
    if changed:
        print(f"reference_set: {len(changed)} changed: {', '.join(changed)} "
              f"(the new pictures are beside the references as *.new.png)", file=sys.stderr)
    if not failed and not changed and args.against:
        print(f"reference_set: all {len(chosen)} the same as {refs}")
    return 1 if failed or changed else 0


if __name__ == "__main__":
    sys.exit(main())

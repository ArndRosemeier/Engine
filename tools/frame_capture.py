"""Summarize ENGINE_FRAME_CAPTURE CSV files, optionally by round trip."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


def trips(rows, home, radius, away):
    """Split at departures. Time spent back home belongs to the preceding lap."""
    start = lap = 0
    outside = reached = False
    label = "first visit"
    for i, row in enumerate(rows):
        distance = math.hypot(float(row["x"]) - home[0], float(row["z"]) - home[1])
        if not math.isfinite(distance):
            raise ValueError(f"invalid position on frame {row['frame']}")
        if distance > radius:
            if not outside:
                if i == 0:
                    raise ValueError("capture starts outside the home radius")
                yield label, rows[start:i]
                start, outside = i, True
            reached |= distance >= away
        elif outside:
            if reached:
                lap += 1
                label = f"lap {lap}"
            else:
                label = "short trip"
            outside = reached = False
    yield ("incomplete" if outside else label), rows[start:]


def summary(rows):
    samples = sorted(float(r["interval_ms"]) for r in rows)
    if not samples or not all(math.isfinite(v) and v >= 0 for v in samples):
        raise ValueError("missing or invalid frame intervals")

    def percentile(p):
        return samples[math.ceil(len(samples) * p / 100) - 1]

    worst = max(rows, key=lambda r: float(r["interval_ms"]))
    return (
        f"frames {rows[0]['frame']}..{rows[-1]['frame']}  n={len(rows)}  "
        f"p50/p95/p99/max ms {percentile(50):.2f}/{percentile(95):.2f}/"
        f"{percentile(99):.2f}/{samples[-1]:.2f}  >=25ms={sum(t >= 25 for t in samples)}"
        f"  worst frame={worst['frame']} sync={worst['sync_ms']}ms"
    )


def memory(rows, key):
    # A blank is between censuses. Zero driver usage means unavailable.
    values = [int(r[key]) for r in rows if r[key]]
    if not values or (key == "vram_mib" and not any(values)):
        return "n/a"
    last = values[-1] if key != "vram_mib" or values[-1] else "n/a"
    return f"{max(values)}/{last}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--home", nargs=2, type=float, metavar=("X", "Z"),
                        help="centre of the return area in metres (default first camera)")
    parser.add_argument("--radius", type=float, default=50, help="home radius in metres")
    parser.add_argument("--away", type=float, help="split laps at this minimum distance from home")
    args = parser.parse_args()
    if args.away is None and args.home is not None:
        parser.error("--home requires --away")
    if args.away is not None and not 0 < args.radius < args.away < math.inf:
        parser.error("require 0 < radius < away, both finite")
    try:
        with args.csv.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        print("all", summary(rows))
        if args.away is not None:
            home = args.home or (float(rows[0]["x"]), float(rows[0]["z"]))
            if not all(math.isfinite(v) for v in home):
                parser.error("home coordinates must be finite")
            groups = trips(rows, home, args.radius, args.away)
        else:
            groups = [("", rows)]
        for label, group in groups:
            if label:
                print(label, summary(group))
            parked = [int(r["parked"]) for r in group]
            print(f"  sampled peak/last MiB  geometry={memory(group, 'geometry_mib')}  "
                  f"buffers={memory(group, 'buffer_mib')}  driver={memory(group, 'vram_mib')}  "
                  f"parked peak/last={max(parked)}/{parked[-1]}")
    except (OSError, KeyError, TypeError, ValueError, csv.Error) as exc:
        parser.error(f"{args.csv}: {exc}")


if __name__ == "__main__":
    main()

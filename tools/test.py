#!/usr/bin/env python3
"""Run Engine's tests: the essential ones on every build, all of them on demand.

    python tools/test.py           essential tests only (part of tools/check.py)
    python tools/test.py --full    every test, including the slow ones (only when asked for)

Essential tests catch bugs that break games built on the engine. This script
measures each on its own, and its time has three stages (Arnd, 2027-01-01):
up to 10 ms is fine, up to 100 ms is flagged, and over 100 ms the test has to
leave: make it faster or make it a full test. That never fails the run, so
a slow test holds no version back; whoever sees the line moves the test next.
One whose line above `#[test]` reads `// Over budget: <reason>` may stay.
All essential tests together have the test budget of 2 minutes (the time
the tests run; building them does not count): the run fails past it.

Every other test is marked `#[ignore = "full"]` and runs only with --full,
which has no time budget, together with the doc examples (README, AGENTS.md
and the `///` comments, about 1.5 minutes to compile). A new test is full
unless it guards against a game-breaking bug and fits the budget.

The verify runs of the examples (`python tools/verify.py <example>`) are on
demand too; the ci workflow runs them, and --full, only when started by hand.
"""

from __future__ import annotations

import argparse
from itertools import chain
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUDGET_MS = 10.0
LIMIT_MS = 100.0
LEAVES = "has to leave the fast tests"  # merge.py and the server (Solvane's tools/builder) look for these words
# The test budget (every repo of the project): the tests of tools/check.py
# finish within 2 minutes. Never raise it to fit a test: make the test
# faster or make it a full test.
TOTAL_BUDGET_S = 120.0
LINE = re.compile(r"^test (\S+) \.\.\. (\w+)(?: <([0-9.]+)s>)?")


CRATES = ("engine", "procgen", "seams", "shelf")
PACKAGES = ["-p", "engine", "-p", "engine_procgen", "-p", "engine_seams", "-p", "engine_shelf"]


def test_binaries() -> list[str]:
    build = subprocess.run(
        ["cargo", "test", *PACKAGES, "--lib", "--no-run", "--message-format=json"],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        text=True,
    )
    if build.returncode != 0:
        print("test: build failed", file=sys.stderr)
        sys.exit(1)
    bins = []
    for line in build.stdout.splitlines():
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if msg.get("executable") and msg.get("profile", {}).get("test"):
            bins.append(msg["executable"])
    if len(bins) != len(CRATES):
        sys.exit(f"test: expected {len(CRATES)} library test executables, found {len(bins)}")
    return bins


def reason_over_budget(name: str) -> str | None:
    """The `// Over budget: ...` comment above the test's #[test], if any."""
    fn = name.rsplit("::", 1)[-1]
    pattern = re.compile(rf"^\s*fn {re.escape(fn)}\s*\(")
    sources = ((ROOT / crate / "src").rglob("*.rs") for crate in CRATES)
    for path in chain.from_iterable(sources):
        lines = path.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            if not pattern.match(line):
                continue
            j = i - 1
            while j >= 0 and lines[j].strip().startswith("#["):
                j -= 1
            if j >= 0 and lines[j].strip().lower().startswith("// over budget:"):
                return lines[j].strip()[len("// over budget:"):].strip()
    return None


def time_alone(exe: str, name: str, env: dict) -> float:
    """A test run on its own, three times; the fastest run counts (machines are noisy)."""
    best = float("inf")
    for _ in range(3):
        cmd = [exe, "-Z", "unstable-options", "--report-time", "--exact", name]
        run = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in run.stdout.splitlines():
            m = LINE.match(line)
            if m and m.group(3):
                best = min(best, float(m.group(3)) * 1000.0)
    return best


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="run every test, not only the essential ones")
    ap.add_argument("filter", nargs="?", help="only tests whose name contains this")
    args = ap.parse_args()

    env = dict(os.environ)
    # Lets the stable test runner time each test (--report-time).
    env["RUSTC_BOOTSTRAP"] = "1"
    results = []  # (name, outcome, ms, exe)
    binaries = test_binaries()
    runner_failed = False
    started = time.monotonic()
    for exe in binaries:
        cmd = [exe, "-Z", "unstable-options", "--report-time"]
        if args.full:
            cmd.append("--include-ignored")
        else:
            # One at a time, so each essential test is timed on its own.
            cmd.append("--test-threads=1")
        if args.filter:
            cmd.append(args.filter)
        run = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in run.stdout.splitlines():
            m = LINE.match(line)
            if m:
                results.append((m.group(1), m.group(2), float(m.group(3) or 0) * 1000.0, exe))
        if run.returncode != 0:
            # One crate can crash before producing a parseable FAILED line.
            runner_failed = True
            print(f"test: {exe} exited with {run.returncode}", file=sys.stderr)
            print(run.stdout)

    if not args.full:
        # A test over budget is timed again on its own before it counts as slow.
        results = [
            (n, o, time_alone(exe, n, env) if o == "ok" and ms > BUDGET_MS else ms, exe) for n, o, ms, exe in results
        ]
    wall = time.monotonic() - started
    if args.full and not args.filter:
        doc = subprocess.run(["cargo", "test", *PACKAGES, "--doc"], cwd=ROOT)
        if doc.returncode != 0:
            results.append(("doc examples", "FAILED", 0.0, ""))
    failed = [r for r in results if r[1] == "FAILED"]
    ran = [r for r in results if r[1] in ("ok", "FAILED")]
    skipped = sum(1 for r in results if r[1] == "ignored")
    over = []
    if not args.full:
        for name, _, ms, _ in ran:
            if ms > BUDGET_MS:
                reason = reason_over_budget(name)
                over.append((name, ms, reason))

    for name, _, ms, _ in sorted(ran, key=lambda r: -r[2])[:5]:
        print(f"  {ms:9.1f} ms  {name}")
    kind = "" if args.full else " essential"
    total = sum(r[2] for r in ran)
    print(f"test: {len(ran)}{kind} tests in {total:.0f} ms, {len(failed)} failed", end="")
    print(f", {skipped} full tests not run (python tools/test.py --full)" if skipped else "")
    over_total = not args.full and wall > TOTAL_BUDGET_S
    if over_total:
        print(
            f"test: the essential tests ran {wall:.0f} s, over the CI budget of {TOTAL_BUDGET_S:.0f} s. "
            'Make the slowest ones faster or mark them #[ignore = "full"].',
            file=sys.stderr,
        )
    elif not args.full:
        print(f"test: ran in {wall:.1f} s of the {TOTAL_BUDGET_S:.0f} s CI budget")
    for name, ms, reason in sorted(over, key=lambda o: o[1]):  # the worst last
        if reason:
            print(f"test: {name} took {ms:.1f} ms (over budget: {reason})")
        else:
            print(
                f"test: {LEAVES if ms > LIMIT_MS else 'flagged'}: {name} took {ms:.1f} ms, over the {BUDGET_MS:.0f} ms budget. Make it faster, "
                f'mark it #[ignore = "full"], or write `// Over budget: <reason>` above its #[test].',
                file=sys.stderr,
            )
    for name, _, _, _ in failed:
        print(f"test: FAILED {name}", file=sys.stderr)
    return 1 if runner_failed or failed or over_total or not ran else 0


if __name__ == "__main__":
    sys.exit(main())

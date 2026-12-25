#!/usr/bin/env python3
"""The check before every merge to main: what GitHub CI ran on every push until 2026-12-17.

Tests run where the work is done, not on GitHub (Arnd, 2026-12-17: GitHub is congested at
times, and we run the tests anyway). Exit 0 is green; merge only on green.

    python tools/check.py               # format, clippy (Linux and Windows), essential tests, version
    python tools/check.py --no-windows  # skip the Windows clippy
    python tools/check.py --no-web      # skip the clippy for a web page

Steps:
  - no file git doesn't know: a new module that was never added builds here and nowhere else
    (0.532 went to main without one)
  - `cargo fmt --all --check`
  - `cargo clippy --workspace --all-targets -- -D warnings`, for Linux and for Windows
    (`--target x86_64-pc-windows-gnu`; it links nothing, but meshopt's build script compiles
    C++ for the target: `rustup target add x86_64-pc-windows-gnu` and the MinGW compiler,
    `apt-get install g++-mingw-w64-x86-64-posix`; the msvc target would need the Windows SDK).
    On Windows itself the one native clippy covers Windows; Linux is then left to the others.
  - the same clippy for a web page (`-p engine --target wasm32-unknown-unknown`: `rustup target
    add wasm32-unknown-unknown`, clang and llvm-ar), so that `tools/web.py` keeps working, and
    `cargo check` of it with threads (tools/web.py names the compiler)
  - `python tools/test.py`: the essential tests, 10 ms each, 2 minutes in all
  - `python tools/bump_version.py --check origin/main` on a branch: exactly one version up

The full tests, the doc examples, the Windows tests and the verify runs are the slow suite:
only when Arnd starts or approves them (`python tools/test.py --full`, or "Run workflow" on
the ci workflow, which now runs only by hand).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import web

ROOT = Path(__file__).resolve().parent.parent
WINDOWS = "x86_64-pc-windows-gnu"
WEB = "wasm32-unknown-unknown"
THREADS = "check (web with threads)"
MINGW = "x86_64-w64-mingw32-g++"
CLIPPY = ["cargo", "clippy", "--workspace", "--all-targets"]


def run(name: str, cmd: list[str], more: dict[str, str]) -> bool:
    start = time.monotonic()
    print(f"check: {name} ...", flush=True)
    # No debug info: the build is a third faster, and nothing here reads it (as CI had it).
    env = dict(os.environ, CARGO_PROFILE_DEV_DEBUG=os.environ.get("CARGO_PROFILE_DEV_DEBUG", "0"), **more)
    ok = subprocess.run(cmd, cwd=ROOT, env=env).returncode == 0
    print(f"check: {name} {'ok' if ok else 'FAILED'} ({time.monotonic() - start:.0f} s)", flush=True)
    return ok


def has_target(target: str) -> bool:
    out = subprocess.run(["rustup", "target", "list", "--installed"], capture_output=True, text=True)
    return out.returncode == 0 and target in out.stdout.split()


def branch() -> str:
    out = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return out.stdout.strip()


def forgotten() -> list[str]:
    """Files that lie in the checkout but were never added to git (.gitignore counts)."""
    out = subprocess.run(["git", "ls-files", "--others", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True, check=True)
    return out.stdout.splitlines()


def main() -> int:
    args = sys.argv[1:]
    if new := forgotten():
        print("check: FAILED, git doesn't know these files (add, ignore or remove them): " + ", ".join(new), file=sys.stderr)
        return 1
    native = "Windows" if sys.platform == "win32" else "Linux"
    steps: list[tuple[str, list[str]]] = [
        ("format", ["cargo", "fmt", "--all", "--check"]),
        (f"clippy ({native})", CLIPPY + ["--", "-D", "warnings"]),
    ]
    if native == "Linux" and subprocess.run(["pkg-config", "--exists", "alsa"]).returncode != 0:
        print("check: Linux builds need the audio library: sudo apt-get install -y libasound2-dev libudev-dev", file=sys.stderr)
        return 1
    if native != "Windows" and "--no-windows" not in args:
        missing = []
        if not has_target(WINDOWS):
            missing.append(f"rustup target add {WINDOWS}")
        if shutil.which(MINGW) is None:
            missing.append("sudo apt-get install -y g++-mingw-w64-x86-64-posix")
        if missing:
            print("check: the Windows clippy needs: " + " && ".join(missing) + " (or pass --no-windows)", file=sys.stderr)
            return 1
        steps.append(("clippy (Windows)", CLIPPY + ["--target", WINDOWS, "--", "-D", "warnings"]))
    if "--no-web" not in args:
        missing = [] if has_target(WEB) else [f"rustup target add {WEB}"]
        if not web.has_nightly():
            missing.append(web.GET_NIGHTLY)
        if shutil.which("clang") is None:
            missing.append("sudo apt-get install -y clang llvm")
        if missing:
            print("check: the web clippy needs: " + " && ".join(missing) + " (or pass --no-web)", file=sys.stderr)
            return 1
        steps.append(("clippy (web)", ["cargo", "clippy", "-p", "engine", "--target", WEB, "--", "-D", "warnings"]))
        steps.append((THREADS, ["cargo", "check", "-p", "engine", "--target", WEB, web.BUILD_STD]))
    steps.append(("essential tests", [sys.executable, "tools/test.py"]))
    if branch() not in ("main", "HEAD"):
        subprocess.run(["git", "fetch", "-q", "origin", "main:refs/remotes/origin/main"], cwd=ROOT)
        steps.append(("version one up from main", [sys.executable, "tools/bump_version.py", "--check", "origin/main"]))
    for name, cmd in steps:
        if not run(name, cmd, web.with_threads(dict(os.environ)) if name == THREADS else {}):
            print(f"check: FAILED at {name}", file=sys.stderr)
            return 1
    print("check: green")
    return 0


if __name__ == "__main__":
    sys.exit(main())

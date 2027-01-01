#!/usr/bin/env python3
"""The check of main, after a merge (Arnd, 2026-12-29: merge first, check afterwards).

Tests run where the work is done, not on GitHub (Arnd, 2026-12-17). `python tools/merge.py check`
runs this on the newest main and marks it when it is green. It runs on a branch just as well.

    python tools/check.py               # format, clippy, essential tests, version; Windows and the
                                        # web only when platform code was touched
    python tools/check.py --compiles    # what a merge waits for: format, version, clippy (it
                                        # compiles everything, tests and examples too)
    python tools/check.py --all         # Windows and the web whatever was touched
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
    add wasm32-unknown-unknown` and clang), so that `tools/web.py` keeps working, and `cargo check`
    of it with threads (tools/web.py names the compiler, which brings llvm-ar along)
  - `python tools/test.py`: the essential tests, 2 minutes in all (one over 100 ms is named and has to leave)
  - `python tools/bump_version.py`: Cargo names the version of the changelog

Clippy for Windows and the web takes minutes and nearly always says what Linux says, so it runs
only when platform code was touched (Arnd, 2026-12-26): `platform_reason` decides it from the files
and lines that differ from main, or on main itself from the last version that passed, and prints
what it found.

The full tests, the doc examples, the Windows tests and the verify runs are the slow suite:
only when Arnd starts or approves them (`python tools/test.py --full`, or "Run workflow" on
the ci workflow, which now runs only by hand).
"""

from __future__ import annotations

import os
import re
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
# A source file with code of its own for one platform: any change in it counts.
PLATFORM_FILE = re.compile(r"cfg!?\([^\n]*(windows|unix|target_|panic)|wasm_bindgen|web_sys|windows_sys")
# New code that a platform may take differently: threads, clocks, files, what may cross threads.
PLATFORM_LINE = re.compile(
    r"std::(thread|time|fs|net|process|os)\b|(?<!world\.)\b(spawn|Instant|SystemTime|Send|Sync|extern)\b"
)
VERSION_LINE = re.compile(r'^version = "[0-9.]+"')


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


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def platform_reason() -> str | None:
    """Why this version needs the Windows and web steps, or None when nothing in it can tell."""
    known = "passed" if branch() in ("main", "HEAD") else "main"
    if not git("ls-remote", "origin", f"refs/heads/{known}"):
        return f"no {known} to compare with"
    git("fetch", "-q", "origin", f"+refs/heads/{known}:refs/remotes/origin/{known}")
    base = git("merge-base", f"origin/{known}", "HEAD").strip()
    for name in git("diff", "--name-only", base).splitlines():
        added = [l[1:] for l in git("diff", "-U0", base, "--", name).splitlines() if l[:1] == "+" and l[:3] != "+++"]
        if name.startswith("third_party/") or name.endswith("build.rs") or name in ("tools/check.py", "tools/web.py"):
            return name
        if name.endswith((".toml", ".lock")) and any(not VERSION_LINE.match(l) for l in added):
            return f"{name} (more than a version)"
        if not name.endswith(".rs"):
            continue
        path = ROOT / name
        if not path.exists() or PLATFORM_FILE.search(path.read_text(encoding="utf-8")):
            return f"{name} (has code for one platform, or is gone)"
        if line := next((l for l in added if PLATFORM_LINE.search(l)), None):
            return f"{name}: {line.strip()}"
    return None


def main() -> int:
    args = sys.argv[1:]
    if new := forgotten():
        print("check: FAILED, git doesn't know these files (add, ignore or remove them): " + ", ".join(new), file=sys.stderr)
        return 1
    native = "Windows" if sys.platform == "win32" else "Linux"
    steps: list[tuple[str, list[str]]] = [
        ("format", ["cargo", "fmt", "--all", "--check"]),
        ("version", [sys.executable, "-B", "tools/bump_version.py"]),
        (f"clippy ({native})", CLIPPY + ["--", "-D", "warnings"]),
    ]
    if native == "Linux" and subprocess.run(["pkg-config", "--exists", "alsa"]).returncode != 0:
        print("check: Linux builds need the audio library: sudo apt-get install -y libasound2-dev libudev-dev", file=sys.stderr)
        return 1
    if "--compiles" in args:
        ok = all(run(name, cmd, {}) for name, cmd in steps)
        print("check: it compiles" if ok else "check: FAILED")
        return 0 if ok else 1
    reason = "--all" if "--all" in args else platform_reason()
    if reason is None:
        print("check: no platform code touched, Windows and the web are left out (--all runs them)", flush=True)
        args += ["--no-windows", "--no-web"]
    else:
        print(f"check: Windows and the web too, because of {reason}", flush=True)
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
            missing.append("sudo apt-get install -y clang")
        packer = web.archiver()
        if not packer and web.has_nightly():
            missing.append("sudo apt-get install -y llvm")
        if missing:
            print("check: the web clippy needs: " + " && ".join(missing) + " (or pass --no-web)", file=sys.stderr)
            return 1
        steps.append(("clippy (web)", ["cargo", "clippy", "-p", "engine", "--target", WEB, "--", "-D", "warnings"]))
        steps.append((THREADS, ["cargo", "check", "-p", "engine", "--target", WEB, web.BUILD_STD]))
    steps.append(("essential tests", [sys.executable, "tools/test.py"]))
    for name, cmd in steps:
        told = {"AR_wasm32_unknown_unknown": packer} if WEB in cmd else {}
        if not run(name, cmd, told | (web.with_threads(dict(os.environ)) if name == THREADS else {})):
            print(f"check: FAILED at {name}", file=sys.stderr)
            return 1
    print("check: green")
    return 0


if __name__ == "__main__":
    sys.exit(main())

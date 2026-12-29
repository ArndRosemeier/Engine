#!/usr/bin/env python3
"""Where Engine's version stands: the newest release in CHANGELOG.md, for the runtime and for Cargo.

    python tools/bump_version.py    # fails when Cargo's two entries say something else

`tools/merge.py` gives the version at the merge (one entry, 0.001 up) and calls `release`, which
writes the changelog and both Cargo entries. A branch writes its entry under `## next`.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADING = re.compile(r"^## (\d+)\.(\d{3})\b.*$", re.M)


def newest(text: str) -> int:
    """The newest version as a build count: 0.630 is 630."""
    found = HEADING.search(text)
    if not found:
        sys.exit("CHANGELOG.md has no version entry")
    return int(found[1]) * 1000 + int(found[2])


def release(text: str, *, check_only: bool = False) -> None:
    """Derive both Cargo entries from the final changelog before writing any file."""
    major, minor = divmod(newest(text), 1000)
    version = f"{major}.{minor}.0"  # Cargo forbids padded numbers like 0.009.0.
    changes = {}
    for name, header in (("engine/Cargo.toml", "[package]"), ("Cargo.lock", "[[package]]")):
        path = ROOT / name
        original = path.read_bytes()
        # Match the local engine package only. Keep other packages, comments
        # and line endings byte-for-byte, even after Cargo regenerates the lock.
        pattern = re.compile(
            rb"^(" + re.escape(header.encode()) + rb'\r?\nname = "engine"\r?\nversion = ")[^"\r\n]+"',
            re.M,
        )
        updated, count = pattern.subn(
            lambda m: m[1] + f'{version}"'.encode(), original
        )
        if count != 1:
            sys.exit(f"{name} must have exactly one engine package with an explicit version")
        if updated != original:
            if check_only:
                sys.exit(f"{name} must report engine {version}. tools/merge.py writes it; on a branch take main's")
            changes[path] = updated
    if not check_only:
        for path, contents in changes.items():
            path.write_bytes(contents)
        (ROOT / "CHANGELOG.md").write_bytes(text.encode("utf-8"))


if __name__ == "__main__":
    release((ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), check_only=True)
    print("OK: CHANGELOG.md and Cargo name the same version")

#!/usr/bin/env python3
"""Build a program on the engine for a browser page: the same source as the native program.

    python tools/web.py starter                       # an example of this repository
    python tools/web.py --manifest ../MyGame/Cargo.toml my_game
    python tools/web.py starter --serve               # and serve it on http://localhost:8080
    python tools/web.py my_game --files assets        # folders and files the program reads

The page lands in `target/web/<program>/` (`--out` for another folder): copy that folder to any
web server. Players need a browser with WebGPU. `--files` names what the program reads while it
runs, relative to where the native program is started; the page fetches it all before the first
frame. A native build is not touched by any of this.

Needs, and says so when they are missing: the Rust target (`rustup target add
wasm32-unknown-unknown`), `wasm-bindgen` of the version in Cargo.lock, clang and llvm-ar.
"""

from __future__ import annotations

import argparse
import functools
import gzip
import html
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = "wasm32-unknown-unknown"

PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
html, body {{ margin: 0; height: 100%; overflow: hidden; background: #111820; color: #dde4ea; font: 16px system-ui, sans-serif; }}
/* (The engine gives the canvas a window's size; a page's canvas fills the page.) */
#engine {{ display: block; width: 100vw !important; height: 100vh !important; outline: none; touch-action: none; }}
#engine-status {{ position: fixed; inset: auto 0 45%; padding: 0 1em; text-align: center; white-space: pre-wrap; pointer-events: none; }}
</style>
<canvas id="engine" tabindex="0"></canvas>
<div id="engine-status">Loading ...</div>
<script type="module">
const say = text => {{ const e = document.getElementById('engine-status'); e.textContent = text; e.hidden = false; }};
if (!navigator.gpu) say('This program needs a browser with WebGPU, for example a current Chrome or Edge.');
else import('./{name}.js').then(m => m.default()).catch(e => {{
  // (winit ends the program's start with an exception of its own.)
  if (!String(e).includes('control flow')) {{ console.error(e); say('This program could not start: ' + e); }}
}});
</script>
</html>
"""


def fail(text: str) -> None:
    sys.exit(f"web: {text}")


def bindgen_version(manifest: Path) -> str:
    """The wasm-bindgen the program is built with; its tool must be the same version."""
    out = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--filter-platform", TARGET, "--manifest-path", str(manifest)],
        capture_output=True, text=True,
    )
    if out.returncode != 0:
        fail(out.stderr.strip())
    for package in json.loads(out.stdout)["packages"]:
        if package["name"] == "wasm-bindgen":
            return package["version"]
    fail("this program does not use the engine (no wasm-bindgen among its crates)")
    return ""


def check_tools(version: str) -> dict[str, str]:
    """The environment to build in. Stops with what to install when something is missing."""
    missing = []
    targets = subprocess.run(["rustup", "target", "list", "--installed"], capture_output=True, text=True)
    if targets.returncode == 0 and TARGET not in targets.stdout.split():
        missing.append(f"rustup target add {TARGET}")
    have = shutil.which("wasm-bindgen") and subprocess.run(["wasm-bindgen", "--version"], capture_output=True, text=True).stdout.split()
    if not have or have[-1] != version:
        missing.append(f"cargo install wasm-bindgen-cli --version {version} --locked")
    env = dict(os.environ)
    if shutil.which(env.get("CXX_wasm32_unknown_unknown", "clang")) is None:
        missing.append("clang (Linux: sudo apt-get install -y clang llvm; Windows: winget install LLVM.LLVM, then its bin folder on PATH)")
    archiver = env.get("AR_wasm32_unknown_unknown") or shutil.which("llvm-ar")
    if not archiver:
        # Debian and Ubuntu may have only the versioned name.
        numbered = [p for d in env.get("PATH", "").split(os.pathsep) for p in Path(d).glob("llvm-ar-[0-9]*")]
        archiver = str(numbered[0]) if numbered else ""
    if archiver:
        env["AR_wasm32_unknown_unknown"] = archiver
    else:
        missing.append("llvm-ar (part of LLVM, see clang)")
    if missing:
        fail("a web build needs:\n  " + "\n  ".join(missing))
    return env


def build(args: argparse.Namespace) -> Path:
    manifest = Path(args.manifest).resolve()
    name = args.program
    env = check_tools(bindgen_version(manifest))
    profile = "debug" if args.debug else "release"
    command = ["cargo", "build", "--manifest-path", str(manifest), "--target", TARGET, "-p", name]
    subprocess.run(command + ([] if args.debug else ["--release"]), check=True, env=env)
    meta = subprocess.run(["cargo", "metadata", "--format-version", "1", "--no-deps", "--manifest-path", str(manifest)], capture_output=True, text=True, check=True)
    target = Path(json.loads(meta.stdout)["target_directory"])
    wasm = target / TARGET / profile / f"{name}.wasm"
    out = Path(args.out).resolve() if args.out else target / "web" / name
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["wasm-bindgen", "--target", "web", "--no-typescript", "--out-dir", str(out), "--out-name", name, str(wasm)], check=True)
    files = pack(args.files, manifest.parent, out)
    (out / "files.json").write_text(json.dumps({"files": files}), encoding="utf-8")
    title = args.title or re.sub(r"[_-]+", " ", name).capitalize()
    (out / "index.html").write_text(PAGE.format(title=html.escape(title), name=name), encoding="utf-8")
    binary = (out / f"{name}_bg.wasm").read_bytes()
    packed = len(gzip.compress(binary, 6)) / 1e6
    print(f"web: {out} ({len(binary) / 1e6:.1f} MB program, {packed:.1f} MB compressed, {len(files)} files)")
    return out


def pack(names: list[str], base: Path, out: Path) -> list[str]:
    """Copies what the program reads next to the page and lists it."""
    listed = []
    for name in names:
        source = (base / name).resolve()
        if not source.is_relative_to(base):
            fail(f"--files {name}: only what lies under {base} keeps its path on a page")
        if not source.exists():
            fail(f"--files {name}: there is no {source}")
        for file in sorted(source.rglob("*")) if source.is_dir() else [source]:
            if file.is_file():
                path = file.relative_to(base).as_posix()
                (out / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, out / path)
                listed.append(path)
    return listed


def serve(folder: Path, port: int) -> None:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(folder))
    handler.func.extensions_map[".wasm"] = "application/wasm"  # type: ignore[attr-defined]
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        print(f"web: http://localhost:{port}/ (switches go in the address: ?ENGINE_QUALITY=low). Ctrl+C ends it.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("program", help="the crate to build (it has a main.rs)")
    parser.add_argument("--manifest", default=str(ROOT / "Cargo.toml"), help="the Cargo.toml of its workspace (default: this repository)")
    parser.add_argument("--files", nargs="*", default=[], metavar="PATH", help="folders and files the program reads")
    parser.add_argument("--out", help="folder for the page")
    parser.add_argument("--title", help="the page's title")
    parser.add_argument("--debug", action="store_true", help="a quick build that runs slowly")
    parser.add_argument("--serve", action="store_true", help="serve the page afterwards")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    folder = build(args)
    if args.serve:
        serve(folder, args.port)


if __name__ == "__main__":
    main()

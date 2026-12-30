#!/usr/bin/env python3
"""Build a program on the engine for a browser page: the same source as the native program.

    python tools/web.py starter                       # an example of this repository
    python tools/web.py my_game --manifest-path ../MyGame/Cargo.toml
    python tools/web.py starter --serve               # and serve it on http://localhost:8080
    python tools/web.py my_game --files assets        # folders and files the program reads

The page lands in `target/web/<program>/` (`--out` for another folder): copy that folder to any
web server. Players need a browser with WebGPU. `--files` names what the program reads while it
runs, relative to its package's folder (`--root` for another); the page fetches it all before the first
frame. A native build is not touched by any of this.

The program has threads, as natively. They share its memory, and for that a browser asks the web
server for two headers; where they are missing the page adds them itself (it loads twice, once).
It needs https, or localhost. `--one-thread` builds a page without threads: slower, but with the
stable compiler and for any web server.

Needs, and says so when they are missing: the compiler (NIGHTLY below, for threads alone; with
`--one-thread` the target wasm32-unknown-unknown), `wasm-bindgen` of the version in Cargo.lock,
clang and llvm-ar.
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

PAGE = ROOT / "tools" / "web_page.html"
# What a page with threads has beside it.
BESIDE = {"engine_threads.js": ROOT / "tools" / "web_threads.js", "engine_headers.js": ROOT / "tools" / "web_headers.js",
          "engine_sound.js": ROOT / "tools" / "web_sound.js"}

# Threads on a page need the standard library built for them, which only a nightly compiler does.
# One fixed night, so a build today is the build of tomorrow. Native builds never use it.
NIGHTLY = "nightly-2026-12-24"
GET_NIGHTLY = f"rustup toolchain install {NIGHTLY} --profile minimal --component rust-src --component llvm-tools"
BUILD_STD = "-Zbuild-std=std,panic_abort"
# Shared memory that may grow to all a page can have (4 GB), and what wasm-bindgen starts threads with.
RUSTFLAGS = " ".join(
    ["-Ctarget-feature=+atomics,+bulk-memory,+mutable-globals"]
    + [f"-Clink-arg=--{a}" for a in ("shared-memory", "import-memory", "max-memory=4294967296")]
    + [f"-Clink-arg=--export={s}" for s in ("__wasm_init_tls", "__tls_size", "__tls_align", "__tls_base")]
)
HEADERS = {"Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp"}


def fail(text: str) -> None:
    sys.exit(f"web: {text}")


def metadata(manifest: Path) -> dict:
    out = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--filter-platform", TARGET, "--manifest-path", str(manifest)],
        capture_output=True, text=True,
    )
    if out.returncode != 0:
        fail(out.stderr.strip())
    return json.loads(out.stdout)


def package(meta: dict, name: str, why: str) -> dict:
    found = [p for p in meta["packages"] if p["name"] == name]
    if not found:
        fail(why)
    return found[0]


def with_threads(env: dict[str, str]) -> dict[str, str]:
    """What cargo has to be told for a page with threads (with BUILD_STD on its command line)."""
    told = {"RUSTUP_TOOLCHAIN": NIGHTLY, "CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS": RUSTFLAGS}
    for flags in ("CFLAGS_wasm32_unknown_unknown", "CXXFLAGS_wasm32_unknown_unknown"):
        told[flags] = f"{env.get(flags, '')} -matomics -mbulk-memory".strip()
    return told


def has_nightly() -> bool:
    parts = subprocess.run(["rustup", "component", "list", "--installed", "--toolchain", NIGHTLY], capture_output=True, text=True)
    return "rust-src" in parts.stdout and "llvm-tools" in parts.stdout


def archiver() -> str:
    """LLVM's own `ar`, which the C++ parts of a page are packed with: the machine's, or the one that
    comes with NIGHTLY. Empty when there is neither."""
    if found := os.environ.get("AR_wasm32_unknown_unknown") or shutil.which("llvm-ar"):
        return found
    # Debian and Ubuntu may have only the versioned name.
    numbered = [p for d in os.environ.get("PATH", "").split(os.pathsep) for p in Path(d).glob("llvm-ar-[0-9]*")]
    root = subprocess.run(["rustc", f"+{NIGHTLY}", "--print", "sysroot"], capture_output=True, text=True).stdout.strip()
    numbered += Path(root).glob("lib/rustlib/*/bin/llvm-ar*") if root else []
    return str(numbered[0]) if numbered else ""


def check_tools(version: str, threads: bool) -> dict[str, str]:
    """The environment to build in. Stops with what to install when something is missing."""
    missing = []
    if threads:
        if not has_nightly():
            missing.append(GET_NIGHTLY)
    else:
        targets = subprocess.run(["rustup", "target", "list", "--installed"], capture_output=True, text=True)
        if targets.returncode == 0 and TARGET not in targets.stdout.split():
            missing.append(f"rustup target add {TARGET}")
    have = shutil.which("wasm-bindgen") and subprocess.run(["wasm-bindgen", "--version"], capture_output=True, text=True).stdout.split()
    if not have or have[-1] != version:
        missing.append(f"cargo install wasm-bindgen-cli --version {version} --locked")
    env = dict(os.environ)
    if shutil.which(env.get("CXX_wasm32_unknown_unknown", "clang")) is None:
        missing.append("clang (Linux: sudo apt-get install -y clang llvm; Windows: winget install LLVM.LLVM, then its bin folder on PATH)")
    if packer := archiver():
        env["AR_wasm32_unknown_unknown"] = packer
    else:
        missing.append("llvm-ar (part of LLVM, see clang)")
    if threads:
        env |= with_threads(env)
    if missing:
        fail("a web build needs:\n  " + "\n  ".join(missing))
    return env


def build(args: argparse.Namespace) -> Path:
    manifest = Path(args.manifest_path).resolve()
    name = args.program
    threads = not args.one_thread
    meta = metadata(manifest)
    home = Path(package(meta, name, f"there is no package {name} in {manifest}")["manifest_path"]).parent
    # The wasm-bindgen the program is built with; its tool must be the same version.
    env = check_tools(package(meta, "wasm-bindgen", f"{name} does not use the engine")["version"], threads)
    if (package(meta, "wgpu", f"{name} does not use the engine")["source"] or "").startswith("registry"):
        fail(
            "the published wgpu does not run the engine's shaders in a browser. Add to the workspace's Cargo.toml:\n"
            "  [patch.crates-io]\n"
            '  wgpu = { git = "https://github.com/ArndRosemeier/Engine" }'
        )
    profile = "debug" if args.debug else "release"
    command = ["cargo", "build", "--manifest-path", str(manifest), "--target", TARGET, "-p", name]
    if threads:
        command += [BUILD_STD]
    if subprocess.run(command + ([] if args.debug else ["--release"]), env=env).returncode:
        fail(f"{name} did not build (see above)")
    target = Path(meta["target_directory"])
    wasm = target / TARGET / profile / f"{name}.wasm"
    out = Path(args.out).resolve() if args.out else target / "web" / name
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["wasm-bindgen", "--target", "web", "--no-typescript", "--out-dir", str(out), "--out-name", name, str(wasm)], check=True)
    files = pack(args.files, Path(args.root).resolve() if args.root else home, out)
    (out / "files.json").write_text(json.dumps({"files": files}), encoding="utf-8")
    title = args.title or re.sub(r"[_-]+", " ", name).capitalize()
    page = PAGE.read_text(encoding="utf-8").replace("{title}", html.escape(title)).replace("{name}", name).replace("{threads}", json.dumps(threads))
    (out / "index.html").write_text(page, encoding="utf-8")
    for beside, source in BESIDE.items():
        if threads:
            shutil.copyfile(source, out / beside)
        else:
            (out / beside).unlink(missing_ok=True)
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
    class Handler(http.server.SimpleHTTPRequestHandler):
        extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".wasm": "application/wasm"}

        def end_headers(self) -> None:
            for name, value in HEADERS.items():
                self.send_header(name, value)
            super().end_headers()

    handler = functools.partial(Handler, directory=str(folder))
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        print(f"web: http://localhost:{port}/ (switches go in the address: ?ENGINE_QUALITY=low). Ctrl+C ends it.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("program", help="the crate to build (it has a main.rs)")
    parser.add_argument("--manifest-path", default=str(ROOT / "Cargo.toml"), help="the Cargo.toml of its workspace (default: this repository)")
    parser.add_argument("--files", nargs="*", default=[], metavar="PATH", help="folders and files the program reads")
    parser.add_argument("--root", help="the folder the native program is started in, where the paths of --files begin (default: the package's own)")
    parser.add_argument("--out", help="folder for the page")
    parser.add_argument("--title", help="the page's title")
    parser.add_argument("--one-thread", action="store_true", help="a page without threads (see above)")
    parser.add_argument("--debug", action="store_true", help="a quick build that runs slowly")
    parser.add_argument("--serve", action="store_true", help="serve the page afterwards")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    folder = build(args)
    if args.serve:
        serve(folder, args.port)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build an example (or any binary package) and run it as a verify run.

    python tools/verify.py starter
    python tools/verify.py physics --frames 300 --shots 60,120
    python tools/verify.py starter --reference refs/starter.png
    python tools/verify.py starter --save-reference refs/starter.png
    python ../Engine/tools/verify.py mygame --manifest-path Cargo.toml

A game in its own repository (with the engine as a dependency) is checked the
same way: --manifest-path names its Cargo.toml. The program runs from its
package's folder, headless-friendly, for a fixed number of frames on a fixed
time step, then writes into <target dir>/verify/<package>/ (the target dir
cargo uses, CARGO_TARGET_DIR included):

    screenshot.png   the last frame
    shot-<N>.png     extra frames asked for with --shots
    report.json      passed/failed, problems, the game's world.check() results
                     and world.report() values, entity/body/lamp counts, camera

The exit code is 0 when the run passed, 1 when it failed. On Linux without a
display it runs under xvfb-run when that is installed. See engine/src/verify.rs.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def locate(manifest: Path, package: str):
    """(target dir, package folder, binary name) as cargo sees them."""
    meta = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--no-deps", "--manifest-path", str(manifest)],
        capture_output=True, text=True)
    if meta.returncode != 0:
        sys.exit(f"verify: cargo metadata failed for {manifest}:\n{meta.stderr}")
    data = json.loads(meta.stdout)
    for pkg in data["packages"]:
        if pkg["name"] == package:
            bins = [t["name"] for t in pkg["targets"] if "bin" in t["kind"]]
            if not bins:
                sys.exit(f"verify: package {package} has no binary to run")
            name = package if package in bins else bins[0]
            return Path(data["target_directory"]), Path(pkg["manifest_path"]).parent, name
    names = ", ".join(sorted(p["name"] for p in data["packages"]))
    sys.exit(f"verify: no package {package} in {manifest} (there are: {names})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package", help="cargo package to run, e.g. starter")
    ap.add_argument("--frames", type=int, default=120, help="frames to run (default 120)")
    ap.add_argument("--shots", help="extra screenshot frames, e.g. 30,60")
    ap.add_argument("--reference", help="compare the last frame with this PNG")
    ap.add_argument("--tolerance", type=float, help="share of pixels that may differ (default 0.002)")
    ap.add_argument("--save-reference", help="after a passing run, copy the screenshot here")
    ap.add_argument("--out", help="output folder (default <target dir>/verify/<package>)")
    ap.add_argument("--manifest-path", help="Cargo.toml of the game's workspace (default: this engine's)")
    ap.add_argument("--debug", action="store_true", help="debug build instead of release")
    ap.add_argument("--width", type=int, help="window width (default: ENGINE_WIDTH, else 1280)")
    ap.add_argument("--height", type=int, help="window height (default: ENGINE_HEIGHT, else 720)")
    args = ap.parse_args()

    manifest = Path(args.manifest_path).resolve() if args.manifest_path else ROOT / "Cargo.toml"
    target, package_dir, bin_name = locate(manifest, args.package)
    profile = [] if args.debug else ["--release"]
    build = subprocess.run(
        ["cargo", "build", "--manifest-path", str(manifest), "-p", args.package, "--bin", bin_name, *profile],
        cwd=manifest.parent)
    if build.returncode != 0:
        print("verify: build failed", file=sys.stderr)
        return 1

    exe = target / ("debug" if args.debug else "release") / bin_name
    if os.name == "nt":
        exe = exe.with_suffix(".exe")
    out = Path(args.out).resolve() if args.out else target / "verify" / args.package
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "report.json"
    if report_path.exists():
        report_path.unlink()

    env = dict(os.environ)
    env["ENGINE_VERIFY"] = str(out)
    env["ENGINE_VERIFY_FRAMES"] = str(args.frames)
    # --width/--height win, then ENGINE_WIDTH/ENGINE_HEIGHT, then 1280x720.
    width = args.width if args.width is not None else int(env.get("ENGINE_WIDTH") or 1280)
    height = args.height if args.height is not None else int(env.get("ENGINE_HEIGHT") or 720)
    env["ENGINE_WIDTH"] = str(width)
    env["ENGINE_HEIGHT"] = str(height)
    print(f"verify: window {width}x{height}", file=sys.stderr)
    if args.shots:
        env["ENGINE_VERIFY_SHOTS"] = args.shots
    if args.reference:
        env["ENGINE_VERIFY_REFERENCE"] = str(Path(args.reference).resolve())
    if args.tolerance is not None:
        env["ENGINE_VERIFY_TOLERANCE"] = str(args.tolerance)

    cmd = [str(exe)]
    if sys.platform.startswith("linux") and not env.get("DISPLAY") and not env.get("WAYLAND_DISPLAY"):
        if shutil.which("xvfb-run"):
            cmd = ["xvfb-run", "-a", "-s", f"-screen 0 {width}x{height}x24", *cmd]
        else:
            print("verify: no display and no xvfb-run; install xvfb", file=sys.stderr)
            return 1
    run = subprocess.run(cmd, cwd=package_dir, env=env)

    if not report_path.exists():
        print(f"verify: FAILED, no report written (exit code {run.returncode}); "
              "the program crashed before its first frame or never reached the last one", file=sys.stderr)
        return 1
    report = json.loads(report_path.read_text())
    passed = bool(report.get("passed")) and run.returncode == 0
    print(f"verify: {'PASSED' if passed else 'FAILED'}  {args.package}  frames={report.get('frames')}  "
          f"entities={report.get('world', {}).get('entities')}  report={report_path}")
    for problem in report.get("problems", []):
        print(f"  - {problem}")
    if passed and args.save_reference:
        dst = Path(args.save_reference)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out / "screenshot.png", dst)
        print(f"verify: saved reference {dst}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

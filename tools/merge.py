#!/usr/bin/env python3
"""Merge first, check afterwards (Arnd, 2026-12-29). The same file in Engine and Solvane.

    python tools/merge.py 1150     # merges pull request 1150 once it compiles, from its branch
    python tools/merge.py check    # checks the newest main and marks it when it is green

A merge takes the newest main into the branch, gives the version, compiles (`tools/check.py
--compiles`) and merges. When another merge gets in first it starts over by itself, so nobody
waits in line and nobody picks a version number: write your entry in CHANGELOG.md under a
heading `## next`, on top, and leave every version alone.

The tests run after the merge: `check` runs `tools/check.py` on the newest main and moves the
branch `passed` to it when it is green. `passed` is the last version that passed; Solvane's start.bat plays that one. When main
fails, whoever sees it fixes it or takes the change back, with another merge.

Both use the checkout they run in, so that its build is reused: commit first, and leave the files
alone until `check` is done.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import bump_version

ROOT = Path(__file__).resolve().parent.parent
CHECK = [sys.executable, "-B", "tools/check.py"]
HEADING = re.compile(r"^## .*$", re.M)
NUMBER = re.compile(r"^## (\d+)\.(\d{3})\b", re.M)
TRIES = 6


class Stop(Exception):
    """Why it cannot go on, in words for the one who started it."""


def git(*args: str) -> str:
    run = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    if run.returncode:
        raise Stop(f"git {' '.join(args)} failed: {(run.stderr or run.stdout).strip()}")
    return run.stdout.strip()


def git_ok(*args: str) -> bool:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True).returncode == 0


def api(path: str, method: str = "GET", **fields: object) -> tuple[int, dict]:
    """GitHub's answer: the HTTP status (0 when it never answered) and its JSON."""
    cmd = ["gh", "api", "-i", "-X", method, f"repos/{repo()}/{path}", "--input", "-"]
    body = json.dumps(fields) if fields else ""
    if method == "GET":
        cmd = cmd[:-2]
    out = subprocess.run(cmd, cwd=ROOT, input=body, capture_output=True, text=True, encoding="utf-8")
    head, _, text = out.stdout.replace("\r\n", "\n").partition("\n\n")
    status = re.match(r"HTTP/\S+ (\d+)", head)
    if not status:
        return 0, {"message": out.stderr.strip()}
    return int(status[1]), json.loads(text) if text.strip() else {}


def must(answer: tuple[int, dict], what: str) -> dict:
    status, data = answer
    if not 200 <= status < 300:
        raise Stop(f"{what}: GitHub said {status} {data.get('message', data)}")
    return data


def repo() -> str:
    url = git("remote", "get-url", "origin").removesuffix(".git")
    return "/".join(re.split(r"[/:]", url)[-2:])


def clean() -> bool:
    return git("status", "--porcelain") == ""


# --- the version and the changelog -----------------------------------------------------------

def split(text: str) -> tuple[str, list[str]]:
    """What stands above the first entry, and the entries, each with its heading."""
    at = [m.start() for m in HEADING.finditer(text)]
    if not at:
        raise Stop("CHANGELOG.md has no entry")
    return text[: at[0]], [text[a:b] for a, b in zip(at, at[1:] + [len(text)])]


def lift(text: str, base: str) -> tuple[str, str]:
    """The changelog without the branch's own entries, and what those say. An entry is the
    branch's own when main's changelog (`base`) has none under that heading, or when the
    heading stands there twice (a version that somebody else took first) and main's differs."""
    head, entries = split(text)
    known = split(base)[1]
    heads = [e.splitlines()[0] for e in entries]
    known_heads = {e.splitlines()[0] for e in known}
    trimmed = {e.strip() for e in known}
    own = [
        e for e, h in zip(entries, heads)
        if e.strip() not in trimmed and (h not in known_heads or heads.count(h) > 1)
    ]
    notes = "\n\n".join(e.partition("\n")[2].strip() for e in own).strip()
    return head + "".join(e for e in entries if e not in own), notes


def numbered(text: str, notes: str, today: str) -> tuple[str, str]:
    """The changelog with the notes on top under the next version, and that version."""
    head, entries = split(text)
    newest = NUMBER.match(entries[0])
    if not newest:
        raise Stop(f"the newest entry of CHANGELOG.md has no version: {entries[0].splitlines()[0]}")
    build = int(newest[1]) * 1000 + int(newest[2]) + 1
    version = f"{build // 1000}.{build % 1000:03d}"
    return f"{head}## {version} ({today})\n\n{notes}\n\n{''.join(entries)}", version


def changelog(ref: str | None = None) -> str:
    """CHANGELOG.md of a commit, or the one in the checkout."""
    raw = subprocess.run(["git", "show", f"{ref}:CHANGELOG.md"], cwd=ROOT, capture_output=True, check=True).stdout if ref \
        else (ROOT / "CHANGELOG.md").read_bytes()
    return raw.decode("utf-8").replace("\r\n", "\n")


def commit(text: str, message: str) -> None:
    bump_version.release(text)
    if git("status", "--porcelain"):
        git("commit", "-q", "-a", "-m", message)


# --- the merge -------------------------------------------------------------------------------

def take_main() -> str:
    """Brings the newest main into the branch and gives the next version. Returns that version."""
    base = git("merge-base", "origin/main", "HEAD")
    text, notes = lift(changelog(), changelog(base))
    if not notes:
        raise Stop("CHANGELOG.md says nothing about this change: write what it brings under a heading `## next`, on top, and commit")
    before = git("rev-parse", "HEAD")
    # The version files as main has them, so that two versions never collide in the merge.
    commit(text, "The version is given at the merge")
    if not git_ok("merge", "--no-edit", "-q", "origin/main"):
        files = git("diff", "--name-only", "--diff-filter=U").split()
        git("merge", "--abort")
        git("reset", "-q", "--hard", before)
        raise Stop(f"main has changed the same places in {', '.join(files)}. Run `git merge origin/main`, bring both together "
                   "(in CHANGELOG.md keep every entry), commit, and start this again")
    text, version = numbered(changelog(), notes, dt.datetime.now(dt.timezone.utc).date().isoformat())
    commit(text, f"Version {version}")
    return version


def message(base: str) -> str:
    """The body of the merge commit: what the changelog says, and who made it."""
    notes = lift(changelog(), changelog(base))[1]
    trailers = re.findall(r"^(?:Co-Authored-By|Claude-Session): .+$", git("log", "--format=%B", f"{base}..HEAD"), re.M | re.I)
    return notes + "\n\n" + "\n".join(dict.fromkeys(trailers))


def merge(number: str) -> None:
    pull = must(api(f"pulls/{number}"), f"pull request {number}")
    branch = pull["head"]["ref"]
    if pull["state"] != "open":
        raise Stop(f"pull request {number} is {'merged already' if pull['merged'] else 'closed'}")
    if git("rev-parse", "--abbrev-ref", "HEAD") != branch:
        raise Stop(f"pull request {number} is the branch {branch}: switch to it first")
    if not clean():
        raise Stop("there are changes that are not committed (git status)")
    started = time.monotonic()
    for _ in range(TRIES):
        git("fetch", "-q", "origin", "main:refs/remotes/origin/main", f"{branch}:refs/remotes/origin/{branch}")
        if not git_ok("merge-base", "--is-ancestor", f"origin/{branch}", "HEAD"):
            raise Stop(f"the branch on GitHub has commits that are not here: git merge origin/{branch}")
        version = take_main()
        main = git("rev-parse", "origin/main")
        print(f"merge: {version} on top of main {main[:8]}, compiling", flush=True)
        if subprocess.run([*CHECK, "--compiles"], cwd=ROOT).returncode:
            raise Stop("it does not compile with the newest main: fix it, commit, and start this again")
        if not clean():
            raise Stop("compiling changed files (git status): commit them, and start this again")
        git("push", "-q", "origin", f"HEAD:refs/heads/{branch}")
        if merged := land(number, f"{pull['title']} ({version}) (#{number})", main):
            print(f"merge: {version} is on main as {merged[:8]} ({time.monotonic() - started:.0f} s)")
            print("merge: now run `python tools/merge.py check`")
            return
        print("merge: another change got in first, once more", flush=True)
    raise Stop(f"another change got in first {TRIES} times")


def land(number: str, title: str, main: str) -> str | None:
    """Merges the pull request as it stands here; None when main has moved since."""
    head = git("rev-parse", "HEAD")
    answer = (0, {})
    for wait in (0, 3, 5, 10, 20):  # GitHub needs a moment to look at what was just pushed
        time.sleep(wait)
        git("fetch", "-q", "origin", "main:refs/remotes/origin/main")
        if git("rev-parse", "origin/main") != main:
            return None
        answer = api(f"pulls/{number}/merge", "PUT", sha=head, merge_method="squash", commit_title=title, commit_message=message(main))
        if answer[0] == 200:
            return answer[1]["sha"]
        if api(f"pulls/{number}")[1].get("merged"):  # it did merge, only the answer was lost
            return api(f"pulls/{number}")[1]["merge_commit_sha"]
    must(answer, f"pull request {number} did not merge")
    return None


# --- the check afterwards --------------------------------------------------------------------

def run_check() -> str | None:
    """Runs the whole check; None when it is green, else its last word on what failed."""
    last = "it stopped without a word"
    with subprocess.Popen(CHECK, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8") as run:
        for line in run.stdout:
            print(line, end="", flush=True)
            if "FAILED" in line or line.startswith("failed:"):
                last = line.strip()
    return None if run.returncode == 0 else last


def pass_on(sha: str) -> None:
    """Moves `passed` forward to a commit; never back, when a newer one passed meanwhile."""
    try:
        git("push", "-q", "origin", f"{sha}:refs/heads/passed")
    except Stop:
        git("fetch", "-q", "origin", "passed:refs/remotes/origin/passed")
        if not git_ok("merge-base", "--is-ancestor", sha, "origin/passed"):
            raise


def check() -> int:
    if not clean():
        raise Stop("there are changes that are not committed (git status)")
    git("fetch", "-q", "origin", "main:refs/remotes/origin/main")
    sha = git("rev-parse", "origin/main")
    name = git("log", "-1", "--format=%h %s", sha)
    if git("ls-remote", "origin", "refs/heads/passed").startswith(sha):
        print(f"merge: {name} passed already")
        return 0
    git("checkout", "-q", "--detach", sha)
    print(f"merge: checking {name}", flush=True)
    started = time.monotonic()
    fault = run_check()
    if git("rev-parse", "HEAD") != sha or not clean():
        raise Stop("files changed while the check ran, so it says nothing about main: run it again")
    if fault:
        print(f"merge: main does not pass: {name}\nmerge: {fault}\nmerge: fix it or take the change back, with another merge")
        return 1
    pass_on(sha)
    print(f"merge: {name} passed ({time.monotonic() - started:.0f} s); `passed` is there now")
    return 0


def main() -> int:
    args = sys.argv[1:]
    if len(args) != 1 or not (args[0] == "check" or args[0].lstrip("#").isdigit()):
        print(__doc__)
        return 2
    try:
        if args[0] == "check":
            return check()
        merge(args[0].lstrip("#"))
        return 0
    except Stop as why:
        print(f"merge: {why}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

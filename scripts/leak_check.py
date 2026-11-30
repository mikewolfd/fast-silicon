"""Scan files for leak patterns with `git grep`; fail on any hit and on any git error.

usage: leak_check.py [--rev REV] --check PATTERN PATH [PATH ...] [--check PATTERN PATH ...]

Each check runs `git grep -n -I -i -E` for PATTERN over the PATHs: tracked files plus untracked files that are not
ignored, or with `--rev` the tree of that commit. Paths a tree does not have are skipped, so the scan works in any clone
or worktree. Exit 0: no hits. Exit 1: hits, printed as `path:line:text`. Exit 2: git could not answer (not a
repository, unknown revision, bad pattern), which never counts as clean. The `leak-check` Makefile target keeps the
patterns outside the scanned paths, so they never match their own definition.
"""

from __future__ import annotations

import argparse
import subprocess
import sys


def run_checks(checks: list[list[str]], rev: str | None = None) -> int:
    hits = 0
    for pattern, *paths in checks:
        cmd = ["git", "grep", "-n", "-I", "-i", "-E", "-e", pattern, *([rev] if rev else ["--untracked"]), "--", *paths]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 1:  # git grep: 0 = matches, 1 = none, anything else = error
            continue
        if res.returncode != 0:
            sys.stderr.write(f"leak-check: git grep exited {res.returncode}: {res.stderr.strip()}\n")
            return 2
        sys.stdout.write(res.stdout)
        hits += len(res.stdout.splitlines())
    if hits:
        sys.stderr.write(f"leak-check: {hits} matching line(s)\n")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fail on leak-pattern hits or git errors.")
    ap.add_argument("--rev", default=None, help="scan this commit's tree instead of the working tree")
    ap.add_argument("--check", nargs="+", action="append", required=True, metavar="PATTERN_THEN_PATHS")
    args = ap.parse_args(argv)
    if any(len(check) < 2 for check in args.check):
        ap.error("each --check needs a pattern and at least one path")
    return run_checks(args.check, args.rev)


if __name__ == "__main__":
    raise SystemExit(main())

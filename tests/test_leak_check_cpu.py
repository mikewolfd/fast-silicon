"""CPU tests for `scripts/leak_check.py`, run with the patterns and paths the Makefile's `leak-check` target passes."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO_ROOT / "scripts" / "leak_check.py"


def _makefile_checks() -> list[list[str]]:
    """The two (pattern, paths...) checks from the Makefile, so this exercises what `make leak-check` runs."""
    vals = dict(re.findall(r"^(LEAK_[A-Z_]+) := (.*)$", (_REPO_ROOT / "Makefile").read_text(encoding="utf-8"), re.M))
    return [[vals["LEAK_PATTERN"], *vals["LEAK_PATHS"].split()], [vals["LEAK_HOME_PATTERN"], *vals["LEAK_HOME_PATHS"].split()]]


def _scan(cwd: Path, ceiling: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    args = [sys.executable, str(_SCRIPT), *extra]
    for check in _makefile_checks():
        args += ["--check", *check]
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(ceiling))  # never find a repository above the test folder
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True, env=env)


def _git(repo: Path, *args: str) -> str:
    cmd = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()


def test_leak_check_passes_clean_tree_and_fails_on_planted_leak_or_git_error_cpu(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "docs").mkdir(parents=True)
    (repo / "docs" / "notes.md").write_text("Results on a 24 GB Mac.\n")
    (repo / "README.md").write_text("Run make setup.\n")
    (repo / ".gitignore").write_text("scratch/\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "clean")
    clean_rev = _git(repo, "rev-parse", "HEAD")
    assert _scan(repo, tmp_path).returncode == 0

    # Planted leaks are built at runtime so this file holds no literal hit.
    home_path = "/" + "Users/someone/x"
    (repo / "docs" / "notes.md").write_text(f"Results from {home_path}.\n")
    res = _scan(repo, tmp_path)
    assert res.returncode == 1 and "docs/notes.md:1:" in res.stdout
    _git(repo, "commit", "-qam", "leak")
    assert _scan(repo, tmp_path, "--rev", _git(repo, "rev-parse", "HEAD")).returncode == 1
    assert _scan(repo, tmp_path, "--rev", clean_rev).returncode == 0

    # The second check covers tilde paths in the README; untracked files are scanned unless ignored.
    _git(repo, "checkout", "-q", clean_rev, "--", "docs/notes.md")
    (repo / "README.md").write_text("Copy it to " + "~" + "/models first.\n")
    res = _scan(repo, tmp_path)
    assert res.returncode == 1 and "README.md:1:" in res.stdout
    (repo / "README.md").write_text("Run make setup.\n")
    (repo / "scratch").mkdir()
    (repo / "scratch" / "log.md").write_text(f"{home_path}\n")
    assert _scan(repo, tmp_path).returncode == 0
    (repo / "docs" / "new.md").write_text(f"{home_path}\n")
    res = _scan(repo, tmp_path)
    assert res.returncode == 1 and "docs/new.md:1:" in res.stdout

    # A tool error fails instead of passing: outside any repository, and with an unknown revision.
    plain = tmp_path / "plain"
    plain.mkdir()
    assert _scan(plain, tmp_path).returncode == 2
    assert _scan(repo, tmp_path, "--rev", "no-such-revision").returncode == 2

"""Workspace and artifact synchronization for fast-worker.

Pure Python 3.12+ standard library only (zero MLX, numpy, or fast_shared imports).
Provides:
- ``LocalCwdSyncer`` for zero-copy local / shared-filesystem execution (``sync_mode="none"``)
- ``HttpBundleSyncer`` for bounded, deterministic, tar-safe HTTP tar.gz workspace bundles
  (``sync_mode="bundle"``) and bounded artifact collection/download.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
import fnmatch
import gzip
import hashlib
import io
import ipaddress
import math
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
from typing import Any, Protocol, runtime_checkable
import zlib

from .models import JobRecord
from .protocol import CoordinatorClient, FastWorkerError, MAX_BUNDLE_BYTES, ValidationError

# ---------------------------------------------------------------------------
# Frozen Public Constants & Exceptions (Wave 2 Section 0.4)
# ---------------------------------------------------------------------------

MAX_ARTIFACT_BYTES: int = MAX_BUNDLE_BYTES  # 20 MiB compressed hard cap
MAX_UNCOMPRESSED_BYTES: int = 200 * 1024 * 1024  # 200 MiB zip/tar-bomb cap
MAX_BUNDLE_MEMBERS: int = 10_000

DEFAULT_BUNDLE_EXCLUDE_DIRS: tuple[str, ...] = (
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "artifacts",
    "scratch",
    ".tox",
    ".eggs",
    "dist",
    "build",
    ".fs-wt",
)

# Directories that remain excluded even when a broad --bundle-include pattern is passed.
_HARD_EXCLUDED_DIRS: frozenset[str] = frozenset({".git", ".venv", "venv"})

DEFAULT_BUNDLE_EXCLUDE_GLOBS: tuple[str, ...] = (
    "*.safetensors",
    "*.parquet",
    "*.gguf",
    "*.bin",
    "*.pt",
    "*.pth",
    "*.ckpt",
    "*.mlmodelc",
    "*.mlpackage",
    "*.npz",
    "*.npy",
    "*.tar",
    "*.tar.gz",
    "*.tgz",
    "*.zip",
    "*.dylib",
    "*.so",
    "*.pyc",
    "*.pyo",
    ".DS_Store",
)

DEFAULT_BUNDLE_EXCLUDES: tuple[str, ...] = (
    *DEFAULT_BUNDLE_EXCLUDE_DIRS,
    *DEFAULT_BUNDLE_EXCLUDE_GLOBS,
)

# Inside an explicitly force-included directory (e.g. ``--include scratch/my_probe``),
# keep VCS/virtualenv/bytecode caches excluded while permitting ``scratch``/``build``/``dist``.
_EXTRA_INCLUDE_EXCLUDE_DIRS: tuple[str, ...] = (
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".eggs",
    ".fs-wt",
)

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_REMOTE_USER_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,63}$")
_SAFE_REMOTE_HOSTNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,252}$")
_SAFE_REMOTE_PATH_RE = re.compile(r"^[A-Za-z0-9._/+-]+$")
_RSYNC_SSH_KEEPALIVE_CMD = "ssh -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o BatchMode=yes"
_SHA256_CHUNK_BYTES = 1024 * 1024
_RSYNC_PROBE_LOCK = threading.Lock()
_RSYNC_PROTECT_ARGS_CACHE: dict[str, bool] = {}


class BundleTooLargeError(ValidationError):
    """Raised when a bundle or artifact archive exceeds compressed/uncompressed/member limits."""

    error_code: str = "bundle_too_large"


class BundleSecurityError(ValidationError):
    """Raised when a bundle or artifact violates path-containment or tar-safety invariants."""

    error_code: str = "bundle_security_error"


class ArtifactSyncError(FastWorkerError, RuntimeError):
    """Raised when out-of-band rsync artifact transfer or remote cleanup fails."""

    error_code: str = "artifact_sync_error"


# ---------------------------------------------------------------------------
# Frozen WorkspaceSyncer Protocol (Wave 2 Section 0.4)
# ---------------------------------------------------------------------------


@runtime_checkable
class WorkspaceSyncer(Protocol):
    """Strategy interface for workspace bundle transfer and artifact sync."""

    def prepare_submit(
        self,
        source_dir: Path,
        client: CoordinatorClient,
        *,
        include_globs: Sequence[str] = (),
        exclude_globs: Sequence[str] = (),
        extra_includes: Sequence[str] = (),
    ) -> str | None:
        """Prepare workspace before job submission; returns content-addressed bundle_id or None."""
        ...

    def materialize_for_job(
        self,
        job: JobRecord,
        client: CoordinatorClient,
        work_root: Path,
    ) -> Path:
        """Return the canonical working directory where the agent should execute the job."""
        ...

    def collect_artifacts(
        self,
        job: JobRecord,
        workdir: Path,
        client: CoordinatorClient,
        *,
        node_id: str,
        fencing_token: int,
    ) -> list[str]:
        """Collect matched artifacts under ``workdir`` and upload to coordinator."""
        ...

    def download_artifacts(
        self,
        job: JobRecord,
        dest_dir: Path,
        client: CoordinatorClient,
    ) -> list[Path]:
        """Download and safely materialize a completed job's artifacts into ``dest_dir``."""
        ...

    def cleanup_workdir(self, job: JobRecord, workdir: Path) -> None:
        """Clean up any ephemeral materialized work directory (never deletes real user cwd)."""
        ...


# ---------------------------------------------------------------------------
# Internal Path Containment, Glob Matching, and Bounded Stream Helpers
# ---------------------------------------------------------------------------


def _is_within(candidate: str | Path, root: str | Path) -> bool:
    """Return True iff ``candidate`` is equal to or strictly inside ``root``."""
    cand_str = os.path.normpath(str(candidate))
    root_str = os.path.normpath(str(root))
    try:
        return os.path.commonpath([cand_str, root_str]) == root_str
    except ValueError:
        return False


def _validate_safe_segment(segment: str, kind: str) -> str:
    if (
        not isinstance(segment, str)
        or not _SAFE_SEGMENT_RE.match(segment)
        or segment in (".", "..")
    ):
        raise BundleSecurityError(f"unsafe {kind} name: {segment!r}")
    return segment


def _matches_any_pattern(rel_posix: str, name: str, patterns: Sequence[str]) -> bool:
    """Match a relative POSIX path or basename against fnmatch patterns."""
    parts = rel_posix.split("/") if rel_posix else []
    for raw_pat in patterns:
        pat = raw_pat.strip().rstrip("/")
        if not pat:
            continue
        if "/" in pat:
            if fnmatch.fnmatch(rel_posix, pat):
                return True
        else:
            if fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel_posix, pat):
                return True
            if any(fnmatch.fnmatch(part, pat) for part in parts):
                return True
    return False


def _matches_include_patterns(rel_posix: str, name: str, patterns: Sequence[str]) -> bool:
    if not patterns:
        return True
    for raw_pat in patterns:
        pat = raw_pat.strip()
        if not pat:
            continue
        clean = pat.lstrip("./") if pat.startswith("./") else pat
        stripped_dir = clean.rstrip("/")
        if stripped_dir and (clean.endswith("/") or not any(ch in stripped_dir for ch in "*?[")):
            if rel_posix == stripped_dir or rel_posix.startswith(stripped_dir + "/"):
                return True
        if fnmatch.fnmatch(rel_posix, clean) or fnmatch.fnmatch(name, clean):
            return True
        try:
            if PurePosixPath(rel_posix).match(clean):
                return True
        except ValueError:
            continue
    return False


def _include_explicitly_targets_excluded(
    rel_posix: str,
    name: str,
    includes: Sequence[str],
    *,
    is_dir: bool,
) -> bool:
    """Return True iff an explicit ``--bundle-include`` glob names ``rel_posix`` (fs-k3cv).

    Prevents broad extension patterns like ``*.py`` or ``**/*.py`` from accidentally
    descending into default-excluded or ``.gitignore``d directories, while allowing
    explicit overrides such as ``--bundle-include 'artifacts/**'``,
    ``--bundle-include 'artifacts/out.json'``, or ``--bundle-include '.pytest_cache/**'``.
    """
    if not includes:
        return False
    rel_parts = [p for p in rel_posix.strip("/").split("/") if p]
    if not rel_parts:
        return False
    for raw_pat in includes:
        pat = raw_pat.strip()
        if not pat:
            continue
        if pat.startswith("./"):
            pat = pat[2:]
        pat_parts = [p for p in pat.strip("/").split("/") if p]
        if not pat_parts:
            continue
        # Never treat a bare wildcard or leading-* pattern (e.g. '*.py', '**/*.json') as an
        # explicit override of an excluded directory/file.
        first_pat = pat_parts[0]
        if first_pat in ("*", "**") or first_pat.startswith("*"):
            continue

        matched_explicit = False
        ok = True
        for idx, rpart in enumerate(rel_parts):
            if idx < len(pat_parts):
                ppart = pat_parts[idx]
                if ppart in ("*", "**"):
                    if not matched_explicit:
                        ok = False
                    break
                if not fnmatch.fnmatch(rpart, ppart):
                    ok = False
                    break
                if not ppart.startswith("*"):
                    matched_explicit = True
            else:
                if pat_parts[-1] == "**" or pat.endswith("/") or (
                    len(pat_parts) < len(rel_parts)
                    and not any(ch in pat_parts[-1] for ch in "*?[")
                ):
                    break
                ok = False
                break
        if not ok or not matched_explicit:
            continue
        if is_dir:
            return True
        if _matches_include_patterns(rel_posix, name, (pat,)):
            return True
    return False


class _GitignoreRule:
    __slots__ = ("pattern", "negated", "dir_only", "anchored")

    def __init__(self, pattern: str, *, negated: bool, dir_only: bool, anchored: bool) -> None:
        self.pattern = pattern
        self.negated = negated
        self.dir_only = dir_only
        self.anchored = anchored


def _load_gitignore_rules(root: Path) -> tuple[_GitignoreRule, ...]:
    """Parse workspace root ``.gitignore`` rules using pure stdlib (fs-k3cv)."""
    gi_path = root / ".gitignore"
    try:
        st = os.lstat(gi_path)
    except OSError:
        return ()
    if stat.S_ISLNK(st.st_mode):
        if not _is_within(os.path.realpath(gi_path), root):
            return ()
    elif not stat.S_ISREG(st.st_mode):
        return ()
    try:
        raw_text = gi_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ()
    rules: list[_GitignoreRule] = []
    for raw_line in raw_text.splitlines():
        line = raw_line.rstrip("\r\n")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        line = line.strip()
        negated = False
        if line.startswith("!"):
            negated = True
            line = line[1:]
        elif line.startswith(r"\#") or line.startswith(r"\!"):
            line = line[1:]
        if not line:
            continue
        dir_only = line.endswith("/")
        if dir_only:
            line = line.rstrip("/")
        if not line:
            continue
        anchored = line.startswith("/")
        if anchored:
            line = line.lstrip("/")
        if "/" in line:
            anchored = True
        if not line:
            continue
        rules.append(
            _GitignoreRule(
                line,
                negated=negated,
                dir_only=dir_only,
                anchored=anchored,
            )
        )
    return tuple(rules)


def _gitignore_rule_matches(
    rule: _GitignoreRule,
    rel_posix: str,
    name: str,
    *,
    is_dir: bool,
) -> bool:
    if rule.dir_only and not is_dir:
        # Also match files inside an ignored directory (e.g. 'artifacts/' matches 'artifacts/a.txt').
        parts = rel_posix.split("/")[:-1]
        if not parts:
            return False
        if rule.anchored:
            for idx in range(1, len(parts) + 1):
                prefix = "/".join(parts[:idx])
                if fnmatch.fnmatch(prefix, rule.pattern):
                    return True
            return False
        return any(fnmatch.fnmatch(part, rule.pattern) for part in parts)

    if rule.anchored:
        if fnmatch.fnmatch(rel_posix, rule.pattern):
            return True
        if not is_dir:
            parts = rel_posix.split("/")
            for idx in range(1, len(parts)):
                if fnmatch.fnmatch("/".join(parts[:idx]), rule.pattern):
                    return True
        return False

    if fnmatch.fnmatch(name, rule.pattern) or fnmatch.fnmatch(rel_posix, rule.pattern):
        return True
    parts = rel_posix.split("/")
    return any(fnmatch.fnmatch(part, rule.pattern) for part in parts)


def _is_gitignored(
    rel_posix: str,
    name: str,
    *,
    is_dir: bool,
    rules: Sequence[_GitignoreRule],
) -> bool:
    ignored = False
    for rule in rules:
        if _gitignore_rule_matches(rule, rel_posix, name, is_dir=is_dir):
            ignored = not rule.negated
    return ignored


def _gitignore_has_negation_under(
    rel_dir_posix: str,
    rules: Sequence[_GitignoreRule],
) -> bool:
    """Return True if any negated ``.gitignore`` rule could un-ignore a path inside ``rel_dir_posix``."""
    prefix = rel_dir_posix.rstrip("/") + "/"
    for rule in rules:
        if not rule.negated:
            continue
        if not rule.anchored:
            return True
        if rule.pattern.startswith(prefix) or rule.pattern.startswith("*"):
            return True
        pat_parts = rule.pattern.split("/")
        dir_parts = rel_dir_posix.split("/")
        if len(pat_parts) >= len(dir_parts) and all(
            fnmatch.fnmatch(dp, pp) for dp, pp in zip(dir_parts, pat_parts)
        ):
            return True
    return False


def _bucket_for_rel(rel_posix: str) -> str:
    """Group bundle paths into top-level directory buckets (or root filename)."""
    if "/" in rel_posix:
        return rel_posix.split("/", 1)[0] + "/"
    return rel_posix


def _format_bytes_compact(size_bytes: int, *, parens: bool = True) -> str:
    """Format byte counts with human-readable units plus exact bytes."""
    n = max(0, int(size_bytes))
    if n >= 1024 * 1024:
        human = f"{n / (1024 * 1024):.1f} MiB"
    elif n >= 1024:
        human = f"{n / 1024:.1f} KiB"
    else:
        return f"{n} B"
    return f"{human} ({n} B)" if parens else f"{human}, {n} B"


def _format_oversize_diagnostics(
    bucket_bytes: Mapping[str, int],
    *,
    limit: int = 3,
) -> str:
    """Format top-N offending directories/files and a concrete ``--bundle-exclude`` hint (fs-k3cv)."""
    ranked = sorted(
        ((name, int(sz)) for name, sz in bucket_bytes.items() if int(sz) > 0),
        key=lambda item: (-item[1], item[0]),
    )[: max(1, int(limit))]
    if not ranked:
        return "; pass --bundle-exclude <dir_or_glob> or --bundle-include to narrow the bundle"
    top_str = ", ".join(
        f"{name} ({_format_bytes_compact(sz, parens=False)})" for name, sz in ranked
    )
    example = ranked[0][0]
    return (
        f"; top offenders: {top_str}; "
        f"pass --bundle-exclude '{example}' (or --bundle-include) to reduce bundle size"
    )


def _is_safe_in_tree_symlink(link_path: Path, rel_parent: str, root: Path) -> tuple[bool, str]:
    """Check whether a symlink resolves strictly inside canonical ``root``."""
    try:
        link_target = os.readlink(link_path)
    except OSError:
        return False, ""
    if not link_target or "\x00" in link_target or os.path.isabs(link_target):
        return False, ""
    if "\\" in link_target:
        return False, ""

    # Lexical containment check (catches escaping broken symlinks as well).
    joined = os.path.join(rel_parent, link_target) if rel_parent else link_target
    norm_rel = os.path.normpath(joined)
    if norm_rel == ".." or norm_rel.startswith("../") or os.path.isabs(norm_rel):
        return False, ""

    # Canonical target containment check (catches multi-hop symlink escapes).
    resolved = os.path.realpath(link_path)
    if not _is_within(resolved, root):
        return False, ""

    return True, link_target


def _normalize_archive_path(raw_name: str) -> str:
    """Validate and normalize a tar member path; reject absolute or escaping paths."""
    if not raw_name or "\x00" in raw_name:
        raise BundleSecurityError(f"invalid archive member path: {raw_name!r}")
    if "\\" in raw_name:
        raise BundleSecurityError(f"backslash not permitted in archive path: {raw_name!r}")
    if raw_name.startswith("/"):
        raise BundleSecurityError(f"absolute archive path rejected: {raw_name!r}")

    posix_path = PurePosixPath(raw_name)
    if posix_path.is_absolute():
        raise BundleSecurityError(f"absolute archive path rejected: {raw_name!r}")

    clean_parts: list[str] = []
    for part in posix_path.parts:
        if part in ("", "."):
            continue
        if part == "..":
            raise BundleSecurityError(f"path traversal '..' rejected in archive: {raw_name!r}")
        if ":" in part and not clean_parts:
            # Guard against Windows-style drive prefixes like C:foo.
            if len(part) >= 2 and part[1] == ":" and part[0].isalpha():
                raise BundleSecurityError(f"drive-prefixed archive path rejected: {raw_name!r}")
        clean_parts.append(part)

    return "/".join(clean_parts)


_DECOMPRESS_CHUNK_BYTES: int = 64 * 1024
_MAX_SYMLINK_HOPS: int = 40


class _BoundedDecompressStream(io.RawIOBase):
    """Read-only wrapper that enforces a hard ceiling on total decompressed bytes."""

    def __init__(self, inner: io.BufferedIOBase | gzip.GzipFile, max_bytes: int) -> None:
        self._inner = inner
        self._max_bytes = max_bytes
        self.total_read = 0

    def readable(self) -> bool:
        return True

    def read(self, size: int | None = -1) -> bytes:
        if size == 0:
            return b""
        remaining = max(0, self._max_bytes - self.total_read)
        if size is None or size < 0:
            parts: list[bytes] = []
            budget = remaining + 1
            while budget > 0:
                to_read = min(_DECOMPRESS_CHUNK_BYTES, budget)
                piece = self._inner.read(to_read)
                if not piece:
                    break
                self.total_read += len(piece)
                if self.total_read > self._max_bytes:
                    raise BundleTooLargeError(
                        f"decompressed archive stream exceeds limit ({self._max_bytes} bytes)"
                    )
                parts.append(piece)
                budget -= len(piece)
            return b"".join(parts)

        to_read = min(size, remaining + 1)
        chunk = self._inner.read(to_read)
        if not chunk:
            return b""
        self.total_read += len(chunk)
        if self.total_read > self._max_bytes:
            raise BundleTooLargeError(
                f"decompressed archive stream exceeds limit ({self._max_bytes} bytes)"
            )
        return chunk


# ---------------------------------------------------------------------------
# Deterministic Bounded Tar.Gz Pack & Secure Unpack
# ---------------------------------------------------------------------------


def _make_deterministic_tarinfo(
    arcname: str,
    *,
    size: int = 0,
    mode: int = 0o644,
    tar_type: bytes = tarfile.REGTYPE,
    linkname: str = "",
) -> tarfile.TarInfo:
    ti = tarfile.TarInfo(name=arcname)
    ti.type = tar_type
    ti.size = size
    ti.mode = mode & 0o777
    ti.mtime = 0
    ti.uid = 0
    ti.gid = 0
    ti.uname = ""
    ti.gname = ""
    if linkname:
        ti.linkname = linkname
    return ti


def _normalize_extra_include_path(raw_path: str) -> str:
    """Validate and normalize a workspace-relative ``--include`` path."""
    if not isinstance(raw_path, str):
        raise BundleSecurityError(f"invalid --include path: {raw_path!r}")
    stripped = raw_path.strip()
    if not stripped or "\x00" in stripped:
        raise BundleSecurityError(f"invalid --include path: {raw_path!r}")
    if "\\" in stripped:
        raise BundleSecurityError(f"backslash not permitted in --include path: {raw_path!r}")
    if stripped.startswith("/") or os.path.isabs(stripped) or PurePosixPath(stripped).is_absolute():
        raise BundleSecurityError(f"absolute --include path rejected: {raw_path!r}")
    clean_parts: list[str] = []
    for part in PurePosixPath(stripped).parts:
        if part in ("", "."):
            continue
        if part == "..":
            raise BundleSecurityError(f"path traversal '..' rejected in --include: {raw_path!r}")
        if ":" in part and not clean_parts:
            if len(part) >= 2 and part[1] == ":" and part[0].isalpha():
                raise BundleSecurityError(
                    f"drive-prefixed --include path rejected: {raw_path!r}"
                )
        clean_parts.append(part)
    if not clean_parts:
        raise BundleSecurityError(f"--include path must name a file or subdirectory: {raw_path!r}")
    return "/".join(clean_parts)


def pack_bundle(
    source_dir: str | Path,
    *,
    include_globs: Sequence[str] = (),
    exclude_globs: Sequence[str] = (),
    extra_includes: Sequence[str] = (),
    default_excludes: Sequence[str] = DEFAULT_BUNDLE_EXCLUDES,
    respect_gitignore: bool = True,
    max_compressed_bytes: int = MAX_BUNDLE_BYTES,
    max_uncompressed_bytes: int = MAX_UNCOMPRESSED_BYTES,
    max_members: int = MAX_BUNDLE_MEMBERS,
) -> tuple[bytes, str]:
    """Pack ``source_dir`` into a deterministic bounded ``.tar.gz`` archive.

    Respects root ``.gitignore`` and ``default_excludes`` (including ``artifacts/``,
    ``.pytest_cache/``, ``.mypy_cache/``, ``scratch/``) unless explicitly overridden
    by ``include_globs`` (``--bundle-include``) or ``extra_includes`` (``--include``).

    Returns ``(archive_bytes, sha256_hex)``.
    Raises ``BundleTooLargeError`` (with top-3 offending directories/files and a
    ``--bundle-exclude`` hint) if compressed, uncompressed, or member caps are exceeded.
    """
    root = Path(os.path.realpath(source_dir))
    if not root.exists() or not root.is_dir():
        raise ValidationError(f"bundle source directory does not exist: {source_dir}")

    default_exc = tuple(default_excludes)
    user_excludes = tuple(exclude_globs)
    includes = tuple(include_globs)
    gitignore_rules = _load_gitignore_rules(root) if respect_gitignore else ()

    # Collect entries deterministically before writing archive.
    entries: list[tuple[str, str, Path, int, str]] = []
    seen_rel: set[str] = set()
    # Tuple fields: (rel_posix, kind['file'|'symlink'], full_path, mode_or_size, link_target)
    total_uncompressed = 0
    bucket_bytes: dict[str, int] = {}
    first_overflow_rel: str | None = None

    def _add_entry(
        rel_posix: str,
        kind: str,
        full_path: Path,
        mode: int,
        link_target: str,
        size_bytes: int = 0,
    ) -> None:
        nonlocal total_uncompressed, first_overflow_rel
        if rel_posix in seen_rel:
            return
        if kind == "file":
            total_uncompressed += size_bytes
            bkey = _bucket_for_rel(rel_posix)
            bucket_bytes[bkey] = bucket_bytes.get(bkey, 0) + size_bytes
            if total_uncompressed > max_uncompressed_bytes and first_overflow_rel is None:
                first_overflow_rel = rel_posix
        seen_rel.add(rel_posix)
        entries.append((rel_posix, kind, full_path, mode, link_target))
        if len(entries) > max_members:
            if total_uncompressed > max_uncompressed_bytes:
                diag = _format_oversize_diagnostics(bucket_bytes)
                raise BundleTooLargeError(
                    f"bundle uncompressed size {_format_bytes_compact(total_uncompressed)} "
                    f"exceeds {_format_bytes_compact(max_uncompressed_bytes)} limit "
                    f"at {first_overflow_rel!r}{diag}"
                )
            diag = _format_oversize_diagnostics(bucket_bytes)
            raise BundleTooLargeError(
                f"bundle exceeds max member limit ({max_members}){diag}"
            )

    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        cur_dir = Path(dirpath)
        rel_dir_path = cur_dir.relative_to(root)
        rel_dir_posix = "" if rel_dir_path == Path(".") else rel_dir_path.as_posix()

        # Sort in-place for deterministic traversal order.
        dirnames.sort()
        filenames.sort()

        kept_dirs: list[str] = []
        for dname in dirnames:
            rel_d = f"{rel_dir_posix}/{dname}" if rel_dir_posix else dname
            full_d = cur_dir / dname
            if user_excludes and _matches_any_pattern(rel_d, dname, user_excludes):
                continue
            if dname in _HARD_EXCLUDED_DIRS and _matches_any_pattern(rel_d, dname, default_exc):
                continue
            default_excluded = _matches_any_pattern(rel_d, dname, default_exc)
            gi_excluded = bool(gitignore_rules) and _is_gitignored(
                rel_d, dname, is_dir=True, rules=gitignore_rules
            )
            if default_excluded or gi_excluded:
                explicitly_included = _include_explicitly_targets_excluded(
                    rel_d, dname, includes, is_dir=True
                )
                has_gi_negation = (
                    not default_excluded
                    and gi_excluded
                    and _gitignore_has_negation_under(rel_d, gitignore_rules)
                )
                if not explicitly_included and not has_gi_negation:
                    continue
            if full_d.is_symlink():
                # Never descend symlinked directories; include as symlink only if strictly in-tree.
                ok, target = _is_safe_in_tree_symlink(full_d, rel_dir_posix, root)
                if ok and _matches_include_patterns(rel_d, dname, includes):
                    _add_entry(rel_d, "symlink", full_d, 0o777, target)
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in filenames:
            rel_f = f"{rel_dir_posix}/{fname}" if rel_dir_posix else fname
            if user_excludes and _matches_any_pattern(rel_f, fname, user_excludes):
                continue
            if not _matches_include_patterns(rel_f, fname, includes):
                continue
            default_excluded = _matches_any_pattern(rel_f, fname, default_exc)
            gi_excluded = bool(gitignore_rules) and _is_gitignored(
                rel_f, fname, is_dir=False, rules=gitignore_rules
            )
            if default_excluded or gi_excluded:
                if not _include_explicitly_targets_excluded(
                    rel_f, fname, includes, is_dir=False
                ):
                    continue

            full_f = cur_dir / fname
            try:
                st = os.lstat(full_f)
            except OSError:
                continue

            if stat.S_ISLNK(st.st_mode):
                ok, target = _is_safe_in_tree_symlink(full_f, rel_dir_posix, root)
                if not ok:
                    continue
                _add_entry(rel_f, "symlink", full_f, 0o777, target)
            elif stat.S_ISREG(st.st_mode):
                _add_entry(rel_f, "file", full_f, stat.S_IMODE(st.st_mode), "", st.st_size)
            else:
                # Skip special files (FIFOs, sockets, block/char devices).
                continue

    # Additive force-includes (override default_excludes such as ``scratch/``).
    extra_dir_excludes = (
        *_EXTRA_INCLUDE_EXCLUDE_DIRS,
        *DEFAULT_BUNDLE_EXCLUDE_GLOBS,
        *user_excludes,
    )
    for raw_inc in extra_includes:
        rel_inc = _normalize_extra_include_path(raw_inc)
        parts = rel_inc.split("/")
        # Refuse intermediate symlink directories so force-include cannot jump out of root.
        anc = root
        for part in parts[:-1]:
            anc = anc / part
            if anc.is_symlink():
                raise BundleSecurityError(
                    f"--include traverses symlinked directory: {raw_inc!r}"
                )
        target_path = root.joinpath(*parts)
        try:
            st = os.lstat(target_path)
        except OSError as exc:
            raise ValidationError(
                f"--include path does not exist inside workspace: {raw_inc!r}"
            ) from exc

        rel_parent = "/".join(parts[:-1])
        if stat.S_ISLNK(st.st_mode):
            ok, link_target = _is_safe_in_tree_symlink(target_path, rel_parent, root)
            if not ok:
                raise BundleSecurityError(
                    f"--include symlink escapes workspace: {raw_inc!r}"
                )
            _add_entry(rel_inc, "symlink", target_path, 0o777, link_target)
        elif stat.S_ISREG(st.st_mode):
            if not _is_within(os.path.realpath(target_path), root):
                raise BundleSecurityError(
                    f"--include path resolves outside workspace: {raw_inc!r}"
                )
            if user_excludes and _matches_any_pattern(rel_inc, parts[-1], user_excludes):
                continue
            _add_entry(rel_inc, "file", target_path, stat.S_IMODE(st.st_mode), "", st.st_size)
        elif stat.S_ISDIR(st.st_mode):
            if not _is_within(os.path.realpath(target_path), root):
                raise BundleSecurityError(
                    f"--include directory resolves outside workspace: {raw_inc!r}"
                )
            for dirpath, dirnames, filenames in os.walk(
                target_path, topdown=True, followlinks=False
            ):
                cur_dir = Path(dirpath)
                rel_from_target = cur_dir.relative_to(target_path)
                rel_sub_dir = "" if rel_from_target == Path(".") else rel_from_target.as_posix()
                rel_dir_posix = f"{rel_inc}/{rel_sub_dir}" if rel_sub_dir else rel_inc

                dirnames.sort()
                filenames.sort()

                kept_dirs = []
                for dname in dirnames:
                    rel_sub_d = f"{rel_sub_dir}/{dname}" if rel_sub_dir else dname
                    rel_d = f"{rel_dir_posix}/{dname}"
                    full_d = cur_dir / dname
                    if _matches_any_pattern(rel_sub_d, dname, extra_dir_excludes) or (
                        user_excludes and _matches_any_pattern(rel_d, dname, user_excludes)
                    ):
                        continue
                    if full_d.is_symlink():
                        ok, ltarget = _is_safe_in_tree_symlink(full_d, rel_dir_posix, root)
                        if ok:
                            _add_entry(rel_d, "symlink", full_d, 0o777, ltarget)
                        continue
                    kept_dirs.append(dname)
                dirnames[:] = kept_dirs

                for fname in filenames:
                    rel_sub_f = f"{rel_sub_dir}/{fname}" if rel_sub_dir else fname
                    rel_f = f"{rel_dir_posix}/{fname}"
                    if _matches_any_pattern(rel_sub_f, fname, extra_dir_excludes) or (
                        user_excludes and _matches_any_pattern(rel_f, fname, user_excludes)
                    ):
                        continue
                    full_f = cur_dir / fname
                    try:
                        fst = os.lstat(full_f)
                    except OSError:
                        continue
                    if stat.S_ISLNK(fst.st_mode):
                        ok, ltarget = _is_safe_in_tree_symlink(full_f, rel_dir_posix, root)
                        if not ok:
                            continue
                        _add_entry(rel_f, "symlink", full_f, 0o777, ltarget)
                    elif stat.S_ISREG(fst.st_mode):
                        _add_entry(
                            rel_f,
                            "file",
                            full_f,
                            stat.S_IMODE(fst.st_mode),
                            "",
                            fst.st_size,
                        )
        else:
            raise ValidationError(f"--include path is not a regular file or directory: {raw_inc!r}")

    if total_uncompressed > max_uncompressed_bytes:
        diag = _format_oversize_diagnostics(bucket_bytes)
        raise BundleTooLargeError(
            f"bundle uncompressed size {_format_bytes_compact(total_uncompressed)} "
            f"exceeds {_format_bytes_compact(max_uncompressed_bytes)} limit "
            f"at {first_overflow_rel!r}{diag}"
        )

    entries.sort(key=lambda item: item[0])

    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=6, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
            for rel_posix, kind, full_path, mode, link_target in entries:
                if kind == "symlink":
                    ti = _make_deterministic_tarinfo(
                        rel_posix,
                        size=0,
                        mode=0o777,
                        tar_type=tarfile.SYMTYPE,
                        linkname=link_target,
                    )
                    tf.addfile(ti)
                else:
                    file_bytes = full_path.read_bytes()
                    ti = _make_deterministic_tarinfo(
                        rel_posix,
                        size=len(file_bytes),
                        mode=mode,
                        tar_type=tarfile.REGTYPE,
                    )
                    tf.addfile(ti, io.BytesIO(file_bytes))
                if buf.tell() > max_compressed_bytes:
                    diag = _format_oversize_diagnostics(bucket_bytes)
                    raise BundleTooLargeError(
                        f"compressed bundle exceeds {_format_bytes_compact(max_compressed_bytes)} "
                        f"limit{diag}"
                    )

    data = buf.getvalue()
    if len(data) > max_compressed_bytes:
        diag = _format_oversize_diagnostics(bucket_bytes)
        raise BundleTooLargeError(
            f"compressed bundle size {_format_bytes_compact(len(data))} exceeds "
            f"{_format_bytes_compact(max_compressed_bytes)} limit{diag}"
        )
    digest = hashlib.sha256(data).hexdigest()
    return data, digest


def _resolve_virtual_symlink(
    sym_rel: str,
    linkname: str,
    symlink_map: dict[str, str],
    symlink_lower_map: dict[str, str],
) -> str:
    """Resolve an archive symlink component-by-component within the virtual archive root.

    Raises ``BundleSecurityError`` if any traversal step escapes above the archive root,
    targets an absolute path, or exceeds ``_MAX_SYMLINK_HOPS`` (cycle).
    """
    parent_rel = os.path.dirname(sym_rel)
    stack: list[str] = parent_rel.split("/") if parent_rel else []
    remaining: deque[str] = deque(linkname.split("/"))
    hops = 0

    while remaining:
        part = remaining.popleft()
        if part in ("", "."):
            continue
        if part == "..":
            if not stack:
                raise BundleSecurityError(
                    f"symlink chain escapes archive root: {sym_rel!r} -> {linkname!r}"
                )
            stack.pop()
            continue

        stack.append(part)
        cur_rel = "/".join(stack)
        target = symlink_map.get(cur_rel)
        if target is None:
            target = symlink_lower_map.get(cur_rel.casefold())
        if target is not None:
            hops += 1
            if hops > _MAX_SYMLINK_HOPS:
                raise BundleSecurityError(
                    f"symlink resolution exceeded {_MAX_SYMLINK_HOPS} hops (possible cycle): "
                    f"{sym_rel!r} -> {linkname!r}"
                )
            if target.startswith("/") or PurePosixPath(target).is_absolute():
                raise BundleSecurityError(
                    f"absolute symlink target rejected in chain: {cur_rel!r} -> {target!r}"
                )
            stack.pop()
            for tp in reversed(target.split("/")):
                remaining.appendleft(tp)

    return "/".join(stack)


def _audit_archive_bytes(
    data: bytes,
    dest: Path,
    *,
    max_compressed_bytes: int,
    max_uncompressed_bytes: int,
    max_members: int,
) -> tuple[list[str], list[str]]:
    """Streaming pre-audit of every TarInfo BEFORE any bytes touch the filesystem."""
    if len(data) > max_compressed_bytes:
        raise BundleTooLargeError(
            f"compressed archive size {len(data)} exceeds {max_compressed_bytes} byte limit"
        )

    # Allow header/PAX framing overhead on top of payload cap while still stopping gzip bombs.
    stream_cap = max_uncompressed_bytes + (max_members * 2048) + (2 * 1024 * 1024)
    member_count = 0
    total_uncompressed = 0
    audited_members: list[tuple[str, str, str]] = []
    extracted_rel_paths: list[str] = []
    symlink_rel_paths: list[str] = []

    try:
        with gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb") as gz:
            bounded = _BoundedDecompressStream(gz, max_bytes=stream_cap)
            with tarfile.open(fileobj=bounded, mode="r|") as tf:
                while True:
                    member = tf.next()
                    if member is None:
                        break
                    member_count += 1
                    if member_count > max_members:
                        raise BundleTooLargeError(
                            f"archive exceeds max member limit ({max_members})"
                        )
                    if member.size < 0:
                        raise BundleSecurityError(
                            f"archive member {member.name!r} has negative size"
                        )
                    total_uncompressed += member.size
                    if total_uncompressed > max_uncompressed_bytes:
                        raise BundleTooLargeError(
                            f"archive uncompressed size exceeds {max_uncompressed_bytes} bytes"
                        )

                    norm_rel = _normalize_archive_path(member.name)

                    # Reject dangerous / special tar member types.
                    if member.isdev() or member.isfifo():
                        raise BundleSecurityError(
                            f"special file type rejected in archive: {member.name!r}"
                        )
                    if not (member.isreg() or member.isdir() or member.issym() or member.islnk()):
                        raise BundleSecurityError(
                            f"unsupported archive member type for {member.name!r}"
                        )

                    target_path = dest / norm_rel if norm_rel else dest
                    if not _is_within(os.path.normpath(str(target_path)), dest):
                        raise BundleSecurityError(
                            f"archive member escapes destination: {member.name!r}"
                        )

                    if member.issym():
                        if not norm_rel:
                            raise BundleSecurityError(
                                f"invalid archive symlink path: {member.name!r}"
                            )
                        linkname = member.linkname
                        if not linkname or "\x00" in linkname or "\\" in linkname:
                            raise BundleSecurityError(
                                f"invalid symlink target {linkname!r} for {member.name!r}"
                            )
                        if linkname.startswith("/") or PurePosixPath(linkname).is_absolute():
                            raise BundleSecurityError(
                                f"absolute symlink target rejected: {member.name!r} -> {linkname!r}"
                            )
                        first_seg = linkname.split("/", 1)[0]
                        if len(first_seg) >= 2 and first_seg[1] == ":" and first_seg[0].isalpha():
                            raise BundleSecurityError(
                                f"drive-prefixed symlink target rejected: "
                                f"{member.name!r} -> {linkname!r}"
                            )
                        parent_rel = os.path.dirname(norm_rel)
                        resolved_rel = os.path.normpath(
                            os.path.join(parent_rel, linkname) if parent_rel else linkname
                        )
                        if (
                            resolved_rel == ".."
                            or resolved_rel.startswith("../")
                            or os.path.isabs(resolved_rel)
                        ):
                            raise BundleSecurityError(
                                f"symlink escapes destination: {member.name!r} -> {linkname!r}"
                            )
                        audited_members.append((norm_rel, "symlink", linkname))
                        extracted_rel_paths.append(norm_rel)
                        symlink_rel_paths.append(norm_rel)
                    elif member.islnk():
                        if not norm_rel:
                            raise BundleSecurityError(
                                f"invalid archive hardlink path: {member.name!r}"
                            )
                        linkname = member.linkname
                        norm_link = _normalize_archive_path(linkname)
                        if not norm_link:
                            raise BundleSecurityError(
                                f"invalid hardlink target {linkname!r} for {member.name!r}"
                            )
                        if not _is_within(os.path.normpath(str(dest / norm_link)), dest):
                            raise BundleSecurityError(
                                f"hardlink escapes destination: {member.name!r} -> {linkname!r}"
                            )
                        audited_members.append((norm_rel, "hardlink", norm_link))
                        extracted_rel_paths.append(norm_rel)
                    elif member.isreg():
                        if not norm_rel:
                            raise BundleSecurityError(
                                f"invalid archive file path: {member.name!r}"
                            )
                        audited_members.append((norm_rel, "file", ""))
                        extracted_rel_paths.append(norm_rel)
                    elif member.isdir():
                        audited_members.append((norm_rel, "dir", ""))
    except (BundleTooLargeError, BundleSecurityError):
        raise
    except (tarfile.TarError, gzip.BadGzipFile, EOFError, zlib.error, OSError) as exc:
        raise BundleSecurityError(f"invalid or corrupt tar.gz archive: {exc}") from exc

    # Order-independent global symlink graph & case-insensitive collision audit (CVE-2025-4138).
    symlink_map: dict[str, str] = {}
    symlink_lower_map: dict[str, str] = {}
    for norm_rel, kind, linkname in audited_members:
        if kind == "symlink":
            rel_cf = norm_rel.casefold()
            if norm_rel in symlink_map or rel_cf in symlink_lower_map:
                raise BundleSecurityError(
                    f"duplicate or case-colliding symlink path rejected in archive: {norm_rel!r}"
                )
            symlink_map[norm_rel] = linkname
            symlink_lower_map[rel_cf] = linkname
    symlink_lower_set = set(symlink_lower_map.keys())

    # Reject any member or hardlink target traversing/colliding (case-insensitively) with a symlink.
    for norm_rel, kind, linkname in audited_members:
        if norm_rel:
            parts = norm_rel.split("/")
            for idx in range(1, len(parts)):
                prefix = "/".join(parts[:idx])
                if prefix in symlink_map or prefix.casefold() in symlink_lower_set:
                    raise BundleSecurityError(
                        f"archive member {norm_rel!r} traverses symlink {prefix!r}"
                    )
            if kind != "symlink" and (
                norm_rel in symlink_map or norm_rel.casefold() in symlink_lower_set
            ):
                raise BundleSecurityError(
                    f"archive member {norm_rel!r} collides with archive symlink"
                )
        if kind == "hardlink":
            if linkname in symlink_map or linkname.casefold() in symlink_lower_set:
                raise BundleSecurityError(
                    f"hardlink {norm_rel!r} targets archive symlink {linkname!r}"
                )
            link_parts = linkname.split("/")
            for idx in range(1, len(link_parts)):
                lprefix = "/".join(link_parts[:idx])
                if lprefix in symlink_map or lprefix.casefold() in symlink_lower_set:
                    raise BundleSecurityError(
                        f"hardlink {norm_rel!r} traverses archive symlink {lprefix!r}"
                    )

    # Virtually resolve every symlink chain component-by-component against all archive symlinks.
    for norm_rel, kind, linkname in audited_members:
        if kind == "symlink":
            _resolve_virtual_symlink(norm_rel, linkname, symlink_map, symlink_lower_map)

    return extracted_rel_paths, symlink_rel_paths


def unpack_bundle(
    data: bytes,
    dest_dir: str | Path,
    *,
    max_compressed_bytes: int = MAX_BUNDLE_BYTES,
    max_uncompressed_bytes: int = MAX_UNCOMPRESSED_BYTES,
    max_members: int = MAX_BUNDLE_MEMBERS,
) -> list[Path]:
    """Pre-audit and extract a bounded ``.tar.gz`` archive safely with PEP 706 ``filter="data"``.

    Returns the sorted list of extracted file paths under canonicalized ``dest_dir``.
    """
    dest = Path(os.path.realpath(dest_dir))
    extracted_rel_paths, symlink_rel_paths = _audit_archive_bytes(
        data,
        dest,
        max_compressed_bytes=max_compressed_bytes,
        max_uncompressed_bytes=max_uncompressed_bytes,
        max_members=max_members,
    )
    dest.mkdir(parents=True, exist_ok=True)

    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
            tf.extractall(path=dest, filter="data")
    except tarfile.FilterError as exc:
        raise BundleSecurityError(f"tar extraction blocked by data filter: {exc}") from exc
    except (tarfile.TarError, gzip.BadGzipFile, EOFError, zlib.error, OSError) as exc:
        raise BundleSecurityError(f"tar extraction failed: {exc}") from exc

    # Defense-in-depth post-extraction check: verify every extracted symlink resolves within dest.
    offending: list[tuple[str, str]] = []
    for sym_rel in symlink_rel_paths:
        sym_path = dest / sym_rel
        resolved_sym = os.path.realpath(sym_path)
        if not _is_within(resolved_sym, dest):
            offending.append((sym_rel, resolved_sym))
    if offending:
        for sym_rel, _ in offending:
            try:
                (dest / sym_rel).unlink(missing_ok=True)
            except OSError:
                pass
        bad_rel, bad_target = offending[0]
        raise BundleSecurityError(
            f"extracted symlink escapes destination: {bad_rel!r} -> {bad_target!r}"
        )

    return sorted(dest / rel for rel in extracted_rel_paths)


# ---------------------------------------------------------------------------
# Artifact Glob Containment, Packing, and Download Helpers
# ---------------------------------------------------------------------------


def _validate_artifact_pattern(pattern: str) -> str:
    if not isinstance(pattern, str) or not pattern.strip():
        raise BundleSecurityError("artifact glob pattern must be a non-empty string")
    if "\x00" in pattern:
        raise BundleSecurityError(f"NUL byte rejected in artifact pattern: {pattern!r}")
    normalized = pattern.replace("\\", "/")
    if os.path.isabs(pattern) or normalized.startswith("/"):
        raise BundleSecurityError(f"absolute artifact glob rejected: {pattern!r}")
    parts = PurePosixPath(normalized).parts
    if ".." in parts:
        raise BundleSecurityError(f"artifact glob traversal '..' rejected: {pattern!r}")
    if parts and len(parts[0]) >= 2 and parts[0][1] == ":" and parts[0][0].isalpha():
        raise BundleSecurityError(f"drive-prefixed artifact glob rejected: {pattern!r}")
    return normalized


def _collect_artifact_files(
    workdir: Path,
    patterns: Sequence[str],
) -> list[tuple[str, Path]]:
    root = Path(os.path.realpath(workdir))
    if not root.exists() or not root.is_dir():
        raise ValidationError(f"artifact workdir does not exist: {workdir}")

    matched: dict[str, Path] = {}
    for raw_pattern in patterns:
        pattern = _validate_artifact_pattern(raw_pattern)
        for cand in sorted(root.glob(pattern)):
            # Verify canonical path stays strictly within canonicalized workdir.
            real_cand = Path(os.path.realpath(cand))
            if not _is_within(real_cand, root):
                raise BundleSecurityError(
                    f"artifact match {cand} resolves outside workdir {root}"
                )
            if cand.is_dir() and not cand.is_symlink():
                for sub_dir, sub_dirs, sub_files in os.walk(cand, topdown=True, followlinks=False):
                    sub_dirs.sort()
                    sub_files.sort()
                    # Do not traverse symlinked subdirectories escaping root.
                    safe_sub_dirs: list[str] = []
                    for d in sub_dirs:
                        dp = Path(sub_dir) / d
                        if dp.is_symlink():
                            if not _is_within(os.path.realpath(dp), root):
                                raise BundleSecurityError(
                                    f"artifact symlink {dp} escapes workdir {root}"
                                )
                            continue
                        safe_sub_dirs.append(d)
                    sub_dirs[:] = safe_sub_dirs
                    for fname in sub_files:
                        fp = Path(sub_dir) / fname
                        real_fp = Path(os.path.realpath(fp))
                        if not _is_within(real_fp, root):
                            raise BundleSecurityError(
                                f"artifact file {fp} resolves outside workdir {root}"
                            )
                        try:
                            st = os.stat(real_fp)
                        except OSError:
                            continue
                        if stat.S_ISREG(st.st_mode):
                            rel = fp.relative_to(root).as_posix()
                            matched[rel] = real_fp
            else:
                try:
                    st = os.stat(real_cand)
                except OSError:
                    continue
                if stat.S_ISREG(st.st_mode):
                    rel = cand.relative_to(root).as_posix()
                    matched[rel] = real_cand

    return sorted(matched.items(), key=lambda item: item[0])


def _pack_artifact_entries(
    entries: Sequence[tuple[str, Path]],
    *,
    max_compressed_bytes: int = MAX_ARTIFACT_BYTES,
    max_uncompressed_bytes: int = MAX_UNCOMPRESSED_BYTES,
    max_members: int = MAX_BUNDLE_MEMBERS,
) -> bytes:
    if len(entries) > max_members:
        raise BundleTooLargeError(f"artifact archive exceeds max member limit ({max_members})")

    total_uncompressed = 0
    for rel_posix, full_path in entries:
        st = os.stat(full_path)
        total_uncompressed += st.st_size
        if total_uncompressed > max_uncompressed_bytes:
            raise BundleTooLargeError(
                f"artifact uncompressed size exceeds {max_uncompressed_bytes} bytes at {rel_posix!r}"
            )

    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=6, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
            for rel_posix, full_path in entries:
                file_bytes = full_path.read_bytes()
                mode = stat.S_IMODE(os.stat(full_path).st_mode)
                ti = _make_deterministic_tarinfo(
                    rel_posix,
                    size=len(file_bytes),
                    mode=mode,
                    tar_type=tarfile.REGTYPE,
                )
                tf.addfile(ti, io.BytesIO(file_bytes))
                if buf.tell() > max_compressed_bytes:
                    raise BundleTooLargeError(
                        f"compressed artifact archive exceeds {max_compressed_bytes} bytes"
                    )

    data = buf.getvalue()
    if len(data) > max_compressed_bytes:
        raise BundleTooLargeError(
            f"compressed artifact size {len(data)} exceeds {max_compressed_bytes} byte limit"
        )
    return data


def _collect_and_upload_artifacts(
    job: JobRecord,
    workdir: Path,
    client: CoordinatorClient,
    *,
    node_id: str,
    fencing_token: int,
    max_artifact_bytes: int = MAX_ARTIFACT_BYTES,
    max_uncompressed_bytes: int = MAX_UNCOMPRESSED_BYTES,
    max_members: int = MAX_BUNDLE_MEMBERS,
) -> list[str]:
    if not job.artifacts:
        return []
    entries = _collect_artifact_files(workdir, job.artifacts)
    if not entries:
        return []
    archive_bytes = _pack_artifact_entries(
        entries,
        max_compressed_bytes=max_artifact_bytes,
        max_uncompressed_bytes=max_uncompressed_bytes,
        max_members=max_members,
    )
    archive_name = "artifacts.tar.gz"
    client.upload_artifact(
        job.job_id,
        archive_name,
        archive_bytes,
        node_id=node_id,
        fencing_token=fencing_token,
    )
    return [archive_name]


def _download_job_artifacts(
    job: JobRecord,
    dest_dir: Path,
    client: CoordinatorClient,
    *,
    max_artifact_bytes: int = MAX_ARTIFACT_BYTES,
    max_uncompressed_bytes: int = MAX_UNCOMPRESSED_BYTES,
    max_members: int = MAX_BUNDLE_MEMBERS,
) -> list[Path]:
    if not job.artifact_ids:
        return []
    dest = Path(os.path.realpath(dest_dir))
    dest.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for name in job.artifact_ids:
        safe_name = _validate_safe_segment(name, "artifact")
        data = client.download_artifact(job.job_id, safe_name)
        if safe_name.endswith(".tar.gz") or safe_name.endswith(".tgz"):
            extracted = unpack_bundle(
                data,
                dest,
                max_compressed_bytes=max_artifact_bytes,
                max_uncompressed_bytes=max_uncompressed_bytes,
                max_members=max_members,
            )
            written.extend(extracted)
        else:
            if len(data) > max_artifact_bytes:
                raise BundleTooLargeError(
                    f"artifact {safe_name!r} size {len(data)} exceeds {max_artifact_bytes} bytes"
                )
            out_path = dest / safe_name
            if not _is_within(os.path.normpath(str(out_path)), dest):
                raise BundleSecurityError(f"artifact path escapes destination: {safe_name!r}")
            if out_path.is_symlink():
                raise BundleSecurityError(
                    f"refusing to overwrite symlink artifact destination: {safe_name!r}"
                )
            if not _is_within(os.path.realpath(out_path.parent), dest) or not _is_within(
                os.path.realpath(out_path), dest
            ):
                raise BundleSecurityError(
                    f"artifact destination resolves outside dest_dir: {safe_name!r}"
                )

            open_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            if hasattr(os, "O_NOFOLLOW"):
                open_flags |= os.O_NOFOLLOW
            tmp_path: Path | None = None
            for _ in range(32):
                cand = dest / f".{safe_name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
                try:
                    fd = os.open(str(cand), open_flags, 0o644)
                except FileExistsError:
                    continue
                tmp_path = cand
                try:
                    with os.fdopen(fd, "wb") as fh:
                        fh.write(data)
                except Exception:
                    try:
                        cand.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise
                break
            else:
                raise BundleSecurityError(
                    f"failed to allocate temporary file for artifact {safe_name!r}"
                )

            try:
                if out_path.is_symlink():
                    raise BundleSecurityError(
                        f"refusing to overwrite symlink artifact destination: {safe_name!r}"
                    )
                os.replace(tmp_path, out_path)
            except Exception:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            written.append(out_path)

    return written


# ---------------------------------------------------------------------------
# APFS Copy-on-Write Overlay & Thin Rsync + SHA-256 Artifact Pull
# ---------------------------------------------------------------------------


def _audit_tree_within_boundary(root_dir: Path, boundary: Path) -> None:
    """Verify every symlink inside ``root_dir`` is relative, non-escaping, and inside both ``root_dir`` and ``boundary``."""
    real_root = Path(os.path.realpath(root_dir))
    real_boundary = Path(os.path.realpath(boundary))

    def _check_symlink(link_path: Path, cur_dir: Path) -> None:
        try:
            raw_target = os.readlink(link_path)
        except OSError as exc:
            raise BundleSecurityError(
                f"CoW overlay symlink unreadable: {link_path}: {exc}"
            ) from exc
        if not raw_target or "\x00" in raw_target or "\\" in raw_target:
            raise BundleSecurityError(
                f"CoW overlay symlink has unsafe target {raw_target!r}: {link_path}"
            )
        if (
            os.path.isabs(raw_target)
            or raw_target.startswith("/")
            or PurePosixPath(raw_target).is_absolute()
        ):
            raise BundleSecurityError(
                f"CoW overlay absolute symlink target rejected: {link_path} -> {raw_target!r}"
            )
        first_seg = raw_target.split("/", 1)[0]
        if len(first_seg) >= 2 and first_seg[1] == ":" and first_seg[0].isalpha():
            raise BundleSecurityError(
                f"CoW overlay drive-prefixed symlink target rejected: {link_path} -> {raw_target!r}"
            )
        rel_dir_path = cur_dir.relative_to(real_root)
        rel_parent = "" if rel_dir_path == Path(".") else rel_dir_path.as_posix()
        joined = os.path.join(rel_parent, raw_target) if rel_parent else raw_target
        norm_rel = os.path.normpath(joined)
        if norm_rel == ".." or norm_rel.startswith("../") or os.path.isabs(norm_rel):
            raise BundleSecurityError(
                f"CoW overlay relative symlink escapes tree root {real_root}: "
                f"{link_path} -> {raw_target!r}"
            )
        resolved = os.path.realpath(link_path)
        if not _is_within(resolved, real_root) or not _is_within(resolved, real_boundary):
            raise BundleSecurityError(
                f"CoW overlay symlink {link_path} resolves outside boundary {real_boundary}"
            )

    for dirpath, dirnames, filenames in os.walk(real_root, topdown=True, followlinks=False):
        cur_dir = Path(dirpath)
        kept_dirs: list[str] = []
        for dname in dirnames:
            dp = cur_dir / dname
            if dp.is_symlink():
                _check_symlink(dp, cur_dir)
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs
        for fname in filenames:
            fp = cur_dir / fname
            if fp.is_symlink():
                _check_symlink(fp, cur_dir)


def _remove_partial_dst(dst_dir: Path) -> None:
    if dst_dir.is_symlink():
        try:
            dst_dir.unlink(missing_ok=True)
        except OSError:
            pass
    elif dst_dir.exists():
        if dst_dir.is_dir():
            shutil.rmtree(dst_dir, ignore_errors=True)
        else:
            try:
                dst_dir.unlink(missing_ok=True)
            except OSError:
                pass


def _clone_dir_cow(
    src_dir: Path,
    dst_dir: Path,
    *,
    runner: Callable[..., Any] | None = None,
) -> None:
    """Clone ``src_dir`` to non-existent ``dst_dir`` via APFS ``cp -cR`` with safe fallback."""
    run_fn = runner if runner is not None else subprocess.run

    def _run_cp(cmd: list[str]) -> bool:
        try:
            res = run_fn(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
            )
            return int(getattr(res, "returncode", 1)) == 0
        except OSError:
            return False

    if sys.platform == "darwin":
        if _run_cp(["cp", "-cR", str(src_dir), str(dst_dir)]):
            return
        _remove_partial_dst(dst_dir)

    if _run_cp(["cp", "-a", str(src_dir), str(dst_dir)]):
        return
    _remove_partial_dst(dst_dir)

    shutil.copytree(src_dir, dst_dir, symlinks=False)


def overlay_cow_artifacts(
    base_repo: Path | str,
    target_dir: Path | str,
    *,
    subdirs: Sequence[str] = ("artifacts", "build"),
    runner: Callable[..., Any] | None = None,
) -> list[str]:
    """Clone ``packages/<pkg>/<subdir>`` from ``base_repo`` into ``target_dir`` using APFS CoW.

    Strictly validates that every source directory and nested symlink resolves within
    canonical ``base_repo``, never overwrites an existing target subdirectory, and
    falls back cleanly from ``cp -cR`` to ``cp -a`` / ``shutil.copytree(symlinks=False)``.
    """
    base_raw = Path(base_repo)
    target_raw = Path(target_dir)
    base_root = Path(os.path.realpath(base_raw))
    target_root = Path(os.path.realpath(target_raw))

    if not base_root.exists() or not base_root.is_dir():
        raise ValidationError(f"base_repo does not exist or is not a directory: {base_repo}")
    if not target_root.exists() or not target_root.is_dir():
        raise ValidationError(f"target_dir does not exist or is not a directory: {target_dir}")

    validated_subdirs = [_validate_safe_segment(str(s), "cow subdir") for s in subdirs]
    if not validated_subdirs:
        return []

    packages_dir = base_root / "packages"
    if packages_dir.is_symlink():
        if not _is_within(os.path.realpath(packages_dir), base_root):
            raise BundleSecurityError(
                f"CoW overlay packages directory symlink escapes base_repo: {packages_dir}"
            )
    if not packages_dir.exists() or not packages_dir.is_dir():
        return []

    cloned: list[str] = []
    for pkg_entry in sorted(packages_dir.iterdir(), key=lambda p: p.name):
        if pkg_entry.name.startswith("."):
            continue
        pkg_name = _validate_safe_segment(pkg_entry.name, "package")
        if pkg_entry.is_symlink():
            if not _is_within(os.path.realpath(pkg_entry), base_root):
                raise BundleSecurityError(
                    f"CoW overlay package symlink {pkg_entry} escapes base_repo {base_root}"
                )
        if not pkg_entry.is_dir():
            continue

        for subdir in validated_subdirs:
            src_cand = pkg_entry / subdir
            if not src_cand.exists() and not src_cand.is_symlink():
                continue

            real_src = Path(os.path.realpath(src_cand))
            if not _is_within(real_src, base_root):
                raise BundleSecurityError(
                    f"CoW overlay source {src_cand} escapes base_repo {base_root}"
                )
            if not real_src.exists() or not real_src.is_dir():
                continue

            _audit_tree_within_boundary(real_src, real_src)

            dst_packages = target_root / "packages"
            dst_pkg = dst_packages / pkg_name
            dst_dir = dst_pkg / subdir
            for prefix in (dst_packages, dst_pkg, dst_dir):
                if prefix.is_symlink():
                    raise BundleSecurityError(
                        f"CoW overlay destination traverses symlink: {prefix}"
                    )
                if not _is_within(os.path.realpath(prefix), target_root):
                    raise BundleSecurityError(
                        f"CoW overlay destination escapes target_dir: {prefix}"
                    )

            if dst_dir.exists():
                continue

            dst_pkg.mkdir(parents=True, exist_ok=True)
            try:
                _clone_dir_cow(real_src, dst_dir, runner=runner)
                if dst_dir.is_symlink():
                    raise BundleSecurityError(
                        f"CoW overlay destination became symlink after clone: {dst_dir}"
                    )
                real_dst = Path(os.path.realpath(dst_dir))
                if not _is_within(real_dst, target_root):
                    raise BundleSecurityError(
                        f"CoW overlay destination escapes target_dir after clone: {dst_dir}"
                    )
                _audit_tree_within_boundary(real_dst, target_root)
            except Exception:
                _remove_partial_dst(dst_dir)
                raise
            cloned.append(f"packages/{pkg_name}/{subdir}")

    return sorted(cloned)


def compute_file_sha256(path: Path | str, *, chunk_size: int = _SHA256_CHUNK_BYTES) -> str:
    """Stream a file in fixed chunks and return its lowercase SHA-256 hex digest."""
    h = hashlib.sha256()
    step = max(4096, int(chunk_size))
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(step)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_artifact_sha256_manifest(
    workdir: Path | str,
    patterns: Sequence[str],
) -> dict[str, str]:
    """Match artifact globs strictly inside ``workdir`` and compute a ``{rel_posix: sha256}`` map."""
    entries = _collect_artifact_files(Path(workdir), patterns)
    return {rel_posix: compute_file_sha256(full_path) for rel_posix, full_path in entries}


def _normalize_expected_sha256_map(
    expected_sha256: Mapping[str, str],
) -> dict[str, str]:
    if not isinstance(expected_sha256, Mapping):
        raise ValidationError("expected_sha256 must be a mapping of relative path to sha256 hex")
    normalized: dict[str, str] = {}
    for raw_key, raw_digest in expected_sha256.items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise BundleSecurityError(f"invalid expected_sha256 key: {raw_key!r}")
        norm_rel = _normalize_archive_path(raw_key)
        if not norm_rel:
            raise BundleSecurityError(f"empty normalized expected_sha256 path: {raw_key!r}")
        if not isinstance(raw_digest, str):
            raise ValidationError(f"sha256 digest for {raw_key!r} must be a hex string")
        digest = raw_digest.strip().lower()
        if not _SHA256_HEX_RE.match(digest):
            raise ValidationError(
                f"invalid SHA-256 hex digest for {raw_key!r}: {raw_digest!r}"
            )
        normalized[norm_rel] = digest
    return normalized


def verify_sha256_manifest(
    local_dest: Path | str,
    expected_sha256: Mapping[str, str],
) -> dict[str, str]:
    """Verify every file in ``expected_sha256`` exists under ``local_dest`` with matching SHA-256."""
    norm_expected = _normalize_expected_sha256_map(expected_sha256)
    dest_root = Path(os.path.realpath(local_dest))
    if not dest_root.exists() or not dest_root.is_dir():
        raise ValidationError(f"local_dest does not exist or is not a directory: {local_dest}")

    verified: dict[str, str] = {}
    for rel_posix, expected_hex in sorted(norm_expected.items()):
        target = dest_root / rel_posix
        if target.is_symlink():
            raise BundleSecurityError(
                f"refusing to verify symlinked artifact under local_dest: {rel_posix!r}"
            )
        real_target = Path(os.path.realpath(target))
        if not _is_within(real_target, dest_root):
            raise BundleSecurityError(
                f"artifact path resolves outside local_dest: {rel_posix!r}"
            )
        if not real_target.is_file():
            raise BundleSecurityError(
                f"expected artifact file missing after rsync pull: {rel_posix!r}"
            )
        actual_hex = compute_file_sha256(real_target)
        if actual_hex != expected_hex:
            raise BundleSecurityError(
                f"artifact SHA-256 mismatch for {rel_posix!r}: "
                f"expected {expected_hex}, got {actual_hex}"
            )
        verified[rel_posix] = actual_hex
    return verified


def _rsync_supports_protect_args(rsync_bin: str = "rsync") -> bool:
    """Probe once per binary path whether ``rsync --help`` advertises ``--protect-args``."""
    resolved_bin = shutil.which(rsync_bin) or rsync_bin
    with _RSYNC_PROBE_LOCK:
        cached = _RSYNC_PROTECT_ARGS_CACHE.get(resolved_bin)
        if cached is not None:
            return cached
    try:
        res = subprocess.run(
            [resolved_bin, "--help"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    combined = f"{res.stdout or ''}\n{res.stderr or ''}"
    supported = "--protect-args" in combined
    with _RSYNC_PROBE_LOCK:
        _RSYNC_PROTECT_ARGS_CACHE[resolved_bin] = supported
    return supported


def _validate_remote_host(remote_host: str) -> str:
    if not isinstance(remote_host, str) or not remote_host.strip():
        raise ValidationError("remote_host must be a non-empty string")
    spec = remote_host.strip()
    if spec != remote_host or any(ch in spec for ch in ("\r", "\n", "\x00")):
        raise BundleSecurityError(f"invalid remote_host: {remote_host!r}")
    if spec.count("@") > 1:
        raise BundleSecurityError(f"multiple '@' rejected in remote_host: {remote_host!r}")

    if "@" in spec:
        user, host_part = spec.split("@", 1)
        if not user or not host_part:
            raise BundleSecurityError(f"empty user or host in remote_host: {remote_host!r}")
        if not _SAFE_REMOTE_USER_RE.match(user):
            raise BundleSecurityError(f"unsafe remote user rejected in remote_host: {remote_host!r}")
    else:
        host_part = spec

    if host_part.startswith("[") or host_part.endswith("]"):
        if not (host_part.startswith("[") and host_part.endswith("]")):
            raise BundleSecurityError(f"malformed bracketed host in remote_host: {remote_host!r}")
        inner_ip = host_part[1:-1]
        if not inner_ip or "%" in inner_ip:
            raise BundleSecurityError(f"invalid IPv6 host in remote_host: {remote_host!r}")
        try:
            ipaddress.IPv6Address(inner_ip)
        except ValueError as exc:
            raise BundleSecurityError(
                f"invalid IPv6 literal in remote_host: {remote_host!r}"
            ) from exc
    else:
        if host_part.startswith("-") or ":" in host_part:
            raise BundleSecurityError(f"unsafe remote_host rejected: {remote_host!r}")
        if not _SAFE_REMOTE_HOSTNAME_RE.match(host_part):
            raise BundleSecurityError(f"unsafe remote_host rejected: {remote_host!r}")

    return spec


def _validate_remote_path(remote_path: str) -> str:
    if not isinstance(remote_path, str) or not remote_path.strip():
        raise ValidationError("remote_paths entries must be non-empty strings")
    if remote_path != remote_path.strip() or any(ch in remote_path for ch in ("\r", "\n", "\x00")):
        raise BundleSecurityError(f"invalid characters rejected in remote path: {remote_path!r}")
    if remote_path.startswith("-"):
        raise BundleSecurityError(f"option-like remote path rejected: {remote_path!r}")
    if not _SAFE_REMOTE_PATH_RE.match(remote_path):
        raise BundleSecurityError(
            f"shell-unsafe character rejected in remote path: {remote_path!r}"
        )
    parts = PurePosixPath(remote_path).parts
    if ".." in parts:
        raise BundleSecurityError(f"path traversal '..' rejected in remote path: {remote_path!r}")
    if not any(part not in ("/", ".", "") for part in parts):
        raise BundleSecurityError(f"unsafe root/empty remote path rejected: {remote_path!r}")
    return remote_path


def _validate_local_dest(local_dest: Path | str) -> Path:
    raw = os.fspath(local_dest)
    if isinstance(raw, bytes):
        raw = os.fsdecode(raw)
    if not isinstance(raw, str) or not raw.strip():
        raise ValidationError("local_dest must be a non-empty path")
    if any(ch in raw for ch in ("\r", "\n", "\x00")):
        raise BundleSecurityError(f"control character rejected in local_dest: {raw!r}")
    if ".." in PurePosixPath(raw.replace("\\", "/")).parts:
        raise BundleSecurityError(f"path traversal '..' rejected in local_dest: {raw!r}")
    dest_path = Path(raw)
    if dest_path.is_symlink():
        raise BundleSecurityError(f"symlinked local_dest rejected: {raw!r}")
    resolved = Path(os.path.realpath(dest_path))
    if resolved == resolved.parent:
        raise BundleSecurityError(f"filesystem root rejected as local_dest: {raw!r}")
    return resolved


def _scan_local_files_sha256(
    dest_root: Path,
    *,
    reject_symlinks: bool = False,
) -> dict[str, str]:
    """Compute SHA-256 for every regular file under ``dest_root`` with strict symlink/type checks."""
    hashes: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(dest_root, topdown=True, followlinks=False):
        cur_dir = Path(dirpath)
        dirnames.sort()
        filenames.sort()
        kept_dirs: list[str] = []
        for dname in dirnames:
            dp = cur_dir / dname
            if dp.is_symlink():
                if reject_symlinks:
                    raise BundleSecurityError(
                        f"symlink directory rejected in pulled artifacts: {dp}"
                    )
                if not _is_within(os.path.realpath(dp), dest_root):
                    raise BundleSecurityError(
                        f"pulled symlink directory escapes local_dest: {dp}"
                    )
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs
        for fname in filenames:
            fp = cur_dir / fname
            if fp.is_symlink():
                if reject_symlinks:
                    raise BundleSecurityError(
                        f"symlink file rejected in pulled artifacts: {fp}"
                    )
                if not _is_within(os.path.realpath(fp), dest_root):
                    raise BundleSecurityError(
                        f"pulled symlink file escapes local_dest: {fp}"
                    )
                continue
            try:
                st = os.lstat(fp)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                rel_posix = fp.relative_to(dest_root).as_posix()
                hashes[rel_posix] = compute_file_sha256(fp)
            elif reject_symlinks:
                raise BundleSecurityError(
                    f"non-regular special file rejected in pulled artifacts: {fp}"
                )
    return hashes


def _build_rsync_base_argv(*, rsync_bin: str = "rsync") -> list[str]:
    argv = [
        rsync_bin,
        "-rt",
        "--no-links",
        "--no-devices",
        "--no-specials",
        "--partial",
    ]
    if _rsync_supports_protect_args(rsync_bin):
        argv.append("--protect-args")
    return argv


def _plan_nested_rsync_transfers(
    validated_remote_paths: Sequence[str],
    norm_expected: Mapping[str, str] | None,
    remote_root: str | None,
) -> tuple[str, list[str], str | None, list[tuple[str, str]]]:
    """Resolve transfer strategy preserving nested relative paths when present.

    Returns ``(mode, delete_targets, files_from_root, items)`` where:
    - ``mode == "files_from"``: single rsync with ``--files-from=-`` from ``files_from_root/``,
      ``items`` holds ``[(rel_posix, full_remote_path), ...]``.
    - ``mode == "per_subdir"``: individual pulls per ``(remote_path, rel_parent_posix)`` into
      corresponding staged subdirectories.
    - ``mode == "direct"``: standard single rsync pulling ``validated_remote_paths`` directly.
    """
    if remote_root is not None:
        valid_root = _validate_remote_path(remote_root)
        root_clean = valid_root.rstrip("/")
        rel_items: list[tuple[str, str]] = []
        delete_targets: list[str] = []
        for rp in validated_remote_paths:
            if rp.startswith(root_clean + "/"):
                raw_rel = rp[len(root_clean) + 1 :]
            elif not rp.startswith("/"):
                raw_rel = rp
            else:
                raise BundleSecurityError(
                    f"remote path {rp!r} is outside remote_root {remote_root!r}"
                )
            norm_rel = _normalize_archive_path(raw_rel)
            if not norm_rel:
                raise BundleSecurityError(f"empty relative remote path for {rp!r}")
            full_path = f"{root_clean}/{norm_rel}"
            rel_items.append((norm_rel, full_path))
            delete_targets.append(full_path)
        return "files_from", delete_targets, root_clean, rel_items

    if norm_expected and any("/" in k for k in norm_expected):
        nested_keys_desc = sorted(norm_expected.keys(), key=len, reverse=True)
        matched_pairs: list[tuple[str, str, str]] = []  # (prefix, rel_key, remote_path)
        all_matched = True
        for rp in validated_remote_paths:
            if rp.endswith("/"):
                all_matched = False
                break
            hit: tuple[str, str] | None = None
            for exp_key in nested_keys_desc:
                suffix = "/" + exp_key
                if rp.endswith(suffix):
                    prefix = rp[: -len(suffix)]
                    if prefix:
                        hit = (prefix, exp_key)
                        break
            if hit is None:
                all_matched = False
                break
            matched_pairs.append((hit[0], hit[1], rp))

        if all_matched and matched_pairs:
            prefixes = {p for p, _, _ in matched_pairs}
            if len(prefixes) == 1:
                common_root = next(iter(prefixes))
                try:
                    _validate_remote_path(common_root)
                except (ValidationError, BundleSecurityError):
                    common_root = ""
                if common_root:
                    return (
                        "files_from",
                        list(validated_remote_paths),
                        common_root,
                        [(rel_k, rp) for _, rel_k, rp in matched_pairs],
                    )
            per_sub: list[tuple[str, str]] = []
            for _, rel_k, rp in matched_pairs:
                parent_rel = os.path.dirname(rel_k)
                per_sub.append((rp, parent_rel))
            return "per_subdir", list(validated_remote_paths), None, per_sub

    return "direct", list(validated_remote_paths), None, []


def _promote_staged_files(
    staging_dir: Path,
    dest_root: Path,
    raw_dest: Path,
    rel_paths: Sequence[str],
) -> None:
    """Atomically promote verified staged files into ``dest_root`` with symlink checks."""
    if raw_dest.is_symlink():
        raise BundleSecurityError(f"symlinked local_dest rejected: {raw_dest}")
    dest_root.mkdir(parents=True, exist_ok=True)
    if Path(os.path.realpath(dest_root)) != dest_root:
        raise BundleSecurityError(f"local_dest canonical path changed during staging: {dest_root}")

    for rel_posix in rel_paths:
        src_file = staging_dir / rel_posix
        dst_file = dest_root / rel_posix
        parts = PurePosixPath(rel_posix).parts
        cur = dest_root
        for part in parts[:-1]:
            cur = cur / part
            if cur.is_symlink():
                raise BundleSecurityError(
                    f"refusing to promote artifact across symlinked directory: {cur}"
                )
            if not _is_within(os.path.realpath(cur), dest_root):
                raise BundleSecurityError(
                    f"artifact promotion parent escapes local_dest: {cur}"
                )
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        if dst_file.is_symlink():
            raise BundleSecurityError(
                f"refusing to overwrite symlinked artifact destination: {dst_file}"
            )
        if dst_file.exists() and dst_file.is_dir():
            raise BundleSecurityError(
                f"refusing to overwrite directory with artifact file: {dst_file}"
            )
        if not _is_within(os.path.realpath(dst_file.parent), dest_root):
            raise BundleSecurityError(
                f"artifact destination resolves outside local_dest: {dst_file}"
            )
        os.replace(src_file, dst_file)


def pull_artifacts_rsync(
    remote_host: str,
    remote_paths: Sequence[str],
    local_dest: Path | str,
    *,
    expected_sha256: Mapping[str, str] | None = None,
    remote_root: str | None = None,
    delete_remote: bool = False,
    timeout_sec: float = 300.0,
    runner: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Pull large (> 20 MiB) artifacts via ``rsync`` over SSH with atomic staging and SHA-256 verification.

    Never uses ``shell=True``. Validates ``remote_host``, ``remote_paths``, and ``local_dest``
    against option injection, rsync-daemon downgrade, shell metacharacters, and ``..`` traversal.
    Pulls into a fresh sibling staging directory, audits symlink/file-type containment and every
    entry in ``expected_sha256`` BEFORE promoting verified files into ``local_dest``, removes the
    staging directory unconditionally on exit, and only deletes remote paths when
    ``delete_remote=True`` AND verification + promotion succeed.
    """
    host = _validate_remote_host(remote_host)
    if (
        not isinstance(remote_paths, Sequence)
        or isinstance(remote_paths, (str, bytes))
        or len(remote_paths) == 0
    ):
        raise ValidationError("remote_paths must be a non-empty sequence of path strings")
    validated_remote_paths = [_validate_remote_path(rp) for rp in remote_paths]

    if (
        isinstance(timeout_sec, bool)
        or not isinstance(timeout_sec, (int, float))
        or not math.isfinite(float(timeout_sec))
        or float(timeout_sec) <= 0.0
    ):
        raise ValidationError(f"timeout_sec must be a finite number > 0, got {timeout_sec!r}")
    eff_timeout = float(timeout_sec)

    norm_expected: dict[str, str] | None = None
    if expected_sha256 is not None:
        norm_expected = _normalize_expected_sha256_map(expected_sha256)
    if delete_remote and not norm_expected:
        raise ValidationError(
            "delete_remote=True requires a non-empty expected_sha256 manifest for fail-closed verification"
        )

    raw_dest_path = Path(os.fsdecode(os.fspath(local_dest)))
    dest_root = _validate_local_dest(local_dest)
    transfer_mode, delete_targets, files_from_root, transfer_items = _plan_nested_rsync_transfers(
        validated_remote_paths,
        norm_expected,
        remote_root,
    )

    dest_root.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{dest_root.name}.fw-stage-",
            dir=str(dest_root.parent),
        )
    )
    run_fn = runner if runner is not None else subprocess.run
    base_rsync = _build_rsync_base_argv()

    def _exec_rsync(cmd: list[str], *, files_from_input: str | None = None) -> None:
        run_kwargs: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": eff_timeout,
            "check": False,
        }
        if files_from_input is not None:
            run_kwargs["input"] = files_from_input
        else:
            run_kwargs["stdin"] = subprocess.DEVNULL
        try:
            res = run_fn(cmd, **run_kwargs)
        except subprocess.TimeoutExpired as exc:
            raise ArtifactSyncError(
                f"rsync pull from {host} timed out after {eff_timeout:.1f}s"
            ) from exc
        except OSError as exc:
            raise ArtifactSyncError(f"failed to invoke rsync: {exc}") from exc
        rc = int(getattr(res, "returncode", 1))
        if rc != 0:
            err_out = str(getattr(res, "stderr", "") or getattr(res, "stdout", "") or "").strip()
            snippet = f": {err_out[:300]}" if err_out else ""
            raise ArtifactSyncError(f"rsync pull from {host} failed (exit={rc}){snippet}")

    try:
        if transfer_mode == "files_from" and files_from_root is not None:
            rel_payload = "\n".join(rel for rel, _ in transfer_items) + "\n"
            rsync_cmd = [
                *base_rsync,
                "--files-from=-",
                "-e",
                _RSYNC_SSH_KEEPALIVE_CMD,
                "--",
                f"{host}:{files_from_root}/",
                f"{staging_dir}{os.sep}",
            ]
            _exec_rsync(rsync_cmd, files_from_input=rel_payload)
        elif transfer_mode == "per_subdir":
            for rp, parent_rel in transfer_items:
                sub_stage = staging_dir / parent_rel if parent_rel else staging_dir
                sub_stage.mkdir(parents=True, exist_ok=True)
                rsync_cmd = [
                    *base_rsync,
                    "-e",
                    _RSYNC_SSH_KEEPALIVE_CMD,
                    "--",
                    f"{host}:{rp}",
                    f"{sub_stage}{os.sep}",
                ]
                _exec_rsync(rsync_cmd)
        else:
            rsync_cmd = [
                *base_rsync,
                "-e",
                _RSYNC_SSH_KEEPALIVE_CMD,
                "--",
                *[f"{host}:{rp}" for rp in validated_remote_paths],
                f"{staging_dir}{os.sep}",
            ]
            _exec_rsync(rsync_cmd)

        actual_hashes = _scan_local_files_sha256(staging_dir, reject_symlinks=True)

        if norm_expected is not None:
            for rel_posix, expected_hex in sorted(norm_expected.items()):
                actual_hex = actual_hashes.get(rel_posix)
                if actual_hex is None:
                    raise BundleSecurityError(
                        f"expected pulled artifact missing in staging dir for {dest_root}: "
                        f"{rel_posix!r}"
                    )
                if actual_hex != expected_hex:
                    raise BundleSecurityError(
                        f"artifact SHA-256 mismatch for {rel_posix!r}: "
                        f"expected {expected_hex}, got {actual_hex}"
                    )

        _promote_staged_files(
            staging_dir,
            dest_root,
            raw_dest_path,
            sorted(actual_hashes.keys()),
        )
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)

    deleted_remote = False
    if delete_remote:
        quoted_paths = " ".join(shlex.quote(rp) for rp in delete_targets)
        ssh_rm_cmd = [
            "ssh",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "BatchMode=yes",
            "--",
            host,
            f"rm -rf -- {quoted_paths}",
        ]
        try:
            rm_res = run_fn(
                ssh_rm_cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=min(eff_timeout, 60.0),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ArtifactSyncError(
                f"remote artifact cleanup on {host} timed out"
            ) from exc
        except OSError as exc:
            raise ArtifactSyncError(f"failed to invoke ssh for remote cleanup: {exc}") from exc
        rm_rc = int(getattr(rm_res, "returncode", 1))
        if rm_rc != 0:
            rm_err = str(
                getattr(rm_res, "stderr", "") or getattr(rm_res, "stdout", "") or ""
            ).strip()
            snippet = f": {rm_err[:300]}" if rm_err else ""
            raise ArtifactSyncError(
                f"remote artifact cleanup on {host} failed (exit={rm_rc}){snippet}"
            )
        deleted_remote = True

    return {
        "ok": True,
        "remote_host": host,
        "remote_paths": list(delete_targets),
        "local_dest": str(dest_root),
        "files": sorted(actual_hashes.keys()),
        "sha256": actual_hashes,
        "verified": norm_expected is not None,
        "deleted_remote": deleted_remote,
    }


class RsyncArtifactSyncer:
    """Thin out-of-band ``rsync`` + SHA-256 verifier for large (> 20 MiB) artifacts."""

    def __init__(
        self,
        remote_host: str,
        *,
        timeout_sec: float = 300.0,
        delete_remote: bool = False,
        runner: Callable[..., Any] | None = None,
    ) -> None:
        self.remote_host = _validate_remote_host(remote_host)
        self.timeout_sec = float(timeout_sec)
        self.delete_remote = bool(delete_remote)
        self.runner = runner

    def build_manifest(self, workdir: Path | str, patterns: Sequence[str]) -> dict[str, str]:
        return build_artifact_sha256_manifest(workdir, patterns)

    def verify_manifest(
        self,
        local_dest: Path | str,
        expected_sha256: Mapping[str, str],
    ) -> dict[str, str]:
        return verify_sha256_manifest(local_dest, expected_sha256)

    def pull(
        self,
        remote_paths: Sequence[str],
        local_dest: Path | str,
        *,
        expected_sha256: Mapping[str, str] | None = None,
        remote_root: str | None = None,
        delete_remote: bool | None = None,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        return pull_artifacts_rsync(
            self.remote_host,
            remote_paths,
            local_dest,
            expected_sha256=expected_sha256,
            remote_root=remote_root,
            delete_remote=self.delete_remote if delete_remote is None else bool(delete_remote),
            timeout_sec=self.timeout_sec if timeout_sec is None else float(timeout_sec),
            runner=self.runner,
        )


# ---------------------------------------------------------------------------
# Concrete Syncers & Factory
# ---------------------------------------------------------------------------


class LocalCwdSyncer:
    """Zero-copy syncer for ``sync_mode="none"`` (runs directly in canonical ``job.cwd``)."""

    def __init__(
        self,
        *,
        max_artifact_bytes: int = MAX_ARTIFACT_BYTES,
        max_uncompressed_bytes: int = MAX_UNCOMPRESSED_BYTES,
        max_members: int = MAX_BUNDLE_MEMBERS,
    ) -> None:
        self.max_artifact_bytes = max_artifact_bytes
        self.max_uncompressed_bytes = max_uncompressed_bytes
        self.max_members = max_members

    def prepare_submit(
        self,
        source_dir: Path,
        client: CoordinatorClient,
        *,
        include_globs: Sequence[str] = (),
        exclude_globs: Sequence[str] = (),
        extra_includes: Sequence[str] = (),
    ) -> str | None:
        del source_dir, client, include_globs, exclude_globs, extra_includes
        return None

    def materialize_for_job(
        self,
        job: JobRecord,
        client: CoordinatorClient,
        work_root: Path,
    ) -> Path:
        del client, work_root
        raw_cwd = job.cwd or os.getcwd()
        resolved = Path(os.path.realpath(raw_cwd))
        if not resolved.exists() or not resolved.is_dir():
            raise ValidationError(f"job cwd does not exist or is not a directory: {raw_cwd}")
        return resolved

    def collect_artifacts(
        self,
        job: JobRecord,
        workdir: Path,
        client: CoordinatorClient,
        *,
        node_id: str,
        fencing_token: int,
    ) -> list[str]:
        return _collect_and_upload_artifacts(
            job,
            workdir,
            client,
            node_id=node_id,
            fencing_token=fencing_token,
            max_artifact_bytes=self.max_artifact_bytes,
            max_uncompressed_bytes=self.max_uncompressed_bytes,
            max_members=self.max_members,
        )

    def download_artifacts(
        self,
        job: JobRecord,
        dest_dir: Path,
        client: CoordinatorClient,
    ) -> list[Path]:
        return _download_job_artifacts(
            job,
            dest_dir,
            client,
            max_artifact_bytes=self.max_artifact_bytes,
            max_uncompressed_bytes=self.max_uncompressed_bytes,
            max_members=self.max_members,
        )

    def cleanup_workdir(self, job: JobRecord, workdir: Path) -> None:
        # Never delete a user's real local working directory.
        del job, workdir


class HttpBundleSyncer:
    """Bounded HTTP tar.gz bundle syncer for ``sync_mode="bundle"``."""

    def __init__(
        self,
        *,
        max_bundle_bytes: int = MAX_BUNDLE_BYTES,
        max_artifact_bytes: int = MAX_ARTIFACT_BYTES,
        max_uncompressed_bytes: int = MAX_UNCOMPRESSED_BYTES,
        max_members: int = MAX_BUNDLE_MEMBERS,
        default_excludes: Sequence[str] = DEFAULT_BUNDLE_EXCLUDES,
        base_repo_dir: Path | str | None = None,
        cow_subdirs: Sequence[str] = ("artifacts", "build"),
        cow_runner: Callable[..., Any] | None = None,
    ) -> None:
        self.max_bundle_bytes = max_bundle_bytes
        self.max_artifact_bytes = max_artifact_bytes
        self.max_uncompressed_bytes = max_uncompressed_bytes
        self.max_members = max_members
        self.default_excludes = tuple(default_excludes)
        self.base_repo_dir: Path | None = (
            Path(base_repo_dir) if base_repo_dir is not None else None
        )
        self.cow_subdirs = tuple(str(s) for s in cow_subdirs)
        self.cow_runner = cow_runner
        self._workdirs_lock = threading.Lock()
        self._materialized_workdirs: set[str] = set()

    def prepare_submit(
        self,
        source_dir: Path,
        client: CoordinatorClient,
        *,
        include_globs: Sequence[str] = (),
        exclude_globs: Sequence[str] = (),
        extra_includes: Sequence[str] = (),
    ) -> str | None:
        data, sha256 = pack_bundle(
            source_dir,
            include_globs=include_globs,
            exclude_globs=exclude_globs,
            extra_includes=extra_includes,
            default_excludes=self.default_excludes,
            max_compressed_bytes=self.max_bundle_bytes,
            max_uncompressed_bytes=self.max_uncompressed_bytes,
            max_members=self.max_members,
        )
        resp = client.upload_bundle(data, sha256=sha256)
        bundle_id = resp.get("bundle_id") if isinstance(resp, dict) else None
        return str(bundle_id or sha256)

    def materialize_for_job(
        self,
        job: JobRecord,
        client: CoordinatorClient,
        work_root: Path,
    ) -> Path:
        if not job.bundle_id:
            raise ValidationError(
                f"job {job.job_id!r} has sync_mode='bundle' without a bundle_id"
            )
        safe_job_id = _validate_safe_segment(job.job_id, "job_id")
        root_real = Path(os.path.realpath(work_root))
        workdir = root_real / f"{safe_job_id}_{int(job.fencing_token)}"
        if not _is_within(workdir, root_real):
            raise BundleSecurityError(f"materialized workdir escapes work_root: {workdir}")

        # Download and verify integrity BEFORE creating any workdir on disk.
        data = client.download_bundle(job.bundle_id)
        if _SHA256_HEX_RE.match(job.bundle_id):
            actual_sha = hashlib.sha256(data).hexdigest()
            if actual_sha != job.bundle_id:
                raise BundleSecurityError(
                    f"bundle SHA-256 mismatch: expected {job.bundle_id}, got {actual_sha}"
                )

        root_real.mkdir(parents=True, exist_ok=True)
        if workdir.is_symlink():
            raise BundleSecurityError(
                f"refusing to materialize bundle over symlinked workdir: {workdir}"
            )
        if workdir.exists():
            if workdir.is_dir():
                shutil.rmtree(workdir)
            else:
                workdir.unlink()

        workdir.mkdir(parents=True, mode=0o700, exist_ok=False)
        try:
            unpack_bundle(
                data,
                workdir,
                max_compressed_bytes=self.max_bundle_bytes,
                max_uncompressed_bytes=self.max_uncompressed_bytes,
                max_members=self.max_members,
            )
            if bool(getattr(job, "cow_overlay", False)) and self.base_repo_dir is not None:
                overlay_cow_artifacts(
                    self.base_repo_dir,
                    workdir,
                    subdirs=self.cow_subdirs,
                    runner=self.cow_runner,
                )
        except Exception:
            if workdir.is_symlink():
                try:
                    workdir.unlink(missing_ok=True)
                except OSError:
                    pass
            elif workdir.exists():
                shutil.rmtree(workdir, ignore_errors=True)
            raise

        resolved_workdir = os.path.realpath(workdir)
        with self._workdirs_lock:
            self._materialized_workdirs.add(resolved_workdir)
        return Path(resolved_workdir)

    def collect_artifacts(
        self,
        job: JobRecord,
        workdir: Path,
        client: CoordinatorClient,
        *,
        node_id: str,
        fencing_token: int,
    ) -> list[str]:
        return _collect_and_upload_artifacts(
            job,
            workdir,
            client,
            node_id=node_id,
            fencing_token=fencing_token,
            max_artifact_bytes=self.max_artifact_bytes,
            max_uncompressed_bytes=self.max_uncompressed_bytes,
            max_members=self.max_members,
        )

    def download_artifacts(
        self,
        job: JobRecord,
        dest_dir: Path,
        client: CoordinatorClient,
    ) -> list[Path]:
        return _download_job_artifacts(
            job,
            dest_dir,
            client,
            max_artifact_bytes=self.max_artifact_bytes,
            max_uncompressed_bytes=self.max_uncompressed_bytes,
            max_members=self.max_members,
        )

    def cleanup_workdir(self, job: JobRecord, workdir: Path) -> None:
        if getattr(job, "sync_mode", None) != "bundle":
            return
        wd_path = Path(workdir)
        if wd_path.is_symlink():
            return

        resolved = Path(os.path.realpath(wd_path))
        resolved_str = str(resolved)

        # Refuse to delete filesystem root/anchor, user home, process cwd, job.cwd, or ancestors.
        protected: set[Path] = {
            Path(resolved.anchor),
            Path(os.path.realpath(Path.home())),
        }
        try:
            protected.add(Path(os.path.realpath(os.getcwd())))
        except OSError:
            pass
        if job.cwd:
            protected.add(Path(os.path.realpath(job.cwd)))
        if any(_is_within(p, resolved) for p in protected):
            return

        with self._workdirs_lock:
            was_materialized = resolved_str in self._materialized_workdirs

        if not was_materialized:
            try:
                safe_job_id = _validate_safe_segment(job.job_id, "job_id")
            except BundleSecurityError:
                return
            expected_name = f"{safe_job_id}_{int(job.fencing_token)}"
            if resolved.name != expected_name:
                return

        if wd_path.is_symlink():
            return
        if resolved.exists() and resolved.is_dir():
            shutil.rmtree(resolved, ignore_errors=True)
        with self._workdirs_lock:
            self._materialized_workdirs.discard(resolved_str)


BundleWorkspaceSyncer = HttpBundleSyncer


def _is_python_executable_name(name: str) -> bool:
    low = name.strip().lower()
    if low in ("python", "python3"):
        return True
    if low.startswith("python3."):
        suffix = low[len("python3.") :]
        return bool(suffix) and all(part.isdigit() for part in suffix.split("."))
    return False


def _is_executable_path(path: Path) -> bool:
    try:
        return path.is_file() and os.access(path, os.X_OK)
    except OSError:
        return False


def _parse_relative_venv_tool(raw_exe: str, workdir: Path) -> str | None:
    """Return ``<tool>`` if ``raw_exe`` is a missing relative ``.venv/bin/<tool>`` path."""
    if not raw_exe or os.path.isabs(raw_exe):
        return None
    if (workdir / raw_exe).exists():
        return None
    norm = raw_exe.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    parts = [p for p in norm.split("/") if p]
    if len(parts) != 3:
        return None
    if parts[0] not in (".venv", "venv") or parts[1] != "bin":
        return None
    tool = parts[2]
    if not tool or tool in (".", ".."):
        return None
    return tool


def discover_bundle_pythonpaths(workdir: Path) -> list[str]:
    """Return deterministic materialized source roots (``packages/*/src``, ``src``) in ``workdir``."""
    src_dirs: list[str] = []
    seen: set[str] = set()
    packages_dir = workdir / "packages"
    if packages_dir.is_dir():
        try:
            children = sorted(packages_dir.iterdir(), key=lambda p: p.name)
        except OSError:
            children = []
        for pkg in children:
            candidate = pkg / "src"
            if candidate.is_dir():
                c_str = str(candidate)
                if c_str not in seen:
                    seen.add(c_str)
                    src_dirs.append(c_str)
    top_src = workdir / "src"
    if top_src.is_dir():
        t_str = str(top_src)
        if t_str not in seen:
            seen.add(t_str)
            src_dirs.append(t_str)
    return src_dirs


def _resolve_venv_bin_tool(base_repo: Path | None, tool: str) -> str | None:
    if base_repo is None:
        return None
    # Keep the un-dereferenced venv symlink path so Python finds pyvenv.cfg & site-packages.
    for venv_name in (".venv", "venv"):
        cand = base_repo / venv_name / "bin" / tool
        if _is_executable_path(cand):
            return str(cand)
    return None


def _resolve_inherited_tool(current_python: str | None, tool: str) -> str | None:
    if not current_python:
        return None
    cur_path = Path(current_python)
    if _is_python_executable_name(tool):
        if _is_executable_path(cur_path):
            return str(cur_path)
    sibling = cur_path.parent / tool
    if _is_executable_path(sibling):
        return str(sibling)
    return None


def resolve_bundle_execution(
    cmd: Sequence[str],
    env: Mapping[str, str],
    *,
    workdir: Path | str | None,
    sync_mode: str,
    python_mode: str = "auto",
    base_repo_dir: Path | str | None = None,
    base_env: Mapping[str, str] | None = None,
    current_python: str | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Resolve Python argv, ``PYTHONPATH``, and ``FAST_ARTIFACTS_ROOT`` for ``--sync bundle``.

    Guarantees:
    - When ``sync_mode != "bundle"`` or ``python_mode == "none"``, returns
      ``(list(cmd), dict(env))`` completely unchanged.
    - Never dereferences ``.venv/bin/<exe>`` symlinks via ``realpath()``, so
      Python preserves ``pyvenv.cfg`` and remote venv ``site-packages``.
    - Prepends materialized ``workdir/packages/*/src`` (and ``workdir/src``)
      ahead of existing ``PYTHONPATH`` so bundled edits shadow remote editable
      ``.pth`` installs.
    - Defaults unset ``FAST_ARTIFACTS_ROOT`` to ``base_repo_dir/artifacts`` when
      that directory exists.
    """
    resolved_cmd = list(cmd)
    resolved_env = dict(env)
    if sync_mode != "bundle" or python_mode == "none" or workdir is None or not resolved_cmd:
        return resolved_cmd, resolved_env

    wd_path = Path(workdir)
    eff_base_repo: Path | None = (
        Path(os.path.realpath(base_repo_dir)) if base_repo_dir is not None else None
    )
    eff_python = current_python if current_python is not None else sys.executable
    eff_base_env = base_env if base_env is not None else {}

    # 1. Resolve cmd[0] according to JobSpec.python_mode.
    raw_exe = resolved_cmd[0]
    venv_tool = _parse_relative_venv_tool(raw_exe, wd_path)
    is_bare_python = (
        venv_tool is None
        and os.sep not in raw_exe
        and "/" not in raw_exe
        and _is_python_executable_name(raw_exe)
    )
    target_tool = venv_tool if venv_tool is not None else (raw_exe if is_bare_python else None)

    if target_tool is not None:
        chosen_prefix: list[str] | None = None
        if python_mode == "uv":
            uv_bin = shutil.which("uv")
            proj_dir: Path | None = None
            if eff_base_repo is not None and (eff_base_repo / "pyproject.toml").is_file():
                proj_dir = eff_base_repo
            elif (wd_path / "pyproject.toml").is_file():
                proj_dir = wd_path
            if uv_bin and proj_dir is not None:
                chosen_prefix = [uv_bin, "run", "--no-sync", "--project", str(proj_dir), target_tool]

        if chosen_prefix is None:
            chosen_exe: str | None = None
            if python_mode in ("auto", "venv", "uv"):
                chosen_exe = (
                    _resolve_venv_bin_tool(eff_base_repo, target_tool)
                    or _resolve_inherited_tool(eff_python, target_tool)
                    or shutil.which(target_tool)
                )
            elif python_mode == "inherit":
                chosen_exe = (
                    _resolve_inherited_tool(eff_python, target_tool)
                    or _resolve_venv_bin_tool(eff_base_repo, target_tool)
                    or shutil.which(target_tool)
                )
            elif python_mode == "system":
                chosen_exe = shutil.which(target_tool) or (
                    eff_python
                    if _is_python_executable_name(target_tool) and eff_python and _is_executable_path(Path(eff_python))
                    else None
                )
            if chosen_exe:
                chosen_prefix = [chosen_exe]

        if chosen_prefix is not None:
            resolved_cmd = [*chosen_prefix, *resolved_cmd[1:]]

    # 2. Prepend materialized workdir/packages/*/src (and workdir/src) to PYTHONPATH.
    bundle_srcs = discover_bundle_pythonpaths(wd_path)
    if bundle_srcs:
        existing_raw = resolved_env.get("PYTHONPATH")
        if existing_raw is None:
            existing_raw = eff_base_env.get("PYTHONPATH", "")
        existing_parts = [p for p in str(existing_raw).split(os.pathsep) if p]
        merged: list[str] = []
        seen_paths: set[str] = set()
        for entry in (*bundle_srcs, *existing_parts):
            if entry not in seen_paths:
                seen_paths.add(entry)
                merged.append(entry)
        resolved_env["PYTHONPATH"] = os.pathsep.join(merged)

    # 3. Default unset FAST_ARTIFACTS_ROOT to base_repo_dir/artifacts if present.
    cur_artifacts = resolved_env.get("FAST_ARTIFACTS_ROOT")
    if cur_artifacts is None:
        cur_artifacts = eff_base_env.get("FAST_ARTIFACTS_ROOT")
    if not (cur_artifacts and str(cur_artifacts).strip()):
        if eff_base_repo is not None:
            cand_artifacts = eff_base_repo / "artifacts"
            if cand_artifacts.is_dir():
                resolved_env["FAST_ARTIFACTS_ROOT"] = str(cand_artifacts)

    return resolved_cmd, resolved_env


def syncer_for_mode(
    sync_mode: str,
    *,
    base_repo_dir: Path | str | None = None,
) -> WorkspaceSyncer:
    """Factory returning the syncer matching ``JobSpec.sync_mode``."""
    if sync_mode == "none":
        return LocalCwdSyncer()
    if sync_mode == "bundle":
        return HttpBundleSyncer(base_repo_dir=base_repo_dir)
    raise ValidationError(f"invalid sync_mode {sync_mode!r}; expected 'none' or 'bundle'")


__all__ = [
    "DEFAULT_BUNDLE_EXCLUDES",
    "DEFAULT_BUNDLE_EXCLUDE_DIRS",
    "DEFAULT_BUNDLE_EXCLUDE_GLOBS",
    "MAX_ARTIFACT_BYTES",
    "MAX_BUNDLE_MEMBERS",
    "MAX_UNCOMPRESSED_BYTES",
    "ArtifactSyncError",
    "BundleSecurityError",
    "BundleTooLargeError",
    "BundleWorkspaceSyncer",
    "HttpBundleSyncer",
    "LocalCwdSyncer",
    "RsyncArtifactSyncer",
    "WorkspaceSyncer",
    "build_artifact_sha256_manifest",
    "compute_file_sha256",
    "discover_bundle_pythonpaths",
    "overlay_cow_artifacts",
    "pack_bundle",
    "pull_artifacts_rsync",
    "resolve_bundle_execution",
    "syncer_for_mode",
    "unpack_bundle",
    "verify_sha256_manifest",
]

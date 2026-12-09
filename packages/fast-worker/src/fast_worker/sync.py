"""Workspace and artifact synchronization for fast-worker.

Pure Python 3.12+ standard library only (zero MLX, numpy, or fast_shared imports).
Provides:
- ``LocalCwdSyncer`` for zero-copy local / shared-filesystem execution (``sync_mode="none"``)
- ``HttpBundleSyncer`` for bounded, deterministic, tar-safe HTTP tar.gz workspace bundles
  (``sync_mode="bundle"``) and bounded artifact collection/download.
"""

from __future__ import annotations

from collections.abc import Sequence
import fnmatch
import gzip
import hashlib
import io
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tarfile
from typing import Protocol, runtime_checkable
import zlib

from .models import JobRecord
from .protocol import CoordinatorClient, MAX_BUNDLE_BYTES, ValidationError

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
    "scratch",
    ".tox",
    ".eggs",
    "dist",
    "build",
    ".fs-wt",
)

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

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


class BundleTooLargeError(ValidationError):
    """Raised when a bundle or artifact archive exceeds compressed/uncompressed/member limits."""

    error_code: str = "bundle_too_large"


class BundleSecurityError(ValidationError):
    """Raised when a bundle or artifact violates path-containment or tar-safety invariants."""

    error_code: str = "bundle_security_error"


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
        if fnmatch.fnmatch(rel_posix, pat) or fnmatch.fnmatch(name, pat):
            return True
        try:
            if PurePosixPath(rel_posix).match(pat):
                return True
        except ValueError:
            continue
    return False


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


class _BoundedDecompressStream(io.RawIOBase):
    """Read-only wrapper that enforces a hard ceiling on total decompressed bytes."""

    def __init__(self, inner: io.BufferedIOBase | gzip.GzipFile, max_bytes: int) -> None:
        self._inner = inner
        self._max_bytes = max_bytes
        self.total_read = 0

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            chunk = self._inner.read(self._max_bytes - self.total_read + 1)
        else:
            chunk = self._inner.read(size)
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


def pack_bundle(
    source_dir: str | Path,
    *,
    include_globs: Sequence[str] = (),
    exclude_globs: Sequence[str] = (),
    default_excludes: Sequence[str] = DEFAULT_BUNDLE_EXCLUDES,
    max_compressed_bytes: int = MAX_BUNDLE_BYTES,
    max_uncompressed_bytes: int = MAX_UNCOMPRESSED_BYTES,
    max_members: int = MAX_BUNDLE_MEMBERS,
) -> tuple[bytes, str]:
    """Pack ``source_dir`` into a deterministic bounded ``.tar.gz`` archive.

    Returns ``(archive_bytes, sha256_hex)``.
    Raises ``BundleTooLargeError`` if compressed, uncompressed, or member caps are exceeded.
    """
    root = Path(os.path.realpath(source_dir))
    if not root.exists() or not root.is_dir():
        raise ValidationError(f"bundle source directory does not exist: {source_dir}")

    excludes = tuple(default_excludes) + tuple(exclude_globs)
    includes = tuple(include_globs)

    # Collect entries deterministically before writing archive.
    entries: list[tuple[str, str, Path, int, str]] = []
    # Tuple fields: (rel_posix, kind['file'|'symlink'], full_path, mode_or_size, link_target)
    total_uncompressed = 0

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
            if _matches_any_pattern(rel_d, dname, excludes):
                continue
            if full_d.is_symlink():
                # Never descend symlinked directories; include as symlink only if strictly in-tree.
                ok, target = _is_safe_in_tree_symlink(full_d, rel_dir_posix, root)
                if ok and _matches_include_patterns(rel_d, dname, includes):
                    entries.append((rel_d, "symlink", full_d, 0o777, target))
                    if len(entries) > max_members:
                        raise BundleTooLargeError(
                            f"bundle exceeds max member limit ({max_members})"
                        )
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in filenames:
            rel_f = f"{rel_dir_posix}/{fname}" if rel_dir_posix else fname
            if _matches_any_pattern(rel_f, fname, excludes):
                continue
            if not _matches_include_patterns(rel_f, fname, includes):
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
                entries.append((rel_f, "symlink", full_f, 0o777, target))
                if len(entries) > max_members:
                    raise BundleTooLargeError(
                        f"bundle exceeds max member limit ({max_members})"
                    )
            elif stat.S_ISREG(st.st_mode):
                total_uncompressed += st.st_size
                if total_uncompressed > max_uncompressed_bytes:
                    raise BundleTooLargeError(
                        f"bundle uncompressed size exceeds {max_uncompressed_bytes} bytes "
                        f"at {rel_f!r}"
                    )
                entries.append((rel_f, "file", full_f, stat.S_IMODE(st.st_mode), ""))
                if len(entries) > max_members:
                    raise BundleTooLargeError(
                        f"bundle exceeds max member limit ({max_members})"
                    )
            else:
                # Skip special files (FIFOs, sockets, block/char devices).
                continue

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
                    raise BundleTooLargeError(
                        f"compressed bundle exceeds {max_compressed_bytes} byte limit"
                    )

    data = buf.getvalue()
    if len(data) > max_compressed_bytes:
        raise BundleTooLargeError(
            f"compressed bundle size {len(data)} exceeds {max_compressed_bytes} byte limit"
        )
    digest = hashlib.sha256(data).hexdigest()
    return data, digest


def _audit_archive_bytes(
    data: bytes,
    dest: Path,
    *,
    max_compressed_bytes: int,
    max_uncompressed_bytes: int,
    max_members: int,
) -> list[str]:
    """Streaming pre-audit of every TarInfo BEFORE any bytes touch the filesystem."""
    if len(data) > max_compressed_bytes:
        raise BundleTooLargeError(
            f"compressed archive size {len(data)} exceeds {max_compressed_bytes} byte limit"
        )

    # Allow header/PAX framing overhead on top of payload cap while still stopping gzip bombs.
    stream_cap = max_uncompressed_bytes + (max_members * 2048) + (2 * 1024 * 1024)
    member_count = 0
    total_uncompressed = 0
    seen_symlinks: set[str] = set()
    extracted_rel_paths: list[str] = []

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

                    # Reject traversing through any previously seen symlink parent component.
                    if norm_rel:
                        parts = norm_rel.split("/")
                        for idx in range(1, len(parts)):
                            prefix = "/".join(parts[:idx])
                            if prefix in seen_symlinks:
                                raise BundleSecurityError(
                                    f"archive member {member.name!r} traverses symlink {prefix!r}"
                                )

                    target_path = dest / norm_rel if norm_rel else dest
                    if not _is_within(os.path.normpath(str(target_path)), dest):
                        raise BundleSecurityError(
                            f"archive member escapes destination: {member.name!r}"
                        )

                    if member.issym():
                        linkname = member.linkname
                        if not linkname or "\x00" in linkname or "\\" in linkname:
                            raise BundleSecurityError(
                                f"invalid symlink target {linkname!r} for {member.name!r}"
                            )
                        if linkname.startswith("/") or PurePosixPath(linkname).is_absolute():
                            raise BundleSecurityError(
                                f"absolute symlink target rejected: {member.name!r} -> {linkname!r}"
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
                        if norm_rel:
                            seen_symlinks.add(norm_rel)
                            extracted_rel_paths.append(norm_rel)
                    elif member.islnk():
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
                        if norm_rel:
                            extracted_rel_paths.append(norm_rel)
                    elif member.isreg() and norm_rel:
                        extracted_rel_paths.append(norm_rel)
    except (BundleTooLargeError, BundleSecurityError):
        raise
    except (tarfile.TarError, gzip.BadGzipFile, EOFError, zlib.error, OSError) as exc:
        raise BundleSecurityError(f"invalid or corrupt tar.gz archive: {exc}") from exc

    return extracted_rel_paths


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
    extracted_rel_paths = _audit_archive_bytes(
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
            out_path.write_bytes(data)
            written.append(out_path)

    return written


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
    ) -> str | None:
        del source_dir, client, include_globs, exclude_globs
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
    ) -> None:
        self.max_bundle_bytes = max_bundle_bytes
        self.max_artifact_bytes = max_artifact_bytes
        self.max_uncompressed_bytes = max_uncompressed_bytes
        self.max_members = max_members
        self.default_excludes = tuple(default_excludes)

    def prepare_submit(
        self,
        source_dir: Path,
        client: CoordinatorClient,
        *,
        include_globs: Sequence[str] = (),
        exclude_globs: Sequence[str] = (),
    ) -> str | None:
        data, sha256 = pack_bundle(
            source_dir,
            include_globs=include_globs,
            exclude_globs=exclude_globs,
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
        root_real.mkdir(parents=True, exist_ok=True)

        workdir = root_real / f"{safe_job_id}_{int(job.fencing_token)}"
        if not _is_within(workdir, root_real):
            raise BundleSecurityError(f"materialized workdir escapes work_root: {workdir}")
        if workdir.exists():
            shutil.rmtree(workdir)
        workdir.mkdir(parents=True, mode=0o700, exist_ok=True)

        data = client.download_bundle(job.bundle_id)
        if _SHA256_HEX_RE.match(job.bundle_id):
            actual_sha = hashlib.sha256(data).hexdigest()
            if actual_sha != job.bundle_id:
                shutil.rmtree(workdir, ignore_errors=True)
                raise BundleSecurityError(
                    f"bundle SHA-256 mismatch: expected {job.bundle_id}, got {actual_sha}"
                )

        try:
            unpack_bundle(
                data,
                workdir,
                max_compressed_bytes=self.max_bundle_bytes,
                max_uncompressed_bytes=self.max_uncompressed_bytes,
                max_members=self.max_members,
            )
        except Exception:
            shutil.rmtree(workdir, ignore_errors=True)
            raise
        return workdir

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
        del job
        resolved = Path(os.path.realpath(workdir))
        # Refuse to delete filesystem root or user home directory.
        home_real = Path(os.path.realpath(Path.home()))
        if resolved == Path(resolved.anchor) or resolved == home_real:
            return
        if resolved.exists() and resolved.is_dir():
            shutil.rmtree(resolved, ignore_errors=True)


def syncer_for_mode(sync_mode: str) -> WorkspaceSyncer:
    """Factory returning the syncer matching ``JobSpec.sync_mode``."""
    if sync_mode == "none":
        return LocalCwdSyncer()
    if sync_mode == "bundle":
        return HttpBundleSyncer()
    raise ValidationError(f"invalid sync_mode {sync_mode!r}; expected 'none' or 'bundle'")


__all__ = [
    "DEFAULT_BUNDLE_EXCLUDES",
    "DEFAULT_BUNDLE_EXCLUDE_DIRS",
    "DEFAULT_BUNDLE_EXCLUDE_GLOBS",
    "MAX_ARTIFACT_BYTES",
    "MAX_BUNDLE_MEMBERS",
    "MAX_UNCOMPRESSED_BYTES",
    "BundleSecurityError",
    "BundleTooLargeError",
    "HttpBundleSyncer",
    "LocalCwdSyncer",
    "WorkspaceSyncer",
    "pack_bundle",
    "syncer_for_mode",
    "unpack_bundle",
]

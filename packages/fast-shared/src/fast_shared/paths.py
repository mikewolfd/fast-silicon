"""Shared repository root and cache directory resolution helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

_WEIGHT_ARTIFACT_SUBDIRS: tuple[str, ...] = (
    "weights",
    "models",
    "hf_model",
    "kev_08b",
    "laya_typed",
)
_AUX_ARTIFACT_SUBDIRS: tuple[str, ...] = (
    "tokenizer",
    "vocab",
)
_IGNORED_ARTIFACT_NAMES: frozenset[str] = frozenset({".DS_Store", ".gitkeep"})
_COREML_BUNDLE_SUFFIXES: tuple[str, ...] = (".mlmodelc", ".mlpackage")


def _safe_is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _safe_exists(path: Path) -> bool:
    try:
        return path.exists()
    except OSError:
        return False


def _is_coreml_bundle_dir(path: Path) -> bool:
    """Return True only for a non-empty compiled Core ML bundle directory (``.mlmodelc`` / ``.mlpackage``)."""
    if not path.name.endswith(_COREML_BUNDLE_SUFFIXES) or not _safe_is_dir(path):
        return False
    try:
        for child in path.iterdir():
            if child.name in _IGNORED_ARTIFACT_NAMES or not _safe_exists(child):
                continue
            return True
    except OSError:
        return False
    return False


def _dir_has_real_entries(path: Path, *, max_depth: int = 2) -> bool:
    """Return True when ``path`` is an existing directory with at least one non-placeholder valid entry."""
    if max_depth < 0 or not _safe_is_dir(path):
        return False
    try:
        for entry in path.iterdir():
            if entry.name in _IGNORED_ARTIFACT_NAMES or not _safe_exists(entry):
                continue
            if entry.name.endswith(_COREML_BUNDLE_SUFFIXES) and _safe_is_dir(entry):
                if _is_coreml_bundle_dir(entry):
                    return True
                continue
            if _safe_is_dir(entry):
                if max_depth > 0 and _dir_has_real_entries(entry, max_depth=max_depth - 1):
                    return True
                continue
            return True
    except OSError:
        return False
    return False


def _ane_models_level(art_dir: Path) -> int:
    """Classify ``artifacts/ane_models`` completeness: 2=Core ML bundle(s), 1=other real entries, 0=missing/empty."""
    ane_dir = art_dir / "ane_models"
    if not _safe_is_dir(ane_dir):
        return 0
    found_other = False
    try:
        for entry in ane_dir.iterdir():
            if entry.name in _IGNORED_ARTIFACT_NAMES or not _safe_exists(entry):
                continue
            if _is_coreml_bundle_dir(entry):
                return 2
            if _safe_is_dir(entry):
                if entry.name.endswith(_COREML_BUNDLE_SUFFIXES):
                    continue
                try:
                    for child in entry.iterdir():
                        if child.name in _IGNORED_ARTIFACT_NAMES or not _safe_exists(child):
                            continue
                        if _is_coreml_bundle_dir(child):
                            return 2
                        if not _safe_is_dir(child):
                            found_other = True
                        elif not child.name.endswith(_COREML_BUNDLE_SUFFIXES) and _dir_has_real_entries(
                            child, max_depth=1
                        ):
                            found_other = True
                except OSError:
                    continue
            else:
                found_other = True
    except OSError:
        return 0
    return 1 if found_other else 0


def artifact_completeness_score(home_dir: str | Path) -> tuple[int, int, int]:
    """Score a candidate package home by on-disk artifact completeness (zero subprocesses).

    Returns ``(tier, has_aux, ane_level)`` where higher tuples represent more complete
    artifact trees:
      - tier 7: weights/models + compiled Core ML ANE bundle(s) (``.mlmodelc``/``.mlpackage``)
      - tier 6: weights/models + non-empty ``ane_models/``
      - tier 5: weights/models only (partial cache without ANE bundles)
      - tier 4: ``ane_models/`` without weights/models (e.g. Early14 ANE + vocab)
      - tier 3: ``tokenizer/`` or ``vocab/`` only
      - tier 2: other non-empty ``artifacts/`` content
      - tier 1: empty ``artifacts/`` directory
      - tier 0: ``artifacts/`` missing or not a directory
    """
    art = Path(home_dir) / "artifacts"
    if not _safe_is_dir(art):
        return (0, 0, 0)

    has_weights = any(_dir_has_real_entries(art / sub) for sub in _WEIGHT_ARTIFACT_SUBDIRS)
    ane_level = _ane_models_level(art)
    has_aux = any(_dir_has_real_entries(art / sub) for sub in _AUX_ARTIFACT_SUBDIRS)

    if has_weights and ane_level == 2:
        tier = 7
    elif has_weights and ane_level == 1:
        tier = 6
    elif has_weights:
        tier = 5
    elif ane_level > 0:
        tier = 4
    elif has_aux:
        tier = 3
    elif _dir_has_real_entries(art):
        tier = 2
    else:
        tier = 1
    return (tier, int(has_aux), ane_level)


def resolve_git_worktree_primary_root(checkout_root: str | Path) -> Path | None:
    """Resolve a linked git worktree checkout root to its primary repo checkout root without spawning subprocesses.

    Reads ``<checkout_root>/.git`` when it is a regular gitdir pointer file (``gitdir: <path>``)
    and follows ``<gitdir>/commondir`` (or falls back to ``<gitdir>/../..`` when inside
    ``<primary>/.git/worktrees/<name>``). Returns ``None`` for normal clones, submodules,
    non-git directories, or broken/unreadable pointers.
    """
    try:
        root = Path(checkout_root).expanduser().resolve()
    except (OSError, ValueError, RuntimeError):
        return None
    dot_git = root / ".git"
    if not _safe_is_file(dot_git):
        return None

    gitdir_raw = ""
    try:
        for line in dot_git.read_text(encoding="utf-8", errors="strict").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.lower().startswith("gitdir:"):
                gitdir_raw = stripped.split(":", 1)[1].strip()
                break
            return None
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    if not gitdir_raw:
        return None

    try:
        gitdir = Path(gitdir_raw)
        if not gitdir.is_absolute():
            gitdir = root / gitdir
        gitdir = gitdir.resolve()
    except (OSError, ValueError, RuntimeError):
        return None
    if not _safe_is_dir(gitdir):
        return None

    common_dir: Path | None = None
    commondir_file = gitdir / "commondir"
    if _safe_is_file(commondir_file):
        try:
            common_raw = commondir_file.read_text(encoding="utf-8", errors="strict").strip()
            if common_raw:
                cd = Path(common_raw)
                if not cd.is_absolute():
                    cd = gitdir / cd
                common_dir = cd.resolve()
        except (OSError, UnicodeDecodeError, ValueError, RuntimeError):
            common_dir = None
    elif gitdir.parent.name == "worktrees" and gitdir.parent.parent.name == ".git":
        try:
            common_dir = gitdir.parent.parent.resolve()
        except (OSError, ValueError, RuntimeError):
            common_dir = None

    if common_dir is None or not _safe_is_dir(common_dir) or common_dir.name != ".git":
        return None

    try:
        primary_root = common_dir.parent.resolve()
    except (OSError, ValueError, RuntimeError):
        return None
    if primary_root == root or not _safe_is_dir(primary_root):
        return None
    return primary_root


def _dedupe_resolved_paths(paths: Sequence[Path]) -> list[Path]:
    seen: set[Path] = set()
    out: list[Path] = []
    for raw in paths:
        try:
            resolved = raw.expanduser().resolve()
        except (OSError, ValueError, RuntimeError):
            continue
        if resolved not in seen:
            seen.add(resolved)
            out.append(resolved)
    return out


def _safe_user_cache_home(cache_name: str) -> Path | None:
    try:
        return (Path.home() / ".cache" / cache_name).resolve()
    except (OSError, ValueError, RuntimeError):
        return None


def resolve_home_dir(
    anchor_file: str | Path,
    *,
    env_var: str,
    cache_name: str,
    home: str | Path | None = None,
    depth_up: int = 3,
    marker_dirs: tuple[str, ...] = ("artifacts", "native"),
) -> Path:
    """Resolve the package data/runtime root (pure filesystem, zero subprocesses).

    Precedence:
      1. Explicit ``home`` argument.
      2. Package-specific environment variable (``env_var``).
      3. ``FAST_ARTIFACTS_ROOT`` environment variable (compared against editable checkout ``cand``
         when ``cand`` also holds artifacts; higher artifact completeness wins, ties favor ``cand``).
      4. Completeness-scored discovery across editable checkout ``cand`` (when matching artifact
         ``marker_dirs``), direct sibling checkouts, linked git worktree primary-repo package and
         sibling checkouts (via ``.git`` / ``commondir``), and ``$HOME/.cache/<cache_name>``.
         Complete ``weights + ane_models`` caches strictly beat partial ``weights``-only caches;
         ties preserve precedence order.
      5. Standalone checkout containing a non-``artifacts`` marker (e.g. ``native/``) ONLY when
         NOT inside a monorepo ``packages/`` directory (so ``fast-silicon/packages/<pkg>/native``
         without ``artifacts/`` does not mask sibling artifacts or ``$HOME/.cache/<cache_name>``).
      6. Fallback ``$HOME/.cache/<cache_name>``.
    """
    if home is not None:
        return Path(home).expanduser().resolve()
    env_val = (os.environ.get(env_var) or "").strip()
    if env_val:
        return Path(env_val).expanduser().resolve()

    cand = Path(anchor_file).resolve()
    for _ in range(depth_up):
        cand = cand.parent

    uses_artifacts = any(d == "artifacts" or d.startswith("artifacts/") for d in marker_dirs)
    if not uses_artifacts:
        if any(_safe_exists(cand / d) for d in marker_dirs):
            return cand
        art_root_env = (os.environ.get("FAST_ARTIFACTS_ROOT") or "").strip()
        if art_root_env:
            art_root = Path(art_root_env).expanduser().resolve()
            pkg_root = art_root / cache_name
            if _safe_exists(pkg_root / "artifacts") or not _safe_exists(art_root / "artifacts"):
                return pkg_root
            return art_root
        cache_home = _safe_user_cache_home(cache_name)
        return cache_home if cache_home is not None else cand

    if "artifacts" in marker_dirs:
        cand_has_artifacts = _safe_exists(cand / "artifacts")
    else:
        cand_has_artifacts = any(
            _safe_exists(cand / d)
            for d in marker_dirs
            if d == "artifacts" or d.startswith("artifacts/")
        )

    # 3. Shared FAST_ARTIFACTS_ROOT override (beats siblings & $HOME/.cache; ties with direct checkout favor cand).
    art_root_env = (os.environ.get("FAST_ARTIFACTS_ROOT") or "").strip()
    if art_root_env:
        art_root = Path(art_root_env).expanduser().resolve()
        pkg_root = art_root / cache_name
        if _safe_exists(pkg_root / "artifacts") or not _safe_exists(art_root / "artifacts"):
            art_target = pkg_root
        else:
            art_target = art_root
        if cand_has_artifacts:
            if artifact_completeness_score(art_target) > artifact_completeness_score(cand):
                return art_target
            return cand
        return art_target

    # 4. Completeness-scored discovery across checkout, direct siblings, worktree primary repo/siblings, and user cache.
    is_monorepo_pkg = cand.parent.name == "packages"
    candidates: list[Path] = []
    if cand_has_artifacts:
        candidates.append(cand)

    if is_monorepo_pkg:
        # e.g. /Work/fast-silicon/packages/<pkg> -> /Work/<cache_name>
        candidates.append(cand.parent.parent.parent / cache_name)
    if cand.name != cache_name:
        candidates.append(cand.parent / cache_name)

    git_checkout_root = cand.parent.parent if is_monorepo_pkg else cand
    primary_repo = resolve_git_worktree_primary_root(git_checkout_root)
    if primary_repo is not None:
        if is_monorepo_pkg:
            candidates.append(primary_repo / "packages" / cand.name)
            if cand.name != cache_name:
                candidates.append(primary_repo / "packages" / cache_name)
            candidates.append(primary_repo.parent / cache_name)
        else:
            candidates.append(primary_repo)
            candidates.append(primary_repo.parent / cache_name)

    cache_home = _safe_user_cache_home(cache_name)
    if cache_home is not None:
        candidates.append(cache_home)

    best_path: Path | None = None
    best_score: tuple[int, int, int] = (0, 0, 0)
    for candidate in _dedupe_resolved_paths(candidates):
        score = artifact_completeness_score(candidate)
        if score > best_score:
            best_score = score
            best_path = candidate

    if best_path is not None:
        return best_path

    # 5. Standalone checkout with non-artifacts marker (e.g. `native/`), never monorepo packages
    if not is_monorepo_pkg and any(
        _safe_exists(cand / d) for d in marker_dirs if d != "artifacts" and not d.startswith("artifacts/")
    ):
        return cand

    # 6. Default user cache
    return cache_home if cache_home is not None else cand


__all__ = [
    "artifact_completeness_score",
    "resolve_git_worktree_primary_root",
    "resolve_home_dir",
]

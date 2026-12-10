"""Pure-CPU tests for git worktree & partial-cache artifact resolution (`fs-ikad`)."""

from __future__ import annotations

from pathlib import Path
import os
import subprocess
import sys

import pytest

from fast_shared.bench import resolve_package_home
from fast_shared.paths import (
    _dedupe_resolved_paths,
    artifact_completeness_score,
    resolve_git_worktree_primary_root,
    resolve_home_dir,
)


def _touch_weights(home: Path, *, with_tokenizer: bool = False) -> None:
    wdir = home / "artifacts" / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    (wdir / "model_f16.npz").write_bytes(b"stub-weights")
    if with_tokenizer:
        tdir = home / "artifacts" / "tokenizer"
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "tokenizer.json").write_text("{}", encoding="utf-8")


def _touch_ane_bundle(home: Path, name: str = "emb2_pk_s128_w8.mlmodelc") -> Path:
    bdir = home / "artifacts" / "ane_models" / name
    bdir.mkdir(parents=True, exist_ok=True)
    (bdir / "model.mil").write_text("program(1.0){}", encoding="utf-8")
    return bdir


def _make_linked_worktree(
    primary_repo: Path,
    wt_root: Path,
    wt_name: str = "wt-test",
    *,
    relative_gitdir: bool = False,
    absolute_commondir: bool = False,
    omit_commondir: bool = False,
) -> Path:
    common_git = primary_repo / ".git"
    wt_gitdir = common_git / "worktrees" / wt_name
    wt_gitdir.mkdir(parents=True, exist_ok=True)
    wt_root.mkdir(parents=True, exist_ok=True)

    if not omit_commondir:
        commondir_val = str(common_git.resolve()) if absolute_commondir else "../.."
        (wt_gitdir / "commondir").write_text(f"{commondir_val}\n", encoding="utf-8")

    if relative_gitdir:
        import os

        rel = os.path.relpath(wt_gitdir, wt_root)
        (wt_root / ".git").write_text(f"gitdir: {rel}\n", encoding="utf-8")
    else:
        (wt_root / ".git").write_text(f"gitdir: {wt_gitdir}\n", encoding="utf-8")
    return wt_root


def _forbid_subprocess(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*_a: object, **_kw: object) -> None:
        raise AssertionError("subprocess spawn is forbidden inside path resolution")

    monkeypatch.setattr(subprocess, "run", _boom)
    monkeypatch.setattr(subprocess, "Popen", _boom)
    monkeypatch.setattr(subprocess, "check_output", _boom)
    monkeypatch.setattr(subprocess, "call", _boom)


def test_resolve_git_worktree_primary_root_variants_and_edge_cases_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _forbid_subprocess(monkeypatch)

    primary = tmp_path / "workspace with spaces" / "fast-silicon"
    (primary / ".git").mkdir(parents=True)

    # 1. Normal primary clone (.git is a directory) -> None
    assert resolve_git_worktree_primary_root(primary) is None

    # 2. Linked worktree with absolute gitdir + relative commondir (standard git layout)
    wt_abs = _make_linked_worktree(primary, tmp_path / ".fs-wt" / "wt-abs", "wt-abs")
    assert resolve_git_worktree_primary_root(wt_abs) == primary.resolve()

    # 3. Linked worktree nested inside primary repo (.worktrees/<name>) with relative gitdir + absolute commondir
    wt_rel = _make_linked_worktree(
        primary,
        primary / ".worktrees" / "wt-rel",
        "wt-rel",
        relative_gitdir=True,
        absolute_commondir=True,
    )
    assert resolve_git_worktree_primary_root(wt_rel) == primary.resolve()

    # 4. Linked worktree without commondir file (fallback via .git/worktrees/<name>)
    wt_nocommon = _make_linked_worktree(
        primary,
        tmp_path / "wt-nocommon",
        "wt-nocommon",
        omit_commondir=True,
    )
    assert resolve_git_worktree_primary_root(wt_nocommon) == primary.resolve()

    # 5. Symlinked worktree checkout root resolves cleanly to primary repo
    wt_link = tmp_path / "wt-symlink"
    wt_link.symlink_to(wt_abs)
    assert resolve_git_worktree_primary_root(wt_link) == primary.resolve()

    # 6. Git submodule (.git/modules/<name>, no commondir) must NOT be misclassified as a worktree
    sub_root = tmp_path / "submod"
    sub_root.mkdir()
    sub_gitdir = primary / ".git" / "modules" / "submod"
    sub_gitdir.mkdir(parents=True)
    (sub_root / ".git").write_text(f"gitdir: {sub_gitdir}\n", encoding="utf-8")
    assert resolve_git_worktree_primary_root(sub_root) is None

    # 7. Broken/nonexistent/empty/binary/self-referential/broken-symlink .git files return None cleanly
    for label, setup in (
        ("nonexistent_dir", lambda p: None),
        ("missing_target", lambda p: (p.mkdir(), (p / ".git").write_text("gitdir: /nonexistent/path/wt\n", encoding="utf-8"))),
        ("empty_file", lambda p: (p.mkdir(), (p / ".git").write_text("   \n", encoding="utf-8"))),
        ("garbage_text", lambda p: (p.mkdir(), (p / ".git").write_text("not a gitdir pointer\n", encoding="utf-8"))),
        ("binary_bytes", lambda p: (p.mkdir(), (p / ".git").write_bytes(b"\xff\xfe\x00\x01"))),
        ("broken_symlink", lambda p: (p.mkdir(), (p / ".git").symlink_to(tmp_path / "does_not_exist"))),
    ):
        bad_dir = tmp_path / f"bad_{label}"
        setup(bad_dir)
        assert resolve_git_worktree_primary_root(bad_dir) is None, f"Expected None for {label}"

    # 8. Bare repo worktree (common_dir ends with .git suffix, not named ".git") -> None
    bare_repo = tmp_path / "origin.git"
    bare_wt_gitdir = bare_repo / "worktrees" / "wt-bare"
    bare_wt_gitdir.mkdir(parents=True)
    (bare_wt_gitdir / "commondir").write_text("../..\n", encoding="utf-8")
    bare_wt = tmp_path / "wt-bare"
    bare_wt.mkdir()
    (bare_wt / ".git").write_text(f"gitdir: {bare_wt_gitdir}\n", encoding="utf-8")
    assert resolve_git_worktree_primary_root(bare_wt) is None

    # 9. CRLF line endings in .git and commondir resolve cleanly
    wt_crlf_gitdir = primary / ".git" / "worktrees" / "wt-crlf"
    wt_crlf_gitdir.mkdir(parents=True)
    (wt_crlf_gitdir / "commondir").write_bytes(b"../..\r\n")
    wt_crlf = tmp_path / "wt-crlf"
    wt_crlf.mkdir()
    (wt_crlf / ".git").write_bytes(f"gitdir: {wt_crlf_gitdir}\r\n".encode("utf-8"))
    assert resolve_git_worktree_primary_root(wt_crlf) == primary.resolve()

    # 10. Symlink loop in .git / gitdir returns None cleanly (no ELOOP crash)
    loop_dir = tmp_path / "wt-loop"
    loop_dir.mkdir()
    loop_a = loop_dir / "loop_a"
    loop_b = loop_dir / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    (loop_dir / ".git").symlink_to(loop_a)
    assert resolve_git_worktree_primary_root(loop_dir) is None

    # 11. Unresolvable ~user path (RuntimeError from expanduser) returns None / skipped cleanly
    bogus_tilde_user = "~nonexistent_user_fs_ikad_99999/repo"
    assert resolve_git_worktree_primary_root(bogus_tilde_user) is None
    assert _dedupe_resolved_paths([Path(bogus_tilde_user), primary]) == [primary.resolve()]


def test_unreadable_chmod_000_paths_handled_gracefully_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if os.geteuid() == 0:
        pytest.skip("chmod 000 permission test requires non-root user")
    _forbid_subprocess(monkeypatch)

    # 1. Unreadable .git pointer file and unreadable gitdir -> returns None (no PermissionError)
    unreadable_wt = tmp_path / "wt_unreadable"
    unreadable_wt.mkdir()
    dot_git = unreadable_wt / ".git"
    dot_git.write_text("gitdir: /nonexistent\n", encoding="utf-8")

    # 2. Unreadable artifacts/ and artifacts/ane_models/ -> score cleanly without raising
    locked_home = tmp_path / "locked_home"
    locked_art = locked_home / "artifacts"
    locked_ane = locked_art / "ane_models"
    locked_ane.mkdir(parents=True)
    locked_bundle = locked_ane / "s128.mlmodelc"
    locked_bundle.mkdir()
    (locked_bundle / "model.mil").write_text("program(1.0){}", encoding="utf-8")

    locked_parent = tmp_path / "locked_parent"
    locked_parent.mkdir()
    locked_child = locked_parent / "sub"
    locked_child.mkdir()

    try:
        dot_git.chmod(0o000)
        assert resolve_git_worktree_primary_root(unreadable_wt) is None

        locked_parent.chmod(0o000)
        assert resolve_git_worktree_primary_root(locked_child) is None
        assert artifact_completeness_score(locked_child) == (0, 0, 0)

        locked_bundle.chmod(0o000)
        assert artifact_completeness_score(locked_home) == (1, 0, 0)

        locked_ane.chmod(0o000)
        assert artifact_completeness_score(locked_home) == (1, 0, 0)

        locked_art.chmod(0o000)
        assert artifact_completeness_score(locked_home) == (1, 0, 0)
    finally:
        for p, mode in (
            (dot_git, 0o644),
            (locked_parent, 0o755),
            (locked_art, 0o755),
            (locked_ane, 0o755),
            (locked_bundle, 0o755),
        ):
            try:
                p.chmod(mode)
            except OSError:
                pass


def test_artifact_completeness_score_ordering_and_partial_cache_detection_cpu(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    empty_art = tmp_path / "empty_art"
    (empty_art / "artifacts").mkdir(parents=True)

    misc_art = tmp_path / "misc_art"
    (misc_art / "artifacts").mkdir(parents=True)
    (misc_art / "artifacts" / "readme.txt").write_text("hi", encoding="utf-8")

    vocab_only = tmp_path / "vocab_only"
    (vocab_only / "artifacts" / "vocab").mkdir(parents=True)
    (vocab_only / "artifacts" / "vocab" / "v.npz").write_bytes(b"v")

    ane_only = tmp_path / "ane_only"
    _touch_ane_bundle(ane_only)

    weights_only = tmp_path / "weights_only"
    _touch_weights(weights_only, with_tokenizer=False)

    weights_tok_empty_ane = tmp_path / "weights_tok_empty_ane"
    _touch_weights(weights_tok_empty_ane, with_tokenizer=True)
    # Empty ane_models/, .DS_Store, broken symlink, empty .mlmodelc dir, empty nested dir, and symlink loop
    # must ALL fail to inflate score above weights-only (5, 1, 0)!
    empty_ane = weights_tok_empty_ane / "artifacts" / "ane_models"
    empty_ane.mkdir(parents=True)
    (empty_ane / ".DS_Store").write_bytes(b"junk")
    (empty_ane / "broken.mlmodelc").symlink_to(tmp_path / "no_such_bundle")
    (empty_ane / "empty_bundle.mlmodelc").mkdir()
    (empty_ane / "ckpt_empty" / "sub_empty").mkdir(parents=True)
    (empty_ane / "ckpt_empty" / "nested_empty.mlmodelc").mkdir()
    ane_loop_a = empty_ane / "loop_a.mlmodelc"
    ane_loop_b = empty_ane / "loop_b.mlmodelc"
    ane_loop_a.symlink_to(ane_loop_b)
    ane_loop_b.symlink_to(ane_loop_a)

    # Regular file named *.mlmodelc must NOT score as a compiled Core ML bundle (tier 6 level 1, NOT tier 7 level 2!)
    weights_regfile_mlmodelc = tmp_path / "weights_regfile_mlmodelc"
    _touch_weights(weights_regfile_mlmodelc, with_tokenizer=True)
    (weights_regfile_mlmodelc / "artifacts" / "ane_models").mkdir(parents=True)
    (weights_regfile_mlmodelc / "artifacts" / "ane_models" / "fake.mlmodelc").write_bytes(b"not-a-dir")

    weights_stub_ane = tmp_path / "weights_stub_ane"
    _touch_weights(weights_stub_ane, with_tokenizer=True)
    (weights_stub_ane / "artifacts" / "ane_models").mkdir(parents=True)
    (weights_stub_ane / "artifacts" / "ane_models" / "manifest.json").write_text("{}", encoding="utf-8")

    # Standalone empty .mlmodelc / empty nested dirs inside artifacts/ score as tier 1 (empty artifacts/), not tier 2/4
    only_empty_nested_ane = tmp_path / "only_empty_nested_ane"
    (only_empty_nested_ane / "artifacts" / "ane_models" / "empty.mlmodelc").mkdir(parents=True)
    (only_empty_nested_ane / "artifacts" / "ane_models" / "ckpt" / "nested_empty").mkdir(parents=True)
    assert artifact_completeness_score(only_empty_nested_ane) == (1, 0, 0)
    assert artifact_completeness_score(weights_regfile_mlmodelc) == (6, 1, 1)

    weights_full_ane = tmp_path / "weights_full_ane"
    _touch_weights(weights_full_ane, with_tokenizer=True)
    _touch_ane_bundle(weights_full_ane)

    # Checkpoint-scoped nested .mlmodelc (e.g. fast-gemma4 layout) also achieves full tier 7
    weights_nested_ane = tmp_path / "weights_nested_ane"
    _touch_weights(weights_nested_ane, with_tokenizer=True)
    nested_bundle = weights_nested_ane / "artifacts" / "ane_models" / "ckpt-1234" / "early14.mlmodelc"
    nested_bundle.mkdir(parents=True)
    (nested_bundle / "model.mil").write_text("program(1.0){}", encoding="utf-8")

    ordered = [
        missing,
        empty_art,
        misc_art,
        vocab_only,
        ane_only,
        weights_only,
        weights_tok_empty_ane,
        weights_stub_ane,
        weights_full_ane,
    ]
    scores = [artifact_completeness_score(p) for p in ordered]
    assert scores[0] == (0, 0, 0)
    assert scores[1][0] == 1
    assert scores[6] == (5, 1, 0), f"Empty/broken ane_models should score weights-only, got {scores[6]}"
    assert scores[-1] == (7, 1, 2)
    assert artifact_completeness_score(weights_nested_ane) == (7, 1, 2)
    for lo, hi in zip(scores, scores[1:]):
        assert lo < hi, f"Expected strict monotonic ordering, got {lo} vs {hi}"


def test_resolve_home_dir_worktree_partial_cache_precedence_and_symlinks_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _forbid_subprocess(monkeypatch)

    fake_user_home = tmp_path / "fake_user_home"
    monkeypatch.setenv("HOME", str(fake_user_home))
    monkeypatch.delenv("TEST_EMB2_HOME", raising=False)
    monkeypatch.delenv("FAST_ARTIFACTS_ROOT", raising=False)

    # Set up primary monorepo + sibling complete cache + partial $HOME/.cache (exact fs-ikad layout!)
    work_root = tmp_path / "work"
    primary_mono = work_root / "fast-silicon"
    (primary_mono / ".git").mkdir(parents=True)
    primary_sibling = work_root / "fast-embeddinggemma-2"
    _touch_weights(primary_sibling, with_tokenizer=True)
    _touch_ane_bundle(primary_sibling)

    partial_cache = fake_user_home / ".cache" / "fast-embeddinggemma-2"
    _touch_weights(partial_cache, with_tokenizer=True)

    # Linked worktree placed under work/.fs-wt/par-b1-ikad (no direct sibling in .fs-wt!)
    wt_root = _make_linked_worktree(primary_mono, work_root / ".fs-wt" / "par-b1-ikad", "par-b1-ikad")
    wt_pkg = wt_root / "packages" / "fast-embeddinggemma-2"
    wt_anchor = wt_pkg / "src" / "fast_embeddinggemma_2" / "paths.py"
    wt_anchor.parent.mkdir(parents=True)
    wt_anchor.write_text("# anchor\n", encoding="utf-8")

    # 1. Worktree resolves to primary sibling (weights+ane_models) instead of partial $HOME/.cache (weights-only)!
    got = resolve_home_dir(
        wt_anchor,
        env_var="TEST_EMB2_HOME",
        cache_name="fast-embeddinggemma-2",
        marker_dirs=("artifacts",),
    )
    assert got == primary_sibling.resolve()

    # 2. Even if worktree checkout itself has a partial weights-only artifacts/, complete primary sibling still wins!
    _touch_weights(wt_pkg, with_tokenizer=True)
    got_over_partial_wt = resolve_home_dir(
        wt_anchor,
        env_var="TEST_EMB2_HOME",
        cache_name="fast-embeddinggemma-2",
        marker_dirs=("artifacts",),
    )
    assert got_over_partial_wt == primary_sibling.resolve()

    # 3. Once worktree checkout itself has complete weights+ane_models, tie-break prefers direct checkout!
    _touch_ane_bundle(wt_pkg)
    got_complete_wt = resolve_home_dir(
        wt_anchor,
        env_var="TEST_EMB2_HOME",
        cache_name="fast-embeddinggemma-2",
        marker_dirs=("artifacts",),
    )
    assert got_complete_wt == wt_pkg.resolve()

    # 4. Primary monorepo package artifacts (e.g. fast-pplx layout where artifacts live under primary/packages/<pkg>)
    primary_pplx = primary_mono / "packages" / "fast-pplx"
    _touch_weights(primary_pplx, with_tokenizer=True)
    _touch_ane_bundle(primary_pplx, "pplx_mf_st0.mlmodelc")
    partial_pplx_cache = fake_user_home / ".cache" / "fast-pplx"
    _touch_weights(partial_pplx_cache, with_tokenizer=True)
    wt_pplx_anchor = wt_root / "packages" / "fast-pplx" / "src" / "fast_pplx" / "paths.py"
    wt_pplx_anchor.parent.mkdir(parents=True)
    wt_pplx_anchor.write_text("# anchor\n", encoding="utf-8")
    assert (
        resolve_home_dir(
            wt_pplx_anchor,
            env_var="TEST_PPLX_HOME",
            cache_name="fast-pplx",
            marker_dirs=("artifacts",),
        )
        == primary_pplx.resolve()
    )

    # 5. Standalone package worktree resolves back to primary standalone checkout
    standalone_primary = work_root / "standalone-emb"
    (standalone_primary / ".git").mkdir(parents=True)
    _touch_weights(standalone_primary, with_tokenizer=True)
    _touch_ane_bundle(standalone_primary)
    standalone_wt = _make_linked_worktree(standalone_primary, tmp_path / "wt-standalone", "wt-standalone")
    st_anchor = standalone_wt / "src" / "standalone_emb" / "paths.py"
    st_anchor.parent.mkdir(parents=True)
    st_anchor.write_text("# anchor\n", encoding="utf-8")
    assert (
        resolve_home_dir(
            st_anchor,
            env_var="TEST_ST_HOME",
            cache_name="standalone-emb",
            marker_dirs=("artifacts",),
        )
        == standalone_primary.resolve()
    )

    # 6. Explicit home argument and explicit env_var ALWAYS win unconditionally (even nonexistent paths)
    explicit_nonexistent = tmp_path / "does_not_exist_explicit"
    env_nonexistent = tmp_path / "does_not_exist_env"
    monkeypatch.setenv("TEST_EMB2_HOME", str(env_nonexistent))
    assert (
        resolve_home_dir(
            wt_anchor,
            env_var="TEST_EMB2_HOME",
            cache_name="fast-embeddinggemma-2",
            home=explicit_nonexistent,
        )
        == explicit_nonexistent.resolve()
    )
    assert (
        resolve_home_dir(
            wt_anchor,
            env_var="TEST_EMB2_HOME",
            cache_name="fast-embeddinggemma-2",
        )
        == env_nonexistent.resolve()
    )

    # 7. Whitespace-only env var is ignored cleanly
    monkeypatch.setenv("TEST_EMB2_HOME", "   ")
    assert (
        resolve_home_dir(
            wt_anchor,
            env_var="TEST_EMB2_HOME",
            cache_name="fast-embeddinggemma-2",
        )
        == wt_pkg.resolve()
    )
    monkeypatch.delenv("TEST_EMB2_HOME", raising=False)

    # 8. Symlinked worktree anchor resolves to primary sibling cleanly
    wt_symlink = tmp_path / "wt_link"
    wt_symlink.symlink_to(wt_root)
    sym_anchor = wt_symlink / "packages" / "fast-pplx" / "src" / "fast_pplx" / "paths.py"
    assert (
        resolve_home_dir(
            sym_anchor,
            env_var="TEST_PPLX_HOME",
            cache_name="fast-pplx",
            marker_dirs=("artifacts",),
        )
        == primary_pplx.resolve()
    )

    # 9. Mixed marker_dirs=("artifacts/weights", "native"): native/ must NOT trigger cand_has_artifacts!
    mixed_pkg = tmp_path / "mixed_mono" / "packages" / "fast-mixed"
    mixed_anchor = mixed_pkg / "src" / "fast_mixed" / "paths.py"
    mixed_anchor.parent.mkdir(parents=True)
    mixed_anchor.write_text("# anchor\n", encoding="utf-8")
    (mixed_pkg / "native").mkdir()
    mixed_art_root = tmp_path / "mixed_art_root"
    monkeypatch.setenv("FAST_ARTIFACTS_ROOT", str(mixed_art_root))
    assert (
        resolve_home_dir(
            mixed_anchor,
            env_var="TEST_MIXED_HOME",
            cache_name="fast-mixed",
            marker_dirs=("artifacts/weights", "native"),
        )
        == (mixed_art_root / "fast-mixed").resolve()
    )
    monkeypatch.delenv("FAST_ARTIFACTS_ROOT", raising=False)


def test_resolve_package_home_worktree_completeness_and_hermetic_env_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _forbid_subprocess(monkeypatch)

    fake_user_home = tmp_path / "fake_home"
    monkeypatch.setenv("HOME", str(fake_user_home))
    monkeypatch.delenv("FAST_EMBEDDINGGEMMA2_HOME", raising=False)
    monkeypatch.delenv("FAST_ARTIFACTS_ROOT", raising=False)

    work = tmp_path / "work"
    primary_mono = work / "fast-silicon"
    (primary_mono / ".git").mkdir(parents=True)
    primary_emb2_sib = work / "fast-embeddinggemma-2"
    _touch_weights(primary_emb2_sib, with_tokenizer=True)
    _touch_ane_bundle(primary_emb2_sib)

    primary_pplx_pkg = primary_mono / "packages" / "fast-pplx"
    _touch_weights(primary_pplx_pkg, with_tokenizer=True)
    _touch_ane_bundle(primary_pplx_pkg, "pplx_mf_st0.mlmodelc")

    # Partial $HOME/.cache for emb2 (weights + tokenizer, 0 ane_models)
    partial_cache = fake_user_home / ".cache" / "fast-embeddinggemma-2"
    _touch_weights(partial_cache, with_tokenizer=True)

    wt_root = _make_linked_worktree(primary_mono, work / ".fs-wt" / "par-b1-ikad", "par-b1-ikad")

    # 1. Worktree resolves fast-embeddinggemma-2 & canonical aliases to complete primary sibling
    assert resolve_package_home("fast-embeddinggemma-2", repo_root=wt_root) == primary_emb2_sib.resolve()
    assert resolve_package_home("public-embeddinggemma-2", repo_root=wt_root) == primary_emb2_sib.resolve()
    assert resolve_package_home("coreml-embeddinggemma-2-int8", repo_root=wt_root) == primary_emb2_sib.resolve()

    # 2. Worktree resolves fast-pplx to primary monorepo package (even without any sibling ../fast-pplx)
    assert resolve_package_home("fast-pplx", repo_root=wt_root) == primary_pplx_pkg.resolve()

    # 3. Partial weights-only local monorepo dir is beaten by complete primary sibling
    wt_emb2 = wt_root / "packages" / "fast-embeddinggemma-2"
    _touch_weights(wt_emb2, with_tokenizer=True)
    assert resolve_package_home("fast-embeddinggemma-2", repo_root=wt_root) == primary_emb2_sib.resolve()

    # 4. Empty sibling/artifacts does NOT divert away from mono_home when neither has staged content
    bare_mono = tmp_path / "bare_mono"
    (bare_mono / "packages" / "fast-decision-models").mkdir(parents=True)
    (tmp_path / "fast-decision-models" / "artifacts").mkdir(parents=True)
    assert (
        resolve_package_home("fast-decision-models", repo_root=bare_mono, base_env={})
        == (bare_mono / "packages" / "fast-decision-models").resolve()
    )

    # 5. Hermetic base_env={} ignores host HOME cache; base_env={"HOME": ...} uses it when repo/sibling lack artifacts
    cache_only_mono = tmp_path / "cache_only_mono"
    (cache_only_mono / "packages" / "fast-embeddinggemma-2").mkdir(parents=True)
    assert (
        resolve_package_home("fast-embeddinggemma-2", repo_root=cache_only_mono, base_env={})
        == (cache_only_mono / "packages" / "fast-embeddinggemma-2").resolve()
    )
    assert (
        resolve_package_home(
            "fast-embeddinggemma-2",
            repo_root=cache_only_mono,
            base_env={"HOME": str(fake_user_home)},
        )
        == partial_cache.resolve()
    )

    # 6. Explicit FAST_EMBEDDINGGEMMA2_HOME wins unconditionally even when nonexistent
    custom_missing = tmp_path / "explicit_override_missing"
    assert (
        resolve_package_home(
            "fast-embeddinggemma-2",
            repo_root=wt_root,
            base_env={"FAST_EMBEDDINGGEMMA2_HOME": str(custom_missing)},
        )
        == custom_missing.resolve()
    )

    # 7. Explicit FAST_ARTIFACTS_ROOT short-circuits sibling/primary/$HOME/.cache even when empty/nonexistent!
    empty_art_root = tmp_path / "empty_shared_art_root"
    bare_wt_for_art = _make_linked_worktree(primary_mono, work / ".fs-wt" / "wt-art-check", "wt-art-check")
    assert (
        resolve_package_home(
            "fast-embeddinggemma-2",
            repo_root=bare_wt_for_art,
            base_env={"FAST_ARTIFACTS_ROOT": str(empty_art_root)},
        )
        == (empty_art_root / "fast-embeddinggemma-2").resolve()
    )

    art_root = tmp_path / "shared_art_root"
    _touch_weights(art_root / "fast-embeddinggemma-2", with_tokenizer=True)
    _touch_ane_bundle(art_root / "fast-embeddinggemma-2")
    assert (
        resolve_package_home(
            "fast-embeddinggemma-2",
            repo_root=wt_root,
            base_env={"FAST_ARTIFACTS_ROOT": str(art_root)},
        )
        == (art_root / "fast-embeddinggemma-2").resolve()
    )

    # 8. Whitespace and tilde values in base_env["HOME"] stay hermetic and never raise RuntimeError
    for bad_home_env in ("   ", "~", "~nonexistent_user_fs_ikad_99999"):
        assert (
            resolve_package_home(
                "fast-embeddinggemma-2",
                repo_root=cache_only_mono,
                base_env={"HOME": bad_home_env},
            )
            == (cache_only_mono / "packages" / "fast-embeddinggemma-2").resolve()
        )


def test_paths_module_zero_mlx_import_cpu() -> None:
    """Importing fast_shared.paths never imports mlx or subprocess."""
    import fast_shared.paths as fs_paths

    assert "subprocess" not in vars(fs_paths)
    assert "mlx" not in sys.modules or "mlx" not in vars(fs_paths)

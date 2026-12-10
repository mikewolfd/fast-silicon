"""Pure-CPU tests for FastEmbeddingGemma2 ANE fallback RuntimeWarning & truthful encode_mode (`fs-ikad`)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import warnings

import numpy as np
import pytest


def _build_minimal_home(
    home: Path,
    *,
    with_ane_dir: bool = False,
    with_dylibs: bool = False,
) -> Path:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from tokenizers.processors import TemplateProcessing

    (home / "artifacts" / "weights").mkdir(parents=True, exist_ok=True)
    (home / "artifacts" / "tokenizer").mkdir(parents=True, exist_ok=True)
    (home / "artifacts" / "weights" / "embeddinggemma_2_f16.npz").write_bytes(b"stub")

    if with_ane_dir:
        (home / "artifacts" / "ane_models").mkdir(parents=True, exist_ok=True)
    if with_dylibs:
        (home / "build").mkdir(parents=True, exist_ok=True)
        (home / "build" / "libemb2_coreml_runner.dylib").write_bytes(b"stub")
        (home / "build" / "libemb2_fast_io.dylib").write_bytes(b"stub")

    raw_tok = Tokenizer(
        WordLevel(vocab={"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "hello": 4}, unk_token="<unk>")
    )
    raw_tok.pre_tokenizer = WhitespaceSplit()
    raw_tok.post_processor = TemplateProcessing(
        single="<bos> $A <eos>",
        special_tokens=[("<bos>", 2), ("<eos>", 1)],
    )
    raw_tok.save(str(home / "artifacts" / "tokenizer" / "tokenizer.json"))
    return home


def _stub_gpu_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    import fast_embeddinggemma_2.engine as emb2_eng

    class _StubGPU:
        def __init__(self, weights_path: Path, *, token_table: object = None) -> None:
            del weights_path, token_table

        def encode_single(self, token_ids: object, dimensions: int | None = None) -> np.ndarray:
            del token_ids
            d = int(dimensions or 768)
            v = np.ones((d,), dtype=np.float32)
            v /= np.linalg.norm(v)
            return v

    monkeypatch.setattr(emb2_eng, "load_or_mmap_token_table", lambda *_a, **_kw: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(emb2_eng, "FastEmbeddingGemma2GPU", _StubGPU)
    monkeypatch.setattr(emb2_eng, "set_mlx_cache_limit", lambda *_a, **_kw: None)
    monkeypatch.setattr(emb2_eng, "_apply_mlx_wired_limit", lambda: None)
    monkeypatch.setattr(emb2_eng, "_restore_mlx_wired_limit", lambda *_a, **_kw: None)
    monkeypatch.setattr(emb2_eng, "_maybe_clear_mlx_arena", lambda *_a, **_kw: None)
    if emb2_eng.mx is None:
        monkeypatch.setattr(emb2_eng, "mx", SimpleNamespace(async_eval=lambda *_a, **_kw: None, synchronize=lambda: None))


def test_emb2_partial_cache_emits_runtime_warning_and_truthful_fallback_mode_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_embeddinggemma_2.engine import FastEmbeddingGemma2

    _stub_gpu_runtime(monkeypatch)
    partial_home = _build_minimal_home(tmp_path / "partial_cache", with_ane_dir=False, with_dylibs=False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with FastEmbeddingGemma2(home=partial_home, default_mode="hetero", warmup=False) as eng:
            assert eng.ane_available is False
            assert eng.default_mode == "gpu"
            assert eng.effective_encode_mode == "gpu_fallback_no_ane"
            assert eng.ane_fallback_reason is not None
            assert "missing artifacts/ane_models" in eng.ane_fallback_reason

            # Repeated _resolve_mode('hetero') calls must not spam warnings
            assert eng._resolve_mode("hetero") == "gpu"
            assert eng._resolve_mode("hetero2") == "gpu"

    rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(rt_warns) == 1
    msg = str(rt_warns[0].message)
    assert "gpu_fallback_no_ane" in msg
    assert "missing artifacts/ane_models" in msg


def test_emb2_empty_ane_models_or_failed_bundle_load_warns_with_detail_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fast_embeddinggemma_2.engine as emb2_eng
    from fast_embeddinggemma_2.engine import FastEmbeddingGemma2

    _stub_gpu_runtime(monkeypatch)
    empty_ane_home = _build_minimal_home(tmp_path / "empty_ane", with_ane_dir=True, with_dylibs=True)

    # Simulate Core ML dylib loading cleanly while 0 .mlmodelc bundles are present / loadable
    fake_coreml = SimpleNamespace(
        emb2_pk_load_units=lambda *_a: 0,
        emb2_last_error=lambda: b"simulated no valid mlmodelc",
    )
    monkeypatch.setattr(emb2_eng, "_load_coreml_lib", lambda _p: fake_coreml)
    monkeypatch.setattr(emb2_eng, "_load_io_lib", lambda _p: SimpleNamespace())

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with FastEmbeddingGemma2(home=empty_ane_home, default_mode="hetero", warmup=False) as eng:
            assert eng.ane_available is False
            assert eng.default_mode == "gpu"
            assert eng.effective_encode_mode == "gpu_fallback_no_ane"
            assert eng.ane_fallback_reason is not None
            assert "no loadable Core ML ANE bundles" in eng.ane_fallback_reason
            assert "simulated no valid mlmodelc" in eng.ane_fallback_reason

    rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(rt_warns) == 1
    assert "gpu_fallback_no_ane" in str(rt_warns[0].message)


def test_emb2_explicit_enable_ane_modes_and_healthy_hetero_zero_spurious_warnings_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_embeddinggemma_2.engine import FastEmbeddingGemma2

    _stub_gpu_runtime(monkeypatch)
    partial_home = _build_minimal_home(tmp_path / "partial_home", with_ane_dir=False, with_dylibs=False)

    # 1. Explicit enable_ane=False suppresses RuntimeWarning while still reporting truthful mode
    with warnings.catch_warnings(record=True) as caught_off:
        warnings.simplefilter("always")
        with FastEmbeddingGemma2(home=partial_home, default_mode="hetero", enable_ane=False, warmup=False) as eng_off:
            assert eng_off.default_mode == "gpu"
            assert eng_off.effective_encode_mode == "gpu_fallback_no_ane"
            assert eng_off.ane_fallback_reason == "ANE explicitly disabled (enable_ane=False)"
    assert not [w for w in caught_off if issubclass(w.category, RuntimeWarning)]

    # 2. default_mode="gpu" with enable_ane=None -> zero warnings, effective_encode_mode="gpu"
    with warnings.catch_warnings(record=True) as caught_gpu:
        warnings.simplefilter("always")
        with FastEmbeddingGemma2(home=partial_home, default_mode="gpu", warmup=False) as eng_gpu:
            assert eng_gpu.default_mode == "gpu"
            assert eng_gpu.effective_encode_mode == "gpu"
    assert not [w for w in caught_gpu if issubclass(w.category, RuntimeWarning)]

    # 3. default_mode="gpu" with explicit enable_ane=True when ANE is missing -> warns explicitly!
    with warnings.catch_warnings(record=True) as caught_req_ane:
        warnings.simplefilter("always")
        with FastEmbeddingGemma2(home=partial_home, default_mode="gpu", enable_ane=True, warmup=False) as eng_req:
            assert eng_req.ane_available is False
            assert eng_req.default_mode == "gpu"
            assert eng_req.effective_encode_mode == "gpu"
    assert any(
        issubclass(w.category, RuntimeWarning) and "enable_ane=True" in str(w.message)
        for w in caught_req_ane
    )

    # 4. default_mode="cpu" on partial cache -> zero spurious warnings when enable_ane=None,
    #    but explicit enable_ane=True MUST emit RuntimeWarning when ANE fails to initialize!
    with warnings.catch_warnings(record=True) as caught_cpu:
        warnings.simplefilter("always")
        with FastEmbeddingGemma2(home=partial_home, default_mode="cpu", warmup=False) as eng_cpu:
            assert eng_cpu.default_mode == "cpu"
            assert eng_cpu.effective_encode_mode == "cpu"
    assert not [w for w in caught_cpu if issubclass(w.category, RuntimeWarning)]

    with warnings.catch_warnings(record=True) as caught_cpu_req_ane:
        warnings.simplefilter("always")
        with FastEmbeddingGemma2(home=partial_home, default_mode="cpu", enable_ane=True, warmup=False) as eng_cpu_ane:
            assert eng_cpu_ane.ane_available is False
            assert eng_cpu_ane.default_mode == "cpu"
            assert eng_cpu_ane.effective_encode_mode == "cpu"
    assert any(
        issubclass(w.category, RuntimeWarning) and "enable_ane=True" in str(w.message)
        for w in caught_cpu_req_ane
    )

    # 5. default_mode="ane" on partial cache -> still raises RuntimeError
    with pytest.raises(RuntimeError, match="ANE requested"):
        FastEmbeddingGemma2(home=partial_home, default_mode="ane", warmup=False)

    # 6. Healthy ANE init -> zero warnings, effective_encode_mode="hetero", ane_fallback_reason=None
    full_home = _build_minimal_home(tmp_path / "full_home", with_ane_dir=True, with_dylibs=True)

    def _spy_healthy_coreml(
        self: FastEmbeddingGemma2, *, enable_ane: bool, enable_cpu_sme: bool, verify_plan: bool = True
    ) -> None:
        del enable_cpu_sme, verify_plan
        if enable_ane:
            self.ane_handles[128] = 1
            self.ane_available = True

    monkeypatch.setattr(FastEmbeddingGemma2, "_init_coreml", _spy_healthy_coreml)
    with warnings.catch_warnings(record=True) as caught_ok:
        warnings.simplefilter("always")
        with FastEmbeddingGemma2(home=full_home, default_mode="hetero", warmup=False) as eng_ok:
            assert eng_ok.ane_available is True
            assert eng_ok.default_mode == "hetero"
            assert eng_ok.effective_encode_mode == "hetero"
            assert eng_ok.ane_fallback_reason is None
    assert not [w for w in caught_ok if issubclass(w.category, RuntimeWarning)]


def test_emb2_paths_resolve_home_worktree_beats_partial_user_cache_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_embeddinggemma_2.paths import resolve_home

    fake_home = tmp_path / "fake_home"
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("FAST_EMBEDDINGGEMMA2_HOME", raising=False)
    monkeypatch.delenv("FAST_ARTIFACTS_ROOT", raising=False)

    # Partial $HOME/.cache/fast-embeddinggemma-2 (weights + tokenizer, no ane_models)
    partial_cache = fake_home / ".cache" / "fast-embeddinggemma-2"
    (partial_cache / "artifacts" / "weights").mkdir(parents=True)
    (partial_cache / "artifacts" / "weights" / "embeddinggemma_2_f16.npz").write_bytes(b"w")
    (partial_cache / "artifacts" / "tokenizer").mkdir(parents=True)
    (partial_cache / "artifacts" / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")

    # Complete primary sibling checkout with weights + tokenizer + ane_models/*.mlmodelc
    work = tmp_path / "work"
    primary_mono = work / "fast-silicon"
    wt_gitdir = primary_mono / ".git" / "worktrees" / "par-b1-ikad"
    wt_gitdir.mkdir(parents=True)
    (wt_gitdir / "commondir").write_text("../..\n", encoding="utf-8")

    primary_sib = work / "fast-embeddinggemma-2"
    (primary_sib / "artifacts" / "weights").mkdir(parents=True)
    (primary_sib / "artifacts" / "weights" / "embeddinggemma_2_f16.npz").write_bytes(b"w")
    (primary_sib / "artifacts" / "tokenizer").mkdir(parents=True)
    (primary_sib / "artifacts" / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
    ane_bundle = primary_sib / "artifacts" / "ane_models" / "emb2_pk_s128_w8.mlmodelc"
    ane_bundle.mkdir(parents=True)
    (ane_bundle / "model.mil").write_text("program(1.0){}", encoding="utf-8")

    wt_root = work / ".fs-wt" / "par-b1-ikad"
    wt_root.mkdir(parents=True)
    (wt_root / ".git").write_text(f"gitdir: {wt_gitdir}\n", encoding="utf-8")
    wt_anchor = wt_root / "packages" / "fast-embeddinggemma-2" / "src" / "fast_embeddinggemma_2" / "paths.py"
    wt_anchor.parent.mkdir(parents=True)
    wt_anchor.write_text("# stub\n", encoding="utf-8")

    assert resolve_home(anchor_file=wt_anchor) == primary_sib.resolve()

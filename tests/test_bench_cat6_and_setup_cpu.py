"""Pure-CPU regression tests for BUG-1 (script lock inheritance) and BUG-8 (Cat-6 tokenizer, pplx fairness, setup_all qwen4)."""

from __future__ import annotations

import fcntl
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"


def _load_script(name: str, filename: str) -> ModuleType:
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))
    path = _SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_nolima_cache(cache_dir: Path) -> None:
    """Create a self-contained deterministic NoLiMa book + needle fixture under cache_dir/nolima."""
    nolima_dir = cache_dir / "nolima"
    (nolima_dir / "needlesets").mkdir(parents=True, exist_ok=True)
    (nolima_dir / "haystack" / "rand_shuffle").mkdir(parents=True, exist_ok=True)

    needle_set = [
        {
            "id": "synthetic_city",
            "needle": "Actually, {CHAR} visited {1} last winter and studied the harbor maps.",
            "questions": {
                "onehop": "Which character visited the capital of {2}?",
            },
            "character_set": ["Elena", "Marcus", "Sora", "Devon"],
            "tests": {
                "t1": {
                    "input_args": ["Helsinki", "Finland"],
                }
            },
        }
    ]
    (nolima_dir / "needlesets" / "needle_set.json").write_text(
        json.dumps(needle_set, indent=2), encoding="utf-8"
    )

    # Realistic varied English prose matching book-length haystack density (~1.05 BPE tokens / word+punct)
    paragraphs = [
        (
            "In the northern archive, clerk Thomas inspected ledger volume 42 while rain tapped "
            "steadily against the iron-framed windows overlooking the quiet canal. "
            "Several maritime charts, dated between 1884 and 1912, were cataloged alongside "
            "handwritten annotations describing seasonal currents, lighthouse repairs, and timber shipments.\n"
        ),
        (
            "Near the eastern gallery, botanist Clara arranged dried specimens collected across "
            "three mountain valleys, noting altitude readings, soil moisture, and flowering intervals. "
            "Her notebook compared nineteenth-century field diaries with contemporary survey records "
            "prepared by visiting naturalists and cartographers.\n"
        ),
        (
            "Throughout the autumn conference, engineers debated locomotive braking distances, "
            "bridge truss tolerances, and telegraph relay latency across long coastal corridors. "
            "Committee minutes recorded exact measurements, revised schedules, and budget revisions "
            "submitted by regional inspectors before the winter recess.\n"
        ),
    ]
    book_text = "".join(paragraphs * 400)
    (nolima_dir / "haystack" / "rand_shuffle" / "rand_book_1.txt").write_text(
        book_text, encoding="utf-8"
    )


def test_cat6_bpe_aligned_tokenizer_lossless_and_meets_8k_16k_targets_cpu(tmp_path: Path) -> None:
    """BUG-8a: Cat-6 _DeterministicWordTokenizer must be lossless and materialize >=8192/16384 BPE tokens."""
    out = _load_script("test_cat6_tok_outcomes", "benchmark_outcomes.py")
    q4_src = str(_REPO_ROOT / "packages" / "fast-qwen4" / "src")
    if q4_src not in sys.path:
        sys.path.insert(0, q4_src)
    from fast_qwen4.rung2_eval import materialize_qwen4_case

    tok = out._DeterministicWordTokenizer()
    sample = "Hello, world! 2026-12-09:\tLine 1.\n  Indented... café — 98.6% done!  \n"
    assert tok.decode(tok.encode(sample)) == sample
    assert tok.encode("") == []
    assert tok.decode([]) == ""

    # Spaces attach to following words (BPE-like) instead of counting every single space as its own token!
    prose = "the quick brown fox jumps over the lazy dog"
    assert len(tok.encode(prose)) == 9  # old regex counted 17 (9 words + 8 spaces)!

    _make_synthetic_nolima_cache(tmp_path)

    cases = [
        {
            "id": "nolima_8k",
            "task": "nolima",
            "builder": "nolima",
            "needle_id": "synthetic_city",
            "test_id": "t1",
            "question_type": "onehop",
            "book": "haystack/rand_shuffle/rand_book_1.txt",
            "target_context_tokens": 8192,
            "depth": 0.5,
            "shift": 0,
            "seed": 42,
        },
        {
            "id": "nolima_16k",
            "task": "nolima",
            "builder": "nolima",
            "needle_id": "synthetic_city",
            "test_id": "t1",
            "question_type": "onehop",
            "book": "haystack/rand_shuffle/rand_book_1.txt",
            "target_context_tokens": 16384,
            "depth": 0.5,
            "shift": 0,
            "seed": 43,
        },
        {
            "id": "mqar_8k",
            "task": "mqar",
            "builder": "mqar",
            "book": "haystack/rand_shuffle/rand_book_1.txt",
            "target_context_tokens": 8192,
            "num_pairs": 16,
            "num_queries": 4,
            "shift": 0,
            "seed": 44,
        },
        {
            "id": "mqar_16k",
            "task": "mqar",
            "builder": "mqar",
            "book": "haystack/rand_shuffle/rand_book_1.txt",
            "target_context_tokens": 16384,
            "num_pairs": 16,
            "num_queries": 4,
            "shift": 0,
            "seed": 45,
        },
    ]

    # Collect any cached real BPE tokenizers (Qwen / Gemma) for real-tokenizer verification when available.
    real_bpe_tokenizers: dict[str, Any] = {}
    try:
        from tokenizers import Tokenizer

        hub = Path.home() / ".cache" / "huggingface" / "hub"
        for pattern, label in (
            ("models--*Qwen3.5-4B*/snapshots/*/tokenizer.json", "qwen3.5"),
            ("models--*gemma-4*/snapshots/*/tokenizer.json", "gemma4"),
        ):
            for p in hub.glob(pattern):
                real_bpe_tokenizers[label] = Tokenizer.from_file(str(p))
                break
    except Exception:
        pass

    for c in cases:
        mat = materialize_qwen4_case(c, out._DeterministicWordTokenizer(), cache_dir=tmp_path)
        target = int(c["target_context_tokens"])
        prompt = str(mat["prompt"])
        det_len = len(out._DeterministicWordTokenizer().encode(prompt))
        # Deterministic tokenizer itself must be within 1% of target
        assert int(target * 0.98) <= det_len <= int(target * 1.02), (c["id"], det_len, target)
        # Old bug produced only ~22K chars for 8K / ~45K chars for 16K (~5.4K / 10.9K BPE tokens).
        # BPE-aligned tokenizer must produce ~35K+ chars for 8K and ~70K+ chars for 16K.
        assert len(prompt) >= target * 4.0, f"{c['id']} too short ({len(prompt)} chars for target={target})"
        for tname, bpe_tok in real_bpe_tokenizers.items():
            bpe_n = len(bpe_tok.encode(prompt, add_special_tokens=False).ids)
            assert bpe_n >= target, f"{c['id']} under {tname}: {bpe_n} < {target}"
            assert bpe_n <= int(target * 1.25), f"{c['id']} under {tname}: {bpe_n} > 1.25*{target}"


def test_cat6_diag6_records_actual_prompt_tokens_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BUG-8a: Cat-6 worker diagnostics must record measured actual_prompt_tokens per case."""
    out = _load_script("test_cat6_diag6_outcomes", "benchmark_outcomes.py")
    _make_synthetic_nolima_cache(tmp_path)

    manifest_path = tmp_path / "r2_manifest.json"
    manifest_doc = {
        "version": 1,
        "suites": {
            "gdn": {
                "cases": [
                    {
                        "id": "syn_nolima_8k",
                        "task": "nolima",
                        "builder": "nolima",
                        "needle_id": "synthetic_city",
                        "test_id": "t1",
                        "question_type": "onehop",
                        "book": "haystack/rand_shuffle/rand_book_1.txt",
                        "target_context_tokens": 8192,
                        "depth": 0.5,
                        "shift": 0,
                        "seed": 7,
                        "max_tokens": 16,
                    }
                ]
            }
        },
    }
    manifest_path.write_text(json.dumps(manifest_doc), encoding="utf-8")

    # Stub public LLM adapter via build_public_llm_adapter so _run_llm_worker runs Cat-6 cleanly on pure CPU.
    import _outcome_public_backends as pub_mod

    fake_prompt_tok_counts = [8421]

    def _fake_generate(prompts: list[str], **_kw: Any) -> tuple[list[str], list[str], list[list[int]], dict[str, Any]]:
        if prompts == ["Reply OK."]:
            return ["OK"], ["stop"], [[1]], {"completion_tokens": 1, "prompt_tokens": 4, "mask_fallbacks": 0}
        pt = fake_prompt_tok_counts[0]
        return ["Devon"], ["stop"], [[10]], {"completion_tokens": 2, "prompt_tokens": pt, "mask_fallbacks": 0}

    fake_adapter = SimpleNamespace(
        default_label="fake_pub_qwen4",
        generate_fn=_fake_generate,
        telemetry=lambda: {},
        close=lambda: None,
    )
    monkeypatch.setattr(pub_mod, "build_public_llm_adapter", lambda *_a, **_kw: fake_adapter)
    monkeypatch.setattr(pub_mod, "stock_hf_model_files", lambda _pkg: [])

    extra = out._parse_extra_flags(["--categories", "6", "--qwen4-manifest", str(manifest_path)])
    recs = out._run_llm_worker(
        "public-qwen4",
        tier="tier1",
        config_label="test_cat6",
        extra=extra,
        lock={},
        cache_dir=tmp_path,
        local_files_only=True,
        max_items=None,
        smoke=False,
        include_unconstrained=False,
        home=tmp_path / "home",
        host_mem_gb=48.0,
    )
    assert len(recs) == 1
    rec = recs[0]
    assert rec["category"] == 6
    diag6 = rec["diagnostics"]
    assert diag6["actual_prompt_tokens"] == [8421]
    assert diag6["actual_prompt_tokens_by_case"] == {"syn_nolima_8k": 8421}
    assert diag6["actual_prompt_tokens_min"] == 8421
    assert diag6["actual_prompt_tokens_max"] == 8421
    assert diag6["actual_prompt_tokens_source"] == "engine"


def test_pplx_pooling_fairness_flags_multivector_and_comparison_guard_cpu() -> None:
    """BUG-8b: fast-pplx and public-pplx get identical maxsim_1024 defaults, multivector helper works,
    and compute_stock_mlx_comparisons / compute_public_comparisons never pair mismatched pooling modes."""
    bh = _load_script("test_bug8_bh", "benchmark_hardest.py")
    out = _load_script("test_bug8_out", "benchmark_outcomes.py")

    # 1. Every profile enabling maxsim_1024 on fast-pplx must enable identical pooling on public-pplx
    for prof, flags in bh._PACKAGE_DEFAULT_EXTRA_FLAGS.items():
        if "fast-pplx" in flags:
            assert flags.get("public-pplx") == flags["fast-pplx"], (
                f"Profile {prof!r} gives fast-pplx {flags['fast-pplx']!r} but public-pplx {flags.get('public-pplx')!r}"
            )

    # 2. _encode_multivector_via_ctx cleanly produces normalized multi-vector outputs & offsets for public-pplx
    docs = [
        "word " * 2500,  # ~12,500 chars -> multiple 4096-char windows
        "short document",
    ]

    def _fake_enc_ctx(doc_groups: list[list[str]]) -> list[np.ndarray]:
        mats: list[np.ndarray] = []
        for grp in doc_groups:
            m = np.zeros((len(grp), 8), dtype=np.float32)
            for idx in range(len(grp)):
                m[idx, idx % 8] = 1.0
            mats.append(m)
        return mats

    flat_wins, offsets = out._encode_multivector_via_ctx(
        ["d0", "d1"],
        docs,
        _fake_enc_ctx,
        window_tokens=1024,
        embed_dim=8,
    )
    assert offsets.tolist()[0] == 0
    assert offsets.tolist()[-1] == flat_wins.shape[0]
    assert offsets[1] - offsets[0] >= 3  # Long doc split into >= 3 windows
    assert offsets[2] - offsets[1] == 1  # Short doc stays 1 window

    def _rec(pkg: str, pooling: str | None, *, in_diag: bool = True, score: float = 0.9) -> dict[str, Any]:
        diag: dict[str, Any] = {}
        subs: dict[str, Any] = {}
        if pooling is not None:
            if in_diag:
                diag["pplx_doc_pooling"] = pooling
            subs["longembed_passkey"] = {"doc_pooling": pooling, "ndcg@10": score}
        return {
            "package": pkg,
            "category": 1,
            "config_label": f"{pkg}_{pooling or 'none'}",
            "benchmark": "LongEmbed(passkey,2wikimqa)",
            "status": "ok",
            "n_items": 4,
            "objective_score_e2e": score,
            "wall_sec": 10.0 if pkg == "fast-pplx" else 20.0,
            "effective_outcome_per_sec": (score * 4.0) / (10.0 if pkg == "fast-pplx" else 20.0),
            "per_item_effective_scores": [score] * 4,
            "diagnostics": diag,
            "sub_benchmarks": subs,
            "memory_4bucket_gb": {"peak_combined_with_model_mapped_gb": 2.0},
        }

    # 3. Mismatched pooling (maxsim_1024 vs single, or maxsim_1024 vs None) MUST NEVER pair silently!
    for bad_pair in (
        [_rec("fast-pplx", "maxsim_1024", score=0.95), _rec("public-pplx", "single", score=0.10)],
        [_rec("fast-pplx", "maxsim_1024", in_diag=False, score=0.95), _rec("public-pplx", "single", in_diag=False, score=0.10)],
        [_rec("fast-pplx", "maxsim_1024", score=0.95), _rec("public-pplx", None, score=0.10)],
    ):
        assert bh.compute_stock_mlx_comparisons(bad_pair) == []
        assert out.compute_public_comparisons(bad_pair) == []

    # 4. Matched pooling (maxsim_1024 vs maxsim_1024, and single vs single) pairs cleanly and records doc_pooling!
    for mode in ("maxsim_1024", "single"):
        good_pair = [_rec("fast-pplx", mode, score=0.92), _rec("public-pplx", mode, score=0.91)]
        c_bh = bh.compute_stock_mlx_comparisons(good_pair)
        c_out = out.compute_public_comparisons(good_pair)
        assert len(c_bh) == 1 and c_bh[0]["doc_pooling"] == mode
        assert len(c_out) == 1 and c_out[0]["doc_pooling"] == mode


def test_scripts_honor_gpu_lock_held_path_on_m4_and_m5_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BUG-1: benchmark_hardest._outer_gpu_lock and benchmark_outcomes._hw_lock honor FAST_SILICON_GPU_LOCK_HELD_PATH on M5 locks."""
    bh = _load_script("test_bug1_bh", "benchmark_hardest.py")
    out = _load_script("test_bug1_out", "benchmark_outcomes.py")

    m5_lock = tmp_path / "m5_gpu_validation.lock"
    # Hold a real exclusive flock on m5_lock (simulating outer fast-gpu-queue run)
    holder_fd = os.open(str(m5_lock), os.O_CREAT | os.O_RDWR, 0o666)
    try:
        fcntl.flock(holder_fd, fcntl.LOCK_EX)
        monkeypatch.setenv("FAST_SILICON_GPU_LOCK_HELD_PATH", os.path.realpath(str(m5_lock)))
        monkeypatch.delenv("M4_GPU_LOCK_HELD", raising=False)

        with bh._outer_gpu_lock(m5_lock) as info_bh:
            assert info_bh is not None
            assert info_bh["inherited"] is True
            assert os.environ.get("FAST_SILICON_GPU_LOCK_HELD_PATH") == os.path.realpath(str(m5_lock))

        with out._hw_lock(m5_lock) as info_out:
            assert info_out is not None
            assert info_out["inherited"] is True
            assert os.environ.get("FAST_SILICON_GPU_LOCK_HELD_PATH") == os.path.realpath(str(m5_lock))

        assert info_bh["finalized"] is True
        assert info_out["finalized"] is True
    finally:
        fcntl.flock(holder_fd, fcntl.LOCK_UN)
        os.close(holder_fd)


def test_setup_all_resolve_prebuilt_qwen4_and_all_packages_cpu(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """BUG-8c: resolve_prebuilt_hf_repos('qwen4') and --prebuilt --packages all succeed cleanly."""
    mod = _load_script("test_bug8_setup_all", "setup_all.py")

    assert mod.resolve_prebuilt_hf_repos("qwen4") == (mod._QWEN4_HF_REPO,)
    assert mod.resolve_prebuilt_hf_repos("fast-qwen4") == (mod._QWEN4_HF_REPO,)
    assert mod._PREBUILT_APPROX_GB["qwen4"] == pytest.approx(20.0)

    # Every package in PACKAGE_ORDER must resolve cleanly without ValueError/KeyError
    for pkg in mod.PACKAGE_ORDER:
        repos = mod.resolve_prebuilt_hf_repos(pkg)
        assert isinstance(repos, tuple) and len(repos) >= 1
        assert pkg in mod._PREBUILT_APPROX_GB and mod._PREBUILT_APPROX_GB[pkg] > 0.0

    # --prebuilt --dry-run --json --packages all must succeed (previously crashed with KeyError: 'qwen4')
    rc = mod.main(
        [
            "--dry-run",
            "--json",
            "--prebuilt",
            "--skip-native",
            "--artifacts-root",
            str(tmp_path / "prebuilt_all"),
            "--packages",
            "all",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    q4_plan = next(p for p in payload["plans"] if p["package"] == "qwen4")
    assert q4_plan["hf_repos"] == [mod._QWEN4_HF_REPO]
    assert q4_plan["approx_size_gb"] == pytest.approx(20.0)

    pulled: list[str] = []
    out_map = mod.pull_prebuilt_package(
        "qwen4",
        local_files_only=True,
        downloader=lambda *, repo_id, local_files_only=False: (pulled.append(repo_id), tmp_path / "q4")[1],
    )
    assert pulled == [mod._QWEN4_HF_REPO]
    assert mod._QWEN4_HF_REPO in out_map

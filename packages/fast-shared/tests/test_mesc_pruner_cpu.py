"""Pure-CPU verification suite for opt-in MESC spherical-cap NEON pruner (`fs-hrax`)."""

from __future__ import annotations

import math
import os
from pathlib import Path
import platform
import time

import numpy as np
import pytest

from fast_shared.mesc_pruner import (
    DEFAULT_L2_CACHE_BYTES,
    MescPrunerIndex,
    _numpy_exact_doc_topk,
    _quantize_int8_symmetric,
    compute_mesc_unit_center,
    evaluate_mesc_gate,
    get_mesc_pruner_lib,
    prepare_mesc_queries,
    should_enable_mesc_pruner,
)


def _l2_norm(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(arr, axis=-1, keepdims=True)
    return np.where(n > 1e-12, arr / np.maximum(n, 1e-12), 0.0)


def _make_clustered_corpus(
    *,
    seed: int,
    n_docs: int,
    dim: int,
    subvecs_per_doc: int,
    noise_scale: float,
    empty_doc_ids: tuple[int, ...] = (),
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    chunks: list[np.ndarray] = []
    offs = [0]
    for d in range(n_docs):
        if d in empty_doc_ids:
            offs.append(offs[-1])
            continue
        center = _l2_norm(rng.standard_normal(dim))
        pts = _l2_norm(center[None, :] + noise_scale * rng.standard_normal((subvecs_per_doc, dim)))
        chunks.append(pts.astype(np.float32))
        offs.append(offs[-1] + subvecs_per_doc)
    sub_vecs = np.vstack(chunks).astype(np.float32) if chunks else np.zeros((0, dim), dtype=np.float32)
    return sub_vecs, np.asarray(offs, dtype=np.int32)


def test_native_and_portable_libraries_compile_and_report_isa(tmp_path: Path) -> None:
    isa_native, lib_native = get_mesc_pruner_lib(cache_dir=tmp_path / "native")
    assert lib_native is not None
    if platform.system() == "Darwin" and platform.machine().lower() in ("arm64", "aarch64"):
        assert isa_native == "neon"
    else:
        assert isa_native in ("neon", "portable_cpp")

    isa_port, lib_port = get_mesc_pruner_lib(force_portable=True, cache_dir=tmp_path / "portable")
    assert lib_port is not None
    assert isa_port == "portable_cpp"


def test_fail_closed_gate_python_and_cpp_parity() -> None:
    _, lib = get_mesc_pruner_lib()
    assert lib is not None

    cases = [
        # (Q, T, q_toks, mean_sv, med_alpha, corpus_bytes, l2_bytes, expected)
        # Canonical passing LB2_2K INT8 regime
        (1, 1, 1, 7.86, 15.20, 12_272_264, DEFAULT_L2_CACHE_BYTES, True),
        # Exact boundary passes
        (1, 1, 1, 4.0, 16.0, DEFAULT_L2_CACHE_BYTES + 1, DEFAULT_L2_CACHE_BYTES, True),
        (1, 1, 1, 6.17, 13.18, 18_516_336, DEFAULT_L2_CACHE_BYTES, True),
        # Rejects Q != 1 (batched or zero)
        (0, 1, 1, 7.86, 15.20, 12_272_264, DEFAULT_L2_CACHE_BYTES, False),
        (2, 1, 1, 7.86, 15.20, 12_272_264, DEFAULT_L2_CACHE_BYTES, False),
        (4, 1, 1, 7.86, 15.20, 12_272_264, DEFAULT_L2_CACHE_BYTES, False),
        # Rejects T != 1 (multi-threaded or zero)
        (1, 0, 1, 7.86, 15.20, 12_272_264, DEFAULT_L2_CACHE_BYTES, False),
        (1, 2, 1, 7.86, 15.20, 12_272_264, DEFAULT_L2_CACHE_BYTES, False),
        (1, 8, 1, 7.86, 15.20, 12_272_264, DEFAULT_L2_CACHE_BYTES, False),
        # Rejects Q_toks != 1 (multi-token ColBERT)
        (1, 1, 0, 7.86, 15.20, 12_272_264, DEFAULT_L2_CACHE_BYTES, False),
        (1, 1, 7, 7.86, 15.20, 12_272_264, DEFAULT_L2_CACHE_BYTES, False),
        (1, 1, 32, 7.86, 15.20, 12_272_264, DEFAULT_L2_CACHE_BYTES, False),
        # Rejects mean_subvecs < 4.0
        (1, 1, 1, 3.99, 12.0, 12_272_264, DEFAULT_L2_CACHE_BYTES, False),
        (1, 1, 1, 1.0, 0.0, 12_272_264, DEFAULT_L2_CACHE_BYTES, False),
        # Rejects med_alpha_mesc > 16 deg (LB2_4K=19.26, Emb2=27.56, 2WikiMQA=41.12, contracts=29.84)
        (1, 1, 1, 16.24, 16.01, 12_272_264, DEFAULT_L2_CACHE_BYTES, False),
        (1, 1, 1, 16.24, 19.26, 12_272_264, DEFAULT_L2_CACHE_BYTES, False),
        (1, 1, 1, 6.17, 25.40, 18_516_336, DEFAULT_L2_CACHE_BYTES, False),
        (1, 1, 1, 198.97, 29.84, 12_272_264, DEFAULT_L2_CACHE_BYTES, False),
        (1, 1, 1, 7.86, -0.01, 12_272_264, DEFAULT_L2_CACHE_BYTES, False),
        (1, 1, 1, 7.86, float("nan"), 12_272_264, DEFAULT_L2_CACHE_BYTES, False),
        (1, 1, 1, 7.86, float("inf"), 12_272_264, DEFAULT_L2_CACHE_BYTES, False),
        # Rejects corpus <= L2 (e.g., LB1 4.0 MiB)
        (1, 1, 1, 4.79, 12.74, 4_024_620, DEFAULT_L2_CACHE_BYTES, False),
        (1, 1, 1, 7.86, 15.20, DEFAULT_L2_CACHE_BYTES, DEFAULT_L2_CACHE_BYTES, False),
        (1, 1, 1, 7.86, 15.20, 12_272_264, -1, False),
    ]
    for q, t, qt, ms, ma, cb, l2, exp in cases:
        py_ok = should_enable_mesc_pruner(
            num_queries=q,
            n_threads=t,
            q_toks=qt,
            mean_subvecs=ms,
            med_alpha_mesc_deg=ma,
            corpus_bytes=cb,
            l2_cache_bytes=l2,
        )
        cpp_ok = bool(lib.mesc_should_use_cap_pruning(q, t, qt, ms, ma, cb, l2))
        assert py_ok is exp, f"Python gate mismatch on {(q, t, qt, ms, ma, cb, l2)}"
        assert cpp_ok is exp, f"C++ gate mismatch on {(q, t, qt, ms, ma, cb, l2)}"

    dec = evaluate_mesc_gate(
        num_queries=4,
        n_threads=1,
        q_toks=1,
        mean_subvecs=7.86,
        med_alpha_mesc_deg=15.20,
        corpus_bytes=12_272_264,
    )
    assert not dec.enabled
    assert "Q==1" in dec.reason


def test_mesc_unit_center_tighter_than_mean_with_outlier() -> None:
    # Asymmetric spherical cluster: 7 points near e0, 1 outlier tilted 20 deg toward e1.
    dim = 16
    base = np.zeros(dim, dtype=np.float64)
    base[0] = 1.0
    theta = math.radians(20.0)
    outlier = np.zeros(dim, dtype=np.float64)
    outlier[0] = math.cos(theta)
    outlier[1] = math.sin(theta)
    pts = np.vstack([np.tile(base, (7, 1)), outlier[None, :]])

    c_mesc, min_cos_mesc = compute_mesc_unit_center(pts)
    c_mean = _l2_norm(pts.mean(axis=0))
    min_cos_mean = float(np.min(pts @ c_mean))

    # MESC bisects the 20 deg arc -> half-angle 10 deg (cos 10 deg ~= 0.9848),
    # strictly tighter than normalized mean (~17.5 deg).
    assert min_cos_mesc > min_cos_mean + 0.02
    assert abs(math.degrees(math.acos(min_cos_mesc)) - 10.0) < 1e-4


@pytest.mark.parametrize("max_caps_per_doc", [1, 2, 4])
@pytest.mark.parametrize("precision", ["int8", "fp16"])
def test_bit_identical_topk_parity_and_large_topk_no_stack_overflow(
    max_caps_per_doc: int,
    precision: str,
) -> None:
    dim = 128
    n_docs = 160
    # top_k=100 with T=8 exceeds old v2 fixed stack arrays (seed_exact[64], all_seeds[256], merged[512])
    top_k = 100
    sub_vecs, doc_offsets = _make_clustered_corpus(
        seed=77 + max_caps_per_doc,
        n_docs=n_docs,
        dim=dim,
        subvecs_per_doc=8,
        noise_scale=0.02,
        empty_doc_ids=(0, 50, n_docs - 1),
    )
    rng = np.random.default_rng(123)
    # Give 12 docs a shared topical direction so top-10 threshold is realistic (~0.7+)
    # while the remaining ~145 docs span unrelated directions.
    topic = _l2_norm(rng.standard_normal(dim))
    for d in range(1, 13):
        a, b = int(doc_offsets[d]), int(doc_offsets[d + 1])
        c_d = _l2_norm(topic + 0.08 * rng.standard_normal(dim))
        sub_vecs[a:b] = _l2_norm(c_d[None, :] + 0.015 * rng.standard_normal((b - a, dim))).astype(np.float32)

    queries = _l2_norm(rng.standard_normal((9, dim))).astype(np.float32)
    queries[0] = topic.astype(np.float32)

    index = MescPrunerIndex.build(
        sub_vecs,
        doc_offsets,
        precision=precision,
        max_caps_per_doc=max_caps_per_doc,
        alpha_split_deg=5.0,
    )
    assert index.med_alpha_mesc_deg < 16.0

    for n_threads in (1, 8):
        for n_q in (1, 9):
            q_slice = queries[:n_q]
            ref_idx, ref_sc = index.search_exact_baseline(
                q_slice, top_k=top_k, precision=precision, n_threads=n_threads
            )
            pr_res = index.search(
                q_slice,
                top_k=top_k,
                precision=precision,
                n_threads=n_threads,
                enable_pruning=True,
            )
            assert pr_res.used_pruner is True
            assert np.array_equal(ref_idx, pr_res.indices), (
                f"Index mismatch precision={precision} K={max_caps_per_doc} T={n_threads} Q={n_q}"
            )
            assert float(np.max(np.abs(ref_sc - pr_res.scores))) == 0.0
            # Verify empty docs never appear in top-K
            for empty_id in (0, 50, n_docs - 1):
                assert not np.any(pr_res.indices == empty_id)

    # Also verify exact match against pure-NumPy brute force on Q=1 top_k=10
    if precision == "int8":
        assert index.d_i8 is not None and index.d_sc_f32 is not None
        qp = prepare_mesc_queries(queries[:1])
        q_deq = qp["q_i8"].astype(np.float32) * qp["q_sc_f32"][:, None]
        d_deq = index.d_i8.astype(np.float32) * index.d_sc_f32[:, None]
        np_idx, np_sc = _numpy_exact_doc_topk(q_deq, d_deq, index.doc_offsets, 10)
    else:
        assert index.d_f16 is not None
        qp = prepare_mesc_queries(queries[:1])
        np_idx, np_sc = _numpy_exact_doc_topk(qp["q_f32"], index.d_f16.astype(np.float32), index.doc_offsets, 10)

    pr10 = index.search(queries[:1], top_k=10, precision=precision, n_threads=1, enable_pruning=True)
    assert np.array_equal(np_idx, pr10.indices)
    assert float(np.max(np.abs(np_sc - pr10.scores))) < 1e-5
    assert pr10.pruned_docs > int(0.5 * (n_docs - 3))


def test_edge_cases_q0_empty_corpus_all_empty_docs_and_zero_norm_queries() -> None:
    dim = 64
    sub_vecs, doc_offsets = _make_clustered_corpus(
        seed=9, n_docs=40, dim=dim, subvecs_per_doc=6, noise_scale=0.015
    )
    index = MescPrunerIndex.build(sub_vecs, doc_offsets, precision="both", max_caps_per_doc=1)

    # 1. Q == 0
    q_empty = np.zeros((0, dim), dtype=np.float32)
    for prec in ("int8", "fp16"):
        res = index.search(q_empty, top_k=10, precision=prec, n_threads=4, enable_pruning=True)
        assert res.indices.shape == (0, 10)
        assert res.scores.shape == (0, 10)

    # 2. num_docs == 0
    empty_idx = MescPrunerIndex.build(
        np.zeros((0, dim), dtype=np.float32),
        np.array([0], dtype=np.int32),
        precision="both",
    )
    q_one = _l2_norm(np.arange(1, dim + 1, dtype=np.float32)).astype(np.float32)
    for prec in ("int8", "fp16"):
        res = empty_idx.search(q_one, top_k=5, precision=prec, n_threads=4, enable_pruning=True)
        assert np.all(res.indices == -1)
        assert np.all(res.scores <= -1e29)

    # 3. num_docs > 0, ALL docs empty (num_caps == 0)
    all_empty_idx = MescPrunerIndex.build(
        np.zeros((0, dim), dtype=np.float32),
        np.zeros(11, dtype=np.int32),
        precision="both",
    )
    for prec in ("int8", "fp16"):
        res = all_empty_idx.search(q_one, top_k=5, precision=prec, n_threads=4, enable_pruning=True)
        assert np.all(res.indices == -1)
        assert np.all(res.scores <= -1e29)

    # 4. Zero-norm queries mixed with valid queries (Q=1 and Q=5, T=1 and T=4)
    rng = np.random.default_rng(42)
    q_mix = _l2_norm(rng.standard_normal((5, dim))).astype(np.float32)
    q_mix[0] = 0.0
    q_mix[4] = 0.0
    for prec in ("int8", "fp16"):
        for n_q in (1, 5):
            for nt in (1, 4):
                ref_i, ref_s = index.search_exact_baseline(q_mix[:n_q], top_k=10, precision=prec, n_threads=nt)
                pr = index.search(q_mix[:n_q], top_k=10, precision=prec, n_threads=nt, enable_pruning=True)
                assert np.array_equal(ref_i, pr.indices)
                assert float(np.max(np.abs(ref_s - pr.scores))) == 0.0


def test_adversarial_antipodal_and_wide_cap_zero_false_prunes() -> None:
    # Include tiny caps (alpha ~ 0.01 deg), medium caps, and wide caps (> 110 deg) plus antipodal queries.
    rng = np.random.default_rng(2026)
    dim = 64
    chunks: list[np.ndarray] = []
    offs = [0]
    for d in range(80):
        c = _l2_norm(rng.standard_normal(dim))
        if d < 20:
            scale = 1e-4  # Near-zero cap radius (cancellation hazard if cos stored directly)
        elif d < 50:
            scale = 0.05
        else:
            scale = 1.8  # Very wide cap (> 90 deg)
        pts = _l2_norm(c[None, :] + scale * rng.standard_normal((6, dim)))
        chunks.append(pts.astype(np.float32))
        offs.append(offs[-1] + 6)
    D = np.vstack(chunks).astype(np.float32)
    doc_offsets = np.asarray(offs, dtype=np.int32)

    # Construct antipodal queries (-center of first few docs) + random queries
    Q = np.vstack([
        -D[0:1],
        -D[6:7],
        -D[120:121],
        _l2_norm(rng.standard_normal((10, dim))).astype(np.float32),
    ])

    index = MescPrunerIndex.build(D, doc_offsets, precision="both", max_caps_per_doc=1)
    for prec in ("int8", "fp16"):
        for qi in range(Q.shape[0]):
            ref_i, ref_s = index.search_exact_baseline(Q[qi : qi + 1], top_k=10, precision=prec, n_threads=1)
            pr = index.search(Q[qi : qi + 1], top_k=10, precision=prec, n_threads=1, enable_pruning=True)
            assert np.array_equal(ref_i, pr.indices)
            assert float(np.max(np.abs(ref_s - pr.scores))) == 0.0


def test_portable_cpp_fallback_bit_identical_parity() -> None:
    dim = 128
    sub_vecs, doc_offsets = _make_clustered_corpus(
        seed=314, n_docs=100, dim=dim, subvecs_per_doc=6, noise_scale=0.02, empty_doc_ids=(0, 33)
    )
    rng = np.random.default_rng(99)
    Q = _l2_norm(rng.standard_normal((6, dim))).astype(np.float32)
    Q[0] = sub_vecs[12]

    idx_native = MescPrunerIndex.build(sub_vecs, doc_offsets, precision="both", force_portable=False)
    idx_port = MescPrunerIndex.build(sub_vecs, doc_offsets, precision="both", force_portable=True)

    for prec in ("int8", "fp16"):
        for nt in (1, 4):
            r_nat = idx_native.search(Q[:1], top_k=10, precision=prec, n_threads=nt, enable_pruning=True)
            r_prt = idx_port.search(Q[:1], top_k=10, precision=prec, n_threads=nt, enable_pruning=True)
            ref_prt_i, ref_prt_s = idx_port.search_exact_baseline(Q[:1], top_k=10, precision=prec, n_threads=nt)
            assert r_prt.isa == "portable_cpp"
            # Portable pruned == portable exact baseline (bit-exact)
            assert np.array_equal(ref_prt_i, r_prt.indices)
            assert float(np.max(np.abs(ref_prt_s - r_prt.scores))) == 0.0
            # Portable == native
            assert np.array_equal(r_nat.indices, r_prt.indices)
            if prec == "int8":
                assert float(np.max(np.abs(r_nat.scores - r_prt.scores))) == 0.0
            else:
                assert float(np.max(np.abs(r_nat.scores - r_prt.scores))) < 1e-6


def test_auto_gate_wiring_on_search() -> None:
    dim = 128
    sub_vecs, doc_offsets = _make_clustered_corpus(
        seed=5, n_docs=80, dim=dim, subvecs_per_doc=6, noise_scale=0.015
    )
    index = MescPrunerIndex.build(sub_vecs, doc_offsets, precision="int8")
    q = sub_vecs[0:1]

    # Small synthetic corpus fits inside default 8 MiB L2 -> auto gate stays CLOSED
    res_l2 = index.search(q, top_k=10, precision="int8", n_threads=1, enable_pruning="auto")
    assert res_l2.used_pruner is False
    assert "l2_cache_bytes" in res_l2.gate_decision.reason

    # With smaller L2 threshold, Q=1 T=1 Q_toks=1 opens
    res_open = index.search(
        q, top_k=10, precision="int8", n_threads=1, q_toks=1, enable_pruning="auto", l2_cache_bytes=1024
    )
    assert res_open.used_pruner is True
    assert res_open.gate_decision.enabled is True

    # Batched Q=2 closes even when corpus > L2
    res_q2 = index.search(
        sub_vecs[0:2], top_k=10, precision="int8", n_threads=1, enable_pruning="auto", l2_cache_bytes=1024
    )
    assert res_q2.used_pruner is False

    # Multi-threaded T=4 closes
    res_t4 = index.search(
        q, top_k=10, precision="int8", n_threads=4, enable_pruning="auto", l2_cache_bytes=1024
    )
    assert res_t4.used_pruner is False

    # Multi-token query Q_toks=7 closes
    res_qt = index.search(
        q, top_k=10, precision="int8", n_threads=1, q_toks=7, enable_pruning="auto", l2_cache_bytes=1024
    )
    assert res_qt.used_pruner is False


def test_nonfinite_inf_nan_inputs_and_all_nan_doc_skipped() -> None:
    dim = 64
    sub_vecs, doc_offsets = _make_clustered_corpus(
        seed=55, n_docs=40, dim=dim, subvecs_per_doc=6, noise_scale=0.02
    )
    # Corrupt specific rows with +Inf, -Inf, NaN, and norm-overflowing 1e308
    bad_vecs = sub_vecs.copy()
    bad_vecs[0, 0] = np.float32(np.inf)
    bad_vecs[1, 3] = np.float32(-np.inf)
    bad_vecs[6:12, :] = np.float32(np.nan)  # Entire doc 1 is NaN
    bad_vecs[12, 0] = np.float32(1e38)

    index = MescPrunerIndex.build(bad_vecs, doc_offsets, precision="both", max_caps_per_doc=1)
    assert math.isfinite(index.ell_max_i8)
    assert math.isfinite(index.ell_max_f16)
    assert index.cap_cos_i8 is not None and bool(np.all(np.isfinite(index.cap_cos_i8)))
    assert index.cap_cos_f16 is not None and bool(np.all(np.isfinite(index.cap_cos_f16)))

    q_bad = np.vstack([
        sub_vecs[24:25],
        np.full((1, dim), np.inf, dtype=np.float32),
        np.full((1, dim), np.nan, dtype=np.float32),
    ])
    for prec in ("int8", "fp16"):
        ref_i, ref_s = index.search_exact_baseline(q_bad, top_k=10, precision=prec, n_threads=1)
        pr = index.search(q_bad, top_k=10, precision=prec, n_threads=1, enable_pruning=True)
        assert np.array_equal(ref_i, pr.indices)
        assert float(np.max(np.abs(ref_s - pr.scores))) == 0.0
        assert bool(np.all(np.isfinite(pr.scores)))

    # Exercise C++ has_finite guard directly by injecting NaN into raw doc 3 buffers (both INT8 scale and FP16 vecs)
    clean_idx = MescPrunerIndex.build(sub_vecs, doc_offsets, precision="both", max_caps_per_doc=1)
    assert clean_idx.d_f16 is not None and clean_idx.d_sc_f32 is not None
    w0, w1 = int(clean_idx.doc_offsets[3]), int(clean_idx.doc_offsets[4])
    clean_idx.d_f16[w0:w1, :] = np.float16(np.nan)
    clean_idx.d_sc_f32[w0:w1] = np.float32(np.nan)
    q_test = np.ascontiguousarray(sub_vecs[[24, 30, 36, 42]], dtype=np.float32)

    for prec in ("int8", "fp16"):
        for n_q in (1, 4):
            for nt in (1, 4):
                ref_i, ref_s = clean_idx.search_exact_baseline(q_test[:n_q], top_k=40, precision=prec, n_threads=nt)
                pr = clean_idx.search(q_test[:n_q], top_k=40, precision=prec, n_threads=nt, enable_pruning=True)
                # All-NaN doc 3 must be skipped cleanly (never emitted with bogus -1e30f)
                assert not np.any(ref_i == 3), f"Baseline emitted all-NaN doc 3 ({prec}, Q={n_q}, T={nt})"
                assert not np.any(pr.indices == 3), f"Pruned emitted all-NaN doc 3 ({prec}, Q={n_q}, T={nt})"
                assert np.array_equal(ref_i, pr.indices)
                assert float(np.max(np.abs(ref_s - pr.scores))) == 0.0
                # Final slot (slot 39 out of 40 docs where 1 doc is all-NaN) must be empty sentinel -1
                assert np.all(pr.indices[:, -1] == -1)


@pytest.mark.parametrize("max_caps_per_doc", [1, 2])
@pytest.mark.parametrize("precision", ["int8", "fp16"])
def test_parallel_q1_multithread_pruned_large_corpus_parity(
    max_caps_per_doc: int,
    precision: str,
) -> None:
    # n_docs=1200, W=7200 >= 4096 -> n_tasks = min(8, 1200 // 512) = 2 >= 2
    # genuinely exercises the Q==1, W>=4096 multi-threaded pruned path with top_k=100!
    dim = 64
    n_docs = 1200
    sub_vecs, doc_offsets = _make_clustered_corpus(
        seed=901 + max_caps_per_doc,
        n_docs=n_docs,
        dim=dim,
        subvecs_per_doc=6,
        noise_scale=0.02,
        empty_doc_ids=(0, 600, n_docs - 1),
    )
    rng = np.random.default_rng(777)
    topic = _l2_norm(rng.standard_normal(dim))
    for d in range(1, 25):
        a, b = int(doc_offsets[d]), int(doc_offsets[d + 1])
        c_d = _l2_norm(topic + 0.08 * rng.standard_normal(dim))
        sub_vecs[a:b] = _l2_norm(c_d[None, :] + 0.015 * rng.standard_normal((b - a, dim))).astype(np.float32)

    q = topic.astype(np.float32)[None, :]
    index = MescPrunerIndex.build(
        sub_vecs, doc_offsets, precision=precision, max_caps_per_doc=max_caps_per_doc, alpha_split_deg=5.0
    )
    assert index.num_subvecs >= 4096

    ref_i, ref_s = index.search_exact_baseline(q, top_k=100, precision=precision, n_threads=8)
    pr = index.search(q, top_k=100, precision=precision, n_threads=8, enable_pruning=True)
    assert pr.used_pruner is True
    assert np.array_equal(ref_i, pr.indices)
    assert float(np.max(np.abs(ref_s - pr.scores))) == 0.0
    assert pr.pruned_docs > 500


def test_high_dim_fp16_portable_conservative_slack_parity() -> None:
    dim = 1024
    sub_vecs, doc_offsets = _make_clustered_corpus(
        seed=808, n_docs=80, dim=dim, subvecs_per_doc=6, noise_scale=0.006
    )
    rng = np.random.default_rng(809)
    topic = _l2_norm(rng.standard_normal(dim))
    for d in range(12):
        a, b = int(doc_offsets[d]), int(doc_offsets[d + 1])
        c_d = _l2_norm(topic + 0.02 * rng.standard_normal(dim))
        sub_vecs[a:b] = _l2_norm(c_d[None, :] + 0.005 * rng.standard_normal((b - a, dim))).astype(np.float32)
    q = topic.astype(np.float32)[None, :]

    idx_port = MescPrunerIndex.build(sub_vecs, doc_offsets, precision="fp16", force_portable=True)
    ref_i, ref_s = idx_port.search_exact_baseline(q, top_k=10, precision="fp16", n_threads=1)
    pr = idx_port.search(q, top_k=10, precision="fp16", n_threads=1, enable_pruning=True)
    assert pr.isa == "portable_cpp"
    assert np.array_equal(ref_i, pr.indices)
    assert float(np.max(np.abs(ref_s - pr.scores))) == 0.0
    assert pr.pruned_docs > 40


def test_degenerate_zero_cap_center_no_false_prune_p0_regression() -> None:
    # P0 regression: doc 0 has [NaN, +e_0, -e_0] (and doc 1 has [0, +e_1, -e_1] with zero mean),
    # competing against 20 docs scoring ~0.92 with query +e_0.
    # Previously compute_mesc_unit_center fell back to X[0]=0 -> bogus 60 deg cap -> FALSE PRUNED doc 0!
    dim = 64
    e0 = np.zeros(dim, dtype=np.float32)
    e0[0] = 1.0
    e1 = np.zeros(dim, dtype=np.float32)
    e1[1] = 1.0
    nan_row = np.full(dim, np.nan, dtype=np.float32)
    zero_row = np.zeros(dim, dtype=np.float32)

    # Direct compute_mesc_unit_center check: must return unit vector (not 0) when non-zero rows exist
    c_direct, _ = compute_mesc_unit_center(np.vstack([zero_row, e0, -e0]))
    assert abs(float(np.linalg.norm(c_direct)) - 1.0) < 1e-12

    rng = np.random.default_rng(1337)
    chunks: list[np.ndarray] = [
        np.vstack([nan_row, e0, -e0]),       # doc 0: true maxsim = 1.0 against +e_0
        np.vstack([zero_row, e1, -e1]),      # doc 1: zero-mean antipodal on e1
        np.vstack([zero_row, zero_row]),     # doc 2: all-zero doc -> cap_sc_unit must be 0.0
    ]
    offs = [0, 3, 6, 8]
    for _ in range(30):
        # Competing docs with cosine ~0.92 against e0 so heap threshold tau_u is high (~0.90+)
        base = _l2_norm(0.92 * e0.astype(np.float64) + 0.39 * _l2_norm(rng.standard_normal(dim)))
        pts = _l2_norm(base[None, :] + 0.01 * rng.standard_normal((4, dim))).astype(np.float32)
        chunks.append(pts)
        offs.append(offs[-1] + 4)

    sub_vecs = np.vstack(chunks).astype(np.float32)
    doc_offsets = np.asarray(offs, dtype=np.int32)
    q = e0[None, :]

    # Verify zero-norm query produces q_sc_unit == 0.0 (not 1/1e-12 explosion)
    qp_zero = prepare_mesc_queries(np.zeros((1, dim), dtype=np.float32))
    assert float(qp_zero["q_sc_unit"][0]) == 0.0

    for force_portable in (False, True):
        index = MescPrunerIndex.build(
            sub_vecs, doc_offsets, precision="both", max_caps_per_doc=1, force_portable=force_portable
        )
        # All-zero doc 2 cap must have cap_sc_unit == 0.0 (not 7.87e9)
        assert float(index.cap_sc_unit[2]) == 0.0
        for prec in ("int8", "fp16"):
            ref_i, ref_s = index.search_exact_baseline(q, top_k=10, precision=prec, n_threads=1)
            pr = index.search(q, top_k=10, precision=prec, n_threads=1, enable_pruning=True)
            assert int(ref_i[0, 0]) == 0
            assert float(ref_s[0, 0]) > 0.99
            assert int(pr.indices[0, 0]) == 0, f"False-pruned rank-1 doc 0 ({prec}, portable={force_portable})"
            assert np.array_equal(ref_i, pr.indices)
            assert float(np.max(np.abs(ref_s - pr.scores))) == 0.0


@pytest.mark.parametrize("dim", [1, 17, 33, 65])
@pytest.mark.parametrize("force_portable", [False, True])
def test_non_multiple_of_16_dims_native_and_portable_parity(dim: int, force_portable: bool) -> None:
    sub_vecs, doc_offsets = _make_clustered_corpus(
        seed=400 + dim, n_docs=48, dim=dim, subvecs_per_doc=5, noise_scale=0.03, empty_doc_ids=(0, 23)
    )
    rng = np.random.default_rng(500 + dim)
    queries = _l2_norm(rng.standard_normal((5, dim))).astype(np.float32)
    queries[0] = sub_vecs[0]

    index = MescPrunerIndex.build(
        sub_vecs, doc_offsets, precision="both", max_caps_per_doc=1, force_portable=force_portable
    )
    for prec in ("int8", "fp16"):
        for n_q in (1, 5):
            for nt in (1, 4):
                ref_i, ref_s = index.search_exact_baseline(
                    queries[:n_q], top_k=10, precision=prec, n_threads=nt
                )
                pr = index.search(
                    queries[:n_q], top_k=10, precision=prec, n_threads=nt, enable_pruning=True
                )
                assert np.array_equal(ref_i, pr.indices), (
                    f"Mismatch D={dim} portable={force_portable} prec={prec} Q={n_q} T={nt}"
                )
                assert float(np.max(np.abs(ref_s - pr.scores))) == 0.0


def test_topk_exceeds_num_docs_padding_and_parity() -> None:
    dim = 32
    sub_vecs, doc_offsets = _make_clustered_corpus(
        seed=601, n_docs=5, dim=dim, subvecs_per_doc=4, noise_scale=0.02
    )
    rng = np.random.default_rng(602)
    queries = _l2_norm(rng.standard_normal((4, dim))).astype(np.float32)
    index = MescPrunerIndex.build(sub_vecs, doc_offsets, precision="both", max_caps_per_doc=1)

    for prec in ("int8", "fp16"):
        for n_q in (1, 4):
            for nt in (1, 4):
                ref_i, ref_s = index.search_exact_baseline(
                    queries[:n_q], top_k=20, precision=prec, n_threads=nt
                )
                pr = index.search(
                    queries[:n_q], top_k=20, precision=prec, n_threads=nt, enable_pruning=True
                )
                assert pr.indices.shape == (n_q, 20)
                assert np.array_equal(ref_i, pr.indices)
                assert float(np.max(np.abs(ref_s - pr.scores))) == 0.0
                # First 5 slots populated with valid doc IDs 0..4; remaining 15 padded with -1 / -1e30f
                assert np.all(pr.indices[:, :5] >= 0)
                assert np.all(pr.indices[:, 5:] == -1)
                assert np.all(pr.scores[:, 5:] <= -1e29)


def test_dim_zero_raises_value_error_and_negative_c_abi_guards() -> None:
    with pytest.raises(ValueError, match="dim"):
        MescPrunerIndex.build(np.zeros((0, 0), dtype=np.float32), np.array([0], dtype=np.int32))
    with pytest.raises(ValueError, match="dim"):
        prepare_mesc_queries(np.zeros((2, 0), dtype=np.float32))
    with pytest.raises(ValueError, match="dim"):
        _quantize_int8_symmetric(np.zeros((2, 0), dtype=np.float32))
    with pytest.raises(ValueError, match="dim"):
        compute_mesc_unit_center(np.zeros((2, 0), dtype=np.float64))

    # Direct C ABI guard check: D <= 0 or num_caps < 0 fills -1 / -1e30f cleanly without crashing
    import ctypes

    _, lib = get_mesc_pruner_lib()
    assert lib is not None
    out_idx = np.zeros((1, 4), dtype=np.int32)
    out_sc = np.zeros((1, 4), dtype=np.float32)
    out_stats = np.array([99, 99], dtype=np.int64)
    dummy_i8 = np.zeros(4, dtype=np.int8)
    dummy_u16 = np.zeros(4, dtype=np.uint16)
    dummy_f32 = np.zeros(4, dtype=np.float32)
    dummy_i32 = np.zeros(4, dtype=np.int32)

    lib.mesc_baseline_int8_doc_topk(
        dummy_i8.ctypes.data, dummy_f32.ctypes.data,
        dummy_i8.ctypes.data, dummy_f32.ctypes.data,
        dummy_i32.ctypes.data, 1, 2, -1, 4, 1,
        out_idx.ctypes.data, out_sc.ctypes.data,
    )
    assert np.all(out_idx == -1) and np.all(out_sc <= -1e29)

    out_idx.fill(0)
    out_sc.fill(0.0)
    lib.mesc_baseline_fp16_doc_topk(
        dummy_f32.ctypes.data, dummy_u16.ctypes.data,
        dummy_i32.ctypes.data, 1, 2, 0, 4, 1,
        out_idx.ctypes.data, out_sc.ctypes.data,
    )
    assert np.all(out_idx == -1) and np.all(out_sc <= -1e29)

    out_idx.fill(0)
    out_sc.fill(0.0)
    lib.mesc_pruned_i8cap_int8_doc_topk(
        dummy_i8.ctypes.data, dummy_f32.ctypes.data, dummy_f32.ctypes.data, dummy_f32.ctypes.data,
        dummy_i8.ctypes.data, dummy_f32.ctypes.data,
        dummy_i8.ctypes.data, dummy_f32.ctypes.data, dummy_f32.ctypes.data, dummy_f32.ctypes.data,
        dummy_i32.ctypes.data, dummy_i32.ctypes.data,
        ctypes.c_float(1.0), 1, 2, -1, 16, 4, 1,
        out_idx.ctypes.data, out_sc.ctypes.data, out_stats.ctypes.data,
    )
    assert np.all(out_idx == -1) and np.all(out_sc <= -1e29)
    assert np.array_equal(out_stats, np.array([0, 0], dtype=np.int64))

    out_idx.fill(0)
    out_sc.fill(0.0)
    out_stats[:] = 77
    lib.mesc_pruned_i8cap_fp16_doc_topk(
        dummy_f32.ctypes.data, dummy_f32.ctypes.data,
        dummy_i8.ctypes.data, dummy_f32.ctypes.data, dummy_f32.ctypes.data,
        dummy_u16.ctypes.data,
        dummy_i8.ctypes.data, dummy_f32.ctypes.data, dummy_f32.ctypes.data, dummy_f32.ctypes.data,
        dummy_i32.ctypes.data, dummy_i32.ctypes.data,
        ctypes.c_float(1.0), 1, 2, 1, -4, 4, 1,
        out_idx.ctypes.data, out_sc.ctypes.data, out_stats.ctypes.data,
    )
    assert np.all(out_idx == -1) and np.all(out_sc <= -1e29)
    assert np.array_equal(out_stats, np.array([0, 0], dtype=np.int64))


def test_numpy_exact_doc_topk_matches_cpp_partial_nan_and_inf() -> None:
    # Doc 0: [0.5, NaN] -> 0.5
    # Doc 1: [+Inf, 0.2] -> 0.2 (non-finite +Inf skipped, matching C++ update_finite_max)
    # Doc 2: [NaN, -Inf] -> skipped completely
    # Doc 3: [0.3] -> 0.3
    q_mat = np.array([[1.0, 0.0]], dtype=np.float32)
    d_mat = np.array(
        [
            [0.5, 0.0],
            [np.nan, 0.0],
            [np.inf, 0.0],
            [0.2, 0.0],
            [np.nan, 0.0],
            [-np.inf, 0.0],
            [0.3, 0.0],
        ],
        dtype=np.float32,
    )
    doc_offsets = np.array([0, 2, 4, 6, 7], dtype=np.int32)
    idx, sc = _numpy_exact_doc_topk(q_mat, d_mat, doc_offsets, top_k=4)
    assert np.array_equal(idx[0], np.array([0, 3, 1, -1], dtype=np.int32))
    assert np.allclose(sc[0, :3], np.array([0.5, 0.3, 0.2], dtype=np.float32), atol=1e-6)
    assert float(sc[0, 3]) <= -1e29


def _locate_pplx_cache() -> Path | None:
    env_p = os.environ.get("FAST_SILICON_PPLX_CACHE")
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    repo_root = Path(__file__).resolve().parents[3]
    cand = repo_root / "scratch" / "math_e1_maxsim_cap" / "emb_cache_pplx.npz"
    if cand.is_file():
        return cand
    return None


def _group_lb2_2k_offsets(contract_offsets: np.ndarray, target_subvecs: int = 8) -> np.ndarray:
    ct = np.asarray(contract_offsets, dtype=np.int64)
    out = [0]
    for ci in range(len(ct) - 1):
        pos = int(ct[ci])
        end = int(ct[ci + 1])
        while pos < end:
            nxt = min(end, pos + target_subvecs)
            out.append(nxt)
            pos = nxt
    return np.asarray(out, dtype=np.int32)


def test_real_pplx_lb2_2k_bit_exact_parity_and_speedup() -> None:
    cache_path = _locate_pplx_cache()
    if cache_path is None:
        pytest.skip("Local scratch FastPplx LB2_2K embedding cache not present")

    z = np.load(cache_path)
    sub_vecs = np.ascontiguousarray(z["lb2_sub_vecs"], dtype=np.float32)
    doc_offsets = _group_lb2_2k_offsets(z["lb2_contract_offsets"], target_subvecs=8)
    queries = np.ascontiguousarray(z["lb2_q_vecs"], dtype=np.float32)

    index = MescPrunerIndex.build(sub_vecs, doc_offsets, precision="both", max_caps_per_doc=1)
    assert index.num_docs == 1518
    assert index.med_alpha_mesc_deg <= 16.0
    assert 0.10 <= index.ram_overhead_fraction("int8") <= 0.25

    # Verify 100.00% bit-identical top-10 parity on all 568 real queries for INT8 and FP16
    n_q = queries.shape[0]
    q_prep = prepare_mesc_queries(queries)
    for prec in ("int8", "fp16"):
        ref_i, ref_s = index.search_exact_baseline(
            queries, top_k=10, precision=prec, n_threads=1, prepared_queries=q_prep
        )
        pr_res = index.search(
            queries, top_k=10, precision=prec, n_threads=1, enable_pruning=True, prepared_queries=q_prep
        )
        assert np.array_equal(ref_i, pr_res.indices), f"Real LB2_2K {prec} parity failed!"
        assert float(np.max(np.abs(ref_s - pr_res.scores))) == 0.0
        prune_rate = pr_res.pruned_docs / float(n_q * index.num_docs)
        assert prune_rate > 0.70, f"Expected >70% prune on LB2_2K {prec}, got {prune_rate:.3f}"

    # Verify auto-gate opens on Q=1 T=1 LB2_2K and gives real speedup on stratified queries
    strat_idx = np.linspace(0, queries.shape[0] - 1, 64, dtype=int)
    sample_q = np.ascontiguousarray(queries[strat_idx], dtype=np.float32)
    q_single_preps = [prepare_mesc_queries(sample_q[i : i + 1]) for i in range(sample_q.shape[0])]
    res0 = index.search(
        sample_q[0:1], top_k=10, precision="int8", n_threads=1, enable_pruning="auto", prepared_queries=q_single_preps[0]
    )
    assert res0.used_pruner is True

    # Real wall-clock speedup check (median of 3 paired A/B passes to absorb transient OS jitter)
    for prec, min_speedup in (("int8", 1.8), ("fp16", 2.5)):
        for qp in q_single_preps[:4]:
            index.search_exact_baseline(sample_q[0:1], top_k=10, precision=prec, n_threads=1, prepared_queries=qp)
            index.search(sample_q[0:1], top_k=10, precision=prec, n_threads=1, enable_pruning="auto", prepared_queries=qp)

        ratios: list[float] = []
        for _ in range(3):
            t0 = time.perf_counter()
            for qp in q_single_preps:
                index.search_exact_baseline(sample_q[0:1], top_k=10, precision=prec, n_threads=1, prepared_queries=qp)
            base_ms = (time.perf_counter() - t0) * 1e3

            t1 = time.perf_counter()
            for qp in q_single_preps:
                index.search(sample_q[0:1], top_k=10, precision=prec, n_threads=1, enable_pruning="auto", prepared_queries=qp)
            pruned_ms = (time.perf_counter() - t1) * 1e3
            ratios.append(base_ms / max(pruned_ms, 1e-6))
        assert float(np.median(ratios)) >= min_speedup, f"{prec} median speedup {np.median(ratios):.3f}x < {min_speedup}x"

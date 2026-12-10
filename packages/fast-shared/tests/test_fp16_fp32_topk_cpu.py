"""Pure-CPU unit tests for `fs-shg1` Part B tiled multi-ISA FP16 & FP32 filtered Top-K kernels."""

from __future__ import annotations

import gc
from pathlib import Path
import tracemalloc

import numpy as np
import pytest

from fast_shared import CompactRetrievalIndex, cpu_kernels as ck
from fast_shared.cpu_kernels import (
    detect_cpu_isa,
    pack_allow_bitset,
    search_fp16_topk,
    search_fp32_topk,
)
from fast_shared.retrieval_index import _exact_topk_row


def _available_native_backends() -> list[str]:
    isa = detect_cpu_isa(refresh=False)
    mach = str(isa.get("machine", "")).lower()
    out = ["portable_cpp"]
    if mach in ("arm64", "aarch64") and isa.get("arm_dotprod"):
        out.append("neon")
    elif mach in ("x86_64", "amd64"):
        rec = str(isa.get("recommended_backend", "portable_cpp"))
        if rec not in ("portable_cpp", "numpy"):
            out.append(rec)
    return out


def _reference_exact_topk(
    q_f32: np.ndarray,
    d_vecs: np.ndarray,
    k: int,
    allow_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    was_1d = q_f32.ndim == 1
    q2 = q_f32[None, :] if was_1d else q_f32
    q_n = int(q2.shape[0])
    n_docs = int(d_vecs.shape[0])
    out_i = np.full((q_n, k), -1, dtype=np.int32)
    out_s = np.full((q_n, k), -1e30, dtype=np.float32)
    if q_n == 0 or n_docs == 0:
        return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)
    cand_ids = (
        np.arange(n_docs, dtype=np.int32)
        if allow_mask is None
        else np.flatnonzero(allow_mask).astype(np.int32)
    )
    if cand_ids.size == 0:
        return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)
    sub_f32 = d_vecs.astype(np.float32, copy=False) if allow_mask is None else d_vecs[cand_ids].astype(np.float32, copy=False)
    scores = np.ascontiguousarray(q2.astype(np.float32, copy=False) @ sub_f32.T, dtype=np.float32)
    eff_k = min(int(k), int(cand_ids.size))
    for qi in range(q_n):
        ids, vals = _exact_topk_row(scores[qi], cand_ids, eff_k)
        n_fill = int(ids.size)
        if n_fill > 0:
            out_i[qi, :n_fill] = ids
            out_s[qi, :n_fill] = vals
    return (out_i[0], out_s[0]) if was_1d else (out_i, out_s)


def _make_normed(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    x = rng.standard_normal((n, d)).astype(np.float32)
    if d == 0:
        return x
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.ascontiguousarray(x / np.maximum(norms, np.float32(1e-12)), dtype=np.float32)


# ---------------------------------------------------------------------------
# 1. Exact ID & score parity across Q, D (including odd/tail dims), & backends
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", _available_native_backends())
@pytest.mark.parametrize("dim", [1, 7, 16, 33, 128, 384, 512, 768, 1024])
def test_fp16_and_fp32_topk_parity_across_dims_and_q_cpu(backend: str, dim: int) -> None:
    rng = np.random.default_rng(1000 + dim)
    n_docs = 313
    docs_f32 = _make_normed(rng, n_docs, dim)
    docs_f16 = np.ascontiguousarray(docs_f32, dtype=np.float16)

    for q_n in (1, 3, 4, 16):
        q = _make_normed(rng, q_n, dim)
        k = 10

        ref16_i, ref16_s = _reference_exact_topk(q, docs_f16, k)
        got16_i, got16_s = search_fp16_topk(q, docs_f16, k=k, cpu_backend=backend)
        np16_i, np16_s = search_fp16_topk(q, docs_f16, k=k, use_neon=False, cpu_backend="numpy")

        assert np.array_equal(got16_i, ref16_i), f"fp16 IDs mismatch backend={backend} D={dim} Q={q_n}"
        assert float(np.max(np.abs(got16_s - ref16_s))) <= 1e-5
        assert np.array_equal(np16_i, ref16_i)
        assert float(np.max(np.abs(np16_s - ref16_s))) <= 1e-5

        ref32_i, ref32_s = _reference_exact_topk(q, docs_f32, k)
        got32_i, got32_s = search_fp32_topk(q, docs_f32, k=k, cpu_backend=backend)
        np32_i, np32_s = search_fp32_topk(q, docs_f32, k=k, use_neon=False, cpu_backend="numpy")

        assert np.array_equal(got32_i, ref32_i), f"fp32 IDs mismatch backend={backend} D={dim} Q={q_n}"
        assert float(np.max(np.abs(got32_s - ref32_s))) <= 1e-5
        assert np.array_equal(np32_i, ref32_i)
        assert float(np.max(np.abs(np32_s - ref32_s))) <= 1e-5


@pytest.mark.parametrize("backend", _available_native_backends())
@pytest.mark.parametrize("q_n", [1, 3, 4, 8, 12, 16, 70])
def test_fp16_and_fp32_topk_crossover_q_and_thread_counts_cpu(backend: str, q_n: int) -> None:
    """Exercise NEON 1q/4q, AMX Q>=8/12/16, Q>64 q_tile chunking, and single/multi-thread paths."""
    rng = np.random.default_rng(2026 + q_n)
    n_docs, dim, k = 1537, 131, 12
    docs_f32 = _make_normed(rng, n_docs, dim)
    docs_f16 = np.ascontiguousarray(docs_f32, dtype=np.float16)
    q = _make_normed(rng, q_n, dim)

    mask = (rng.random(n_docs) < 0.65)
    bs = pack_allow_bitset(mask, n_docs)

    for use_mask, use_bs in ((None, None), (mask, bs)):
        ref16_i, ref16_s = _reference_exact_topk(q, docs_f16, k, allow_mask=use_mask)
        ref32_i, ref32_s = _reference_exact_topk(q, docs_f32, k, allow_mask=use_mask)
        for max_threads in (1, 0):
            g16_i, g16_s = search_fp16_topk(
                q, docs_f16, k=k, allow_bitset=use_bs, cpu_backend=backend, max_threads=max_threads
            )
            assert np.array_equal(g16_i, ref16_i)
            assert float(np.max(np.abs(g16_s - ref16_s))) <= 1e-5

            g32_i, g32_s = search_fp32_topk(
                q, docs_f32, k=k, allow_bitset=use_bs, cpu_backend=backend, max_threads=max_threads
            )
            assert np.array_equal(g32_i, ref32_i)
            assert float(np.max(np.abs(g32_s - ref32_s))) <= 1e-5


# ---------------------------------------------------------------------------
# 2. allow_bitset selectivities {None, 0%, 10%, 50%, 80%, 100%} and k > n_allowed
# ---------------------------------------------------------------------------


_SEL_SEED_INDEX: dict[str, int] = {
    "none": 0,
    "0%": 1,
    "sparse_k_gt_n": 2,
    "10%": 3,
    "50%": 4,
    "80%": 5,
    "100%": 6,
}


@pytest.mark.parametrize("backend", _available_native_backends())
@pytest.mark.parametrize("sel", ["none", "0%", "sparse_k_gt_n", "10%", "50%", "80%", "100%"])
def test_fp16_and_fp32_allow_bitset_selectivities_cpu(backend: str, sel: str) -> None:
    rng = np.random.default_rng(3300 + _SEL_SEED_INDEX[sel])
    n_docs, dim, k = 1029, 256, 15
    docs_f32 = _make_normed(rng, n_docs, dim)
    docs_f16 = np.ascontiguousarray(docs_f32, dtype=np.float16)

    if sel == "none":
        mask = None
        bs_u64 = None
    elif sel == "0%":
        mask = np.zeros(n_docs, dtype=np.bool_)
        bs_u64 = pack_allow_bitset(mask, n_docs)
    elif sel == "sparse_k_gt_n":
        mask = np.zeros(n_docs, dtype=np.bool_)
        mask[[0, 63, 64, 512, n_docs - 1]] = True  # 5 < k=15
        bs_u64 = pack_allow_bitset(mask, n_docs)
    elif sel == "100%":
        mask = np.ones(n_docs, dtype=np.bool_)
        bs_u64 = pack_allow_bitset(mask, n_docs)
    else:
        pct = int(sel.rstrip("%"))
        mask = np.zeros(n_docs, dtype=np.bool_)
        mask[rng.choice(n_docs, size=int(n_docs * pct / 100), replace=False)] = True
        bs_u64 = pack_allow_bitset(mask, n_docs)

    for q_n in (1, 4, 16):
        q = _make_normed(rng, q_n, dim)
        ref16_i, ref16_s = _reference_exact_topk(q, docs_f16, k, allow_mask=mask)
        ref32_i, ref32_s = _reference_exact_topk(q, docs_f32, k, allow_mask=mask)

        # Both packed uint64 bitset and bool mask auto-packing
        for bs_arg in (bs_u64,) if mask is None else (bs_u64, mask):
            g16_i, g16_s = search_fp16_topk(q, docs_f16, k=k, allow_bitset=bs_arg, cpu_backend=backend)
            g32_i, g32_s = search_fp32_topk(q, docs_f32, k=k, allow_bitset=bs_arg, cpu_backend=backend)
            assert np.array_equal(g16_i, ref16_i)
            assert np.array_equal(g32_i, ref32_i)
            valid16 = ref16_i >= 0
            valid32 = ref32_i >= 0
            if np.any(valid16):
                assert float(np.max(np.abs(g16_s[valid16] - ref16_s[valid16]))) <= 1e-5
            assert np.all(g16_s[~valid16] == -1e30)
            if np.any(valid32):
                assert float(np.max(np.abs(g32_s[valid32] - ref32_s[valid32]))) <= 1e-5
            assert np.all(g32_s[~valid32] == -1e30)


# ---------------------------------------------------------------------------
# 3. NaN skipping & deterministic smallest-doc-ID tie-breaking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", [*_available_native_backends(), "numpy"])
@pytest.mark.parametrize("q_n", [1, 4, 16])
def test_fp16_and_fp32_nan_handling_and_exact_tie_breaking_cpu(backend: str, q_n: int) -> None:
    use_neon = backend != "numpy"
    n_docs, dim, k = 1280, 64, 8

    # Construct exact integer-valued vectors so dot products are exact floats with exact ties!
    docs_f32 = np.zeros((n_docs, dim), dtype=np.float32)
    docs_f32[:, 0] = 1.0  # baseline score 1.0
    # Tie group of 12 docs spread across worker partitions with identical score 5.0
    tie_ids = [17, 63, 64, 199, 311, 512, 640, 777, 900, 1023, 1100, 1279]
    docs_f32[tie_ids, 0] = 5.0
    # Higher tie group of 3 docs with score 7.0
    top_tie_ids = [42, 600, 1200]
    docs_f32[top_tie_ids, 0] = 7.0
    # Inject NaNs into several doc rows (including one inside what would otherwise be top!)
    nan_doc_ids = [5, 100, 500, 1111]
    docs_f32[nan_doc_ids, 3] = np.nan

    docs_f16 = np.ascontiguousarray(docs_f32, dtype=np.float16)

    q = np.zeros((q_n, dim), dtype=np.float32)
    q[:, 0] = 1.0
    q[:, 3] = 1.0  # multiplies with NaN in nan_doc_ids!
    if q_n >= 4:
        q[2, 5] = np.nan  # entire query row 2 produces all-NaN scores!

    expected_finite_ids = np.array(top_tie_ids + tie_ids[: k - len(top_tie_ids)], dtype=np.int32)
    expected_finite_sc = np.array([7.0] * len(top_tie_ids) + [5.0] * (k - len(top_tie_ids)), dtype=np.float32)

    for fn, d_arr in ((search_fp16_topk, docs_f16), (search_fp32_topk, docs_f32)):
        gi, gs = fn(q, d_arr, k=k, use_neon=use_neon, cpu_backend=backend)
        for qi in range(q_n):
            if q_n >= 4 and qi == 2:
                assert np.all(gi[qi] == -1), f"All-NaN query row must return -1 ({backend})"
                assert np.all(gs[qi] == -1e30)
            else:
                assert np.array_equal(gi[qi], expected_finite_ids), (
                    f"Tie-break/NaN mismatch backend={backend} q_n={q_n}: got {gi[qi]} exp {expected_finite_ids}"
                )
                np.testing.assert_allclose(gs[qi], expected_finite_sc, atol=1e-6)

        # Filtered: keep only 2 of the top_tie_ids + 2 NaN docs + 1 normal doc -> k=8 > 3 valid!
        subset_mask = np.zeros(n_docs, dtype=np.bool_)
        subset_mask[[5, 100, 42, 1200, 311]] = True
        bs = pack_allow_bitset(subset_mask, n_docs)
        fi, fs = fn(q, d_arr, k=k, allow_bitset=bs, use_neon=use_neon, cpu_backend=backend)
        for qi in range(q_n):
            if q_n >= 4 and qi == 2:
                assert np.all(fi[qi] == -1)
                assert np.all(fs[qi] == -1e30)
            else:
                assert fi[qi, :3].tolist() == [42, 1200, 311]
                assert np.all(fi[qi, 3:] == -1)
                np.testing.assert_allclose(fs[qi, :3], [7.0, 7.0, 5.0], atol=1e-6)
                assert np.all(fs[qi, 3:] == -1e30)


# ---------------------------------------------------------------------------
# 4. Edge cases (1D query, N=0, Q=0, D=0, k<=0, bad shapes) + CompactRetrievalIndex
# ---------------------------------------------------------------------------


def test_fp16_fp32_edge_cases_and_compact_index_mmap_cpu(tmp_path: Path) -> None:
    rng = np.random.default_rng(777)
    n_docs, dim = 257, 192
    docs = _make_normed(rng, n_docs, dim)
    q = _make_normed(rng, 5, dim)

    # Validation errors
    with pytest.raises(ValueError, match="k must be positive"):
        search_fp16_topk(q, docs.astype(np.float16), k=0)
    with pytest.raises(ValueError, match="k must be positive"):
        search_fp32_topk(q, docs, k=-1)
    with pytest.raises(ValueError, match="shape"):
        search_fp16_topk(q, docs[:, :64].astype(np.float16), k=5)
    with pytest.raises(ValueError, match="shape"):
        search_fp32_topk(q, docs[:, :64], k=5)

    # Empty N=0, Q=0, D=0, 1D query
    for fn, dt in ((search_fp16_topk, np.float16), (search_fp32_topk, np.float32)):
        i0, s0 = fn(q, np.empty((0, dim), dtype=dt), k=4)
        assert i0.shape == (5, 4) and np.all(i0 == -1) and np.all(s0 == -1e30)

        iq0, sq0 = fn(np.empty((0, dim), dtype=np.float32), docs.astype(dt), k=4)
        assert iq0.shape == (0, 4) and sq0.shape == (0, 4)

        id0, sd0 = fn(np.empty((2, 0), dtype=np.float32), np.empty((10, 0), dtype=dt), k=4)
        assert np.array_equal(id0[0], np.array([0, 1, 2, 3], dtype=np.int32))
        assert np.all(sd0 == 0.0)

        i1d, s1d = fn(q[0], docs.astype(dt), k=6)
        i2d, s2d = fn(q[:1], docs.astype(dt), k=6)
        assert i1d.shape == (6,) and s1d.shape == (6,)
        assert np.array_equal(i1d, i2d[0])
        np.testing.assert_allclose(s1d, s2d[0], atol=1e-6)

    # CompactRetrievalIndex unfiltered, filtered, use_neon=False parity, & read-only mmap roundtrip
    allow_mask = (np.arange(n_docs) % 3) != 0
    allow_ids = np.flatnonzero(allow_mask).astype(np.int32)
    for mode in ("fp16", "fp32"):
        idx_np = CompactRetrievalIndex(docs, mode=mode, use_neon=False)
        idx_cpp = CompactRetrievalIndex(docs, mode=mode, use_neon=True, cpu_backend="auto")
        idx_port = CompactRetrievalIndex(docs, mode=mode, use_neon=True, cpu_backend="portable_cpp")

        # Unfiltered (1D and 2D)
        ref_i, ref_s = idx_np.search(q, k=10)
        cpp_i, cpp_s = idx_cpp.search(q, k=10)
        port_i, port_s = idx_port.search(q, k=10)
        assert np.array_equal(cpp_i, ref_i)
        assert np.array_equal(port_i, ref_i)
        assert float(np.max(np.abs(cpp_s - ref_s))) <= 1e-5
        assert float(np.max(np.abs(port_s - ref_s))) <= 1e-5
        assert idx_port.resolved_cpu_backend == "portable_cpp"

        i1_ref, s1_ref = idx_np.search(q[0], k=10)
        i1_cpp, s1_cpp = idx_cpp.search(q[0], k=10)
        assert i1_cpp.shape == (10,) and np.array_equal(i1_cpp, i1_ref)
        assert float(np.max(np.abs(s1_cpp - s1_ref))) <= 1e-5

        # Filtered (allow_mask and allow_ids)
        fref_i, fref_s = idx_np.search(q, k=10, allow_mask=allow_mask)
        fcpp_i, fcpp_s = idx_cpp.search(q, k=10, allow_mask=allow_mask)
        fids_i, fids_s = idx_cpp.search(q, k=10, allow_ids=allow_ids)
        assert np.array_equal(fcpp_i, fref_i)
        assert np.array_equal(fids_i, fref_i)
        assert float(np.max(np.abs(fcpp_s - fref_s))) <= 1e-5
        assert float(np.max(np.abs(fids_s - fref_s))) <= 1e-5

        # Read-only mmap roundtrip (verifies zero-copy view on non-writeable mmap arrays!)
        mm_dir = tmp_path / f"mm_{mode}"
        idx_cpp.save_mmap(mm_dir)
        with CompactRetrievalIndex.load_mmap(mm_dir, use_neon=True, cpu_backend="auto") as mm_idx:
            assert mm_idx.dense_vecs is not None
            assert not mm_idx.dense_vecs.flags.writeable
            mi, ms = mm_idx.search(q, k=10)
            mfi, mfs = mm_idx.search(q, k=10, allow_mask=allow_mask)
            assert np.array_equal(mi, ref_i)
            assert float(np.max(np.abs(ms - ref_s))) <= 1e-5
            assert np.array_equal(mfi, fref_i)
            assert float(np.max(np.abs(mfs - fref_s))) <= 1e-5


# ---------------------------------------------------------------------------
# 5. Zero full-index FP32 copy guarantee: tracemalloc peak < 2 MiB on 16K x 1024
# ---------------------------------------------------------------------------


def test_fp16_and_fp32_tracemalloc_temp_ram_under_2mib_on_16k_x_1024_cpu() -> None:
    rng = np.random.default_rng(909)
    n_docs, dim, k = 16384, 1024, 10
    # 16K x 1024 FP32 copy would be 64 MiB; tiled C++ path must stay << 2 MiB!
    docs = _make_normed(rng, n_docs, dim)
    q1 = _make_normed(rng, 1, dim)
    q16 = _make_normed(rng, 16, dim)
    mask80 = np.zeros(n_docs, dtype=np.bool_)
    mask80[rng.choice(n_docs, size=int(n_docs * 0.8), replace=False)] = True
    bs80 = pack_allow_bitset(mask80, n_docs)

    idx_f16 = CompactRetrievalIndex(docs, mode="fp16", use_neon=True, cpu_backend="auto")
    idx_f32 = CompactRetrievalIndex(docs, mode="fp32", use_neon=True, cpu_backend="auto")
    assert idx_f16.dense_vecs is not None and idx_f32.dense_vecs is not None

    # Warmup JIT compilation before tracemalloc
    idx_f16.search(q1, k=k)
    idx_f32.search(q1, k=k)

    def _peak_mib(fn) -> float:
        gc.collect()
        tracemalloc.start()
        try:
            fn()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        return peak / (1024.0 * 1024.0)

    for label, fn in (
        ("idx_fp16_q1_unfilt", lambda: idx_f16.search(q1, k=k)),
        ("idx_fp16_q16_unfilt", lambda: idx_f16.search(q16, k=k)),
        ("idx_fp16_q1_80%", lambda: idx_f16.search(q1, k=k, allow_mask=mask80)),
        ("idx_fp16_q16_80%", lambda: idx_f16.search(q16, k=k, allow_mask=mask80)),
        ("idx_fp32_q1_unfilt", lambda: idx_f32.search(q1, k=k)),
        ("idx_fp32_q16_80%", lambda: idx_f32.search(q16, k=k, allow_mask=mask80)),
        ("direct_fp16_q16_80%", lambda: search_fp16_topk(q16, idx_f16.dense_vecs, k=k, allow_bitset=bs80)),
        ("direct_fp32_q16_80%", lambda: search_fp32_topk(q16, idx_f32.dense_vecs, k=k, allow_bitset=bs80)),
    ):
        peak_mib = _peak_mib(fn)
        assert peak_mib < 2.0, f"{label} allocated {peak_mib:.3f} MiB (expected < 2.0 MiB!)"
        if label.startswith("direct_"):
            assert peak_mib < 0.1, f"{label} allocated {peak_mib:.3f} MiB (expected < 0.1 MiB!)"

    # Verify exported in cpu_kernels.__all__
    assert "search_fp16_topk" in ck.__all__
    assert "search_fp32_topk" in ck.__all__


# ---------------------------------------------------------------------------
# 6. Hardening edge cases: dirty trailing/short bitset, unaligned/strided views,
#    fp16/fp64 queries, and ±inf / < -1e30 extreme scores
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", [*_available_native_backends(), "numpy"])
def test_fp16_and_fp32_dirty_trailing_and_short_allow_bitset_cpu(backend: str) -> None:
    use_neon = backend != "numpy"
    rng = np.random.default_rng(4242)
    n_docs, dim, k = 135, 64, 10  # N % 64 == 7 -> 57 trailing bits in word 2
    docs_f32 = _make_normed(rng, n_docs, dim)
    docs_f16 = np.ascontiguousarray(docs_f32, dtype=np.float16)
    q = _make_normed(rng, 4, dim)

    rem = n_docs % 64
    dirty_high_mask = np.uint64((~((1 << rem) - 1)) & 0xFFFFFFFFFFFFFFFF)

    # 1. Dirty trailing bits on empty, partial, and 100%-allowed masks
    for mask in (
        np.zeros(n_docs, dtype=np.bool_),
        (np.arange(n_docs) % 5) == 0,
        np.ones(n_docs, dtype=np.bool_),
    ):
        clean_bs = pack_allow_bitset(mask, n_docs)
        dirty_bs = clean_bs.copy()
        dirty_bs[-1] |= dirty_high_mask
        for fn, d_arr in ((search_fp16_topk, docs_f16), (search_fp32_topk, docs_f32)):
            ci, cs = fn(q, d_arr, k=k, allow_bitset=clean_bs, use_neon=use_neon, cpu_backend=backend)
            di, ds = fn(q, d_arr, k=k, allow_bitset=dirty_bs, use_neon=use_neon, cpu_backend=backend)
            assert np.array_equal(di, ci)
            assert np.all(di < n_docs)
            np.testing.assert_allclose(ds, cs, atol=1e-6)

    # 2. Short bitset (only 1 uint64 word covering docs 0..63 on N=135)
    short_mask = np.zeros(n_docs, dtype=np.bool_)
    short_mask[:64] = (np.arange(64) % 3) == 0
    short_bs = pack_allow_bitset(short_mask[:64], 64)
    assert short_bs.size == 1
    for fn, d_arr in ((search_fp16_topk, docs_f16), (search_fp32_topk, docs_f32)):
        ref_i, ref_s = _reference_exact_topk(q, d_arr, k, allow_mask=short_mask)
        got_i, got_s = fn(q, d_arr, k=k, allow_bitset=short_bs, use_neon=use_neon, cpu_backend=backend)
        assert np.array_equal(got_i, ref_i)
        assert np.all(got_i < 64)
        np.testing.assert_allclose(got_s, ref_s, atol=1e-5)


@pytest.mark.parametrize("backend", [*_available_native_backends(), "numpy"])
def test_fp16_and_fp32_strided_unaligned_views_and_query_dtypes_cpu(backend: str) -> None:
    use_neon = backend != "numpy"
    rng = np.random.default_rng(5151)
    n_docs, dim, k = 128, 72, 8
    docs_f32 = _make_normed(rng, n_docs, dim)
    docs_f16 = np.ascontiguousarray(docs_f32, dtype=np.float16)
    q_f32 = _make_normed(rng, 5, dim)

    # Non-contiguous views (strided slice & Fortran order) + byte-unaligned buffer views
    f16_strided = np.repeat(docs_f16, 2, axis=0)[::2]
    f32_fortran = np.asfortranarray(docs_f32)
    assert not f16_strided.flags.c_contiguous
    assert not f32_fortran.flags.c_contiguous

    raw_d16 = bytearray(1 + docs_f16.nbytes)
    raw_d16[1:] = docs_f16.tobytes()
    d16_unaligned = np.frombuffer(raw_d16, dtype=np.float16, offset=1).reshape(n_docs, dim)
    assert not d16_unaligned.flags.aligned

    raw_d32 = bytearray(1 + docs_f32.nbytes)
    raw_d32[1:] = docs_f32.tobytes()
    d32_unaligned = np.frombuffer(raw_d32, dtype=np.float32, offset=1).reshape(n_docs, dim)
    assert not d32_unaligned.flags.aligned

    raw_q32 = bytearray(1 + q_f32.nbytes)
    raw_q32[1:] = q_f32.tobytes()
    q32_unaligned = np.frombuffer(raw_q32, dtype=np.float32, offset=1).reshape(q_f32.shape)
    assert not q32_unaligned.flags.aligned

    ref16_i, ref16_s = _reference_exact_topk(q_f32, docs_f16, k)
    ref32_i, ref32_s = _reference_exact_topk(q_f32, docs_f32, k)

    for q_in, d_in in (
        (q_f32, f16_strided),
        (q32_unaligned, d16_unaligned),
        (q_f32.astype(np.float64), docs_f16),
    ):
        gi, gs = search_fp16_topk(q_in, d_in, k=k, use_neon=use_neon, cpu_backend=backend)
        assert np.array_equal(gi, ref16_i)
        assert float(np.max(np.abs(gs - ref16_s))) <= 1e-5

    # float16 query parity against float16-cast reference
    q_f16 = q_f32.astype(np.float16)
    ref16_q16_i, ref16_q16_s = _reference_exact_topk(q_f16.astype(np.float32), docs_f16, k)
    gi_q16, gs_q16 = search_fp16_topk(q_f16, docs_f16, k=k, use_neon=use_neon, cpu_backend=backend)
    assert np.array_equal(gi_q16, ref16_q16_i)
    assert float(np.max(np.abs(gs_q16 - ref16_q16_s))) <= 1e-5

    for q_in, d_in in (
        (q_f32, f32_fortran),
        (q32_unaligned, d32_unaligned),
        (q_f32.astype(np.float64), docs_f32),
    ):
        gi, gs = search_fp32_topk(q_in, d_in, k=k, use_neon=use_neon, cpu_backend=backend)
        assert np.array_equal(gi, ref32_i)
        assert float(np.max(np.abs(gs - ref32_s))) <= 1e-5

    ref32_q16_i, ref32_q16_s = _reference_exact_topk(q_f16.astype(np.float32), docs_f32, k)
    gi32_q16, gs32_q16 = search_fp32_topk(q_f16, docs_f32, k=k, use_neon=use_neon, cpu_backend=backend)
    assert np.array_equal(gi32_q16, ref32_q16_i)
    assert float(np.max(np.abs(gs32_q16 - ref32_q16_s))) <= 1e-5


@pytest.mark.parametrize("backend", [*_available_native_backends(), "numpy"])
@pytest.mark.parametrize("q_n", [1, 16])
def test_fp16_and_fp32_inf_and_below_sentinel_scores_cpu(backend: str, q_n: int) -> None:
    """Verify +inf, -inf, and finite scores < -1e30 are preserved (never dropped as sentinel)."""
    use_neon = backend != "numpy"
    n_docs, dim, k = 96, 32, 6
    # Use all-ones queries and uniform rows (no 0 * inf = NaN!)
    q = np.ones((q_n, dim), dtype=np.float32)

    # Case A: +inf ties (docs 11, 77), normal finite (docs 3, 50), -inf ties (docs 2, 90), rest < -1e30
    d32 = np.full((n_docs, dim), np.float32(-1e33), dtype=np.float32)  # dot = -3.2e34 < -1e30!
    d32[[11, 77], :] = np.float32(np.inf)
    d32[3, :] = np.float32(2.0)
    d32[50, :] = np.float32(-1.0)
    d32[[2, 90], :] = np.float32(-np.inf)

    # Top-6: +inf (11, 77), 64.0 (3), -32.0 (50), then smallest-ID -3.2e34 ties (0, 1) — NOT dropped!
    i32, s32 = search_fp32_topk(q, d32, k=k, use_neon=use_neon, cpu_backend=backend)
    for qi in range(q_n):
        assert i32[qi].tolist() == [11, 77, 3, 50, 0, 1]
        assert np.isposinf(s32[qi, 0]) and np.isposinf(s32[qi, 1])
        assert s32[qi, 4] < -1e30 and np.isfinite(s32[qi, 4])

    # Case B: Only -inf and < -1e30 docs (verify -inf is validly returned and tie-broken by smallest ID)
    d32_neg = np.full((n_docs, dim), np.float32(-np.inf), dtype=np.float32)
    d32_neg[40, :] = np.float32(-1e34)  # dot = -3.2e35 < -1e30, still > -inf!
    i32_n, s32_n = search_fp32_topk(q, d32_neg, k=4, use_neon=use_neon, cpu_backend=backend)
    for qi in range(q_n):
        assert i32_n[qi].tolist() == [40, 0, 1, 2]
        assert np.isfinite(s32_n[qi, 0]) and s32_n[qi, 0] < -1e30
        assert np.all(np.isneginf(s32_n[qi, 1:]))

    # Case C: FP16 +inf, -inf, and < -1e30 (via large query magnitude * -1.0 fp16)
    q_big = np.full((q_n, dim), np.float32(1e32), dtype=np.float32)
    d16 = np.full((n_docs, dim), np.float16(-1.0), dtype=np.float16)  # dot = -3.2e33 < -1e30!
    d16[[9, 70], :] = np.float16(np.inf)
    d16[[4, 80], :] = np.float16(-np.inf)
    d16[5, :] = np.float16(0.5)
    i16, s16 = search_fp16_topk(q_big, d16, k=5, use_neon=use_neon, cpu_backend=backend)
    for qi in range(q_n):
        assert i16[qi].tolist() == [9, 70, 5, 0, 1]
        assert np.isposinf(s16[qi, 0]) and np.isposinf(s16[qi, 1])
        assert s16[qi, 3] < -1e30 and np.isfinite(s16[qi, 3])


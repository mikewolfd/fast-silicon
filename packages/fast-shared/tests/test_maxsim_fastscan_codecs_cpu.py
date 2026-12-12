"""Pure-CPU tests for `fs-mu36` multi-ISA SIMD Fused MaxSim FastScan & `[J0-1]` (`fs-o1qs`).

Covers:
  1. `[J0-1]` (`fs-o1qs`) Sabin-Gray zero-norm doc `+0.50` phantom-score fix across
     `build()`, `append()`, `write_vpack_v3`/`open_vpack_v3`, `reconstruct_vector`,
     `prepare_queries_cpu`, and all 4 codecs (`gw1b_fwht`, `pq4d_c16`, `e8_2b`, `l5_r4`).
  2. `[J0-1]` `score_dense`/`score_maxsim` `fastscan=True` defaults (`pq4d_c16` `int21`
     FastScan) and `rerank_maxsim_fp16_metal` wiring via pure-CPU mock (zero GPU).
  3. `fs-mu36` Part A: `gw1b_1bq` Multi-ISA Dense + Fused MaxSim (`scores`/`topk`) with
     `allow_bitset`, `doc_ids`, `agg in {sum, mean, max}`, empty docs, `Q_toks={0,1,4,16,80}`,
     NaN propagation, and `query_bits=4` isolation on `gw1b_4bq`.
  4. `fs-mu36` Part B: `e8_2b` & `l5_r4` Zero-Mat Fused `int18` MaxSim (`scores`/`topk`)
     across `compand_mode in {none, dg_55_75, dg_65_75}`, `symmetric in {True, False}`,
     tile-straddling doc boundaries (16-vec & 32-vec tiles), multi-`Q_CHUNK` (`Q_toks=80`),
     `allow_bitset`, `doc_ids`, empty docs, and cross-backend (`neon`/`portable_cpp`/`numpy`).
  5. End-to-end `DC-MaxSim` (`score_dc_maxsim`, `search_dc_maxsim`) across all 4 codecs,
     `neg_agg in {sum, mean, max}`, sparse `allow_ids`, and dense `allow_bitset`.
  6. Rosetta 2 `arch -x86_64` live execution parity for `sse42`, `avx2`
     (`ROSETTA_ADVERTISE_AVX=1`), and `portable_cpp` compiled with `-Wall -Wextra -Werror`.
"""

from __future__ import annotations

import functools
import inspect
import os
import platform
import subprocess
import tracemalloc
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fast_shared import cpu_kernels as ck
from fast_shared import vpack_compressed as vc


def _unit_vecs(rng: np.random.Generator, n: int, dim: int) -> np.ndarray:
    x = rng.standard_normal((n, dim), dtype=np.float32)
    x /= np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), np.float32(1e-12))
    return np.ascontiguousarray(x, dtype=np.float32)


def _straddling_doc_offsets(lengths: list[int]) -> np.ndarray:
    offs = np.zeros((len(lengths) + 1,), dtype=np.int32)
    np.cumsum(np.asarray(lengths, dtype=np.int32), out=offs[1:])
    return offs


def _ref_maxsim_agg(
    tok_scores: np.ndarray,
    doc_offsets: np.ndarray,
    *,
    agg: str = "sum",
    allow_mask: np.ndarray | None = None,
) -> np.ndarray:
    n_docs = int(doc_offsets.size) - 1
    q_toks = int(tok_scores.shape[0])
    out = np.full((n_docs,), np.float32(-1e30), dtype=np.float32)
    for d in range(n_docs):
        if allow_mask is not None and not bool(allow_mask[d]):
            continue
        j0, j1 = int(doc_offsets[d]), int(doc_offsets[d + 1])
        if j1 <= j0:
            continue
        if q_toks == 0:
            out[d] = np.float32(0.0)
            continue
        q_max = np.max(tok_scores[:, j0:j1], axis=1)
        if agg == "max":
            out[d] = np.float32(np.max(q_max))
        elif agg == "mean":
            out[d] = np.float32(np.sum(q_max, dtype=np.float32) / np.float32(q_toks))
        else:
            out[d] = np.float32(np.sum(q_max, dtype=np.float32))
    return out


def _ref_topk_from_scores(scores: np.ndarray, k: int, allow_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    n_docs = int(scores.size)
    out_i = np.full((k,), -1, dtype=np.int32)
    out_s = np.full((k,), np.float32(-1e30), dtype=np.float32)
    cand = np.flatnonzero(allow_mask) if allow_mask is not None else np.arange(n_docs, dtype=np.int32)
    valid = cand[~np.isnan(scores[cand])]
    if valid.size == 0:
        return out_i, out_s
    order = np.lexsort((valid, -scores[valid]))[: min(k, int(valid.size))]
    take = int(order.size)
    out_i[:take] = valid[order].astype(np.int32)
    out_s[:take] = scores[valid[order]].astype(np.float32)
    return out_i, out_s


# ---------------------------------------------------------------------------
# 1. [J0-1] fs-o1qs Sabin-Gray Zero-Norm Empty-Doc +0.50 Phantom-Score Fix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "codec,l5_cm",
    [
        ("gw1b_fwht", "none"),
        ("pq4d_c16", "none"),
        ("e8_2b", "none"),
        ("l5_r4", "none"),
        ("l5_r4", "dg_55_75"),
        ("l5_r4", "dg_65_75"),
    ],
)
def test_fs_o1qs_zero_norm_docs_score_exact_zero_and_preserve_mu(
    tmp_path: Path, codec: str, l5_cm: str
) -> None:
    rng = np.random.default_rng(42)
    dim = 128
    # Biased corpus so ||mu_f32|| is large (triggers worst-case +0.50 phantom bias if unfixed!)
    base = _unit_vecs(rng, 24, dim)
    bias_dir = _unit_vecs(rng, 1, dim)[0]
    nz_vecs = base * np.float32(0.35) + bias_dir[None, :] * np.float32(0.95)
    nz_vecs /= np.linalg.norm(nz_vecs, axis=-1, keepdims=True)
    assert float(np.linalg.norm(np.mean(nz_vecs, axis=0))) > 0.85

    # Interleave zero-norm docs at indices 0, 7, 15, 27
    zero_positions = [0, 7, 15, 27]
    total_n = len(nz_vecs) + len(zero_positions)
    mixed = np.zeros((total_n, dim), dtype=np.float32)
    nz_positions = [i for i in range(total_n) if i not in zero_positions]
    mixed[nz_positions] = nz_vecs

    q_unit = _unit_vecs(rng, 5, dim)
    q_zero = np.zeros((2, dim), dtype=np.float32)

    idx_clean = vc.CompressedVPackIndex.build(
        nz_vecs, codec=codec, include_rerank_fp16=True, pq_iters=6, l5_compand_mode=l5_cm, use_metal=False
    )
    idx_mix = vc.CompressedVPackIndex.build(
        mixed, codec=codec, include_rerank_fp16=True, pq_iters=6, l5_compand_mode=l5_cm, use_metal=False
    )

    # Zero-norm docs must be excluded from mu_f32 so corpus mean is bit-exact identical
    assert np.array_equal(idx_mix.mu_f32, idx_clean.mu_f32)

    # Dense scoring across query_bits / fastscan paths must score zero-norm docs EXACTLY 0.0 (not +0.50!)
    if codec == "gw1b_fwht":
        for qb in (1, 4):
            sc_mix = idx_mix.score_dense(q_unit, use_metal=False, query_bits=qb)
            sc_clean = idx_clean.score_dense(q_unit, use_metal=False, query_bits=qb)
            assert np.all(sc_mix[:, zero_positions] == np.float32(0.0))
            assert np.allclose(sc_mix[:, nz_positions], sc_clean, atol=1e-5)
            # Also verify NumPy fallback path
            _, q_bits, q_norm, q_const = vc.prepare_queries_cpu(
                q_unit, idx_mix.mu_f32, idx_mix._r1_f32, idx_mix._r2_f32
            )
            sc_np = vc.gw1b_score_dense_cpu(
                q_bits, q_norm, q_const, idx_mix.codes_u32, idx_mix.norms_f16, dim, use_fastscan=False
            )
            assert np.all(sc_np[:, zero_positions] == np.float32(0.0))
    elif codec == "pq4d_c16":
        for fs in (True, False):
            sc_mix = idx_mix.score_dense(q_unit, use_metal=False, fastscan=fs)
            sc_clean = idx_clean.score_dense(q_unit, use_metal=False, fastscan=fs)
            assert np.all(sc_mix[:, zero_positions] == np.float32(0.0))
            assert np.allclose(sc_mix[:, nz_positions], sc_clean, atol=1e-5)
    else:
        sc_mix = idx_mix.score_dense(q_unit, use_metal=False)
        sc_clean = idx_clean.score_dense(q_unit, use_metal=False)
        assert np.all(sc_mix[:, zero_positions] == np.float32(0.0))
        assert np.allclose(sc_mix[:, nz_positions], sc_clean, atol=1e-5)

    # Zero-norm query against zero-norm docs is exact 0.0; against non-zero docs is near 0.0 (not +0.50!)
    sc_qz = idx_mix.score_dense(q_zero, use_metal=False)
    assert np.all(sc_qz[:, zero_positions] == np.float32(0.0))
    assert float(np.max(np.abs(sc_qz[:, nz_positions]))) < 0.25

    # search_dense with negative-dot query: zero-norm docs score 0.0 (never +0.50!)
    q_neg_dir = (-bias_dir)[None, :]
    for rr_r in (0, 8):
        top_i, top_s = idx_mix.search_dense(q_neg_dir, k=6, rerank_top_r=rr_r, use_metal=False)
        for did, sc in zip(top_i[0].tolist(), top_s[0].tolist()):
            if did in zero_positions:
                assert sc == pytest.approx(0.0, abs=1e-6)

    # reconstruct_vector returns exact zeros both WITH and WITHOUT rerank_fp16
    for zp in zero_positions:
        assert np.array_equal(idx_mix.reconstruct_vector(zp), np.zeros((dim,), dtype=np.float32))
    idx_no_rr = vc.CompressedVPackIndex.build(
        mixed, codec=codec, include_rerank_fp16=False, pq_iters=6, l5_compand_mode=l5_cm, use_metal=False
    )
    for zp in zero_positions:
        assert np.array_equal(idx_no_rr.reconstruct_vector(zp), np.zeros((dim,), dtype=np.float32))

    # MaxSim: doc 0 is [zero_tok], doc 1 is [nz_tok, nz_tok], doc 2 is [zero_tok, zero_tok]
    ms_vecs = np.vstack([np.zeros((1, dim), dtype=np.float32), nz_vecs[:2], np.zeros((2, dim), dtype=np.float32), nz_vecs[2:6]])
    ms_offs = np.array([0, 1, 3, 5, 9], dtype=np.int32)
    idx_ms = vc.CompressedVPackIndex.build(
        ms_vecs, codec=codec, doc_offsets=ms_offs, include_rerank_fp16=False, pq_iters=6, l5_compand_mode=l5_cm, use_metal=False
    )
    ms_sc = idx_ms.score_maxsim(q_unit[:3], use_metal=False)
    assert ms_sc[0] == np.float32(0.0)
    assert ms_sc[2] == np.float32(0.0)

    # append() zero-norm docs to a clean index
    n_before = idx_clean.num_vectors
    idx_clean.append(np.vstack([np.zeros((2, dim), dtype=np.float32), nz_vecs[:1]]), use_metal=False)
    sc_app = idx_clean.score_dense(q_unit, use_metal=False)
    assert np.all(sc_app[:, n_before : n_before + 2] == np.float32(0.0))

    # .vpack v3 write / mmap open round-trip preserves exact 0.0 zero-norm sentinel
    vp = tmp_path / f"zero_norm_{codec}_{l5_cm}.vpack"
    vc.write_vpack_v3(
        vp,
        mixed,
        [[i] for i in range(total_n)],
        codec=codec,
        include_rerank_fp16=False,
        pq_iters=6,
        l5_compand_mode=l5_cm,
        use_metal=False,
    )
    with vc.open_vpack_v3(vp) as handle:
        sc_rt = handle.index.score_dense(q_unit, use_metal=False)
        assert np.all(sc_rt[:, zero_positions] == np.float32(0.0))
        for zp in zero_positions:
            assert np.array_equal(handle.index.reconstruct_vector(zp), np.zeros((dim,), dtype=np.float32))


@pytest.mark.parametrize("codec", ["gw1b_fwht", "pq4d_c16", "e8_2b", "l5_r4"])
def test_fs_o1qs_all_zero_corpus_no_nans(codec: str) -> None:
    rng = np.random.default_rng(99)
    dim = 128
    zeros = np.zeros((8, dim), dtype=np.float32)
    offs = np.array([0, 2, 4, 4, 8], dtype=np.int32)
    q = _unit_vecs(rng, 3, dim)
    idx = vc.CompressedVPackIndex.build(zeros, codec=codec, doc_offsets=offs, include_rerank_fp16=True, pq_iters=4, use_metal=False)
    assert np.all(idx.mu_f32 == np.float32(0.0))
    sc_d = idx.score_dense(q, use_metal=False)
    assert not np.any(np.isnan(sc_d))
    assert np.all(sc_d == np.float32(0.0))
    sc_m = idx.score_maxsim(q, use_metal=False)
    assert sc_m[0] == np.float32(0.0)
    assert sc_m[1] == np.float32(0.0)
    assert sc_m[2] == np.float32(-1e30)
    assert sc_m[3] == np.float32(0.0)


# ---------------------------------------------------------------------------
# 2. [J0-1] Default fastscan=True & rerank_maxsim_fp16_metal Wiring (Zero GPU)
# ---------------------------------------------------------------------------


def test_j0_1_fastscan_defaults_and_pq4d_int21_parity() -> None:
    assert inspect.signature(vc.CompressedVPackIndex.score_dense).parameters["fastscan"].default is True
    assert inspect.signature(vc.CompressedVPackIndex.score_maxsim).parameters["fastscan"].default is True
    assert inspect.signature(vc.CompressedVPackIndex.score_dc_maxsim).parameters["fastscan"].default is True
    assert inspect.signature(vc.score_dc_maxsim).parameters["fastscan"].default is True

    rng = np.random.default_rng(123)
    dim = 128
    vecs = _unit_vecs(rng, 256, dim)
    vecs[0] = 0.0
    vecs[131] = 0.0
    offs = _straddling_doc_offsets([16] * 16)
    q = _unit_vecs(rng, 6, dim)

    idx = vc.CompressedVPackIndex.build(vecs, codec="pq4d_c16", doc_offsets=offs, include_rerank_fp16=False, pq_iters=6, use_metal=False)
    sc_fs = idx.score_dense(q, use_metal=False)  # fastscan=True default -> int21
    sc_ex = idx.score_dense(q, use_metal=False, fastscan=False)
    assert float(np.max(np.abs(sc_fs - sc_ex))) < 1e-5
    assert np.all(sc_fs[:, [0, 131]] == np.float32(0.0))

    ms_fs = idx.score_maxsim(q, use_metal=False, fastscan_polish_top_r=16)
    ms_ex = idx.score_maxsim(q, use_metal=False, fastscan=False)
    assert float(np.max(np.abs(ms_fs - ms_ex))) < 1e-5


def test_j0_1_search_maxsim_wires_rerank_maxsim_fp16_metal_pure_cpu_mock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(77)
    dim = 128
    vecs = _unit_vecs(rng, 48, dim)
    offs = _straddling_doc_offsets([4] * 12)
    q = _unit_vecs(rng, 3, dim)

    idx = vc.CompressedVPackIndex.build(vecs, codec="gw1b_fwht", doc_offsets=offs, include_rerank_fp16=True, use_metal=False)

    calls: list[dict[str, Any]] = []

    class _FakeMxArray(np.ndarray):
        def astype(self, dtype: Any, *args: Any, **kwargs: Any) -> Any:
            return np.asarray(self, dtype=dtype).view(_FakeMxArray)

    fake_mx = types.SimpleNamespace(
        float16=np.float16,
        float32=np.float32,
        int32=np.int32,
        array=lambda x, dtype=None: np.asarray(x, dtype=dtype).view(_FakeMxArray),
        eval=lambda *args: None,
    )

    def _fake_rerank_metal(stage1_scores: Any, q_f16: Any, rr_f16: Any, doc_offs: Any, *, top_r: int, top_k: int) -> tuple[Any, Any]:
        calls.append({"top_r": top_r, "top_k": top_k, "q_shape": tuple(q_f16.shape)})
        s1 = np.asarray(stage1_scores, dtype=np.float32)
        cands = np.argsort(-s1)[:top_r].astype(np.int32)
        qf = np.asarray(q_f16, dtype=np.float32)
        rr = np.asarray(rr_f16, dtype=np.float32)
        of = np.asarray(doc_offs, dtype=np.int32)
        sc = np.array(
            [float(np.sum(np.max(qf @ rr[int(of[d]) : int(of[d + 1])].T, axis=1))) for d in cands],
            dtype=np.float32,
        )
        order = np.lexsort((cands, -sc))[:top_k]
        return fake_mx.array(cands[order], dtype=np.int32), fake_mx.array(sc[order], dtype=np.float32)

    # First verify CPU path does NOT call rerank_maxsim_fp16_metal
    monkeypatch.setattr(vc, "rerank_maxsim_fp16_metal", _fake_rerank_metal)
    cpu_i, cpu_s = idx.search_maxsim(q, k=4, rerank_top_r=8, use_metal=False)
    assert len(calls) == 0

    # Now mock Metal active (still 100% pure CPU, zero MLX/GPU touched!)
    monkeypatch.setattr(vc, "_resolve_use_metal", lambda use_metal: fake_mx if use_metal is not False else None)
    monkeypatch.setattr(
        idx,
        "_get_mlx_buffers",
        lambda mx, need_rerank=False: {
            "mu": idx.mu_f32,
            "r1": idx._r1_f32,
            "r2": idx._r2_f32,
            "codes": idx.codes_u32,
            "norms": idx.norms_f16,
            "doc_offsets": offs,
            "rerank_fp16": fake_mx.array(idx.rerank_fp16, dtype=np.float16),
        },
    )
    monkeypatch.setattr(
        vc,
        "_q_center_fwht_signs_metal",
        lambda q_mx, mu, r1, r2: vc.prepare_queries_cpu(np.asarray(q_mx), mu, r1, r2)[1:],
    )
    monkeypatch.setattr(
        vc,
        "gw1b_maxsim_score_metal",
        lambda qb, qn, qc, codes, norms, doffs, d, *, agg: ck.gw1b_1bq_score_maxsim_fast(qb, qn, qc, codes, norms, doffs, d, agg=agg),
    )

    mtl_i, mtl_s = idx.search_maxsim(q, k=4, rerank_top_r=8, use_metal=True)
    assert len(calls) == 1
    assert calls[0] == {"top_r": 8, "top_k": 8, "q_shape": (3, dim)}
    assert np.array_equal(mtl_i, cpu_i)
    assert np.allclose(mtl_s, cpu_s, atol=1e-5)

    # P1-2: Tied rerank scores returned in arbitrary/reverse GPU argsort order must
    # still select lowest doc IDs [0, 1, 2, 3] because search_maxsim passes top_k=eff_r
    # and lexsort-slices [:eff_k] in Python!
    def _fake_rerank_metal_tied(stage1_scores: Any, q_f16: Any, rr_f16: Any, doc_offs: Any, *, top_r: int, top_k: int) -> tuple[Any, Any]:
        calls.append({"top_r": top_r, "top_k": top_k, "tied": True})
        rev_ids = np.arange(top_r - 1, -1, -1, dtype=np.int32)[:top_k]
        tied_sc = np.full((rev_ids.size,), np.float32(1.25), dtype=np.float32)
        return fake_mx.array(rev_ids, dtype=np.int32), fake_mx.array(tied_sc, dtype=np.float32)

    monkeypatch.setattr(vc, "rerank_maxsim_fp16_metal", _fake_rerank_metal_tied)
    tied_i, tied_s = idx.search_maxsim(q, k=4, rerank_top_r=8, use_metal=True)
    assert calls[-1] == {"top_r": 8, "top_k": 8, "tied": True}
    assert np.array_equal(tied_i, np.array([0, 1, 2, 3], dtype=np.int32))
    assert np.all(tied_s == np.float32(1.25))

    # P1-2: total_q == 0 in gw1b_maxsim_score_metal & pq4d_c16_maxsim_score_metal must
    # score non-empty docs as 0.0 and empty docs as -1e30 (never displacing non-empty docs!).
    fake_mx_q0 = types.SimpleNamespace(
        float32=np.float32,
        array=lambda x, dtype=None: np.asarray(x, dtype=dtype),
        zeros=lambda shape, dtype=None: np.zeros(shape, dtype=dtype),
        where=lambda cond, x, y: np.where(cond, x, y),
    )
    monkeypatch.setattr(vc, "_resolve_use_metal", lambda use_metal: fake_mx_q0)
    monkeypatch.undo()  # restore before re-patching cleanly
    monkeypatch.setattr(vc, "_resolve_use_metal", lambda use_metal: fake_mx_q0)
    offs_empty = np.array([0, 0, 2, 2, 5], dtype=np.int32)
    q0_gw = vc.gw1b_maxsim_score_metal(
        np.empty((0, dim // 32), dtype=np.uint32),
        np.empty((0,), dtype=np.float32),
        np.empty((0,), dtype=np.float32),
        idx.codes_u32,
        idx.norms_f16,
        offs_empty,
        dim,
    )
    q0_pq = vc.pq4d_c16_maxsim_score_metal(
        np.empty((0, dim), dtype=np.float32),
        np.empty((0,), dtype=np.float32),
        np.zeros((16, 4), dtype=np.float32),
        np.zeros((16,), dtype=np.float32),
        idx.codes_u32,
        offs_empty,
    )
    expected_q0 = np.array([-1e30, 0.0, -1e30, 0.0], dtype=np.float32)
    assert np.array_equal(np.asarray(q0_gw, dtype=np.float32), expected_q0)
    assert np.array_equal(np.asarray(q0_pq, dtype=np.float32), expected_q0)


def test_p1_1_gw1b_1bq_maxsim_topk_descending_doc_ids_tie_breaking() -> None:
    """Descending doc_ids=[5,4,3,2,1,0] with tied scores must preserve lowest-doc-ID tie-breaking."""
    rng = np.random.default_rng(3141)
    dim = 128
    q = _unit_vecs(rng, 4, dim)
    desc_ids = np.array([5, 4, 3, 2, 1, 0], dtype=np.int32)

    # Case A: 6 zero-norm docs (all score exactly 0.0)
    offs_6 = _straddling_doc_offsets([2, 2, 2, 2, 2, 2])
    idx_zero = vc.CompressedVPackIndex.build(
        np.zeros((12, dim), dtype=np.float32), codec="gw1b_fwht", doc_offsets=offs_6, include_rerank_fp16=False, use_metal=False
    )
    _, qb_z, qn_z, qc_z = vc.prepare_queries_cpu(q, idx_zero.mu_f32, idx_zero._r1_f32, idx_zero._r2_f32)

    # Case B: 6 identical non-zero docs (all tie at the exact same positive float)
    shared = _unit_vecs(rng, 2, dim)
    ident_vecs = np.tile(shared, (6, 1))
    idx_ident = vc.CompressedVPackIndex.build(
        ident_vecs, codec="gw1b_fwht", doc_offsets=offs_6, include_rerank_fp16=False, use_metal=False
    )
    _, qb_i, qn_i, qc_i = vc.prepare_queries_cpu(q, idx_ident.mu_f32, idx_ident._r1_f32, idx_ident._r2_f32)

    # Case C: 6 empty docs (all tie at -1e30)
    offs_empty = np.zeros((7,), dtype=np.int32)

    for backend in ("auto", "portable_cpp", "numpy"):
        ti_z, ts_z = ck.gw1b_1bq_maxsim_search_topk_fast(
            qb_z, qn_z, qc_z, idx_zero.codes_u32, idx_zero.norms_f16, offs_6, dim,
            k=3, doc_ids=desc_ids, cpu_backend=backend,
        )
        assert np.array_equal(ti_z, np.array([0, 1, 2], dtype=np.int32)), f"{backend}: {ti_z}"
        assert np.all(ts_z == np.float32(0.0))

        ti_i, ts_i = ck.gw1b_1bq_maxsim_search_topk_fast(
            qb_i, qn_i, qc_i, idx_ident.codes_u32, idx_ident.norms_f16, offs_6, dim,
            k=3, doc_ids=desc_ids, cpu_backend=backend,
        )
        assert np.array_equal(ti_i, np.array([0, 1, 2], dtype=np.int32)), f"{backend}: {ti_i}"
        assert ts_i[0] == ts_i[1] == ts_i[2]

        ti_e, ts_e = ck.gw1b_1bq_maxsim_search_topk_fast(
            qb_i, qn_i, qc_i, idx_ident.codes_u32, idx_ident.norms_f16, offs_empty, dim,
            k=3, doc_ids=desc_ids, cpu_backend=backend,
        )
        assert np.array_equal(ti_e, np.array([0, 1, 2], dtype=np.int32)), f"{backend}: {ti_e}"
        assert np.all(ts_e == np.float32(-1e30))


def test_p1_3_pq4d_nan_query_on_zero_norm_docs_propagates_nan_and_excludes_topk() -> None:
    """pq4d_c16 lut_bits in {6,7,8,21} + exact polish + MaxSim must propagate NaN on zero-norm docs and exclude from Top-K."""
    rng = np.random.default_rng(4242)
    dim = 128
    # Doc 0 spans >= 32 tokens (exercises whole-block fastpath 4q+1q); remaining docs straddle 32-tok blocks.
    offs = _straddling_doc_offsets([36, 4, 4, 4, 4, 4, 4, 4, 4, 4])
    n_docs = int(offs[-1])
    vecs = _unit_vecs(rng, n_docs, dim)
    zero_ids = [0, 3, 15, 31, 35, 39, 71]
    vecs[zero_ids] = 0.0
    idx = vc.CompressedVPackIndex.build(
        vecs, codec="pq4d_c16", doc_offsets=offs, include_rerank_fp16=False, pq_iters=6, use_metal=False
    )
    packed = idx._get_pq4d_fastscan_blocks()
    q_good = _unit_vecs(rng, 5, dim)
    q_rot, _, _, q_const = vc.prepare_queries_cpu(q_good, idx.mu_f32, idx._r1_f32, idx._r2_f32)

    q_rot_nan = q_rot.copy()
    q_rot_nan[1, 7] = np.float32(np.nan)
    q_rot_nan[4, 3] = np.float32(np.nan)
    q_const_nan = q_const.copy()
    q_const_nan[1] = np.float32(np.nan)
    q_const_nan[4] = np.float32(np.nan)

    for backend in ("auto", "portable_cpp", "numpy"):
        for qr_case, qc_case in ((q_rot_nan, q_const), (q_rot, q_const_nan)):
            for lb in (6, 7, 8, 21):
                sc = ck.pq4d_c16_score_dense_fastscan(
                    qr_case, qc_case, idx.codebook_f32, packed, idx.scale_bias_f16,
                    num_vectors=n_docs, lut_bits=lb, cpu_backend=backend,
                )
                assert np.all(sc[0, zero_ids] == np.float32(0.0)), f"{backend} lb={lb}"
                assert np.all(np.isnan(sc[1])), f"{backend} lb={lb} failed NaN propagation on zero-norm docs"

            for lb in (6, 7, 8):
                for polish in (0, 16):
                    ti, ts = ck.pq4d_c16_topk_dense_fastscan(
                        qr_case, qc_case, idx.codebook_f32, packed, idx.scale_bias_f16,
                        num_vectors=n_docs, k=5, raw_codes=idx.codes_u32,
                        lut_bits=lb, polish_extra=polish, cpu_backend=backend,
                    )
                    assert np.all(ti[1] == -1) and np.all(ts[1] == np.float32(-1e30)), f"{backend} lb={lb} p={polish}"

                # MaxSim FastScan scores + Top-K (polish_top_r=4 < 10 exercises DocScoreDesc nth_element!)
                for polish_r in (0, 4, 16):
                    ms_sc = ck.pq4d_c16_score_maxsim_fastscan(
                        qr_case, qc_case, idx.codebook_f32, packed, offs, idx.scale_bias_f16,
                        raw_codes=idx.codes_u32, lut_bits=lb, polish_top_r=polish_r, cpu_backend=backend,
                    )
                    assert np.all(np.isnan(ms_sc)), f"maxsim {backend} lb={lb} pr={polish_r}"
                    ms_i, ms_s = ck.pq4d_c16_maxsim_search_topk_fastscan(
                        qr_case, qc_case, idx.codebook_f32, packed, offs, idx.scale_bias_f16,
                        k=5, raw_codes=idx.codes_u32, lut_bits=lb, polish_top_r=polish_r, cpu_backend=backend,
                    )
                    assert np.all(ms_i == -1) and np.all(ms_s == np.float32(-1e30)), f"maxsim_topk {backend} lb={lb} pr={polish_r}"
                    sub_ids = np.array([0, 3, 7, 9], dtype=np.int32)
                    ms_sub = ck.pq4d_c16_score_maxsim_fastscan(
                        qr_case, qc_case, idx.codebook_f32, packed, offs, idx.scale_bias_f16,
                        raw_codes=idx.codes_u32, lut_bits=lb, polish_top_r=polish_r, doc_ids=sub_ids, cpu_backend=backend,
                    )
                    assert np.all(np.isnan(ms_sub[sub_ids])), f"maxsim_sub {backend} lb={lb} pr={polish_r}"

    # P2-2: NaN in codebook_f32 also propagates cleanly in int21 FastScan
    cb_nan = idx.codebook_f32.copy()
    cb_nan[5, 2] = np.float32(np.nan)
    sc_cb_nan = ck.pq4d_c16_score_dense_fastscan(
        q_rot, q_const, cb_nan, packed, idx.scale_bias_f16, num_vectors=n_docs, lut_bits=21
    )
    assert np.all(np.isnan(sc_cb_nan))


def test_p2_1_fastscan_false_honored_and_p2_3_pq4d_all_zero_append_refit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(5150)
    dim = 128
    offs = _straddling_doc_offsets([4, 6, 5, 3])
    vecs = _unit_vecs(rng, int(offs[-1]), dim)
    q = _unit_vecs(rng, 3, dim)

    # P2-1: Explicit fastscan=False must bypass C++ FastScan kernels on gw1b_fwht, e8_2b, l5_r4
    for codec, l5_cm, fast_sym in (
        ("gw1b_fwht", "none", "gw1b_1bq_score_maxsim_fast"),
        ("e8_2b", "none", "e8_2b_score_maxsim_fastscan"),
        ("l5_r4", "none", "l5_r4_score_maxsim_fastscan"),
        ("l5_r4", "dg_55_75", "l5_r4_score_maxsim_fastscan"),
    ):
        idx = vc.CompressedVPackIndex.build(
            vecs, codec=codec, doc_offsets=offs, include_rerank_fp16=False,
            l5_encoder="B2_1x1", l5_compand_mode=l5_cm, use_metal=False,
        )
        sc_fs_t = idx.score_maxsim(q, use_metal=False, fastscan=True)
        d_fs_t = idx.score_dense(q, use_metal=False, fastscan=True)

        def _forbid(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError(f"{fast_sym} must not be called when fastscan=False")

        with monkeypatch.context() as mp:
            mp.setattr(vc, fast_sym, _forbid)
            sc_fs_f = idx.score_maxsim(q, use_metal=False, fastscan=False)
            d_fs_f = idx.score_dense(q, use_metal=False, fastscan=False)
            dc_fs_f = idx.score_dc_maxsim(q, q[:1], use_metal=False, fastscan=False)
        assert float(np.max(np.abs(sc_fs_t - sc_fs_f))) <= 5e-5
        assert float(np.max(np.abs(d_fs_t - d_fs_f))) <= 5e-5
        assert dc_fs_f.shape == (4,)

    # P2-3: pq4d_c16 build(all_zeros) followed by append(non_zeros) refits mu & codebook cleanly
    idx_z = vc.CompressedVPackIndex.build(
        np.zeros((4, dim), dtype=np.float32), codec="pq4d_c16", include_rerank_fp16=False, pq_iters=6, use_metal=False
    )
    assert np.all(idx_z.codebook_f32 == np.float32(0.0))
    nz_batch = _unit_vecs(rng, 24, dim)
    nz_batch[2] = 0.0
    idx_z.append(nz_batch, pq_iters=6, use_metal=False)
    assert not np.all(idx_z.codebook_f32 == np.float32(0.0))
    sc_refit = idx_z.score_dense(nz_batch[0], use_metal=False)
    # Initial 4 zero-norm docs + appended zero-norm doc at index 6 all score exactly 0.0
    assert np.all(sc_refit[[0, 1, 2, 3, 6]] == np.float32(0.0))
    # Appended self-match at index 4 achieves high similarity (not collapsed to zero codebook!)
    assert int(np.argmax(sc_refit)) == 4 and float(sc_refit[4]) > 0.75


# ---------------------------------------------------------------------------
# 3. fs-mu36 Part A: gw1b_1bq Dense + Fused MaxSim + allow_bitset
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [384, 512, 768, 1024])
@pytest.mark.parametrize("cpu_backend", ["auto", "portable_cpp", "numpy"])
def test_gw1b_1bq_dense_and_topk_parity(dim: int, cpu_backend: str) -> None:
    rng = np.random.default_rng(1000 + dim)
    n_docs = 97
    n_q = 7
    vecs = _unit_vecs(rng, n_docs, dim)
    vecs[0] = 0.0
    vecs[63] = 0.0
    q = _unit_vecs(rng, n_q, dim)

    idx = vc.CompressedVPackIndex.build(vecs, codec="gw1b_fwht", include_rerank_fp16=False, use_metal=False)
    _, q_bits, q_norm, q_const = vc.prepare_queries_cpu(q, idx.mu_f32, idx._r1_f32, idx._r2_f32)
    ref = vc.gw1b_score_dense_cpu(q_bits, q_norm, q_const, idx.codes_u32, idx.norms_f16, dim, use_fastscan=False)

    got = ck.gw1b_1bq_score_dense(q_bits, q_norm, q_const, idx.codes_u32, idx.norms_f16, dim, cpu_backend=cpu_backend)
    assert float(np.max(np.abs(got - ref))) <= 2e-5
    assert np.all(got[:, [0, 63]] == np.float32(0.0))

    # allow_bitset filtering: 0%, 1%, 50%, 100%
    for frac_name, mask in (
        ("0%", np.zeros((n_docs,), dtype=np.bool_)),
        ("1%", np.isin(np.arange(n_docs), [5, 96])),
        ("50%", (np.arange(n_docs) % 2) == 0),
        ("100%", np.ones((n_docs,), dtype=np.bool_)),
    ):
        bs = ck.pack_allow_bitset(mask, n_docs)
        sc_f = ck.gw1b_1bq_score_dense(
            q_bits, q_norm, q_const, idx.codes_u32, idx.norms_f16, dim, allow_bitset=bs, cpu_backend=cpu_backend
        )
        if np.any(mask):
            assert float(np.max(np.abs(sc_f[:, mask] - ref[:, mask]))) <= 2e-5
        if np.any(~mask):
            assert np.all(sc_f[:, ~mask] == np.float32(-1e30))

        tk_i, tk_s = ck.gw1b_1bq_topk_dense(
            q_bits, q_norm, q_const, idx.codes_u32, idx.norms_f16, dim, k=5, allow_bitset=bs, cpu_backend=cpu_backend
        )
        for qi in range(n_q):
            ri, rs = _ref_topk_from_scores(ref[qi], 5, allow_mask=mask)
            assert np.array_equal(tk_i[qi], ri), f"{frac_name} qi={qi}"
            assert np.allclose(tk_s[qi], rs, atol=2e-5), f"{frac_name} qi={qi}"


@pytest.mark.parametrize("agg", ["sum", "mean", "max"])
@pytest.mark.parametrize("q_toks", [0, 1, 4, 16, 80])
@pytest.mark.parametrize("cpu_backend", ["auto", "portable_cpp", "numpy"])
def test_gw1b_1bq_maxsim_scores_topk_and_filters(agg: str, q_toks: int, cpu_backend: str) -> None:
    rng = np.random.default_rng(2000 + q_toks)
    dim = 384
    lengths = [0, 1, 2, 3, 5, 13, 16, 17, 0, 33, 4, 0]
    offs = _straddling_doc_offsets(lengths)
    n_docs = len(lengths)
    n_toks = int(offs[-1])

    vecs = _unit_vecs(rng, n_toks, dim)
    vecs[0] = 0.0  # doc 1 is single zero-norm token
    q = _unit_vecs(rng, q_toks, dim) if q_toks > 0 else np.empty((0, dim), dtype=np.float32)

    idx = vc.CompressedVPackIndex.build(vecs, codec="gw1b_fwht", doc_offsets=offs, include_rerank_fp16=False, use_metal=False)
    if q_toks > 0:
        _, q_bits, q_norm, q_const = vc.prepare_queries_cpu(q, idx.mu_f32, idx._r1_f32, idx._r2_f32)
        tok_ref = vc.gw1b_score_dense_cpu(q_bits, q_norm, q_const, idx.codes_u32, idx.norms_f16, dim, use_fastscan=False)
    else:
        q_bits = np.empty((0, dim // 32), dtype=np.uint32)
        q_norm = np.empty((0,), dtype=np.float32)
        q_const = np.empty((0,), dtype=np.float32)
        tok_ref = np.empty((0, n_toks), dtype=np.float32)

    # Unfiltered, 0%/1%/50%/100% bitset, doc_ids (with duplicates & OOB), and combined bitset+doc_ids
    cases: list[tuple[str, np.ndarray | None, np.ndarray | None, np.ndarray]] = [
        ("unfiltered", None, None, np.ones((n_docs,), dtype=np.bool_)),
        ("bs_0%", ck.pack_allow_bitset(np.zeros((n_docs,), dtype=np.bool_), n_docs), None, np.zeros((n_docs,), dtype=np.bool_)),
        ("bs_1doc", ck.pack_allow_bitset([6], n_docs), None, np.isin(np.arange(n_docs), [6])),
        ("bs_50%", ck.pack_allow_bitset((np.arange(n_docs) % 2) == 0, n_docs), None, (np.arange(n_docs) % 2) == 0),
        ("bs_100%", ck.pack_allow_bitset(np.ones((n_docs,), dtype=np.bool_), n_docs), None, np.ones((n_docs,), dtype=np.bool_)),
        ("doc_ids_dup_oob", None, np.array([9, 1, 9, -2, 999, 0, 5], dtype=np.int32), np.isin(np.arange(n_docs), [0, 1, 5, 9])),
        (
            "combined",
            ck.pack_allow_bitset([1, 5, 6, 9], n_docs),
            np.array([9, 3, 5, 5], dtype=np.int32),
            np.isin(np.arange(n_docs), [5, 9]),
        ),
    ]

    for label, bs, dids, mask in cases:
        ref = _ref_maxsim_agg(tok_ref, offs, agg=agg, allow_mask=mask)
        got = ck.gw1b_1bq_score_maxsim_fast(
            q_bits, q_norm, q_const, idx.codes_u32, idx.norms_f16, offs, dim,
            agg=agg, allow_bitset=bs, doc_ids=dids, cpu_backend=cpu_backend,
        )
        nonempty_allowed = mask & (np.diff(offs) > 0)
        if np.any(nonempty_allowed):
            assert float(np.max(np.abs(got[nonempty_allowed] - ref[nonempty_allowed]))) <= 2e-5, label
        if np.any(~nonempty_allowed):
            assert np.all(got[~nonempty_allowed] == np.float32(-1e30)), label

        tk_i, tk_s = ck.gw1b_1bq_maxsim_search_topk_fast(
            q_bits, q_norm, q_const, idx.codes_u32, idx.norms_f16, offs, dim,
            k=5, agg=agg, allow_bitset=bs, doc_ids=dids, cpu_backend=cpu_backend,
        )
        ri, rs = _ref_topk_from_scores(ref, 5, allow_mask=mask)
        # Ensure zero leaked disallowed IDs
        valid_ids = tk_i[tk_i >= 0]
        if valid_ids.size > 0:
            assert np.all(mask[valid_ids]), label
        assert np.array_equal(tk_i, ri), f"{label} got={tk_i} ref={ri}"
        assert np.allclose(tk_s, rs, atol=2e-5), label


def test_gw1b_1bq_nan_safety_and_4bq_isolation() -> None:
    rng = np.random.default_rng(3001)
    dim = 256
    offs = _straddling_doc_offsets([4, 0, 8, 6, 5])
    vecs = _unit_vecs(rng, int(offs[-1]), dim)
    q = _unit_vecs(rng, 4, dim)
    idx = vc.CompressedVPackIndex.build(vecs, codec="gw1b_fwht", doc_offsets=offs, include_rerank_fp16=False, use_metal=False)

    # 1bQ vs 4bQ must remain strictly distinct (query_bits=4 must NOT accidentally route to gw1b_1bq!)
    sc_1b = idx.score_maxsim(q, use_metal=False, query_bits=1)
    sc_4b = idx.score_maxsim(q, use_metal=False, query_bits=4)
    assert float(np.max(np.abs(sc_1b[[0, 2, 3, 4]] - sc_4b[[0, 2, 3, 4]]))) > 1e-2

    ti_1b, ts_1b = idx.search_maxsim(q, k=3, rerank_top_r=0, use_metal=False, query_bits=1)
    ti_4b, ts_4b = idx.search_maxsim(q, k=3, rerank_top_r=0, use_metal=False, query_bits=4)
    assert float(np.max(np.abs(ts_1b - ts_4b))) > 1e-2

    # NaN query token propagates NaN in scores (empty doc stays -1e30) and topk skips NaN safely
    _, q_bits, q_norm, q_const = vc.prepare_queries_cpu(q, idx.mu_f32, idx._r1_f32, idx._r2_f32)
    q_const_nan = q_const.copy()
    q_const_nan[2] = np.float32(np.nan)
    sc_nan = ck.gw1b_1bq_score_maxsim_fast(q_bits, q_norm, q_const_nan, idx.codes_u32, idx.norms_f16, offs, dim)
    assert np.isnan(sc_nan[0]) and np.isnan(sc_nan[2]) and sc_nan[1] == np.float32(-1e30)
    ni, ns = ck.gw1b_1bq_maxsim_search_topk_fast(q_bits, q_norm, q_const_nan, idx.codes_u32, idx.norms_f16, offs, dim, k=3)
    assert ni[0] == 1 and ns[0] == np.float32(-1e30) and np.all(ni[1:] == -1)


# ---------------------------------------------------------------------------
# 4. fs-mu36 Part B: e8_2b & l5_r4 Zero-Mat Fused int18 MaxSim + allow_bitset
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [128, 512])
@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("agg", ["sum", "mean", "max"])
@pytest.mark.parametrize("q_toks", [0, 1, 4, 16, 80])
def test_e8_2b_maxsim_fastscan_straddling_tiles_and_filters(
    dim: int, symmetric: bool, agg: str, q_toks: int
) -> None:
    rng = np.random.default_rng(4000 + dim + (100 if symmetric else 0) + q_toks)
    # Deliberately straddle BOTH 16-vec (NEON/SSE4.2) and 32-vec (AVX2) tile boundaries + empty docs!
    lengths = [0, 1, 2, 3, 5, 13, 16, 17, 31, 32, 33, 0, 50, 0, 7, 19, 0]
    offs = _straddling_doc_offsets(lengths)
    n_docs = len(lengths)
    n_toks = int(offs[-1])

    vecs = _unit_vecs(rng, n_toks, dim)
    vecs[0] = 0.0  # doc 1 is zero-norm
    mu = np.mean(vecs[1:], axis=0, dtype=np.float64).astype(np.float32)
    r1, r2 = vc._cached_fwht_signs(dim, vc.DEFAULT_FWHT_SEED)
    d_rot = vc.fwht128x2(vecs - mu[None, :], r1, r2)
    codes_u32, sb_f16 = vc.encode_e8_2b(d_rot, symmetric=symmetric, use_metal=False)
    codes_u32[0] = np.uint32(0)
    sb_f16[0, 0] = np.float16(0.0)
    sb_f16[0, 1] = np.float16(1.0)

    if q_toks > 0:
        q = _unit_vecs(rng, q_toks, dim)
        q_rot, _, _, q_const = vc.prepare_queries_cpu(q, mu, r1, r2)
        d_hat, bias = vc.dequantize_e8_2b(codes_u32, sb_f16, symmetric=symmetric)
        tok_ref = (q_rot @ d_hat.T) + q_const[:, None] + bias[None, :]
        tok_ref[:, 0] = np.float32(0.0)
    else:
        q_rot = np.empty((0, dim), dtype=np.float32)
        q_const = np.empty((0,), dtype=np.float32)
        tok_ref = np.empty((0, n_toks), dtype=np.float32)

    masks_cases = [
        ("unfiltered", None, None, np.ones((n_docs,), dtype=np.bool_)),
        ("bs_0%", ck.pack_allow_bitset(np.zeros((0,), dtype=np.int32), n_docs), None, np.zeros((n_docs,), dtype=np.bool_)),
        ("bs_1doc", ck.pack_allow_bitset([10], n_docs), None, np.isin(np.arange(n_docs), [10])),
        ("bs_50%", ck.pack_allow_bitset((np.arange(n_docs) % 2) == 0, n_docs), None, (np.arange(n_docs) % 2) == 0),
        ("doc_ids_dup", None, np.array([12, 1, 12, 8, -1, 99, 0], dtype=np.int32), np.isin(np.arange(n_docs), [0, 1, 8, 12])),
    ]

    backends = ["auto", "portable_cpp", "numpy"] if (dim == 128 and symmetric and q_toks in (16, 80)) else ["auto"]
    for backend in backends:
        for label, bs, dids, mask in masks_cases:
            ref = _ref_maxsim_agg(tok_ref, offs, agg=agg, allow_mask=mask)
            got = ck.e8_2b_score_maxsim_fastscan(
                q_rot, q_const, codes_u32, sb_f16, offs,
                symmetric=symmetric, agg=agg, allow_bitset=bs, doc_ids=dids, cpu_backend=backend,
            )
            valid = mask & (np.diff(offs) > 0)
            if np.any(valid):
                tol = 1e-4 if q_toks >= 80 else 5e-5
                assert float(np.max(np.abs(got[valid] - ref[valid]))) <= tol, f"{backend} {label}"
            if np.any(~valid):
                assert np.all(got[~valid] == np.float32(-1e30)), f"{backend} {label}"

            tk_i, tk_s = ck.e8_2b_maxsim_search_topk_fastscan(
                q_rot, q_const, codes_u32, sb_f16, offs,
                k=6, symmetric=symmetric, agg=agg, allow_bitset=bs, doc_ids=dids, cpu_backend=backend,
            )
            ri, rs = _ref_topk_from_scores(ref, 6, allow_mask=mask)
            if np.any(tk_i >= 0):
                assert np.all(mask[tk_i[tk_i >= 0]])
            assert np.array_equal(tk_i, ri), f"{backend} {label} got={tk_i} ref={ri}"
            assert np.allclose(tk_s, rs, atol=1e-4 if q_toks >= 80 else 5e-5)


@pytest.mark.parametrize(
    "compand_mode,symmetric",
    [
        ("none", True),
        ("none", False),
        ("dg_55_75", True),
        ("dg_65_75", True),
    ],
)
@pytest.mark.parametrize("agg", ["sum", "mean", "max"])
@pytest.mark.parametrize("q_toks", [0, 1, 4, 16, 80])
def test_l5_r4_maxsim_fastscan_compand_straddling_and_filters(
    compand_mode: str, symmetric: bool, agg: str, q_toks: int
) -> None:
    rng = np.random.default_rng(5000 + hash((compand_mode, symmetric)) % 997 + q_toks)
    dim = 128
    lengths = [0, 1, 2, 3, 5, 13, 16, 17, 31, 32, 33, 0, 41, 0, 9]
    offs = _straddling_doc_offsets(lengths)
    n_docs = len(lengths)
    n_toks = int(offs[-1])

    vecs = _unit_vecs(rng, n_toks, dim)
    vecs[0] = 0.0
    mu = np.mean(vecs[1:], axis=0, dtype=np.float64).astype(np.float32)
    r1, r2 = vc._cached_fwht_signs(dim, vc.DEFAULT_FWHT_SEED)
    d_rot = vc.fwht128x2(vecs - mu[None, :], r1, r2)
    codes_u32, sb_f16 = vc.encode_l5_r4(
        d_rot, symmetric=symmetric, encoder="B2_1x1", compand_mode=compand_mode, use_metal=False
    )
    codes_u32[0] = np.uint32(0)
    sb_f16[0, 0] = np.float16(0.0)
    sb_f16[0, 1] = np.float16(1.0)

    if q_toks > 0:
        q = _unit_vecs(rng, q_toks, dim)
        q_rot, _, _, q_const = vc.prepare_queries_cpu(q, mu, r1, r2)
        d_hat, bias = vc.dequantize_l5_r4(codes_u32, sb_f16, symmetric=symmetric, compand_mode=compand_mode)
        tok_ref = (q_rot @ d_hat.T) + q_const[:, None] + bias[None, :]
        tok_ref[:, 0] = np.float32(0.0)
    else:
        q_rot = np.empty((0, dim), dtype=np.float32)
        q_const = np.empty((0,), dtype=np.float32)
        tok_ref = np.empty((0, n_toks), dtype=np.float32)

    masks_cases = [
        ("unfiltered", None, None, np.ones((n_docs,), dtype=np.bool_)),
        ("bs_0%", ck.pack_allow_bitset(np.zeros((0,), dtype=np.int32), n_docs), None, np.zeros((n_docs,), dtype=np.bool_)),
        ("bs_50%", ck.pack_allow_bitset((np.arange(n_docs) % 2) == 1, n_docs), None, (np.arange(n_docs) % 2) == 1),
        ("doc_ids_dup", None, np.array([12, 1, 12, 7, -5, 99, 0], dtype=np.int32), np.isin(np.arange(n_docs), [0, 1, 7, 12])),
    ]

    backends = ["auto", "portable_cpp", "numpy"] if (q_toks in (16, 80) and agg == "sum") else ["auto"]
    for backend in backends:
        for label, bs, dids, mask in masks_cases:
            ref = _ref_maxsim_agg(tok_ref, offs, agg=agg, allow_mask=mask)
            got = ck.l5_r4_score_maxsim_fastscan(
                q_rot, q_const, codes_u32, sb_f16, offs,
                symmetric=symmetric, compand_mode=compand_mode, agg=agg,
                allow_bitset=bs, doc_ids=dids, cpu_backend=backend,
            )
            valid = mask & (np.diff(offs) > 0)
            if np.any(valid):
                tol = 1e-4 if q_toks >= 80 else 5e-5
                assert float(np.max(np.abs(got[valid] - ref[valid]))) <= tol, f"{backend} {compand_mode} {label}"
            if np.any(~valid):
                assert np.all(got[~valid] == np.float32(-1e30)), f"{backend} {compand_mode} {label}"

            tk_i, tk_s = ck.l5_r4_maxsim_search_topk_fastscan(
                q_rot, q_const, codes_u32, sb_f16, offs,
                k=6, symmetric=symmetric, compand_mode=compand_mode, agg=agg,
                allow_bitset=bs, doc_ids=dids, cpu_backend=backend,
            )
            ri, rs = _ref_topk_from_scores(ref, 6, allow_mask=mask)
            if np.any(tk_i >= 0):
                assert np.all(mask[tk_i[tk_i >= 0]])
            assert np.array_equal(tk_i, ri), f"{backend} {compand_mode} {label} got={tk_i} ref={ri}"
            assert np.allclose(tk_s, rs, atol=1e-4 if q_toks >= 80 else 5e-5)


def test_e8_and_l5_d1024_high_dim_maxsim_parity() -> None:
    rng = np.random.default_rng(6123)
    dim = 1024
    offs = _straddling_doc_offsets([16, 17, 0, 33, 5])
    vecs = _unit_vecs(rng, int(offs[-1]), dim)
    q = _unit_vecs(rng, 8, dim)

    for codec, l5_cm in (("e8_2b", "none"), ("l5_r4", "none"), ("l5_r4", "dg_55_75")):
        idx = vc.CompressedVPackIndex.build(
            vecs, codec=codec, doc_offsets=offs, include_rerank_fp16=False,
            l5_encoder="B2_1x1", l5_compand_mode=l5_cm, use_metal=False,
        )
        got = idx.score_maxsim(q, use_metal=False)
        dense = idx.score_dense(q, use_metal=False)
        ref = _ref_maxsim_agg(dense, offs, agg="sum")
        assert float(np.max(np.abs(got[[0, 1, 3, 4]] - ref[[0, 1, 3, 4]]))) <= 2e-5
        assert got[2] == np.float32(-1e30)


# ---------------------------------------------------------------------------
# 5. End-to-End DC-MaxSim Wiring Across All 4 Codecs & Filters
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "codec,l5_cm,qbits",
    [
        ("gw1b_fwht", "none", 1),
        ("gw1b_fwht", "none", 4),
        ("e8_2b", "none", None),
        ("l5_r4", "none", None),
        ("l5_r4", "dg_55_75", None),
        ("pq4d_c16", "none", None),
    ],
)
@pytest.mark.parametrize("neg_agg", ["sum", "mean", "max"])
def test_dc_maxsim_end_to_end_fused_wiring_and_filters(
    codec: str, l5_cm: str, qbits: int | None, neg_agg: str
) -> None:
    rng = np.random.default_rng(7000 + hash((codec, l5_cm, qbits, neg_agg)) % 997)
    dim = 128
    lengths = [0, 3, 16, 19, 5, 1, 8, 17, 0, 11, 6, 4, 9, 12, 7, 15]
    offs = _straddling_doc_offsets(lengths)
    n_docs = len(lengths)
    vecs = _unit_vecs(rng, int(offs[-1]), dim)
    q_pos = _unit_vecs(rng, 5, dim)
    q_neg = _unit_vecs(rng, 4, dim)

    idx = vc.CompressedVPackIndex.build(
        vecs, codec=codec, doc_offsets=offs, include_rerank_fp16=True,
        pq_iters=6, l5_encoder="B2_1x1", l5_compand_mode=l5_cm, use_metal=False,
    )

    # Dense reference via score_dense (fastscan=False)
    s_pos_tok = idx.score_dense(q_pos, use_metal=False, query_bits=qbits or (1 if codec == "gw1b_fwht" else 4), fastscan=False)
    s_neg_tok = idx.score_dense(q_neg, use_metal=False, query_bits=qbits or (1 if codec == "gw1b_fwht" else 4), fastscan=False)
    ref_pos = _ref_maxsim_agg(s_pos_tok, offs, agg="sum")
    ref_neg = _ref_maxsim_agg(s_neg_tok, offs, agg=neg_agg)
    nonempty = np.diff(offs) > 0
    ref_dc = np.where(nonempty, ref_pos - np.float32(0.7) * ref_neg, np.float32(-1e30)).astype(np.float32)

    # Unfiltered, sparse allow_ids (triggers _score_dc_maxsim_sparse_subset), dense allow_bitset (triggers _score_maxsim_agg_raw)
    sparse_ids = np.array([1, 3, 7], dtype=np.int32)
    dense_mask = (np.arange(n_docs) % 2) == 1
    dense_bs = ck.pack_allow_bitset(dense_mask, n_docs)

    for label, kw, mask in (
        ("unfilt", {}, np.ones((n_docs,), dtype=np.bool_)),
        ("sparse_ids", {"allow_ids": sparse_ids}, np.isin(np.arange(n_docs), sparse_ids)),
        ("dense_bs", {"allow_bitset": dense_bs}, dense_mask),
    ):
        for fs_flag in (False, True):
            if fs_flag and codec == "pq4d_c16":
                continue  # pq4d 6-bit fastscan intentionally approximates unpolished docs
            sc = idx.score_dc_maxsim(
                q_pos, q_neg, neg_weight=0.7, neg_agg=neg_agg, use_metal=False, query_bits=qbits, fastscan=fs_flag, **kw
            )
            valid = mask & nonempty
            assert float(np.max(np.abs(sc[valid] - ref_dc[valid]))) <= 5e-5, f"{codec} {neg_agg} {label} fs={fs_flag}"
            assert np.all(sc[~valid] == np.float32(-1e30)), f"{codec} {neg_agg} {label} fs={fs_flag}"

        # search_dc_maxsim without rerank (rerank_top_r=0, rerank_fp16=None -> uses index rerank_fp16 if present,
        # so pass a no-rerank view to check stage1 topk parity too!)
        idx_s1 = vc.CompressedVPackIndex(
            codec=idx.codec,
            dim=idx.dim,
            fwht_seed=idx.fwht_seed,
            mu_f32=idx.mu_f32,
            codes_u32=idx.codes_u32,
            norms_f16=idx.norms_f16,
            codebook_f32=idx.codebook_f32,
            scale_bias_f16=idx.scale_bias_f16,
            doc_offsets_i32=idx.doc_offsets_i32,
            rerank_fp16=None,
            l5_compand_mode=idx.l5_compand_mode,
        )
        ti, ts = idx_s1.search_dc_maxsim(
            q_pos, q_neg, k=4, neg_weight=0.7, neg_agg=neg_agg, use_metal=False, query_bits=qbits, **kw
        )
        ri, rs = _ref_topk_from_scores(ref_dc, 4, allow_mask=mask)
        if np.any(ti >= 0):
            assert np.all(mask[ti[ti >= 0]])
        assert np.array_equal(ti, ri), f"{codec} {neg_agg} {label} got={ti} ref={ri}"
        assert np.allclose(ts, rs, atol=5e-5), f"{codec} {neg_agg} {label}"

        # Also verify search_dc_maxsim WITH rerank_fp16 never leaks disallowed IDs
        ti_rr, _ = idx.search_dc_maxsim(
            q_pos, q_neg, k=4, rerank_top_r=8, neg_weight=0.7, neg_agg=neg_agg, use_metal=False, query_bits=qbits, **kw
        )
        if np.any(ti_rr >= 0):
            assert np.all(mask[ti_rr[ti_rr >= 0]])


def test_fs_4yz3_mac_mx_active_dispatches_e8_l5_and_filtered_gw1b_to_fastscan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Apple Silicon Macs (`mx is not None`) dispatch `e8_2b`/`l5_r4` and filtered `gw1b_1bq`/`pq4d_c16`
    to `fs-mu36` zero-mat SIMD FastScan without calling `score_dense`, while preserving Metal MaxSim for
    unfiltered / explicit-Metal `gw1b_fwht` & `pq4d_c16` and honoring `fastscan=False` opt-out."""
    rng = np.random.default_rng(4021)
    dim = 128
    # 600 docs so dense filter (480 allowed > 25% of 600, though <=512 uses sparse; use 640 docs with 540 allowed!)
    n_docs = 640
    lengths = [2 + int(i % 3) for i in range(n_docs)]
    lengths[7] = 0
    offs = _straddling_doc_offsets(lengths)
    vecs = _unit_vecs(rng, int(offs[-1]), dim)
    q_pos = _unit_vecs(rng, 4, dim)
    q_neg = _unit_vecs(rng, 2, dim)
    dense_mask = np.ones((n_docs,), dtype=np.bool_)
    dense_mask[::6] = False  # 533 allowed (> 512 and > 25% -> exercises dense allow_bitset path)
    dense_bs = ck.pack_allow_bitset(dense_mask, n_docs)

    class _FakeMxArray(np.ndarray):
        def astype(self, dtype: Any, *args: Any, **kwargs: Any) -> Any:
            return np.asarray(self, dtype=dtype).view(_FakeMxArray)

    fake_mx = types.SimpleNamespace(
        float16=np.float16,
        float32=np.float32,
        int32=np.int32,
        array=lambda x, dtype=None: np.asarray(x, dtype=dtype).view(_FakeMxArray),
        eval=lambda *args: None,
    )

    # 1) e8_2b & l5_r4 (both compand modes): NO Metal MaxSim kernel exists -> MUST dispatch to SIMD FastScan
    #    even when `mx is not None` (`use_metal="auto"` AND `use_metal=True`) and NEVER call `score_dense`!
    for codec, l5_cm, fs_score_sym, fs_topk_sym in (
        ("e8_2b", "none", "e8_2b_score_maxsim_fastscan", "e8_2b_maxsim_search_topk_fastscan"),
        ("l5_r4", "none", "l5_r4_score_maxsim_fastscan", "l5_r4_maxsim_search_topk_fastscan"),
        ("l5_r4", "dg_55_75", "l5_r4_score_maxsim_fastscan", "l5_r4_maxsim_search_topk_fastscan"),
    ):
        idx_rr = vc.CompressedVPackIndex.build(
            vecs, codec=codec, doc_offsets=offs, include_rerank_fp16=True,
            l5_encoder="B2_1x1", l5_compand_mode=l5_cm, use_metal=False,
        )
        idx_s1 = vc.CompressedVPackIndex(
            codec=idx_rr.codec,
            dim=idx_rr.dim,
            fwht_seed=idx_rr.fwht_seed,
            mu_f32=idx_rr.mu_f32,
            codes_u32=idx_rr.codes_u32,
            norms_f16=idx_rr.norms_f16,
            codebook_f32=idx_rr.codebook_f32,
            scale_bias_f16=idx_rr.scale_bias_f16,
            doc_offsets_i32=idx_rr.doc_offsets_i32,
            rerank_fp16=None,
            l5_compand_mode=idx_rr.l5_compand_mode,
        )

        # Compute pure-CPU reference before mocking Metal
        ref_ms = idx_s1.score_maxsim(q_pos, use_metal=False)
        ref_dc = idx_s1.score_dc_maxsim(q_pos, q_neg, neg_weight=0.8, allow_bitset=dense_bs, use_metal=False)
        ref_ti, ref_ts = idx_s1.search_maxsim(q_pos, k=6, allow_mask=dense_mask, use_metal=False)
        ref_unfilt_ti, ref_unfilt_ts = idx_s1.search_maxsim(q_pos, k=6, use_metal=False)
        ref_dc_ti, ref_dc_ts = idx_s1.search_dc_maxsim(
            q_pos, q_neg, top_k=6, neg_weight=0.8, allow_bitset=dense_bs, use_metal=False
        )

        with monkeypatch.context() as mp:
            fs_calls = {"score": 0, "topk": 0, "rerank_metal": 0}
            orig_score = getattr(vc, fs_score_sym)
            orig_topk = getattr(vc, fs_topk_sym)

            def _wrap_score(*a: Any, _orig: Any = orig_score, **kw: Any) -> Any:
                fs_calls["score"] += 1
                return _orig(*a, **kw)

            def _wrap_topk(*a: Any, _orig: Any = orig_topk, **kw: Any) -> Any:
                fs_calls["topk"] += 1
                return _orig(*a, **kw)

            def _forbid_score_dense(*_a: Any, **_kw: Any) -> Any:
                raise AssertionError(f"{codec} MaxSim/DC-MaxSim must NOT materialize [Q, N_toks] via score_dense!")

            def _fake_rerank_metal(stage1_scores: Any, q_f16: Any, rr_f16: Any, doc_offs: Any, *, top_r: int, top_k: int) -> tuple[Any, Any]:
                fs_calls["rerank_metal"] += 1
                s1 = np.asarray(stage1_scores, dtype=np.float32)
                cands = np.argsort(-s1)[:top_r].astype(np.int32)
                qf = np.asarray(q_f16, dtype=np.float32)
                rr = np.asarray(rr_f16, dtype=np.float32)
                of = np.asarray(doc_offs, dtype=np.int32)
                sc = np.array(
                    [
                        np.float32(-1e30)
                        if int(of[d + 1]) <= int(of[d])
                        else np.float32(np.sum(np.max(qf @ rr[int(of[d]) : int(of[d + 1])].T, axis=1)))
                        for d in cands
                    ],
                    dtype=np.float32,
                )
                order = np.lexsort((cands, -sc))[:top_k]
                return fake_mx.array(cands[order], dtype=np.int32), fake_mx.array(sc[order], dtype=np.float32)

            mp.setattr(vc, "_resolve_use_metal", lambda use_metal: fake_mx if use_metal is not False else None)
            mp.setattr(vc, fs_score_sym, _wrap_score)
            mp.setattr(vc, fs_topk_sym, _wrap_topk)
            mp.setattr(vc.CompressedVPackIndex, "score_dense", _forbid_score_dense)
            mp.setattr(vc, "rerank_maxsim_fp16_metal", _fake_rerank_metal)
            mp.setattr(
                idx_rr,
                "_get_mlx_buffers",
                lambda mx, need_rerank=False: {
                    "doc_offsets": offs,
                    "rerank_fp16": fake_mx.array(idx_rr.rerank_fp16, dtype=np.float16),
                },
            )

            # Unfiltered score_maxsim (use_metal="auto" and use_metal=True) -> SIMD FastScan
            got_ms_auto = idx_s1.score_maxsim(q_pos, use_metal="auto")
            got_ms_true = idx_s1.score_maxsim(q_pos, use_metal=True)
            assert np.array_equal(got_ms_auto, ref_ms)
            assert np.array_equal(got_ms_true, ref_ms)

            # Filtered score_dc_maxsim & search_dc_maxsim (default fastscan=True!) -> SIMD FastScan
            got_dc = idx_s1.score_dc_maxsim(q_pos, q_neg, neg_weight=0.8, allow_bitset=dense_bs, use_metal="auto")
            assert np.array_equal(got_dc, ref_dc)
            got_dc_ti, got_dc_ts = idx_s1.search_dc_maxsim(
                q_pos, q_neg, top_k=6, neg_weight=0.8, allow_bitset=dense_bs, use_metal="auto"
            )
            assert np.array_equal(got_dc_ti, ref_dc_ti) and np.array_equal(got_dc_ts, ref_dc_ts)

            # Filtered & unfiltered search_maxsim without rerank_fp16 -> SIMD Top-K FastScan
            got_ti, got_ts = idx_s1.search_maxsim(q_pos, k=6, allow_mask=dense_mask, use_metal="auto")
            assert np.array_equal(got_ti, ref_ti) and np.array_equal(got_ts, ref_ts)
            got_uti, got_uts = idx_s1.search_maxsim(q_pos, k=6, use_metal="auto")
            assert np.array_equal(got_uti, ref_unfilt_ti) and np.array_equal(got_uts, ref_unfilt_ts)

            # Unfiltered search_maxsim WITH rerank_fp16 -> Stage-1 SIMD FastScan + Stage-2 Metal rerank
            got_rr_ti, got_rr_ts = idx_rr.search_maxsim(q_pos, k=6, rerank_top_r=16, use_metal="auto")
            assert got_rr_ti.shape == (6,) and np.all(np.isfinite(got_rr_ts))
            assert fs_calls["rerank_metal"] == 1
            assert fs_calls["score"] >= 7  # score_maxsim x2 + score_dc x2 + search_dc x2 + stage1_np x1
            assert fs_calls["topk"] == 2   # filtered + unfiltered stage1 topk

        # Explicit fastscan=False opt-out MUST still bypass FastScan even with mx is not None!
        with monkeypatch.context() as mp:
            dense_called = {"n": 0}
            orig_sd = vc.CompressedVPackIndex.score_dense

            def _forbid_fs(*_a: Any, **_kw: Any) -> Any:
                raise AssertionError(f"{fs_score_sym} must not be called when fastscan=False")

            def _track_sd(self_i: Any, q_i: Any, **kw: Any) -> Any:
                dense_called["n"] += 1
                kw["use_metal"] = False  # keep pure CPU inside mock
                return orig_sd(self_i, q_i, **kw)

            mp.setattr(vc, "_resolve_use_metal", lambda use_metal: fake_mx if use_metal is not False else None)
            mp.setattr(vc, fs_score_sym, _forbid_fs)
            mp.setattr(vc.CompressedVPackIndex, "score_dense", _track_sd)

            sc_optout = idx_s1.score_dc_maxsim(
                q_pos, q_neg, neg_weight=0.8, allow_bitset=dense_bs, use_metal="auto", fastscan=False
            )
            assert dense_called["n"] == 2
            assert float(np.max(np.abs(sc_optout[dense_mask & (np.diff(offs) > 0)] - ref_dc[dense_mask & (np.diff(offs) > 0)]))) <= 2e-5

    # 2) gw1b_fwht & pq4d_c16: Metal MaxSim kernels DO exist!
    #    - Unfiltered (use_metal="auto") AND explicit use_metal=True MUST preserve Metal MaxSim kernels.
    #    - Dense allow_bitset filtering with use_metal="auto" MUST route to SIMD allow_bitset FastScan!
    for codec, mtl_sym, fs_score_sym, fs_topk_sym in (
        ("gw1b_fwht", "gw1b_maxsim_score_metal", "gw1b_1bq_score_maxsim_fast", "gw1b_1bq_maxsim_search_topk_fast"),
        ("pq4d_c16", "pq4d_c16_maxsim_score_metal", "pq4d_c16_score_maxsim_fastscan", "pq4d_c16_maxsim_search_topk_fastscan"),
    ):
        idx_m = vc.CompressedVPackIndex.build(
            vecs, codec=codec, doc_offsets=offs, include_rerank_fp16=False, pq_iters=4, use_metal=False
        )
        with monkeypatch.context() as mp:
            counts = {"metal": 0, "fs_score": 0, "fs_topk": 0}
            orig_fs_score = getattr(vc, fs_score_sym)
            orig_fs_topk = getattr(vc, fs_topk_sym)

            def _fake_metal_ms(*_a: Any, **_kw: Any) -> Any:
                counts["metal"] += 1
                return fake_mx.array(np.arange(n_docs, dtype=np.float32) * np.float32(1e-3), dtype=np.float32)

            def _wrap_fs_score(*a: Any, _orig: Any = orig_fs_score, **kw: Any) -> Any:
                counts["fs_score"] += 1
                return _orig(*a, **kw)

            @functools.wraps(orig_fs_topk)
            def _wrap_fs_topk(*a: Any, _orig: Any = orig_fs_topk, **kw: Any) -> Any:
                counts["fs_topk"] += 1
                return _orig(*a, **kw)

            mp.setattr(vc, "_resolve_use_metal", lambda use_metal: fake_mx if use_metal is not False else None)
            mp.setattr(
                idx_m,
                "_get_mlx_buffers",
                lambda mx, need_rerank=False: {
                    "mu": idx_m.mu_f32,
                    "r1": idx_m._r1_f32,
                    "r2": idx_m._r2_f32,
                    "codes": idx_m.codes_u32,
                    "norms": idx_m.norms_f16,
                    "codebook": idx_m.codebook_f32,
                    "cb_half_n2": np.zeros((16,), dtype=np.float32),
                    "scale_bias": idx_m.scale_bias_f16,
                    "doc_offsets": offs,
                },
            )
            mp.setattr(
                vc, "_q_center_fwht_signs_metal",
                lambda q, mu, r1, r2: vc.prepare_queries_cpu(np.asarray(q), mu, r1, r2)[1:],
            )
            mp.setattr(
                vc, "_q_center_fwht_rotate_metal",
                lambda q, mu, r1, r2: vc.prepare_queries_cpu(np.asarray(q), mu, r1, r2)[::3],
            )
            mp.setattr(vc, mtl_sym, _fake_metal_ms)
            mp.setattr(vc, fs_score_sym, _wrap_fs_score)
            mp.setattr(vc, fs_topk_sym, _wrap_fs_topk)
            if codec == "pq4d_c16":
                mp.setattr(ck, fs_topk_sym, _wrap_fs_topk)

            # Unfiltered use_metal="auto" -> Metal preserved
            _ = idx_m.score_dc_maxsim(q_pos, q_neg, use_metal="auto")
            assert counts["metal"] == 2 and counts["fs_score"] == 0

            # Filtered allow_bitset with explicit use_metal=True -> Metal preserved
            _ = idx_m.score_dc_maxsim(q_pos, q_neg, allow_bitset=dense_bs, use_metal=True)
            assert counts["metal"] == 4 and counts["fs_score"] == 0

            # Filtered allow_bitset with use_metal="auto" -> SIMD in-scan FastScan (skips disallowed docs!)
            _ = idx_m.score_dc_maxsim(q_pos, q_neg, allow_bitset=dense_bs, use_metal="auto")
            assert counts["metal"] == 4 and counts["fs_score"] == 2

            # Filtered search_maxsim with use_metal="auto" -> SIMD in-scan Top-K FastScan!
            _ = idx_m.search_maxsim(q_pos, k=6, allow_mask=dense_mask, use_metal="auto")
            assert counts["fs_topk"] == 1

            # Filtered search_maxsim with explicit use_metal=True -> Metal preserved!
            _ = idx_m.search_maxsim(q_pos, k=6, allow_mask=dense_mask, use_metal=True)
            assert counts["metal"] == 5 and counts["fs_topk"] == 1


@pytest.mark.parametrize("codec", ["gw1b_fwht", "e8_2b", "l5_r4"])
def test_fs_4yz3_dc_maxsim_zero_temp_ram_explosion(codec: str) -> None:
    """Verify default `score_dc_maxsim` (`fastscan=True`) avoids `[Q, N_toks]` temp-RAM explosion & holds `<= 2e-5` parity."""
    rng = np.random.default_rng(4099)
    dim = 256
    n_docs = 512
    toks_per_doc = 8
    n_toks = n_docs * toks_per_doc  # 4096 tokens
    offs = np.arange(0, n_toks + 1, toks_per_doc, dtype=np.int32)
    vecs = _unit_vecs(rng, n_toks, dim)
    q_pos = _unit_vecs(rng, 8, dim)
    q_neg = _unit_vecs(rng, 4, dim)

    idx = vc.CompressedVPackIndex.build(
        vecs, codec=codec, doc_offsets=offs, include_rerank_fp16=False, l5_encoder="B2_1x1", use_metal=False
    )

    # Warm up library handle before tracing allocations
    _ = idx.score_dc_maxsim(q_pos, q_neg, neg_weight=0.75, use_metal=False)

    tracemalloc.start()
    sc_fast = idx.score_dc_maxsim(q_pos, q_neg, neg_weight=0.75, use_metal=False)
    _, peak_fast = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    sc_ref = idx.score_dc_maxsim(q_pos, q_neg, neg_weight=0.75, fastscan=False, use_metal=False)
    _, peak_slow = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    max_diff = float(np.max(np.abs(sc_fast - sc_ref)))
    assert max_diff <= 2e-5, f"{codec} parity drift {max_diff:.3e} > 2e-5"
    # FastScan allocates only O(Q*D + N_docs) << 512 KiB vs multi-MiB dequant/score_dense temp arrays
    assert peak_fast < 512 * 1024, f"{codec} fastscan temp RAM too high: {peak_fast / 1024:.1f} KiB"
    assert peak_slow > peak_fast * 4, (
        f"{codec} expected fastscan peak ({peak_fast}) << fastscan=False peak ({peak_slow})"
    )


# ---------------------------------------------------------------------------
# 6. Rosetta 2 x86_64 Live Execution Parity (SSE4.2 & AVX2, -Wall -Wextra -Werror)
# ---------------------------------------------------------------------------


def _rosetta_available() -> bool:
    if platform.system() != "Darwin" or platform.machine().lower() != "arm64":
        return False
    p = subprocess.run(["arch", "-x86_64", "/usr/bin/true"], capture_output=True, check=False)
    return p.returncode == 0


_X86_MAXSIM_PARITY_RUNNER_CPP = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" {
const char* fast_cpu_active_isa_name();
int fast_cpu_set_runtime_isa_override(const char* name);

void fast_cpu_gw1b_1bq_score_dense(const uint8_t*, const float*, const float*, const uint8_t*, const uint16_t*, int, int, int, int, const uint64_t*, int, float*);
void fast_cpu_gw1b_1bq_topk_filtered(const uint8_t*, const float*, const float*, const uint8_t*, const uint16_t*, int, int, int, int, int, const uint64_t*, int, int32_t*, float*);
void fast_cpu_gw1b_1bq_maxsim_scores_filtered(const uint8_t*, const float*, const float*, const uint8_t*, const uint16_t*, const int32_t*, int, int, int, int, int, const uint64_t*, int, const int32_t*, int, float*);
void fast_cpu_gw1b_1bq_maxsim_topk_filtered(const uint8_t*, const float*, const float*, const uint8_t*, const uint16_t*, const int32_t*, int, int, int, int, int, int, const uint64_t*, int, const int32_t*, int, int32_t*, float*);
void fast_cpu_e8_2b_maxsim_scores_filtered(const float*, const float*, const uint32_t*, const uint16_t*, const int32_t*, int, int, int, int, int, int, const uint64_t*, int, const int32_t*, int, float*);
void fast_cpu_e8_2b_maxsim_topk_filtered(const float*, const float*, const uint32_t*, const uint16_t*, const int32_t*, int, int, int, int, int, int, int, const uint64_t*, int, const int32_t*, int, int32_t*, float*);
void fast_cpu_l5_r4_maxsim_scores_filtered(const float*, const float*, const uint32_t*, const uint16_t*, const int32_t*, int, int, int, int, int, int, int, const uint64_t*, int, const int32_t*, int, float*);
void fast_cpu_l5_r4_maxsim_topk_filtered(const float*, const float*, const uint32_t*, const uint16_t*, const int32_t*, int, int, int, int, int, int, int, int, const uint64_t*, int, const int32_t*, int, int32_t*, float*);
void fast_cpu_pq4d_c16_pack_blocks(const uint8_t*, int, int, int, uint8_t*);
void fast_cpu_pq4d_c16_scores(const float*, const float*, const float*, const uint8_t*, const uint16_t*, int, int, int, int, int, float*);
}

static uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

static uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (x >> 13) & 0x3FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > md) md = d;
    }
    return md;
}

struct SuiteOut {
    std::vector<float> gw_d, gw_ts, gw_ms, gw_ms_ts;
    std::vector<int32_t> gw_ti, gw_ms_ti;
    std::vector<float> e8_ms, e8_ms_ts;
    std::vector<int32_t> e8_ms_ti;
    std::vector<float> l5_ms, l5_ms_ts;
    std::vector<int32_t> l5_ms_ti;
    std::vector<float> pq21;
};

static void run_suite(SuiteOut& out, int threads) {
    uint32_t seed = 20261209u;
    const int D = 128;
    const int Q = 80;  // multi-chunk (> 64 & > 32)
    // Straddles 16-vec (SSE4.2) and 32-vec (AVX2) tile boundaries + empty docs!
    const int lengths[] = {0, 1, 2, 3, 5, 13, 16, 17, 31, 32, 33, 0, 40, 0, 9};
    const int N_docs = static_cast<int>(sizeof(lengths) / sizeof(lengths[0]));
    std::vector<int32_t> offs(N_docs + 1, 0);
    for (int i = 0; i < N_docs; ++i) offs[i + 1] = offs[i] + lengths[i];
    const int N_toks = offs[N_docs];

    std::vector<float> q_rot(static_cast<size_t>(Q) * D);
    std::vector<float> q_norm(Q), q_const(Q);
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(D));
    for (int i = 0; i < Q * D; ++i) q_rot[i] = (((static_cast<float>(lcg(seed) & 0xFFFFu) / 32768.0f) - 1.0f)) * q_scale;
    for (int q = 0; q < Q; ++q) { q_norm[q] = 0.9f + 0.002f * q; q_const[q] = 0.45f - 0.001f * q; }

    std::vector<uint8_t> q_bits(static_cast<size_t>(Q) * (D / 8));
    std::vector<uint8_t> d_bits(static_cast<size_t>(N_toks) * (D / 8));
    for (auto& b : q_bits) b = static_cast<uint8_t>(lcg(seed) >> 24);
    for (auto& b : d_bits) b = static_cast<uint8_t>(lcg(seed) >> 24);

    std::vector<uint16_t> d_norms(N_toks);
    std::vector<uint16_t> sb(static_cast<size_t>(N_toks) * 2);
    for (int j = 0; j < N_toks; ++j) {
        d_norms[j] = f32_to_f16(0.75f + 0.001f * (j % 37));
        sb[2 * j + 0] = f32_to_f16(0.08f + 0.0005f * (j % 29));
        sb[2 * j + 1] = f32_to_f16(-0.35f - 0.001f * (j % 19));
    }
    // Zero-norm doc sentinel on token 0 (doc 1)
    d_norms[0] = f32_to_f16(-1.0f);
    sb[0] = f32_to_f16(0.0f);
    sb[1] = f32_to_f16(1.0f);

    std::vector<uint32_t> e8_codes(static_cast<size_t>(N_toks) * (D / 16));
    std::vector<uint32_t> l5_codes(static_cast<size_t>(N_toks) * ((D / 128) * 11));
    for (auto& w : e8_codes) w = lcg(seed);
    for (auto& w : l5_codes) w = lcg(seed);

    uint64_t bs_docs = 0ULL;
    for (int d = 0; d < N_docs; d += 2) bs_docs |= (1ULL << d);
    uint64_t bs_toks[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    for (int j = 0; j < N_toks; j += 2) bs_toks[j >> 6] |= (1ULL << (j & 63));
    const int32_t dids[] = {12, 1, 12, 7, 10};

    out.gw_d.resize(static_cast<size_t>(Q) * N_toks);
    fast_cpu_gw1b_1bq_score_dense(q_bits.data(), q_norm.data(), q_const.data(), d_bits.data(), d_norms.data(), Q, N_toks, D, threads, bs_toks, 4, out.gw_d.data());

    out.gw_ti.resize(Q * 5); out.gw_ts.resize(Q * 5);
    fast_cpu_gw1b_1bq_topk_filtered(q_bits.data(), q_norm.data(), q_const.data(), d_bits.data(), d_norms.data(), Q, N_toks, D, 5, threads, bs_toks, 4, out.gw_ti.data(), out.gw_ts.data());

    out.gw_ms.clear(); out.gw_ms_ti.clear(); out.gw_ms_ts.clear();
    for (int agg = 0; agg <= 2; ++agg) {
        std::vector<float> a(N_docs);
        fast_cpu_gw1b_1bq_maxsim_scores_filtered(q_bits.data(), q_norm.data(), q_const.data(), d_bits.data(), d_norms.data(), offs.data(), Q, N_docs, D, agg, threads, &bs_docs, 1, nullptr, 0, a.data());
        out.gw_ms.insert(out.gw_ms.end(), a.begin(), a.end());
        std::vector<int32_t> ia(5); std::vector<float> sa(5);
        fast_cpu_gw1b_1bq_maxsim_topk_filtered(q_bits.data(), q_norm.data(), q_const.data(), d_bits.data(), d_norms.data(), offs.data(), Q, N_docs, D, 5, agg, threads, nullptr, 0, dids, 5, ia.data(), sa.data());
        out.gw_ms_ti.insert(out.gw_ms_ti.end(), ia.begin(), ia.end());
        out.gw_ms_ts.insert(out.gw_ms_ts.end(), sa.begin(), sa.end());
    }

    out.e8_ms.clear(); out.e8_ms_ti.clear(); out.e8_ms_ts.clear();
    for (int sym = 0; sym <= 1; ++sym) {
        for (int agg = 0; agg <= 2; ++agg) {
            std::vector<float> a(N_docs);
            fast_cpu_e8_2b_maxsim_scores_filtered(q_rot.data(), q_const.data(), e8_codes.data(), sb.data(), offs.data(), Q, N_docs, D, sym, agg, threads, nullptr, 0, nullptr, 0, a.data());
            out.e8_ms.insert(out.e8_ms.end(), a.begin(), a.end());
            std::vector<int32_t> ia(5); std::vector<float> sa(5);
            fast_cpu_e8_2b_maxsim_topk_filtered(q_rot.data(), q_const.data(), e8_codes.data(), sb.data(), offs.data(), Q, N_docs, D, sym, 5, agg, threads, &bs_docs, 1, nullptr, 0, ia.data(), sa.data());
            out.e8_ms_ti.insert(out.e8_ms_ti.end(), ia.begin(), ia.end());
            out.e8_ms_ts.insert(out.e8_ms_ts.end(), sa.begin(), sa.end());
        }
    }

    out.l5_ms.clear(); out.l5_ms_ti.clear(); out.l5_ms_ts.clear();
    for (int cm = 0; cm <= 2; ++cm) {
        int sym_min = (cm == 0) ? 0 : 1;
        for (int sym = sym_min; sym <= 1; ++sym) {
            for (int agg = 0; agg <= 2; ++agg) {
                std::vector<float> a(N_docs);
                fast_cpu_l5_r4_maxsim_scores_filtered(q_rot.data(), q_const.data(), l5_codes.data(), sb.data(), offs.data(), Q, N_docs, D, sym, cm, agg, threads, nullptr, 0, nullptr, 0, a.data());
                out.l5_ms.insert(out.l5_ms.end(), a.begin(), a.end());
                std::vector<int32_t> ia(5); std::vector<float> sa(5);
                fast_cpu_l5_r4_maxsim_topk_filtered(q_rot.data(), q_const.data(), l5_codes.data(), sb.data(), offs.data(), Q, N_docs, D, sym, cm, 5, agg, threads, nullptr, 0, dids, 5, ia.data(), sa.data());
                out.l5_ms_ti.insert(out.l5_ms_ti.end(), ia.begin(), ia.end());
                out.l5_ms_ts.insert(out.l5_ms_ts.end(), sa.begin(), sa.end());
            }
        }
    }

    const int n_code_bytes = D / 8;
    std::vector<float> cb(16 * 4);
    for (auto& v : cb) v = (static_cast<float>(lcg(seed) & 0xFFFFu) / 32768.0f) - 1.0f;
    std::vector<uint8_t> pq_u8(static_cast<size_t>(N_toks) * n_code_bytes);
    for (auto& b : pq_u8) b = static_cast<uint8_t>(lcg(seed) >> 24);
    const int n_blk = (N_toks + 31) / 32;
    std::vector<uint8_t> pq_packed(static_cast<size_t>(n_blk) * n_code_bytes * 32, 0);
    fast_cpu_pq4d_c16_pack_blocks(pq_u8.data(), N_toks, n_code_bytes, threads, pq_packed.data());
    out.pq21.resize(static_cast<size_t>(8) * N_toks);
    fast_cpu_pq4d_c16_scores(q_rot.data(), q_const.data(), cb.data(), pq_packed.data(), sb.data(), 8, N_toks, D, 21, threads, out.pq21.data());
}

int main(int argc, char** argv) {
    const char* active = fast_cpu_active_isa_name();
    std::printf("ACTIVE=%s\n", active);
    if (argc > 1 && std::strcmp(active, argv[1]) != 0) {
        std::fprintf(stderr, "Expected backend %s, got %s\n", argv[1], active);
        return 2;
    }

    SuiteOut act, ref;
    run_suite(act, 2);
    if (fast_cpu_set_runtime_isa_override("portable_cpp") != 0) return 3;
    run_suite(ref, 1);

    float d_gw_d = max_abs_diff(act.gw_d, ref.gw_d);
    float d_gw_ms = max_abs_diff(act.gw_ms, ref.gw_ms);
    float d_e8_ms = max_abs_diff(act.e8_ms, ref.e8_ms);
    float d_l5_ms = max_abs_diff(act.l5_ms, ref.l5_ms);
    float d_pq21 = max_abs_diff(act.pq21, ref.pq21);

    std::printf("DIFFS gw_d=%.2e gw_ms=%.2e e8_ms=%.2e l5_ms=%.2e pq21=%.2e\n", d_gw_d, d_gw_ms, d_e8_ms, d_l5_ms, d_pq21);

    if (d_gw_d > 1e-5f || act.gw_d[0] != 0.0f) return 10;
    if (act.gw_ti != ref.gw_ti || max_abs_diff(act.gw_ts, ref.gw_ts) > 1e-5f) return 11;
    if (d_gw_ms > 2e-5f || act.gw_ms_ti != ref.gw_ms_ti || max_abs_diff(act.gw_ms_ts, ref.gw_ms_ts) > 2e-5f) return 12;
    if (d_e8_ms > 5e-5f || act.e8_ms[0] != -1e30f || act.e8_ms[1] != 0.0f) return 20;
    if (act.e8_ms_ti != ref.e8_ms_ti || max_abs_diff(act.e8_ms_ts, ref.e8_ms_ts) > 5e-5f) return 21;
    if (d_l5_ms > 5e-5f || act.l5_ms[0] != -1e30f || act.l5_ms[1] != 0.0f) return 30;
    if (act.l5_ms_ti != ref.l5_ms_ti || max_abs_diff(act.l5_ms_ts, ref.l5_ms_ts) > 5e-5f) return 31;
    if (d_pq21 > 1e-5f || act.pq21[0] != 0.0f) return 40;
    return 0;
}
"""


def test_rosetta_x86_64_avx2_and_sse42_maxsim_parity(tmp_path: Path) -> None:
    sys_name = platform.system()
    host_mach = platform.machine().lower()
    cxx = ck._find_cxx_compiler()
    assert cxx is not None

    if host_mach in ("x86_64", "amd64"):
        lib_path, _ = ck.build_multi_isa_x86_shared_lib(
            cache_dir=tmp_path / "multi_cache", cxx=cxx, system=sys_name, arch="x86_64", load=False
        )
        runner_src = tmp_path / "maxsim_runner.cpp"
        runner_bin = tmp_path / "maxsim_runner"
        runner_src.write_text(_X86_MAXSIM_PARITY_RUNNER_CPP, encoding="utf-8")
        link_extra = [f"-Wl,-rpath,{lib_path.parent}"]
        if sys_name == "Linux":
            link_extra.append("-pthread")
        subprocess.run(
            [cxx, "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-mno-avx", str(runner_src), str(lib_path), *link_extra, "-o", str(runner_bin)],
            check=True,
        )
        proc = subprocess.run([str(runner_bin)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Native x86_64 parity failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        return

    if not _rosetta_available():
        pytest.skip("Neither native x86_64 nor macOS Rosetta 2 available")

    lib_path, _ = ck.build_multi_isa_x86_shared_lib(
        cache_dir=tmp_path / "multi_cache", cxx=cxx, system="Darwin", arch="x86_64", load=False
    )
    runner_src = tmp_path / "maxsim_runner.cpp"
    runner_bin = tmp_path / "maxsim_runner"
    runner_src.write_text(_X86_MAXSIM_PARITY_RUNNER_CPP, encoding="utf-8")
    subprocess.run(
        [
            cxx, "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror",
            "-arch", "x86_64", "-mno-avx",
            str(runner_src), str(lib_path),
            f"-Wl,-rpath,{lib_path.parent}",
            "-o", str(runner_bin),
        ],
        check=True,
    )

    # 1. SSE4.2 under Rosetta 2
    env_sse = os.environ.copy()
    env_sse.pop("ROSETTA_ADVERTISE_AVX", None)
    env_sse.pop("FAST_SILICON_CPU_BACKEND", None)
    p_sse = subprocess.run(["arch", "-x86_64", str(runner_bin), "sse42"], env=env_sse, capture_output=True, text=True, check=False)
    assert p_sse.returncode == 0, f"Rosetta SSE4.2 failed ({p_sse.returncode}):\n{p_sse.stdout}\n{p_sse.stderr}"

    # 2. AVX2 under Rosetta 2 (ROSETTA_ADVERTISE_AVX=1)
    env_avx2 = env_sse.copy()
    env_avx2["ROSETTA_ADVERTISE_AVX"] = "1"
    p_avx2 = subprocess.run(["arch", "-x86_64", str(runner_bin), "avx2"], env=env_avx2, capture_output=True, text=True, check=False)
    assert p_avx2.returncode == 0, f"Rosetta AVX2 failed ({p_avx2.returncode}):\n{p_avx2.stdout}\n{p_avx2.stderr}"

    # 3. Portable C++ override under Rosetta 2
    env_port = env_avx2.copy()
    env_port["FAST_SILICON_CPU_BACKEND"] = "portable_cpp"
    p_port = subprocess.run(["arch", "-x86_64", str(runner_bin), "portable_cpp"], env=env_port, capture_output=True, text=True, check=False)
    assert p_port.returncode == 0, f"Rosetta portable_cpp failed ({p_port.returncode}):\n{p_port.stdout}\n{p_port.stderr}"

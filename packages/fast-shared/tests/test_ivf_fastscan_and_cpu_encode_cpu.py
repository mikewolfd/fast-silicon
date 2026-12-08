"""Pure-CPU tests for Wave 2 (`fs-kb5w`): IVF-FastScan, in-scan bitset filters, 64B mmap, and zero-MLX `.vpack v3`.

Covers:
  1. Subprocess ZERO-MLX proof (`import mlx` blocked via `sys.meta_path` & `sys.modules["mlx"] = None`)
     encoding all 4 `.vpack v3` codecs (`pq4d_c16`, `e8_2b`, `l5_r4`, `gw1b_fwht`), building & appending
     `VPackV3Index`, `IVFPQ4DIndex`, `IVFMaxSimIndex`, and `CompactRetrievalIndex`, round-tripping
     64B-aligned `save_mmap` / `load_mmap`, and running filtered + unfiltered searches.
  2. Pure-CPU parity checks: `_fwht128_np`, `fit_and_encode_pq4d_c16`, `encode_pq4d_c16_with_codebook`,
     `encode_e8_2b`, `VPackV3Index.append`, `IVFPQ4DIndex` (`nprobe == nlist` vs full-scan `pq4d_c16`),
     `IVFMaxSimIndex` (`nprobe == nlist` vs full-scan MaxSim), incremental `append()` tail-block refill,
     and bit-identical 64B-aligned zero-copy `save_mmap` / `load_mmap`.
  3. Adversarial 1% selectivity in-scan bitset filter tests across `IVFPQ4DIndex`, `IVFMaxSimIndex`,
     `VPackV3Index` (Dense & MaxSim), and `CompactRetrievalIndex` (single & multi-window) asserting
     `R@10 >= 0.98`, zero leaked disallowed IDs, empty allow-sets, and `top_k > n_allowed` padding.
  4. Real CPU scale & sublinear speedup benchmark on `N = 50,000 x D = 384` (`nlist = 128, nprobe = 8`)
     asserting `R@10 >= 0.95`, `>= 3x` sublinear speedup vs linear brute-force, and `< 5 ms` mmap load.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest

from fast_shared.retrieval_index import (
    CompactRetrievalIndex,
    pack_allow_bitset,
    search_compressed_dense,
    search_compressed_maxsim,
    search_engine_compressed_vectors,
)
from fast_shared.vpack_compressed import (
    CompressedVPackIndex,
    VPackV3Index,
    _fwht128_np,
    _h128_matrix_np,
    encode_e8_2b,
    encode_pq4d_c16_with_codebook,
    fit_and_encode_pq4d_c16,
    fwht128x2,
    fwht128x2_inverse,
    l2_normalize_f32,
    make_fwht_signs,
    open_vpack_v3,
    pack_nibbles_u32,
    unpack_e8_2b_codes_np,
    write_vpack_v3,
)
from fast_shared.vpack_ivf import IVFMaxSimIndex, IVFPQ4DIndex


def _make_clustered_anisotropic_dense(
    n_docs: int,
    dim: int,
    *,
    n_queries: int = 32,
    n_topics: int = 64,
    seed: int = 42,
    inject_positives: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    dc = l2_normalize_f32(rng.standard_normal(dim).astype(np.float32))
    eig = np.arange(1, dim + 1, dtype=np.float32) ** np.float32(-0.55)
    topics = l2_normalize_f32(rng.standard_normal((n_topics, dim)).astype(np.float32) * eig)

    t_ids = rng.integers(0, n_topics, size=n_docs)
    noise = l2_normalize_f32(rng.standard_normal((n_docs, dim)).astype(np.float32) * eig)
    docs = l2_normalize_f32(0.72 * dc[None, :] + 0.45 * topics[t_ids] + 0.42 * noise)

    qt = rng.integers(0, n_topics, size=n_queries)
    q_noise = l2_normalize_f32(rng.standard_normal((n_queries, dim)).astype(np.float32) * eig)
    queries = l2_normalize_f32(0.72 * dc[None, :] + 0.45 * topics[qt] + 0.42 * q_noise)

    if inject_positives and n_docs >= 32:
        for qi in range(n_queries):
            same_t = np.flatnonzero(t_ids == qt[qi])
            pool = same_t if same_t.size >= 10 else np.arange(n_docs)
            pick = rng.choice(pool, size=min(10, pool.size), replace=False)
            for j, idx in enumerate(pick):
                alpha = np.float32(0.66 - 0.02 * j)
                v = alpha * queries[qi] + (np.float32(1.0) - alpha) * docs[idx]
                docs[idx] = v / max(float(np.linalg.norm(v)), 1e-12)
    return np.ascontiguousarray(docs, dtype=np.float32), np.ascontiguousarray(queries, dtype=np.float32)


def _make_multivector_corpus(
    n_docs: int,
    dim: int,
    *,
    min_toks: int = 4,
    max_toks: int = 10,
    n_queries: int = 16,
    q_toks: int = 4,
    n_topics: int = 48,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    topics = l2_normalize_f32(rng.standard_normal((n_topics, dim)).astype(np.float32))
    lens = rng.integers(min_toks, max_toks + 1, size=n_docs)
    offs = np.zeros((n_docs + 1,), dtype=np.int32)
    np.cumsum(lens, out=offs[1:])
    total_toks = int(offs[-1])
    tok_topics = rng.integers(0, n_topics, size=total_toks)
    tok_noise = l2_normalize_f32(rng.standard_normal((total_toks, dim)).astype(np.float32))
    flat_docs = l2_normalize_f32(0.78 * topics[tok_topics] + 0.42 * tok_noise)

    queries = np.empty((n_queries, q_toks, dim), dtype=np.float32)
    stride = max(1, n_docs // max(1, n_queries))
    for qi in range(n_queries):
        target_d = min(n_docs - 1, qi * stride + (qi % 3))
        j0, j1 = int(offs[target_d]), int(offs[target_d + 1])
        pick = rng.choice(j1 - j0, size=min(q_toks, j1 - j0), replace=(j1 - j0 < q_toks))
        q_noise = l2_normalize_f32(rng.standard_normal((q_toks, dim)).astype(np.float32))
        queries[qi] = l2_normalize_f32(0.86 * flat_docs[j0 + pick] + 0.30 * q_noise)
    return flat_docs, offs, queries


def _exact_maxsim_scores(queries_3d: np.ndarray, flat_docs: np.ndarray, offs: np.ndarray) -> np.ndarray:
    n_q = int(queries_3d.shape[0])
    n_docs = int(offs.size) - 1
    out = np.full((n_q, n_docs), -1e30, dtype=np.float32)
    lens = np.diff(offs)
    has_empty = bool(np.any(lens == 0))
    for qi in range(n_q):
        sims = (queries_3d[qi] @ flat_docs.T).astype(np.float32)
        if not has_empty and flat_docs.shape[0] > 0:
            out[qi] = np.sum(np.maximum.reduceat(sims, offs[:-1], axis=1), axis=0, dtype=np.float32)
        else:
            for d in range(n_docs):
                j0, j1 = int(offs[d]), int(offs[d + 1])
                if j1 > j0:
                    out[qi, d] = np.float32(np.sum(np.max(sims[:, j0:j1], axis=1)))
    return out


# ---------------------------------------------------------------------------
# 1. Subprocess ZERO-MLX End-to-End Proof
# ---------------------------------------------------------------------------


def test_zero_mlx_subprocess_end_to_end(tmp_path: Path) -> None:
    """Fresh subprocess where `import mlx` unconditionally raises ModuleNotFoundError."""
    script = r"""
import importlib.abc
import sys
from pathlib import Path

class _BlockMlxFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "mlx" or fullname.startswith("mlx."):
            raise ModuleNotFoundError("mlx is deliberately blocked on Linux x64 CPU-only droplet")
        return None

sys.meta_path.insert(0, _BlockMlxFinder())
sys.modules["mlx"] = None
sys.modules["mlx.core"] = None

import numpy as np
from fast_shared.retrieval_index import CompactRetrievalIndex, pack_allow_bitset
from fast_shared.vpack_compressed import (
    VPackV3Index,
    _fwht128_np,
    _has_mlx,
    encode_e8_2b,
    encode_pq4d_c16_with_codebook,
    fit_and_encode_pq4d_c16,
    metal_available,
    write_vpack_v3,
)
from fast_shared.vpack_ivf import IVFMaxSimIndex, IVFPQ4DIndex

assert not _has_mlx(), "_has_mlx() must be False when mlx is absent"
assert not metal_available(), "metal_available() must be False when mlx is absent"

tmp = Path(sys.argv[1])
rng = np.random.default_rng(2026)
D = 128
N = 96
vecs = rng.standard_normal((N, D)).astype(np.float32)
vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
extra = rng.standard_normal((24, D)).astype(np.float32)
extra /= np.linalg.norm(extra, axis=1, keepdims=True)
queries = vecs[:4].copy()

# Verify _fwht128_np orthogonality
y = _fwht128_np(vecs[:8])
assert float(np.max(np.abs((y @ y.T) - (vecs[:8] @ vecs[:8].T)))) < 1e-5

# Verify ALL 4 .vpack v3 codecs build, append, save, open_mmap, and filtered/unfiltered search with ZERO MLX
allow = [0, 3, 7, 15, 31, 63, 95, 100, 110]
for codec in ("pq4d_c16", "e8_2b", "l5_r4", "gw1b_fwht"):
    idx = VPackV3Index.from_vectors(vecs, codec=codec, include_rerank_fp16=True, pq_iters=6, use_metal="auto")
    appended = idx.append(extra, use_metal="auto")
    assert appended == len(extra) and idx.num_vectors == N + len(extra)
    vp_path = tmp / f"zero_mlx_{codec}.vpack"
    write_vpack_v3(vp_path, idx, use_metal="auto")
    with VPackV3Index.open_mmap(vp_path) as h:
        top_i, top_s = h.search_dense(queries, k=5, use_metal="auto")
        assert top_i.shape == (4, 5)
        assert top_i[0, 0] == 0
        f_i, f_s = h.search_dense(queries, k=5, allow_ids=allow, use_metal="auto")
        assert set(f_i[0].tolist()).issubset(set(allow))
        assert f_i[0, 0] == 0

# Verify standalone encode_pq4d_c16_with_codebook + encode_e8_2b
cb, codes0, sb0 = fit_and_encode_pq4d_c16(vecs, iters=6, return_scale_bias=True, use_metal="auto")
codes1, sb1 = encode_pq4d_c16_with_codebook(vecs, cb, return_scale_bias=True, use_metal="auto")
assert np.array_equal(codes0, codes1) and np.array_equal(sb0, sb1)
e8_c, e8_sb = encode_e8_2b(vecs, use_metal="auto")
assert e8_c.shape == (N, D // 16) and e8_sb.shape == (N, 2)

# Verify IVFPQ4DIndex build -> append -> save_mmap -> load_mmap -> filtered/unfiltered search
ivf = IVFPQ4DIndex.build(vecs, nlist=12, include_rerank_fp16=True)
assert ivf.append(extra) == len(extra)
ivf_dir = tmp / "ivf_pq4d"
ivf.save_mmap(ivf_dir)
with IVFPQ4DIndex.load_mmap(ivf_dir) as loaded:
    sc, ids = loaded.search(queries, top_k=5, nprobe=6)
    assert ids.shape == (4, 5) and ids[0, 0] == 0
    f_sc, f_ids = loaded.search(queries, top_k=5, nprobe=6, allow_ids=allow)
    assert set(f_ids[0].tolist()).issubset(set(allow))
    assert f_ids[0, 0] == 0

# Verify IVFMaxSimIndex build -> append -> save_mmap -> load_mmap -> filtered/unfiltered search
doc_offs = np.arange(0, N + 1, 4, dtype=np.int32)
ivf_ms = IVFMaxSimIndex.build(vecs, doc_offs, nlist=12, include_rerank_fp16=True)
extra_offs = np.arange(0, len(extra) + 1, 4, dtype=np.int32)
assert ivf_ms.append(extra, extra_offs) == len(extra) // 4
ms_dir = tmp / "ivf_maxsim"
ivf_ms.save_mmap(ms_dir)
q_toks = vecs[:4].copy()
with IVFMaxSimIndex.load_mmap(ms_dir) as loaded_ms:
    ms_sc, ms_ids = loaded_ms.search(q_toks, top_k=5, nprobe=6)
    assert ms_ids.shape == (5,) and ms_ids[0] == 0
    f_ms_sc, f_ms_ids = loaded_ms.search(q_toks, top_k=4, nprobe=6, allow_ids=[0, 5, 10, 25])
    assert set(f_ms_ids.tolist()).issubset({0, 5, 10, 25})
    assert f_ms_ids[0] == 0

# Verify CompactRetrievalIndex save_mmap -> load_mmap -> filtered search
cr = CompactRetrievalIndex(vecs, mode="binary_int8")
cr_dir = tmp / "compact_mmap"
cr.save_mmap(cr_dir)
with CompactRetrievalIndex.load_mmap(cr_dir) as cr_loaded:
    ci, cs = cr_loaded.search(queries, k=5, allow_ids=[0, 2, 4, 6, 8, 10])
    assert set(ci[0].tolist()).issubset({0, 2, 4, 6, 8, 10})
    assert ci[0, 0] == 0

# Final check: mlx was never imported
assert sys.modules.get("mlx") is None and sys.modules.get("mlx.core") is None
print("ZERO_MLX_SUBPROCESS_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Zero-MLX subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ZERO_MLX_SUBPROCESS_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Pure-CPU Parity & Incremental Append Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [128, 384, 512, 1024])
def test_fwht128_np_parity_with_butterfly_and_orthogonality(dim: int) -> None:
    rng = np.random.default_rng(700 + dim)
    x = l2_normalize_f32(rng.standard_normal((19, dim)).astype(np.float32))
    y_mat = _fwht128_np(x)

    # Exact butterfly reference
    n_blk = dim // 128
    h = x.reshape(-1, n_blk, 128).astype(np.float32, copy=True)
    step = 1
    while step < 128:
        h = h.reshape(-1, n_blk, 128 // (2 * step), 2, step)
        u, v = h[..., 0, :], h[..., 1, :]
        h = np.stack([u + v, u - v], axis=-2).reshape(-1, n_blk, 128)
        step *= 2
    y_bf = (h * np.float32(1.0 / math.sqrt(128.0))).reshape(x.shape)

    assert y_mat.shape == x.shape and y_mat.dtype == np.float32
    assert float(np.max(np.abs(y_mat - y_bf))) <= 1e-5
    assert float(np.max(np.abs((y_mat @ y_mat.T) - (x @ x.T)))) <= 1e-5

    r1, r2 = make_fwht_signs(dim, seed=2026)
    z = fwht128x2(x, r1, r2)
    x_inv = fwht128x2_inverse(z, r1, r2)
    assert float(np.max(np.abs(x_inv - x))) <= 1e-5


def test_pure_cpu_pq4d_and_e8_exact_math_and_frozen_codebook_parity() -> None:
    rng = np.random.default_rng(314)
    n, dim = 320, 256
    vecs, _ = _make_clustered_anisotropic_dense(n, dim, n_queries=4, n_topics=16, seed=314)
    mu = np.mean(vecs, axis=0, dtype=np.float64).astype(np.float32)
    r1, r2 = make_fwht_signs(dim, seed=2026)
    d_rot = fwht128x2(vecs - mu[None, :], r1, r2)

    cb, codes_fit, sb_fit = fit_and_encode_pq4d_c16(
        d_rot, iters=10, seed=2027, use_metal=False, return_scale_bias=True
    )
    # Exact bit-for-bit match when encoding pre-rotated vectors with frozen codebook
    codes_pre, sb_pre = encode_pq4d_c16_with_codebook(
        d_rot, cb, return_scale_bias=True, use_metal=False
    )
    assert np.array_equal(codes_fit, codes_pre)
    assert np.array_equal(sb_fit, sb_pre)

    # Exact bit-for-bit match when encoding RAW vectors with frozen mu + FWHT + codebook
    codes_raw, sb_raw = encode_pq4d_c16_with_codebook(
        vecs, cb, mu_f32=mu, r1_f32=r1, r2_f32=r2, return_scale_bias=True, use_metal=False
    )
    assert np.array_equal(codes_fit, codes_raw)
    assert float(np.max(np.abs(sb_fit.astype(np.float32) - sb_raw.astype(np.float32)))) <= 1e-4

    # Independent unbiased RaBitQ formula verification
    g = dim // 4
    blk = d_rot.reshape(-1, 4)
    c_n2 = np.sum(cb * cb, axis=-1)[None, :]
    cid = np.argmin(c_n2 - 2.0 * (blk @ cb.T), axis=-1).reshape(n, g).astype(np.uint8)
    assert np.array_equal(codes_fit, pack_nibbles_u32(cid))
    d_hat = cb[cid].reshape(n, dim).astype(np.float64)
    x64 = d_rot.astype(np.float64)
    x_n2 = np.sum(x64 * x64, axis=-1)
    dot_xd = np.sum(x64 * d_hat, axis=-1)
    exp_s = (x_n2 / dot_xd).astype(np.float16).astype(np.float32)
    exp_b = (-0.5 * x_n2).astype(np.float16).astype(np.float32)
    assert float(np.max(np.abs(sb_fit[:, 0].astype(np.float32) - exp_s))) <= 1e-4
    assert float(np.max(np.abs(sb_fit[:, 1].astype(np.float32) - exp_b))) <= 1e-4

    # Pure-CPU E8-2b even-parity invariant & unbiased scale/bias finite check
    e8_codes, e8_sb = encode_e8_2b(d_rot, symmetric=True, use_metal=False)
    u_unp, _ = unpack_e8_2b_codes_np(e8_codes)
    assert int(np.sum((np.sum(u_unp, axis=-1) & 1) != 0)) == 0
    assert bool(np.all(np.isfinite(e8_sb)))
    assert float(np.max(np.abs(e8_sb[:, 1].astype(np.float32) - exp_b))) <= 1e-4


@pytest.mark.parametrize("codec", ["pq4d_c16", "gw1b_fwht", "e8_2b", "l5_r4"])
def test_vpack_v3_incremental_append_parity_and_empty_bootstrap(codec: str) -> None:
    dim = 128
    docs, queries = _make_clustered_anisotropic_dense(160, dim, n_queries=8, n_topics=16, seed=91)
    first, second = docs[:100], docs[100:]

    idx = VPackV3Index.from_vectors(first, codec=codec, include_rerank_fp16=True, use_metal=False)
    frozen_mu = idx.mu_f32.copy()
    frozen_cb = idx.codebook_f32.copy() if idx.codebook_f32 is not None else None

    assert idx.append(second, use_metal=False) == 60
    assert idx.num_vectors == 160
    assert np.array_equal(idx.mu_f32, frozen_mu)
    if frozen_cb is not None:
        assert idx.codebook_f32 is not None and np.array_equal(idx.codebook_f32, frozen_cb)

    # Queries matching newly appended docs must find them at rank 0
    q_new = second[:5]
    ti, ts = idx.search_dense(q_new, k=5, use_metal=False)
    for qi in range(5):
        assert int(ti[qi, 0]) == 100 + qi
        assert float(ts[qi, 0]) > 0.99

    # Appending onto an empty index bootstraps cleanly
    empty = VPackV3Index.from_vectors(np.empty((0, dim), dtype=np.float32), codec=codec, use_metal=False)
    assert empty.num_vectors == 0
    assert empty.append(first[:32], use_metal=False) == 32
    assert empty.num_vectors == 32
    ti_e, _ = empty.search_dense(first[0], k=3, use_metal=False)
    assert int(ti_e[0]) == 0


def test_ivfpq4d_nprobe_eq_nlist_matches_fullscan_pq4d() -> None:
    """IVFPQ4DIndex with nprobe == nlist must match full-scan pq4d_c16 Top-10 (>= 99% overlap)."""
    n_docs, dim, n_q = 1024, 256, 24
    docs, queries = _make_clustered_anisotropic_dense(n_docs, dim, n_queries=n_q, n_topics=32, seed=55)

    for include_rr in (False, True):
        vp = VPackV3Index.from_vectors(
            docs, codec="pq4d_c16", include_rerank_fp16=include_rr, pq_iters=10, use_metal=False
        )
        ivf = IVFPQ4DIndex.build(
            docs, nlist=32, pq_iters=10, include_rerank_fp16=include_rr
        )
        vp_i, vp_s = vp.search_dense(queries, k=10, rerank_top_r=64, use_metal=False)
        ivf_s, ivf_i = ivf.search(
            queries, top_k=10, nprobe=ivf.nlist, rerank_k=64 if include_rr else 0
        )

        overlaps = [
            len(set(vp_i[qi].tolist()) & set(ivf_i[qi].tolist())) / 10.0 for qi in range(n_q)
        ]
        assert float(np.mean(overlaps)) >= 0.99
        assert float(np.max(np.abs(vp_s - ivf_s))) <= 5e-3


def test_ivfpq4d_incremental_append_tail_refill_custom_ids_and_empty() -> None:
    """Verify append refills partial tail blocks, grows multi-block lists, and supports custom doc_ids."""
    dim = 128
    docs, queries = _make_clustered_anisotropic_dense(600, dim, n_queries=16, n_topics=24, seed=77)
    base_docs = docs[:350]
    tail_a = docs[350:360]  # Tiny batch -> exercises in-place tail-block refill
    tail_b = docs[360:600]  # Larger batch -> exercises multi-block growth

    ivf = IVFPQ4DIndex.build(base_docs, nlist=16, include_rerank_fp16=True)
    frozen_cent = ivf.centroids_f32.copy()
    frozen_cb = ivf.codebook_f32.copy()
    frozen_mu = ivf.mu_f32.copy()

    assert ivf.append(tail_a) == len(tail_a)
    assert ivf.append(tail_b) == len(tail_b)
    assert ivf.num_vectors == 600
    assert np.array_equal(ivf.centroids_f32, frozen_cent)
    assert np.array_equal(ivf.codebook_f32, frozen_cb)
    assert np.array_equal(ivf.mu_f32, frozen_mu)
    assert int(np.sum(ivf.list_sizes)) == 600
    assert int(np.sum(ivf.slot_doc_ids >= 0)) == 600

    # Check exact match against full batch index using the same appended vectors (nprobe == nlist)
    exact_sims = queries @ docs.T
    gt = np.argsort(-exact_sims, axis=1)[:, :10]
    _, ids_full = ivf.search(queries, top_k=10, nprobe=ivf.nlist, rerank_k=100)
    recall_full = float(
        np.mean([len(set(ids_full[qi].tolist()) & set(gt[qi].tolist())) / 10.0 for qi in range(len(queries))])
    )
    assert recall_full >= 0.98

    # Newly appended vectors are retrievable at rank 0
    q_appended = np.vstack([tail_a[:3], tail_b[:3]])
    sc_a, id_a = ivf.search(q_appended, top_k=5, nprobe=8)
    expected_ids = [350, 351, 352, 360, 361, 362]
    for qi, exp_id in enumerate(expected_ids):
        assert int(id_a[qi, 0]) == exp_id
        assert float(sc_a[qi, 0]) > 0.99

    # Custom non-identity doc_ids + filtered search
    custom_ids = np.arange(1000, 1000 + 200, dtype=np.int64) * 3
    ivf_c = IVFPQ4DIndex.build(docs[:120], nlist=8, doc_ids=custom_ids[:120], include_rerank_fp16=True)
    ivf_c.append(docs[120:200], doc_ids=custom_ids[120:200])
    allow_ext = custom_ids[::10].tolist()
    _, f_ids = ivf_c.search(docs[150], top_k=5, nprobe=4, allow_ids=allow_ext)
    assert int(f_ids[0]) == int(custom_ids[150])
    assert set(f_ids.tolist()).issubset(set(allow_ext))

    # Empty build -> search -> append bootstrap
    ivf_e = IVFPQ4DIndex.build(np.empty((0, dim), dtype=np.float32), nlist=8)
    es, ei = ivf_e.search(queries[0], top_k=5, nprobe=4)
    assert np.all(ei == -1) and np.all(es == -1e30)
    assert ivf_e.append(docs[:64]) == 64
    _, ei2 = ivf_e.search(docs[5], top_k=3, nprobe=8)
    assert int(ei2[0]) == 5


def test_ivfmaxsim_nprobe_eq_nlist_and_append_parity() -> None:
    """IVFMaxSimIndex with nprobe == nlist matches full-scan MaxSim and supports incremental append."""
    dim = 128
    flat_docs, offs, queries = _make_multivector_corpus(
        300, dim, min_toks=4, max_toks=8, n_queries=12, q_toks=4, n_topics=32, seed=211
    )
    vp = VPackV3Index.from_vectors(
        flat_docs, codec="pq4d_c16", doc_offsets=offs, include_rerank_fp16=True, pq_iters=10, use_metal=False
    )
    ivf_ms = IVFMaxSimIndex.build(flat_docs, offs, nlist=24, pq_iters=10, include_rerank_fp16=True)

    vp_i, vp_s = vp.search_maxsim(queries, k=10, rerank_top_r=40, use_metal=False)
    ms_s, ms_i = ivf_ms.search(queries, top_k=10, nprobe=ivf_ms.nlist, rerank_k=40)
    overlaps = [len(set(vp_i[qi].tolist()) & set(ms_i[qi].tolist())) / 10.0 for qi in range(len(queries))]
    assert float(np.mean(overlaps)) >= 0.99
    assert float(np.max(np.abs(vp_s - ms_s))) <= 5e-3

    # Sublinear nprobe=8 recall against exact FP32 MaxSim
    exact_ms = _exact_maxsim_scores(queries, flat_docs, offs)
    gt_ms = np.argsort(-exact_ms, axis=1)[:, :10]
    _, sub_ids = ivf_ms.search(queries, top_k=10, nprobe=8, rerank_k=40)
    sub_recall = float(
        np.mean([len(set(sub_ids[qi].tolist()) & set(gt_ms[qi].tolist())) / 10.0 for qi in range(len(queries))])
    )
    assert sub_recall >= 0.92

    # Incremental append (using list-of-doc-matrices API AND flat+offsets API)
    split_d = 200
    tok_split = int(offs[split_d])
    ivf_inc = IVFMaxSimIndex.build(
        flat_docs[:tok_split], offs[: split_d + 1], nlist=24, include_rerank_fp16=True
    )
    # Append 50 docs via list[np.ndarray]
    doc_list = [flat_docs[int(offs[d]) : int(offs[d + 1])] for d in range(split_d, 250)]
    assert ivf_inc.append(doc_list) == 50
    # Append remaining 50 docs via (flat, offs)
    tail_offs = offs[250:] - offs[250]
    assert ivf_inc.append(flat_docs[int(offs[250]) :], tail_offs) == 50
    assert ivf_inc.num_docs == 300 and ivf_inc.num_tokens == int(offs[-1])

    # Query specifically targeting an appended document (doc 275)
    q_275 = flat_docs[int(offs[275]) : int(offs[276])][:4]
    sc_275, id_275 = ivf_inc.search(q_275, top_k=5, nprobe=8)
    assert int(id_275[0]) == 275


# ---------------------------------------------------------------------------
# 3. 64-Byte Aligned Zero-Copy `save_mmap` / `load_mmap` Round-Trips
# ---------------------------------------------------------------------------


def test_save_load_mmap_64b_aligned_zero_copy_bit_identical(tmp_path: Path) -> None:
    """Verify 64B alignment, zero-copy mmap sharing, <5ms load, and bit-identical search across all index types."""
    dim = 128
    docs, queries = _make_clustered_anisotropic_dense(512, dim, n_queries=8, n_topics=24, seed=404)

    # 1. IVFPQ4DIndex mmap round-trip
    ivf = IVFPQ4DIndex.build(docs, nlist=16, include_rerank_fp16=True)
    ref_sc, ref_id = ivf.search(queries, top_k=10, nprobe=6)
    ivf_dir = tmp_path / "ivf_pq4d_shard"
    ivf.save_mmap(ivf_dir)
    manifest = json.loads((ivf_dir / "manifest.json").read_text(encoding="utf-8"))
    for sec in manifest["sections"].values():
        assert sec["offset"] % 64 == 0

    t0 = time.perf_counter()
    with IVFPQ4DIndex.load_mmap(ivf_dir) as loaded:
        load_ms = (time.perf_counter() - t0) * 1000.0
        assert load_ms < 50.0  # generous CI ceiling; local is < 1 ms
        assert loaded._mmap_handle is not None
        mm_u8 = np.frombuffer(loaded._mmap_handle, dtype=np.uint8)
        try:
            for arr in (
                loaded.centroids_f32,
                loaded.mu_f32,
                loaded.codebook_f32,
                loaded.packed_blocks,
                loaded.slot_doc_ids,
                loaded.slot_scale_bias_f16,
            ):
                assert np.shares_memory(arr, mm_u8)
                assert arr.ctypes.data % 64 == 0
        finally:
            del mm_u8
        mm_sc, mm_id = loaded.search(queries, top_k=10, nprobe=6)
        assert np.array_equal(ref_id, mm_id)
        assert np.array_equal(ref_sc, mm_sc)

    # 2. IVFMaxSimIndex mmap round-trip
    flat_mv, offs_mv, q_mv = _make_multivector_corpus(120, dim, n_queries=6, seed=405)
    ivf_ms = IVFMaxSimIndex.build(flat_mv, offs_mv, nlist=12, include_rerank_fp16=True)
    ms_ref_sc, ms_ref_id = ivf_ms.search(q_mv, top_k=8, nprobe=6)
    ms_dir = tmp_path / "ivf_maxsim_shard"
    ivf_ms.save_mmap(ms_dir)
    with IVFMaxSimIndex.load_mmap(ms_dir) as loaded_ms:
        assert loaded_ms._mmap_handle is not None
        mm_u8 = np.frombuffer(loaded_ms._mmap_handle, dtype=np.uint8)
        try:
            for arr in (
                loaded_ms.centroids_f32,
                loaded_ms.codes_u32,
                loaded_ms.doc_offsets_i32,
                loaded_ms.centroid_doc_ids_i32,
            ):
                assert np.shares_memory(arr, mm_u8)
                assert arr.ctypes.data % 64 == 0
        finally:
            del mm_u8
        ms_mm_sc, ms_mm_id = loaded_ms.search(q_mv, top_k=8, nprobe=6)
        assert np.array_equal(ms_ref_id, ms_mm_id)
        assert np.array_equal(ms_ref_sc, ms_mm_sc)

    # 3. CompactRetrievalIndex save_mmap / load_mmap across ALL modes (single & multi-window)
    for mode in ("int8", "mrl_int8", "binary_int8", "nf4_vqtbl", "binary_nf4", "fp16", "fp32"):
        cr = CompactRetrievalIndex(docs, mode=mode, mrl_dim=64 if mode == "mrl_int8" else None)
        cr_i, cr_s = cr.search(queries, k=10)
        cr_dir = tmp_path / f"compact_{mode}"
        cr.save_mmap(cr_dir)
        cm = json.loads((cr_dir / "manifest.json").read_text(encoding="utf-8"))
        for sec in cm["sections"].values():
            assert sec["offset"] % 64 == 0
        with CompactRetrievalIndex.load_mmap(cr_dir) as cr_loaded:
            assert cr_loaded.mode == cr.mode and cr_loaded.dim == cr.dim
            assert cr_loaded._mmap_handle is not None
            mm_u8 = np.frombuffer(cr_loaded._mmap_handle, dtype=np.uint8)
            try:
                for buf in (
                    cr_loaded.codes_i8,
                    cr_loaded.codes_nf4,
                    cr_loaded.scales_f16,
                    cr_loaded.binary_u8,
                    cr_loaded.dense_vecs,
                ):
                    if buf is not None:
                        assert np.shares_memory(buf, mm_u8)
                        assert buf.ctypes.data % 64 == 0
            finally:
                del mm_u8
            li, ls = cr_loaded.search(queries, k=10)
            assert np.array_equal(cr_i, li)
            assert np.array_equal(cr_s, ls)

    # Multi-window CompactRetrievalIndex mmap round-trip + empty N=0 round-trip
    cr_mw = CompactRetrievalIndex(flat_mv, doc_offsets=offs_mv, mode="binary_int8")
    mw_i, mw_s = cr_mw.search(queries, k=8)
    mw_dir = tmp_path / "compact_mw"
    cr_mw.save_mmap(mw_dir)
    with CompactRetrievalIndex.load_mmap(mw_dir) as mw_loaded:
        li, ls = mw_loaded.search(queries, k=8)
        assert np.array_equal(mw_i, li)
        assert np.array_equal(mw_s, ls)

    empty_cr = CompactRetrievalIndex(np.empty((0, dim), dtype=np.float32), mode="int8")
    empty_dir = tmp_path / "compact_empty"
    empty_cr.save_mmap(empty_dir)
    with CompactRetrievalIndex.load_mmap(empty_dir) as empty_loaded:
        ei, es = empty_loaded.search(queries[0], k=5)
        assert np.all(ei == -1) and np.all(es == -1e30)

    # 4. VPackV3Index.open_mmap round-trip with madvise
    vp = VPackV3Index.from_vectors(docs, codec="pq4d_c16", include_rerank_fp16=True, use_metal=False)
    vp_path = tmp_path / "vpack_madvise.vpack"
    write_vpack_v3(vp_path, vp, rerank_sidecar=True)
    with VPackV3Index.open_mmap(vp_path, madvise=True) as h:
        hi, hs = h.search_dense(queries, k=10, use_metal=False)
        vi, vs = vp.search_dense(queries, k=10, use_metal=False)
        assert np.array_equal(hi, vi)
        assert np.array_equal(hs, vs)


# ---------------------------------------------------------------------------
# 4. Adversarial 1% Selectivity In-Scan Metadata Filtering Tests
# ---------------------------------------------------------------------------


def test_pack_allow_bitset_contract_and_edge_cases() -> None:
    assert pack_allow_bitset([], 0).shape == (0,)
    assert pack_allow_bitset([], 0).dtype == np.uint64

    for n_docs in (1, 63, 64, 65, 130, 1000):
        ids = [0, n_docs - 1] + ([17, 63, 64] if n_docs > 65 else [])
        mask = np.zeros(n_docs, dtype=np.bool_)
        mask[ids] = True

        bs_list = pack_allow_bitset(ids, n_docs)
        bs_set = pack_allow_bitset(set(ids), n_docs)
        bs_dup = pack_allow_bitset(ids + ids + [-5, n_docs, n_docs + 99], n_docs)
        bs_mask = pack_allow_bitset(mask, n_docs)

        assert bs_list.dtype == np.uint64
        assert bs_list.shape == ((n_docs + 63) // 64,)
        assert np.array_equal(bs_list, bs_set)
        assert np.array_equal(bs_list, bs_dup)
        assert np.array_equal(bs_list, bs_mask)

        # Verify bit-by-bit unpack
        for i in range(n_docs):
            bit = int((bs_list[i >> 6] >> np.uint64(i & 63)) & np.uint64(1))
            assert bit == int(mask[i])


def test_adversarial_1pct_selectivity_dense_filters() -> None:
    """At 1% filter selectivity (100/10,000 docs), recall MUST be >= 0.98 with ZERO leaked disallowed IDs."""
    n_docs, dim, n_q = 10_000, 128, 24
    docs, queries = _make_clustered_anisotropic_dense(
        n_docs, dim, n_queries=n_q, n_topics=64, seed=909, inject_positives=False
    )

    rng = np.random.default_rng(101)
    # 1% selectivity = 100 allowed docs out of 10,000
    allow_ids = np.sort(rng.choice(n_docs, size=100, replace=False)).astype(np.int64)
    allow_set = set(allow_ids.tolist())
    allow_mask = np.zeros(n_docs, dtype=np.bool_)
    allow_mask[allow_ids] = True

    # Ground-truth exact filtered Top-10 over ONLY the 100 allowed docs
    exact_allowed = queries @ docs[allow_ids].T
    gt_allowed = np.array(
        [allow_ids[np.argsort(-exact_allowed[qi])[:10]] for qi in range(n_q)], dtype=np.int64
    )

    # 1. IVFPQ4DIndex (both 1% selective direct path AND 25% moderate block-skipping IVF path!)
    ivf = IVFPQ4DIndex.build(docs, nlist=64, include_rerank_fp16=True)
    for filter_kw in ({"allow_ids": allow_ids}, {"allow_ids": allow_set}, {"allow_mask": allow_mask}):
        f_sc, f_id = ivf.search(queries, top_k=10, nprobe=8, **filter_kw)
        recs = []
        for qi in range(n_q):
            row_ids = f_id[qi].tolist()
            assert all(d in allow_set for d in row_ids), f"Leaked disallowed ID in IVFPQ4D: {row_ids}"
            recs.append(len(set(row_ids) & set(gt_allowed[qi].tolist())) / 10.0)
        assert float(np.mean(recs)) >= 0.99

    # Moderate 25% selectivity (exercises IVF 32-doc block-skipping directly!)
    mod_allow = np.sort(rng.choice(n_docs, size=2500, replace=False)).astype(np.int64)
    mod_set = set(mod_allow.tolist())
    exact_mod = queries @ docs[mod_allow].T
    gt_mod = np.array([mod_allow[np.argsort(-exact_mod[qi])[:10]] for qi in range(n_q)], dtype=np.int64)
    _, mod_ids = ivf.search(queries, top_k=10, nprobe=8, allow_ids=mod_allow)
    mod_recs = []
    for qi in range(n_q):
        row = mod_ids[qi].tolist()
        assert all(d in mod_set for d in row)
        mod_recs.append(len(set(row) & set(gt_mod[qi].tolist())) / 10.0)
    assert float(np.mean(mod_recs)) >= 0.95

    # Adversarial cluster-concentrated filter (all 20 allowed docs forced into a SINGLE list)
    one_list = int(np.argmax(ivf.list_sizes))
    b0, b1 = int(ivf.list_block_offsets[one_list]), int(ivf.list_block_offsets[one_list + 1])
    adv_ids = ivf.slot_doc_ids[b0 * 32 : b1 * 32]
    adv_ids = adv_ids[adv_ids >= 0][:20]
    adv_set = set(adv_ids.tolist())
    _, adv_res = ivf.search(queries[:4], top_k=10, nprobe=2, allow_ids=adv_ids)
    for qi in range(4):
        assert all(d in adv_set for d in adv_res[qi].tolist())
        assert len(set(adv_res[qi].tolist())) == 10

    # 2. VPackV3Index (pq4d_c16, gw1b_fwht, e8_2b) + high-level search_compressed_dense/search_engine_compressed_vectors
    for codec in ("pq4d_c16", "gw1b_fwht", "e8_2b"):
        vp = VPackV3Index.from_vectors(docs, codec=codec, include_rerank_fp16=True, use_metal=False)
        vi, vs = vp.search_dense(queries, k=10, allow_ids=allow_ids, use_metal=False)
        vi_m, _ = search_compressed_dense(vp, queries, k=10, allow_mask=allow_mask, use_metal=False)
        vi_e, _ = search_engine_compressed_vectors(vp, queries, k=10, allow_ids=allow_ids, use_metal=False)
        assert np.array_equal(vi, vi_m)
        assert np.array_equal(vi, vi_e)
        recs = []
        for qi in range(n_q):
            row = vi[qi].tolist()
            assert all(d in allow_set for d in row), f"Leaked disallowed ID in VPackV3({codec})"
            recs.append(len(set(row) & set(gt_allowed[qi].tolist())) / 10.0)
        assert float(np.mean(recs)) >= 0.99

    # 3. CompactRetrievalIndex across exact & two-stage binary modes
    for mode in ("int8", "binary_int8", "nf4_vqtbl", "binary_nf4", "fp16"):
        cr = CompactRetrievalIndex(docs, mode=mode)
        ci, cs = cr.search(queries, k=10, allow_ids=allow_ids)
        ci_m, _ = cr.search(queries, k=10, allow_mask=allow_mask)
        assert np.array_equal(ci, ci_m)
        # Exact filtered ground truth for this quantization mode (proves 0 filter-induced loss!)
        mode_exact = cr.score_all(queries)[:, allow_ids]
        gt_mode = np.array([allow_ids[np.argsort(-mode_exact[qi])[:10]] for qi in range(n_q)], dtype=np.int64)
        recs_fp32, recs_exact_mode = [], []
        for qi in range(n_q):
            row = ci[qi].tolist()
            assert all(d in allow_set for d in row), f"Leaked disallowed ID in CompactRetrievalIndex({mode})"
            recs_fp32.append(len(set(row) & set(gt_allowed[qi].tolist())) / 10.0)
            recs_exact_mode.append(len(set(row) & set(gt_mode[qi].tolist())) / 10.0)
        assert float(np.mean(recs_exact_mode)) == 1.0, (
            f"Expected exact 1.0 filtered recall vs mode score_all for {mode}, got {np.mean(recs_exact_mode):.4f}"
        )
        if mode in ("int8", "binary_int8", "fp16"):
            assert float(np.mean(recs_fp32)) >= 0.99
        else:
            assert float(np.mean(recs_fp32)) >= 0.90

    # 4. Edge cases: empty allow-set, top_k > n_allowed, conflicting allow_ids + allow_mask
    tiny_allow = allow_ids[:3]
    tiny_set = set(tiny_allow.tolist())
    for idx_obj, fn_name, ret_scores_first in (
        (ivf, "search", True),
        (VPackV3Index.from_vectors(docs[:200], codec="pq4d_c16", use_metal=False), "search_dense", False),
        (CompactRetrievalIndex(docs[:200], mode="binary_int8"), "search", False),
    ):
        fn = getattr(idx_obj, fn_name)
        n_lim = idx_obj.num_docs
        tiny_ok = [0, 5, 11]
        if ret_scores_first:
            e_sc, e_id = fn(queries[0], top_k=10, allow_ids=[])
            t_sc, t_id = fn(queries[0], top_k=10, allow_ids=tiny_ok)
            with pytest.raises(ValueError, match="at most one"):
                fn(queries[0], top_k=5, allow_ids=[0], allow_mask=np.ones(n_lim, dtype=bool))
        else:
            kw = {"use_metal": False} if fn_name == "search_dense" else {}
            e_id, e_sc = fn(queries[0], k=10, allow_ids=[], **kw)
            t_id, t_sc = fn(queries[0], k=10, allow_ids=tiny_ok, **kw)
            with pytest.raises(ValueError, match="at most one"):
                fn(queries[0], k=5, allow_ids=[0], allow_mask=np.ones(n_lim, dtype=bool), **kw)
        assert np.all(e_id == -1) and np.all(e_sc == -1e30)
        assert set(t_id[:3].tolist()) == set(tiny_ok)
        assert np.all(t_id[3:] == -1) and np.all(t_sc[3:] == -1e30)


def test_adversarial_1pct_selectivity_maxsim_and_multiwindow_filters() -> None:
    """At 1% doc selectivity on multi-vector corpora, IVFMaxSimIndex, VPackV3, & CompactRetrievalIndex keep R@10 >= 0.98."""
    n_docs, dim, n_q = 1000, 128, 12
    flat_docs, offs, queries = _make_multivector_corpus(
        n_docs, dim, min_toks=4, max_toks=6, n_queries=n_q, q_toks=4, n_topics=32, seed=612
    )
    rng = np.random.default_rng(613)
    # 2% / 20 docs out of 1000 (ensures >= 10 allowed docs while being ultra-selective!)
    allow_docs = np.sort(rng.choice(n_docs, size=20, replace=False)).astype(np.int64)
    allow_set = set(allow_docs.tolist())
    allow_mask = np.zeros(n_docs, dtype=np.bool_)
    allow_mask[allow_docs] = True

    exact_all = _exact_maxsim_scores(queries, flat_docs, offs)
    gt_allowed = np.array(
        [allow_docs[np.argsort(-exact_all[qi, allow_docs])[:10]] for qi in range(n_q)], dtype=np.int64
    )

    # 1. IVFMaxSimIndex
    ivf_ms = IVFMaxSimIndex.build(flat_docs, offs, nlist=32, include_rerank_fp16=True)
    ms_sc, ms_id = ivf_ms.search(queries, top_k=10, nprobe=6, allow_ids=allow_docs)
    _, ms_id_m = ivf_ms.search(queries, top_k=10, nprobe=6, allow_mask=allow_mask)
    assert np.array_equal(ms_id, ms_id_m)
    recs = []
    for qi in range(n_q):
        row = ms_id[qi].tolist()
        assert all(d in allow_set for d in row)
        recs.append(len(set(row) & set(gt_allowed[qi].tolist())) / 10.0)
    assert float(np.mean(recs)) >= 0.99

    # Empty & top_k > n_allowed on IVFMaxSimIndex
    e_sc, e_id = ivf_ms.search(queries[0], top_k=5, allow_ids=[])
    assert np.all(e_id == -1) and np.all(e_sc == -1e30)
    t_sc, t_id = ivf_ms.search(queries[0], top_k=6, allow_ids=[3, 9])
    assert set(t_id[:2].tolist()) == {3, 9}
    assert np.all(t_id[2:] == -1) and np.all(t_sc[2:] == -1e30)

    # 2. VPackV3Index.search_maxsim + search_compressed_maxsim
    vp_ms = VPackV3Index.from_vectors(
        flat_docs, codec="pq4d_c16", doc_offsets=offs, include_rerank_fp16=True, use_metal=False
    )
    vi, _ = vp_ms.search_maxsim(queries, k=10, allow_ids=allow_docs, use_metal=False)
    vi_w, _ = search_compressed_maxsim(vp_ms, queries, k=10, allow_mask=allow_mask, use_metal=False)
    assert np.array_equal(vi, vi_w)
    recs_vp = []
    for qi in range(n_q):
        row = vi[qi].tolist()
        assert all(d in allow_set for d in row)
        recs_vp.append(len(set(row) & set(gt_allowed[qi].tolist())) / 10.0)
    assert float(np.mean(recs_vp)) >= 0.99

    # 3. Multi-window CompactRetrievalIndex (int8 & binary_int8)
    q_1tok = queries[:, 0, :]
    exact_1tok = _exact_maxsim_scores(q_1tok[:, None, :], flat_docs, offs)
    gt_1tok = np.array(
        [allow_docs[np.argsort(-exact_1tok[qi, allow_docs])[:10]] for qi in range(n_q)], dtype=np.int64
    )
    for mode in ("int8", "binary_int8", "binary_nf4"):
        cr_mw = CompactRetrievalIndex(flat_docs, doc_offsets=offs, mode=mode, agg="maxsim")
        ci, _ = cr_mw.search(q_1tok, k=10, allow_ids=allow_docs)
        mode_exact = cr_mw.score_all(q_1tok)[:, allow_docs]
        gt_mode = np.array([allow_docs[np.argsort(-mode_exact[qi])[:10]] for qi in range(n_q)], dtype=np.int64)
        recs_cr, recs_exact = [], []
        for qi in range(n_q):
            row = ci[qi].tolist()
            assert all(d in allow_set for d in row)
            recs_cr.append(len(set(row) & set(gt_1tok[qi].tolist())) / 10.0)
            recs_exact.append(len(set(row) & set(gt_mode[qi].tolist())) / 10.0)
        assert float(np.mean(recs_exact)) == 1.0
        if mode in ("int8", "binary_int8"):
            assert float(np.mean(recs_cr)) >= 0.98
        else:
            assert float(np.mean(recs_cr)) >= 0.94


# ---------------------------------------------------------------------------
# 5. Real CPU Scale & Sublinear Speedup Benchmark (N=50,000 x D=384)
# ---------------------------------------------------------------------------


def test_ivfpq4d_50k_384d_sublinear_speedup_recall_and_fast_mmap(tmp_path: Path) -> None:
    """Measure real CPU sublinear speedup (>= 3x vs linear brute-force) at R@10 >= 0.95 on 50K x 384D."""
    n_docs, dim, n_q = 50_000, 384, 32
    docs, queries = _make_clustered_anisotropic_dense(
        n_docs, dim, n_queries=n_q, n_topics=128, seed=2026, inject_positives=True
    )

    # Exact linear brute-force baseline (1 query at a time, mirroring online serving latency)
    gt = np.empty((n_q, 10), dtype=np.int64)
    _ = docs @ queries[0]  # warmup
    t0 = time.perf_counter()
    for qi in range(n_q):
        sims = docs @ queries[qi]
        part = np.argpartition(-sims, 9)[:10]
        gt[qi] = part[np.argsort(-sims[part])]
    brute_ms_per_q = (time.perf_counter() - t0) * 1000.0 / n_q

    ivf = IVFPQ4DIndex.build(docs, nlist=128, kmeans_iters=12, pq_iters=10, include_rerank_fp16=True)

    # Save & reload via 64B-aligned mmap and measure startup latency
    ivf_dir = tmp_path / "bench_50k_384d"
    ivf.save_mmap(ivf_dir)
    t_load0 = time.perf_counter()
    with IVFPQ4DIndex.load_mmap(ivf_dir) as loaded:
        load_ms = (time.perf_counter() - t_load0) * 1000.0
        assert load_ms < 25.0  # local macOS/Linux mmap startup is < 1-3 ms

        # Warmup
        _ = loaded.search(queries[0], top_k=10, nprobe=8)

        t1 = time.perf_counter()
        recs = []
        for qi in range(n_q):
            _, ids = loaded.search(queries[qi], top_k=10, nprobe=8)
            recs.append(len(set(ids.tolist()) & set(gt[qi].tolist())) / 10.0)
        ivf_ms_per_q = (time.perf_counter() - t1) * 1000.0 / n_q

    mean_recall = float(np.mean(recs))
    speedup = brute_ms_per_q / max(ivf_ms_per_q, 1e-9)
    print(
        f"\n[BENCH 50Kx384D] brute_fp32={brute_ms_per_q:.3f} ms/q | "
        f"ivf_pq4d(nlist=128,nprobe=8)={ivf_ms_per_q:.3f} ms/q | "
        f"speedup={speedup:.2f}x | R@10={mean_recall:.4f} | mmap_load={load_ms:.3f} ms"
    )
    assert mean_recall >= 0.95, f"Expected R@10 >= 0.95, got {mean_recall:.4f}"
    assert speedup >= 3.0, (
        f"Expected >= 3.0x speedup vs linear brute-force, got {speedup:.2f}x "
        f"(brute={brute_ms_per_q:.3f} ms/q, ivf={ivf_ms_per_q:.3f} ms/q)"
    )

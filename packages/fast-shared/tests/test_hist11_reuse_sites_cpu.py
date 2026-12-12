"""Pure-CPU contract, Dead-End Row 58 bypass, and parity tests for `Hist11Exact` reuse (`fs-bua3`).

Covers the three `fast-shared` call sites:
  1. `vpack_compressed._select_topk_indices_2d_metal` & `CompressedVPackIndex.search_dense`
  2. `grammar.gather_topk_stats_mlx` + `try_sample_topk_row`
  3. `chunked_head.chunked_dynamic_kl_loss`
"""

from __future__ import annotations

import math
import subprocess
import sys
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_shared import chunked_head as ch
from fast_shared import grammar as gr
from fast_shared import topk_metal as tm
from fast_shared import vpack_compressed as vc


@pytest.fixture(autouse=True)
def _force_cpu_device() -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(20261210)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


def _float_to_ord32_np(x: np.ndarray) -> np.ndarray:
    raw = x.astype(np.float32, copy=False).view(np.uint32).copy()
    is_nan = np.isnan(x)
    raw[raw == 0x80000000] = 0
    ord32 = np.where((raw & 0x80000000) != 0, ~raw, raw | 0x80000000)
    ord32[is_nan] = 0xFFFFFFFF
    return ord32


def _assert_bit_exact_topk_set(scores_np: np.ndarray, idx_np: np.ndarray, k: int) -> None:
    assert idx_np.shape == (scores_np.shape[0], k)
    for i in range(scores_np.shape[0]):
        row_idx = idx_np[i]
        assert len(set(row_idx.tolist())) == k
        assert int(np.min(row_idx)) >= 0 and int(np.max(row_idx)) < scores_np.shape[1]
        ord32 = _float_to_ord32_np(scores_np[i])
        kth = int(np.partition(ord32, -k)[-k])
        strict_must = set(np.flatnonzero(ord32 > kth).tolist())
        got_set = set(row_idx.tolist())
        assert strict_must.issubset(got_set)
        assert int(np.min(ord32[row_idx])) >= kth


def test_vpack_compressed_keeps_zero_top_level_mlx_import_cpu() -> None:
    """`vpack_compressed` must keep `mlx` and `topk_metal` strictly lazy-imported."""
    code = (
        "import sys; import fast_shared.vpack_compressed; "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules; "
        "assert 'fast_shared.topk_metal' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Unexpected top-level import: {proc.stderr}"


def test_vpack_select_topk_row58_bypass_and_gate_routing_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the qualified vpack shapes can opt in below 16 rows."""
    monkeypatch.delenv("FAST_SILICON_CPU_ONLY", raising=False)
    monkeypatch.setattr(tm, "_is_gpu_metal", lambda: True)

    calls: list[tuple[tuple[int, ...], int]] = []
    orig_fn = tm.hist11_fp16bin_topk_f32_metal

    def _spy(
        scores: mx.array, complete: mx.array | None = None, *, k: int = 512,
        force_metal: bool = False, stable_ties: bool = False,
    ) -> mx.array:
        assert stable_ties
        assert force_metal == (scores.shape[0] < 16)
        calls.append((tuple(int(d) for d in scores.shape), int(k)))
        # Execute exact CPU fallback since default device is mx.cpu in this unit test.
        return tm._argpartition_topk_fallback(
            scores,
            mx.full(scores.shape[:-1], int(scores.shape[-1]), dtype=mx.int32) if complete is None else complete,
            int(k),
        )

    monkeypatch.setattr(tm, "hist11_fp16bin_topk_f32_metal", _spy)
    assert orig_fn is not None

    # Dead-End Row 58: B==1, B==8, B==15 MUST strictly bypass Hist11Exact even at N=8192
    for b_rows in (1, 8, 15):
        sc = mx.random.normal((b_rows, 8192)).astype(mx.float32)  # guard: allow-fp32
        got = vc._select_topk_indices_2d_metal(mx, sc, 32, out_dtype=mx.int32)
        mx.eval(got)
        assert got.shape == (b_rows, 32)
        assert got.dtype == mx.int32
    assert calls == []

    # Below N threshold at B=16 (N=8191) and below T/N threshold at B=63/64 (N=2047) bypass
    for b_rows, n_cols in ((16, 8191), (63, 2048), (64, 2047)):
        sc = mx.random.normal((b_rows, n_cols)).astype(mx.float32)  # guard: allow-fp32
        got = vc._select_topk_indices_2d_metal(mx, sc, 16, out_dtype=mx.uint32)
        mx.eval(got)
        assert got.shape == (b_rows, 16)
        assert got.dtype == mx.uint32
    assert calls == []

    # Qualifying batched shapes MUST route through Hist11Exact
    for b_rows, n_cols, k_eff, dt in ((16, 8192, 64, mx.uint32), (64, 2048, 32, mx.int32)):
        sc = mx.random.normal((b_rows, n_cols)).astype(mx.float32)  # guard: allow-fp32
        got = vc._select_topk_indices_2d_metal(mx, sc, k_eff, out_dtype=dt)
        mx.eval(got)
        assert got.shape == (b_rows, k_eff)
        assert got.dtype == dt
    assert calls == [((16, 8192), 64), ((64, 2048), 32)]

    calls.clear()
    for b, n, k, eligible in (
        (1, 100000, 128, True), (7, 100000, 128, True), (8, 65535, 128, True),
        (8, 65536, 128, True), (15, 131072, 128, True), (15, 131073, 128, True),
        (8, 100000, 64, True), (8, 100000, 128, False),
    ):
        vc._select_topk_indices_2d_metal(
            mx, mx.zeros((b, n)), k, out_dtype=mx.uint32, grouped9_pq4d_1024=eligible
        )
    assert calls == [((8, 65536), 128), ((15, 131072), 128)]

    # FAST_SILICON_CPU_ONLY=1 MUST strictly bypass Hist11Exact even on qualifying shapes
    calls.clear()
    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    sc = mx.random.normal((16, 8192)).astype(mx.float32)  # guard: allow-fp32
    got = vc._select_topk_indices_2d_metal(mx, sc, 32, out_dtype=mx.int32)
    mx.eval(got)
    assert got.shape == (16, 32)
    assert calls == []


def test_vpack_select_topk_adversarial_nan_inf_tie_parity_cpu() -> None:
    """Verify `_select_topk_indices_2d_metal` matches `Hist11Exact` semantics on NaN/+-inf/ties/-0.0."""
    rng = np.random.default_rng(123)
    n_cols = 256
    k = 16
    sc_np = rng.standard_normal((6, n_cols)).astype(np.float32)
    sc_np[0, :] = 0.5  # all equal
    sc_np[1, :] = 0.0
    sc_np[1, ::2] = -0.0
    sc_np[2, 5] = np.nan
    sc_np[2, 17] = np.inf
    sc_np[2, 33] = -np.inf
    sc_np[3, :20] = -np.inf
    sc_np[4, :40] = 3.25  # boundary tie group > k

    sc_mx = mx.array(sc_np, dtype=mx.float32)  # guard: allow-fp32
    got = vc._select_topk_indices_2d_metal(mx, sc_mx, k, out_dtype=mx.int32)
    mx.eval(got)
    _assert_bit_exact_topk_set(sc_np, np.asarray(got, dtype=np.int32), k)
    # Row 2 must include both NaN (5) and +inf (17)
    assert {5, 17}.issubset(set(np.asarray(got[2], dtype=np.int32).tolist()))

    # Boundary k <= 0 and k >= N edge cases
    empty = vc._select_topk_indices_2d_metal(mx, sc_mx, 0, out_dtype=mx.int32)
    full = vc._select_topk_indices_2d_metal(mx, sc_mx, n_cols, out_dtype=mx.uint32)
    mx.eval(empty, full)
    assert empty.shape == (6, 0) and empty.dtype == mx.int32
    assert full.shape == (6, n_cols) and full.dtype == mx.uint32


def test_grammar_gather_topk_row58_bypass_and_parity_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `grammar.gather_topk_stats_mlx` enforces Row-58 B==1..15 bypass & exact sampling parity."""
    monkeypatch.delenv("FAST_SILICON_CPU_ONLY", raising=False)
    monkeypatch.setattr(tm, "_is_gpu_metal", lambda: True)

    calls: list[tuple[tuple[int, ...], int]] = []

    def _spy(scores: mx.array, complete: mx.array | None = None, *, k: int = 512, force_metal: bool = False) -> mx.array:
        calls.append((tuple(int(d) for d in scores.shape), int(k)))
        return tm._argpartition_topk_fallback(
            scores,
            mx.full(scores.shape[:-1], int(scores.shape[-1]), dtype=mx.int32) if complete is None else complete,
            int(k),
        )

    monkeypatch.setattr(tm, "hist11_fp16bin_topk_f32_metal", _spy)

    # B==1 and B==8 and B==15 at V=8192 MUST strictly bypass Hist11Exact (Row 58)
    for b_rows in (1, 8, 15):
        lg = mx.random.normal((b_rows, 8192)).astype(mx.float32)  # guard: allow-fp32
        res = gr.gather_topk_stats_mlx(lg, temperature=0.7, top_k=128)
        assert res is not None
        assert res[0].shape == (b_rows, 128)
    assert calls == []

    # B==16 at V=8192 MUST route through Hist11Exact and match exact top-K + sampling parity
    rng = np.random.default_rng(77)
    lg_np = rng.normal(loc=-8.0, scale=0.5, size=(16, 8192)).astype(np.float32)
    for r in range(16):
        lg_np[r, 10 + r] = 6.0
        lg_np[r, 200 + r] = 5.5
        lg_np[r, 500 + r] = 5.5  # deliberate tie
    # Row 15 has NaN -> must propagate into top_vals and lse so try_sample_topk_row returns None
    lg_np[15, 777] = np.nan

    res_h11 = gr.gather_topk_stats_mlx(mx.array(lg_np, dtype=mx.float32), temperature=0.6, top_k=128)  # guard: allow-fp32
    assert res_h11 is not None
    assert calls == [((16, 8192), 128)]

    ti_h, tv_h, lse_h = res_h11
    _assert_bit_exact_topk_set(lg_np, ti_h.astype(np.int32), 128)
    assert bool(np.isnan(tv_h[15]).any())
    assert not np.isfinite(float(lse_h[15]))

    nto = np.arange(8192, dtype=np.int64)
    assert (
        gr.try_sample_topk_row(ti_h[15], tv_h[15], float(lse_h[15]), nto, temperature=0.6, top_p=0.95)
        is None
    )

    # Compare against forced FAST_SILICON_CPU_ONLY=1 fallback across seeds
    calls.clear()
    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    res_ref = gr.gather_topk_stats_mlx(mx.array(lg_np, dtype=mx.float32), temperature=0.6, top_k=128)  # guard: allow-fp32
    assert res_ref is not None
    assert calls == []
    ti_r, tv_r, lse_r = res_ref
    for r in range(15):
        for seed in range(5):
            got_tok = gr.try_sample_topk_row(
                ti_h[r], tv_h[r], float(lse_h[r]), nto, temperature=0.6, top_p=0.95, rng=np.random.default_rng(seed)
            )
            ref_tok = gr.try_sample_topk_row(
                ti_r[r], tv_r[r], float(lse_r[r]), nto, temperature=0.6, top_p=0.95, rng=np.random.default_rng(seed)
            )
            assert got_tok == ref_tok and got_tok is not None


def test_chunked_dynamic_kl_row58_bypass_and_grad_parity_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `chunked_head.chunked_dynamic_kl_loss` bypasses T==1/small chunks & matches grad parity."""
    monkeypatch.delenv("FAST_SILICON_CPU_ONLY", raising=False)
    monkeypatch.setattr(tm, "_is_gpu_metal", lambda: True)

    calls: list[tuple[tuple[int, ...], int]] = []

    def _spy(scores: mx.array, complete: mx.array | None = None, *, k: int = 512, force_metal: bool = False) -> mx.array:
        calls.append((tuple(int(d) for d in scores.shape), int(k)))
        return tm._argpartition_topk_fallback(
            scores,
            mx.full(scores.shape[:-1], int(scores.shape[-1]), dtype=mx.int32) if complete is None else complete,
            int(k),
        )

    monkeypatch.setattr(ch, "hist11_fp16bin_topk_f32_metal", _spy)

    d_model = 16
    v_dim = 2048
    k_t = 8
    k_cand = 16
    head = nn.Linear(d_model, v_dim, bias=False)
    head.weight = (mx.random.normal((v_dim, d_model)) * (1.0 / math.sqrt(d_model))).astype(mx.float32)  # guard: allow-fp32
    mx.eval(head.weight)

    def _make_inputs(n_tok: int) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        h = mx.random.normal((n_tok, d_model)).astype(mx.float32)  # guard: allow-fp32
        h_t = mx.random.normal((n_tok, d_model)).astype(mx.float32)  # guard: allow-fp32
        zt = head(h_t)
        t_lse = mx.logsumexp(zt, axis=-1)
        t_ids = mx.argpartition(zt, kth=-k_t, axis=-1)[:, -k_t:].astype(mx.int32)
        t_probs = mx.exp(mx.take_along_axis(zt, t_ids, axis=-1) - t_lse[:, None])
        mx.eval(h, h_t, t_lse, t_ids, t_probs)
        return h, h_t, t_lse, t_ids, t_probs

    # T==1 (Dead-End Row 58) and T==8 MUST strictly bypass Hist11Exact
    for n_tok in (1, 8):
        h1, ht1, lse1, tids1, tp1 = _make_inputs(n_tok)
        loss1, dh1 = mx.value_and_grad(
            lambda hx: ch.chunked_dynamic_kl_loss(
                head, hx, ht1, lse1, tids1, tp1, k_cand=k_cand, chunk_size=64
            )
        )(h1)
        mx.eval(loss1, dh1)
        assert np.isfinite(float(loss1.item()))
    assert calls == []

    # Mixed chunks: T=65 with chunk_size=64 -> chunk 0 (c=64, V=2048) hits Hist11Exact, tail chunk (c=1) bypasses!
    h65, ht65, lse65, tids65, tp65 = _make_inputs(65)
    loss_h11, dh_h11 = mx.value_and_grad(
        lambda hx: ch.chunked_dynamic_kl_loss(
            head, hx, ht65, lse65, tids65, tp65, k_cand=k_cand, chunk_size=64, softcap=30.0
        )
    )(h65)
    mx.eval(loss_h11, dh_h11)
    assert calls == [((64, v_dim), k_cand)]

    # FAST_SILICON_CPU_ONLY=1 bypasses and produces identical loss & gradient
    calls.clear()
    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    loss_ref, dh_ref = mx.value_and_grad(
        lambda hx: ch.chunked_dynamic_kl_loss(
            head, hx, ht65, lse65, tids65, tp65, k_cand=k_cand, chunk_size=64, softcap=30.0
        )
    )(h65)
    mx.eval(loss_ref, dh_ref)
    assert calls == []
    assert abs(float(loss_h11.item()) - float(loss_ref.item())) < 1e-6
    assert float(mx.max(mx.abs(dh_h11 - dh_ref)).item()) < 1e-6

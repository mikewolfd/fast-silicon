"""Pure-CPU / MLX-CPU unit tests for `fs-6n66` Part A: `UmaCandidateHeadView` & `score_candidate_rows_1d`."""

from __future__ import annotations

from pathlib import Path
import types

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_shared.cold_head import (
    ColdLMHead,
    HeadRows,
    UMA_CANDIDATE_MAX_K,
    UmaCandidateHeadView,
    _round_f32_to_bf16_f32,
    score_candidate_rows_1d,
)
from fast_shared.mpp_linear import MppPackState, MppQuantizedLinear


def _with_cpu_device(fn):
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        return fn()
    finally:
        mx.set_default_device(prev)


def _fp32_deq_ref_logits(
    w_q: mx.array,
    scales: mx.array,
    biases: mx.array | None,
    x_1d: mx.array,
    *,
    group_size: int,
    bits: int,
) -> np.ndarray:
    """Exact FP32 dequantized reference matching GPU `qmv_fast` / `_q6_g64_argmax_rows_kernel` accumulation."""
    s_f32 = scales.astype(mx.float32)  # guard: allow-fp32
    b_f32 = biases.astype(mx.float32) if biases is not None else mx.zeros_like(s_f32)  # guard: allow-fp32
    w_f32 = mx.dequantize(
        w_q,
        s_f32,
        b_f32,
        group_size=group_size,
        bits=bits,
        mode="affine",
        dtype=mx.float32,  # guard: allow-fp32
    )
    out = w_f32 @ x_1d.reshape(-1).astype(mx.float32)  # guard: allow-fp32
    mx.eval(out)
    return np.asarray(out, dtype=np.float32)


@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("group_size", [32, 64, 128])
@pytest.mark.parametrize("scale_dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_uma_candidate_head_headrows_affine_4_6_8bit_parity_and_zero_copy_cpu(
    bits: int, group_size: int, scale_dtype: mx.Dtype
) -> None:
    """Verify 4/6/8-bit affine `HeadRows` exact FP32 + BF16 parity, zero-copy view, and `pad_for_qmv(8)` bounds."""

    def _run() -> None:
        mx.random.seed(1000 + bits * 17 + group_size)
        active_v = 133  # Intentionally NOT a multiple of 8 to exercise pad_for_qmv(8)
        in_dim = 256
        w_dense = (mx.random.normal((active_v, in_dim)) * 0.25).astype(scale_dtype)
        wq, sc, bi = mx.quantize(w_dense, group_size=group_size, bits=bits, mode="affine")
        mx.eval(wq, sc, bi)

        head = HeadRows(
            wq,
            sc,
            bi,
            spec={"group_size": group_size, "bits": bits, "mode": "affine"},
        ).pad_for_qmv(8)
        mx.eval(head.weight, head.scales, head.biases)
        assert head.size == active_v
        assert head.weight.shape[0] == 136  # padded to multiple of 8

        view = UmaCandidateHeadView(head)
        assert view.supported
        assert view.is_quant
        assert view.bits == bits
        assert view.group_size == group_size
        assert view.vocab_size == active_v
        assert view.in_dim == in_dim
        assert view.w_view is not None
        assert np.shares_memory(
            view.w_view,
            np.frombuffer(memoryview(head.weight), dtype=np.uint32).reshape(head.weight.shape),
        )

        x = (mx.random.normal((in_dim,)) * 0.5).astype(mx.bfloat16)
        mx.eval(x)
        ref_f32 = _fp32_deq_ref_logits(
            head.weight[:active_v],
            head.scales[:active_v],
            head.biases[:active_v],
            x,
            group_size=group_size,
            bits=bits,
        )
        ref_bf16 = _round_f32_to_bf16_f32(ref_f32)

        # Test K in {1, 2, 8, 32, 64} with duplicates, reversed order, and padded/OOB IDs
        for k_sz in (1, 2, 8, 32, 64):
            ids = np.linspace(0, active_v - 1, k_sz, dtype=np.int64)[::-1].copy()
            if k_sz >= 8:
                ids[2] = ids[0]  # duplicate
            got_f32 = view.score_1d(x, ids, round_to_bf16=False)
            got_bf16 = view.score_1d(x, ids, round_to_bf16=True)
            assert got_f32 is not None and got_bf16 is not None
            assert float(np.max(np.abs(got_f32 - ref_f32[ids]))) <= 1e-4
            assert float(np.max(np.abs(got_bf16 - ref_bf16[ids]))) <= 1e-4
            assert int(np.argmax(got_f32)) == int(np.argmax(ref_f32[ids]))
            assert int(np.argmax(got_bf16)) == int(np.argmax(ref_bf16[ids]))

        # Padded rows [133, 134, 135] and negative/huge OOB IDs MUST score -inf!
        boundary_ids = np.array([-5, 0, active_v - 1, active_v, active_v + 1, active_v + 2, 9999], dtype=np.int64)
        got_b = view.score_1d(x, boundary_ids, round_to_bf16=False)
        assert got_b is not None
        assert np.isneginf(got_b[0])
        assert np.all(np.isneginf(got_b[3:]))
        assert float(abs(got_b[1] - ref_f32[0])) <= 1e-4
        assert float(abs(got_b[2] - ref_f32[active_v - 1])) <= 1e-4

        # Also test unbiased affine (`biases=None`) on the same HeadRows format
        head_nobias = HeadRows(
            wq,
            sc,
            None,
            spec={"group_size": group_size, "bits": bits, "mode": "affine"},
        ).pad_for_qmv(8)
        mx.eval(head_nobias.weight, head_nobias.scales)
        view_nb = UmaCandidateHeadView(head_nobias)
        assert view_nb.supported and view_nb.b_view is None
        ref_nb = _fp32_deq_ref_logits(
            head_nobias.weight[:active_v],
            head_nobias.scales[:active_v],
            None,
            x,
            group_size=group_size,
            bits=bits,
        )
        cids_nb = np.array([0, 7, 63, active_v - 1, active_v], dtype=np.int64)
        got_nb = view_nb.score_1d(x, cids_nb, round_to_bf16=False)
        assert got_nb is not None
        assert float(np.max(np.abs(got_nb[:4] - ref_nb[cids_nb[:4]]))) <= 1e-4
        assert np.isneginf(got_nb[4])

    _with_cpu_device(_run)


def test_uma_candidate_head_headrows_dense_bf16_fp16_fp32_and_large_k_fallback_cpu() -> None:
    """Verify dense `HeadRows` (`bf16`/`fp16`/`fp32`), `score_candidate_rows_1d` across `K=1..4096`, softcap, and penalties."""

    def _run() -> None:
        mx.random.seed(2026)
        vocab, in_dim = 4321, 128
        w_bf = (mx.random.normal((vocab, in_dim)) * 0.2).astype(mx.bfloat16)
        mx.eval(w_bf)
        head_bf = HeadRows(w_bf)
        head_bf._active_size = 4200  # logical subset < physical rows

        view = UmaCandidateHeadView(head_bf)
        assert view.supported and not view.is_quant and view.vocab_size == 4200 and view.in_dim == in_dim

        x = (mx.random.normal((in_dim,)) * 0.4).astype(mx.bfloat16)
        mx.eval(x)
        ref_f32 = np.asarray((w_bf[:4200].astype(mx.float32) @ x.astype(mx.float32)), dtype=np.float32)  # guard: allow-fp32
        ref_bf16 = _round_f32_to_bf16_f32(ref_f32)
        ref_head_bf16_mx = head_bf(x)
        mx.eval(ref_head_bf16_mx)
        ref_head_bf16 = np.asarray(ref_head_bf16_mx.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32

        # Full K sweep including K=128 and K=4096 (> UMA_CANDIDATE_MAX_K) through score_candidate_rows_1d
        for k_sz in (1, 2, 8, 32, 64, 128, 4096):
            cids = np.arange(k_sz, dtype=np.int64)
            uma_only = view.score_1d(x, cids, round_to_bf16=False)
            if k_sz <= UMA_CANDIDATE_MAX_K:
                assert uma_only is not None
                assert float(np.max(np.abs(uma_only - ref_f32[cids]))) <= 1e-4
            else:
                assert uma_only is None

            got_f32 = score_candidate_rows_1d(head_bf, x, cids, uma_view=view, round_to_bf16=False)
            got_bf = score_candidate_rows_1d(head_bf, x, cids, uma_view=view, round_to_bf16=True)
            assert got_f32 is not None and got_bf is not None
            assert float(np.max(np.abs(got_f32 - ref_f32[cids]))) <= 1e-4
            if k_sz <= UMA_CANDIDATE_MAX_K:
                assert float(np.max(np.abs(got_bf - ref_bf16[cids]))) <= 1e-4
            else:
                # K > max_uma_k runs exact HeadRows.select(...).exact_row(x) matching full head_bf(x) at 0.0 ULP
                assert float(np.max(np.abs(got_bf - ref_head_bf16[cids]))) == 0.0
            assert int(np.argmax(got_f32)) == int(np.argmax(ref_f32[cids]))
            assert int(np.argmax(got_bf)) == int(np.argmax(ref_head_bf16[cids]))

        # Softcap=0.0 must be a safe no-op (no ZeroDivisionError!), softcap=30.0 matches exact tanh formula
        cids_sc = np.array([0, 17, 100, 4199, 4200, -1], dtype=np.int64)
        got_sc0 = view.score_1d(x, cids_sc, softcap=0.0, round_to_bf16=False)
        got_sc30 = view.score_1d(x, cids_sc, softcap=30.0, round_to_bf16=False)
        assert got_sc0 is not None and got_sc30 is not None
        assert float(np.max(np.abs(got_sc0[:4] - ref_f32[cids_sc[:4]]))) <= 1e-4
        ref_sc30 = np.tanh(ref_f32[cids_sc[:4]] * (1.0 / 30.0)) * 30.0
        assert float(np.max(np.abs(got_sc30[:4] - ref_sc30))) <= 1e-4
        assert np.all(np.isneginf(got_sc0[4:])) and np.all(np.isneginf(got_sc30[4:]))

        # Simulated loop-breaker penalties + categorical sampling parity (0/N flips!)
        rng = np.random.default_rng(777)
        cids_p = np.arange(64, dtype=np.int64)
        penalties = np.zeros(64, dtype=np.float32)
        top_idx = int(np.argmax(ref_f32[cids_p]))
        penalties[top_idx] = -12.0  # force loop-breaker demotion of top token
        got_p = score_candidate_rows_1d(head_bf, x, cids_p, uma_view=view, round_to_bf16=False)
        assert got_p is not None
        logits_got = got_p + penalties
        logits_ref = ref_f32[cids_p] + penalties
        assert int(np.argmax(logits_got)) == int(np.argmax(logits_ref))
        assert int(np.argmax(logits_got)) != top_idx
        p_got = np.exp(logits_got - np.max(logits_got))
        p_got /= np.sum(p_got)
        p_ref = np.exp(logits_ref - np.max(logits_ref))
        p_ref /= np.sum(p_ref)
        for seed_i in range(32):
            u = float(np.random.default_rng(seed_i).random())
            tok_got = int(np.searchsorted(np.cumsum(p_got), u))
            tok_ref = int(np.searchsorted(np.cumsum(p_ref), u))
            assert tok_got == tok_ref

        # Quantized 6-bit HeadRows at K=128 (fallback path) + OOB + duplicates
        wq6, sc6, bi6 = mx.quantize(w_bf[:256], group_size=64, bits=6, mode="affine")
        mx.eval(wq6, sc6, bi6)
        hr6 = HeadRows(wq6, sc6, bi6, spec={"group_size": 64, "bits": 6, "mode": "affine"})
        hr6._active_size = 250
        ref6 = _fp32_deq_ref_logits(wq6[:250], sc6[:250], bi6[:250], x, group_size=64, bits=6)
        cids128 = np.concatenate([np.arange(126, dtype=np.int64), np.array([5, 5, 250, -1], dtype=np.int64)])
        got128 = score_candidate_rows_1d(hr6, x, cids128, round_to_bf16=False)
        assert got128 is not None
        assert float(np.max(np.abs(got128[:128] - ref6[cids128[:128]]))) <= 1e-4
        assert np.isneginf(got128[128]) and np.isneginf(got128[129])

    _with_cpu_device(_run)


def test_uma_candidate_head_q6_nn_modules_permuted_mpp_and_subclass_guards_cpu(tmp_path: Path) -> None:
    """Verify 6-bit `QuantizedLinear`/`QuantizedEmbedding`/`MppQuantizedLinear`/`PermutedTiedEmbedding` + strict guards."""

    def _run() -> None:
        mx.random.seed(3030)
        vocab, in_dim = 96, 128
        lin = nn.Linear(in_dim, vocab, bias=False)
        lin.weight = (mx.random.normal((vocab, in_dim)) * 0.2).astype(mx.bfloat16)
        ql6 = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=6, mode="affine")
        emb = nn.Embedding(vocab, in_dim)
        emb.weight = lin.weight
        qemb6 = nn.QuantizedEmbedding.from_embedding(emb, group_size=64, bits=6, mode="affine")
        mpp6 = MppQuantizedLinear(ql6, bits=6, k=in_dim, n=vocab, state=MppPackState(apple10_nax=False))
        mx.eval(lin.weight, ql6.weight, ql6.scales, ql6.biases, qemb6.weight, qemb6.scales, qemb6.biases)

        x = (mx.random.normal((in_dim,)) * 0.5).astype(mx.bfloat16)
        mx.eval(x)
        ref6 = _fp32_deq_ref_logits(ql6.weight, ql6.scales, ql6.biases, x, group_size=64, bits=6)
        cids = np.array([0, 7, 42, 95, 7, -1, 96], dtype=np.int64)

        for mod in (ql6, qemb6, mpp6):
            view = UmaCandidateHeadView(mod)
            assert view.supported and view.is_quant and view.bits == 6
            got = view.score_1d(x, cids, round_to_bf16=False)
            assert got is not None
            assert float(np.max(np.abs(got[:5] - ref6[cids[:5]]))) <= 1e-4
            assert np.isneginf(got[5]) and np.isneginf(got[6])

        # PermutedTiedEmbedding 6-bit (matching Qwen3.5 full-vocab permuted tied head)
        perm_to_old = np.random.default_rng(42).permutation(vocab).astype(np.int32)
        old_to_perm = np.empty(vocab, dtype=np.int32)
        old_to_perm[perm_to_old] = np.arange(vocab, dtype=np.int32)
        perm_mx = mx.array(perm_to_old, dtype=mx.int32)
        w_perm = mx.contiguous(mx.take(ql6.weight, perm_mx, axis=0))
        s_perm = mx.contiguous(mx.take(ql6.scales, perm_mx, axis=0))
        b_perm = mx.contiguous(mx.take(ql6.biases, perm_mx, axis=0))
        mx.eval(w_perm, s_perm, b_perm)

        class PermutedTiedEmbedding(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.is_quantized = True
                self.full_vocab = vocab
                self.old_to_perm = old_to_perm
                self.old_to_perm_mx = mx.array(old_to_perm, dtype=mx.int32)
                self.weight = w_perm
                self.scales = s_perm
                self.biases = b_perm
                self.bits = 6
                self.group_size = 64
                self.mode = "affine"

        p_mod = PermutedTiedEmbedding()
        p_view = UmaCandidateHeadView(p_mod)
        assert p_view.supported and p_view.bits == 6 and p_view.vocab_size == vocab
        got_p = p_view.score_1d(x, cids, round_to_bf16=False)
        assert got_p is not None
        assert float(np.max(np.abs(got_p[:5] - ref6[cids[:5]]))) <= 1e-4
        assert np.isneginf(got_p[5]) and np.isneginf(got_p[6])

        # Strict subclass guard: custom HeadRows / Linear / QuantizedLinear subclasses MUST be rejected!
        class _ScriptedHead(HeadRows):
            def __call__(self, x_in):
                return mx.zeros((self.size,), dtype=mx.float32)  # guard: allow-fp32

        class _CustomLinear(nn.Linear):
            def __call__(self, x_in):
                return super().__call__(x_in) * 2.0

        scripted = _ScriptedHead(lin.weight)
        custom_lin = _CustomLinear(in_dim, vocab, bias=False)
        mx.eval(custom_lin.weight)
        assert not UmaCandidateHeadView(scripted).supported
        assert score_candidate_rows_1d(scripted, x, cids[:4]) is None
        assert not UmaCandidateHeadView(custom_lin).supported
        assert score_candidate_rows_1d(custom_lin, x, cids[:4]) is None

        # Non-contiguous (transposed) weight MUST be rejected cleanly (zero stride corruption!)
        non_contig = types.SimpleNamespace(weight=lin.weight.T)
        assert not UmaCandidateHeadView(non_contig).supported

        # Biased HeadRows: UmaCandidateHeadView rejects (unbiased contract), score_candidate_rows_1d succeeds via MLX!
        bias_vec = (mx.random.normal((vocab,)) * 0.3).astype(mx.bfloat16)
        mx.eval(bias_vec)
        biased_hr = HeadRows(lin.weight, bias=bias_vec)
        assert not UmaCandidateHeadView(biased_hr).supported
        got_bh = score_candidate_rows_1d(biased_hr, x, cids, round_to_bf16=False)
        ref_bh = np.asarray((lin.weight.astype(mx.float32) @ x.astype(mx.float32)) + bias_vec.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
        assert got_bh is not None
        assert float(np.max(np.abs(got_bh[:5] - ref_bh[cids[:5]]))) <= 1e-4
        assert np.isneginf(got_bh[5]) and np.isneginf(got_bh[6])

        # ColdLMHead fallback via score_candidate_rows_1d
        sf_path = tmp_path / "cold_q6.safetensors"
        mx.save_safetensors(str(sf_path), {"lm_head.weight": lin.weight})
        with ColdLMHead({"weight": (str(sf_path), "lm_head.weight")}, active_vocab_size=vocab) as cold:
            assert not UmaCandidateHeadView(cold).supported
            got_cold = score_candidate_rows_1d(cold, x, cids, round_to_bf16=False)
            ref_dense = np.asarray(lin.weight.astype(mx.float32) @ x.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
            assert got_cold is not None
            assert float(np.max(np.abs(got_cold[:5] - ref_dense[cids[:5]]))) <= 1e-4
            assert np.isneginf(got_cold[5]) and np.isneginf(got_cold[6])

        # NaN safety in _round_f32_to_bf16_f32 (signaling NaN must remain NaN, never overflow to Inf!)
        snan = np.array([0x7FFFFFFF, 0x7FC00001], dtype=np.uint32).view(np.float32)
        rounded_nan = _round_f32_to_bf16_f32(snan)
        assert np.all(np.isnan(rounded_nan))

        # 0-D / 1-D weight structs must set supported=False cleanly (never raise IndexError)
        assert not UmaCandidateHeadView(types.SimpleNamespace(weight=mx.array(1.0))).supported
        assert not UmaCandidateHeadView(types.SimpleNamespace(weight=mx.zeros((16,), dtype=mx.bfloat16))).supported

    _with_cpu_device(_run)


@pytest.mark.parametrize("dense_dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_uma_candidate_head_dense_headrows_all_float_dtypes_cpu(dense_dtype: mx.Dtype) -> None:
    """Verify dense `HeadRows` parity across `bf16`, `fp16`, and `fp32` for both UMA (`K<=64`) and MLX (`K>64`)."""

    def _run() -> None:
        mx.random.seed(4100 + hash(str(dense_dtype)) % 997)
        phys_v, active_v, in_dim = 160, 145, 96
        w = (mx.random.normal((phys_v, in_dim)) * 0.25).astype(dense_dtype)
        mx.eval(w)
        head = HeadRows(w)
        head._active_size = active_v

        view = UmaCandidateHeadView(head)
        assert view.supported and not view.is_quant and view.vocab_size == active_v and view.in_dim == in_dim
        x = (mx.random.normal((in_dim,)) * 0.5).astype(dense_dtype)
        mx.eval(x)

        ref_f32 = np.asarray(w[:active_v].astype(mx.float32) @ x.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
        cids_small = np.array([0, 7, 144, 7, -1, 145, 159], dtype=np.int64)
        got_s = view.score_1d(x, cids_small, round_to_bf16=False)
        assert got_s is not None
        assert float(np.max(np.abs(got_s[:4] - ref_f32[cids_small[:4]]))) <= 1e-4
        assert np.all(np.isneginf(got_s[4:]))

        cids_large = np.concatenate([np.arange(96, dtype=np.int64), np.array([145, -2], dtype=np.int64)])
        got_l = score_candidate_rows_1d(head, x, cids_large, uma_view=view, round_to_bf16=False)
        assert got_l is not None
        assert float(np.max(np.abs(got_l[:96] - ref_f32[cids_large[:96]]))) <= 1e-4
        assert np.all(np.isneginf(got_l[96:]))

    _with_cpu_device(_run)


@pytest.mark.parametrize("bits", [4, 6, 8])
def test_score_candidate_rows_unbiased_affine_large_k_and_softcap_k64_k65_parity_cpu(bits: int) -> None:
    """Verify unbiased affine `HeadRows` at `K>64` and `0.0` drift across `K=64` vs `K=65` with `round_to_bf16=True, softcap=30.0`."""

    def _run() -> None:
        mx.random.seed(5200 + bits)
        active_v, in_dim = 120, 128
        w_dense = (mx.random.normal((active_v, in_dim)) * 0.2).astype(mx.bfloat16)
        wq, sc, _ = mx.quantize(w_dense, group_size=64, bits=bits, mode="affine")
        mx.eval(wq, sc)

        # 1. Unbiased affine HeadRows (`biases=None`) at K=80 (> UMA_CANDIDATE_MAX_K=64) in BOTH FP32 and BF16 modes
        hr_nb = HeadRows(wq, sc, None, spec={"group_size": 64, "bits": bits, "mode": "affine"}).pad_for_qmv(8)
        mx.eval(hr_nb.weight, hr_nb.scales)
        view_nb = UmaCandidateHeadView(hr_nb)
        assert view_nb.supported and view_nb.b_view is None

        x_bf = (mx.random.normal((in_dim,)) * 0.5).astype(mx.bfloat16)
        mx.eval(x_bf)
        ref_nb_f32 = _fp32_deq_ref_logits(
            hr_nb.weight[:active_v],
            hr_nb.scales[:active_v],
            None,
            x_bf,
            group_size=64,
            bits=bits,
        )
        cids_nb_large = np.concatenate([np.arange(80, dtype=np.int64), np.array([120, 127, -1], dtype=np.int64)])
        got_nb_f32 = score_candidate_rows_1d(hr_nb, x_bf, cids_nb_large, uma_view=view_nb, round_to_bf16=False)
        got_nb_bf = score_candidate_rows_1d(hr_nb, x_bf, cids_nb_large, uma_view=view_nb, round_to_bf16=True)
        assert got_nb_f32 is not None and got_nb_bf is not None
        assert float(np.max(np.abs(got_nb_f32[:80] - ref_nb_f32[:80]))) <= 1e-4
        assert np.all(np.isneginf(got_nb_f32[80:])) and np.all(np.isneginf(got_nb_bf[80:]))
        # Compare K=80 BF16 path against direct HeadRows with zero biases
        hr_z = HeadRows(
            hr_nb.weight, hr_nb.scales, mx.zeros_like(hr_nb.scales), spec=hr_nb.spec
        )
        hr_z._active_size = active_v
        ref_z_bf_mx = hr_z.exact_row(x_bf)
        mx.eval(ref_z_bf_mx)
        ref_z_bf = np.asarray(ref_z_bf_mx.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
        assert float(np.max(np.abs(got_nb_bf[:80] - ref_z_bf[:80]))) == 0.0

        # 2. K=64 (UMA path) vs K=65 (project_candidate_head_rows fallback) with FP32/NumPy x_row,
        #    round_to_bf16=True, softcap=30.0, and OOB IDs staying -inf (NOT tanh(-inf)*30 = -30.0!)
        lin = nn.Linear(in_dim, active_v, bias=False)
        lin.weight = (mx.random.normal((active_v, in_dim)) * 0.25).astype(mx.float32)  # guard: allow-fp32
        mx.eval(lin.weight)
        view_lin = UmaCandidateHeadView(lin)
        assert view_lin.supported

        x_np_f32 = (np.random.default_rng(700 + bits).standard_normal((in_dim,)) * 0.7).astype(np.float32)
        cids_64 = np.concatenate([np.arange(64, dtype=np.int64), np.array([-1, active_v], dtype=np.int64)])
        cids_65 = np.concatenate([np.arange(65, dtype=np.int64), np.array([-1, active_v], dtype=np.int64)])
        got_64 = score_candidate_rows_1d(lin, x_np_f32, cids_64, uma_view=view_lin, round_to_bf16=True, softcap=30.0)
        got_65 = score_candidate_rows_1d(lin, x_np_f32, cids_65, uma_view=view_lin, round_to_bf16=True, softcap=30.0)
        assert got_64 is not None and got_65 is not None
        # First 64 logits MUST have 0.0 drift across K=64 (UMA) vs K=65 (MLX fallback)!
        assert float(np.max(np.abs(got_64[:64] - got_65[:64]))) == 0.0
        # OOB positions MUST remain -inf, NEVER -30.0!
        assert np.all(np.isneginf(got_64[64:]))
        assert np.all(np.isneginf(got_65[65:]))

    _with_cpu_device(_run)


def test_score_candidate_rows_exact_oob_vs_fp16_overflow_nonfinite_softcap_and_unbiased_qlinear_cpu() -> None:
    """Round-2 regression tests: exact OOB mask on genuine `-inf`/FP16 overflow, non-finite softcap, and unbiased affine `QuantizedLinear` `K=64` vs `K=65`."""

    def _run() -> None:
        mx.random.seed(6100)
        vocab, in_dim = 80, 128

        # 1. P1: Genuine in-bounds FP16 overflow / -inf logit + round_to_bf16=True + softcap=30.0
        #    Must saturate to -30.0 at BOTH K=64 (UMA) and K=65 (MLX fallback), while true OOB stays -inf!
        lin_fp16 = nn.Linear(in_dim, vocab, bias=False)
        w_np = (np.random.default_rng(6101).standard_normal((vocab, in_dim)) * 0.25).astype(np.float16)
        w_np[0, :] = np.float16(-65504.0)  # sum_j (-65504 * 1.0) overflows FP16 to -inf!
        w_np[1, :] = np.float16(65504.0)   # overflows FP16 to +inf -> softcap +30.0!
        lin_fp16.weight = mx.array(w_np, dtype=mx.float16)
        mx.eval(lin_fp16.weight)
        view_fp16 = UmaCandidateHeadView(lin_fp16)
        assert view_fp16.supported

        x_fp16 = mx.ones((in_dim,), dtype=mx.float16)
        mx.eval(x_fp16)
        c64_oob = np.concatenate([np.arange(64, dtype=np.int64), np.array([-1, vocab], dtype=np.int64)])
        c65_oob = np.concatenate([np.arange(65, dtype=np.int64), np.array([-1, vocab], dtype=np.int64)])
        g64_of = score_candidate_rows_1d(
            lin_fp16, x_fp16, c64_oob, uma_view=view_fp16, round_to_bf16=True, softcap=30.0
        )
        g65_of = score_candidate_rows_1d(
            lin_fp16, x_fp16, c65_oob, uma_view=view_fp16, round_to_bf16=True, softcap=30.0
        )
        assert g64_of is not None and g65_of is not None
        assert g64_of[0] == pytest.approx(-30.0) and g65_of[0] == pytest.approx(-30.0)
        assert g64_of[1] == pytest.approx(30.0) and g65_of[1] == pytest.approx(30.0)
        # FP16 native matmul rounds FP32->FP16->BF16 vs UMA FP32->BF16 (at most 1 BF16 ULP on finite rows)
        assert float(np.max(np.abs(g64_of[:64] - g65_of[:64]))) <= 5e-2
        assert np.all(np.isneginf(g64_of[64:])) and np.all(np.isneginf(g65_of[65:]))

        # Also test explicit -inf logit in FP32 Linear (exact 0.0 match between K=64 and K=65!)
        lin_inf = nn.Linear(in_dim, vocab, bias=False)
        w_inf = (np.random.default_rng(6102).standard_normal((vocab, in_dim)) * 0.1).astype(np.float32)
        w_inf[0, 0] = -np.inf
        lin_inf.weight = mx.array(w_inf, dtype=mx.float32)  # guard: allow-fp32
        mx.eval(lin_inf.weight)
        x_one = np.zeros((in_dim,), dtype=np.float32)
        x_one[0] = 1.0
        x_one[1:] = 0.25
        g64_inf = score_candidate_rows_1d(lin_inf, x_one, c64_oob, round_to_bf16=True, softcap=30.0)
        g65_inf = score_candidate_rows_1d(lin_inf, x_one, c65_oob, round_to_bf16=True, softcap=30.0)
        assert g64_inf is not None and g65_inf is not None
        assert g64_inf[0] == pytest.approx(-30.0) and g65_inf[0] == pytest.approx(-30.0)
        assert float(np.max(np.abs(g64_inf[:64] - g65_inf[:64]))) == 0.0
        assert np.all(np.isneginf(g64_inf[64:])) and np.all(np.isneginf(g65_inf[65:]))

        # 2. P2: Non-finite / non-positive / bool softcap (inf, -inf, nan, 0.0, -5.0, True) must NEVER produce NaN!
        lin_f32 = nn.Linear(in_dim, vocab, bias=False)
        lin_f32.weight = (mx.random.normal((vocab, in_dim)) * 0.2).astype(mx.float32)  # guard: allow-fp32
        mx.eval(lin_f32.weight)
        hr_f32 = HeadRows(lin_f32.weight)
        x_f32 = (mx.random.normal((in_dim,)) * 0.4).astype(mx.float32)  # guard: allow-fp32
        mx.eval(x_f32)
        c16 = np.arange(16, dtype=np.int64)
        c70 = np.arange(70, dtype=np.int64)

        for head_obj, cids_case in ((lin_f32, c16), (hr_f32, c70), (lin_f32, c70)):
            for rbf in (False, True):
                ref_none = score_candidate_rows_1d(head_obj, x_f32, cids_case, round_to_bf16=rbf, softcap=None)
                assert ref_none is not None and np.all(np.isfinite(ref_none))
                for bad_sc in (float("inf"), float("-inf"), float("nan"), 0.0, -3.0, True, False):
                    got_sc = score_candidate_rows_1d(
                        head_obj,
                        x_f32,
                        cids_case,
                        round_to_bf16=rbf,
                        softcap=bad_sc,  # type: ignore[arg-type]
                    )
                    assert got_sc is not None and np.all(np.isfinite(got_sc))
                    np.testing.assert_array_equal(got_sc, ref_none)

        # 3. P2: Unbiased affine (`biases=None`) on nn.QuantizedLinear & nn.QuantizedEmbedding across K=64 vs K=65
        for bits in (4, 6, 8):
            lin_q = nn.Linear(in_dim, vocab, bias=False)
            lin_q.weight = (mx.random.normal((vocab, in_dim)) * 0.2).astype(mx.bfloat16)
            ql = nn.QuantizedLinear.from_linear(lin_q, group_size=64, bits=bits, mode="affine")
            ql.biases = None
            emb_q = nn.Embedding(vocab, in_dim)
            emb_q.weight = lin_q.weight
            qe = nn.QuantizedEmbedding.from_embedding(emb_q, group_size=64, bits=bits, mode="affine")
            qe.biases = None
            mx.eval(ql.weight, ql.scales, qe.weight, qe.scales)

            x_np = (np.random.default_rng(6200 + bits).standard_normal((in_dim,)) * 0.5).astype(np.float32)
            for mod in (ql, qe):
                v = UmaCandidateHeadView(mod)
                assert v.supported and v.is_quant and v.b_view is None
                for rbf in (False, True):
                    g64 = score_candidate_rows_1d(mod, x_np, c64_oob, uma_view=v, round_to_bf16=rbf, softcap=30.0)
                    g65 = score_candidate_rows_1d(mod, x_np, c65_oob, uma_view=v, round_to_bf16=rbf, softcap=30.0)
                    assert g64 is not None and g65 is not None
                    tol = 0.0 if rbf else 1e-4
                    assert float(np.max(np.abs(g64[:64] - g65[:64]))) <= tol
                    assert np.all(np.isneginf(g64[64:])) and np.all(np.isneginf(g65[65:]))

    _with_cpu_device(_run)

"""Pure-CPU regression tests for `fs-4b1t` exact `-inf` attention masks across `fast-qwen3`."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen3.engine import FastQwen3Engine
from fast_qwen3.kernels import build_additive_causal_mask, safe_training_sdpa
from fast_qwen3.multimodal_batch import batched_multimodal_generate
from fast_qwen3.multimodal_rolling import build_ragged_attn_mask
from fast_qwen3.rolling import RollingKVCache, attend_rolling_flash_decode


@pytest.mark.parametrize("logit_mag", [1e4, 5e4])
@pytest.mark.parametrize("l_q", [1, 3])
def test_multimodal_rolling_ragged_mask_exact_neg_inf_and_zero_kv_cpu(
    logit_mag: float, l_q: int
) -> None:
    """Verify `build_ragged_attn_mask` emits exact `-inf`, zero leakage at +5e4 logits, and 0 NaNs when slot_kv_len=0."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        slot_kv_len = [0, 2, 5]
        kv_prev = 5
        mask = build_ragged_attn_mask(slot_kv_len, kv_prev, l_q)
        assert isinstance(mask, mx.array) and mask.dtype == mx.bfloat16
        m_np = np.asarray(mask.astype(mx.float32))
        assert np.all((m_np == 0.0) | np.isneginf(m_np))
        assert np.all(np.any(m_np == 0.0, axis=-1))

        hd = 16
        k_len = kv_prev + l_q
        for dt in (mx.bfloat16, mx.float16):
            q_np = np.zeros((3, 1, l_q, hd), dtype=np.float32)
            k_np = np.zeros((3, 1, k_len, hd), dtype=np.float32)
            v_np = np.full((3, 1, k_len, hd), 4.0, dtype=np.float32)
            q_np[:, :, :, 0] = 1.0
            # Row 0 (slot_kv_len=0): poison all prior keys 0..kv_prev-1; only self key kv_prev+q is valid.
            k_np[0, 0, :kv_prev, 0] = logit_mag
            v_np[0, 0, :kv_prev, :] = 999.0
            # Row 1 (slot_kv_len=2): poison masked hole 2..kv_prev-1.
            k_np[1, 0, 2:kv_prev, 0] = logit_mag
            v_np[1, 0, 2:kv_prev, :] = 999.0

            out = mx.fast.scaled_dot_product_attention(
                mx.array(q_np, dtype=dt),
                mx.array(k_np, dtype=dt),
                mx.array(v_np, dtype=dt),
                scale=1.0,
                mask=mask.astype(dt),
            )
            mx.eval(out)
            out_np = np.asarray(out.astype(mx.float32))
            assert np.isfinite(out_np).all()
            np.testing.assert_allclose(out_np[0, 0, 0, :], 4.0, atol=0.0, rtol=0.0)
            np.testing.assert_allclose(out_np[1, 0, 0, :], 4.0, atol=0.0, rtol=0.0)
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize("act_dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("logit_mag", [1e4, 5e4])
def test_kernels_additive_causal_mask_and_safe_training_sdpa_cpu(
    act_dtype: mx.Dtype, logit_mag: float
) -> None:
    """Verify `build_additive_causal_mask` and `safe_training_sdpa` exact `-inf`, zero leakage, and finite VJP."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        # 1. Decode q_len=1 including all-padded edge case pad_len == kv_len (6).
        m_dec = build_additive_causal_mask([0, 3, 6], q_len=1, kv_len=6, act_dtype=act_dtype)
        assert isinstance(m_dec, mx.array) and m_dec.dtype == act_dtype
        m_dec_np = np.asarray(m_dec.astype(mx.float32))
        assert np.all((m_dec_np == 0.0) | np.isneginf(m_dec_np))
        assert np.all(np.any(m_dec_np == 0.0, axis=-1))
        assert float(m_dec_np[2, 0, 0, 5]) == 0.0 and np.all(np.isneginf(m_dec_np[2, 0, 0, :5]))

        # 2. Prefill q_len=4 including all-padded edge case pad_len == q_len (4).
        m_pf = build_additive_causal_mask([0, 2, 4], q_len=4, kv_len=4, act_dtype=act_dtype)
        assert isinstance(m_pf, mx.array) and m_pf.dtype == act_dtype
        m_pf_np = np.asarray(m_pf.astype(mx.float32))
        assert np.all((m_pf_np == 0.0) | np.isneginf(m_pf_np))
        assert np.all(np.any(m_pf_np == 0.0, axis=-1))

        # 3. safe_training_sdpa with mask="causal" AND explicit -inf additive mask under +logit_mag + VJP check.
        hd = 16
        q_np = np.zeros((3, 2, 4, hd), dtype=np.float32)
        k_np = np.zeros((3, 1, 4, hd), dtype=np.float32)  # GQA rep=2
        v_np = np.full((3, 1, 4, hd), 2.5, dtype=np.float32)
        q_np[:, :, :, 0] = 1.0
        # Poison future keys 1..3 for query 0 (causal) and padded keys 0..1 for row 1 (additive mask).
        k_np[0, 0, 1:, 0] = logit_mag
        v_np[0, 0, 1:, :] = 999.0
        k_np[1, 0, :2, 0] = logit_mag
        k_np[1, 0, 3:, 0] = logit_mag
        v_np[1, 0, :2, :] = 999.0
        v_np[1, 0, 3:, :] = 999.0
        v_np[1, 0, 2, :] = 7.5

        q = mx.array(q_np, dtype=act_dtype)
        k = mx.array(k_np, dtype=act_dtype)
        v = mx.array(v_np, dtype=act_dtype)

        out_causal = safe_training_sdpa(q, k, v, scale=1.0, mask="causal")
        out_add = safe_training_sdpa(q, k, v, scale=1.0, mask=m_pf)

        def _loss_causal(qq: mx.array, kk: mx.array, vv: mx.array) -> mx.array:
            return mx.sum(safe_training_sdpa(qq, kk, vv, scale=1.0, mask="causal").astype(mx.float32))

        def _loss_add(qq: mx.array, kk: mx.array, vv: mx.array) -> mx.array:
            return mx.sum(safe_training_sdpa(qq, kk, vv, scale=1.0, mask=m_pf).astype(mx.float32))

        gq_c, gk_c, gv_c = mx.grad(_loss_causal, argnums=(0, 1, 2))(q, k, v)
        gq_a, gk_a, gv_a = mx.grad(_loss_add, argnums=(0, 1, 2))(q, k, v)
        mx.eval(out_causal, out_add, gq_c, gk_c, gv_c, gq_a, gk_a, gv_a)

        oc_np = np.asarray(out_causal.astype(mx.float32))
        oa_np = np.asarray(out_add.astype(mx.float32))
        assert np.isfinite(oc_np).all() and np.isfinite(oa_np).all()
        # Query 0 in row 0 sees only key 0 (V=2.5) -> zero leakage from +logit_mag future keys!
        np.testing.assert_allclose(oc_np[0, :, 0, :], 2.5, atol=0.0, rtol=0.0)
        # Query 2 in row 1 (pad=2) sees only key 2 (V=7.5) -> zero leakage from pad or future keys!
        np.testing.assert_allclose(oa_np[1, :, 2, :], 7.5, atol=0.0, rtol=0.0)
        for g in (gq_c, gk_c, gv_c, gq_a, gk_a, gv_a):
            assert np.isfinite(np.asarray(g.astype(mx.float32))).all()
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize("act_dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("logit_mag", [1e4, 5e4])
def test_rolling_flash_decode_and_cache_exact_neg_inf_and_empty_query_rows_cpu(
    act_dtype: mx.Dtype, logit_mag: float
) -> None:
    """Verify `attend_rolling_flash_decode` & `RollingKVCache.attend_rolling_decode` zero leakage & 0 NaNs on valid_len=0 and 0<valid_len<s_q."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        b_slots, cap, n_q, n_kv, hd = 3, 8, 4, 2, 32
        s_q = 4
        # Slot 0: valid_len=5 (all 4 queries valid); Slot 1: valid_len=2 (< s_q, queries 0..1 all-masked!); Slot 2: valid_len=0!
        valid_lens = mx.array([5, 2, 0], dtype=mx.int32)
        slot_ids = mx.array([0, 1, 2], dtype=mx.int32)

        q_np = np.zeros((b_slots, n_q, s_q, hd), dtype=np.float32)
        k_np = np.zeros((b_slots, cap, n_kv, hd), dtype=np.float32)
        v_np = np.full((b_slots, cap, n_kv, hd), 3.0, dtype=np.float32)
        q_np[:, :, :, 0] = 1.0
        # Poison keys past valid_len and future keys inside causal tail with +logit_mag and V=999.0.
        k_np[0, 5:, :, 0] = logit_mag
        v_np[0, 5:, :, :] = 999.0
        k_np[1, 1:, :, 0] = logit_mag
        v_np[1, 1:, :, :] = 999.0
        v_np[1, 0, :, :] = 6.0
        k_np[2, :, :, 0] = logit_mag
        v_np[2, :, :, :] = 999.0

        q = mx.array(q_np, dtype=act_dtype)
        k_buf = mx.array(k_np, dtype=act_dtype)
        v_buf = mx.array(v_np, dtype=act_dtype)

        out_fd = attend_rolling_flash_decode(
            q,
            k_buf,
            v_buf,
            slot_ids,
            valid_lens,
            scale=1.0,
            max_valid=5,
            use_kernel=False,
        )
        mx.eval(out_fd)
        fd_np = np.asarray(out_fd.astype(mx.float32))
        assert fd_np.shape == (b_slots, n_q, s_q, hd)
        assert np.isfinite(fd_np).all()
        # Slot 0: zero leakage from poisoned keys 5..7.
        np.testing.assert_allclose(fd_np[0], 3.0, atol=0.0, rtol=0.0)
        # Slot 1 (valid_len=2, s_q=4): queries 0 & 1 have q_pos in {-2, -1} -> exact 0.0; query 2 (q_pos=0) sees only key 0 -> exact 6.0!
        np.testing.assert_array_equal(fd_np[1, :, 0:2, :], 0.0)
        np.testing.assert_allclose(fd_np[1, :, 2, :], 6.0, atol=0.0, rtol=0.0)
        # Slot 2 (valid_len=0): exact 0.0 across all queries (zero NaNs!).
        np.testing.assert_array_equal(fd_np[2], 0.0)

        # Now test RollingKVCache.attend_rolling_decode (BF16 KV bank) with the exact same edge cases!
        if act_dtype == mx.bfloat16:
            kv = RollingKVCache(b_slots=b_slots, cap=cap, n_kv=n_kv, head_dim=hd)
            kv.k_buf = k_buf
            kv.v_buf = v_buf
            out_cache = kv.attend_rolling_decode(q, slot_ids, valid_lens, scale=1.0, max_valid=5)
            mx.eval(out_cache)
            c_np = np.asarray(out_cache.astype(mx.float32))
            assert np.isfinite(c_np).all()
            np.testing.assert_array_equal(c_np, fd_np)
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize("logit_mag", [1e4, 5e4])
def test_multimodal_batch_and_engine_ragged_masks_exact_neg_inf_cpu(logit_mag: float) -> None:
    """Execute real `batched_multimodal_generate` (lines 840 & 1114) and `FastQwen3Engine._decode_wave_batched` (line 2250)."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        # 1. Execute batched_multimodal_generate with ragged prompt lengths (4 vs 70, chunk_size=64) to hit BOTH lines 840 & 1114!
        mm_masks: list[mx.array] = []
        vocab_sz = 16
        hidden_sz = 8
        stop_id = 1

        class _StubMMModel:
            def __init__(self) -> None:
                self.cfg = SimpleNamespace(
                    num_hidden_layers=1,
                    full_attention_interval=1,
                    num_key_value_heads=1,
                    head_dim=8,
                    hidden_size=hidden_sz,
                    rot_dims=64,
                    rope_theta=1_000_000.0,
                    mrope_section=(11, 11, 10),
                )
                self.layers = [SimpleNamespace(is_full_attn=True)]
                self.vocab_remap = None
                self.has_full_vocab_fallback = False

            def make_cache(self, **_kw: Any) -> list[Any]:
                return []

            def embed_tokens(self, ids: mx.array) -> mx.array:
                return mx.zeros((*ids.shape, hidden_sz), dtype=mx.bfloat16)

            def precompute_rope_trig(self, pos: mx.array) -> tuple[mx.array, mx.array]:
                b, s = int(pos.shape[0]), int(pos.shape[1])
                z = mx.ones((b, 1, s, 4), dtype=mx.bfloat16)
                return z, z

            def forward_hidden(
                self,
                ids: mx.array | None,
                cache: Any,
                *,
                inputs_embeds: mx.array | None = None,
                valid_token_scale: mx.array | None = None,
                valid_lengths: mx.array | None = None,
                attn_mask: str | mx.array | None = None,
                rope_trig: Any = None,
            ) -> mx.array:
                if isinstance(attn_mask, mx.array):
                    mm_masks.append(attn_mask)
                if inputs_embeds is not None:
                    b, s, _ = inputs_embeds.shape
                else:
                    assert ids is not None
                    b, s = int(ids.shape[0]), int(ids.shape[1])
                return mx.zeros((b, s, hidden_sz), dtype=mx.bfloat16)

            def project_logits(self, h: mx.array) -> mx.array:
                b, s, _ = h.shape
                arr = np.zeros((b, s, vocab_sz), dtype=np.float32)
                arr[:, :, 3] = 5.0
                return mx.array(arr, dtype=mx.bfloat16)

        stub_tok = SimpleNamespace(vocab_size=vocab_sz, decode=lambda ids, **_kw: "ok")
        lengths = [4, 70]

        def _prompt_builder(item_idx: int, _v_counts: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
            return [2] * lengths[item_idx], []

        res, _stats = batched_multimodal_generate(
            lm=_StubMMModel(),
            vision_model=None,
            tokenizer=stub_tok,
            images_per_item=[None, None],
            prompt_builder=_prompt_builder,
            image_token_id=9,
            new_to_old=np.arange(vocab_sz, dtype=np.int32),
            old_to_new=np.arange(vocab_sz, dtype=np.int32),
            grammars=[None, None],
            rolling=False,
            max_tokens=2,
            batch_size=2,
            prefill_chunk_size=64,
            stop_ids=frozenset({stop_id}),
            pad_token_id=0,
        )
        assert len(res) == 2
        # Must capture chunked ragged prefill masks (2 chunks: [0,64) and [64,70)) AND ragged decode masks (2 steps)!
        assert len(mm_masks) >= 3
        for m in mm_masks:
            assert m.dtype == mx.bfloat16
            m_np = np.asarray(m.astype(mx.float32))
            assert np.all((m_np == 0.0) | np.isneginf(m_np))
            assert np.all(np.any(m_np == 0.0, axis=-1))

        # Verify large-logit SDPA zero leakage on both the chunked prefill mask (mm_masks[0]) and decode mask (mm_masks[-1]).
        hd = 16
        for m in (mm_masks[0], mm_masks[-1]):
            b_m, _, q_m, k_m = (int(d) for d in m.shape)
            m_np = np.asarray(m.astype(mx.float32))
            for dt in (mx.bfloat16, mx.float16):
                q_t = np.zeros((b_m, 1, q_m, hd), dtype=np.float32)
                k_t = np.zeros((b_m, 1, k_m, hd), dtype=np.float32)
                v_t = np.full((b_m, 1, k_m, hd), 4.0, dtype=np.float32)
                q_t[:, :, :, 0] = 1.0
                # Poison keys that are masked for query 0 of row 0.
                masked_k = np.isneginf(m_np[0, 0, 0, :])
                assert masked_k.any()
                k_t[0, 0, masked_k, 0] = logit_mag
                v_t[0, 0, masked_k, :] = 999.0
                out = mx.fast.scaled_dot_product_attention(
                    mx.array(q_t, dtype=dt),
                    mx.array(k_t, dtype=dt),
                    mx.array(v_t, dtype=dt),
                    scale=1.0,
                    mask=m.astype(dt),
                )
                mx.eval(out)
                o_np = np.asarray(out.astype(mx.float32))
                assert np.isfinite(o_np).all()
                np.testing.assert_allclose(o_np[0, 0, 0, :], 4.0, atol=0.0, rtol=0.0)

        # 2. Execute FastQwen3Engine._decode_wave_batched with ragged suffixes (3 vs 7) to hit engine.py line 2250!
        eng_masks: list[mx.array] = []

        class _StubEngModel:
            def make_cache(self, **_kw: Any) -> list[Any]:
                return []

            def precompute_rope_trig(self, pos: mx.array) -> tuple[mx.array, mx.array]:
                b, s = int(pos.shape[0]), int(pos.shape[1])
                z = mx.ones((b, 1, s, 4), dtype=mx.bfloat16)
                return z, z

            def forward_hidden(
                self,
                ids: mx.array,
                cache: Any,
                *,
                valid_token_scale: mx.array | None = None,
                valid_lengths: mx.array | None = None,
                attn_mask: str | mx.array | None = None,
                rope_trig: Any = None,
            ) -> mx.array:
                if isinstance(attn_mask, mx.array):
                    eng_masks.append(attn_mask)
                b, s = int(ids.shape[0]), int(ids.shape[1])
                return mx.zeros((b, s, hidden_sz), dtype=mx.bfloat16)

        eng = FastQwen3Engine.__new__(FastQwen3Engine)
        eng.model = _StubEngModel()  # type: ignore[assignment]
        eng.tokenizer = SimpleNamespace(
            eos_token_id=stop_id,
            stop_token_ids=frozenset({stop_id}),
            decode=lambda ids: "ok",
        )  # type: ignore[assignment]
        eng._resolve_kv_i8 = lambda _b, _c: "bf16"  # type: ignore[method-assign]
        eng._kv_sketch_kwargs = lambda _b: {}  # type: ignore[method-assign]
        eng._select_tokens_from_hidden = (  # type: ignore[method-assign]
            lambda _h, need_rows, _cur_b, **_kw: ({r: 4 for r in need_rows}, {r: None for r in need_rows}, 0)
        )
        eng._finalize_item = lambda **kw: kw  # type: ignore[method-assign]

        out_items = eng._decode_wave_batched(
            [[2, 3, 4], [2, 3, 4, 5, 6, 7, 8]],
            prefix_snap=None,
            wave_suffix_ids=[[2, 3, 4], [2, 3, 4, 5, 6, 7, 8]],
            grammars=[None, None],
            schema_objs=[None, None],
            max_tokens=2,
            temperature=0.0,
            collect_telemetry=False,
        )
        assert len(out_items) == 2
        assert len(eng_masks) >= 1
        for em in eng_masks:
            assert em.dtype == mx.bfloat16
            em_np = np.asarray(em.astype(mx.float32))
            assert np.all((em_np == 0.0) | np.isneginf(em_np))
            assert np.all(np.any(em_np == 0.0, axis=-1))
            # Row 0 has right-pad hole at keys [3, 7) -> exact -inf; key 7 (decode token) is 0.0.
            assert np.all(np.isneginf(em_np[0, 0, 0, 3:7]))
            assert float(em_np[0, 0, 0, 7]) == 0.0
        # Large-logit SDPA check in BOTH BF16 and FP16 on engine decode mask (line 2250).
        em0 = eng_masks[0]
        b_e, _, q_e, k_e = (int(d) for d in em0.shape)
        em0_np = np.asarray(em0.astype(mx.float32))
        for dt in (mx.bfloat16, mx.float16):
            q_e_t = np.zeros((b_e, 1, q_e, hd), dtype=np.float32)
            k_e_t = np.zeros((b_e, 1, k_e, hd), dtype=np.float32)
            v_e_t = np.full((b_e, 1, k_e, hd), 5.0, dtype=np.float32)
            q_e_t[:, :, :, 0] = 1.0
            masked_e = np.isneginf(em0_np[0, 0, 0, :])
            assert masked_e.any()
            k_e_t[0, 0, masked_e, 0] = logit_mag
            v_e_t[0, 0, masked_e, :] = 999.0
            out_e = mx.fast.scaled_dot_product_attention(
                mx.array(q_e_t, dtype=dt),
                mx.array(k_e_t, dtype=dt),
                mx.array(v_e_t, dtype=dt),
                scale=1.0,
                mask=em0.astype(dt),
            )
            mx.eval(out_e)
            oe_np = np.asarray(out_e.astype(mx.float32))
            assert np.isfinite(oe_np).all()
            np.testing.assert_allclose(oe_np[0, 0, 0, :], 5.0, atol=0.0, rtol=0.0)
    finally:
        mx.set_default_device(prev_dev)

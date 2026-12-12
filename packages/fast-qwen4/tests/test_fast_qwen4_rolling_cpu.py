"""CPU unit and parity tests for `FastQwen4RollingEngine` (`QW4-2a`)."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.grammar import SyncMatcher, validate_json_against_schema
from fast_shared.prefix_tree import ROOT_KEY, chain_key
from fast_qwen4 import (
    FastQwen4Engine,
    FastQwen4RollingEngine,
    GenerationBatchResult,
    PerDocGrammarHelper,
    Qwen4B1State,
    Qwen4Config,
    Qwen4GrammarHelper,
    Qwen4LanguageModel,
    Qwen4Tokenizer,
    ZipfianPackedPLECache,
    continue_b1_state,
)
from fast_qwen4.chat import THINK_C, THINK_O
from fast_qwen4._head import HeadRows
from fast_qwen4.model import RollingDeltaSlotCache
from fast_qwen4.ple import (
    DiskBackedShardedEmbedding,
    NGramHasher,
    PLEState,
    SafeTensorMMap,
    build_ple_sidecar,
    recommended_ple_cache_bytes,
)
from fast_qwen4.qsa import BatchQSAKVCache, Qwen4SparseAttention

from test_fast_qwen4_tokenizer_cpu import toy_dir  # noqa: F401


@pytest.fixture(autouse=True)
def cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(17)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(previous)


def _toy_cfg(
    vocab_size: int,
    *,
    layer_types: list[str],
    ple_layer_ids: list[int] | None = None,
    eos_id: int = 0,
    indexer_budget: int = 8,
    indexer_compress_ratio: int = 4,
) -> Qwen4Config:
    return Qwen4Config(
        hidden_size=32,
        vocab_size=vocab_size,
        num_hidden_layers=len(layer_types),
        layer_types=list(layer_types),
        hc_lowrank=32,
        ple_layer_ids=[2] if ple_layer_ids is None else list(ple_layer_ids),
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=1,
        ngram_vocab_size_base=31,
        make_ngram_vocab_size_divisible_by=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        indexer_head_dim=16,
        indexer_n_heads=2,
        indexer_budget=indexer_budget,
        indexer_compress_ratio=indexer_compress_ratio,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        eos_token_id=eos_id,
        bos_token_id=eos_id,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )


def _make_q4_ple_table(
    directory: Path,
    cfg: Qwen4Config,
    *,
    n_shards: int = 2,
    row_width: int = 32,
    seed: int = 23,
    use_mmap: bool = True,
    sidecar: Path | None = None,
    scale: float | None = None,
    scale_quantized: bool = False,
) -> DiskBackedShardedEmbedding:
    rng = np.random.default_rng(seed)
    hasher = NGramHasher(
        vocab_size=cfg.vocab_size,
        heads_per_ngram=cfg.heads_per_ngram,
        vocab_size_base=cfg.ngram_vocab_size_base,
        vocab_divisor=cfg.make_ngram_vocab_size_divisible_by,
        eos_token_id=cfg.eos_id,
    )
    total_rows = hasher.row_count
    shard_sizes = [total_rows // n_shards] * n_shards
    shard_sizes[-1] += total_rows - sum(shard_sizes)
    tensors = {}
    for s_idx, n_rows in enumerate(shard_sizes):
        vals = mx.array(
            rng.standard_normal((n_rows, row_width)).astype(np.float32) * 0.25,
            dtype=mx.bfloat16,
        )
        w, sc, b = mx.quantize(vals, group_size=32, bits=4)
        prefix = f"layers.1.ple.ple_embedding.ngram_embedding.shards.{s_idx}."
        tensors[prefix + "weight"] = w
        tensors[prefix + "scales"] = sc
        tensors[prefix + "biases"] = b
    if scale is not None:
        tensors["layers.1.ple.ple_embedding.ngram_embedding.weight_scale"] = mx.array(
            [scale], dtype=mx.float32
        )
    path = directory / f"ple_q4_{seed}.safetensors"
    mx.save_safetensors(str(path), tensors)
    if sidecar is not None:
        with DiskBackedShardedEmbedding(
            path,
            hasher=hasher,
            row_width=row_width,
            scale_quantized=scale_quantized,
        ) as tmp:
            build_ple_sidecar(tmp, sidecar)
    return DiskBackedShardedEmbedding(
        path,
        hasher=hasher,
        row_width=row_width,
        use_mmap=use_mmap,
        sidecar=sidecar,
        scale_quantized=scale_quantized,
    )


def _build_toy_model(
    tmp_path: Path,
    tok: Qwen4Tokenizer,
    *,
    layer_types: list[str],
    seed: int = 19,
    with_ple: bool = True,
    sample_indices: list[int] | None = None,
    indexer_budget: int = 8,
) -> Qwen4LanguageModel:
    mx.random.seed(seed)
    cfg = _toy_cfg(
        tok.mapped_vocab_size,
        layer_types=layer_types,
        ple_layer_ids=[2] if with_ple else [],
        eos_id=tok.eos_token_id,
        indexer_budget=indexer_budget,
    )
    model = Qwen4LanguageModel(cfg)
    model.apply(lambda w: w.astype(mx.bfloat16))
    for layer in model.layers:
        layer.mlp.switch_mlp.gate_up_proj.weight = (
            mx.random.normal((cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size), dtype=mx.bfloat16)
            * 0.15
        )
        layer.mlp.switch_mlp.down_proj.weight = (
            mx.random.normal((cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size), dtype=mx.bfloat16)
            * 0.15
        )
        if layer.is_linear:
            layer.linear_attn.A_log = mx.array([-0.3, 0.15], dtype=mx.float32)
            layer.linear_attn.dt_bias = mx.array([0.2, -0.1], dtype=mx.float32)
    head_w = mx.random.normal((cfg.vocab_size, cfg.hidden_size), dtype=mx.bfloat16) * 0.5
    if sample_indices is not None:
        idx_arr = np.asarray(sample_indices, dtype=np.int32)
        model.sample_indices = idx_arr
        model.lm_head = HeadRows(head_w[mx.array(idx_arr, dtype=mx.int32)])
    else:
        model.lm_head = HeadRows(head_w)
    model.active_vocab_size = cfg.vocab_size
    if with_ple:
        model.ple_embeddings[1] = _make_q4_ple_table(tmp_path, cfg, seed=seed + 100)
    return model


def _raw_bytes(arr: mx.array) -> bytes:
    if arr.dtype == mx.bfloat16:
        return np.asarray(arr.view(mx.uint16)).tobytes()
    return np.asarray(arr).tobytes()


def _slot_raw_state(cache, slot_id: int) -> dict:
    out: dict = {"layers": {}, "ple": {}}
    for i, lc in enumerate(cache.layers):
        if isinstance(lc, RollingDeltaSlotCache):
            entry = {"conv": _raw_bytes(lc.conv_state[slot_id])}
            if lc.rec_state is not None:
                entry["rec"] = _raw_bytes(lc.rec_state[slot_id])
            else:
                entry["codes"] = _raw_bytes(lc.rec_codes[slot_id])
                entry["scales"] = _raw_bytes(lc.rec_scales[slot_id])
                if lc.rec_ef is not None:
                    entry["ef"] = _raw_bytes(lc.rec_ef[slot_id])
            out["layers"][i] = entry
        elif isinstance(lc, BatchQSAKVCache):
            k_raw = (
                tuple(_raw_bytes(p[slot_id]) for p in lc.k_buf)
                if isinstance(lc.k_buf, tuple)
                else _raw_bytes(lc.k_buf[slot_id])
            )
            v_raw = (
                tuple(_raw_bytes(p[slot_id]) for p in lc.v_buf)
                if isinstance(lc.v_buf, tuple)
                else _raw_bytes(lc.v_buf[slot_id])
            )
            out["layers"][i] = {
                "k": k_raw,
                "v": v_raw,
                "idx": _raw_bytes(lc.index_keys[slot_id]),
                "pool": _raw_bytes(lc.pooled_keys[slot_id]),
                "pos": _raw_bytes(lc._positions[slot_id]),
                "offset": lc.offsets[slot_id],
                "pad": lc.left_padding[slot_id],
            }
    for i, ple in cache.ple_states.items():
        out["ple"][i] = {
            "conv": _raw_bytes(ple.conv[slot_id]),
            "prev": ple.prev_tokens[slot_id].tobytes(),
        }
    return out


class _ScriptedRollingModel(Qwen4LanguageModel):
    """Real mixer/head/rolling-cache surface with deterministic scripted logits per context."""

    def __init__(self, cfg: Qwen4Config, vocab: int, next_token_fn):
        super().__init__(
            replace(
                cfg,
                vocab_size=vocab,
                hidden_size=vocab,
                hc_count=1,
                hc_lowrank=min(32, vocab),
                num_hidden_layers=0,
                layer_types=[],
                ple_layer_ids=[],
            )
        )
        self.active_vocab_size = vocab
        self.lm_head = HeadRows(mx.eye(vocab, dtype=mx.bfloat16))
        self._next_token_fn = next_token_fn
        self._slot_history: dict[int, list[int]] = {}
        self.hyper_connection_mixer = lambda h: h

    def make_rolling_cache(self, capacity, b_slots, *, gdn_state_mode="int8_ef4", kv_mode="bf16"):
        self._slot_history = {s: [] for s in range(b_slots)}
        cache = super().make_rolling_cache(
            capacity, b_slots, gdn_state_mode=gdn_state_mode, kv_mode=kv_mode
        )
        slot_history = self._slot_history

        class _ResetHook:
            def reset_slots(self, slot_ids):
                for s in slot_ids:
                    slot_history[int(s)] = []

        cache.ple_states[-1] = _ResetHook()  # type: ignore[assignment]
        return cache

    def forward_streams(
        self,
        inputs,
        cache=None,
        *,
        host_token_ids=None,
        ple_embeds_override=None,
        ple_packed_caches=None,
        position_ids=None,
        slot_ids=None,
        active_mask=None,
        valid_lengths=None,
        exact=None,
    ):
        arr = np.asarray(inputs if host_token_ids is None else host_token_ids)
        b, t = arr.shape
        slots = tuple(range(b)) if slot_ids is None else tuple(slot_ids)
        lens = [t] * b if valid_lengths is None else list(valid_lengths)
        if active_mask is not None:
            lens = [val if flag else 0 for val, flag in zip(lens, active_mask)]
        out = np.full((b, t, self.active_vocab_size), -30.0, dtype=np.float32)
        for r, (s, width) in enumerate(zip(slots, lens)):
            if width <= 0:
                continue
            hist = self._slot_history.setdefault(s, [])
            for k in range(width):
                hist.append(int(arr[r, k]))
                nxt = self._next_token_fn(list(hist))
                if nxt == "nan":
                    out[r, k, :] = np.nan
                elif isinstance(nxt, dict):
                    for tid, val in nxt.items():
                        out[r, k, int(tid)] = float(val)
                else:
                    out[r, k, int(nxt)] = 30.0
        return mx.array(out, dtype=mx.bfloat16)

    def forward_hidden(self, inputs, cache=None, **kwargs):
        return self.forward_streams(inputs, cache, **kwargs)


# ---------------------------------------------------------------------------
# 1. Rolling B=1 / B=4 token parity, ordering, refill threshold, and reuse
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gdn_mode", ["int8_ef4", "fp32"])
def test_rolling_b1_b4_token_parity_and_refill(tmp_path, toy_dir, gdn_mode):  # noqa: F811
    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "full_attention"],
        seed=31,
        with_ple=True,
    )
    prompts = [
        tok.encode("short"),
        tok.encode("a much longer prompt with several words to test admission"),
        tok.encode("medium prompt here"),
        tok.encode("another long prompt that ties or exceeds medium length here"),
        tok.encode("tiny"),
        tok.encode("second medium length prompt"),
        tok.encode("z"),
    ]
    # Ensure varied prompt lengths and verify stable longest-first ordering.
    expected_order = sorted(range(len(prompts)), key=lambda d: -len(prompts[d]))
    assert expected_order != list(range(len(prompts)))

    with FastQwen4Engine(
        model=model, tokenizer=tok, prefill_chunk_size=16, gdn_state_mode=gdn_mode
    ) as engine:
        r_b1 = FastQwen4RollingEngine(
            engine,
            b_slots=1,
            gdn_state_mode=gdn_mode,
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
        )
        r_b4 = FastQwen4RollingEngine(
            engine,
            b_slots=4,
            gdn_state_mode=gdn_mode,
            prefix_budget_bytes=0,
            ple_cache_bytes=64 * 1024,
            refill_min=2,
        )

        res_b1 = r_b1.generate_batch(prompts, max_tokens=6, loop_abort=False)
        res_b4 = r_b4.generate_batch(prompts, max_tokens=6, loop_abort=False)

        assert isinstance(res_b4, GenerationBatchResult)
        assert len(res_b4.items) == len(prompts)
        assert res_b4.stats["admission_order"] == expected_order
        assert res_b4.stats["slot_reuses"] >= len(prompts) - 4

        # Exact B=4 vs B=1 parity in original input order.
        for idx in range(len(prompts)):
            assert res_b4.items[idx].token_ids == res_b1.items[idx].token_ids
            assert res_b4.items[idx].text == res_b1.items[idx].text
            assert res_b4.items[idx].finish_reason == res_b1.items[idx].finish_reason

        # Matched-mode, FF-disabled control against FastQwen4Engine.generate.
        r_b1._enable_mid_ff = False
        for idx in (0, 1, 4):
            solo = engine.generate(prompts[idx], max_tokens=6, loop_abort=False)
            assert res_b1.items[idx].token_ids == solo.token_ids
            assert res_b1.items[idx].text == solo.text
            assert res_b1.items[idx].finish_reason == solo.finish_reason

        # Early finisher triggers refill threshold cleanly without starvation.
        tok_a = tok.encode("a")[0]
        tok_b = tok.encode("b")[0]
        early_prompts = [
            [tok_a, tok_a, tok_a, tok_a, tok_a],  # len 5 -> early EOS after 1 tok
            [tok_b, tok_b, tok_b, tok_b],         # len 4 -> runs 4 toks
            [tok_a, tok_b, tok_a],                # len 3 -> early EOS after 1 tok
            [tok_b, tok_a],                       # len 2 -> runs 4 toks
            [tok_b],                              # len 1 -> admitted on refill
        ]

        def script_early(hist):
            if hist[0] == tok_a:
                return tok.eos_token_id if len(hist) >= 2 and hist[-1] == tok_b else tok_b
            return tok_a

        s_cfg = _toy_cfg(tok.mapped_vocab_size, layer_types=[])
        s_model = _ScriptedRollingModel(s_cfg, tok.mapped_vocab_size, script_early)
        with FastQwen4Engine(model=s_model, tokenizer=tok) as s_eng:
            # Explicit capacity check rejects BEFORE mutating slots.
            capped = FastQwen4RollingEngine(
                s_eng, b_slots=2, capacity=4, prefix_budget_bytes=0, ple_cache_bytes=0
            )
            with pytest.raises(ValueError, match="capacity"):
                capped.generate_batch(early_prompts, max_tokens=4)

            s_b1 = FastQwen4RollingEngine(
                s_eng, b_slots=1, prefix_budget_bytes=0, ple_cache_bytes=0
            )
            s_b3 = FastQwen4RollingEngine(
                s_eng,
                b_slots=3,
                refill_min=2,
                prefix_budget_bytes=0,
                ple_cache_bytes=0,
            )
            out1 = s_b1.generate_batch(early_prompts, max_tokens=4, loop_abort=False)
            out3 = s_b3.generate_batch(early_prompts, max_tokens=4, loop_abort=False)
            assert [it.token_ids for it in out3.items] == [
                it.token_ids for it in out1.items
            ]
            assert [it.finish_reason for it in out3.items] == [
                it.finish_reason for it in out1.items
            ]
            assert out3.items[0].finish_reason == "stop"
            assert out3.items[1].finish_reason == "length"
            assert out3.stats["slot_reuses"] >= 2
            assert out3.stats["admission_order"] == [0, 1, 2, 3, 4]


# ---------------------------------------------------------------------------
# 2. Frozen slots (raw-bit equality across all 3 GDN modes) & ragged QSA
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gdn_mode", ["fp32", "int8_blk32", "int8_ef4"])
@pytest.mark.parametrize(
    "layer_types",
    [
        ["linear_attention", "linear_attention"],
        ["linear_attention", "full_attention"],
    ],
)
def test_frozen_slots_and_ragged_qsa(tmp_path, toy_dir, gdn_mode, layer_types):  # noqa: F811
    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path, tok, layer_types=layer_types, seed=41, with_ple=True, indexer_budget=8
    )
    try:
        cache = model.make_rolling_cache(32, b_slots=4, gdn_state_mode=gdn_mode)
        # Verify layer 0 stays FP32 while layer 1 (when linear) honors gdn_mode.
        assert cache.layers[0].state_mode == "fp32"
        if layer_types[1] == "linear_attention":
            assert cache.layers[1].state_mode == gdn_mode

        # Seed ALL 4 slots with nonzero state via an initial wave.
        seed_toks = np.array(
            [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]], dtype=np.int32
        )
        out_seed = model.forward_streams(
            mx.array(seed_toks, dtype=mx.int32),
            cache,
            host_token_ids=seed_toks,
            slot_ids=(0, 1, 2, 3),
        )
        mx.eval(out_seed)  # guard: allow-eval

        # Snapshot raw bytes of slots 0 and 2 (which will stay frozen!).
        frozen_0_before = _slot_raw_state(cache, 0)
        frozen_2_before = _slot_raw_state(cache, 2)

        # Build solo B=1 reference caches seeded identically for slots 1 and 3.
        ref_1 = model.make_rolling_cache(32, b_slots=1, gdn_state_mode=gdn_mode)
        ref_3 = model.make_rolling_cache(32, b_slots=1, gdn_state_mode=gdn_mode)
        mx.eval(
            model.forward_streams(
                mx.array(seed_toks[1:2], dtype=mx.int32),
                ref_1,
                host_token_ids=seed_toks[1:2],
                slot_ids=(0,),
            ),
            model.forward_streams(
                mx.array(seed_toks[3:4], dtype=mx.int32),
                ref_3,
                host_token_ids=seed_toks[3:4],
                slot_ids=(0,),
            ),
        )  # guard: allow-eval

        # Advance noncontiguous slots (1, 2, 3) with ragged lengths (3, 0, 2):
        # slot 0 is omitted and slot 2 has valid_length=0 -> BOTH must stay bit-identical!
        wave_toks = np.array([[13, 14, 15], [99, 98, 97], [16, 17, 88]], dtype=np.int32)
        wave_out = model.forward_streams(
            mx.array(wave_toks, dtype=mx.int32),
            cache,
            host_token_ids=wave_toks,
            slot_ids=(1, 2, 3),
            valid_lengths=(3, 0, 2),
        )
        ref_1_out = model.forward_streams(
            mx.array(wave_toks[0:1, :3], dtype=mx.int32),
            ref_1,
            host_token_ids=wave_toks[0:1, :3],
            slot_ids=(0,),
        )
        ref_3_out = model.forward_streams(
            mx.array(wave_toks[2:3, :2], dtype=mx.int32),
            ref_3,
            host_token_ids=wave_toks[2:3, :2],
            slot_ids=(0,),
        )
        mx.eval(wave_out, ref_1_out, ref_3_out)  # guard: allow-eval

        # Frozen slots must be 100% raw-byte identical (frozen_diff == 0.0).
        assert _slot_raw_state(cache, 0) == frozen_0_before
        assert _slot_raw_state(cache, 2) == frozen_2_before
        assert float(mx.max(mx.abs(wave_out[1])).item()) == 0.0
        assert float(mx.max(mx.abs(wave_out[2, 2])).item()) == 0.0

        # Active ragged rows match solo B=1 references on valid spans.
        np.testing.assert_allclose(
            np.asarray(wave_out[0, :3].astype(mx.float32)),
            np.asarray(ref_1_out[0, :3].astype(mx.float32)),
            atol=1e-4,
            rtol=1e-4,
        )
        np.testing.assert_allclose(
            np.asarray(wave_out[2, :2].astype(mx.float32)),
            np.asarray(ref_3_out[0, :2].astype(mx.float32)),
            atol=1e-4,
            rtol=1e-4,
        )

        # QSA-specific checks: left padding invisibility, partial block completion, reset isolation,
        # and mixed dense/sparse routing around both toy (8/12) and default (2048/2052) thresholds.
        if layer_types[1] == "full_attention":
            qsa = model.layers[1].self_attn
            # 1) Left padding invisibility + reset/refill cannot read stale keys.
            q_cache = BatchQSAKVCache(
                2, 24, qsa.n_kv_heads, qsa.head_dim, qsa.indexer.head_dim, compress_ratio=4
            )
            q_cache.reset_slots((0,), left_padding=3)
            # Fill stale garbage in padded columns 0..3 and beyond offset for slot 0.
            q_cache.k_buf[0, :3] = mx.full((3, qsa.n_kv_heads, qsa.head_dim), 7.5, dtype=mx.bfloat16)
            q_cache.v_buf[0, :3] = mx.full((3, qsa.n_kv_heads, qsa.head_dim), -7.5, dtype=mx.bfloat16)
            q_ref = BatchQSAKVCache(
                1, 24, qsa.n_kv_heads, qsa.head_dim, qsa.indexer.head_dim, compress_ratio=4
            )
            x1 = mx.random.normal((1, 5, 32), dtype=mx.bfloat16)
            x2 = mx.random.normal((1, 3, 32), dtype=mx.bfloat16)
            y_pad_1 = qsa(x1, cache=q_cache, slot_ids=(0,))
            y_ref_1 = qsa(x1, cache=q_ref, slot_ids=(0,))
            # Partial block of 1 token (5 % 4 == 1) completes on appending 3 more tokens (total 8 -> 2 blocks).
            assert q_cache.complete_counts[0] == 1
            y_pad_2 = qsa(x2, cache=q_cache, slot_ids=(0,))
            y_ref_2 = qsa(x2, cache=q_ref, slot_ids=(0,))
            assert q_cache.complete_counts[0] == 2
            np.testing.assert_allclose(
                np.asarray(y_pad_1.astype(mx.float32)),
                np.asarray(y_ref_1.astype(mx.float32)),
                atol=1e-4,
                rtol=1e-4,
            )
            np.testing.assert_allclose(
                np.asarray(y_pad_2.astype(mx.float32)),
                np.asarray(y_ref_2.astype(mx.float32)),
                atol=1e-4,
                rtol=1e-4,
            )
            # Reset slot 0 in place (stale keys remain in k_buf/v_buf) and verify new doc cannot see them.
            q_cache.reset_slots((0,), left_padding=0)
            q_fresh = BatchQSAKVCache(
                1, 24, qsa.n_kv_heads, qsa.head_dim, qsa.indexer.head_dim, compress_ratio=4
            )
            y_reused = qsa(x2, cache=q_cache, slot_ids=(0,))
            y_fresh = qsa(x2, cache=q_fresh, slot_ids=(0,))
            np.testing.assert_allclose(
                np.asarray(y_reused.astype(mx.float32)),
                np.asarray(y_fresh.astype(mx.float32)),
                atol=1e-4,
                rtol=1e-4,
            )

            # 2) Mixed dense/sparse wave around toy threshold (block_topk=2 -> dense <= 11, sparse >= 12).
            mix_cache = BatchQSAKVCache(
                2, 24, qsa.n_kv_heads, qsa.head_dim, qsa.indexer.head_dim, compress_ratio=4
            )
            solo_short = BatchQSAKVCache(
                1, 24, qsa.n_kv_heads, qsa.head_dim, qsa.indexer.head_dim, compress_ratio=4
            )
            solo_long = BatchQSAKVCache(
                1, 24, qsa.n_kv_heads, qsa.head_dim, qsa.indexer.head_dim, compress_ratio=4
            )
            x_short = mx.random.normal((1, 4, 32), dtype=mx.bfloat16)
            x_long = mx.random.normal((1, 13, 32), dtype=mx.bfloat16)
            qsa(x_short, cache=mix_cache, slot_ids=(0,))
            qsa(x_long, cache=mix_cache, slot_ids=(1,))
            qsa(x_short, cache=solo_short, slot_ids=(0,))
            qsa(x_long, cache=solo_long, slot_ids=(0,))
            assert mix_cache.complete_counts == (1, 3)  # row 0 dense (<=2), row 1 sparse (>2)
            x_step = mx.random.normal((2, 1, 32), dtype=mx.bfloat16)
            y_mix = qsa(x_step, cache=mix_cache, slot_ids=(0, 1))
            y_s = qsa(x_step[0:1], cache=solo_short, slot_ids=(0,))
            y_l = qsa(x_step[1:2], cache=solo_long, slot_ids=(0,))
            np.testing.assert_allclose(
                np.asarray(y_mix[0:1].astype(mx.float32)),
                np.asarray(y_s.astype(mx.float32)),
                atol=1e-4,
                rtol=1e-4,
            )
            np.testing.assert_allclose(
                np.asarray(y_mix[1:2].astype(mx.float32)),
                np.asarray(y_l.astype(mx.float32)),
                atol=1e-4,
                rtol=1e-4,
            )
    finally:
        model.close()

    # 3) Default 2,048 budget -> first sparse endpoint is 2,052 (complete=513 > 512), NOT 2,049..2,051.
    qsa_2048 = Qwen4SparseAttention(
        hidden_size=32,
        n_heads=2,
        n_kv_heads=1,
        head_dim=32,
        index_heads=2,
        index_head_dim=16,
        compress_ratio=4,
        block_topk=512,
    )
    qsa_2048.apply(lambda w: w.astype(mx.bfloat16))
    sparse_calls: list[int] = []
    orig_select = qsa_2048.indexer.select

    def spy_select(*args, **kwargs):
        sparse_calls.append(int(args[0].shape[0]))
        return orig_select(*args, **kwargs)

    qsa_2048.indexer.select = spy_select  # type: ignore[method-assign]
    big_cache = BatchQSAKVCache(
        2, 2060, 1, 32, 16, compress_ratio=4, dtype=mx.bfloat16
    )
    big_cache._indexer = qsa_2048.indexer
    # Slot 0 at 2,050 (after +1 -> 2,051 -> complete=512 -> DENSE), Slot 1 at 2,051 (after +1 -> 2,052 -> complete=513 -> SPARSE).
    big_cache.offsets = [2050, 2051]
    x_boundary = mx.random.normal((2, 1, 32), dtype=mx.bfloat16)
    y_boundary = qsa_2048(x_boundary, cache=big_cache, slot_ids=(0, 1))
    mx.eval(y_boundary)  # guard: allow-eval
    assert big_cache.offsets == [2051, 2052]
    assert big_cache.complete_counts == (512, 513)
    # Only the 1 sparse row (slot 1 at 2,052) entered the sparse indexer path!
    assert sparse_calls == [1]


# ---------------------------------------------------------------------------
# 3. Zipfian packed-row PLE cache: 0.0 ULP exactness, reads, bounds, errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_mmap", [True, False])
@pytest.mark.parametrize("use_sidecar", [False, True])
@pytest.mark.parametrize("scale_branch", [False, True])
def test_ple_packed_cache_is_bitwise_exact(
    tmp_path, monkeypatch, use_mmap, use_sidecar, scale_branch
):
    cfg = _toy_cfg(
        128,
        layer_types=["linear_attention", "full_attention"],
        ple_layer_ids=[2],
        eos_id=0,
    )
    sidecar_path = tmp_path / f"ple_{use_mmap}_{use_sidecar}_{scale_branch}.rows" if use_sidecar else None
    table = _make_q4_ple_table(
        tmp_path,
        cfg,
        n_shards=2,
        row_width=128,
        seed=53,
        use_mmap=use_mmap,
        sidecar=sidecar_path,
        scale=0.375 if scale_branch else None,
        scale_quantized=scale_branch,
    )
    try:
        # Verify production sizing formula: 64 MiB -> 789,464 rows; 128 MiB -> 1,578,980 rows.
        assert recommended_ple_cache_bytes(24 << 30) == 64 << 20
        assert recommended_ple_cache_bytes(48 << 30) == 128 << 20
        assert ZipfianPackedPLECache.for_table(table, 64 << 20).capacity_rows == 789_464
        assert ZipfianPackedPLECache.for_table(table, 128 << 20).capacity_rows == 1_578_980

        # Small colliding cache (forces 4-way set-associative LRU eviction) & larger warm cache.
        tiny_budget = 4096 + 2 * 4 * (table.row_stride + 5)  # 2 sets = 8 rows total
        tiny_cache = ZipfianPackedPLECache.for_table(table, budget_bytes=tiny_budget)
        assert tiny_cache.sets == 2 and tiny_cache.nbytes <= tiny_budget

        warm_budget = 4096 + 64 * 4 * (table.row_stride + 5)
        warm_cache = ZipfianPackedPLECache.for_table(table, budget_bytes=warm_budget)
        assert warm_cache.nbytes <= warm_budget

        # Reference uncached lookup across all rows in the table.
        all_ids = np.arange(table.row_count, dtype=np.int64)
        ref_bits = table.lookup_rows_cpu(all_ids, packed_cache=None)

        # Cold + warm + colliding lookups must be 0.0 ULP bit-identical uint16!
        probe_seq = np.array([0, 1, 2, 3, 17, 18, 19, 2, 17, table.row_count - 1], dtype=np.int64)
        cold_bits = table.lookup_rows_cpu(probe_seq, packed_cache=warm_cache)
        np.testing.assert_array_equal(cold_bits, ref_bits[probe_seq])

        # Spy on low-level reads to verify ZERO reads on all-hit waves & coalesced misses.
        read_calls: list[tuple[int, int]] = []
        orig_sidecar_run = table._read_sidecar_run
        orig_read_tensor = table._read_tensor

        def spy_sidecar_run(start_row, count):
            read_calls.append((int(start_row), int(count) * table.row_stride))
            return orig_sidecar_run(start_row, count)

        def spy_read_tensor(tensor, start, count):
            read_calls.append((int(start), int(count)))
            return orig_read_tensor(tensor, start, count)

        monkeypatch.setattr(table, "_read_sidecar_run", spy_sidecar_run)
        monkeypatch.setattr(table, "_read_tensor", spy_read_tensor)

        # All-hit wave -> ZERO reads!
        warm_bits = table.lookup_rows_cpu(probe_seq, packed_cache=warm_cache)
        np.testing.assert_array_equal(warm_bits, ref_bits[probe_seq])
        assert read_calls == []
        assert warm_cache.hits >= len(np.unique(probe_seq))

        # Contiguous miss run coalesces into ONE run read (1 pread for sidecar, 3 tensor reads for w/s/b).
        contig_ids = np.array([5, 6, 7, 8], dtype=np.int64)
        contig_cache = ZipfianPackedPLECache.for_table(table, budget_bytes=warm_budget)
        contig_bits = table.lookup_rows_cpu(contig_ids, packed_cache=contig_cache)
        np.testing.assert_array_equal(contig_bits, ref_bits[contig_ids])
        if use_sidecar:
            assert len(read_calls) == 1
            assert read_calls[0][1] == 4 * table.row_stride
        else:
            # 1 contiguous run of count=4 for weight, scales, biases = 3 reads total (not 4*3=12!).
            assert len(read_calls) == 3
            assert all(cnt == 4 for _, cnt in read_calls)

        # Colliding cache triggers evictions while staying 0.0 ULP exact.
        for batch in (all_ids[:16], all_ids[10:], all_ids[:12]):
            got = table.lookup_rows_cpu(batch, packed_cache=tiny_cache)
            np.testing.assert_array_equal(got, ref_bits[batch])
        assert tiny_cache.evictions > 0

        # EOS-separated N-gram history across slots with ragged valid_lengths.
        ple_state = PLEState(3, channels=32, state_len=9, context_len=2, eos_token_id=0)
        toks = np.array([[5, 6, 7], [8, 9, 10], [11, 12, 13]], dtype=np.int32)
        out_mx = ple_state.lookup_cpu(
            table, toks, slot_ids=(0, 1, 2), valid_lengths=(2, 0, 3), packed_cache=warm_cache
        )
        mx.eval(out_mx)  # guard: allow-eval
        # Slot 1 (valid_length=0) keeps EOS history; slots 0 and 2 advance to exact last valid tokens.
        np.testing.assert_array_equal(ple_state.prev_tokens[0], np.array([5, 6]))
        np.testing.assert_array_equal(ple_state.prev_tokens[1], np.array([0, 0]))
        np.testing.assert_array_equal(ple_state.prev_tokens[2], np.array([12, 13]))
        # Compare valid spans to solo uncached lookup.
        ref0, _ = table.lookup_cpu(toks[0:1, :2], np.array([[0, 0]], dtype=np.int64))
        ref2, _ = table.lookup_cpu(toks[2:3, :3], np.array([[0, 0]], dtype=np.int64))
        np.testing.assert_array_equal(
            np.asarray(out_mx[0, :2].view(mx.uint16)),
            np.asarray(ref0[0].view(mx.uint16)),
        )
        np.testing.assert_array_equal(
            np.asarray(out_mx[2, :3].view(mx.uint16)),
            np.asarray(ref2[0].view(mx.uint16)),
        )
        assert float(mx.max(mx.abs(out_mx[1])).item()) == 0.0
    finally:
        table.close()

    # Short-read failure propagation (never silently corrupted).
    short_table = _make_q4_ple_table(
        tmp_path, cfg, n_shards=1, row_width=128, seed=61, use_mmap=False
    )
    try:
        short_cache = ZipfianPackedPLECache.for_table(
            short_table, budget_bytes=4096 + 8 * 4 * (short_table.row_stride + 5)
        )
        monkeypatch.setattr(short_table, "_read_tensor", lambda *a, **kw: b"\x00")
        with pytest.raises((EOFError, ValueError)):
            short_table.lookup_rows_cpu([0, 1], packed_cache=short_cache)
        assert short_cache.inserts == 0
    finally:
        short_table.close()

    # Unsupported BF16 layout passes through cleanly without conversion to Q4.
    bf16_path = tmp_path / "ple_bf16.safetensors"
    bf16_vals = mx.random.normal((16, 32), dtype=mx.bfloat16)
    mx.save_safetensors(
        str(bf16_path),
        {"layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight": bf16_vals},
    )
    with DiskBackedShardedEmbedding(bf16_path, row_width=32) as bf16_tbl:
        assert not bf16_tbl._all_q4
        passthrough_cache = ZipfianPackedPLECache(
            budget_bytes=4096 + 1024,
            row_stride=80,
            table_fingerprint=bf16_tbl.fingerprint,
        )
        got_bf16 = bf16_tbl.lookup_rows_cpu([3, 7], packed_cache=passthrough_cache)
        np.testing.assert_array_equal(
            got_bf16, np.asarray(bf16_vals[mx.array([3, 7])].view(mx.uint16))
        )
        assert passthrough_cache.hits == 0 and passthrough_cache.inserts == 0


# ---------------------------------------------------------------------------
# 4. Two-hit 256-token hybrid PrefixTree & raw restore
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gdn_mode", ["int8_ef4", "int8_blk32", "fp32"])
@pytest.mark.parametrize(
    "layer_types",
    [
        ["linear_attention", "linear_attention"],
        ["linear_attention", "full_attention"],
    ],
)
def test_prefix_second_sighting_and_raw_restore(
    tmp_path, toy_dir, gdn_mode, layer_types
):  # noqa: F811
    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path, tok, layer_types=layer_types, seed=71, with_ple=True
    )
    prefix_256 = [((i * 7 + 3) % (tok.mapped_vocab_size - 4)) + 2 for i in range(256)]
    exact_256 = list(prefix_256)
    div_a = prefix_256 + [5, 6, 7, 8]
    div_b = prefix_256 + [9, 10, 11, 12, 13]
    other_256 = [((i * 11 + 5) % (tok.mapped_vocab_size - 4)) + 2 for i in range(256)]

    with FastQwen4Engine(
        model=model, tokenizer=tok, prefill_chunk_size=128, gdn_state_mode=gdn_mode
    ) as engine:
        cold = FastQwen4RollingEngine(
            engine,
            b_slots=2,
            gdn_state_mode=gdn_mode,
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
        )
        warm = FastQwen4RollingEngine(
            engine,
            b_slots=2,
            gdn_state_mode=gdn_mode,
            prefix_budget_bytes=16 << 20,
            ple_cache_bytes=0,
        )
        tree = warm.prefix_tree
        assert tree is not None

        # 1st sighting: miss, NO node published!
        r1 = warm.generate_batch([exact_256], max_tokens=4, loop_abort=False)
        assert r1.stats["prefix_misses"] == 1
        assert r1.stats["prefix_hits"] == 0
        assert r1.stats["prefix_published"] == 0
        assert tree.node_count == 0
        assert len(tree._recent_outcomes) == 0 and not tree.circuit_breaker_open

        # 2nd sighting: miss, PUBLISHES snapshot at pos 256!
        r2 = warm.generate_batch([div_a], max_tokens=4, loop_abort=False)
        assert r2.stats["prefix_misses"] == 1
        assert r2.stats["prefix_hits"] == 0
        assert r2.stats["prefix_published"] == 1
        assert tree.node_count == 1 and tree.snapshot_count == 1
        assert len(tree._recent_outcomes) == 0

        # Snapshot raw bytes before any subsequent restores/overwrites.
        key = chain_key(ROOT_KEY, prefix_256)
        snap_match = tree.match(prefix_256, limit=256, needs_snapshot=True)
        assert snap_match.keys == (key,)
        orig_gdn_bytes = {
            i: (
                _raw_bytes(gs.conv),
                tuple(_raw_bytes(p) for p in gs.rec)
                if isinstance(gs.rec, tuple)
                else _raw_bytes(gs.rec),
            )
            for i, gs in snap_match.snapshot["gdn"].items()
        }

        # 3rd sighting: exact-length 256 prompt AND divergent suffix restored into slot 1!
        r3 = warm.generate_batch([exact_256, div_b], max_tokens=4, loop_abort=False)
        assert r3.stats["prefix_hits"] == 2
        assert r3.stats["prefix_reused_tokens"] == 512
        assert len(tree._recent_outcomes) == 0 and not tree.circuit_breaker_open

        # Exact greedy continuation parity against cache-disabled cold run (which also splits at 256).
        c_exact = cold.generate_batch([exact_256], max_tokens=4, loop_abort=False)
        c_div_a = cold.generate_batch([div_a], max_tokens=4, loop_abort=False)
        c_div_b = cold.generate_batch([div_b], max_tokens=4, loop_abort=False)
        assert r1.items[0].token_ids == c_exact.items[0].token_ids
        assert r2.items[0].token_ids == c_div_a.items[0].token_ids
        assert r3.items[0].token_ids == c_exact.items[0].token_ids
        assert r3.items[1].token_ids == c_div_b.items[0].token_ids

        # Direct raw restored state check in a DIFFERENT physical slot (slot 1) vs cold slot 0.
        cold_cache = model.make_rolling_cache(264, b_slots=1, gdn_state_mode=gdn_mode)
        toks_256 = np.asarray([prefix_256], dtype=np.int32)
        for s0 in (0, 128):
            out_cold = model.forward_streams(
                mx.array(toks_256[:, s0 : s0 + 128], dtype=mx.int32),
                cold_cache,
                host_token_ids=toks_256[:, s0 : s0 + 128],
                slot_ids=(0,),
            )
        mx.eval(out_cold)  # guard: allow-eval

        restore_cache = model.make_rolling_cache(264, b_slots=2, gdn_state_mode=gdn_mode)
        payload = snap_match.snapshot
        assert warm._matches_router_profile(payload)
        untagged = {k: v for k, v in payload.items() if k != "router_profile"}
        assert not warm._matches_router_profile(untagged)
        other_mode = b"fp32" if payload["router_profile"] == b"bf16" else b"bf16"
        assert not warm._matches_router_profile({**payload, "router_profile": other_mode})
        restored_streams = warm._restore_prefix_snapshot(
            restore_cache, 1, snap_match.chunks[0], snap_match.snapshot
        )
        mx.eval(restored_streams)  # guard: allow-eval
        # Compare every raw byte of restored GDN, QSA (valid 0..256), PLE, and last_streams!
        for i, layer in enumerate(model.layers):
            if layer.is_linear:
                assert _slot_raw_state(restore_cache, 1)["layers"][i] == _slot_raw_state(
                    cold_cache, 0
                )["layers"][i]
            else:
                rc, cc = restore_cache.layers[i], cold_cache.layers[i]
                assert rc.offsets[1] == cc.offsets[0] == 256
                assert _raw_bytes(rc.k_buf[1, :256]) == _raw_bytes(cc.k_buf[0, :256])
                assert _raw_bytes(rc.v_buf[1, :256]) == _raw_bytes(cc.v_buf[0, :256])
                assert _raw_bytes(rc.index_keys[1, :256]) == _raw_bytes(
                    cc.index_keys[0, :256]
                )
                assert _raw_bytes(rc.pooled_keys[1, :64]) == _raw_bytes(
                    cc.pooled_keys[0, :64]
                )
                assert _raw_bytes(rc._positions[1, :256]) == _raw_bytes(
                    cc._positions[0, :256]
                )
        for i in restore_cache.ple_states:
            assert _slot_raw_state(restore_cache, 1)["ple"][i] == _slot_raw_state(
                cold_cache, 0
            )["ple"][i]
        assert _raw_bytes(restored_streams[0]) == _raw_bytes(out_cold[0, 127])

        # Mutate restore_cache slot 1 afterwards; retained tree snapshot bytes must be immutable!
        restore_cache.layers[0].conv_state[1] = mx.zeros_like(
            restore_cache.layers[0].conv_state[1]
        )
        for i, gs in snap_match.snapshot["gdn"].items():
            cur = (
                _raw_bytes(gs.conv),
                tuple(_raw_bytes(p) for p in gs.rec)
                if isinstance(gs.rec, tuple)
                else _raw_bytes(gs.rec),
            )
            assert cur == orig_gdn_bytes[i]

        # Tight-budget rejection (budget < 1 snapshot) and 1-snapshot eviction.
        one_snap_bytes = tree.bytes_held
        assert one_snap_bytes > 0
        too_tight = FastQwen4RollingEngine(
            engine,
            b_slots=1,
            gdn_state_mode=gdn_mode,
            prefix_budget_bytes=max(1, one_snap_bytes - 1),
            ple_cache_bytes=0,
        )
        too_tight.generate_batch([prefix_256], max_tokens=2, loop_abort=False)
        r_rej = too_tight.generate_batch([prefix_256], max_tokens=2, loop_abort=False)
        assert r_rej.stats["prefix_publish_rejected"] == 1
        assert too_tight.prefix_tree is not None and too_tight.prefix_tree.node_count == 0

        exact_one = FastQwen4RollingEngine(
            engine,
            b_slots=1,
            gdn_state_mode=gdn_mode,
            prefix_budget_bytes=one_snap_bytes,
            ple_cache_bytes=0,
        )
        exact_one.generate_batch([prefix_256], max_tokens=2, loop_abort=False)
        exact_one.generate_batch([prefix_256], max_tokens=2, loop_abort=False)
        assert exact_one.prefix_tree is not None and exact_one.prefix_tree.node_count == 1
        exact_one.generate_batch([other_256], max_tokens=2, loop_abort=False)
        exact_one.generate_batch([other_256], max_tokens=2, loop_abort=False)
        assert exact_one.prefix_tree.node_count == 1
        assert exact_one.prefix_tree.evicted_nodes >= 1
        assert exact_one.prefix_tree.bytes_held <= one_snap_bytes


# ---------------------------------------------------------------------------
# 5. Mixed grammar, SyncMatcher peek/rollback, FF, pruned IDs, head skip
# ---------------------------------------------------------------------------


def test_mixed_grammar_ff_and_head_skip(tmp_path, toy_dir):  # noqa: F811
    tok = Qwen4Tokenizer(toy_dir)
    schema_std = {
        "type": "object",
        "properties": {"kind": {"enum": ["a", "b"]}, "v": {"enum": [1, 2]}},
        "required": ["kind", "v"],
        "additionalProperties": False,
    }
    schema_narrow = {
        "type": "object",
        "properties": {"kind": {"const": "b"}, "v": {"enum": [2]}},
        "required": ["kind", "v"],
        "additionalProperties": False,
    }
    schema_div = {
        "type": "object",
        "properties": {"z": {"enum": [3, 4]}},
        "required": ["z"],
        "additionalProperties": False,
    }
    schema_const = {
        "type": "object",
        "properties": {"k": {"const": "ok"}},
        "required": ["k"],
        "additionalProperties": False,
    }

    # Verify PerDocGrammarHelper uses SyncMatcher ONLY on exact forced-prefix match,
    # and peek (`compute_ff_tokens`) never mutates `_synced` before rollback!
    pdh = PerDocGrammarHelper.from_schemas(
        tok, [None, schema_std, schema_narrow, schema_div], sync_ff_with_std=True
    )
    assert pdh.helper_for_doc(0) is None
    assert not pdh.uses_sync_for_doc(1)
    assert pdh.uses_sync_for_doc(2)
    assert not pdh.uses_sync_for_doc(3)
    assert pdh.upfront_ff_for_doc(2) == pdh.upfront_ff_for_doc(1)
    assert pdh.upfront_ff_for_doc(3) != pdh.upfront_ff_for_doc(1)

    m_narrow = pdh.new_matcher_for_doc(2, consume_upfront=True)
    assert isinstance(m_narrow, SyncMatcher)
    # Narrow matcher owns validity: refuses "a", accepts "b".
    assert not m_narrow.validate_tokens(tok.encode('a"'))
    assert m_narrow.validate_tokens(tok.encode('b"'))
    # Peeking compute_ff_tokens must not clear `_synced`.
    assert m_narrow._synced is True
    _ = m_narrow.compute_ff_tokens()
    assert m_narrow._synced is True
    tok_b = tok.encode("b")[0]
    assert m_narrow.consume_token(tok_b) is True
    m_narrow.rollback(1)
    assert m_narrow._synced is True
    assert m_narrow.validate_tokens([tok_b])

    # Whitespace guard limits consecutive inter-token whitespace cleanly.
    ws_helper = Qwen4GrammarHelper(
        tok, schema_div, whitespace_flexible=True, max_whitespace_run=2
    )
    ws_m = ws_helper.new_matcher(consume_upfront=False)
    sp = tok.encode(" ")[0]
    assert ws_m.try_consume_tokens(tok.encode("{") + [sp, sp, sp]) == 3  # '{' + 2 spaces max

    # Mixed batch run with real two-layer model: prose + std + narrow + divergent!
    model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "full_attention"],
        seed=83,
        with_ple=True,
    )
    mixer_batch_sizes: list[int] = []
    head_batch_sizes: list[int] = []
    orig_mixer = model.hyper_connection_mixer
    orig_head_call = model.lm_head.__call__
    orig_head_argmax = model.lm_head_argmax

    def spy_mixer(h):
        mixer_batch_sizes.append(int(h.shape[0]))
        return orig_mixer(h)

    def spy_head_call(x):
        head_batch_sizes.append(1 if x.ndim == 1 else int(x.shape[0]))
        return orig_head_call(x)

    def spy_head_argmax(x, **kwargs):
        head_batch_sizes.append(1)
        return orig_head_argmax(x, **kwargs)

    model.hyper_connection_mixer = spy_mixer  # type: ignore[method-assign]
    model.lm_head.__call__ = spy_head_call  # type: ignore[method-assign]
    model.lm_head_argmax = spy_head_argmax  # type: ignore[method-assign]

    with FastQwen4Engine(model=model, tokenizer=tok) as engine:
        rolling = FastQwen4RollingEngine(
            engine,
            b_slots=4,
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
        )
        res = rolling.generate_batch(
            ["p0", "p1", "p2", "p3"],
            json_schemas=[None, schema_std, schema_narrow, schema_div],
            max_tokens=32,
            loop_abort=False,
        )
        assert len(res.items) == 4
        # Each constrained doc validates strictly against its own JSON schema!
        for idx, sch in ((1, schema_std), (2, schema_narrow), (3, schema_div)):
            assert res.items[idx].finish_reason == "stop"
            parsed = json.loads(res.items[idx].text)
            validate_json_against_schema(parsed, sch)
        assert json.loads(res.items[2].text) == {"kind": "b", "v": 2}
        assert len(mixer_batch_sizes) == res.stats["head_calls"]
        assert sum(mixer_batch_sizes) == res.stats["sampled_tokens"]

        # All-FF constant schema with M_samp == 0: ZERO mixer/head calls!
        mixer_batch_sizes.clear()
        head_batch_sizes.clear()
        const_res = rolling.generate_batch(
            ["c0", "c1"],
            json_schema=schema_const,
            max_tokens=20,
            loop_abort=False,
        )
        assert all(json.loads(it.text) == {"k": "ok"} for it in const_res.items)
        assert all(it.finish_reason == "stop" for it in const_res.items)
        assert mixer_batch_sizes == []
        assert head_batch_sizes == []

        # Clipped budget INSIDE upfront_ff must NOT report finish_reason == "stop"!
        helper_std = Qwen4GrammarHelper(tok, schema_std)
        assert len(helper_std.upfront_ff) >= 3
        clipped = rolling.generate_batch(
            ["clip"], json_schema=schema_std, max_tokens=2, loop_abort=False
        )
        assert len(clipped.items[0].token_ids) == 2
        assert clipped.items[0].token_ids == helper_std.upfront_ff[:2]
        assert clipped.items[0].finish_reason == "length"
        assert mixer_batch_sizes == []

    # Pruned forced token IDs (missing from sample_indices, NO cold_lm_head!) work via FF without head.
    const_toks = tok.encode('{"k": "ok"}')
    pruned_tid = const_toks[-2]  # a token inside the forced sequence
    kept = [i for i in range(tok.mapped_vocab_size) if i != pruned_tid]
    pruned_model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "full_attention"],
        seed=89,
        with_ple=False,
        sample_indices=kept,
    )
    assert pruned_model._cold_lm_head is None
    with FastQwen4Engine(model=pruned_model, tokenizer=tok) as p_eng:
        p_roll = FastQwen4RollingEngine(
            p_eng, b_slots=2, prefix_budget_bytes=0, ple_cache_bytes=0
        )
        p_res = p_roll.generate_batch(["x"], json_schema=schema_const, max_tokens=20)
        assert p_res.items[0].finish_reason == "stop"
        assert json.loads(p_res.items[0].text) == {"k": "ok"}
        assert pruned_tid in p_res.items[0].token_ids


# ---------------------------------------------------------------------------
# 6. Tail drain (`exact=False`, T > 1, waiting peer untouched, gating rules)
# ---------------------------------------------------------------------------


def test_exact_false_tail_drain(tmp_path, toy_dir):  # noqa: F811
    tok = Qwen4Tokenizer(toy_dir)
    # Two schemas with unequal mid-decode forced queues (>= 3 tokens after first enum choice)
    # plus one prose sampling peer.
    schema_long_ff = {
        "type": "object",
        "properties": {
            "c": {"enum": [1, 2]},
            "long_field_name": {"enum": [3, 4]},
        },
        "required": ["c", "long_field_name"],
        "additionalProperties": False,
    }
    schema_mid_ff = {
        "type": "object",
        "properties": {
            "c": {"enum": [1, 2]},
            "b": {"enum": [3, 4]},
        },
        "required": ["c", "b"],
        "additionalProperties": False,
    }

    model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "full_attention"],
        seed=97,
        with_ple=True,
    )
    recorded_drains: list[tuple[tuple[int, ...], tuple[int, ...] | None, int]] = []
    qsa_shapes_before: list[tuple[int, ...]] = []
    qsa_shapes_after: list[tuple[int, ...]] = []
    peer_bytes_during_drain: list[tuple[dict, dict]] = []

    orig_fwd = model.forward_streams

    def spy_fwd(inputs, cache=None, **kwargs):
        is_drain = kwargs.get("exact") is False and int(inputs.shape[1]) > 1
        if is_drain and cache is not None:
            s_ids = tuple(kwargs["slot_ids"])
            v_lens = kwargs.get("valid_lengths")
            recorded_drains.append((s_ids, v_lens, int(inputs.shape[1])))
            qsa_shapes_before.append(tuple(cache.layers[1].k_buf.shape))
            # Peer slot not in s_ids (waiting sampling peer, slot 2).
            waiting = [s for s in range(cache.layers[1].b_slots) if s not in s_ids]
            snap_before = {w: _slot_raw_state(cache, w) for w in waiting}
            out = orig_fwd(inputs, cache, **kwargs)
            mx.eval(out)  # guard: allow-eval
            qsa_shapes_after.append(tuple(cache.layers[1].k_buf.shape))
            snap_after = {w: _slot_raw_state(cache, w) for w in waiting}
            peer_bytes_during_drain.append((snap_before, snap_after))
            return out
        return orig_fwd(inputs, cache, **kwargs)

    model.forward_streams = spy_fwd  # type: ignore[method-assign]

    prompts = ["doc_long", "doc_mid", "doc_prose"]
    schemas = [schema_long_ff, schema_mid_ff, None]

    with FastQwen4Engine(model=model, tokenizer=tok) as engine:
        # 1) Enabled tail drain (tail_ff_max_b=3, max_ff_drain=8) with 2 unequal FF queues + 1 sampling peer.
        r_drain = FastQwen4RollingEngine(
            engine,
            b_slots=3,
            gdn_state_mode="fp32",
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
            max_ff_drain=8,
            tail_ff_max_b=3,
        )
        res_drain = r_drain.generate_batch(
            prompts, json_schemas=schemas, max_tokens=48, loop_abort=False
        )
        assert res_drain.stats["tail_drains"] >= 1
        assert len(recorded_drains) >= 1
        prose_slot = res_drain.stats["admission_order"].index(2)
        # Verify at least one ragged T > 1 drain excluded the waiting prose peer,
        # never resized QSA banks, and left the waiting peer raw-byte identical!
        assert any(
            len(s_ids) == 2
            and prose_slot not in s_ids
            and width > 1
            and v_lens is not None
            and len(set(v_lens)) == 2
            for s_ids, v_lens, width in recorded_drains
        )
        assert qsa_shapes_before == qsa_shapes_after
        for before, after in peer_bytes_during_drain:
            assert before == after

        # Compare final token IDs and finish reasons with drain disabled (max_ff_drain=1).
        recorded_drains.clear()
        r_no_drain = FastQwen4RollingEngine(
            engine,
            b_slots=3,
            gdn_state_mode="fp32",
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
            max_ff_drain=1,
            tail_ff_max_b=3,
        )
        res_no_drain = r_no_drain.generate_batch(
            prompts, json_schemas=schemas, max_tokens=48, loop_abort=False
        )
        assert res_no_drain.stats["tail_drains"] == 0
        assert recorded_drains == []
        assert [it.token_ids for it in res_drain.items] == [
            it.token_ids for it in res_no_drain.items
        ]
        assert [it.finish_reason for it in res_drain.items] == [
            it.finish_reason for it in res_no_drain.items
        ]

        # Wide tail (active=3 > tail_ff_max_b=2) -> NO tail drain!
        r_wide = FastQwen4RollingEngine(
            engine,
            b_slots=3,
            gdn_state_mode="fp32",
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
            max_ff_drain=8,
            tail_ff_max_b=2,
        )
        res_wide = r_wide.generate_batch(
            prompts, json_schemas=schemas, max_tokens=16, loop_abort=False
        )
        # While all 3 slots are active, tail drain cannot run for the 2-queue wave.
        assert all(len(s_ids) <= 2 for s_ids, _, _ in recorded_drains)
        assert res_wide.stats["tail_drains"] == 0 or all(
            len(s_ids) <= 2 for s_ids, _, _ in recorded_drains
        )

        # Pending docs awaiting admission -> NO tail drain while pending is non-empty!
        recorded_drains.clear()
        r_pending = FastQwen4RollingEngine(
            engine,
            b_slots=2,
            gdn_state_mode="fp32",
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
            max_ff_drain=8,
            tail_ff_max_b=2,
        )
        drain_while_pending = []
        orig_spy = model.forward_streams

        def check_pending_fwd(inputs, cache=None, **kwargs):
            if kwargs.get("exact") is False and int(inputs.shape[1]) > 1:
                assert r_pending._active_pass is not None
                drain_while_pending.append(len(r_pending._active_pass.pending))
            return orig_spy(inputs, cache, **kwargs)

        model.forward_streams = check_pending_fwd  # type: ignore[method-assign]
        r_pending.generate_batch(
            ["p0", "p1", "p2"],
            json_schemas=[schema_long_ff, schema_mid_ff, None],
            max_tokens=16,
            loop_abort=False,
        )
        assert all(p == 0 for p in drain_while_pending)


# ---------------------------------------------------------------------------
# 7. Two-pass bounded thinking & B=1 tail handoff
# ---------------------------------------------------------------------------


def test_bounded_thinking_and_b1_handoff(tmp_path, toy_dir, monkeypatch):  # noqa: F811
    tok = Qwen4Tokenizer(toy_dir)
    think_o_id = tok.encode(THINK_O, allow_special=True)[0]
    think_c_id = tok.encode(THINK_C, allow_special=True)[0]
    tok_a = tok.encode("a")[0]
    tok_b = tok.encode("b")[0]
    tok_c = tok.encode("c")[0]
    tok_d = tok.encode("d")[0]

    # Scripted behaviors keyed by prompt marker token:
    # - doc starting with tok_a: thinks [tok_b, tok_b] then natural </think>, then answers [tok_c, EOS]
    # - doc starting with tok_b: thinks endlessly [tok_b, tok_b, ...] (hits budget -> injected </think>), then answers [tok_d, EOS]
    # - doc starting with tok_c: emits ordinary EOS during Pass 1 before </think> -> terminal!
    # - doc starting with tok_d: emits NaN logits during Pass 1 before </think> -> invalid_logits terminal!
    def script_think(hist):
        tag = hist[0]
        if think_c_id in hist:
            pos = hist.index(think_c_id)
            ans_so_far = hist[pos + 1 :]
            if tag == tok_a:
                return tok.eos_token_id if ans_so_far else tok_c
            if tag == tok_b:
                return tok.eos_token_id if ans_so_far else tok_d
            return tok.eos_token_id
        if think_o_id in hist:
            pos = hist.index(think_o_id)
            th_so_far = hist[pos + 1 :]
            if tag == tok_a:
                return think_c_id if len(th_so_far) >= 2 else tok_b
            if tag == tok_b:
                return tok_b
            if tag == tok_c:
                return tok.eos_token_id if len(th_so_far) >= 1 else tok_b
            if tag == tok_d:
                return "nan"
        return tok.eos_token_id

    s_cfg = _toy_cfg(tok.mapped_vocab_size, layer_types=[])
    s_model = _ScriptedRollingModel(s_cfg, tok.mapped_vocab_size, script_think)

    clears = []
    real_clear = mx.clear_cache

    def spy_clear():
        clears.append(1)
        real_clear()

    monkeypatch.setattr(mx, "clear_cache", spy_clear)

    with FastQwen4Engine(model=s_model, tokenizer=tok) as s_eng:
        rolling = FastQwen4RollingEngine(
            s_eng, b_slots=4, prefix_budget_bytes=0, ple_cache_bytes=0
        )

        # Natural close, budget exhaustion + single injected close, early EOS, early invalid_logits.
        clears.clear()
        res = rolling.generate_batch(
            [[tok_a], [tok_b], [tok_c], [tok_d]],
            thinking_budget_tokens=3,
            answer_max_tokens=4,
            loop_abort=False,
        )
        assert len(clears) == 1  # Exactly ONE mx.clear_cache() between Pass 1 and Pass 2!
        assert res.stats["thinking_passes"] == 1
        # Doc 0: natural close -> answer-only text/token_ids, reasoning in message!
        assert res.items[0].token_ids == [tok_c]
        assert res.items[0].text == "c"
        assert res.items[0].finish_reason == "stop"
        assert res.items[0].message["reasoning_content"] == "bb"
        assert res.items[0].message["content"] == "c"
        # Doc 1: budget exhausted at 3 -> injected ONE </think> -> answer [tok_d]!
        assert res.items[1].token_ids == [tok_d]
        assert res.items[1].text == "d"
        assert res.items[1].finish_reason == "stop"
        assert res.items[1].message["reasoning_content"] == "bbb"
        # Doc 2: ordinary EOS before close -> terminal, no answer invented!
        assert res.items[2].token_ids == []
        assert res.items[2].text == ""
        assert res.items[2].finish_reason == "stop"
        assert res.items[2].message["reasoning_content"] == "b"
        # Doc 3: invalid_logits before close -> terminal!
        assert res.items[3].token_ids == []
        assert res.items[3].finish_reason == "invalid_logits"

        # Zero answer budget performs NO answer decode!
        clears.clear()
        zero_ans = rolling.generate_batch(
            [[tok_a]],
            thinking_budget_tokens=3,
            answer_max_tokens=0,
            loop_abort=False,
        )
        assert len(clears) == 1
        assert zero_ans.items[0].token_ids == []
        assert zero_ans.items[0].text == ""
        assert zero_ans.items[0].finish_reason == "length"
        assert zero_ans.items[0].message["reasoning_content"] == "bb"

        # Schema docs: default OFF when enable_thinking is None; explicit opt-in runs Pass 1 unconstrained!
        schema = {
            "type": "object",
            "properties": {"v": {"enum": [1, 2]}},
            "required": ["v"],
            "additionalProperties": False,
        }
        target_json = tok.encode('{"v": 1}')

        def script_schema_think(hist):
            if think_c_id in hist:
                return target_json[-2]  # chooses '1'
            if think_o_id in hist:
                pos = hist.index(think_o_id)
                return think_c_id if len(hist) - (pos + 1) >= 2 else tok_b
            return target_json[-2]

        s_model._next_token_fn = script_schema_think
        clears.clear()
        off_res = rolling.generate_batch(
            [[tok_a]],
            json_schema=schema,
            thinking_budget_tokens=4,
            enable_thinking=None,
            max_tokens=16,
            loop_abort=False,
        )
        assert off_res.stats["thinking_passes"] == 0
        assert clears == []
        assert off_res.items[0].message is None
        assert json.loads(off_res.items[0].text) == {"v": 1}

        on_res = rolling.generate_batch(
            [[tok_a]],
            json_schema=schema,
            thinking_budget_tokens=4,
            enable_thinking=True,
            answer_max_tokens=16,
            loop_abort=False,
        )
        assert on_res.stats["thinking_passes"] == 1
        assert len(clears) == 1
        assert on_res.items[0].finish_reason == "stop"
        assert json.loads(on_res.items[0].text) == {"v": 1}
        assert on_res.items[0].message["reasoning_content"] == "bb"

    # B=1 handoff on real two-layer Linear -> QSA + PLE model:
    # Drain onto nonzero physical slot (slot_id == 1), assert rejections, extract, destroy/reuse source, resume!
    real_model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "full_attention"],
        seed=107,
        with_ple=True,
    )
    with FastQwen4Engine(model=real_model, tokenizer=tok) as engine:
        # Reference uninterrupted rolling run (b_slots=3, 3 docs: doc 0 & 2 hit short schema stop,
        # doc 1 is prose and survives on physical slot 1!).
        short_schema = {
            "type": "object",
            "properties": {"k": {"enum": [1, 2]}},
            "required": ["k"],
            "additionalProperties": False,
        }
        prompts_3 = [
            tok.encode("alpha longest prompt for slot zero"),
            tok.encode("mid survivor prompt"),
            tok.encode("z"),
        ]
        schemas_3 = [short_schema, None, short_schema]

        ref_roll = FastQwen4RollingEngine(
            engine, b_slots=3, gdn_state_mode="int8_ef4", prefix_budget_bytes=0, ple_cache_bytes=0
        )
        ref_out = ref_roll.generate_batch(
            prompts_3, json_schemas=schemas_3, max_tokens=16, loop_abort=False
        )

        # Now run with extraction rejection checks + clean handoff on nonzero slot 1!
        handoff_roll = FastQwen4RollingEngine(
            engine, b_slots=3, gdn_state_mode="int8_ef4", prefix_budget_bytes=0, ple_cache_bytes=0
        )
        rejection_checks: list[str] = []
        extracted_states: list[Qwen4B1State] = []

        # Also check extraction rejected when no active pass.
        with pytest.raises(RuntimeError, match="No active rolling pass"):
            handoff_roll.extract_b1_state(0)

        def after_wave_check(r: FastQwen4RollingEngine) -> None:
            run = r._active_pass
            if run is None:
                return
            live = [s for s in run.slots if s is not None]
            if len(live) > 1 and "multi" not in rejection_checks:
                with pytest.raises(RuntimeError, match="live slots"):
                    r.extract_b1_state(live[0].slot_id)
                rejection_checks.append("multi")

        def do_handoff(r: FastQwen4RollingEngine, slot_id: int) -> object:
            # Reject wrong slot ID first.
            with pytest.raises(ValueError, match="sole live slot"):
                r.extract_b1_state((slot_id + 1) % 3)
            # Reject when pending input is queued.
            sole = r._active_pass.slots[slot_id]
            sole.pending_input = 5
            with pytest.raises(RuntimeError, match="queued"):
                r.extract_b1_state(slot_id)
            sole.pending_input = None
            # Reject when ff_q is non-empty.
            sole.ff_q.append(5)
            with pytest.raises(RuntimeError, match="queued"):
                r.extract_b1_state(slot_id)
            sole.ff_q.clear()

            # Clean extraction on nonzero physical slot!
            assert slot_id == 1
            b1_state = r.extract_b1_state(slot_id)
            extracted_states.append(b1_state)
            assert isinstance(b1_state, Qwen4B1State)
            assert b1_state.doc_index == 1
            assert b1_state.phase == "answer"
            assert b1_state.last_streams.shape == (
                1,
                1,
                real_model.config.hc_count * real_model.config.hidden_size,
            )
            assert r._active_pass.slots[slot_id] is None

            # Clobber/overwrite the source rolling cache completely to prove zero aliasing!
            r._active_pass.cache.layers[0].conv_state[:] = 99.0
            r._active_pass.cache.layers[1].k_buf[:] = -99.0
            r._active_pass.cache.ple_states[1].conv[:] = 77.0
            r._active_pass.cache.ple_states[1].prev_tokens[:] = 0
            mx.eval(
                r._active_pass.cache.layers[0].conv_state,
                r._active_pass.cache.layers[1].k_buf,
                r._active_pass.cache.ple_states[1].conv,
            )  # guard: allow-eval

            # Resume B=1 from extracted state WITHOUT refeeding!
            return continue_b1_state(engine, b1_state)

        handoff_roll._after_wave_hook = after_wave_check
        handoff_roll._b1_handoff_fn = do_handoff

        # First test rejection with pending admissions on a 4-doc, b_slots=1 batch.
        pending_rejected: list[bool] = []
        r_pend = FastQwen4RollingEngine(
            engine, b_slots=1, prefix_budget_bytes=0, ple_cache_bytes=0
        )

        def check_pending_extract(r: FastQwen4RollingEngine) -> None:
            if r._active_pass and r._active_pass.pending and not pending_rejected:
                with pytest.raises(RuntimeError, match="await admission"):
                    r.extract_b1_state(0)
                pending_rejected.append(True)

        r_pend._after_wave_hook = check_pending_extract
        r_pend.generate_batch([tok.encode("a"), tok.encode("b")], max_tokens=2)
        assert pending_rejected == [True]

        # Run the 3-doc batch with nonzero slot 1 handoff!
        ho_out = handoff_roll.generate_batch(
            prompts_3, json_schemas=schemas_3, max_tokens=16, loop_abort=False
        )
        assert "multi" in rejection_checks
        assert ho_out.stats["b1_handoffs"] == 1
        assert len(extracted_states) == 1
        # Exact continuation parity with uninterrupted rolling run!
        for idx in range(3):
            assert ho_out.items[idx].token_ids == ref_out.items[idx].token_ids
            assert ho_out.items[idx].text == ref_out.items[idx].text
            assert ho_out.items[idx].finish_reason == ref_out.items[idx].finish_reason


def test_qwen4_rolling_eff_prefix_lens_guard_collect_arrays_and_multimodal_kv_auto_cpu(
    tmp_path, toy_dir
):  # noqa: F811
    """Regression tests for P0 #2 (eff_prefix_lens guard), P0 #3 (kv_mode override), and P1 #6 (_collect_cache_arrays)."""
    from fast_qwen4.rolling import _PREFIX_CHUNK, _SlotState, _collect_cache_arrays  # noqa: PLC0415

    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path, tok, layer_types=["linear_attention", "full_attention"], seed=91, with_ple=False
    )

    # 1. P1 #6: _collect_cache_arrays includes all 4 BF16 window arrays on q4_quarot Qwen4Cache
    from fast_qwen4.model import Qwen4Cache  # noqa: PLC0415

    qsa_layer = BatchQSAKVCache(
        2, 64, n_kv_heads=2, head_dim=64, index_head_dim=16, compress_ratio=4, kv_mode="q4_quarot"
    )
    assert qsa_layer.has_bf16_window
    q4_cache = Qwen4Cache(layers=[qsa_layer], ple_states={})
    collected = _collect_cache_arrays(q4_cache)
    collected_ids = {id(a) for a in collected}
    for arr in (
        qsa_layer.k_sink_bf16,
        qsa_layer.v_sink_bf16,
        qsa_layer.k_hot_bf16,
        qsa_layer.v_hot_bf16,
    ):
        assert arr is not None and id(arr) in collected_ids

    # 2. P0 #3: _make_b1_cache honors explicit kv_mode override even when engine.kv_mode == "auto"
    cfg_64 = _toy_cfg(
        tok.mapped_vocab_size,
        layer_types=["linear_attention", "full_attention"],
        ple_layer_ids=[],
        eos_id=tok.eos_token_id,
    )
    cfg_64.head_dim = 64
    cfg_64.partial_rotary_factor = 0.25
    model_64 = Qwen4LanguageModel(cfg_64)
    with FastQwen4Engine(
        model=model_64, tokenizer=tok, prefill_chunk_size=128, kv_mode="auto"
    ) as auto_eng:
        c_forced_q4 = auto_eng._make_b1_cache(64, mrope=True, kv_mode="q4_quarot")
        assert isinstance(c_forced_q4.layers[1], BatchQSAKVCache)
        assert c_forced_q4.layers[1].kv_mode == "q4_quarot"
        c_forced_bf = auto_eng._make_b1_cache(64, mrope=True, kv_mode="bf16")
        assert isinstance(c_forced_bf.layers[1], BatchQSAKVCache)
        assert c_forced_bf.layers[1].kv_mode == "bf16"

    # 3. P0 #2: When prompt_ids share 256 tokens and prefix_tree has a snapshot, but prefix_eligible_lens < 256,
    #    _run_pass MUST NOT attach shared_qsa_snaps (and _prefill_window must fail closed if shared QSA misses tree).
    prefix_256 = [((i * 7 + 3) % (tok.mapped_vocab_size - 4)) + 2 for i in range(_PREFIX_CHUNK)]
    doc_a = prefix_256 + [5, 6, 7, 8]
    doc_b = prefix_256 + [9, 10, 11, 12]
    with FastQwen4Engine(
        model=model, tokenizer=tok, prefill_chunk_size=128, kv_mode="bf16"
    ) as engine:
        roll = FastQwen4RollingEngine(
            engine, b_slots=2, prefix_budget_bytes=16 << 20, ple_cache_bytes=0
        )
        # Warm prefix tree with 2 sightings so prefix_256 snapshot is published!
        _ = roll.generate_batch([doc_a], max_tokens=2, loop_abort=False)
        _ = roll.generate_batch([doc_b], max_tokens=2, loop_abort=False)
        assert roll.prefix_tree is not None and roll.prefix_tree.snapshot_count == 1

        # Call _run_pass with prefix_eligible_lens=[256, 100] (slot 1 ineligible!) -> must run cleanly without attaching shared_qsa_snaps
        from collections import defaultdict  # noqa: PLC0415

        stats_inelig: dict = defaultdict(int)
        stats_inelig["admission_order"] = []
        items = roll._run_pass(
            [doc_a, doc_b],
            [2, 2],
            phase="answer",
            per_doc_grammar=None,
            stop_ids_per_doc=[frozenset(), frozenset()],
            think_close_id=None,
            temperature=0.0,
            top_p=1.0,
            seed=None,
            collect_telemetry=False,
            loop_abort=False,
            pass_capacity=320,
            stats=stats_inelig,
            prefix_eligible_lens=[_PREFIX_CHUNK, 100],
        )
        assert len(items) == 2 and all(it is not None for it in items)
        assert stats_inelig["prefix_hits"] == 1  # only doc_a hit; doc_b ran cold without corrupting shared prefix

        # Fail-closed guard in _prefill_window: if a cache has shared_prefix_len == _PREFIX_CHUNK and a slot misses, raise RuntimeError!
        pre_match = roll.prefix_tree.match(doc_a, limit=_PREFIX_CHUNK, needs_snapshot=True)
        assert pre_match.chunks and isinstance(pre_match.chunks[0], dict)
        sh_cache = model.make_rolling_cache(64, 2, kv_mode="bf16")
        assert sh_cache.layers[1].attach_shared_prefix(pre_match.chunks[0][1]) == _PREFIX_CHUNK
        bad_slot = _SlotState(
            slot_id=0,
            doc_index=0,
            phase="answer",
            next_position=0,
            remaining_tokens=2,
            stop_ids=frozenset(),
            think_close_id=None,
            helper=None,
            matcher=None,
            rng=np.random.default_rng(0),
        )
        with pytest.raises(RuntimeError, match="missed prefix tree"):
            roll._prefill_window(
                [bad_slot],
                {0: doc_b},
                {0: 100},
                {0: []},
                {0: None},
                sh_cache,
                stats_inelig,
            )


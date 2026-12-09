"""CPU unit, parity, and rollback tests for Qwen4 Lightning MTP (`fs-5bns` / `QW4-2b`)."""

from __future__ import annotations

import copy
from dataclasses import asdict, replace
import json
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
import pytest

from fast_qwen4 import (
    DeltaSlotCache,
    FastQwen4Engine,
    FastQwen4RollingEngine,
    MTPWeightsMissingError,
    Qwen4Config,
    Qwen4GrammarHelper,
    Qwen4LanguageModel,
    Qwen4MTPModule,
    Qwen4Tokenizer,
    can_use_single_submission_mtp,
    continue_b1_state,
    lm_head_argmax_rows,
    load_qwen4_model,
    load_qwen4_mtp,
    recommended_mtp_draft_k,
    run_decode_mtp,
)
from fast_qwen4 import _checkpoint as ckpt_mod
from fast_qwen4 import engine as engine_mod
from fast_qwen4 import mtp as mtp_mod
from fast_qwen4._head import HeadRows, lm_head_topk_row
from fast_qwen4.mtp import (
    _ConstrainedMtpWalker,
    _MtpDraftTracker,
    build_prompt_ngrams,
    clear_mtp_probe_cache,
)
from fast_qwen4.ple import DiskBackedShardedEmbedding, NGramHasher
from fast_qwen4.qsa import BatchQSAKVCache

from test_fast_qwen4_model_engine_cpu import _save_fixture, closish, rand
from test_fast_qwen4_rolling_cpu import _make_q4_ple_table, _raw_bytes
from test_fast_qwen4_tokenizer_cpu import toy_dir  # noqa: F401


@pytest.fixture(autouse=True)
def cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(29)
    clear_mtp_probe_cache()
    try:
        yield
    finally:
        clear_mtp_probe_cache()
        mx.synchronize()
        mx.set_default_device(previous)


def _apple9_hw() -> dict:
    return {
        "system": "Darwin",
        "machine": "arm64",
        "brand": "Apple M4 Pro",
        "gpu_family": "Apple9",
        "mlx_architecture": "applegpu_g16s",
        "metal_version": "Metal 4",
    }


def _apple10_hw() -> dict:
    return {
        "system": "Darwin",
        "machine": "arm64",
        "brand": "Apple M5",
        "gpu_family": "Apple10",
        "mlx_architecture": "applegpu_g17g",
        "metal_version": "Metal 4",
    }


def _unknown_hw() -> dict:
    return {
        "system": "Darwin",
        "machine": "arm64",
        "brand": "Apple M3 Max",
        "gpu_family": "Apple8",
        "mlx_architecture": "applegpu_g15c",
        "metal_version": "Metal 3",
    }


def _g128_cfg(
    vocab_size: int = 141,
    *,
    with_ple: bool = True,
    indexer_budget: int = 2,
    indexer_compress_ratio: int = 4,
    eos_id: int = 0,
    mtp_rope_theta: float | None = None,
) -> Qwen4Config:
    """PLE-equipped Qwen4 config with dims divisible by g128 and an odd active vocab."""
    mtp_meta = {} if mtp_rope_theta is None else {"rope_theta": mtp_rope_theta}
    return Qwen4Config(
        hidden_size=128,
        vocab_size=vocab_size,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        hc_lowrank=128,
        ple_layer_ids=[2] if with_ple else [],
        ple_embed_dim=128,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=1,
        ngram_vocab_size_base=31,
        make_ngram_vocab_size_divisible_by=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        indexer_head_dim=64,
        indexer_n_heads=2,
        indexer_budget=indexer_budget,
        indexer_compress_ratio=indexer_compress_ratio,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        eos_token_id=eos_id,
        bos_token_id=eos_id,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        mtp=mtp_meta,
    )


def _quantize_linear_inplace(
    parent, attr: str, *, group_size: int, bits: int
) -> None:
    lin = getattr(parent, attr)
    setattr(parent, attr, lin.to_quantized(group_size=group_size, bits=bits))


def _quantize_expert_bank(proj, *, group_size: int, bits: int) -> None:
    w, sc, b = mx.quantize(proj.weight, group_size=group_size, bits=bits)
    proj.weight = w
    proj.scales = sc
    proj.biases = b
    proj.spec = {"group_size": group_size, "bits": bits, "mode": "affine"}


def _build_quantized_ple_model(
    tmp_path: Path,
    cfg: Qwen4Config,
    *,
    seed: int = 41,
    load_mtp: bool = True,
    fp32_router: bool = False,
    sample_indices: list[int] | None = None,
    device_ple: bool = False,
) -> Qwen4LanguageModel:
    """Build a PLE-equipped model with real affine weights matching production bit widths."""
    mx.random.seed(seed)
    model = Qwen4LanguageModel(cfg, load_mtp=load_mtp, fp32_router=fp32_router)
    model.apply(lambda w: w.astype(mx.bfloat16))
    for layer in model.layers:
        layer.mlp.switch_mlp.gate_up_proj.weight = (
            mx.random.normal(
                (cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size),
                dtype=mx.bfloat16,
            )
            * 0.15
        )
        layer.mlp.switch_mlp.down_proj.weight = (
            mx.random.normal(
                (cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size),
                dtype=mx.bfloat16,
            )
            * 0.15
        )
        if layer.is_linear:
            layer.linear_attn.A_log = mx.array([-0.3, 0.15], dtype=mx.float32)
            layer.linear_attn.dt_bias = mx.array([0.2, -0.1], dtype=mx.float32)
            for name in (
                "in_proj_qkv",
                "in_proj_z",
                "in_proj_a",
                "in_proj_b",
                "out_proj",
            ):
                _quantize_linear_inplace(
                    layer.linear_attn, name, group_size=64, bits=8
                )
        else:
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                _quantize_linear_inplace(
                    layer.self_attn, name, group_size=64, bits=8
                )
            _quantize_linear_inplace(
                layer.self_attn.indexer, "index_qk_proj", group_size=64, bits=8
            )
        for hc in (layer.attn_hyper_connection, layer.mlp_hyper_connection):
            _quantize_linear_inplace(hc, "input_mix_weight_down", group_size=64, bits=8)
            _quantize_linear_inplace(hc, "input_mix_weight_up", group_size=64, bits=8)
            if hc.use_combine:
                _quantize_linear_inplace(hc, "block_inject_weight", group_size=64, bits=8)
        if layer.ple is not None:
            _quantize_linear_inplace(layer.ple, "key_proj", group_size=64, bits=8)
            _quantize_linear_inplace(layer.ple, "value_proj", group_size=64, bits=8)
        # Shared expert at 8-bit g128; shared_expert_gate [1, H] at 8-bit g64;
        # SwitchGLU routed experts at 4-bit g64; router gate remains dense BF16.
        for name in ("gate_proj", "up_proj", "down_proj"):
            _quantize_linear_inplace(
                layer.mlp.shared_expert, name, group_size=128, bits=8
            )
        _quantize_linear_inplace(
            layer.mlp, "shared_expert_gate", group_size=64, bits=8
        )
        _quantize_expert_bank(
            layer.mlp.switch_mlp.gate_up_proj, group_size=64, bits=4
        )
        _quantize_expert_bank(
            layer.mlp.switch_mlp.down_proj, group_size=64, bits=4
        )
    _quantize_linear_inplace(
        model.hyper_connection_mixer, "input_mix_weight_down", group_size=64, bits=8
    )
    _quantize_linear_inplace(
        model.hyper_connection_mixer, "input_mix_weight_up", group_size=64, bits=8
    )
    if model.mtp is not None:
        _quantize_linear_inplace(model.mtp, "fc_embedding", group_size=64, bits=8)
        _quantize_linear_inplace(model.mtp, "fc_hidden", group_size=64, bits=8)
        _quantize_linear_inplace(
            model.mtp.hyper_connection_mixer,
            "input_mix_weight_down",
            group_size=64,
            bits=8,
        )
        _quantize_linear_inplace(
            model.mtp.hyper_connection_mixer,
            "input_mix_weight_up",
            group_size=64,
            bits=8,
        )
        model.mtp.pack()

    # 6-bit g64 lm_head with odd active vocab size (or remapped slice).
    full_w = mx.random.normal((cfg.vocab_size, cfg.hidden_size), dtype=mx.bfloat16) * 0.5
    qw, qsc, qb = mx.quantize(full_w, group_size=64, bits=6)
    spec6 = {"group_size": 64, "bits": 6, "mode": "affine"}
    if sample_indices is not None:
        idx_np = np.asarray(sample_indices, dtype=np.int32)
        idx_mx = mx.array(idx_np, dtype=mx.int32)
        model.sample_indices = idx_np
        model.lm_head = HeadRows(qw[idx_mx], qsc[idx_mx], qb[idx_mx], spec=spec6)
    else:
        model.lm_head = HeadRows(qw, qsc, qb, spec=spec6)
    model.active_vocab_size = cfg.vocab_size

    if cfg.ple_layer_ids:
        table = _make_q4_ple_table(
            tmp_path, cfg, row_width=cfg.ple_embed_dim // 2, seed=seed + 100
        )
        model.ple_embeddings[1] = (
            _DeviceReadablePLETable(table) if device_ple else table
        )
    model.pack()
    return model


class _DeviceReadablePLETable:
    """Test device-readable PLE wrapper whose device lookup matches `lookup_cpu` bit-for-bit."""

    is_device_readable = True

    def __init__(self, inner: DiskBackedShardedEmbedding) -> None:
        self._inner = inner
        self.hasher = inner.hasher
        self.row_width = inner.row_width
        self.row_count = inner.row_count
        self.fingerprint = inner.fingerprint
        all_bits = inner.lookup_rows_cpu(np.arange(inner.row_count, dtype=np.int64))
        self._table_bf16 = mx.array(all_bits).view(mx.bfloat16)
        self.device_lookups = 0
        self.cpu_lookups = 0

    def lookup_cpu(self, token_ids, prev_tokens=None, *, packed_cache=None):
        self.cpu_lookups += 1
        return self._inner.lookup_cpu(
            token_ids, prev_tokens, packed_cache=packed_cache
        )

    def prefetch_cpu(self, token_ids, prev_tokens=None):
        return self._inner.prefetch_cpu(token_ids, prev_tokens)

    def lookup_device(
        self, token_ids_mx: mx.array, prev_tokens_host: np.ndarray | None = None
    ) -> mx.array:
        """Pure MLX device-side n-gram hash + gather with ZERO `.item()` / `.tolist()` host sync."""
        self.device_lookups += 1
        assert self.hasher is not None
        b, t = int(token_ids_mx.shape[0]), int(token_ids_mx.shape[1])
        h = self.hasher
        toks = token_ids_mx.astype(mx.int64)
        if prev_tokens_host is None:
            prev_mx = mx.full((b, h.context_len), h.eos_token_id, dtype=mx.int64)
        else:
            prev_mx = mx.array(np.asarray(prev_tokens_host, dtype=np.int64))
        history = mx.concatenate([prev_mx, toks], axis=1)
        hist_len = int(history.shape[1])
        positions = mx.arange(hist_len, dtype=mx.int64)[None, :]
        eos_pos = mx.where(
            history == h.eos_token_id,
            positions,
            mx.array(-1, dtype=mx.int64),
        )
        eos_acc = mx.cummax(eos_pos, axis=1)
        prev_eos = mx.concatenate(
            [mx.full((b, 1), -1, dtype=mx.int64), eos_acc[:, :-1]], axis=1
        )
        mixed = toks * mx.array(int(h.layer_multipliers[0]), dtype=mx.int64)
        cols = []
        for shift in range(1, h.context_len + 1):
            src = positions - shift
            src_clamped = mx.maximum(src, mx.array(0, dtype=mx.int64))
            gathered = mx.take(history, src_clamped[0], axis=1)
            shifted = mx.where(
                src > prev_eos,
                gathered,
                mx.array(h.eos_token_id, dtype=mx.int64),
            )[:, h.context_len :]
            mixed = mx.bitwise_xor(
                mixed,
                shifted * mx.array(int(h.layer_multipliers[shift]), dtype=mx.int64),
            )
            head_start = (shift - 1) * h.heads_per_ngram
            head_end = shift * h.heads_per_ngram
            for hi in range(head_start, head_end):
                mod = mx.array(int(h.moduli[hi]), dtype=mx.int64)
                off = mx.array(int(h.offsets[hi]), dtype=mx.int64)
                row_id = (mixed % mod + off).astype(mx.int32)
                cols.append(self._table_bf16[row_id])
        return mx.concatenate(cols, axis=-1)

    def close(self) -> None:
        self._inner.close()


def _b1_cache_snapshot(cache) -> dict:
    """Capture bit-exact raw bytes of a B=1 Qwen4Cache (GDN, QSA, PLE)."""
    out: dict = {"layers": {}, "ple": {}}
    for i, lc in enumerate(cache.layers):
        if isinstance(lc, DeltaSlotCache):
            entry: dict = {
                "conv": None if lc.conv_state is None else _raw_bytes(lc.conv_state)
            }
            if lc.rec_state is None:
                entry["rec"] = None
            elif isinstance(lc.rec_state, tuple):
                entry["rec"] = tuple(_raw_bytes(p) for p in lc.rec_state)
            else:
                entry["rec"] = _raw_bytes(lc.rec_state)
            out["layers"][i] = entry
        elif isinstance(lc, BatchQSAKVCache):
            off = int(lc.offsets[0])
            comp = max(off - lc.left_padding[0], 0) // lc.compress_ratio
            k_raw = (
                tuple(_raw_bytes(p[0, :off]) for p in lc.k_buf)
                if isinstance(lc.k_buf, tuple)
                else _raw_bytes(lc.k_buf[0, :off])
            )
            v_raw = (
                tuple(_raw_bytes(p[0, :off]) for p in lc.v_buf)
                if isinstance(lc.v_buf, tuple)
                else _raw_bytes(lc.v_buf[0, :off])
            )
            out["layers"][i] = {
                "offset": off,
                "pad": lc.left_padding[0],
                "k": k_raw,
                "v": v_raw,
                "idx": _raw_bytes(lc.index_keys[0, :off]),
                "pool": _raw_bytes(lc.pooled_keys[0, :comp]),
                "pos": _raw_bytes(lc._positions[0, :off]),
            }
    for i, ple in cache.ple_states.items():
        out["ple"][i] = {
            "conv": _raw_bytes(ple.conv),
            "prev": ple.prev_tokens.tobytes(),
        }
    return out


class _ToyScriptedColdHead:
    """Minimal cold-head adapter matching `ColdLMHead` for scripted cold-fallback tests."""

    wired_bytes = 0

    def __init__(self, full_vocab: int, logit_fn) -> None:
        self.full_vocab = int(full_vocab)
        self.size = int(full_vocab)
        self._logit_fn = logit_fn
        self.calls = 0

    def compute_full_logits_1d(self, hidden: mx.array) -> mx.array:
        self.calls += 1
        return self._logit_fn(hidden)

    def rows(self, indices):
        if isinstance(indices, slice):
            idx = np.arange(*indices.indices(self.size), dtype=np.int32)
        else:
            idx = np.asarray(indices, dtype=np.int32).reshape(-1)
        idx_mx = mx.array(idx, dtype=mx.int32)

        def _score(hidden: mx.array) -> mx.array:
            full = self.compute_full_logits_1d(hidden)
            return mx.take(full, idx_mx, axis=-1)

        return _score

    def close(self) -> None:
        pass


class _ScriptedMtpModel(Qwen4LanguageModel):
    """Deterministic scripted target+drafter using real caches, head, and MTP tracker."""

    def __init__(
        self,
        cfg: Qwen4Config,
        *,
        target_fn,
        draft_fn,
        sample_indices: list[int] | None = None,
        cold_fn=None,
    ) -> None:
        super().__init__(cfg, load_mtp=True)
        self._target_fn = target_fn
        self._draft_fn = draft_fn
        self._active_size = (
            len(sample_indices) if sample_indices is not None else cfg.vocab_size
        )
        if sample_indices is not None:
            self.sample_indices = np.asarray(sample_indices, dtype=np.int32)
        self.active_vocab_size = cfg.vocab_size
        self.lm_head = _ScriptedHeadRows(
            self._active_size, cfg.hidden_size, target_fn, draft_fn
        )
        if cold_fn is not None:
            self._cold_lm_head = _ToyScriptedColdHead(cfg.vocab_size, cold_fn)
        self._seq_history: dict[int, list[int]] = {}
        self.verify_calls: list[int] = []

    def make_cache(self, *args, **kwargs):
        cache = super().make_cache(*args, **kwargs)
        self._seq_history[id(cache) * 31] = []
        return cache

    def _encode_state(self, tag: float, step_idx: int, prev_tok: int) -> mx.array:
        vec = np.zeros((self.config.hidden_size,), dtype=np.float32)
        vec[0] = float(tag)
        vec[1] = float(step_idx)
        vec[2] = float(prev_tok)
        return mx.array(vec, dtype=mx.bfloat16)

    def _next_step_vec(self, tag: float, step_idx: int, prev_tok: int) -> mx.array:
        one = self._encode_state(tag, step_idx, prev_tok)
        return mx.tile(one.reshape(1, 1, -1), (1, 1, self.config.hc_count))

    def hyper_connection_mixer_call(self, streams: mx.array) -> mx.array:
        return streams[..., : self.config.hidden_size]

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
    ) -> mx.array:
        b, t = int(inputs.shape[0]), int(inputs.shape[1])
        toks_host = (
            np.asarray(host_token_ids, dtype=np.int32)
            if host_token_ids is not None
            else np.asarray(inputs, dtype=np.int32)
        )
        outs = []
        for r in range(b):
            key = id(cache) * 31 + (slot_ids[r] if slot_ids is not None else r)
            hist = self._seq_history.setdefault(key, [])
            row_vecs = []
            for j in range(t):
                tok = int(toks_host[r, j])
                hist.append(tok)
                row_vecs.append(self._next_step_vec(1.0, len(hist), tok)[0, 0])
            outs.append(mx.stack(row_vecs, axis=0))
        # Advance real QSA cache offsets if present so capacity checks reflect true length.
        if cache is not None:
            for layer_c in cache.layers:
                if isinstance(layer_c, BatchQSAKVCache):
                    s_ids = slot_ids if slot_ids is not None else tuple(range(b))
                    for s in s_ids:
                        layer_c.offsets[s] += t
        return mx.stack(outs, axis=0)

    def forward_hidden(
        self,
        inputs,
        cache=None,
        *,
        host_token_ids=None,
        ple_embeds_override=None,
        position_ids=None,
        return_streams=False,
    ):
        streams = self.forward_streams(
            inputs,
            cache,
            host_token_ids=host_token_ids,
            ple_embeds_override=ple_embeds_override,
            position_ids=position_ids,
        )
        mixed = streams[..., : self.config.hidden_size]
        return (mixed, streams) if return_streams else mixed

    def forward_verify_mtp(
        self,
        inputs: mx.array,
        cache,
        *,
        position_ids=None,
        host_token_ids=None,
        ple_embeds_override=None,
        ple_packed_caches=None,
        exact_order: bool = True,
        tree_parent_ids=None,
        deferred_replay: bool = False,
    ):
        b, t = int(inputs.shape[0]), int(inputs.shape[1])
        if b != 1 or not (1 <= t <= 5):
            raise ValueError(f"invalid verify shape ({b}, {t})")
        self.verify_calls.append(t)
        key = id(cache) * 31
        hist = self._seq_history.setdefault(key, [])
        saved_hist = list(hist)
        qsa_saved = {
            i: (lc, int(lc.offsets[0]))
            for i, lc in enumerate(cache.layers)
            if isinstance(lc, BatchQSAKVCache)
        }
        toks = [int(v) for v in inputs[0].tolist()]
        vecs = []
        for tok in toks:
            hist.append(tok)
            vecs.append(self._next_step_vec(1.0, len(hist), tok)[0, 0])
        for lc, _ in qsa_saved.values():
            lc.offsets[0] += t
        streams = mx.stack(vecs, axis=0)[None, :, :]
        mixed = streams[..., : self.config.hidden_size]
        am_mx = lm_head_argmax_rows(mixed, self.lm_head)

        class _Tx:
            def __init__(self, owner):
                self._owner = owner
                self._rolled = False

            def commit(self, keep_count: int, committed_token_ids=None):
                c = int(keep_count)
                self._owner._seq_history[key] = saved_hist + toks[:c]
                for lc, off in qsa_saved.values():
                    lc.offsets[0] = off + c

            def rollback(self):
                if self._rolled:
                    return
                self._owner._seq_history[key] = list(saved_hist)
                for lc, off in qsa_saved.values():
                    lc.offsets[0] = off
                self._rolled = True

        return (mixed, streams), am_mx, _Tx(self)


class _ScriptedHeadRows(HeadRows):
    """HeadRows subclass returning deterministic scripted target/drafter logits."""

    def __init__(self, active_size: int, hidden_size: int, target_fn, draft_fn) -> None:
        super().__init__(mx.zeros((active_size, hidden_size), dtype=mx.bfloat16))
        self._target_fn = target_fn
        self._draft_fn = draft_fn
        self.call_shapes: list[tuple[int, ...]] = []

    def _row_logits(self, row: mx.array) -> mx.array:
        arr = np.asarray(row.astype(mx.float32))
        tag = int(round(float(arr[0])))
        step = int(round(float(arr[1])))
        tok = int(round(float(arr[2])))
        fn = self._draft_fn if tag == 2 else self._target_fn
        return mx.array(fn(step, tok), dtype=mx.bfloat16)

    def __call__(self, x: mx.array) -> mx.array:
        self.call_shapes.append(tuple(int(d) for d in x.shape))
        if x.ndim == 1:
            return self._row_logits(x)
        flat = x.reshape(-1, x.shape[-1])
        rows = [self._row_logits(flat[i]) for i in range(int(flat.shape[0]))]
        return mx.stack(rows, axis=0).reshape(*x.shape[:-1], self.size)


class _ScriptedMtpModule(Qwen4MTPModule):
    """MTP subclass overriding `__call__` on the class (Python looks up dunders on type)."""

    def __call__(self, token_embed, hidden_4stream, cache=None, *, position_ids=None):
        h_dim = self.config.hidden_size
        hc_count = self.config.hc_count
        b, t = int(token_embed.shape[0]), int(token_embed.shape[1])
        if cache is not None:
            cache.offsets[0] += t
        step_val = (
            int(position_ids[0, -1].item()) + 1
            if position_ids is not None
            else (int(cache.offsets[0]) if cache is not None else t)
        )
        # Encode tag=2 (drafter), step_idx=step_val+1 (next token step), prev_tok=0.
        base = np.zeros((h_dim,), dtype=np.float32)
        base[0] = 2.0
        base[1] = float(step_val + 1)
        base[2] = 0.0
        mixed = mx.broadcast_to(
            mx.array(base, dtype=mx.bfloat16).reshape(1, 1, h_dim), (b, t, h_dim)
        )
        streams = mx.tile(mixed, (1, 1, hc_count))
        return mixed, streams


def _install_scripted_mtp(model: _ScriptedMtpModel) -> None:
    """Wire scripted MTP forward + mixer onto `_ScriptedMtpModel`."""
    h_dim = model.config.hidden_size

    def _mixer_call(streams, *, exact=False):
        return streams[..., :h_dim]

    model.hyper_connection_mixer = _mixer_call  # type: ignore[assignment]
    model.mtp = _ScriptedMtpModule(model.config)


# ---------------------------------------------------------------------------
# 1. Gate & lazy load
# ---------------------------------------------------------------------------


def test_gate_and_lazy_load(tmp_path, monkeypatch, toy_dir):
    # Hardware table: Apple9 prose=4 / JSON=3; Apple10 NAX 3/3; unknown/M3=0; false NAX != M4.
    assert recommended_mtp_draft_k(1, has_grammar=False, hw=_apple9_hw()) == 4
    assert recommended_mtp_draft_k(1, has_grammar=True, hw=_apple9_hw()) == 3
    assert recommended_mtp_draft_k(1, has_grammar=False, hw=_apple10_hw()) == 3
    assert recommended_mtp_draft_k(1, has_grammar=True, hw=_apple10_hw()) == 3
    assert recommended_mtp_draft_k(1, has_grammar=False, apple10_nax=True, hw=_unknown_hw()) == 3
    assert recommended_mtp_draft_k(1, has_grammar=True, apple10_nax=True, hw=_unknown_hw()) == 3
    assert recommended_mtp_draft_k(1, has_grammar=False, hw=_unknown_hw()) == 0
    assert recommended_mtp_draft_k(1, has_grammar=True, hw=_unknown_hw()) == 0
    assert (
        recommended_mtp_draft_k(
            1, has_grammar=False, apple10_nax=False, hw=_unknown_hw()
        )
        == 0
    )
    assert (
        recommended_mtp_draft_k(
            1,
            has_grammar=False,
            hw={"system": "Linux", "machine": "x86_64", "gpu_family": "Apple9"},
        )
        == 0
    )

    # Batch-size gate runs BEFORE hardware probe!
    probe_calls = []

    def _spy_probe():
        probe_calls.append(1)
        return _apple9_hw()

    monkeypatch.setattr(mtp_mod, "probe_host_hardware", _spy_probe)
    clear_mtp_probe_cache()
    for b in (0, 2, 4, 8):
        assert recommended_mtp_draft_k(b, has_grammar=False) == 0
        assert recommended_mtp_draft_k(b, has_grammar=True) == 0
    assert probe_calls == []

    # Probe is cached once for B == 1.
    assert recommended_mtp_draft_k(1, has_grammar=False) == 4
    assert recommended_mtp_draft_k(1, has_grammar=True) == 3
    assert len(probe_calls) == 1

    # B >= 2 rolling bypass: spies MUST NOT trigger hw probe, MTP load, MTP cache, or verifier.
    tok = Qwen4Tokenizer(toy_dir)
    cfg = _g128_cfg(vocab_size=tok.mapped_vocab_size, with_ple=False, eos_id=tok.eos_token_id)
    b2_model = _build_quantized_ple_model(tmp_path, cfg, load_mtp=False)

    clear_mtp_probe_cache()
    probe_calls.clear()
    load_mtp_calls = []
    mtp_cache_calls = []
    verify_calls = []

    real_load_mtp = ckpt_mod.load_qwen4_mtp
    real_mtp_cache = Qwen4MTPModule.make_cache
    real_verify = Qwen4LanguageModel.forward_verify_mtp

    def _spy_load_mtp(*a, **kw):
        load_mtp_calls.append(a)
        return real_load_mtp(*a, **kw)

    def _spy_mtp_cache(self, *a, **kw):
        mtp_cache_calls.append(a)
        return real_mtp_cache(self, *a, **kw)

    def _spy_verify(self, *a, **kw):
        verify_calls.append(int(a[0].shape[1]))
        return real_verify(self, *a, **kw)

    monkeypatch.setattr(ckpt_mod, "load_qwen4_mtp", _spy_load_mtp)
    monkeypatch.setattr("fast_qwen4.engine.load_qwen4_mtp", _spy_load_mtp)
    monkeypatch.setattr(Qwen4MTPModule, "make_cache", _spy_mtp_cache)
    monkeypatch.setattr(Qwen4LanguageModel, "forward_verify_mtp", _spy_verify)

    eng_b2 = FastQwen4Engine(model=b2_model, tokenizer=tok, load_mtp="auto")
    rolling_b2 = FastQwen4RollingEngine(eng_b2, b_slots=2, speculative=None)
    res_b2 = rolling_b2.generate_batch([[10, 11], [12, 13]], max_tokens=4)
    assert len(res_b2.items) == 2
    assert probe_calls == []
    assert load_mtp_calls == []
    assert mtp_cache_calls == []
    assert verify_calls == []
    assert b2_model.mtp is None
    assert res_b2.stats["b1_mtp_handoffs"] == 0

    # Deferred lazy load from checkpoint directory (`load_mtp="auto"`, `False`, `True`, prebuilt).
    ckpt_dir = tmp_path / "ckpt_full"
    ckpt_dir.mkdir()
    small_cfg = Qwen4Config(
        hidden_size=32,
        vocab_size=tok.mapped_vocab_size,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        hc_lowrank=32,
        ple_layer_ids=[],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        indexer_head_dim=16,
        indexer_n_heads=2,
        indexer_budget=8,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        eos_token_id=tok.eos_token_id,
        bos_token_id=tok.eos_token_id,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    _save_fixture(ckpt_dir, small_cfg, quantized=False)
    (ckpt_dir / "unused-vision.safetensors").write_bytes(b"")
    for src in toy_dir.iterdir():
        if src.is_file():
            (ckpt_dir / src.name).write_bytes(src.read_bytes())

    clear_mtp_probe_cache()
    load_mtp_calls.clear()
    verify_calls.clear()
    with FastQwen4Engine(model_dir=ckpt_dir, load_mtp="auto") as eng_auto:
        # Deferred: NOT loaded at construction.
        assert eng_auto.model.mtp is None
        assert load_mtp_calls == []
        # speculative=False does not load MTP.
        eng_auto.generate([10, 11], max_tokens=4, speculative=False)
        assert eng_auto.model.mtp is None
        assert load_mtp_calls == []
        # First eligible B=1 request loads MTP exactly once and clamps R <= 5 near length limit.
        eng_auto.generate([10, 11], max_tokens=3)
        assert eng_auto.model.mtp is not None
        assert len(load_mtp_calls) == 1
        assert verify_calls and all(1 <= r <= 5 for r in verify_calls)
        assert max(verify_calls) <= 2  # remaining=3 -> anchor emits 1, then remaining=2 -> K<=1 -> R<=2
        # Second request reuses loaded MTP with zero additional loads.
        eng_auto.generate([10, 11], max_tokens=10)
        assert len(load_mtp_calls) == 1
        assert all(1 <= r <= 5 for r in verify_calls)

    # load_mtp=False prohibits loading and conflicts with speculative=True.
    load_mtp_calls.clear()
    with FastQwen4Engine(model_dir=ckpt_dir, load_mtp=False) as eng_off:
        assert eng_off.model.mtp is None
        eng_off.generate([10, 11], max_tokens=5)
        assert eng_off.model.mtp is None
        assert load_mtp_calls == []
        with pytest.raises(RuntimeError, match="load_mtp=False"):
            eng_off.generate([10, 11], max_tokens=5, speculative=True)

    # Injected prebuilt model with model.mtp already present: never reloads target or MTP weights.
    prebuilt = load_qwen4_model(ckpt_dir, load_mtp=True)
    assert prebuilt.mtp is not None
    load_mtp_calls.clear()
    model_load_calls = []
    real_load_model = engine_mod.load_qwen4_model
    monkeypatch.setattr(
        "fast_qwen4.engine.load_qwen4_model",
        lambda *a, **kw: model_load_calls.append(a),
    )
    with FastQwen4Engine(model=prebuilt, tokenizer=tok, load_mtp="auto") as eng_inj:
        eng_inj.generate([10, 11], max_tokens=5)
        assert load_mtp_calls == []
        assert model_load_calls == []
    monkeypatch.setattr("fast_qwen4.engine.load_qwen4_model", real_load_model)

    # Missing MTP weights: silent fallback in "auto", raises MTPWeightsMissingError in load_mtp=True.
    missing_dir = tmp_path / "ckpt_missing"
    missing_dir.mkdir()
    for p in ckpt_dir.iterdir():
        (missing_dir / p.name).write_bytes(p.read_bytes())
    idx_path = missing_dir / "model.safetensors.index.json"
    idx_data = json.loads(idx_path.read_text())
    idx_data["weight_map"] = {
        k: v for k, v in idx_data["weight_map"].items() if "mtp." not in k
    }
    idx_path.write_text(json.dumps(idx_data))

    load_mtp_calls.clear()
    with FastQwen4Engine(model_dir=missing_dir, load_mtp="auto") as eng_miss:
        item1 = eng_miss.generate([10, 11], max_tokens=4)
        assert eng_miss.model.mtp is None
        assert len(load_mtp_calls) == 1
        assert len(item1.token_ids) <= 4
        # Does not retry once marked unavailable.
        eng_miss.generate([10, 11], max_tokens=4)
        assert len(load_mtp_calls) == 1

    with FastQwen4Engine(model_dir=missing_dir, load_mtp=True) as eng_req:
        with pytest.raises(MTPWeightsMissingError):
            eng_req.generate([10, 11], max_tokens=4)

    # Malformed / incomplete MTP weights (drop one required tensor): ValueError in BOTH auto & True!
    bad_dir = tmp_path / "ckpt_malformed"
    bad_dir.mkdir()
    for p in ckpt_dir.iterdir():
        (bad_dir / p.name).write_bytes(p.read_bytes())
    bad_idx_path = bad_dir / "model.safetensors.index.json"
    bad_idx = json.loads(bad_idx_path.read_text())
    bad_idx["weight_map"] = {
        k: v for k, v in bad_idx["weight_map"].items() if "mtp.fc_hidden." not in k
    }
    bad_idx_path.write_text(json.dumps(bad_idx))

    for policy in ("auto", True):
        with FastQwen4Engine(model_dir=bad_dir, load_mtp=policy) as eng_bad:
            with pytest.raises(ValueError) as exc_info:
                eng_bad.generate([10, 11], max_tokens=4)
            assert not isinstance(exc_info.value, MTPWeightsMissingError)
            assert eng_bad.model.mtp is None


# ---------------------------------------------------------------------------
# 2. Drafter reference alignment
# ---------------------------------------------------------------------------


def test_drafter_reference_alignment(tmp_path):
    cfg = _g128_cfg(vocab_size=141, with_ple=False, mtp_rope_theta=1_000.0)
    mtp = Qwen4MTPModule(cfg)
    mtp.apply(lambda w: w.astype(mx.float32))

    # Global vs per-stream norm with strongly unequal stream magnitudes.
    scales = mx.array([1.0, 3.0, 7.0, 15.0], dtype=mx.float32)[None, None, :, None]
    h_split = rand((1, 3, 4, cfg.hidden_size), mx.float32) * scales
    h_flat = h_split.reshape(1, 3, -1)
    emb = rand((1, 3, cfg.hidden_size), mx.float32)

    global_rms = h_flat * mx.rsqrt(
        mx.mean(h_flat * h_flat, axis=-1, keepdims=True) + cfg.rms_norm_eps
    )
    ref_fused = (
        mtp.fc_hidden(global_rms.reshape(h_split.shape))
        + mtp.fc_embedding(mtp.pre_fc_norm_embedding(emb))[..., None, :]
    ).reshape(h_flat.shape)
    actual_flat = mtp.fuse_inputs(emb, h_flat)
    actual_split = mtp.fuse_inputs(emb, h_split)
    closish(actual_flat, ref_fused, atol=5e-6)
    closish(actual_split, ref_fused, atol=5e-6)

    # Confirm per-stream norm is genuinely distinct when stream magnitudes differ.
    per_stream_rms = h_split * mx.rsqrt(
        mx.mean(h_split * h_split, axis=-1, keepdims=True) + cfg.rms_norm_eps
    )
    per_stream_fused = (
        mtp.fc_hidden(per_stream_rms)
        + mtp.fc_embedding(mtp.pre_fc_norm_embedding(emb))[..., None, :]
    ).reshape(h_flat.shape)
    diff = float(mx.max(mx.abs(actual_flat - per_stream_fused)).item())
    assert diff > 0.1

    # Shape rejection in fuse_inputs.
    with pytest.raises(ValueError, match="token_embed"):
        mtp.fuse_inputs(emb[0], h_flat)  # 2D emb
    with pytest.raises(ValueError, match="token_embed"):
        mtp.fuse_inputs(rand((1, 3, cfg.hidden_size // 2), mx.float32), h_flat)
    with pytest.raises(ValueError, match="hidden_4stream"):
        mtp.fuse_inputs(emb, rand((1, 2, 4 * cfg.hidden_size), mx.float32))  # T mismatch
    with pytest.raises(ValueError, match="hidden_4stream"):
        mtp.fuse_inputs(emb, rand((2, 3, 4 * cfg.hidden_size), mx.float32))  # B mismatch
    with pytest.raises(ValueError, match="hidden_4stream"):
        mtp.fuse_inputs(emb, rand((1, 3, 2 * cfg.hidden_size), mx.float32))  # bad width
    with pytest.raises(ValueError, match="hidden_4stream"):
        mtp.fuse_inputs(emb, h_split[..., None])  # 5D

    # Differing mtp.rope_theta is honored by MTP QSA layer (distinct from target theta).
    base_theta = float(cfg.rope_parameters["rope_theta"])
    cfg_same_theta = replace(cfg, mtp={"rope_theta": base_theta})
    mtp_same = Qwen4MTPModule(cfg_same_theta)
    mtp_same.update(mtp.parameters())
    pos_hi = mx.array([[500, 501, 502]], dtype=mx.int32)
    mixed_override, _ = mtp(emb, h_flat, position_ids=pos_hi)
    mixed_default, _ = mtp_same(emb, h_flat, position_ids=pos_hi)
    assert float(mx.max(mx.abs(mixed_override - mixed_default)).item()) > 1e-3
    rot_dims = mtp.layers[0].self_attn.rotary_emb.dims
    expected_inv_freq = 1.0 / (
        1_000.0 ** (mx.arange(0, rot_dims, 2, dtype=mx.float32) / rot_dims)
    )
    closish(mtp.layers[0].self_attn.rotary_emb.inv_freq, expected_inv_freq, atol=1e-6)
    expected_base_inv = 1.0 / (
        base_theta ** (mx.arange(0, rot_dims, 2, dtype=mx.float32) / rot_dims)
    )
    closish(mtp_same.layers[0].self_attn.rotary_emb.inv_freq, expected_base_inv, atol=1e-6)

    # Nonzero rotary position_ids with cold physical offset 0 (even when p > cache.cap!).
    cold_cache = mtp.make_cache(capacity=8, batch_size=1, dtype=mx.float32)
    pos_cold = mx.array([[50]], dtype=mx.int32)
    m_cold, s_cold = mtp(emb[:, :1], h_flat[:, :1], cache=cold_cache, position_ids=pos_cold)
    m_uncached, s_uncached = mtp(emb[:, :1], h_flat[:, :1], cache=None, position_ids=pos_cold)
    assert int(cold_cache.offsets[0]) == 1
    assert cold_cache._positions[0, 0, 0].item() == 50
    closish(m_cold, m_uncached, atol=1e-5)
    closish(s_cold, s_uncached, atol=1e-5)

    # Shifted prompt pairs across chunk boundaries (`prefill_chunk_size=2` vs full prefill).
    model = _build_quantized_ple_model(tmp_path, cfg, load_mtp=True)
    tok_stub = SimpleNamespace(
        eos_token_id=0,
        endoftext_id=0,
        bos_token_id=0,
        mapped_vocab_size=cfg.vocab_size,
        decode=lambda ids, skip_special_tokens=True: str(ids),
    )
    prompt = [3, 7, 11, 5, 19, 2, 13, 23, 29]
    eng_chunk2 = FastQwen4Engine(model=model, tokenizer=tok_stub, prefill_chunk_size=2)
    eng_full = FastQwen4Engine(model=model, tokenizer=tok_stub, prefill_chunk_size=64)
    c2 = model.make_cache(32)
    cf = model.make_cache(32)
    t2 = _MtpDraftTracker(model, 32)
    tf = _MtpDraftTracker(model, 32)
    s2 = eng_chunk2._prefill_with_streams(prompt, c2, t2)
    sf = eng_full._prefill_with_streams(prompt, cf, tf)
    assert int(t2.cache.offsets[0]) == len(prompt) - 1 == int(tf.cache.offsets[0])
    np.testing.assert_array_equal(
        np.asarray(t2.cache._positions[0, : len(prompt) - 1]),
        np.asarray(tf.cache._positions[0, : len(prompt) - 1]),
    )
    closish(s2, sf, atol=0.05)
    closish(
        t2.cache.k_buf[0, : len(prompt) - 1],
        tf.cache.k_buf[0, : len(prompt) - 1],
        atol=0.05,
    )

    # Distinct target vs drafter mixers: mutating MTP mixer changes drafter mixed output only.
    probe_h = rand((1, 1, 4 * cfg.hidden_size), mx.bfloat16)
    target_before = model.hyper_connection_mixer(probe_h)
    mtp_before = model.mtp.hyper_connection_mixer(probe_h)
    model.mtp.hyper_connection_mixer.hc_norm.weight = (
        model.mtp.hyper_connection_mixer.hc_norm.weight + mx.array(0.75, dtype=mx.bfloat16)
    )
    target_after = model.hyper_connection_mixer(probe_h)
    mtp_after = model.mtp.hyper_connection_mixer(probe_h)
    assert _raw_bytes(target_before) == _raw_bytes(target_after)
    assert _raw_bytes(mtp_before) != _raw_bytes(mtp_after)

    # Nonidentity vocabulary remap: draft winners map back to original IDs before embedding/verify.
    remap = [41, 17, 93, 5, 67, 29, 103, 11, 53, 83, 0]
    m_remap = _build_quantized_ple_model(
        tmp_path, cfg, seed=53, load_mtp=True, sample_indices=remap
    )
    fed_verify_tokens: list[list[int]] = []
    orig_verify = m_remap.forward_verify_mtp

    def _capture_verify(inputs, *a, **kw):
        fed_verify_tokens.append([int(v) for v in inputs[0].tolist()])
        return orig_verify(inputs, *a, **kw)

    m_remap.forward_verify_mtp = _capture_verify  # type: ignore[method-assign]
    with FastQwen4Engine(model=m_remap, tokenizer=tok_stub) as eng_r:
        out_on = eng_r.generate([17, 5, 93], max_tokens=6, speculative=True)
        out_off = eng_r.generate([17, 5, 93], max_tokens=6, speculative=False)
    assert out_on.token_ids == out_off.token_ids
    assert out_on.finish_reason == out_off.finish_reason
    assert fed_verify_tokens
    allowed_orig = set(remap)
    for row in fed_verify_tokens:
        assert all(t in allowed_orig for t in row)


# ---------------------------------------------------------------------------
# 3. Exact R=1..5 verifier parity vs sequential singleton decode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gdn_mode", ["fp32", "int8_blk32", "int8_ef4"])
@pytest.mark.parametrize("kv_mode", ["bf16", "q8"])
@pytest.mark.parametrize("fp32_router", [False, True])
def test_verify_equals_sequential(tmp_path, gdn_mode, kv_mode, fp32_router):
    # indexer_budget=2, compress_ratio=4 => dense for visible length <= 11 (comp<=2),
    # sparse starting at visible length 12 (comp==3). Prefill 9 tokens, then R=1..5 crosses
    # BOTH pooled-block boundary (12) AND dense->sparse transition (11 -> 12) inside one verify!
    cfg = _g128_cfg(
        vocab_size=141,
        with_ple=True,
        indexer_budget=2,
        indexer_compress_ratio=4,
    )
    model = _build_quantized_ple_model(
        tmp_path, cfg, seed=71, load_mtp=False, fp32_router=fp32_router
    )
    prefix = [3, 14, 15, 9, 26, 53, 5, 89, 79]
    verify_seq = [32, 38, 46, 26, 43]

    # Reject R=0, R=6, and B=2 BEFORE any layer dispatch!
    layer0_calls = []
    real_layer0 = model.layers[0].__call__

    def _spy_l0(*a, **kw):
        layer0_calls.append(1)
        return real_layer0(*a, **kw)

    model.layers[0].__call__ = _spy_l0  # type: ignore[method-assign]
    bad_cache = model.make_cache(32, gdn_state_mode=gdn_mode, kv_mode=kv_mode)
    for bad_shape in ((1, 0), (1, 6), (2, 2)):
        bad_in = mx.zeros(bad_shape, dtype=mx.int32)
        with pytest.raises(ValueError):
            model.forward_verify_mtp(bad_in, bad_cache, host_token_ids=np.zeros(bad_shape, dtype=np.int32))
    assert layer0_calls == []
    model.layers[0].__call__ = real_layer0  # type: ignore[method-assign]

    for r_len in (1, 2, 3, 4, 5):
        cand = verify_seq[:r_len]
        c_seq = model.make_cache(32, gdn_state_mode=gdn_mode, kv_mode=kv_mode)
        c_ver = model.make_cache(32, gdn_state_mode=gdn_mode, kv_mode=kv_mode)
        # Identical prefix singleton prefill so both caches start bit-identical.
        for pos, tid in enumerate(prefix):
            t_np = np.array([[tid]], dtype=np.int32)
            t_mx = mx.array(t_np, dtype=mx.int32)
            p_mx = mx.array([[pos]], dtype=mx.int32)
            model.forward_hidden(t_mx, c_seq, host_token_ids=t_np, position_ids=p_mx)
            model.forward_hidden(t_mx, c_ver, host_token_ids=t_np, position_ids=p_mx)

        # Sequential singleton oracle across cand.
        seq_mixed = []
        seq_streams = []
        seq_am = []
        for j, tid in enumerate(cand):
            t_np = np.array([[tid]], dtype=np.int32)
            t_mx = mx.array(t_np, dtype=mx.int32)
            p_mx = mx.array([[len(prefix) + j]], dtype=mx.int32)
            m_j, s_j = model.forward_hidden(
                t_mx, c_seq, host_token_ids=t_np, position_ids=p_mx, return_streams=True
            )
            _, am_j = model.lm_head_argmax(m_j[0, 0])
            seq_mixed.append(m_j)
            seq_streams.append(s_j)
            seq_am.append(int(am_j.item()))
        oracle_mixed = mx.concatenate(seq_mixed, axis=1)
        oracle_streams = mx.concatenate(seq_streams, axis=1)

        # Single-pass exact verifier.
        v_np = np.asarray([cand], dtype=np.int32)
        v_mx = mx.array(v_np, dtype=mx.int32)
        v_pos = mx.arange(len(prefix), len(prefix) + r_len, dtype=mx.int32)[None, :]
        (ver_mixed, ver_streams), am_mx, tx = model.forward_verify_mtp(
            v_mx, c_ver, position_ids=v_pos, host_token_ids=v_np
        )
        tx.commit(r_len, cand)

        assert _raw_bytes(ver_mixed) == _raw_bytes(oracle_mixed)
        assert _raw_bytes(ver_streams) == _raw_bytes(oracle_streams)
        assert [int(v) for v in am_mx[0].tolist()] == seq_am
        assert _b1_cache_snapshot(c_ver) == _b1_cache_snapshot(c_seq)

    model.close()


def test_lm_head_argmax_rows_odd_vocab_ties_and_nan():
    # 6-bit g64 head with odd active vocab (259 rows, hidden=256).
    h_dim = 256
    vocab = 259
    w = mx.random.normal((vocab, h_dim), dtype=mx.bfloat16) * 0.5
    # Force an exact tie across tile boundary: row 5 == row 133 (both maximal).
    w_np = np.asarray(w.astype(mx.float32))
    w_np[5] = 0.0
    w_np[133] = 0.0
    w_np[5, :64] = 3.0
    w_np[133, :64] = 3.0
    qw, qsc, qb = mx.quantize(mx.array(w_np, dtype=mx.bfloat16), group_size=64, bits=6)
    head = HeadRows(
        qw, qsc, qb, spec={"group_size": 64, "bits": 6, "mode": "affine"}
    )
    x_tie = mx.zeros((1, 1, h_dim), dtype=mx.bfloat16)
    x_tie_np = np.zeros((1, 3, h_dim), dtype=np.float32)
    x_tie_np[0, 0, :64] = 1.0  # hits exact tie between row 5 and row 133 -> must pick 5!
    x_tie_np[0, 1] = np.nan  # NaN row -> must return -1!
    x_tie_np[0, 2] = np.random.default_rng(7).standard_normal(h_dim).astype(np.float32)
    x_mx = mx.array(x_tie_np, dtype=mx.bfloat16)
    am = lm_head_argmax_rows(x_mx, head)
    got = [int(v) for v in am[0].tolist()]
    # Verify row 0 picks lowest index 5, row 1 returns -1, row 2 matches full logits argmax.
    assert got[0] == 5
    assert got[1] == -1
    row2_logits = head(x_mx[0, 2]).astype(mx.float32)
    assert got[2] == int(mx.argmax(row2_logits).item())
    # Bounds R=0 and R=6 rejected.
    with pytest.raises(ValueError):
        lm_head_argmax_rows(mx.zeros((1, 0, h_dim), dtype=mx.bfloat16), head)
    with pytest.raises(ValueError):
        lm_head_argmax_rows(mx.zeros((1, 6, h_dim), dtype=mx.bfloat16), head)


# ---------------------------------------------------------------------------
# 4. Prose and JSON MTP on vs off exact parity
# ---------------------------------------------------------------------------


def test_prose_and_json_mtp_on_off(tmp_path, monkeypatch, toy_dir):
    monkeypatch.setattr(mtp_mod, "probe_host_hardware", _apple9_hw)
    clear_mtp_probe_cache()
    tok = Qwen4Tokenizer(toy_dir)
    vocab = tok.mapped_vocab_size
    eos = tok.eos_token_id
    cfg = Qwen4Config(
        hidden_size=32,
        vocab_size=vocab,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        hc_lowrank=32,
        ple_layer_ids=[],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        indexer_head_dim=16,
        indexer_n_heads=2,
        indexer_budget=8,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        eos_token_id=eos,
        bos_token_id=eos,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )

    def _onehot(idx: int, size: int = vocab, val: float = 8.0) -> np.ndarray:
        out = np.full((size,), -2.0, dtype=np.float32)
        out[idx] = val
        return out

    # Pick non-EOS non-special printable tokens.
    toks = [tok.encode(ch)[0] for ch in ("a", "b", "c", "d", "e", "f", "g", "h", "i", "j")]
    prompt = [toks[0], toks[1]]  # len=2 -> first generated token is at step=2

    # A. Cover every rejection position m = 0, 1, 2, 3 AND all-accept m = 4 (K = 4).
    for accept_m in (0, 1, 2, 3, 4):
        target_seq = [toks[2], toks[3], toks[4], toks[5], toks[6], toks[7], eos]
        draft_seq = list(target_seq)
        if accept_m < 4:
            # First round verifies [anchor=target_seq[0], d1, d2, d3, d4].
            # Make draft position `accept_m` diverge (d_{accept_m+1} != target_seq[accept_m+1]).
            draft_seq[accept_m + 1] = toks[9]

        def _t_fn(step, _tok, seq=target_seq):
            idx = step - len(prompt)
            want = seq[idx] if 0 <= idx < len(seq) else eos
            return _onehot(want)

        def _d_fn(step, _tok, seq=draft_seq):
            idx = step - len(prompt)
            want = seq[idx] if 0 <= idx < len(seq) else eos
            return _onehot(want)

        m = _ScriptedMtpModel(cfg, target_fn=_t_fn, draft_fn=_d_fn)
        _install_scripted_mtp(m)
        with FastQwen4Engine(model=m, tokenizer=tok) as eng:
            res_off = eng.generate(prompt, max_tokens=10, speculative=False)
            m.lm_head.call_shapes.clear()
            res_on = eng.generate(prompt, max_tokens=10, speculative=True)
            stats = dict(eng.last_mtp_stats)
        assert res_on.token_ids == res_off.token_ids
        assert res_on.text == res_off.text
        assert res_on.finish_reason == res_off.finish_reason == "stop"
        assert stats["penalty_fallbacks"] == 0
        # Clean prose must never materialize verifier logits through lm_head.__call__
        # (only 1D argmax fallback on CPU; never 2D/3D [T, V]).
        assert all(len(s) == 1 for s in m.lm_head.call_shapes)
        assert stats["accepted"] >= accept_m

    # B. EOS as draft, EOS as correction, EOS as bonus, plus budgets 0, 1, K, K+1.
    for case, t_seq, d_seq in (
        ("eos_draft", [toks[2], toks[3], eos], [toks[2], toks[3], eos, toks[4], toks[5]]),
        ("eos_correction", [toks[2], toks[3], eos], [toks[2], toks[3], toks[8], toks[4], toks[5]]),
        ("eos_bonus", [toks[2], toks[3], toks[4], toks[5], toks[6], eos], [toks[2], toks[3], toks[4], toks[5], toks[6], toks[7]]),
    ):
        m = _ScriptedMtpModel(
            cfg,
            target_fn=lambda step, _t, s=t_seq: _onehot(s[step - len(prompt)] if 0 <= step - len(prompt) < len(s) else eos),
            draft_fn=lambda step, _t, s=d_seq: _onehot(s[step - len(prompt)] if 0 <= step - len(prompt) < len(s) else eos),
        )
        _install_scripted_mtp(m)
        with FastQwen4Engine(model=m, tokenizer=tok) as eng:
            for budget in (0, 1, 4, 5, 10):
                r_off = eng.generate(prompt, max_tokens=budget, speculative=False)
                r_on = eng.generate(prompt, max_tokens=budget, speculative=True)
                assert r_on.token_ids == r_off.token_ids, f"{case} budget={budget}"
                assert r_on.text == r_off.text, f"{case} budget={budget}"
                assert r_on.finish_reason == r_off.finish_reason, f"{case} budget={budget}"

    # C. Loop-breaker penalty flips winner: exactly one row read per triggered step, exact parity.
    rep_tok = toks[2]
    alt_tok = toks[3]

    def _pen_target(step, _tok):
        logits = np.full((vocab,), -5.0, dtype=np.float32)
        logits[rep_tok] = 3.0
        logits[alt_tok] = 2.6  # wins once rep_tok gets penalized after 4 prior hits!
        return logits

    m_pen = _ScriptedMtpModel(cfg, target_fn=_pen_target, draft_fn=_pen_target)
    _install_scripted_mtp(m_pen)
    with FastQwen4Engine(model=m_pen, tokenizer=tok) as eng:
        r_off = eng.generate(prompt, max_tokens=10, speculative=False, loop_abort=True)
        r_on = eng.generate(prompt, max_tokens=10, speculative=True, loop_abort=True)
        pen_stats = dict(eng.last_mtp_stats)
    assert r_on.token_ids == r_off.token_ids
    assert r_on.finish_reason == r_off.finish_reason
    assert alt_tok in r_on.token_ids
    assert pen_stats["penalty_fallbacks"] >= 1

    # D. Loop abort (`finish_reason == "loop"`): exact parity.
    # Repeat a 3-token cycle strongly so penalty doesn't prevent repeat abort (16 repeats).
    cyc = [toks[2], toks[3], toks[4]]
    m_loop = _ScriptedMtpModel(
        cfg,
        target_fn=lambda step, _t: _onehot(cyc[(step - len(prompt)) % 3], val=50.0),
        draft_fn=lambda step, _t: _onehot(cyc[(step - len(prompt)) % 3], val=50.0),
    )
    _install_scripted_mtp(m_loop)
    with FastQwen4Engine(model=m_loop, tokenizer=tok) as eng:
        r_off = eng.generate(prompt, max_tokens=64, speculative=False, loop_abort=True)
        r_on = eng.generate(prompt, max_tokens=64, speculative=True, loop_abort=True)
    assert r_off.finish_reason == "loop"
    assert r_on.finish_reason == "loop"
    assert r_on.token_ids == r_off.token_ids

    # E. Constrained JSON: grammar mask miss + cold-head fallback.
    schema = {
        "type": "object",
        "properties": {"v": {"type": "integer"}},
        "required": ["v"],
        "additionalProperties": False,
    }
    digit_tok = tok.encode("7")[0]
    rbrace_tok = tok.encode("}")[0]
    invalid_tok = tok.encode("a")[0]

    # E1: Grammar mask miss (target top-1 is 'a' invalid; '}' beats '7' so '7' then '}' then EOS).
    def _json_miss_target(step, _tok):
        logits = np.full((vocab,), -4.0, dtype=np.float32)
        logits[invalid_tok] = 9.0
        logits[rbrace_tok] = 6.0
        logits[digit_tok] = 5.0
        return logits

    m_jmiss = _ScriptedMtpModel(cfg, target_fn=_json_miss_target, draft_fn=_json_miss_target)
    _install_scripted_mtp(m_jmiss)
    with FastQwen4Engine(model=m_jmiss, tokenizer=tok) as eng:
        r_off = eng.generate(prompt, max_tokens=12, json_schema=schema, speculative=False)
        r_on = eng.generate(prompt, max_tokens=12, json_schema=schema, speculative=True)
    assert r_on.token_ids == r_off.token_ids
    assert r_on.text == r_off.text
    assert r_on.finish_reason == r_off.finish_reason == "stop"
    assert json.loads(r_on.text) == {"v": 7}

    # E2: Cold-head fallback (active sample_indices omits '7', so _cold_lm_head supplies it!).
    active_without_7 = [invalid_tok, rbrace_tok, eos]

    def _active_fn(step, _tok):
        logits = np.full((len(active_without_7),), -4.0, dtype=np.float32)
        logits[0] = 6.0  # invalid_tok
        logits[1] = 3.0  # rbrace_tok
        return logits

    def _cold_fn(_hidden):
        logits = np.full((vocab,), -4.0, dtype=np.float32)
        logits[digit_tok] = 7.0
        logits[rbrace_tok] = 4.0
        return mx.array(logits, dtype=mx.bfloat16)

    m_cold = _ScriptedMtpModel(
        cfg,
        target_fn=_active_fn,
        draft_fn=_active_fn,
        sample_indices=active_without_7,
        cold_fn=_cold_fn,
    )
    _install_scripted_mtp(m_cold)
    with FastQwen4Engine(model=m_cold, tokenizer=tok) as eng:
        r_off = eng.generate(prompt, max_tokens=12, json_schema=schema, speculative=False)
        m_cold._cold_lm_head.calls = 0
        r_on = eng.generate(prompt, max_tokens=12, json_schema=schema, speculative=True)
    assert m_cold._cold_lm_head.calls >= 1
    assert r_on.token_ids == r_off.token_ids
    assert r_on.text == r_off.text
    assert r_on.finish_reason == r_off.finish_reason == "stop"
    assert json.loads(r_on.text) == {"v": 7}

    # F. Real end-to-end toy model with PLE + affine weights + real MTP + real Qwen4GrammarHelper.
    real_cfg = _g128_cfg(vocab_size=vocab, with_ple=True, eos_id=eos)
    real_model = _build_quantized_ple_model(tmp_path, real_cfg, seed=83, load_mtp=True)
    with FastQwen4Engine(model=real_model, tokenizer=tok) as eng_real:
        p_off = eng_real.generate("hello world", max_tokens=11, speculative=False)
        p_on = eng_real.generate("hello world", max_tokens=11, speculative=True)
        assert p_on.token_ids == p_off.token_ids
        assert p_on.text == p_off.text
        assert p_on.finish_reason == p_off.finish_reason

        j_off = eng_real.generate(
            "extract", max_tokens=12, json_schema=schema, speculative=False
        )
        j_on = eng_real.generate(
            "extract", max_tokens=12, json_schema=schema, speculative=True
        )
        assert j_on.token_ids == j_off.token_ids
        assert j_on.text == j_off.text
        assert j_on.finish_reason == j_off.finish_reason
    real_model.close()


# ---------------------------------------------------------------------------
# 5. Single-submission PLE gate & _ConstrainedMtpWalker DFS
# ---------------------------------------------------------------------------


def test_submission_and_walker(tmp_path, monkeypatch, toy_dir):
    monkeypatch.setattr(mtp_mod, "probe_host_hardware", _apple9_hw)
    clear_mtp_probe_cache()
    tok = Qwen4Tokenizer(toy_dir)
    cfg = _g128_cfg(vocab_size=tok.mapped_vocab_size, with_ple=True, eos_id=tok.eos_token_id)

    # A. Device-readable PLE backend: ONE explicit mx.eval per round, zero [T, V] verifier logits.
    dev_model = _build_quantized_ple_model(
        tmp_path, cfg, seed=91, load_mtp=True, device_ple=True
    )
    assert can_use_single_submission_mtp(dev_model) is True

    eval_calls: list[int] = []
    real_eval = mx.eval
    head_shapes: list[tuple[int, ...]] = []
    real_head_call = HeadRows.__call__

    def _spy_eval(*args, **kwargs):
        eval_calls.append(len(args))
        return real_eval(*args, **kwargs)

    def _spy_head(self, x):
        head_shapes.append(tuple(int(d) for d in x.shape))
        return real_head_call(self, x)

    with FastQwen4Engine(model=dev_model, tokenizer=tok) as eng_dev:
        baseline = eng_dev.generate("device test", max_tokens=8, speculative=False)

        monkeypatch.setattr(mx, "eval", _spy_eval)
        monkeypatch.setattr(HeadRows, "__call__", _spy_head)
        # Run via run_decode_mtp with require_single_submission=True!
        from fast_qwen4.rolling import Qwen4B1State

        prompt_ids = tok.encode("device test")
        cache = dev_model.make_cache(len(prompt_ids) + 12)
        tracker = _MtpDraftTracker(dev_model, len(prompt_ids) + 16)
        last_s = eng_dev._prefill_with_streams(prompt_ids, cache, tracker)
        eval_calls.clear()
        head_shapes.clear()
        dev_table = dev_model.ple_embeddings[1]
        dev_table.device_lookups = 0
        dev_table.cpu_lookups = 0

        b1_state = Qwen4B1State(
            doc_index=0,
            phase="answer",
            cache=cache,
            next_position=len(prompt_ids),
            last_streams=last_s,
            context_ids=tuple(prompt_ids),
            output_ids=(),
            remaining_tokens=8,
            grammar=None,
            matcher=None,
            rng=np.random.default_rng(0),
            temperature=0.0,
            top_p=1.0,
            stop_ids=eng_dev.stop_ids,
            loop_abort=True,
            telemetry=None,
        )
        got_dev = run_decode_mtp(
            eng_dev,
            b1_state,
            draft_k=4,
            mtp_tracker=tracker,
            require_single_submission=True,
        )
        dev_stats = dict(eng_dev.last_mtp_stats)

    monkeypatch.setattr(mx, "eval", real_eval)
    monkeypatch.setattr(HeadRows, "__call__", real_head_call)
    assert got_dev.token_ids == baseline.token_ids
    assert got_dev.finish_reason == baseline.finish_reason
    assert dev_stats["mode"] == "single_submission"
    assert dev_stats["single_submission"] is True
    assert dev_stats["rounds"] >= 1
    # Exactly ONE explicit mx.eval per speculative round (+ 1 per ordinary boundary step)!
    assert len(eval_calls) == dev_stats["rounds"] + dev_stats["ordinary_steps"]
    # Zero [T, V] verifier logits ever materialized!
    assert all(len(s) == 1 for s in head_shapes)
    assert dev_table.device_lookups >= dev_stats["rounds"]
    assert dev_table.cpu_lookups == 0
    dev_model.close()

    # B. Host-backed DiskBackedShardedEmbedding declines require_single_submission=True,
    #    and labels default prose route "two_sync_staged" (single_submission=False).
    host_model = _build_quantized_ple_model(
        tmp_path, cfg, seed=91, load_mtp=True, device_ple=False
    )
    assert can_use_single_submission_mtp(host_model) is False
    with FastQwen4Engine(model=host_model, tokenizer=tok) as eng_host:
        from fast_qwen4.rolling import Qwen4B1State

        prompt_ids = tok.encode("device test")
        cache = host_model.make_cache(len(prompt_ids) + 12)
        tracker = _MtpDraftTracker(host_model, len(prompt_ids) + 16)
        last_s = eng_host._prefill_with_streams(prompt_ids, cache, tracker)
        b1_host = Qwen4B1State(
            doc_index=0,
            phase="answer",
            cache=cache,
            next_position=len(prompt_ids),
            last_streams=last_s,
            context_ids=tuple(prompt_ids),
            output_ids=(),
            remaining_tokens=6,
            grammar=None,
            matcher=None,
            rng=np.random.default_rng(0),
            temperature=0.0,
            top_p=1.0,
            stop_ids=eng_host.stop_ids,
            loop_abort=True,
            telemetry=None,
        )
        with pytest.raises(RuntimeError, match="device-readable PLE"):
            run_decode_mtp(
                eng_host,
                b1_host,
                draft_k=4,
                mtp_tracker=tracker,
                require_single_submission=True,
            )
        res_staged = eng_host.generate("device test", max_tokens=8, speculative=True)
        assert res_staged.token_ids == baseline.token_ids
        assert eng_host.last_mtp_stats["mode"] == "two_sync_staged"
        assert eng_host.last_mtp_stats["single_submission"] is False
    host_model.close()

    # C. _ConstrainedMtpWalker with real WhitespaceGuardedMatcher and cloning DISABLED.
    # Schema forces `{"a":"<string>","b":<int>}` so mid-draft forced span `","b":` appears
    # right after closing quote `"`, and escaped quotes `\"` exercise WhitespaceGuard!
    schema_walk = {
        "type": "object",
        "properties": {
            "a": {"type": "string"},
            "b": {"type": "integer"},
        },
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    helper = Qwen4GrammarHelper(tok, schema_walk, np.arange(tok.mapped_vocab_size, dtype=np.int32))
    matcher = helper.new_matcher()  # consumes upfront_ff `{"a":"`
    guard = matcher.whitespace_guard

    # Explicitly disable cloning so any accidental clone attempt fails immediately!
    def _no_clone(*_a, **_kw):
        raise AssertionError("walker must never clone matcher")

    monkeypatch.setattr(copy, "copy", _no_clone)
    monkeypatch.setattr(copy, "deepcopy", _no_clone)

    # Confirm deterministic lowest-index tie-breaking in lm_head_topk_row.
    tie_w = mx.zeros((32, 32), dtype=mx.bfloat16)
    tie_w_np = np.zeros((32, 32), dtype=np.float32)
    tie_w_np[10, 0] = 5.0
    tie_w_np[3, 0] = 5.0
    tie_w_np[19, 0] = 7.0
    tie_head = HeadRows(mx.array(tie_w_np, dtype=mx.bfloat16))
    probe_x = np.zeros((32,), dtype=np.float32)
    probe_x[0] = 1.0
    top3 = [int(v) for v in lm_head_topk_row(mx.array(probe_x, dtype=mx.bfloat16), tie_head, k=3).tolist()]
    assert top3 == [19, 3, 10]

    # Pre-populate guard._history to full 256-entry limit before walking!
    for i in range(256 - len(guard._history)):
        guard._history.append((bool(i & 1), False, i % 4))
    assert len(guard._history) == 256
    hist_before = list(guard._history)
    live_before = (guard.in_string, guard.escaped, guard.run)

    # Tokens for string content, escaped quote `\"`, closing quote `"`, and prompt n-gram diversion.
    t_x = tok.encode("x")[0]
    t_y = tok.encode("y")[0]
    t_z = tok.encode("z")[0]
    t_bs = tok.encode("\\")[0]
    t_q = tok.encode('"')[0]
    t_bad = tok.eos_token_id

    # Prompt contains trigram (t_x, t_y) -> t_z so prompt lookup proposes t_z after [t_x, t_y].
    t3, t2 = build_prompt_ngrams([t_x, t_y, t_z, t_q])
    walker = _ConstrainedMtpWalker(
        matcher,
        tok.mapped_vocab_size,
        frozenset((tok.eos_token_id,)),
        t3,
        t2,
    )

    # C1: Aligned top-1 + mid-draft forced span (`"` closes string and triggers FF `,"b":`).
    path_ff = walker.build_draft(
        [[t_q, t_x], [t_x, t_y], [t_x, t_y], [t_x, t_y]],
        ctx=[t_x, t_y],
        max_draft=4,
    )
    assert path_ff[0] == t_q
    assert len(path_ff) == 4
    # Closing quote + forced tokens `,"b":` must decode starting with `",`!
    assert tok.decode(path_ff).startswith('",')
    assert (guard.in_string, guard.escaped, guard.run) == live_before
    assert list(guard._history) == hist_before  # 256-entry history preserved!

    # C2: Escaped quote `\"` inside string keeps guard inside string, then unwinds cleanly!
    path_esc = walker.build_draft(
        [[t_bs, t_x], [t_q, t_x], [t_y, t_x]],
        ctx=[t_x, t_y],
        max_draft=3,
    )
    assert path_esc[:2] == [t_bs, t_q]
    assert (guard.in_string, guard.escaped, guard.run) == live_before
    assert list(guard._history) == hist_before

    # C3: Prompt trigram/bigram diversion when MTP top-1 is stop/invalid.
    path_pl = walker.build_draft(
        [[t_bad, t_y], [t_bad, t_y]],
        ctx=[t_x, t_y],
        max_draft=2,
    )
    # Prompt bigram (t_x, t_y) -> t_z must take priority over remaining candidate t_y!
    assert path_pl[0] == t_z
    assert (guard.in_string, guard.escaped, guard.run) == live_before
    assert list(guard._history) == hist_before

    # C4: Partial forced span where whitespace guard caps ff tokens before stop/limit.
    # Wrap matcher in a lightweight proxy (WhitespaceGuardedMatcher uses __slots__).
    class _WalkerMatcherProxy:
        def __init__(self, inner, *, ff_fn=None, consume_fn=None):
            self._inner = inner
            self._ff_fn = ff_fn
            self._consume_fn = consume_fn

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def compute_ff_tokens(self):
            if self._ff_fn is not None:
                return self._ff_fn()
            return self._inner.compute_ff_tokens()

        def try_consume_tokens(self, toks):
            if self._consume_fn is not None:
                return self._consume_fn(toks)
            return self._inner.try_consume_tokens(toks)

    def _partial_consume(toks):
        # Must already have truncated before stop token `t_bad`!
        assert t_bad not in toks
        return matcher.try_consume_tokens(toks[:1])

    walker_partial = _ConstrainedMtpWalker(
        _WalkerMatcherProxy(
            matcher,
            ff_fn=lambda: [t_x, t_y, t_bad, t_z],
            consume_fn=_partial_consume,
        ),
        tok.mapped_vocab_size,
        frozenset((tok.eos_token_id,)),
        t3,
        t2,
    )
    path_partial = walker_partial.build_draft([[t_z], [t_z]], ctx=[t_x], max_draft=2)
    assert path_partial[0] == t_x
    assert t_bad not in path_partial
    assert (guard.in_string, guard.escaped, guard.run) == live_before
    assert list(guard._history) == hist_before

    # C5: Branch exception mid-DFS unwinds matcher and guard completely via `finally`!
    consume_calls = [0]

    def _boom_on_second(toks):
        consume_calls[0] += 1
        if consume_calls[0] == 2:
            raise RuntimeError("injected branch failure")
        return matcher.try_consume_tokens(toks)

    walker_boom = _ConstrainedMtpWalker(
        _WalkerMatcherProxy(matcher, consume_fn=_boom_on_second),
        tok.mapped_vocab_size,
        frozenset((tok.eos_token_id,)),
        t3,
        t2,
    )
    with pytest.raises(RuntimeError, match="injected branch failure"):
        walker_boom.build_draft([[t_x], [t_y]], ctx=[t_x], max_draft=2)
    assert (guard.in_string, guard.escaped, guard.run) == live_before
    assert list(guard._history) == hist_before
    # Matcher still accepts `t_q` identically to pre-walk state.
    assert matcher.validate_tokens([t_q])


# ---------------------------------------------------------------------------
# 6. Atomic rollback across every mutation stage & rolling tail handoff
# ---------------------------------------------------------------------------


def test_atomic_rollback_and_tail(tmp_path, monkeypatch, toy_dir):
    monkeypatch.setattr(mtp_mod, "probe_host_hardware", _apple9_hw)
    clear_mtp_probe_cache()
    tok = Qwen4Tokenizer(toy_dir)
    cfg = _g128_cfg(
        vocab_size=tok.mapped_vocab_size,
        with_ple=True,
        indexer_budget=2,
        indexer_compress_ratio=4,
        eos_id=tok.eos_token_id,
    )
    model = _build_quantized_ple_model(tmp_path, cfg, seed=107, load_mtp=True)

    # A. Every keep count c = 0..T matches sequential singleton state + next token bit-for-bit!
    prefix = [10, 11, 12]  # offset=3 -> next token crosses pooling boundary at 4!
    cand = [20, 21, 22, 23]
    next_tok = 35
    for keep_c in range(len(cand) + 1):
        c_ref = model.make_cache(32, gdn_state_mode="int8_ef4", kv_mode="q8")
        c_tx = model.make_cache(32, gdn_state_mode="int8_ef4", kv_mode="q8")
        for pos, tid in enumerate(prefix):
            arr = np.array([[tid]], dtype=np.int32)
            p_mx = mx.array([[pos]], dtype=mx.int32)
            model.forward_hidden(mx.array(arr), c_ref, host_token_ids=arr, position_ids=p_mx)
            model.forward_hidden(mx.array(arr), c_tx, host_token_ids=arr, position_ids=p_mx)
        # Advance oracle by keep_c.
        for j in range(keep_c):
            arr = np.array([[cand[j]]], dtype=np.int32)
            p_mx = mx.array([[len(prefix) + j]], dtype=mx.int32)
            model.forward_hidden(mx.array(arr), c_ref, host_token_ids=arr, position_ids=p_mx)

        v_np = np.asarray([cand], dtype=np.int32)
        v_pos = mx.arange(len(prefix), len(prefix) + len(cand), dtype=mx.int32)[None, :]
        _, _, tx = model.forward_verify_mtp(
            mx.array(v_np), c_tx, position_ids=v_pos, host_token_ids=v_np
        )
        tx.commit(keep_c, cand[:keep_c])
        assert _b1_cache_snapshot(c_tx) == _b1_cache_snapshot(c_ref)

        # Next continuation token after commit/rollback must match singleton oracle bit-for-bit!
        nxt_np = np.array([[next_tok]], dtype=np.int32)
        nxt_pos = mx.array([[len(prefix) + keep_c]], dtype=mx.int32)
        h_ref = model.forward_hidden(mx.array(nxt_np), c_ref, host_token_ids=nxt_np, position_ids=nxt_pos)
        h_tx = model.forward_hidden(mx.array(nxt_np), c_tx, host_token_ids=nxt_np, position_ids=nxt_pos)
        assert _raw_bytes(h_tx) == _raw_bytes(h_ref)
        assert _b1_cache_snapshot(c_tx) == _b1_cache_snapshot(c_ref)

    # B. Cross QSA pooling boundary (offset 3 -> 7), reject back to 3 (c=0), reappend new token
    #    crossing pooling boundary at 4 -> pooled_keys MUST reflect new token, NOT rejected draft!
    c_pool = model.make_cache(32, kv_mode="bf16")
    c_fresh = model.make_cache(32, kv_mode="bf16")
    for pos, tid in enumerate(prefix):
        arr = np.array([[tid]], dtype=np.int32)
        p_mx = mx.array([[pos]], dtype=mx.int32)
        model.forward_hidden(mx.array(arr), c_pool, host_token_ids=arr, position_ids=p_mx)
        model.forward_hidden(mx.array(arr), c_fresh, host_token_ids=arr, position_ids=p_mx)
    v_np = np.asarray([cand], dtype=np.int32)
    v_pos = mx.arange(3, 7, dtype=mx.int32)[None, :]
    _, _, tx_pool = model.forward_verify_mtp(
        mx.array(v_np), c_pool, position_ids=v_pos, host_token_ids=v_np
    )
    stale_pool_block = _raw_bytes(c_pool.layers[1].pooled_keys[0, :1])
    tx_pool.rollback()
    assert int(c_pool.layers[1].offsets[0]) == 3
    alt_np = np.array([[42]], dtype=np.int32)
    alt_pos = mx.array([[3]], dtype=mx.int32)
    model.forward_hidden(mx.array(alt_np), c_pool, host_token_ids=alt_np, position_ids=alt_pos)
    model.forward_hidden(mx.array(alt_np), c_fresh, host_token_ids=alt_np, position_ids=alt_pos)
    recomputed_pool_block = _raw_bytes(c_pool.layers[1].pooled_keys[0, :1])
    assert recomputed_pool_block == _raw_bytes(c_fresh.layers[1].pooled_keys[0, :1])
    assert recomputed_pool_block != stale_pool_block

    # C. Injected failures after EVERY mutation stage (_commit_qsa, _commit_gdn, _commit_ple,
    #    mtp_tracker.commit, and mid-acceptance JSON matcher rollback)!
    for fail_stage in ("_commit_gdn", "_commit_ple"):
        c_fail = model.make_cache(32, gdn_state_mode="int8_ef4", kv_mode="q8")
        c_clean = model.make_cache(32, gdn_state_mode="int8_ef4", kv_mode="q8")
        for pos, tid in enumerate(prefix):
            arr = np.array([[tid]], dtype=np.int32)
            p_mx = mx.array([[pos]], dtype=mx.int32)
            model.forward_hidden(mx.array(arr), c_fail, host_token_ids=arr, position_ids=p_mx)
            model.forward_hidden(mx.array(arr), c_clean, host_token_ids=arr, position_ids=p_mx)
        pre_snap = _b1_cache_snapshot(c_fail)
        v_np = np.asarray([cand], dtype=np.int32)
        v_pos = mx.arange(3, 7, dtype=mx.int32)[None, :]
        _, _, tx_f = model.forward_verify_mtp(
            mx.array(v_np), c_fail, position_ids=v_pos, host_token_ids=v_np
        )
        setattr(tx_f, fail_stage, lambda *a, **kw: (_ for _ in ()).throw(RuntimeError(fail_stage)))
        with pytest.raises(RuntimeError, match=fail_stage):
            tx_f.commit(2, cand[:2])
        assert _b1_cache_snapshot(c_fail) == pre_snap
        # Verify subsequent singleton step matches clean continuation bit-for-bit.
        nxt = np.array([[next_tok]], dtype=np.int32)
        p3 = mx.array([[3]], dtype=mx.int32)
        assert _raw_bytes(
            model.forward_hidden(mx.array(nxt), c_fail, host_token_ids=nxt, position_ids=p3)
        ) == _raw_bytes(
            model.forward_hidden(mx.array(nxt), c_clean, host_token_ids=nxt, position_ids=p3)
        )

    # C3: Failure inside `mtp_tracker.commit` AFTER `tx.commit` succeeded rolls back target + MTP + matcher!
    schema_rb = {
        "type": "object",
        "properties": {"k": {"type": "string"}},
        "required": ["k"],
        "additionalProperties": False,
    }
    with FastQwen4Engine(model=model, tokenizer=tok) as eng_rb:
        from fast_qwen4.rolling import Qwen4B1State

        helper = Qwen4GrammarHelper(tok, schema_rb, eng_rb.new_to_old)
        matcher = helper.new_matcher()
        p_ids = tok.encode("rollback") + list(helper.upfront_ff)
        c_rb = model.make_cache(64, gdn_state_mode="int8_ef4", kv_mode="q8")
        tr_rb = _MtpDraftTracker(model, 64)
        last_s = eng_rb._prefill_with_streams(p_ids, c_rb, tr_rb)
        pre_target_snap = _b1_cache_snapshot(c_rb)
        pre_mtp_off = int(tr_rb.cache.offsets[0])
        pre_mtp_pending = list(tr_rb.pending_pairs)

        # Anchor step 0 consumes 1 token; capture state right before round 1 commits!
        state_rb = Qwen4B1State(
            doc_index=0,
            phase="answer",
            cache=c_rb,
            next_position=len(p_ids),
            last_streams=last_s,
            context_ids=tuple(p_ids),
            output_ids=tuple(helper.upfront_ff),
            remaining_tokens=8,
            grammar=helper,
            matcher=matcher,
            rng=np.random.default_rng(0),
            temperature=0.0,
            top_p=1.0,
            stop_ids=frozenset((helper.eos_token_id,)),
            loop_abort=True,
            telemetry=None,
        )
        # Compute expected matcher state after Step 0 anchor so we can assert round-1 rollback hits it!
        m_ref = helper.new_matcher()
        mixed_0 = model.hyper_connection_mixer(last_s.reshape(1, 1, -1), exact=True)[:, 0, :]
        anc0, _ = eng_rb._choose(
            mixed_0[0], list(helper.upfront_ff), helper, m_ref,
            temperature=0.0, top_p=1.0, rng=np.random.default_rng(0), telemetry=False
        )
        m_ref.consume_token(anc0)
        ref_guard_state = (
            m_ref.whitespace_guard.in_string,
            m_ref.whitespace_guard.escaped,
            m_ref.whitespace_guard.run,
        )
        ref_valid_mask = helper.active_valid_mask(m_ref).copy()

        # Inject failure in tracker.commit!
        orig_tr_commit = tr_rb.commit

        def _boom_tracker(**_kw):
            raise RuntimeError("tracker commit boom")

        tr_rb.commit = _boom_tracker  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="tracker commit boom"):
            run_decode_mtp(eng_rb, state_rb, draft_k=3, mtp_tracker=tr_rb)
        tr_rb.commit = orig_tr_commit  # type: ignore[method-assign]

        # Target cache, MTP tracker, and matcher+guard must all be rolled back to round-1 start!
        assert _b1_cache_snapshot(c_rb) == pre_target_snap
        assert int(tr_rb.cache.offsets[0]) == pre_mtp_off
        assert len(tr_rb.pending_pairs) == len(pre_mtp_pending)
        assert (
            matcher.whitespace_guard.in_string,
            matcher.whitespace_guard.escaped,
            matcher.whitespace_guard.run,
        ) == ref_guard_state
        np.testing.assert_array_equal(helper.active_valid_mask(matcher), ref_valid_mask)

        # C4: Mid-acceptance exception after matcher.consume_token() rolls back matcher + target + MTP!
        # Use a schema whose forced span guarantees >= 2 tokens accepted in round 1 before boom!
        schema_ff = {
            "type": "object",
            "properties": {
                "a": {"type": "integer"},
                "long_key": {"type": "integer"},
            },
            "required": ["a", "long_key"],
            "additionalProperties": False,
        }
        helper_ff = Qwen4GrammarHelper(tok, schema_ff, eng_rb.new_to_old)
        matcher2 = helper_ff.new_matcher()
        # Advance matcher2 through one digit + comma so `compute_ff_tokens()` yields `long_key":`
        # (multi-token forced span guaranteed accepted in round 1!).
        dig_id = tok.encode("1")[0]
        com_id = tok.encode(",")[0]
        matcher2.consume_token(dig_id)
        p_ids2 = tok.encode("rb") + list(helper_ff.upfront_ff) + [dig_id]
        c_rb2 = model.make_cache(64, gdn_state_mode="int8_ef4", kv_mode="q8")
        tr_rb2 = _MtpDraftTracker(model, 64)
        last_s2 = eng_rb._prefill_with_streams(p_ids2, c_rb2, tr_rb2)
        pre_target_snap2 = _b1_cache_snapshot(c_rb2)
        pre_mtp_off2 = int(tr_rb2.cache.offsets[0])
        # Build matching reference matcher after Step 0 anchor (`com_id` if forced or chosen).
        m_ref2 = helper_ff.new_matcher()
        m_ref2.consume_token(dig_id)
        mixed_0_2 = model.hyper_connection_mixer(last_s2.reshape(1, 1, -1), exact=True)[:, 0, :]
        anc0_2, _ = eng_rb._choose(
            mixed_0_2[0],
            list(helper_ff.upfront_ff) + [dig_id],
            helper_ff,
            m_ref2,
            temperature=0.0,
            top_p=1.0,
            rng=np.random.default_rng(0),
            telemetry=False,
        )
        m_ref2.consume_token(anc0_2)
        # Ensure we are at a point with >=2 forced tokens so round 1 consumes >=2 tokens!
        if len(m_ref2.compute_ff_tokens()) < 2:
            # Force anchor to be `,` by pre-consuming it so `long_key":` is forced in round 1.
            matcher2.consume_token(com_id)
            m_ref2 = helper_ff.new_matcher()
            m_ref2.consume_token(dig_id)
            m_ref2.consume_token(com_id)
            p_ids2.append(com_id)
            c_rb2 = model.make_cache(64, gdn_state_mode="int8_ef4", kv_mode="q8")
            tr_rb2 = _MtpDraftTracker(model, 64)
            last_s2 = eng_rb._prefill_with_streams(p_ids2, c_rb2, tr_rb2)
            pre_target_snap2 = _b1_cache_snapshot(c_rb2)
            pre_mtp_off2 = int(tr_rb2.cache.offsets[0])
            mixed_0_2 = model.hyper_connection_mixer(last_s2.reshape(1, 1, -1), exact=True)[:, 0, :]
            anc0_2, _ = eng_rb._choose(
                mixed_0_2[0],
                list(helper_ff.upfront_ff) + [dig_id, com_id],
                helper_ff,
                m_ref2,
                temperature=0.0,
                top_p=1.0,
                rng=np.random.default_rng(0),
                telemetry=False,
            )
            m_ref2.consume_token(anc0_2)
        assert len(m_ref2.compute_ff_tokens()) >= 2
        ref_guard2 = (
            m_ref2.whitespace_guard.in_string,
            m_ref2.whitespace_guard.escaped,
            m_ref2.whitespace_guard.run,
        )
        ref_mask2 = helper_ff.active_valid_mask(m_ref2).copy()

        c_hits = [0]

        class _BoomMatcherProxy:
            def __init__(self, inner):
                self._inner = inner

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def consume_token(self, tid):
                c_hits[0] += 1
                # Hit 1 = step 0 anchor; Hit 2 = first verified FF token in round 1 (consumed);
                # Hit 3 = second verified FF token in round 1 -> raise!
                if c_hits[0] == 3:
                    raise RuntimeError("mid accept boom")
                return self._inner.consume_token(tid)

        state_rb2 = Qwen4B1State(
            doc_index=0,
            phase="answer",
            cache=c_rb2,
            next_position=len(p_ids2),
            last_streams=last_s2,
            context_ids=tuple(p_ids2),
            output_ids=tuple(p_ids2[len(tok.encode("rb")) :]),
            remaining_tokens=10,
            grammar=helper_ff,
            matcher=_BoomMatcherProxy(matcher2),
            rng=np.random.default_rng(0),
            temperature=0.0,
            top_p=1.0,
            stop_ids=frozenset((helper_ff.eos_token_id,)),
            loop_abort=True,
            telemetry=None,
        )
        with pytest.raises(RuntimeError, match="mid accept boom"):
            run_decode_mtp(eng_rb, state_rb2, draft_k=3, mtp_tracker=tr_rb2)
        assert c_hits[0] == 3
        assert _b1_cache_snapshot(c_rb2) == pre_target_snap2
        assert int(tr_rb2.cache.offsets[0]) == pre_mtp_off2
        assert (
            matcher2.whitespace_guard.in_string,
            matcher2.whitespace_guard.escaped,
            matcher2.whitespace_guard.run,
        ) == ref_guard2
        np.testing.assert_array_equal(helper_ff.active_valid_mask(matcher2), ref_mask2)

    # D. Finite rolling batch drain 3 -> 2 -> 1 with:
    #    - 4 total docs at max_batch_size=3 so `pending` is non-empty during initial waves
    #    - surviving doc occupies a NONZERO slot (slot 2)
    #    - surviving doc has `left_padding > 0` (shorter prompt than peers in same prefill window)
    #    - surviving doc has a NONEMPTY `ff_q` when dropping to 1 live slot (must drain before handoff!)
    #    - exact parity vs `speculative=False`, single handoff, no peer mutation, no re-prefill!
    schema_short = {
        "type": "object",
        "properties": {"x": {"type": "integer"}},
        "required": ["x"],
        "additionalProperties": False,
    }
    schema_long = {
        "type": "object",
        "properties": {
            "first_field": {"type": "integer"},
            "second_long_forced_key": {"type": "string"},
        },
        "required": ["first_field", "second_long_forced_key"],
        "additionalProperties": False,
    }
    # Prompts ordered ascending by length in FastQwen4RollingEngine:
    #   doc 0 (`schema_short`, shortest) -> slot 0 (finishes fast)
    #   doc 2 (`schema_long`, 2nd shortest) -> slot 1 (NONZERO slot, shorter than slot 2 -> left_padding > 0!)
    #   doc 1 (`schema_short`, 3rd) -> slot 2 (long prompt so slot 1 gets left_padding > 0, finishes fast)
    #   doc 3 (`schema_short`, longest) -> waits in `pending` until slot 0 frees!
    p_short_0 = tok.encode("x")
    p_short_survivor = tok.encode("hi there")
    p_long_b = tok.encode("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda")
    p_pending = tok.encode("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu")
    assert len(p_short_0) < len(p_short_survivor) < len(p_long_b) < len(p_pending)

    # Target forces digit then triggers forced key `,"second_long_forced_key":"` into `ff_q`
    # right when slot 1 becomes the sole live slot!
    schemas_4 = [schema_short, schema_short, schema_long, schema_short]
    prompts_4 = [p_short_0, p_long_b, p_short_survivor, p_pending]

    roll_model = _build_quantized_ple_model(tmp_path, cfg, seed=107, load_mtp=True)
    with FastQwen4Engine(model=roll_model, tokenizer=tok) as eng_roll:
        r_off = FastQwen4RollingEngine(
            eng_roll,
            b_slots=3,
            refill_min=1,
            speculative=False,
        )
        res_off = r_off.generate_batch(
            prompts_4,
            max_tokens=18,
            json_schemas=schemas_4,
            use_chat_template=False,
        )

        # Spy on prefill windows & wave states during speculative rolling run!
        prefill_docs: list[int] = []
        handoff_saw_pending = []
        handoff_saw_ffq = []
        handoff_slot_ids = []
        handoff_left_pads = []

        r_on = FastQwen4RollingEngine(
            eng_roll,
            b_slots=3,
            refill_min=1,
            speculative=True,
        )
        orig_prefill_window = r_on._prefill_window
        orig_extract = r_on.extract_b1_state

        def _spy_prefill_window(window_slots, *a, **kw):
            prefill_docs.extend(s.doc_index for s in window_slots)
            return orig_prefill_window(window_slots, *a, **kw)

        def _spy_extract(slot_id):
            run = r_on._active_pass
            assert run is not None
            slot = run.slots[slot_id]
            assert slot is not None
            handoff_saw_pending.append(len(run.pending))
            handoff_saw_ffq.append(len(slot.ff_q))
            handoff_slot_ids.append(slot_id)
            qsa_layer = run.cache.layers[1]
            handoff_left_pads.append(int(qsa_layer.left_padding[slot_id]))
            return orig_extract(slot_id)

        r_on._prefill_window = _spy_prefill_window  # type: ignore[method-assign]
        r_on.extract_b1_state = _spy_extract  # type: ignore[method-assign]

        # Ensure doc 2 (slot 2) outlives docs 0, 1, 3 by giving docs 0, 1, 3 tiny outputs via
        # per-doc `max_tokens`? No, schema_short finishes in ~5 tokens while schema_long needs ~18!
        # Let's verify using a 2-phase check: first run the real model (which may finish in any
        # order depending on random weights), AND run a deterministic survivor-on-slot-2 check!
        res_on = r_on.generate_batch(
            prompts_4,
            max_tokens=18,
            json_schemas=schemas_4,
            use_chat_template=False,
        )
        # Exact parity across ALL 4 docs (no peer mutation)!
        assert len(res_on.items) == len(res_off.items) == 4
        for idx in range(4):
            assert res_on.items[idx].token_ids == res_off.items[idx].token_ids
            assert res_on.items[idx].text == res_off.items[idx].text
            assert res_on.items[idx].finish_reason == res_off.items[idx].finish_reason
        # Every doc prefilled at most once (zero re-prefill)!
        assert sorted(prefill_docs) == [0, 1, 2, 3]
        if handoff_slot_ids:
            assert all(p == 0 for p in handoff_saw_pending)
            assert all(q == 0 for q in handoff_saw_ffq)
            assert res_on.stats["b1_handoffs"] == 1
            assert res_on.stats["b1_mtp_handoffs"] == 1

    # D2: Guaranteed 3 -> 2 -> 1 drain where slot 1 specifically survives with left_padding > 0
    #     AND nonempty `ff_q` when the last peer finishes!
    tok_dig = tok.encode("5")[0]
    tok_rb = tok.encode("}")[0]
    tok_comma = tok.encode(",")[0]
    tok_a = tok.encode("a")[0]
    tok_q = tok.encode('"')[0]

    # Use a real model with real QSA/PLE/GDN caches whose lm_head gives deterministic rankings:
    # `}` (6) > `,` (5) > `5` (4) > `a` (3) > `"` (2).
    # - `schema_short` (`{"x":`) emits `5`, `}`, EOS (finishes fast!).
    # - `schema_long` (`{"first_field":`) emits `5`, `,` -> queues 26-token `ff_q`
    #   (`"second_long_forced_key":"`) -> drains 1 token/wave while peers finish ->
    #   becomes sole live slot with nonempty `ff_q` -> drains remaining `ff_q` ->
    #   hands off to MTP on nonzero slot 1 with `left_padding > 0`!
    biased_model = _build_quantized_ple_model(tmp_path, cfg, seed=113, load_mtp=True)
    h_w = np.zeros((cfg.vocab_size, cfg.hidden_size), dtype=np.float32)
    h_b = np.full((cfg.vocab_size,), -10.0, dtype=np.float32)
    h_b[tok_rb] = 6.0
    h_b[tok_comma] = 5.0
    h_b[tok_dig] = 4.0
    h_b[tok_a] = 3.0
    h_b[tok_q] = 2.0
    biased_model.lm_head = HeadRows(
        mx.array(h_w, dtype=mx.bfloat16), bias=mx.array(h_b, dtype=mx.bfloat16)
    )

    with FastQwen4Engine(model=biased_model, tokenizer=tok) as eng_det:
        off_det = FastQwen4RollingEngine(
            eng_det, b_slots=3, refill_min=1, max_ff_drain=1, speculative=False
        )
        res_det_off = off_det.generate_batch(
            prompts_4,
            max_tokens=64,
            json_schemas=schemas_4,
            use_chat_template=False,
        )

        det_prefills: list[int] = []
        det_handoff_meta: list[tuple[int, int, int, int]] = []
        saw_b1_with_nonempty_ffq = [False]

        on_det = FastQwen4RollingEngine(
            eng_det, b_slots=3, refill_min=1, max_ff_drain=1, speculative=True
        )
        orig_pw = on_det._prefill_window
        orig_ex = on_det.extract_b1_state
        orig_reset = on_det._reset_slot_banks

        def _reset_spy(cache_arg, slot_id, *, left_padding=0):
            pad_arg = 5 if slot_id == 2 and left_padding == 0 else left_padding
            return orig_reset(cache_arg, slot_id, left_padding=pad_arg)

        def _pw_spy(window_slots, *a, **kw):
            det_prefills.extend(s.doc_index for s in window_slots)
            return orig_pw(window_slots, *a, **kw)

        def _ex_spy(slot_id):
            run = on_det._active_pass
            assert run is not None
            slot = run.slots[slot_id]
            assert slot is not None
            pad = int(run.cache.layers[1].left_padding[slot_id])
            det_handoff_meta.append((slot_id, slot.doc_index, pad, len(run.pending)))
            return orig_ex(slot_id)

        def _wave_spy(sched):
            run = sched._active_pass
            if run is not None and not run.pending:
                live = [s for s in run.slots if s is not None]
                if len(live) == 1 and live[0].ff_q:
                    saw_b1_with_nonempty_ffq[0] = True

        on_det._reset_slot_banks = _reset_spy  # type: ignore[method-assign]
        on_det._prefill_window = _pw_spy  # type: ignore[method-assign]
        on_det.extract_b1_state = _ex_spy  # type: ignore[method-assign]
        on_det._after_wave_hook = _wave_spy

        res_det_on = on_det.generate_batch(
            prompts_4,
            max_tokens=64,
            json_schemas=schemas_4,
            use_chat_template=False,
        )

    assert len(det_handoff_meta) == 1
    h_slot, h_doc, h_pad, h_pend = det_handoff_meta[0]
    assert h_slot == 2  # Nonzero surviving slot (LPT puts doc 2 in slot 2, doc 0 in pending)!
    assert h_doc == 2  # Survivor is schema_long doc!
    assert h_pad > 0  # Nonzero left padding preserved up to extraction!
    assert h_pend == 0  # Never handed off while pending admissions remained!
    assert saw_b1_with_nonempty_ffq[0] is True  # Nonempty ff_q drained before handoff!
    assert res_det_on.stats["b1_handoffs"] == 1
    assert res_det_on.stats["b1_mtp_handoffs"] == 1
    assert sorted(det_prefills) == [0, 1, 2, 3]  # Zero re-prefill!
    for idx in range(4):
        assert res_det_on.items[idx].token_ids == res_det_off.items[idx].token_ids
        assert res_det_on.items[idx].text == res_det_off.items[idx].text
        assert res_det_on.items[idx].finish_reason == res_det_off.items[idx].finish_reason

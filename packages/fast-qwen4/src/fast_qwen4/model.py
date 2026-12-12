"""Qwen4-Exp text model, hybrid caches, and optional multi-token prediction."""

from dataclasses import dataclass, field, fields, replace
import json
import math
import os
from pathlib import Path
import threading
from typing import Any, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from fast_shared._codec_trace import current_trace, trace_forward
from fast_shared.exact_linear_kernels import multi_row_gemv_exact_bf16
from fast_shared.gdn_kernels import (
    GDN_BLK32_STATE_MODES,
    RMSNormGated,
    ReplaySsmRingBuffer,
    fused_gdn_pre_recurrence,
    fused_swiglu,
    gdn_delta_update,
    gdn_delta_update_slot_indexed,
    gdn_layer_state_mode,
    gdn_replay_ssm_flush,
    gdn_tree_wy_verify,
    normalize_gdn_state_mode,
    resolve_gdn_chunkwise_wy,
    resolve_replay_ssm_policy,
)
from fast_shared.moe_qmv_metal import (
    DEFAULT_MOE_QMV_MAX_M,
    _apply_glu_act,
    compute_mixed_prefill_split,
    gather_qmm_mixed_prefill,
    moe_qmv_mixed_switch_glu,
    moe_qmv_uniform_switch_glu,
    supports_moe_qmv_metal,
)

from . import _decode_kernels as b1
from ._head import (
    ACTIVE_VOCAB_SIZE,
    ColdLMHead,
    HeadRows,
    _argmax_bf16_single_pass,
    lm_head_argmax_rows,
)
from .hc import (
    Qwen4GatedResidual,
    Qwen4RMSNorm,
    _exact_linear,
    _linear_rows,
    _pack_into,
    _project,
    hc_write,
)
from .ple import PLESnapshot, PLEState, _PLESpeculativeState, _slot_ids
from .qsa import BatchQSAKVCache, QSASnapshot, Qwen4SparseAttention, _detach_copy, _valid_lengths


_BATCH_SLOTS_CACHE: dict[int, mx.array] = {}
_ID_INV_ORDER_CACHE: dict[int, mx.array] = {}


def _batch_slots(batch: int) -> mx.array:
    arr = _BATCH_SLOTS_CACHE.get(batch)
    if arr is None:
        arr = mx.arange(batch, dtype=mx.int32)
        if len(_BATCH_SLOTS_CACHE) < 32:
            _BATCH_SLOTS_CACHE[batch] = arr
    return arr


def _id_inv_order(t_len: int, top_k: int = 8) -> mx.array:
    key = int(t_len) * int(top_k)
    arr = _ID_INV_ORDER_CACHE.get(key)
    if arr is None:
        arr = mx.arange(key, dtype=mx.uint32)
        if len(_ID_INV_ORDER_CACHE) < 16:
            _ID_INV_ORDER_CACHE[key] = arr
    return arr


@dataclass(frozen=True)
class _GdnVerifyRecord:
    """Lazy rollback/commit record for single-scan `fp32` exact GDN verification (or opt-in Tree-WY)."""

    orig_conv: mx.array | None
    orig_rec: mx.array | tuple[mx.array, ...] | None
    conv_window: mx.array
    q: mx.array
    k: mx.array
    v: mx.array
    g: mx.array
    beta: mx.array
    kernel_size: int
    eff_mode: str
    exact_order: bool = True
    parent_ids: mx.array | None = None
    deferred_replay: bool = False
    v_tilde: mx.array | None = None
    log_g: mx.array | None = None


def _default_rope():
    return {
        "mrope_section": [11, 11, 10],
        "rope_theta": 10_000_000,
        "partial_rotary_factor": 0.25,
        "mrope_interleaved": True,
        "type": "default",
    }


@dataclass
class Qwen4Config:
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    full_attention_interval: int = 4
    layer_types: list[str] | None = None
    attention_bias: bool = False
    hc_count: int = 4
    hc_lowrank: int = 256
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    ple_layer_ids: list[int] = field(default_factory=lambda: [2])
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10_000_000
    make_ngram_vocab_size_divisible_by: int = 512
    split_ngram_parts: int = 128
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    output_gate_type: str = "sigmoid"
    norm_topk_prob: bool = True
    vocab_size: int = 248320
    bos_token_id: int | None = 248044
    eos_token_id: int | list[int] = 248044
    tie_word_embeddings: bool = False
    rms_norm_eps: float = 1e-6
    partial_rotary_factor: float = 0.25
    max_position_embeddings: int = 1_048_576
    rope_parameters: dict = field(default_factory=_default_rope)
    quantization: dict = field(default_factory=dict)
    quantization_config: dict = field(default_factory=dict)
    mixed_bit_experts: dict = field(default_factory=dict)
    mtp: dict = field(default_factory=dict)

    def __post_init__(self):
        self.rope_parameters = {
            **_default_rope(),
            **(self.rope_parameters or {}),
        }
        self.quantization = self.quantization or {}
        self.quantization_config = self.quantization_config or {}
        self.mixed_bit_experts = self.mixed_bit_experts or {}
        self.mtp = self.mtp or {}
        if self.layer_types is None:
            self.layer_types = [
                "full_attention"
                if (i + 1) % self.full_attention_interval == 0
                else "linear_attention"
                for i in range(self.num_hidden_layers)
            ]
        if len(self.layer_types) != self.num_hidden_layers or set(self.layer_types) - {
            "linear_attention",
            "full_attention",
            "qwen_sparse_attention",
        }:
            raise ValueError("layer_types must describe every Qwen4 decoder layer")
        if self.indexer_kv_heads != 1:
            raise ValueError("Qwen4 QSA requires a single indexer KV head")
        if not 1 <= self.num_experts_per_tok <= self.num_experts:
            raise ValueError("invalid number of routed experts")

    @property
    def eos_id(self):
        return (
            self.eos_token_id
            if isinstance(self.eos_token_id, int)
            else self.eos_token_id[0]
        )

    @classmethod
    def from_dict(cls, raw):
        values = {**raw, **(raw.get("text_config") or {})}
        rope = dict(values.get("rope_parameters") or {})
        for name in ("rope_theta", "partial_rotary_factor", "mrope_section"):
            if name in values:
                rope.setdefault(name, values[name])
        values["rope_parameters"] = rope
        return cls(**{f.name: values[f.name] for f in fields(cls) if f.name in values})

    @classmethod
    def from_model_dir(cls, model_dir):
        return cls.from_dict(json.loads((Path(model_dir) / "config.json").read_text()))


def _is_linear_chain_parents(parent_ids, seq_len: int) -> bool:
    """Return True iff `parent_ids` is `None` or every row equals `[-1, 0, 1, ..., seq_len - 2]`."""
    if parent_ids is None:
        return True
    expected = [-1, *range(int(seq_len) - 1)]
    if isinstance(parent_ids, mx.array):
        p_list = parent_ids.tolist()  # guard: allow-sync
    else:
        p_list = np.asarray(parent_ids, dtype=np.int32).tolist()
    if isinstance(p_list, list) and (not p_list or not isinstance(p_list[0], list)):
        return [int(v) for v in p_list] == expected
    if isinstance(p_list, list) and p_list and isinstance(p_list[0], list):
        return all([int(v) for v in row] == expected for row in p_list)
    return False


RESTING_GDN_CODEC_RHT128: str = "rht128_vint8_g32_fp16"
_VALID_RESTING_GDN_CODECS: frozenset[str] = frozenset(
    {"auto", "none", "raw", "fp32", "rht128", RESTING_GDN_CODEC_RHT128}
)
_COMPRESSED_GDN_SNAPSHOT_KINDS: frozenset[str] = frozenset({"gdn_rht128", "gdn_fp16"})
_UNCOMPRESSED_GDN_SNAPSHOT_KINDS: frozenset[str] = frozenset({"gdn_raw", "gdn_i8", "gdn_i8ef4"})
# Remains opt-in (`"none"`) by default after live M4 Pro verification (`fs-u342`):
# RHT-128 meets all SNR (>=45.04 dB Qwen4-35B 30L, >=45.33 dB Qwen3.5-4B 24L) and shrink
# (3.45x RAM/disk, 61.41 -> 17.81 MiB) gates, but ~45.6 dB int8 resting quantization still causes
# autoregressive greedy flips (80/128 Qwen3.5-4B, 128/128 Qwen4-35B; gsm_widgets 35 -> 3) and
# +4.39 ms restore overhead on 30 layers (>2.5 ms gate). Opt in via `compress_gdn_state=True` or
# `resting_snapshot_codec="rht128_vint8_g32_fp16"` for high-concurrency memory-constrained serving.
_AUTO_RESTING_GDN_CODEC: str = "none"
_RHT128_MIN_KEY_DIM: int = 128
_RHT128_GROUP_SIZE: int = 32
_MAX_THREAD_SCRATCH_ELEMS: int = 2 * 1024 * 1024  # 8 MiB float32 thread-local decode scratch cap
_DECODE_SCRATCH_LOCAL = threading.local()


def resolve_resting_gdn_codec(compress_gdn_state: bool | str = "auto") -> str:
    """Validate and resolve the resting GDN snapshot codec (`'rht128_vint8_g32_fp16'` or `'none'`)."""
    if isinstance(compress_gdn_state, bool):
        return RESTING_GDN_CODEC_RHT128 if compress_gdn_state else "none"
    if isinstance(compress_gdn_state, str):
        norm = compress_gdn_state.strip().lower()
        if norm == "auto":
            return _AUTO_RESTING_GDN_CODEC
        if norm in ("none", "raw", "fp32"):
            return "none"
        if norm in ("rht128", RESTING_GDN_CODEC_RHT128):
            return RESTING_GDN_CODEC_RHT128
    raise ValueError(
        f"compress_gdn_state must be bool or one of {sorted(_VALID_RESTING_GDN_CODECS)}, "
        f"got {compress_gdn_state!r}"
    )


def _validate_layer_idx(layer_idx: int) -> int:
    if isinstance(layer_idx, (bool, np.bool_)) or not isinstance(layer_idx, (int, np.integer)):
        raise ValueError(f"layer_idx must be a non-negative integer, got {layer_idx!r}")
    val = int(layer_idx)
    if val < 0:
        raise ValueError(f"layer_idx must be >= 0, got {layer_idx!r}")
    return val


def _validate_slot_id(slot_id: int, b_slots: int) -> int:
    if isinstance(slot_id, (bool, np.bool_)) or not isinstance(slot_id, (int, np.integer)):
        raise ValueError(f"slot_id must be an integer in [0, {b_slots}), got {slot_id!r}")
    return _slot_ids((int(slot_id),), 1, b_slots)[0]


def _validate_min_snr_db(min_snr_db: float | None) -> float | None:
    if min_snr_db is None:
        return None
    if isinstance(min_snr_db, (bool, np.bool_)) or not isinstance(
        min_snr_db, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"min_snr_db must be a finite float, got {min_snr_db!r}")
    val = float(min_snr_db)
    if not math.isfinite(val):
        raise ValueError(f"min_snr_db must be finite, got {min_snr_db!r}")
    return val


def _expected_gdn_snapshot_kind(state_mode: str) -> str:
    norm = normalize_gdn_state_mode(state_mode)
    if norm == "int8_ef4":
        return "gdn_i8ef4"
    if norm == "int8_blk32":
        return "gdn_i8"
    return "gdn_raw"


def _detach_or_repeat_mx(arr: mx.array, repeat_b: int) -> mx.array:
    return mx.repeat(arr, repeat_b, axis=0) if repeat_b > 1 else _detach_copy(arr)


def _validate_b1_mx_tensor(
    arr: Any,
    *,
    name: str,
    expected_dtype: mx.Dtype | None = None,
) -> None:
    if not isinstance(arr, mx.array):
        raise TypeError(f"{name} must be mx.array, got {type(arr).__name__}")
    if arr.ndim < 1 or int(arr.shape[0]) != 1:
        raise ValueError(f"{name} must have ndim >= 1 and batch dim 1, got shape {arr.shape}")
    if expected_dtype is not None and arr.dtype != expected_dtype:
        raise ValueError(f"{name} dtype {arr.dtype!r} does not match expected {expected_dtype!r}")


def _delta_b1_existing_batch_size(entry: "DeltaSlotCache") -> int | None:
    """Return the existing batch dimension of `entry` (inspecting conv, raw rec, and pending replay ring)."""
    dims: list[int] = []
    if entry.conv_state is not None and entry.conv_state.ndim >= 1:
        dims.append(int(entry.conv_state.shape[0]))
    raw_b = entry._raw_rec_base()
    if isinstance(raw_b, tuple):
        for p in raw_b:
            if isinstance(p, mx.array) and p.ndim >= 1:
                dims.append(int(p.shape[0]))
    elif isinstance(raw_b, mx.array) and raw_b.ndim >= 1:
        dims.append(int(raw_b.shape[0]))
    if entry.replay_ring is not None and entry.replay_ring.has_pending:
        packed = entry.replay_ring.packed_arrays()
        if packed is not None and len(packed) > 0 and isinstance(packed[0], mx.array) and packed[0].ndim >= 1:
            dims.append(int(packed[0].shape[0]))
    if not dims:
        return None
    first = dims[0]
    if any(d != first for d in dims[1:]):
        raise ValueError(f"Inconsistent DeltaSlotCache batch dimensions: {dims}")
    return first


def _validate_qsa_attach_shared_prefix(entry: BatchQSAKVCache, snapshot: Any) -> None:
    """Non-mutating Phase-1 validator mirroring `BatchQSAKVCache.attach_shared_prefix`."""
    if not isinstance(snapshot, QSASnapshot):
        raise TypeError(f"QSA snapshot must be a QSASnapshot, got {type(snapshot).__name__}")
    if (
        snapshot.kv_mode != entry.kv_mode
        or snapshot.group_size != entry.group_size
        or snapshot.compress_ratio != entry.compress_ratio
    ):
        raise ValueError("Shared prefix snapshot format does not match target BatchQSAKVCache")
    if any(o > p for o, p in zip(entry.offsets, entry.left_padding)):
        raise ValueError("Cannot attach shared prefix after local suffix tokens were appended")
    if entry._drop_pooled_bf16 and int(entry.pooled_keys.shape[1]) == 0:
        raise ValueError(
            "Cannot attach shared prefix onto a 32B QSA cache without materialized BF16 pooled_keys"
        )
    if not isinstance(snapshot.positions, mx.array) or snapshot.positions.ndim < 2:
        raise ValueError("Shared prefix snapshot positions layout mismatch")
    if not isinstance(snapshot.pooled_keys, mx.array) or snapshot.pooled_keys.ndim < 2:
        raise ValueError("Shared prefix snapshot pooled_keys layout mismatch")
    l_sys = int(snapshot.positions.shape[1])
    pre_comp = l_sys // entry.compress_ratio
    if pre_comp > 0 and int(snapshot.pooled_keys.shape[1]) != pre_comp:
        raise ValueError(
            f"Shared prefix snapshot requires materialized BF16 pooled_keys of length {pre_comp}, "
            f"got {int(snapshot.pooled_keys.shape[1])}"
        )


def _validate_qsa_restore_slot(
    entry: BatchQSAKVCache,
    slot_id: int,
    snapshot: Any,
    *,
    indexer: Any = None,
) -> None:
    """Non-mutating Phase-1 validator mirroring `BatchQSAKVCache.restore_slot` + `indexer_32b` preconditions."""
    s = _validate_slot_id(slot_id, entry.b_slots)
    if not isinstance(snapshot, QSASnapshot):
        raise TypeError(f"QSA snapshot must be a QSASnapshot, got {type(snapshot).__name__}")
    if (
        snapshot.kv_mode != entry.kv_mode
        or snapshot.group_size != entry.group_size
        or snapshot.compress_ratio != entry.compress_ratio
    ):
        raise ValueError("QSA snapshot format does not match target cache")
    if not isinstance(snapshot.positions, mx.array) or snapshot.positions.ndim != 3:
        raise ValueError("QSA snapshot index/position/pool layout mismatch")
    if not isinstance(snapshot.index_keys, mx.array) or not isinstance(snapshot.pooled_keys, mx.array):
        raise ValueError("QSA snapshot index/position/pool layout mismatch")
    n = int(snapshot.positions.shape[1])
    pad = entry.left_padding[s]
    if pad + n > entry.cap:
        raise ValueError("QSA snapshot exceeds slot capacity")
    complete = n // entry.compress_ratio
    rem = n % entry.compress_ratio
    k_tail = int(snapshot.index_keys.shape[1]) if snapshot.index_keys.ndim == 3 else -1
    compact_32b_snap = (
        snapshot.indexer_32b is not None
        and snapshot.indexer_32b.n_blocks == complete
        and snapshot.pooled_keys.shape == (1, 0, entry.index_head_dim)
        and snapshot.pooled_keys.dtype == entry.dtype
    )
    if (
        snapshot.index_keys.ndim != 3
        or snapshot.index_keys.shape[0] != 1
        or snapshot.index_keys.shape[2] != entry.index_head_dim
        or k_tail < rem
        or k_tail > n
        or snapshot.index_keys.dtype != entry.dtype
        or snapshot.positions.shape != (1, n, 3)
        or snapshot.positions.dtype != mx.int32
        or (
            not compact_32b_snap
            and (
                snapshot.pooled_keys.shape != (1, complete, entry.index_head_dim)
                or snapshot.pooled_keys.dtype != entry.dtype
            )
        )
    ):
        raise ValueError("QSA snapshot index/position/pool layout mismatch")
    if entry.kv_mode != "bf16":
        if (
            not isinstance(snapshot.k, tuple)
            or not isinstance(snapshot.v, tuple)
            or len(snapshot.k) != 3
            or len(snapshot.v) != 3
        ):
            raise ValueError(f"{entry.kv_mode} QSA snapshot must contain packed 3-tuples")
        for target_bank, src_bank in ((entry.k_buf, snapshot.k), (entry.v_buf, snapshot.v)):
            for target, part in zip(target_bank, src_bank):
                if (
                    not isinstance(part, mx.array)
                    or part.shape != (1, n, *target.shape[2:])
                    or part.dtype != target.dtype
                ):
                    raise ValueError(f"{entry.kv_mode} QSA snapshot tensor shape/dtype mismatch")
    else:
        if isinstance(snapshot.k, tuple) or isinstance(snapshot.v, tuple):
            raise ValueError("BF16 QSA cache cannot restore packed quantized snapshot")
        want_kv = (1, n, entry.n_kv_heads, entry.head_dim)
        if (
            not isinstance(snapshot.k, mx.array)
            or not isinstance(snapshot.v, mx.array)
            or snapshot.k.shape != want_kv
            or snapshot.v.shape != want_kv
            or snapshot.k.dtype != entry.dtype
            or snapshot.v.dtype != entry.dtype
        ):
            raise ValueError("BF16 QSA snapshot K/V shape/dtype mismatch")
    if indexer is not None:
        if entry._indexer is not None and entry._indexer is not indexer and any(
            o > p for j, (o, p) in enumerate(zip(entry.offsets, entry.left_padding)) if j != s
        ):
            raise ValueError("the same indexer must be used for a live cache")
    if entry._indexer_32b is not None and (entry.indexer_mode == "rb2_112_32b" or s == 0):
        slot_pad_ok = True if entry.indexer_mode == "rb2_112_32b" else (pad == 0)
        if snapshot.indexer_32b is not None:
            from fast_shared.qsa_indexer_32b import QSAIndexer32BSnapshot

            if not isinstance(snapshot.indexer_32b, QSAIndexer32BSnapshot):
                raise TypeError(
                    f"QSA snapshot indexer_32b must be QSAIndexer32BSnapshot, "
                    f"got {type(snapshot.indexer_32b).__name__}"
                )
            if (
                snapshot.indexer_32b.mode == entry.indexer_mode
                and snapshot.indexer_32b.compress_ratio == entry.compress_ratio
                and slot_pad_ok
                and (entry.b_slots == 1 or int(snapshot.indexer_32b.seed) == entry._indexer_32b.seed)
            ):
                if (
                    entry._indexer_32b.b_slots > 1
                    and snapshot.indexer_32b.calibrated
                    and int(snapshot.indexer_32b.seed) != entry._indexer_32b.seed
                ):
                    raise ValueError(
                        f"Cannot restore snapshot with seed={snapshot.indexer_32b.seed} "
                        f"into multi-slot cache with seed={entry._indexer_32b.seed}"
                    )
                if (
                    snapshot.indexer_32b.calibrated
                    and snapshot.indexer_32b.n_blocks > 0
                    and snapshot.indexer_32b.keys_u64 is None
                ):
                    raise ValueError("Calibrated QSAIndexer32BSnapshot with n_blocks > 0 requires keys_u64")


def _validate_ple_restore(
    ple_state: PLEState,
    snapshot: Any,
    *,
    slot_ids: Sequence[int],
) -> None:
    """Non-mutating Phase-1 validator mirroring `PLEState.restore`."""
    if not isinstance(snapshot, PLESnapshot):
        raise TypeError(f"PLE snapshot must be a PLESnapshot, got {type(snapshot).__name__}")
    total_slots = int(ple_state.conv.shape[0])
    for sid in slot_ids:
        _validate_slot_id(sid, total_slots)
    batch = len(slot_ids)
    if not isinstance(snapshot.conv, mx.array):
        raise TypeError(f"PLE snapshot conv must be mx.array, got {type(snapshot.conv).__name__}")
    if not isinstance(snapshot.prev_tokens, np.ndarray):
        raise TypeError(
            f"PLE snapshot prev_tokens must be np.ndarray, got {type(snapshot.prev_tokens).__name__}"
        )
    if (
        snapshot.conv.shape != (batch, *ple_state.conv.shape[1:])
        or snapshot.conv.dtype != ple_state.conv.dtype
        or snapshot.prev_tokens.shape != (batch, ple_state.prev_tokens.shape[1])
    ):
        raise ValueError("PLE snapshot has a different slot layout")


def _prepare_delta_b1_restore(
    entry: "DeltaSlotCache",
    gs: Any,
    *,
    repeat_b: int = 1,
) -> tuple[mx.array | None, mx.array | tuple[mx.array, ...] | None]:
    """Validate and prepare a `DeltaSlotCache` restore payload without mutating `entry`."""
    norm_live = normalize_gdn_state_mode(entry.state_mode)
    if isinstance(gs, tuple) and len(gs) == 4 and gs[0] == "delta_b1":
        _, snap_mode, conv, rec = gs
        if not isinstance(snap_mode, str):
            raise ValueError(f"Legacy delta_b1 state_mode must be str, got {snap_mode!r}")
        norm_snap = normalize_gdn_state_mode(snap_mode)
        if norm_snap != norm_live:
            raise ValueError(
                f"Legacy delta_b1 mode {snap_mode!r} does not match DeltaSlotCache mode {entry.state_mode!r}"
            )
        if conv is not None:
            _validate_b1_mx_tensor(conv, name="Legacy delta_b1 conv")
        if norm_live in GDN_BLK32_STATE_MODES:
            exp_len = 3 if norm_live == "int8_ef4" else 2
            if rec is None:
                new_rec: mx.array | tuple[mx.array, ...] | None = None
            elif isinstance(rec, tuple):
                if len(rec) != exp_len:
                    raise ValueError(
                        f"Legacy delta_b1 {norm_live!r} rec requires a {exp_len}-tuple, got len={len(rec)}"
                    )
                for idx_p, p in enumerate(rec):
                    _validate_b1_mx_tensor(p, name=f"Legacy delta_b1 {norm_live} rec[{idx_p}]")
                new_rec = tuple(_detach_or_repeat_mx(p, repeat_b) for p in rec)
            else:
                raise ValueError(
                    f"Legacy delta_b1 {norm_live!r} rec must be a {exp_len}-tuple of mx.array or None, "
                    f"got {type(rec).__name__}"
                )
        else:
            exp_dt = mx.bfloat16 if norm_live == "bf16" else mx.float32
            if rec is None:
                new_rec = None
            elif isinstance(rec, tuple):
                raise ValueError(
                    f"Legacy delta_b1 {norm_live!r} rec must be mx.array or None, not tuple"
                )
            else:
                _validate_b1_mx_tensor(rec, name="Legacy delta_b1 rec", expected_dtype=exp_dt)
                new_rec = _detach_or_repeat_mx(rec, repeat_b)
        new_conv = _detach_or_repeat_mx(conv, repeat_b) if conv is not None else None
        return new_conv, new_rec

    if isinstance(gs, DeltaSlotSnapshot):
        if gs.conv is not None:
            _validate_b1_mx_tensor(gs.conv, name="GDN snapshot conv")
        if gs.kind in _COMPRESSED_GDN_SNAPSHOT_KINDS:
            if norm_live != "fp32":
                raise ValueError(
                    f"Compressed GDN snapshot kind {gs.kind!r} requires live fp32 "
                    f"DeltaSlotCache, got mode={entry.state_mode!r}"
                )
            rec_f32 = _decode_resting_gdn_snapshot_rec(gs)
            new_conv = _detach_or_repeat_mx(gs.conv, repeat_b) if gs.conv is not None else None
            new_rec = mx.repeat(rec_f32, repeat_b, axis=0) if repeat_b > 1 else rec_f32
            return new_conv, new_rec
        if gs.kind in _UNCOMPRESSED_GDN_SNAPSHOT_KINDS:
            expected_kind = _expected_gdn_snapshot_kind(norm_live)
            if gs.kind != expected_kind:
                raise ValueError(
                    f"GDN snapshot kind {gs.kind!r} does not match DeltaSlotCache mode {entry.state_mode!r} "
                    f"(expected {expected_kind!r})"
                )
            if gs.kind in ("gdn_i8", "gdn_i8ef4"):
                exp_len = 3 if gs.kind == "gdn_i8ef4" else 2
                if not isinstance(gs.rec, tuple) or len(gs.rec) != exp_len:
                    raise ValueError(f"GDN packed snapshot {gs.kind!r} requires a {exp_len}-tuple of mx.array")
                for idx_p, p in enumerate(gs.rec):
                    _validate_b1_mx_tensor(p, name=f"GDN packed snapshot {gs.kind} rec[{idx_p}]")
                new_rec = tuple(_detach_or_repeat_mx(p, repeat_b) for p in gs.rec)
            else:
                exp_dt = mx.bfloat16 if norm_live == "bf16" else mx.float32
                if gs.rec is None:
                    new_rec = None
                else:
                    _validate_b1_mx_tensor(gs.rec, name="GDN raw snapshot rec", expected_dtype=exp_dt)
                    new_rec = _detach_or_repeat_mx(gs.rec, repeat_b)
            new_conv = _detach_or_repeat_mx(gs.conv, repeat_b) if gs.conv is not None else None
            return new_conv, new_rec
        raise ValueError(f"Unsupported GDN snapshot kind: {gs.kind!r}")

    raise TypeError(f"Unsupported GDN snapshot payload type for DeltaSlotCache: {type(gs).__name__}")


def _import_resting_state_codec():
    """Lazily import `fast_shared._state_codec_neon` so module import stays zero-overhead."""
    from fast_shared import _state_codec_neon as sc

    return sc


def _get_decode_scratch_f32(
    target_shape: tuple[int, ...],
    *avoid_arrays: np.ndarray,
) -> np.ndarray:
    """Return a thread-local writeable C-contiguous float32 scratch buffer avoiding macOS mmap churn."""
    n_elems = int(math.prod(target_shape))
    if n_elems <= 0 or n_elems > _MAX_THREAD_SCRATCH_ELEMS:
        return np.empty(target_shape, dtype=np.float32)
    buf = getattr(_DECODE_SCRATCH_LOCAL, "buf_f32", None)
    if buf is None or int(buf.size) < n_elems or not buf.flags.c_contiguous or not buf.flags.writeable:
        buf = np.empty((n_elems,), dtype=np.float32)
        _DECODE_SCRATCH_LOCAL.buf_f32 = buf
    view = buf[:n_elems].reshape(target_shape)
    for arr in avoid_arrays:
        if np.shares_memory(view, arr):
            return np.empty(target_shape, dtype=np.float32)
    return view


def _is_rht128_fp32_eligible(rec_src: Any) -> bool:
    if not isinstance(rec_src, mx.array):
        return False
    if rec_src.dtype != mx.float32 or rec_src.ndim != 4 or rec_src.size <= 0:
        return False
    _, hv, dv, dk = (int(d) for d in rec_src.shape)
    return hv > 0 and dv > 0 and dk >= _RHT128_MIN_KEY_DIM and (dk % _RHT128_MIN_KEY_DIM) == 0


def _encode_resting_gdn_slot_fp32(
    rec_src: mx.array,
    *,
    slot_id: int | None,
    layer_idx: int,
    min_snr_db: float | None = None,
) -> tuple[str, Any, tuple[int, int] | None] | None:
    """Compress one resting `[1, Hv, Dv, Dk]` FP32 GDN slot via RHT-128 + Layer-0/adaptive FP16 guard.

    Returns ``(kind, rec_payload, codec_meta)`` for compressed snapshots (``'gdn_rht128'`` or
    ``'gdn_fp16'``), or ``None`` when the tensor is ineligible or falls back to lossless raw FP32.
    """
    if not _is_rht128_fp32_eligible(rec_src):
        return None
    shape = tuple(int(d) for d in rec_src.shape)
    if slot_id is not None:
        s = _validate_slot_id(slot_id, shape[0])
    else:
        if shape[0] != 1:
            return None
        s = None

    sc = _import_resting_state_codec()
    valid_min_snr = _validate_min_snr_db(min_snr_db)
    eff_min_snr = sc.RHT128_DEFAULT_MIN_SNR_DB if valid_min_snr is None else valid_min_snr

    mv: memoryview | None = None
    full_np: np.ndarray | None = None
    cand_np: np.ndarray | None = None
    slot_np: np.ndarray | None = None
    try:
        try:
            mv = memoryview(rec_src)
        except (BufferError, TypeError, ValueError):
            mv = None
        if mv is not None and mv.c_contiguous and mv.nbytes == int(rec_src.nbytes):
            full_np = np.frombuffer(mv, dtype=np.float32).reshape(shape)
            cand_np = full_np if s is None else full_np[s : s + 1]
            if cand_np.flags.c_contiguous:
                slot_np = cand_np
        if slot_np is None:
            cand_np = None
            full_np = None
            if mv is not None:
                mv.release()
                mv = None
            sliced = rec_src if s is None else rec_src[s : s + 1]
            contig = mx.contiguous(sliced)
            mx.eval(contig)  # guard: allow-eval
            slot_np = np.ascontiguousarray(np.asarray(contig, dtype=np.float32), dtype=np.float32)

        pkt = sc.encode_resting_state(
            slot_np,
            layer_idx=int(layer_idx),
            min_snr_db=eff_min_snr,
            layer0_passthrough="fp16",
        )
    finally:
        slot_np = None
        cand_np = None
        full_np = None
        if mv is not None:
            mv.release()

    if pkt.mode == sc.RHT128_CODEC_NAME and pkt.codes_i8 is not None and pkt.scales_u16 is not None:
        codes = np.ascontiguousarray(pkt.codes_i8, dtype=np.int8)
        scales = np.ascontiguousarray(pkt.scales_u16, dtype=np.uint16)
        codes.setflags(write=False)
        scales.setflags(write=False)
        return ("gdn_rht128", (codes, scales), (int(pkt.seed), int(pkt.rows_per_head)))
    if pkt.mode == "fp16" and pkt.raw_payload is not None:
        f16_u16 = np.ascontiguousarray(pkt.raw_payload, dtype=np.uint16)
        f16_u16.setflags(write=False)
        return ("gdn_fp16", f16_u16, None)
    return None


def _decode_resting_gdn_snapshot_rec(
    snapshot: "DeltaSlotSnapshot",
    *,
    expected_shape: tuple[int, int, int, int] | None = None,
) -> mx.array:
    """Decode a compressed ``gdn_rht128`` or ``gdn_fp16`` :class:`DeltaSlotSnapshot` back to FP32."""
    sc = _import_resting_state_codec()
    if snapshot.kind == "gdn_rht128":
        if not isinstance(snapshot.rec, tuple) or len(snapshot.rec) != 2:
            raise ValueError("GDN RHT-128 snapshot rec must be a (codes_i8, scales_u16) 2-tuple")
        codes_raw, scales_raw = snapshot.rec
        if isinstance(codes_raw, mx.array):
            if codes_raw.dtype != mx.int8:
                raise ValueError(f"GDN RHT-128 codes must be int8, got {codes_raw.dtype!r}")
            codes_np = np.ascontiguousarray(np.asarray(codes_raw), dtype=np.int8)
        elif isinstance(codes_raw, np.ndarray):
            if codes_raw.dtype != np.int8:
                raise ValueError(f"GDN RHT-128 codes must be int8, got {codes_raw.dtype!r}")
            codes_np = codes_raw if codes_raw.flags.c_contiguous else np.ascontiguousarray(codes_raw, dtype=np.int8)
        else:
            raise ValueError("GDN RHT-128 codes must be an int8 array")

        if isinstance(scales_raw, mx.array):
            if scales_raw.dtype == mx.uint16:
                scales_np = np.ascontiguousarray(np.asarray(scales_raw), dtype=np.uint16)
            elif scales_raw.dtype == mx.float16:
                scales_np = np.ascontiguousarray(np.asarray(scales_raw), dtype=np.float16).view(np.uint16)
            else:
                raise ValueError(f"GDN RHT-128 scales must be uint16/float16, got {scales_raw.dtype!r}")
        elif isinstance(scales_raw, np.ndarray):
            if scales_raw.dtype == np.uint16:
                scales_np = (
                    scales_raw
                    if scales_raw.flags.c_contiguous
                    else np.ascontiguousarray(scales_raw, dtype=np.uint16)
                )
            elif scales_raw.dtype == np.float16:
                scales_np = np.ascontiguousarray(scales_raw, dtype=np.float16).view(np.uint16)
            else:
                raise ValueError(f"GDN RHT-128 scales must be uint16/float16, got {scales_raw.dtype!r}")
        else:
            raise ValueError("GDN RHT-128 scales must be a uint16/float16 array")

        if codes_np.ndim != 4 or int(codes_np.shape[0]) != 1:
            raise ValueError(f"GDN RHT-128 snapshot codes shape mismatch: {codes_np.shape}")
        target_shape = tuple(int(d) for d in codes_np.shape)
        if target_shape[-1] < _RHT128_MIN_KEY_DIM or (target_shape[-1] % _RHT128_MIN_KEY_DIM) != 0:
            raise ValueError(f"GDN RHT-128 snapshot key dim must be a multiple of 128, got {target_shape}")
        if expected_shape is not None and target_shape != expected_shape:
            raise ValueError(
                f"GDN RHT-128 snapshot shape {target_shape} does not match expected {expected_shape}"
            )
        exp_scales_shape = (*target_shape[:-1], target_shape[-1] // _RHT128_GROUP_SIZE)
        if tuple(int(d) for d in scales_np.shape) != exp_scales_shape:
            raise ValueError(
                f"GDN RHT-128 scales shape {scales_np.shape} does not match expected {exp_scales_shape}"
            )
        meta = snapshot.codec_meta
        if not isinstance(meta, tuple) or len(meta) != 2:
            raise ValueError("GDN RHT-128 snapshot requires codec_meta=(seed, rows_per_head)")
        seed_raw, rph_raw = meta
        if (
            isinstance(seed_raw, (bool, np.bool_))
            or not isinstance(seed_raw, (int, np.integer))
            or isinstance(rph_raw, (bool, np.bool_))
            or not isinstance(rph_raw, (int, np.integer))
        ):
            raise ValueError(f"Invalid GDN RHT-128 codec_meta: {meta!r}")
        seed_int = int(seed_raw)
        rph_int = int(rph_raw)
        if not (0 <= seed_int <= 0xFFFFFFFFFFFFFFFF) or not (0 <= rph_int <= 0x7FFFFFFFFFFFFFFF):
            raise ValueError(f"GDN RHT-128 codec_meta out of range: {meta!r}")

        scratch = _get_decode_scratch_f32(target_shape, codes_np, scales_np)
        sc.rht128_decode(
            codes_np,
            scales_np,
            shape=target_shape,
            seed=seed_int,
            rows_per_head=rph_int,
            out=scratch,
        )
        return mx.array(scratch)

    if snapshot.kind == "gdn_fp16":
        rec_raw = snapshot.rec
        if rec_raw is None or isinstance(rec_raw, tuple):
            raise ValueError("GDN FP16 snapshot rec must be a single uint16/float16 array")
        if isinstance(rec_raw, mx.array):
            if rec_raw.dtype not in (mx.uint16, mx.float16):
                raise ValueError(f"GDN FP16 snapshot rec must be uint16/float16, got {rec_raw.dtype!r}")
            target_shape = tuple(int(d) for d in rec_raw.shape)
            if len(target_shape) != 4 or target_shape[0] != 1:
                raise ValueError(f"GDN FP16 snapshot shape mismatch: {target_shape}")
            if expected_shape is not None and target_shape != expected_shape:
                raise ValueError(
                    f"GDN FP16 snapshot shape {target_shape} does not match expected {expected_shape}"
                )
            f16_mx = rec_raw.view(mx.float16) if rec_raw.dtype == mx.uint16 else rec_raw
            return _detach_copy(f16_mx.astype(mx.float32))  # guard: allow-fp32
        if not isinstance(rec_raw, np.ndarray) or rec_raw.dtype not in (np.uint16, np.float16):
            raise ValueError("GDN FP16 snapshot rec must be a uint16/float16 array")
        target_shape = tuple(int(d) for d in rec_raw.shape)
        if len(target_shape) != 4 or target_shape[0] != 1:
            raise ValueError(f"GDN FP16 snapshot shape mismatch: {target_shape}")
        if expected_shape is not None and target_shape != expected_shape:
            raise ValueError(
                f"GDN FP16 snapshot shape {target_shape} does not match expected {expected_shape}"
            )
        u16_np = (
            rec_raw
            if (rec_raw.dtype == np.uint16 and rec_raw.flags.c_contiguous)
            else (
                np.ascontiguousarray(rec_raw, dtype=np.float16).view(np.uint16)
                if rec_raw.dtype == np.float16
                else np.ascontiguousarray(rec_raw, dtype=np.uint16)
            )
        )
        scratch = _get_decode_scratch_f32(target_shape, u16_np)
        pkt = sc.RestingStatePacket(
            mode="fp16",
            fp16_passthrough=True,
            shape=target_shape,
            seed=0,
            rows_per_head=0,
            codes_i8=None,
            scales_u16=None,
            raw_payload=u16_np,
            snr_db=float("nan"),
            raw_nbytes=int(u16_np.size) * 4,
            compressed_nbytes=int(u16_np.nbytes),
            fallback_reason="",
            isa="",
        )
        sc.decode_resting_state(pkt, out=scratch)
        return mx.array(scratch)

    raise ValueError(f"Unsupported compressed GDN snapshot kind: {snapshot.kind!r}")


def snapshot_nbytes(obj: Any) -> int:
    """Recursively measure exact byte footprint of a Qwen4 prefix snapshot payload."""
    if obj is None or isinstance(obj, (int, float, bool, str, np.generic)):
        return 0
    if isinstance(obj, (bytes, bytearray)):
        return len(obj)
    if isinstance(obj, memoryview):
        return int(obj.nbytes)
    cls = type(obj)
    if cls.__name__.lower().endswith("dtype") and str(getattr(cls, "__module__", "")).startswith(
        ("mlx", "numpy")
    ):
        return 0
    nb = getattr(obj, "nbytes", None)
    if isinstance(nb, int) and not isinstance(nb, bool):
        return nb
    if isinstance(obj, (tuple, list)):
        return sum(snapshot_nbytes(item) for item in obj)
    if isinstance(obj, dict):
        return sum(snapshot_nbytes(val) for val in obj.values())
    raise TypeError(
        f"Cannot determine exact byte size for snapshot payload of type {type(obj).__name__}"
    )


class DeltaSlotCache:
    """Keep the convolution window and recurrence state between calls."""

    def __init__(
        self,
        state_mode: str = "fp32",
        conv_state: mx.array | None = None,
        rec_state: mx.array | tuple[mx.array, ...] | None = None,
        *,
        replay_ring: ReplaySsmRingBuffer | None = None,
        replay_window: int = 16,
        eff_state_mode: str | None = None,
        layer_idx: int = 1,
    ) -> None:
        if int(replay_window) < 1:
            raise ValueError(f"replay_window must be >= 1, got {replay_window}")
        self.state_mode: str = str(state_mode)
        self.conv_state: mx.array | None = conv_state
        self._rec_state: mx.array | tuple[mx.array, ...] | None = rec_state
        self.replay_ring: ReplaySsmRingBuffer | None = replay_ring
        self.replay_window: int = int(replay_window)
        self._eff_state_mode: str | None = eff_state_mode
        self.layer_idx: int = _validate_layer_idx(layer_idx)

    def _raw_rec_base(self) -> mx.array | tuple[mx.array, ...] | None:
        return self._rec_state

    def _set_raw_rec_base(self, value: mx.array | tuple[mx.array, ...] | None) -> None:
        self._rec_state = value

    def flush_replay_ring(self, *, eff_mode: str | None = None) -> None:
        """Flush any deferred ReplaySSM ring entries into `_rec_state` in FP32."""
        if self.replay_ring is not None and self.replay_ring.has_pending:
            mode = (
                eff_mode
                if eff_mode is not None
                else (self._eff_state_mode if self._eff_state_mode is not None else self.state_mode)
            )
            self._rec_state = self.replay_ring.flush(
                self._rec_state,
                state_mode=mode,
                exact_order=False,
            )

    @property
    def rec_state(self) -> mx.array | tuple[mx.array, ...] | None:
        self.flush_replay_ring()
        return self._rec_state

    @rec_state.setter
    def rec_state(self, value: mx.array | tuple[mx.array, ...] | None) -> None:
        if self.replay_ring is not None:
            self.replay_ring.reset()
        self._rec_state = value


@dataclass(frozen=True)
class DeltaSlotSnapshot:
    """Detached single-slot GDN state (`gdn_raw` / `gdn_i8` / `gdn_i8ef4` / `gdn_rht128` / `gdn_fp16`) accountable by `PrefixTree`."""

    kind: str
    conv: mx.array | None
    rec: mx.array | np.ndarray | tuple[mx.array, ...] | tuple[np.ndarray, ...] | None
    codec_meta: tuple[int, int] | None = None

    @property
    def is_compressed(self) -> bool:
        return self.kind in _COMPRESSED_GDN_SNAPSHOT_KINDS

    @property
    def nbytes(self) -> int:
        conv_bytes = int(self.conv.nbytes) if self.conv is not None else 0
        if self.rec is None:
            rec_bytes = 0
        elif isinstance(self.rec, tuple):
            rec_bytes = sum(int(part.nbytes) for part in self.rec if part is not None)
        else:
            rec_bytes = int(self.rec.nbytes)
        return conv_bytes + rec_bytes

    def arrays(self) -> list[mx.array]:
        out: list[mx.array] = []
        if isinstance(self.conv, mx.array):
            out.append(self.conv)
        if isinstance(self.rec, tuple):
            for part in self.rec:
                if isinstance(part, mx.array):
                    out.append(part)
        elif isinstance(self.rec, mx.array):
            out.append(self.rec)
        return out


class RollingDeltaSlotCache:
    """Fixed `[B_slots, ...]` GDN conv and recurrence banks with raw-bit slot isolation."""

    def __init__(
        self,
        b_slots: int,
        conv_depth: int,
        channels: int,
        hv: int,
        dv: int,
        dk: int,
        *,
        state_mode: str = "fp32",
        conv_dtype: mx.Dtype = mx.bfloat16,
        replay_window: int | None = None,
        layer_idx: int = 1,
        resting_snapshot_codec: bool | str = "auto",
    ) -> None:
        if min(b_slots, channels, hv, dv, dk) <= 0 or conv_depth < 0:
            raise ValueError("invalid RollingDeltaSlotCache dimensions")
        self.layer_idx = _validate_layer_idx(layer_idx)
        resolve_resting_gdn_codec(resting_snapshot_codec)
        self.resting_snapshot_codec: bool | str = (
            resting_snapshot_codec
            if isinstance(resting_snapshot_codec, bool)
            else str(resting_snapshot_codec).strip().lower()
        )
        self.b_slots = int(b_slots)
        self.conv_depth = int(conv_depth)
        self.channels = int(channels)
        self.hv = int(hv)
        self.dv = int(dv)
        self.dk = int(dk)
        self.state_mode = normalize_gdn_state_mode(state_mode)
        if self.state_mode in GDN_BLK32_STATE_MODES and (self.dk < 32 or self.dk % 32 != 0):
            self.state_mode = "fp32"
        self.conv_dtype = conv_dtype
        _, eff_replay_w = resolve_replay_ssm_policy(
            b_slots=self.b_slots,
            has_rollback=True,
            window_size=replay_window,
        )
        self.replay_window: int = int(eff_replay_w)
        self.replay_ring: ReplaySsmRingBuffer | None = None
        self._eff_state_mode: str = self.state_mode
        self.conv_state = mx.zeros(
            (self.b_slots, self.conv_depth, self.channels), dtype=conv_dtype
        )
        self.rec_codes: mx.array | None = None
        self.rec_scales: mx.array | None = None
        self.rec_ef: mx.array | None = None
        self.rec_state: mx.array | None = None
        if self.state_mode in GDN_BLK32_STATE_MODES:
            self.rec_codes, self.rec_scales, self.rec_ef = self._zero_blk32(self.b_slots)
        else:
            st_dt = mx.bfloat16 if self.state_mode == "bf16" else mx.float32
            self.rec_state = mx.zeros(
                (self.b_slots, self.hv, self.dv, self.dk), dtype=st_dt
            )

    @property
    def snapshot_kind(self) -> str:
        if self.state_mode == "int8_ef4":
            return "gdn_i8ef4"
        if self.state_mode == "int8_blk32":
            return "gdn_i8"
        return "gdn_raw"

    def _zero_blk32(self, n: int) -> tuple[mx.array, mx.array, mx.array | None]:
        shape = (n, self.hv, self.dv)
        return (
            mx.zeros((*shape, self.dk), dtype=mx.int8),
            mx.zeros((*shape, self.dk // 32), dtype=mx.bfloat16),
            mx.zeros((*shape, self.dk // 4), dtype=mx.uint16)
            if self.state_mode == "int8_ef4"
            else None,
        )

    def _blk32_pools(self) -> tuple[mx.array, ...]:
        assert self.rec_codes is not None and self.rec_scales is not None
        if self.rec_ef is None:
            return (self.rec_codes, self.rec_scales)
        return (self.rec_codes, self.rec_scales, self.rec_ef)

    def write_slots(self, slot_idx: mx.array, rec: mx.array | tuple[mx.array, ...]) -> None:
        if isinstance(rec, tuple):
            pools = self._blk32_pools()
            if len(rec) != len(pools):
                raise ValueError("GDN packed state tuple does not match pool layout")
            for pool, part in zip(pools, rec):
                pool[slot_idx] = part
        else:
            assert self.rec_state is not None
            self.rec_state[slot_idx] = (
                rec if rec.dtype == self.rec_state.dtype else rec.astype(self.rec_state.dtype)
            )

    def _raw_rec_base(self, slot_ids=None) -> mx.array | tuple[mx.array, ...]:
        if slot_ids is None:
            if self.state_mode in GDN_BLK32_STATE_MODES:
                return self._blk32_pools()
            assert self.rec_state is not None
            return self.rec_state
        idx = mx.array(slot_ids, dtype=mx.int32) if not isinstance(slot_ids, mx.array) else slot_ids
        if self.state_mode in GDN_BLK32_STATE_MODES:
            return tuple(mx.take(p, idx, axis=0) for p in self._blk32_pools())
        assert self.rec_state is not None
        return mx.take(self.rec_state, idx, axis=0)

    def flush_replay_ring(self, *, eff_mode: str | None = None) -> None:
        """Flush any pending per-slot ragged ReplaySSM ring entries into the rolling bank (`fs-9sq4`)."""
        if self.replay_ring is not None and self.replay_ring.has_pending:
            mode = eff_mode or self._eff_state_mode or self.state_mode
            base = self._raw_rec_base()
            flushed = self.replay_ring.flush(
                base,
                state_mode=mode,
                exact_order=False,
            )
            if flushed is not None:
                self.write_slots(mx.arange(self.b_slots, dtype=mx.int32), flushed)

    def commit_replay_ragged(
        self,
        k_acc: mx.array,
        vt_acc: mx.array,
        *,
        valid_lengths: Sequence[int] | mx.array,
        slot_ids: Sequence[int] | None = None,
        g_acc: mx.array | None = None,
        log_g_acc: mx.array | None = None,
        eff_mode: str | None = None,
    ) -> bool:
        """Append per-slot ragged accepted deltas into the rolling ReplaySSM ring (`W=8` cap at `B>=16`)."""
        mode = eff_mode or self._eff_state_mode or self.state_mode
        if self.replay_ring is None:
            self.replay_ring = ReplaySsmRingBuffer(window_size=self.replay_window)
        if slot_ids is not None:
            slots = _slot_ids(slot_ids, len(slot_ids), self.b_slots)
            if len(slots) != self.b_slots or slots != tuple(range(self.b_slots)):
                _, a_len, hk, dk = (int(d) for d in k_acc.shape)
                hv, dv = int(vt_acc.shape[2]), int(vt_acc.shape[3])
                full_k = mx.zeros((self.b_slots, a_len, hk, dk), dtype=k_acc.dtype)
                full_vt = mx.zeros((self.b_slots, a_len, hv, dv), dtype=vt_acc.dtype)
                idx = mx.array(slots, dtype=mx.int32)
                full_k[idx] = k_acc
                full_vt[idx] = vt_acc
                if isinstance(valid_lengths, mx.array):
                    mx.eval(valid_lengths)  # guard: allow-eval
                    v_sub = [int(x) for x in valid_lengths.tolist()]
                else:
                    v_sub = [int(x) for x in valid_lengths]
                full_vl = [0] * self.b_slots
                for s_i, na in zip(slots, v_sub):
                    full_vl[s_i] = na
                if log_g_acc is not None:
                    full_lg = mx.zeros((self.b_slots, a_len, hv), dtype=mx.float32)  # guard: allow-fp32
                    full_lg[idx] = log_g_acc.astype(mx.float32)  # guard: allow-fp32
                    k_acc, vt_acc, log_g_acc, g_acc, valid_lengths = full_k, full_vt, full_lg, None, full_vl
                else:
                    assert g_acc is not None
                    full_g = mx.ones((self.b_slots, a_len, hv), dtype=mx.float32)  # guard: allow-fp32
                    full_g[idx] = g_acc.astype(mx.float32)  # guard: allow-fp32
                    k_acc, vt_acc, g_acc, log_g_acc, valid_lengths = full_k, full_vt, full_g, None, full_vl
        base = self._raw_rec_base()
        new_base, flushed = self.replay_ring.append_and_maybe_flush_ragged(
            base,
            k_acc,
            vt_acc,
            valid_lengths=valid_lengths,
            g=g_acc,
            log_g=log_g_acc,
            state_mode=mode,
            exact_order=False,
        )
        if flushed and new_base is not None:
            self.write_slots(mx.arange(self.b_slots, dtype=mx.int32), new_base)
        return flushed

    def reset_slots(self, slot_ids) -> None:
        slots = tuple(slot_ids)
        if not slots:
            return
        slots = _slot_ids(slots, len(slots), self.b_slots)
        if self.replay_ring is not None and self.replay_ring.has_pending:
            self.replay_ring.reset_slots(slots)
        idx = mx.array(slots, dtype=mx.int32)
        n = len(slots)
        self.conv_state[idx] = mx.zeros(
            (n, self.conv_depth, self.channels), dtype=self.conv_dtype
        )
        if self.state_mode in GDN_BLK32_STATE_MODES:
            codes, scales, ef = self._zero_blk32(n)
            self.rec_codes[idx] = codes
            self.rec_scales[idx] = scales
            if self.rec_ef is not None and ef is not None:
                self.rec_ef[idx] = ef
        else:
            assert self.rec_state is not None
            self.rec_state[idx] = mx.zeros(
                (n, self.hv, self.dv, self.dk), dtype=self.rec_state.dtype
            )

    def snapshot_slot(
        self,
        slot_id: int,
        *,
        materialize: bool = True,
        compress_gdn_state: bool | str | None = None,
        min_snr_db: float | None = None,
        layer_idx: int | None = None,
    ) -> DeltaSlotSnapshot:
        """Capture detached single-slot GDN state; compresses resting FP32 Dk=128 via RHT-128 when enabled."""
        s = _validate_slot_id(slot_id, self.b_slots)
        eff_layer_idx = self.layer_idx if layer_idx is None else _validate_layer_idx(layer_idx)
        eff_codec = resolve_resting_gdn_codec(
            self.resting_snapshot_codec if compress_gdn_state is None else compress_gdn_state
        )
        eff_min_snr = _validate_min_snr_db(min_snr_db)
        self.flush_replay_ring()
        conv = _detach_copy(self.conv_state[s : s + 1])
        if self.state_mode in GDN_BLK32_STATE_MODES:
            rec: Any = tuple(
                _detach_copy(pool[s : s + 1]) for pool in self._blk32_pools()
            )
            snap = DeltaSlotSnapshot(self.snapshot_kind, conv, rec)
        else:
            assert self.rec_state is not None
            encoded = (
                _encode_resting_gdn_slot_fp32(
                    self.rec_state,
                    slot_id=s,
                    layer_idx=eff_layer_idx,
                    min_snr_db=eff_min_snr,
                )
                if (
                    eff_codec == RESTING_GDN_CODEC_RHT128
                    and self.state_mode == "fp32"
                    and self.rec_state.dtype == mx.float32
                )
                else None
            )
            if encoded is not None:
                snap_kind, snap_rec, codec_meta = encoded
                snap = DeltaSlotSnapshot(snap_kind, conv, snap_rec, codec_meta=codec_meta)
            else:
                rec = _detach_copy(self.rec_state[s : s + 1])
                snap = DeltaSlotSnapshot(self.snapshot_kind, conv, rec)
        if materialize:
            arrs = snap.arrays()
            if arrs:
                mx.eval(*arrs)  # guard: allow-eval
        return snap

    def _prepare_restore(
        self, snapshot: DeltaSlotSnapshot
    ) -> tuple[mx.array, mx.array | tuple[mx.array, ...]]:
        """Validate and decode `snapshot` without mutating this cache's banks or replay ring."""
        if not isinstance(snapshot, DeltaSlotSnapshot):
            raise TypeError("snapshot must be a DeltaSlotSnapshot")
        if (
            not isinstance(snapshot.conv, mx.array)
            or snapshot.conv.shape != (1, self.conv_depth, self.channels)
            or snapshot.conv.dtype != self.conv_dtype
        ):
            raise ValueError("GDN snapshot conv shape/dtype mismatch")
        if snapshot.kind in _COMPRESSED_GDN_SNAPSHOT_KINDS:
            if self.state_mode != "fp32" or self.rec_state is None or self.rec_state.dtype != mx.float32:
                raise ValueError(
                    f"Compressed GDN snapshot kind {snapshot.kind!r} requires live fp32 state, "
                    f"got mode={self.state_mode!r}"
                )
            rec_f32 = _decode_resting_gdn_snapshot_rec(
                snapshot, expected_shape=(1, self.hv, self.dv, self.dk)
            )
            return snapshot.conv, rec_f32
        if snapshot.kind != self.snapshot_kind:
            raise ValueError(
                f"GDN snapshot kind {snapshot.kind!r} does not match live mode {self.snapshot_kind!r}"
            )
        if self.state_mode in GDN_BLK32_STATE_MODES:
            pools = self._blk32_pools()
            if not isinstance(snapshot.rec, tuple) or len(snapshot.rec) != len(pools):
                raise ValueError("GDN packed snapshot tuple mismatch")
            for pool, part in zip(pools, snapshot.rec):
                if (
                    not isinstance(part, mx.array)
                    or part.shape != (1, *pool.shape[1:])
                    or part.dtype != pool.dtype
                ):
                    raise ValueError("GDN packed snapshot part shape/dtype mismatch")
            return snapshot.conv, snapshot.rec
        assert self.rec_state is not None
        if (
            not isinstance(snapshot.rec, mx.array)
            or snapshot.rec.shape != (1, self.hv, self.dv, self.dk)
            or snapshot.rec.dtype != self.rec_state.dtype
        ):
            raise ValueError("GDN dense snapshot shape/dtype mismatch")
        return snapshot.conv, snapshot.rec

    def _apply_prepared_restore(
        self,
        slots: Sequence[int],
        conv: mx.array,
        rec: mx.array | tuple[mx.array, ...],
    ) -> None:
        if not slots:
            return
        if self.replay_ring is not None and self.replay_ring.has_pending:
            self.replay_ring.reset_slots(tuple(slots))
        if self.state_mode in GDN_BLK32_STATE_MODES:
            pools = self._blk32_pools()
            assert isinstance(rec, tuple)
            for s in slots:
                self.conv_state[s] = conv[0]
                for pool, part in zip(pools, rec):
                    pool[s] = part[0]
        else:
            assert self.rec_state is not None and isinstance(rec, mx.array)
            for s in slots:
                self.conv_state[s] = conv[0]
                self.rec_state[s] = rec[0]

    def restore_slot(self, slot_id: int, snapshot: DeltaSlotSnapshot) -> None:
        """Restore raw or RHT-128/FP16 resting snapshot into `slot_id` (active state stays exact FP32)."""
        s = _validate_slot_id(slot_id, self.b_slots)
        conv, rec = self._prepare_restore(snapshot)
        self._apply_prepared_restore((s,), conv, rec)

    def extract_b1_cache(self, slot_id: int) -> DeltaSlotCache:
        """Copy one slot's active uncompressed GDN state into an ordinary `B=1` `DeltaSlotCache`."""
        snap = self.snapshot_slot(slot_id, materialize=False, compress_gdn_state=False)
        return DeltaSlotCache(
            state_mode=self.state_mode,
            conv_state=snap.conv,
            rec_state=snap.rec,
            layer_idx=self.layer_idx,
        )


class Qwen4GatedDeltaNet(nn.Module):
    def __init__(self, config: Qwen4Config, layer_idx: int = 0):
        super().__init__()
        self.layer_idx = layer_idx
        self.hk = config.linear_num_key_heads
        self.hv = config.linear_num_value_heads
        self.dk = config.linear_key_head_dim
        self.dv = config.linear_value_head_dim
        self.kernel_size = config.linear_conv_kernel_dim
        self.channels = 2 * self.hk * self.dk + self.hv * self.dv
        self.in_proj_qkv = nn.Linear(config.hidden_size, self.channels, bias=False)
        self.in_proj_z = nn.Linear(config.hidden_size, self.hv * self.dv, bias=False)
        self.in_proj_b = nn.Linear(config.hidden_size, self.hv, bias=False)
        self.in_proj_a = nn.Linear(config.hidden_size, self.hv, bias=False)
        self.out_proj = nn.Linear(self.hv * self.dv, config.hidden_size, bias=False)
        self.conv1d = nn.Conv1d(
            self.channels,
            self.channels,
            self.kernel_size,
            groups=self.channels,
            bias=False,
        )
        self.A_log = mx.zeros((self.hv,))
        self.dt_bias = mx.zeros((self.hv,))
        self.norm = RMSNormGated(
            mx.ones((self.dv,)),
            eps=config.rms_norm_eps,
            activation=config.output_gate_type,
            bf16_exact=True,
        )
        self._packed = None
        self._pre_sources = None
        self.gdn_chunkwise_wy: str | bool = "auto"

    def _pre_params(self, dtype):
        src = self._pre_sources
        if (
            src is None
            or src[0] is not self.conv1d.weight
            or src[1] is not self.A_log
            or src[2] is not self.dt_bias
            or src[3] != dtype
        ):
            cw = self.conv1d.weight[..., 0]
            cw = mx.contiguous(cw if cw.dtype == dtype else cw.astype(dtype))
            alog = (
                self.A_log
                if self.A_log.dtype == mx.float32
                else self.A_log.astype(mx.float32)
            )
            dtb = (
                self.dt_bias
                if self.dt_bias.dtype == mx.float32
                else self.dt_bias.astype(mx.float32)
            )
            object.__setattr__(self, "_pre_cached", (cw, alog, dtb))
            object.__setattr__(
                self,
                "_pre_sources",
                (self.conv1d.weight, self.A_log, self.dt_bias, dtype),
            )
        return self._pre_cached

    def _projections(self):
        return [(n, getattr(self, f"in_proj_{n}")) for n in ("qkv", "z", "b", "a")]

    def pack(self, *, release_sources=False):
        projections = self._projections()
        _pack_into(
            self,
            projections,
            release_sources=release_sources,
            sources=[(self, f"in_proj_{name}") for name, _ in projections],
        )
        return self

    def state_mode(self, mode):
        mode = gdn_layer_state_mode(normalize_gdn_state_mode(mode), self.layer_idx)
        return "fp32" if self.layer_idx == 0 else mode

    def __call__(
        self,
        x,
        cache: DeltaSlotCache | RollingDeltaSlotCache | None = None,
        *,
        slot_ids=None,
        active_mask=None,
        valid_lengths=None,
        fast_b1=False,
        exact=None,
        exact_verify=False,
        gdn_sink=None,
        tree_parent_ids=None,
        verify_exact_order: bool | None = None,
        deferred_replay: bool = False,
    ):
        b, t, _ = x.shape
        if t == 0:
            return x
        eff_verify_exact = (
            bool(verify_exact_order)
            if verify_exact_order is not None
            else not (
                deferred_replay
                or tree_parent_ids is not None
                or isinstance(cache, RollingDeltaSlotCache)
                or b > 1
            )
        )
        if exact_verify and not eff_verify_exact:
            if not (1 <= t <= 32):
                raise ValueError(
                    f"GDN Tree-WY verify requires 1 <= T <= 32; got {(b, t)}"
                )
            p = _project(x, self._projections(), self._packed, exact=(b == 1))
            is_rolling = isinstance(cache, RollingDeltaSlotCache)
            if is_rolling:
                eff_slots = (
                    _slot_ids(slot_ids, b, cache.b_slots)
                    if slot_ids is not None
                    else tuple(range(b))
                )
                s_idx = mx.array(eff_slots, dtype=mx.int32)
                orig_conv = mx.take(cache.conv_state, s_idx, axis=0)
                orig_rec = cache._raw_rec_base(eff_slots)
            else:
                eff_slots = None
                orig_conv = None if cache is None else cache.conv_state
                orig_rec = None if cache is None else cache._raw_rec_base()
            conv_cur = (
                mx.zeros((b, self.kernel_size - 1, self.channels), dtype=p["qkv"].dtype)
                if orig_conv is None
                else orig_conv
            )
            eff_mode = "fp32" if cache is None else self.state_mode(cache.state_mode)
            if cache is not None:
                cache._eff_state_mode = eff_mode
            conv_window = mx.concatenate([conv_cur, p["qkv"]], axis=1)
            if tree_parent_ids is not None:
                from fast_shared.gdn_kernels import compute_gdn_gates, normalize_gdn_qk

                hist_len = self.kernel_size - 1
                if isinstance(tree_parent_ids, mx.array):
                    p_arr = (
                        tree_parent_ids
                        if tree_parent_ids.dtype == mx.int32
                        else tree_parent_ids.astype(mx.int32)
                    )
                    p_2d = (
                        mx.broadcast_to(p_arr[None, :], (b, t))
                        if p_arr.ndim == 1
                        else mx.broadcast_to(p_arr, (b, t))
                    )
                else:
                    p_np = np.asarray(tree_parent_ids, dtype=np.int32)
                    if p_np.ndim == 1:
                        p_np = np.broadcast_to(p_np[None, :], (b, t))
                    p_2d = mx.array(np.ascontiguousarray(p_np, dtype=np.int32), dtype=mx.int32)
                w_2d = self.conv1d.weight[..., 0].astype(mx.float32)  # guard: allow-fp32
                cur = mx.broadcast_to(mx.arange(t, dtype=mx.int32)[None, :], (b, t))
                past = mx.zeros((b, t), dtype=mx.int32)
                acc = (
                    mx.take_along_axis(conv_window, (hist_len + cur)[:, :, None], axis=1).astype(
                        mx.float32
                    )  # guard: allow-fp32
                    * w_2d[:, self.kernel_size - 1][None, None, :]
                )
                neg_one = mx.array(-1, dtype=mx.int32)
                zero_i = mx.array(0, dtype=mx.int32)
                for step in range(1, self.kernel_size):
                    in_tree = cur >= 0
                    safe_cur = mx.maximum(cur, zero_i)
                    next_p = mx.take_along_axis(p_2d, safe_cur, axis=1)
                    cur = mx.where(in_tree, next_p, neg_one)
                    past = mx.where(cur < 0, past + 1, zero_i)
                    tap_idx = mx.where(cur >= 0, hist_len + cur, mx.maximum(hist_len - past, zero_i))
                    tap_val = mx.take_along_axis(conv_window, tap_idx[:, :, None], axis=1).astype(
                        mx.float32
                    )  # guard: allow-fp32
                    acc = acc + tap_val * w_2d[:, self.kernel_size - 1 - step][None, None, :]
                cout = nn.silu(acc.astype(conv_window.dtype))
                qr, kr, vr = mx.split(cout, [self.hk * self.dk, 2 * self.hk * self.dk], axis=-1)
                q_all, k_all = normalize_gdn_qk(
                    qr.reshape(b, t, self.hk, self.dk),
                    kr.reshape(b, t, self.hk, self.dk),
                    self.dk**-0.5,
                    1e-6 / self.dk,
                    bf16_exact=True,
                )
                v_all = vr.reshape(b, t, self.hv, self.dv)
                g_all, beta_all = compute_gdn_gates(
                    self.A_log, p["a"], self.dt_bias, p["b"], bf16_exact=True
                )
            elif self.dk == self.dv:
                conv_w, alog, dtb = self._pre_params(p["qkv"].dtype)
                q_all, k_all, v_all, g_all, beta_all, _ = fused_gdn_pre_recurrence(
                    p["qkv"],
                    conv_cur,
                    _batch_slots(b),
                    conv_w,
                    p["a"],
                    p["b"],
                    alog,
                    dtb,
                    hk=self.hk,
                    hv=self.hv,
                    head_dim=self.dk,
                    inv_scale=self.dk**-0.5,
                    rms_eps=1e-6 / self.dk,
                    valid_lengths=None,
                    bf16_exact=True,
                    conv_w_contiguous=True,
                )
            else:
                q_all, k_all, v_all, g_all, beta_all, _ = self._unequal_heads(
                    p, conv_cur, None
                )
            ring_buf = None if cache is None else cache.replay_ring
            if is_rolling and ring_buf is not None and ring_buf.has_pending and eff_slots is not None:
                sliced = ring_buf.slice_slots(eff_slots)
                if sliced is not None:
                    rk_s, rvt_s, rlg_s, rlens_s = sliced
                    y, v_tilde = gdn_tree_wy_verify(
                        q_all,
                        k_all,
                        v_all,
                        g_all,
                        beta_all,
                        orig_rec,
                        tree_parent_ids,
                        state_mode=eff_mode,
                        exact_order=False,
                        ring_k=rk_s,
                        ring_v_tilde=rvt_s,
                        ring_log_g=rlg_s,
                        ring_lengths=rlens_s,
                    )
                else:
                    y, v_tilde = gdn_tree_wy_verify(
                        q_all,
                        k_all,
                        v_all,
                        g_all,
                        beta_all,
                        orig_rec,
                        tree_parent_ids,
                        state_mode=eff_mode,
                        exact_order=False,
                    )
            else:
                y, v_tilde = gdn_tree_wy_verify(
                    q_all,
                    k_all,
                    v_all,
                    g_all,
                    beta_all,
                    orig_rec,
                    tree_parent_ids,
                    state_mode=eff_mode,
                    exact_order=False,
                    ring_buffer=ring_buf,
                )
            if gdn_sink is not None:
                log_g_all = mx.log(
                    mx.maximum(
                        g_all.astype(mx.float32),  # guard: allow-fp32
                        mx.array(1e-30, dtype=mx.float32),  # guard: allow-fp32
                    )
                )
                p_rec = (
                    tree_parent_ids
                    if (tree_parent_ids is None or isinstance(tree_parent_ids, mx.array))
                    else mx.array(np.asarray(tree_parent_ids, dtype=np.int32), dtype=mx.int32)
                )
                gdn_sink[self.layer_idx] = _GdnVerifyRecord(
                    orig_conv=orig_conv,
                    orig_rec=orig_rec,
                    conv_window=conv_window,
                    q=q_all,
                    k=k_all,
                    v=v_all,
                    g=g_all,
                    beta=beta_all,
                    kernel_size=self.kernel_size,
                    eff_mode=eff_mode,
                    exact_order=False,
                    parent_ids=p_rec,
                    deferred_replay=bool(deferred_replay),
                    v_tilde=v_tilde,
                    log_g=log_g_all,
                )
            z = p["z"].reshape(y.shape)
            if (
                b == 1
                and y.dtype == mx.bfloat16
                and z.dtype == mx.bfloat16
                and self.hv == 32
                and self.dv == 128
                and self.norm.activation == "sigmoid"
                and self.norm.bf16_exact
                and mx.default_device() == mx.gpu
                and mx.metal.is_available()
            ):
                normed = b1.gdn_rms_gate(y, z, self.norm)
            else:
                normed = self.norm(y, z)
            if b == 1:
                return _exact_linear(self.out_proj, normed.reshape(1, t, -1))
            return self.out_proj(normed.reshape(b, t, -1))
        if exact_verify:
            if isinstance(cache, DeltaSlotCache) and cache.replay_ring is not None and cache.replay_ring.has_pending:
                cache.flush_replay_ring(eff_mode=self.state_mode(cache.state_mode))
            if b != 1 or not (1 <= t <= 5):
                raise ValueError(
                    f"GDN exact_verify requires B == 1 and 1 <= T <= 5; got {(b, t)}"
                )
            if isinstance(cache, RollingDeltaSlotCache):
                raise ValueError("GDN exact_verify requires DeltaSlotCache, not RollingDeltaSlotCache")
            p = _project(x, self._projections(), self._packed, exact=True)
            orig_conv = None if cache is None else cache.conv_state
            orig_rec = None if cache is None else cache.rec_state
            conv_cur = (
                mx.zeros((1, self.kernel_size - 1, self.channels), dtype=p["qkv"].dtype)
                if orig_conv is None
                else orig_conv
            )
            rec_cur = orig_rec
            eff_mode = "fp32" if cache is None else self.state_mode(cache.state_mode)
            if t > 1 and eff_mode == "fp32" and self.dk == self.dv == 128:
                # Single-scan exact FP32 GDN: 0.0 ULP identical to T sequential T=1 scans
                # (no inter-step state requantization in fp32), cutting state DRAM traffic
                # from T*(R+W) to 1*(R+W) on full accept and 2*(R+W) on partial accept.
                conv_w, alog, dtb = self._pre_params(p["qkv"].dtype)
                q_all, k_all, v_all, g_all, beta_all, tail_all = fused_gdn_pre_recurrence(
                    p["qkv"],
                    conv_cur,
                    _batch_slots(1),
                    conv_w,
                    p["a"],
                    p["b"],
                    alog,
                    dtb,
                    hk=self.hk,
                    hv=self.hv,
                    head_dim=self.dk,
                    inv_scale=self.dk**-0.5,
                    rms_eps=1e-6 / self.dk,
                    valid_lengths=None,
                    bf16_exact=True,
                    conv_w_contiguous=True,
                )
                y, rec_end = gdn_delta_update(
                    q_all,
                    k_all,
                    v_all,
                    g_all,
                    beta_all,
                    orig_rec,
                    state_mode=eff_mode,
                    exact_order=True,
                )
                if cache is not None:
                    cache.conv_state, cache.rec_state = tail_all, rec_end
                if gdn_sink is not None:
                    gdn_sink[self.layer_idx] = _GdnVerifyRecord(
                        orig_conv=orig_conv,
                        orig_rec=orig_rec,
                        conv_window=mx.concatenate([conv_cur, p["qkv"]], axis=1),
                        q=q_all,
                        k=k_all,
                        v=v_all,
                        g=g_all,
                        beta=beta_all,
                        kernel_size=self.kernel_size,
                        eff_mode=eff_mode,
                    )
            else:
                prefix_states = [(orig_conv, orig_rec)]
                y_parts = []
                for j in range(t):
                    p_j = {name: val[:, j : j + 1, :] for name, val in p.items()}
                    if self.dk == self.dv:
                        conv_w, alog, dtb = self._pre_params(p_j["qkv"].dtype)
                        q_j, k_j, v_j, g_j, beta_j, tail_j = fused_gdn_pre_recurrence(
                            p_j["qkv"],
                            conv_cur,
                            _batch_slots(1),
                            conv_w,
                            p_j["a"],
                            p_j["b"],
                            alog,
                            dtb,
                            hk=self.hk,
                            hv=self.hv,
                            head_dim=self.dk,
                            inv_scale=self.dk**-0.5,
                            rms_eps=1e-6 / self.dk,
                            valid_lengths=None,
                            bf16_exact=True,
                            conv_w_contiguous=True,
                        )
                    else:
                        q_j, k_j, v_j, g_j, beta_j, tail_j = self._unequal_heads(
                            p_j, conv_cur, None
                        )
                    y_j, rec_cur = gdn_delta_update(
                        q_j,
                        k_j,
                        v_j,
                        g_j,
                        beta_j,
                        rec_cur,
                        state_mode=eff_mode,
                        exact_order=True,
                    )
                    conv_cur = tail_j
                    prefix_states.append((conv_cur, rec_cur))
                    y_parts.append(y_j)
                if cache is not None:
                    cache.conv_state, cache.rec_state = conv_cur, rec_cur
                if gdn_sink is not None:
                    gdn_sink[self.layer_idx] = prefix_states
                y = y_parts[0] if t == 1 else mx.concatenate(y_parts, axis=1)
            z = p["z"].reshape(y.shape)
            if (
                y.dtype == mx.bfloat16
                and z.dtype == mx.bfloat16
                and self.hv == 32
                and self.dv == 128
                and self.norm.activation == "sigmoid"
                and self.norm.bf16_exact
                and mx.default_device() == mx.gpu
                and mx.metal.is_available()
            ):
                normed = b1.gdn_rms_gate(y, z, self.norm)
            else:
                normed = self.norm(y, z)
            return _exact_linear(self.out_proj, normed.reshape(1, t, -1))
        if isinstance(cache, RollingDeltaSlotCache):
            if cache.replay_ring is not None and cache.replay_ring.has_pending:
                cache.flush_replay_ring(eff_mode=self.state_mode(cache.state_mode))
            slots = _slot_ids(slot_ids, b, cache.b_slots)
            eff_lengths = _valid_lengths(valid_lengths, b, t, active_mask)
            active = [i for i, val in enumerate(eff_lengths) if val > 0]
            if len(active) != b:
                out = mx.zeros(x.shape, dtype=x.dtype)
                if active:
                    rows = mx.array(active, dtype=mx.int32)
                    sub_lens = tuple(eff_lengths[i] for i in active)
                    out[rows] = self(
                        x[rows],
                        cache,
                        slot_ids=tuple(slots[i] for i in active),
                        valid_lengths=sub_lens if any(val != t for val in sub_lens) else None,
                        exact=exact,
                    )
                return out
            is_ragged = any(val != t for val in eff_lengths)
            slot_idx = mx.array(slots, dtype=mx.int32)
            v_lens_arr = mx.array(eff_lengths, dtype=mx.int32) if is_ragged else None
            p = _project(x, self._projections(), self._packed)
            if self.dk == self.dv:
                conv, alog, dtb = self._pre_params(p["qkv"].dtype)
                q, k, v, g, beta, tail = fused_gdn_pre_recurrence(
                    p["qkv"],
                    cache.conv_state,
                    slot_idx,
                    conv,
                    p["a"],
                    p["b"],
                    alog,
                    dtb,
                    hk=self.hk,
                    hv=self.hv,
                    head_dim=self.dk,
                    inv_scale=self.dk**-0.5,
                    rms_eps=1e-6 / self.dk,
                    valid_lengths=v_lens_arr,
                    bf16_exact=True,
                    conv_w_contiguous=True,
                )
            else:
                previous = mx.take(cache.conv_state, slot_idx, axis=0)
                q, k, v, g, beta, tail = self._unequal_heads(p, previous, v_lens_arr)
            use_wy_slot = (
                exact is not True
                and not is_ragged
                and resolve_gdn_chunkwise_wy(
                    self.gdn_chunkwise_wy,
                    t_len=t,
                    exact_order=False,
                    has_mask=False,
                    dk=self.dk,
                    dv=self.dv,
                )
            )
            y, state = gdn_delta_update_slot_indexed(
                q,
                k,
                v,
                g,
                beta,
                slot_idx,
                codes_pool=cache.rec_codes,
                scales_pool=cache.rec_scales,
                ef_pool=cache.rec_ef,
                state_pool=cache.rec_state,
                state_mode=cache.state_mode,
                valid_lengths=v_lens_arr,
                exact_order=False if use_wy_slot else (exact is not False),
                chunkwise_wy=True if use_wy_slot else "off",
            )
            cache.conv_state[slot_idx] = (
                tail if tail.dtype == cache.conv_state.dtype else tail.astype(cache.conv_state.dtype)
            )
            cache.write_slots(slot_idx, state)
            z = p["z"].reshape(y.shape)
            if (
                y.dtype == mx.bfloat16
                and z.dtype == mx.bfloat16
                and self.hv == 32
                and self.dv == 128
                and self.norm.activation == "sigmoid"
                and self.norm.bf16_exact
                and mx.default_device() == mx.gpu
                and mx.metal.is_available()
            ):
                normed = b1.gdn_rms_gate(y, z, self.norm)
            else:
                normed = self.norm(y, z)
            out = self.out_proj(normed.reshape(b, t, -1))
            if is_ragged and v_lens_arr is not None:
                v_mask = mx.arange(t, dtype=mx.int32)[None, :] < v_lens_arr[:, None]
                out = mx.where(v_mask[..., None], out, 0)
            return out

        if cache is not None and cache.replay_ring is not None and cache.replay_ring.has_pending:
            cache.flush_replay_ring(eff_mode=self.state_mode(cache.state_mode))
        p = _project(x, self._projections(), self._packed)
        previous = cache.conv_state if cache is not None else None
        if previous is None:
            previous = mx.zeros(
                (b, self.kernel_size - 1, self.channels), dtype=p["qkv"].dtype
            )
        if self.dk == self.dv:
            conv, alog, dtb = self._pre_params(p["qkv"].dtype)
            q, k, v, g, beta, tail = fused_gdn_pre_recurrence(
                p["qkv"],
                previous,
                _batch_slots(b),
                conv,
                p["a"],
                p["b"],
                alog,
                dtb,
                hk=self.hk,
                hv=self.hv,
                head_dim=self.dk,
                inv_scale=self.dk**-0.5,
                rms_eps=1e-6 / self.dk,
                valid_lengths=valid_lengths,
                bf16_exact=True,
                conv_w_contiguous=True,
            )
        else:
            q, k, v, g, beta, tail = self._unequal_heads(p, previous, valid_lengths)
        state = None if cache is None else cache.rec_state
        use_wy = (
            exact is not True
            and resolve_gdn_chunkwise_wy(
                self.gdn_chunkwise_wy,
                t_len=t,
                exact_order=False,
                has_mask=False,
                dk=self.dk,
                dv=self.dv,
            )
        )
        y, state = gdn_delta_update(
            q,
            k,
            v,
            g,
            beta,
            state,
            state_mode="fp32" if cache is None else self.state_mode(cache.state_mode),
            exact_order=False if use_wy else (exact is not False),
            chunkwise_wy=True if use_wy else "off",
        )
        if cache is not None:
            cache.conv_state, cache.rec_state = tail, state
        z = p["z"].reshape(y.shape)
        if fast_b1 or (
            y.dtype == mx.bfloat16
            and z.dtype == mx.bfloat16
            and self.hv == 32
            and self.dv == 128
            and self.norm.activation == "sigmoid"
            and self.norm.bf16_exact
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        ):
            normed = b1.gdn_rms_gate(y, z, self.norm)
        else:
            normed = self.norm(y, z)
        return self.out_proj(normed.reshape(b, t, -1))

    def _unequal_heads(self, p, previous, lengths):
        from fast_shared.gdn_kernels import compute_gdn_gates, normalize_gdn_qk

        b, t, _ = p["qkv"].shape
        lengths = mx.full((b,), t, dtype=mx.int32) if lengths is None else lengths
        valid = mx.arange(t)[None, :] < lengths[:, None]
        window = mx.concatenate(
            (previous, mx.where(valid[..., None], p["qkv"], 0)), axis=1
        )
        taps = lengths[:, None, None] + mx.arange(self.kernel_size - 1)[None, :, None]
        tail = mx.contiguous(mx.take_along_axis(window, taps, axis=1))
        q, k, v = mx.split(
            nn.silu(self.conv1d(window)),
            [self.hk * self.dk, 2 * self.hk * self.dk],
            axis=-1,
        )
        q, k = normalize_gdn_qk(
            q.reshape(b, t, self.hk, self.dk),
            k.reshape(b, t, self.hk, self.dk),
            self.dk**-0.5,
            1e-6 / self.dk,
            bf16_exact=True,
        )
        g, beta = compute_gdn_gates(
            self.A_log, p["a"], self.dt_bias, p["b"], bf16_exact=True
        )
        return (
            q,
            k,
            v.reshape(b, t, self.hv, self.dv),
            mx.where(valid[..., None], g, 1),
            mx.where(valid[..., None], beta, 0),
            tail,
        )


class _ExpertProjection(nn.Module):
    def __init__(self, experts, out_dim, in_dim):
        super().__init__()
        self.weight = mx.zeros((experts, out_dim, in_dim))
        self.spec = None

    def __call__(self, x, lhs, rhs, *, sorted_indices=True):
        if (trace := current_trace.get()) is not None:
            trace.record(
                self, "native", "cpu" if mx.default_device() == mx.cpu else "mlx",
                "gather_qmm" if self.spec is not None else "gather_mm",
            )
        if self.spec is not None:
            return mx.gather_qmm(
                x,
                self.weight,
                self.scales,
                self.get("biases"),
                lhs_indices=lhs,
                rhs_indices=rhs,
                sorted_indices=sorted_indices,
                **self.spec,
            )
        weight = self.weight.swapaxes(-1, -2)
        out_dtype = mx.result_type(x.dtype, weight.dtype)
        if mx.default_device() == mx.cpu:
            # MLX CPU GatherMM requires FP32. Preserve the projection's output dtype.
            x, weight = x.astype(mx.float32), weight.astype(mx.float32)
        return mx.gather_mm(
            x,
            weight,
            lhs_indices=lhs,
            rhs_indices=rhs,
            sorted_indices=sorted_indices,
        ).astype(out_dtype)


class _SwitchGLU(nn.Module):
    def __init__(self, config, *, num_experts=None):
        super().__init__()
        e = config.num_experts if num_experts is None else int(num_experts)
        h, i = config.hidden_size, config.moe_intermediate_size
        self.gate_up_proj = _ExpertProjection(e, 2 * i, h)
        self.down_proj = _ExpertProjection(e, h, i)
        self._num_experts = int(e)
        self._hidden_size = int(h)
        self._interm_size = int(i)
        self._offload = None
        self._mixed_n_hot: int | None = None

    @property
    def is_mixed_bit(self) -> bool:
        return self._mixed_n_hot is not None

    @property
    def n_hot(self) -> int | None:
        return self._mixed_n_hot

    def configure_mixed_bit(
        self,
        *,
        n_hot: int,
        num_experts: int | None = None,
        gate_up_proj_q4: _ExpertProjection | None = None,
        gate_up_proj_q3: _ExpertProjection | None = None,
        down_proj_q4: _ExpertProjection | None = None,
        down_proj_q3: _ExpertProjection | None = None,
    ) -> "_SwitchGLU":
        """Bind offline-permuted `[0, n_hot) Q4_g64 | [n_hot, E) Q3_g64` expert projections."""
        total_e = self._num_experts if num_experts is None else int(num_experts)
        n_hot_i = int(n_hot)
        if not 0 <= n_hot_i <= total_e:
            raise ValueError(
                f"Mixed-bit n_hot={n_hot_i} out of bounds for num_experts={total_e}"
            )
        if n_hot_i > 0:
            if gate_up_proj_q4 is None or down_proj_q4 is None:
                raise ValueError(
                    f"gate_up_proj_q4 and down_proj_q4 required when n_hot={n_hot_i} > 0"
                )
            for proj_name, proj in (
                ("gate_up_proj_q4", gate_up_proj_q4),
                ("down_proj_q4", down_proj_q4),
            ):
                spec = proj.spec or {}
                if (
                    spec.get("mode") != "affine"
                    or int(spec.get("bits", 0)) != 4
                    or int(spec.get("group_size", 0)) != 64
                    or proj.get("biases") is None
                ):
                    raise ValueError(
                        f"{proj_name} must be affine Q4_g64 with biases, got {spec}"
                    )
                if int(proj.weight.shape[0]) != n_hot_i:
                    raise ValueError(
                        f"{proj_name} has {int(proj.weight.shape[0])} experts, expected n_hot={n_hot_i}"
                    )
        else:
            gate_up_proj_q4 = None
            down_proj_q4 = None

        n_cold = total_e - n_hot_i
        if n_cold > 0:
            if gate_up_proj_q3 is None or down_proj_q3 is None:
                raise ValueError(
                    f"gate_up_proj_q3 and down_proj_q3 required when n_hot={n_hot_i} < {total_e}"
                )
            for proj_name, proj in (
                ("gate_up_proj_q3", gate_up_proj_q3),
                ("down_proj_q3", down_proj_q3),
            ):
                spec = proj.spec or {}
                if (
                    spec.get("mode") != "affine"
                    or int(spec.get("bits", 0)) != 3
                    or int(spec.get("group_size", 0)) != 64
                    or proj.get("biases") is None
                ):
                    raise ValueError(
                        f"{proj_name} must be affine Q3_g64 with biases, got {spec}"
                    )
                if int(proj.weight.shape[0]) != n_cold:
                    raise ValueError(
                        f"{proj_name} has {int(proj.weight.shape[0])} experts, expected {n_cold}"
                    )
        else:
            gate_up_proj_q3 = None
            down_proj_q3 = None

        # Drop placeholder uniform projections so lazy zeros are never materialized.
        self.pop("gate_up_proj", None)
        self.pop("down_proj", None)
        self.pop("gate_up_proj_q4", None)
        self.pop("gate_up_proj_q3", None)
        self.pop("down_proj_q4", None)
        self.pop("down_proj_q3", None)
        if gate_up_proj_q4 is not None:
            self.gate_up_proj_q4 = gate_up_proj_q4
            self.down_proj_q4 = down_proj_q4
        if gate_up_proj_q3 is not None:
            self.gate_up_proj_q3 = gate_up_proj_q3
            self.down_proj_q3 = down_proj_q3
        self._num_experts = int(total_e)
        self._mixed_n_hot = n_hot_i
        return self

    def _mixed_tuples(self):
        gu_q4 = self.get("gate_up_proj_q4")
        gu_q3 = self.get("gate_up_proj_q3")
        dn_q4 = self.get("down_proj_q4")
        dn_q3 = self.get("down_proj_q3")
        h_gu = (gu_q4.weight, gu_q4.scales, gu_q4.biases) if gu_q4 is not None else None
        c_gu = (gu_q3.weight, gu_q3.scales, gu_q3.biases) if gu_q3 is not None else None
        h_dn = (dn_q4.weight, dn_q4.scales, dn_q4.biases) if dn_q4 is not None else None
        c_dn = (dn_q3.weight, dn_q3.scales, dn_q3.biases) if dn_q3 is not None else None
        return h_gu, c_gu, h_dn, c_dn

    def _can_qmv_metal(self, x, experts, *, exact: bool) -> int | None:
        if exact or self._offload is not None or self._mixed_n_hot is not None:
            return None
        if os.environ.get("FAST_SILICON_DISABLE_MOE_QMV_METAL", "0") == "1":
            return None
        m_tasks = int(experts.size)
        min_m = 1 if os.environ.get("FAST_SILICON_MOE_QMV_B1", "0") == "1" else 16
        if m_tasks < min_m:
            return None
        gu_spec = self.gate_up_proj.spec
        dn_spec = self.down_proj.spec
        if gu_spec is None or dn_spec is None:
            return None
        if gu_spec.get("mode") != "affine" or dn_spec.get("mode") != "affine":
            return None
        bits = int(gu_spec.get("bits", 0))
        if bits != int(dn_spec.get("bits", 0)) or int(gu_spec.get("group_size", 0)) != 64 or int(dn_spec.get("group_size", 0)) != 64:
            return None
        if self.gate_up_proj.get("biases") is None or self.down_proj.get("biases") is None:
            return None
        if not (
            supports_moe_qmv_metal(
                bits=bits,
                group_size=64,
                k_dim=self._hidden_size,
                n_dim=2 * self._interm_size,
                m_tasks=m_tasks,
                dtype=x.dtype,
            )
            and supports_moe_qmv_metal(
                bits=bits,
                group_size=64,
                k_dim=self._interm_size,
                n_dim=self._hidden_size,
                m_tasks=m_tasks,
                dtype=x.dtype,
            )
        ):
            return None
        return bits

    def forward_sorted(self, x, experts):
        if self._offload is not None:
            from .expert_offload import offload_switch_glu_forward_sorted

            return offload_switch_glu_forward_sorted(self, x, experts)
        if self._mixed_n_hot is not None:
            m_tasks = int(experts.size)
            if m_tasks == 0:
                return mx.zeros((0, 1, self._hidden_size), dtype=x.dtype), mx.zeros(
                    (0,), dtype=mx.uint32
                )
            h_gu, c_gu, h_dn, c_dn = self._mixed_tuples()
            metal_disabled = os.environ.get("FAST_SILICON_DISABLE_MOE_QMV_METAL", "0") == "1"
            if (
                m_tasks <= DEFAULT_MOE_QMV_MAX_M
                and not metal_disabled
                and supports_moe_qmv_metal(
                    bits=(4, 3),
                    group_size=64,
                    k_dim=self._hidden_size,
                    n_dim=2 * self._interm_size,
                    m_tasks=m_tasks,
                    dtype=x.dtype,
                )
                and supports_moe_qmv_metal(
                    bits=(4, 3),
                    group_size=64,
                    k_dim=self._interm_size,
                    n_dim=self._hidden_size,
                    m_tasks=m_tasks,
                    dtype=x.dtype,
                )
            ):
                out = moe_qmv_mixed_switch_glu(
                    x,
                    *(h_gu if h_gu is not None else (None, None, None)),
                    *(c_gu if c_gu is not None else (None, None, None)),
                    *(h_dn if h_dn is not None else (None, None, None)),
                    *(c_dn if c_dn is not None else (None, None, None)),
                    experts,
                    n_hot=self._mixed_n_hot,
                    k_dim=self._hidden_size,
                    interm_dim=self._interm_size,
                    act="silu",
                )
                return out.reshape(m_tasks, 1, self._hidden_size), _id_inv_order(
                    m_tasks, 1
                )
            flat_eids = experts.reshape(-1).astype(mx.uint32)
            order = mx.argsort(flat_eids)
            rhs = flat_eids[order]
            lhs = (order // int(experts.shape[-1])).astype(mx.uint32)
            x_flat = mx.contiguous(x.reshape(-1, self._hidden_size))
            split = (
                compute_mixed_prefill_split(rhs, self._mixed_n_hot)
                if 0 < self._mixed_n_hot < self._num_experts
                else None
            )
            gu = gather_qmm_mixed_prefill(
                x_flat,
                rhs,
                lhs,
                hot_tuple=h_gu,
                cold_tuple=c_gu,
                n_hot=self._mixed_n_hot,
                num_experts=self._num_experts,
                n_dim=2 * self._interm_size,
                split=split,
            )
            g, u = mx.split(gu, 2, axis=-1)
            mid = _apply_glu_act(g, u, "silu")
            mid_lhs = mx.arange(m_tasks, dtype=mx.uint32)
            down = gather_qmm_mixed_prefill(
                mid,
                rhs,
                mid_lhs,
                hot_tuple=h_dn,
                cold_tuple=c_dn,
                n_hot=self._mixed_n_hot,
                num_experts=self._num_experts,
                n_dim=self._hidden_size,
                split=split,
            )
            return down[:, None, :], mx.argsort(order).astype(mx.uint32)
        order = mx.argsort(experts.reshape(-1))
        rhs = experts.reshape(-1)[order]
        lhs = order // experts.shape[-1]
        x_sorted = x[lhs][:, None, :]
        gate, up = mx.split(self.gate_up_proj(x_sorted, None, rhs), 2, axis=-1)
        down = self.down_proj(fused_swiglu(gate, up), None, rhs)
        return down, mx.argsort(order).astype(mx.uint32)

    def __call__(self, x, experts, *, exact=False):
        if self._offload is not None:
            from .expert_offload import offload_switch_glu_call

            return offload_switch_glu_call(self, x, experts, exact=exact)
        if self._mixed_n_hot is not None:
            h_gu, c_gu, h_dn, c_dn = self._mixed_tuples()
            return moe_qmv_mixed_switch_glu(
                x,
                *(h_gu if h_gu is not None else (None, None, None)),
                *(c_gu if c_gu is not None else (None, None, None)),
                *(h_dn if h_dn is not None else (None, None, None)),
                *(c_dn if c_dn is not None else (None, None, None)),
                experts,
                n_hot=self._mixed_n_hot,
                k_dim=self._hidden_size,
                interm_dim=self._interm_size,
                act="silu",
            )
        qmv_bits = self._can_qmv_metal(x, experts, exact=exact)
        if qmv_bits is not None:
            if (trace := current_trace.get()) is not None:
                trace.record(self, "native", "metal", "qmv")
            return moe_qmv_uniform_switch_glu(
                x,
                self.gate_up_proj.weight,
                self.gate_up_proj.scales,
                self.gate_up_proj.biases,
                self.down_proj.weight,
                self.down_proj.scales,
                self.down_proj.biases,
                experts,
                bits=qmv_bits,
                k_dim=self._hidden_size,
                interm_dim=self._interm_size,
                act="silu",
            )
        if exact or experts.size < 64:
            gate, up = mx.split(
                self.gate_up_proj(
                    x[:, None, None, :], None, experts, sorted_indices=False
                ),
                2,
                axis=-1,
            )
            down = self.down_proj(
                fused_swiglu(gate, up), None, experts, sorted_indices=False
            )
            return down.squeeze(-2)
        order = mx.argsort(experts.reshape(-1))
        rhs = experts.reshape(-1)[order]
        lhs = order // experts.shape[-1]
        x_sorted = x[lhs][:, None, :]
        gate, up = mx.split(self.gate_up_proj(x_sorted, None, rhs), 2, axis=-1)
        down = self.down_proj(fused_swiglu(gate, up), None, rhs)
        return down[mx.argsort(order)].reshape(*experts.shape, x.shape[-1])


class _SharedExpert(nn.Module):
    def __init__(self, h, i):
        super().__init__()
        self.gate_proj = nn.Linear(h, i, bias=False)
        self.up_proj = nn.Linear(h, i, bias=False)
        self.down_proj = nn.Linear(i, h, bias=False)
        self._packed = None

    def _projections(self):
        return [("gate", self.gate_proj), ("up", self.up_proj)]

    def pack(self, *, release_sources=False):
        _pack_into(
            self,
            self._projections(),
            release_sources=release_sources,
            sources=[(self, "gate_proj"), (self, "up_proj")],
        )
        return self

    def __call__(self, x, *, exact=False):
        p = _project(x, self._projections(), self._packed, exact=exact)
        mid = fused_swiglu(p["gate"], p["up"])
        return _exact_linear(self.down_proj, mid) if exact else self.down_proj(mid)


class Qwen4SparseMoeBlock(nn.Module):
    def __init__(self, config: Qwen4Config, *, fp32_router: bool = False):
        super().__init__()
        h = config.hidden_size
        self.gate = nn.Linear(h, config.num_experts, bias=False)
        self.switch_mlp = _SwitchGLU(config)
        self.shared_expert = _SharedExpert(h, config.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(h, 1, bias=False)
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.fp32_router = bool(fp32_router)
        object.__setattr__(self, "_sg_w_bf16", None)
        object.__setattr__(self, "_sg_w_bf16_key", None)

    def pack(self, *, release_sources=False):
        self.shared_expert.pack(release_sources=release_sources)
        # Pre-dequantize quantized `shared_expert_gate` into a private BF16 sidecar (+4 KiB/layer = +160 KiB)
        # without mutating `self.shared_expert_gate` so module-tree / 0.0 ULP pack() invariants hold
        # while fused `b1.moe_route_b1` / `b1.moe_route_b1_fp32` unlocks on all mlx-community checkpoints.
        sg = self.shared_expert_gate
        if type(sg) is nn.QuantizedLinear and sg.get("bias") is None:
            w_deq = mx.dequantize(
                sg.weight,
                sg.scales,
                sg.get("biases"),
                group_size=sg.group_size,
                bits=sg.bits,
                mode=sg.mode,
                dtype=mx.bfloat16,
            )
            mx.eval(w_deq)  # guard: allow-eval
            object.__setattr__(self, "_sg_w_bf16", w_deq)
            object.__setattr__(self, "_sg_w_bf16_key", (sg, sg.weight, sg.scales, sg.get("biases")))
        else:
            object.__setattr__(self, "_sg_w_bf16", None)
            object.__setattr__(self, "_sg_w_bf16_key", None)
        return self

    def route(self, x, *, exact=False):
        if self.fp32_router:
            flat = x.reshape(-1, x.shape[-1])
            if self._can_fast_fp32_route(flat):
                sg_w = self._fast_sg_weight()
                logits_f32 = b1.moe_gate_logits_fp32(flat, self.gate.weight)
                indices, scores, _ = b1.moe_route_fp32(logits_f32, flat, sg_w)
                return (
                    indices.reshape(*x.shape[:-1], self.top_k),
                    scores.reshape(*x.shape[:-1], self.top_k),
                )
            if self._can_fast_fp32_gate(flat):
                logits = b1.moe_gate_logits_fp32(
                    flat, self.gate.weight, bias=self.gate.get("bias")
                ).reshape(*x.shape[:-1], int(self.gate.weight.shape[0]))
            else:
                weight = self.gate.weight
                if isinstance(self.gate, nn.QuantizedLinear):
                    weight = mx.dequantize(
                        weight,
                        self.gate.scales,
                        self.gate.get("biases"),
                        group_size=self.gate.group_size,
                        bits=self.gate.bits,
                        mode=self.gate.mode,
                        dtype=mx.float32,
                    )
                w_t = weight.astype(mx.float32).T
                if exact and x.size > x.shape[-1]:
                    flat_f32 = flat.astype(mx.float32)
                    logits = mx.concatenate(
                        [flat_f32[j : j + 1] @ w_t for j in range(int(flat_f32.shape[0]))],
                        axis=0,
                    ).reshape(*x.shape[:-1], int(w_t.shape[-1]))
                else:
                    logits = x.astype(mx.float32) @ w_t
                if self.gate.get("bias") is not None:
                    logits = logits + self.gate.bias.astype(mx.float32)
        elif isinstance(self.gate, nn.QuantizedLinear):
            x_bf = x.astype(mx.bfloat16)
            logits = (
                _exact_linear(self.gate, x_bf).astype(mx.bfloat16)
                if exact
                else self.gate(x_bf).astype(mx.bfloat16)
            )
        else:
            x_bf = x.astype(mx.bfloat16)
            w_bf = self.gate.weight.astype(mx.bfloat16)
            if exact and x_bf.size > x_bf.shape[-1]:
                x_3d = x_bf.reshape(1, -1, x_bf.shape[-1]) if x_bf.ndim != 3 else x_bf
                logits_3d = multi_row_gemv_exact_bf16(x_3d, w_bf)
                if logits_3d is not None:
                    logits = logits_3d.reshape(*x.shape[:-1], int(w_bf.shape[0]))
                else:
                    flat = x_bf.reshape(-1, x_bf.shape[-1])
                    w_t = w_bf.T
                    logits = mx.concatenate(
                        [flat[j : j + 1] @ w_t for j in range(int(flat.shape[0]))],
                        axis=0,
                    ).reshape(*x.shape[:-1], int(w_bf.shape[0]))
            else:
                logits = x_bf @ w_bf.T
            if self.gate.get("bias") is not None:
                logits = logits + self.gate.bias.astype(mx.bfloat16)
        probs = mx.softmax(logits, axis=-1, precise=True)
        indices = mx.stop_gradient(
            mx.argpartition(probs, kth=-self.top_k, axis=-1)[..., -self.top_k :]
        )
        scores = mx.take_along_axis(probs, indices, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        return indices, scores

    def _fast_sg_weight(self):
        sg = self.shared_expert_gate
        if type(sg) is nn.QuantizedLinear and sg.get("bias") is None:
            sg_cached = getattr(self, "_sg_w_bf16", None)
            sg_key = getattr(self, "_sg_w_bf16_key", None)
            if (
                sg_cached is not None
                and sg_key is not None
                and sg_key[0] is sg
                and sg_key[1] is sg.weight
                and sg_key[2] is sg.scales
                and sg_key[3] is sg.get("biases")
            ):
                return sg_cached
            return None
        if type(sg) is nn.Linear and sg.get("bias") is None:
            return sg.weight
        return None

    def _project_shared_expert_gate_fp32(self, flat: mx.array, *, exact: bool = False) -> mx.array:
        """Compute exact FP32 `shared_expert_gate` logits (`0.0` ULP batch-invariant) via hoisted FP32 router."""
        sg = self.shared_expert_gate
        supported = (mx.bfloat16, mx.float16, mx.float32)
        if type(sg) is nn.Linear:
            w = sg.weight
            bias = sg.get("bias")
            if (
                flat.ndim == 2
                and flat.dtype in supported
                and w.ndim == 2
                and w.shape[1] == flat.shape[1]
                and w.dtype in supported
                and (
                    bias is None
                    or (bias.ndim == 1 and bias.shape[0] == w.shape[0] and bias.dtype in supported)
                )
            ):
                return b1.moe_gate_logits_fp32(flat, w, bias=bias)
        elif type(sg) is nn.QuantizedLinear:
            bias = sg.get("bias")
            if flat.ndim == 2 and flat.dtype in supported:
                w_deq = mx.dequantize(
                    sg.weight,
                    sg.scales,
                    sg.get("biases"),
                    group_size=sg.group_size,
                    bits=sg.bits,
                    mode=sg.mode,
                    dtype=mx.float32,
                )
                if w_deq.ndim == 2 and w_deq.shape[1] == flat.shape[1] and (
                    bias is None
                    or (bias.ndim == 1 and bias.shape[0] == w_deq.shape[0] and bias.dtype in supported)
                ):
                    return b1.moe_gate_logits_fp32(flat, w_deq, bias=bias)
        # Preserve `__call__` on subclasses (LoRA/adapters/test callables) without bypassing overrides.
        if exact and int(flat.shape[0]) > 1:
            raw = mx.concatenate(
                [sg(flat[j : j + 1]) for j in range(int(flat.shape[0]))],
                axis=0,
            ).reshape(-1, 1)
        else:
            raw = _linear_rows(sg, flat).reshape(-1, 1)
        return raw.astype(mx.float32)

    def _can_fast_fp32_gate(self, flat):
        if (
            not self.fp32_router
            or flat.ndim != 2
            or flat.shape[0] < 1
            or flat.shape[1] < 1
            or flat.dtype not in (mx.bfloat16, mx.float16, mx.float32)
            or not isinstance(self.gate, nn.Linear)
            or self.gate.weight.ndim != 2
            or self.gate.weight.shape[0] < 1
            or self.gate.weight.shape[1] != flat.shape[1]
            or self.gate.weight.dtype not in (mx.bfloat16, mx.float16, mx.float32)
        ):
            return False
        bias = self.gate.get("bias")
        return bias is None or (
            bias.ndim == 1
            and bias.shape[0] == self.gate.weight.shape[0]
            and bias.dtype in (mx.bfloat16, mx.float16, mx.float32)
        )

    def _can_fast_fp32_route(self, flat):
        if (
            not self._can_fast_fp32_gate(flat)
            or mx.default_device() != mx.gpu
            or not mx.metal.is_available()
            or flat.shape[1] != 2048
            or flat.dtype != mx.bfloat16
            or self.gate.weight.shape != (256, 2048)
            or self.gate.weight.dtype != mx.bfloat16
            or self.gate.get("bias") is not None
            or self.top_k != 8
            or not self.norm_topk_prob
        ):
            return False
        sg_w = self._fast_sg_weight()
        return (
            sg_w is not None
            and sg_w.shape == (1, 2048)
            and sg_w.dtype == mx.bfloat16
        )

    def _can_fast_b1_route(self, flat):
        if (
            flat.shape != (1, 2048)
            or flat.dtype != mx.bfloat16
            or self.top_k != 8
            or not self.norm_topk_prob
            # BF16 decode must use the checkpoint's quantized projection when present.
            or isinstance(self.shared_expert_gate, nn.QuantizedLinear)
            or not isinstance(self.gate, nn.Linear)
            or self.gate.weight.shape != (256, 2048)
            or self.gate.weight.dtype != mx.bfloat16
            or self.gate.get("bias") is not None
            or mx.default_device() != mx.gpu
            or not mx.metal.is_available()
        ):
            return False
        sg_w = self._fast_sg_weight()
        return (
            sg_w is not None
            and sg_w.shape == (1, 2048)
            and sg_w.dtype == mx.bfloat16
        )

    def components_sorted(self, x):
        flat = x.reshape(-1, x.shape[-1])
        if self._can_fast_fp32_route(flat):
            sg_w = self._fast_sg_weight()
            logits_f32 = b1.moe_gate_logits_fp32(flat, self.gate.weight)
            indices, scores, shared_gate = b1.moe_route_fp32(logits_f32, flat, sg_w)
            down, inv_order = self.switch_mlp.forward_sorted(flat, indices)
            shared = self.shared_expert(flat)
            return down, inv_order, scores, shared, shared_gate
        indices, scores = self.route(flat)
        down, inv_order = self.switch_mlp.forward_sorted(flat, indices)
        shared = self.shared_expert(flat)
        if self.fp32_router:
            sg_raw = self._project_shared_expert_gate_fp32(flat)
            shared_gate = mx.sigmoid(sg_raw)
            return down, inv_order, scores.astype(mx.float32), shared, shared_gate
        sg_raw = _linear_rows(self.shared_expert_gate, flat)
        shared_gate = mx.sigmoid(sg_raw)
        return (
            down,
            inv_order,
            scores if scores.dtype == down.dtype else scores.astype(down.dtype),
            shared,
            shared_gate,
        )

    def components(self, x, *, fast_b1=False, exact=False):
        if exact:
            x_3d = x.reshape(1, -1, x.shape[-1]) if x.ndim != 3 else x
            flat = x.reshape(-1, x.shape[-1])
            if self._can_fast_fp32_route(flat):
                sg_w = self._fast_sg_weight()
                logits_f32 = b1.moe_gate_logits_fp32(flat, self.gate.weight)
                indices, scores, shared_gate = b1.moe_route_fp32(logits_f32, flat, sg_w)
                y = self.switch_mlp(flat, indices, exact=True)
                shared = self.shared_expert(x_3d, exact=True).reshape(-1, x.shape[-1])
                return y, scores, shared, shared_gate
            indices, scores = self.route(x_3d, exact=True)
            flat_idx = indices.reshape(-1, self.top_k)
            flat_scores = scores.reshape(-1, self.top_k)
            y = self.switch_mlp(flat, flat_idx, exact=True)
            shared = self.shared_expert(x_3d, exact=True).reshape(-1, x.shape[-1])
            if self.fp32_router:
                sg_raw = self._project_shared_expert_gate_fp32(flat, exact=True)
                return (
                    y,
                    flat_scores.astype(mx.float32),
                    shared,
                    mx.sigmoid(sg_raw),
                )
            sg_raw = _exact_linear(self.shared_expert_gate, x_3d).reshape(-1, 1)
            shared_gate = mx.sigmoid(sg_raw)
            return y, flat_scores.astype(y.dtype), shared, shared_gate
        flat = x.reshape(-1, x.shape[-1])
        if self._can_fast_fp32_route(flat):
            sg_w = self._fast_sg_weight()
            logits_f32 = b1.moe_gate_logits_fp32(flat, self.gate.weight)
            indices, scores, shared_gate = b1.moe_route_fp32(logits_f32, flat, sg_w)
            y = self.switch_mlp(flat, indices)
            shared = self.shared_expert(flat)
            return y, scores, shared, shared_gate
        if not self.fp32_router and fast_b1 and self._can_fast_b1_route(flat):
            sg_w = self._fast_sg_weight()
            logits = self.gate(flat)
            indices, scores, shared_gate = b1.moe_route_b1(
                logits, flat, sg_w
            )
            y = self.switch_mlp(flat, indices)
            shared = self.shared_expert(flat)
            return y, scores if scores.dtype == y.dtype else scores.astype(y.dtype), shared, shared_gate
        indices, scores = self.route(flat)
        y = self.switch_mlp(flat, indices)
        shared = self.shared_expert(flat)
        if self.fp32_router:
            sg_raw = self._project_shared_expert_gate_fp32(flat)
            return (
                y,
                scores.astype(mx.float32),
                shared,
                mx.sigmoid(sg_raw),
            )
        sg_raw = _linear_rows(self.shared_expert_gate, flat)
        shared_gate = mx.sigmoid(sg_raw)
        return y, scores.astype(y.dtype), shared, shared_gate

    def __call__(self, x, *, fast_b1=False, exact=False):
        y, scores, shared, shared_gate = self.components(x, fast_b1=fast_b1, exact=exact)
        if self.fp32_router:
            # Exact FP32 router+combine: accumulate weighted experts and shared
            # expert in float32 before casting back to the residual activation dtype.
            routed = (
                y.astype(mx.float32) * scores.astype(mx.float32)[..., None]
            ).sum(axis=-2)
            combined = routed + shared.astype(mx.float32) * shared_gate.astype(mx.float32)
            return combined.astype(y.dtype).reshape(x.shape)
        routed = (y * scores[..., None]).sum(axis=-2)
        return (routed + shared * shared_gate).reshape(x.shape)


class Qwen4DecoderLayer(nn.Module):
    def __init__(
        self,
        config: Qwen4Config,
        layer_idx: int,
        *,
        layer_type=None,
        enable_ple=True,
        fp32_router: bool = False,
    ):
        super().__init__()
        self.layer_type = layer_type or config.layer_types[layer_idx]
        self.is_linear = self.layer_type == "linear_attention"
        self.ple = None
        if enable_ple and layer_idx + 1 in config.ple_layer_ids:
            from .ple import Qwen4PLELayer

            self.ple = Qwen4PLELayer(
                config.hidden_size,
                ple_embed_dim=config.ple_embed_dim,
                hc_count=config.hc_count,
                eps=config.rms_norm_eps,
                kernel_size=config.ple_conv_kernel_size,
                dilation=config.ngram_size,
            )
        if self.is_linear:
            self.linear_attn = Qwen4GatedDeltaNet(config, layer_idx)
        else:
            rope = config.rope_parameters
            self.self_attn = Qwen4SparseAttention(
                config.hidden_size,
                n_heads=config.num_attention_heads,
                n_kv_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                index_heads=config.indexer_n_heads,
                index_head_dim=config.indexer_head_dim,
                compress_ratio=config.indexer_compress_ratio,
                block_topk=max(
                    1, config.indexer_budget // config.indexer_compress_ratio
                ),
                eps=config.rms_norm_eps,
                reference_bf16=not fp32_router,
                attention_bias=config.attention_bias,
                partial_rotary_factor=rope.get(
                    "partial_rotary_factor", config.partial_rotary_factor
                ),
                rope_theta=rope["rope_theta"],
                mrope_section=rope["mrope_section"],
            )
        self.mlp = Qwen4SparseMoeBlock(config, fp32_router=fp32_router)
        self.attn_hyper_connection = _mixer(config)
        self.mlp_hyper_connection = _mixer(config)

    def pack(self, *, release_sources=False):
        modules = [
            self.ple,
            self.linear_attn if self.is_linear else self.self_attn,
            self.mlp,
            self.attn_hyper_connection,
            self.mlp_hyper_connection,
        ]
        for module in modules:
            if module is not None:
                module.pack(release_sources=release_sources)
        return self

    def decode_b1(
        self, hidden, normed, cache, *, ple_state=None, ple_embeds=None, next_norm=None
    ):
        if self.ple is not None:
            hidden = hidden + self.ple(
                hidden, ple_embeds.astype(hidden.dtype), ple_state
            )
        attn_hc = self.attn_hyper_connection
        if normed is None:
            normed = b1.hc_norm(hidden, attn_hc.hc_norm)
        mixed, gates = b1.hc_mix(attn_hc, normed)
        if self.is_linear:
            branch = self.linear_attn(mixed, cache, fast_b1=True)
        else:
            branch = self.self_attn(mixed, cache=cache, fast_b1=True)

        mlp_hc = self.mlp_hyper_connection
        hidden, normed = b1.hc_write_norm(hidden, branch, gates, mlp_hc.hc_norm)
        mixed, gates = b1.hc_mix(mlp_hc, normed)
        if next_norm is None:
            return hc_write(hidden, self.mlp(mixed, fast_b1=True), gates), None
        if self.mlp.fp32_router:
            return b1.moe_write_norm_fp32(
                hidden, *self.mlp.components(mixed, fast_b1=True), gates, next_norm
            )
        return b1.moe_write_norm(
            hidden, *self.mlp.components(mixed, fast_b1=True), gates, next_norm
        )

    def prefill_fused(
        self,
        hidden,
        normed,
        cache=None,
        *,
        ple_state=None,
        ple_embeds_override=None,
        position_ids=None,
        valid_lengths=None,
        next_norm=None,
    ):
        if self.ple is not None:
            if ple_embeds_override is None:
                raise ValueError("PLE requires token IDs or precomputed embeddings")
            hidden = hidden + self.ple(
                hidden, ple_embeds_override.astype(hidden.dtype), ple_state
            )
            normed = None
        attn_hc = self.attn_hyper_connection
        if normed is None:
            normed = b1.hc_norm(hidden, attn_hc.hc_norm)
        mixed, gates = attn_hc.mix_from_normed(normed)
        if self.is_linear:
            branch = self.linear_attn(mixed, cache, valid_lengths=valid_lengths)
        else:
            branch = self.self_attn(mixed, cache=cache, position_ids=position_ids)
        mlp_hc = self.mlp_hyper_connection
        hidden, normed = b1.hc_write_norm(hidden, branch, gates, mlp_hc.hc_norm)
        mixed, gates = mlp_hc.mix_from_normed(normed)
        if mixed.shape[0] * mixed.shape[1] * self.mlp.top_k >= 64:
            down, inv_order, scores, shared, shared_gate = self.mlp.components_sorted(
                mixed
            )
            write_fn = (
                b1.moe_write_norm_prefill_fp32
                if self.mlp.fp32_router
                else b1.moe_write_norm_prefill
            )
            return write_fn(
                hidden, down, inv_order, scores, shared, shared_gate, gates, next_norm
            )
        mlp_out = self.mlp(mixed)
        if next_norm is None:
            return hc_write(hidden, mlp_out, gates), None
        return b1.hc_write_norm(hidden, mlp_out, gates, next_norm)

    def verify_fused(
        self,
        hidden,
        normed,
        cache,
        *,
        ple_state=None,
        ple_embeds_override=None,
        position_ids=None,
        gdn_sink=None,
        ple_window_out=None,
        next_norm=None,
    ):
        """0.0 ULP bit-exact fused `B=1, 1 <= T <= 5` verify layer reusing Metal HC/MoE epilogues."""
        if self.ple is not None:
            if ple_embeds_override is None:
                raise ValueError("PLE requires token IDs or precomputed embeddings")
            hidden = hidden + self.ple(
                hidden,
                ple_embeds_override.astype(hidden.dtype),
                ple_state,
                exact=True,
                spec_window_out=ple_window_out,
            )
            normed = None
        attn_hc = self.attn_hyper_connection
        if normed is None:
            normed = b1.hc_norm(hidden, attn_hc.hc_norm)
        mixed, gates = attn_hc.mix_from_normed(normed, exact=True)
        if self.is_linear:
            branch = self.linear_attn(
                mixed,
                cache,
                exact_verify=True,
                gdn_sink=gdn_sink,
            )
        else:
            branch = self.self_attn(
                mixed,
                cache=cache,
                position_ids=position_ids,
                exact=True,
            )
        mlp_hc = self.mlp_hyper_connection
        hidden, normed = b1.hc_write_norm(hidden, branch, gates, mlp_hc.hc_norm)
        mixed, gates = mlp_hc.mix_from_normed(normed, exact=True)
        y, scores, shared, shared_gate = self.mlp.components(mixed, exact=True)
        t_len = int(hidden.shape[1])
        write_fn = (
            b1.moe_write_norm_prefill_fp32
            if self.mlp.fp32_router
            else b1.moe_write_norm_prefill
        )
        return write_fn(
            hidden,
            y,
            _id_inv_order(t_len, self.mlp.top_k),
            scores,
            shared,
            shared_gate,
            gates,
            next_norm,
        )

    def __call__(
        self,
        hidden,
        cache=None,
        *,
        ple_state=None,
        ple_embeds_override=None,
        position_ids=None,
        slot_ids=None,
        active_mask=None,
        valid_lengths=None,
        exact=None,
        exact_verify=False,
        gdn_sink=None,
        ple_window_out=None,
        tree_parent_ids=None,
        verify_exact_order: bool = True,
        deferred_replay: bool = False,
    ):
        if self.ple is not None:
            if ple_embeds_override is None:
                raise ValueError("PLE requires token IDs or precomputed embeddings")
            hidden = hidden + self.ple(
                hidden,
                ple_embeds_override.astype(hidden.dtype),
                ple_state,
                slot_ids=slot_ids,
                valid_lengths=valid_lengths,
                exact=exact_verify,
                spec_window_out=ple_window_out,
            )
        mixed, streams, gates = self.attn_hyper_connection(hidden, exact=exact_verify)
        if self.is_linear:
            branch = self.linear_attn(
                mixed,
                cache,
                slot_ids=slot_ids,
                active_mask=active_mask,
                valid_lengths=valid_lengths,
                exact=exact,
                exact_verify=exact_verify,
                gdn_sink=gdn_sink,
                tree_parent_ids=tree_parent_ids,
                verify_exact_order=verify_exact_order,
                deferred_replay=deferred_replay,
            )
        else:
            branch = self.self_attn(
                mixed,
                cache=cache,
                position_ids=position_ids,
                slot_ids=slot_ids,
                active_mask=active_mask,
                valid_lengths=valid_lengths,
                exact=exact_verify,
            )
        hidden = hc_write(streams, branch, gates)
        mixed, streams, gates = self.mlp_hyper_connection(hidden, exact=exact_verify)
        return hc_write(streams, self.mlp(mixed, exact=exact_verify), gates)


def _mixer(config, *, use_combine=True):
    return Qwen4GatedResidual(
        config.hidden_size,
        config.hc_count,
        config.hc_lowrank,
        config.rms_norm_eps,
        use_combine=use_combine,
    )


def _qsa_cache(
    config,
    batch_size,
    capacity,
    dtype,
    kv_mode="bf16",
    *,
    indexer_mode="bf16",
    indexer_jensen_beta=None,
    layer_idx: int = 0,
    indexer_seed: int | None = None,
    transient_bf16_prefill: bool = False,
):
    return BatchQSAKVCache(
        batch_size,
        capacity,
        config.num_key_value_heads,
        config.head_dim,
        config.indexer_head_dim,
        compress_ratio=config.indexer_compress_ratio,
        dtype=dtype,
        kv_mode=kv_mode,
        indexer_mode=indexer_mode,
        indexer_jensen_beta=indexer_jensen_beta,
        layer_idx=layer_idx,
        indexer_seed=indexer_seed,
        transient_bf16_prefill=transient_bf16_prefill,
    )


class Qwen4MTPModule(nn.Module):
    """Predict from a new token embedding and the target's unmixed streams."""

    def __init__(self, config: Qwen4Config, *, fp32_router: bool = False):
        super().__init__()
        h = config.hidden_size
        self.config = config
        self.pre_fc_norm_embedding = Qwen4RMSNorm(h, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen4RMSNorm(
            config.hc_count * h, eps=config.rms_norm_eps
        )
        self.fc_embedding = nn.Linear(h, h, bias=False)
        self.fc_hidden = nn.Linear(h, h, bias=False)
        if config.mtp.get("rope_theta") is not None:
            config = replace(
                config,
                rope_parameters={
                    **config.rope_parameters,
                    "rope_theta": config.mtp["rope_theta"],
                },
            )
        self.layers = [
            Qwen4DecoderLayer(
                config,
                0,
                layer_type="qwen_sparse_attention",
                enable_ple=False,
                fp32_router=fp32_router,
            )
        ]
        self.hyper_connection_mixer = _mixer(config, use_combine=False)

    def make_cache(self, capacity, batch_size=1, dtype=mx.bfloat16):
        return _qsa_cache(self.config, batch_size, capacity, dtype)

    def pack(self, *, release_sources=False):
        for layer in self.layers:
            layer.pack(release_sources=release_sources)
        self.hyper_connection_mixer.pack(release_sources=release_sources)
        return self

    def fuse_inputs(self, token_embed, hidden_4stream):
        c = self.config
        if token_embed.ndim != 3 or int(token_embed.shape[-1]) != c.hidden_size:
            raise ValueError(
                f"token_embed must have shape [B, T, {c.hidden_size}], got {token_embed.shape}"
            )
        b, t = int(token_embed.shape[0]), int(token_embed.shape[1])
        expected_flat = (b, t, c.hc_count * c.hidden_size)
        expected_split = (b, t, c.hc_count, c.hidden_size)
        if hidden_4stream.shape == expected_flat:
            streams = hidden_4stream
        elif hidden_4stream.shape == expected_split:
            streams = hidden_4stream.reshape(expected_flat)
        else:
            raise ValueError(
                f"hidden_4stream must have shape {expected_flat} or {expected_split}, got {hidden_4stream.shape}"
            )
        normed = self.pre_fc_norm_hidden(streams).reshape(expected_split)
        emb = self.fc_embedding(self.pre_fc_norm_embedding(token_embed))
        return (emb[..., None, :] + self.fc_hidden(normed)).reshape(expected_flat)

    def __call__(self, token_embed, hidden_4stream, cache=None, *, position_ids=None):
        h = self.layers[0](
            self.fuse_inputs(token_embed, hidden_4stream),
            cache,
            position_ids=position_ids,
        )
        return self.hyper_connection_mixer(h), h


class _MtpTargetTransaction:
    """Atomic per-round transaction across target GDN, QSA, and PLE states."""

    def __init__(
        self,
        cache: "Qwen4Cache",
        seq_len: int,
        gdn_sink: dict[int, list[tuple[mx.array | None, mx.array | tuple[mx.array, ...] | None]]],
        qsa_saved_offsets: dict[int, tuple[BatchQSAKVCache, int]],
        ple_spec_states: dict[int, _PLESpeculativeState],
        *,
        slot_id: int = 0,
    ) -> None:
        self.cache = cache
        self.seq_len = int(seq_len)
        self.gdn_sink = gdn_sink
        self.qsa_saved_offsets = qsa_saved_offsets
        self.ple_spec_states = ple_spec_states
        self.slot_id = int(slot_id)
        self._committed = False
        self._rolled_back = False
        self._gdn_ring_snapshots: dict[int, tuple[bool, object]] = {}
        self._snapshot_gdn_rings()

    def _snapshot_gdn_rings(self) -> None:
        for layer_idx in self.gdn_sink:
            if layer_idx in self._gdn_ring_snapshots:
                continue
            layer_cache = self.cache.layers[layer_idx]
            if isinstance(layer_cache, DeltaSlotCache):
                ring = layer_cache.replay_ring
                if ring is None:
                    self._gdn_ring_snapshots[layer_idx] = (False, None)
                else:
                    self._gdn_ring_snapshots[layer_idx] = (True, ring.snapshot())

    def _commit_qsa(self, keep_count: int) -> None:
        for layer_idx, (qsa_cache, saved_offset) in self.qsa_saved_offsets.items():
            cur_offset = int(qsa_cache.offsets[self.slot_id])
            drop = cur_offset - (saved_offset + keep_count)
            if drop < 0:
                raise RuntimeError(
                    f"QSA layer {layer_idx} offset {cur_offset} < target {saved_offset + keep_count}"
                )
            if drop > 0:
                applied = qsa_cache.trim(drop, slot_ids=(self.slot_id,))
                applied_int = applied[0] if isinstance(applied, tuple) else int(applied)
                if applied_int != drop:
                    raise RuntimeError(
                        f"QSA layer {layer_idx} trim applied {applied_int}, expected {drop}"
                    )

    def _commit_gdn(self, keep_count: int, *, accepted_indices=None) -> None:
        self._snapshot_gdn_rings()
        for layer_idx, states in self.gdn_sink.items():
            layer_cache = self.cache.layers[layer_idx]
            if isinstance(states, _GdnVerifyRecord):
                if states.exact_order:
                    if keep_count == self.seq_len:
                        continue
                    k_hist = states.kernel_size - 1
                    layer_cache.conv_state = mx.contiguous(
                        states.conv_window[:, keep_count : keep_count + k_hist, :]
                    )
                    _, rec_c = gdn_delta_update(
                        states.q[:, :keep_count],
                        states.k[:, :keep_count],
                        states.v[:, :keep_count],
                        states.g[:, :keep_count],
                        states.beta[:, :keep_count],
                        states.orig_rec,
                        state_mode=states.eff_mode,
                        exact_order=True,
                    )
                    layer_cache.rec_state = rec_c
                else:
                    layer_cache._eff_state_mode = states.eff_mode
                    k_hist = states.kernel_size - 1
                    if accepted_indices is None:
                        layer_cache.conv_state = mx.contiguous(
                            states.conv_window[:, keep_count : keep_count + k_hist, :]
                        )
                        k_acc = states.k[:, :keep_count]
                        v_acc = states.v[:, :keep_count]
                        g_acc = states.g[:, :keep_count]
                        beta_acc = states.beta[:, :keep_count]
                        vt_acc = None if states.v_tilde is None else states.v_tilde[:, :keep_count]
                        lg_acc = None if states.log_g is None else states.log_g[:, :keep_count]
                    else:
                        idx_mx = mx.array([int(i) for i in accepted_indices], dtype=mx.int32)
                        qkv_acc = mx.take(states.conv_window[:, k_hist:, :], idx_mx, axis=1)
                        hist_qkv = mx.concatenate([states.conv_window[:, :k_hist, :], qkv_acc], axis=1)
                        layer_cache.conv_state = mx.contiguous(hist_qkv[:, -k_hist:, :])
                        k_acc = mx.take(states.k, idx_mx, axis=1)
                        v_acc = mx.take(states.v, idx_mx, axis=1)
                        g_acc = mx.take(states.g, idx_mx, axis=1)
                        beta_acc = mx.take(states.beta, idx_mx, axis=1)
                        vt_acc = None if states.v_tilde is None else mx.take(states.v_tilde, idx_mx, axis=1)
                        lg_acc = None if states.log_g is None else mx.take(states.log_g, idx_mx, axis=1)
                    if states.deferred_replay and vt_acc is not None:
                        if layer_cache.replay_ring is None:
                            layer_cache.replay_ring = ReplaySsmRingBuffer(
                                window_size=layer_cache.replay_window
                            )
                        new_rec, flushed = layer_cache.replay_ring.append_and_maybe_flush(
                            layer_cache._raw_rec_base(),
                            k_acc,
                            vt_acc,
                            g=g_acc if lg_acc is None else None,
                            log_g=lg_acc,
                            state_mode=states.eff_mode,
                            exact_order=False,
                        )
                        if flushed:
                            layer_cache._set_raw_rec_base(new_rec)
                    elif vt_acc is not None:
                        if layer_cache.replay_ring is not None and layer_cache.replay_ring.has_pending:
                            layer_cache.replay_ring.append(
                                k_acc,
                                vt_acc,
                                g=g_acc if lg_acc is None else None,
                                log_g=lg_acc,
                            )
                            layer_cache._set_raw_rec_base(
                                layer_cache.replay_ring.flush(
                                    layer_cache._raw_rec_base(),
                                    state_mode=states.eff_mode,
                                    exact_order=False,
                                )
                            )
                        else:
                            layer_cache._set_raw_rec_base(
                                gdn_replay_ssm_flush(
                                    k_acc,
                                    vt_acc,
                                    g_acc if lg_acc is None else None,
                                    None,
                                    layer_cache._raw_rec_base(),
                                    state_mode=states.eff_mode,
                                    exact_order=False,
                                    is_v_tilde=True,
                                    log_g_ring=lg_acc,
                                )
                            )
                    else:
                        layer_cache.flush_replay_ring(eff_mode=states.eff_mode)
                        layer_cache._set_raw_rec_base(
                            gdn_replay_ssm_flush(
                                k_acc,
                                v_acc,
                                g_acc,
                                beta_acc,
                                layer_cache._raw_rec_base(),
                                state_mode=states.eff_mode,
                                exact_order=False,
                                is_v_tilde=False,
                            )
                        )
            else:
                conv_c, rec_c = states[keep_count]
                layer_cache.conv_state = conv_c
                layer_cache.rec_state = rec_c

    def _commit_ple(self, keep_count: int, committed_token_ids) -> None:
        for ple_spec in self.ple_spec_states.values():
            ple_spec.commit(keep_count, committed_token_ids)

    def commit(self, keep_count: int, committed_token_ids=None, *, accepted_indices=None) -> None:
        if self._committed or self._rolled_back:
            return
        c = int(keep_count)
        if not 0 <= c <= self.seq_len:
            raise ValueError(f"keep_count={c} out of range [0, {self.seq_len}]")
        idx_list: list[int] | None = None
        if accepted_indices is not None:
            idx_list = [int(i) for i in accepted_indices]
            if len(idx_list) != c:
                raise ValueError(
                    f"len(accepted_indices)={len(idx_list)} must equal keep_count={c}"
                )
            for idx_v in idx_list:
                if not 0 <= idx_v < self.seq_len:
                    raise ValueError(
                        f"accepted_indices entry {idx_v} out of range [0, {self.seq_len})"
                    )
            if (self.qsa_saved_offsets or self.ple_spec_states) and idx_list != list(range(c)):
                raise ValueError(
                    f"Non-prefix accepted_indices={idx_list} are unsupported when QSA/PLE layers are active; "
                    f"expected {list(range(c))}"
                )
        if c == 0:
            self.rollback()
            return
        try:
            self._commit_qsa(c)
            self._commit_gdn(c, accepted_indices=idx_list)
            self._commit_ple(c, committed_token_ids)
        except BaseException:
            self.rollback()
            raise
        self._committed = True

    def rollback(self) -> None:
        if self._rolled_back:
            return
        for layer_idx, (qsa_cache, saved_offset) in self.qsa_saved_offsets.items():
            cur_offset = int(qsa_cache.offsets[self.slot_id])
            drop = cur_offset - saved_offset
            if drop > 0:
                applied = qsa_cache.trim(drop, slot_ids=(self.slot_id,))
                applied_int = applied[0] if isinstance(applied, tuple) else int(applied)
                if applied_int != drop:
                    raise RuntimeError(
                        f"QSA layer {layer_idx} rollback trim applied {applied_int}, expected {drop}"
                    )
        for layer_idx, states in self.gdn_sink.items():
            layer_cache = self.cache.layers[layer_idx]
            ring_entry = self._gdn_ring_snapshots.get(layer_idx)
            if isinstance(states, _GdnVerifyRecord):
                layer_cache.conv_state = states.orig_conv
                layer_cache._set_raw_rec_base(states.orig_rec)
                if ring_entry is not None:
                    had_ring, ring_snap = ring_entry
                    if not had_ring:
                        layer_cache.replay_ring = None
                    elif layer_cache.replay_ring is not None:
                        layer_cache.replay_ring.restore(ring_snap)
                if not states.exact_order and layer_cache.replay_ring is not None:
                    layer_cache.replay_ring.record_rollback()
            else:
                conv_0, rec_0 = states[0]
                layer_cache.conv_state = conv_0
                layer_cache._set_raw_rec_base(rec_0)
                if ring_entry is not None:
                    had_ring, ring_snap = ring_entry
                    if not had_ring:
                        layer_cache.replay_ring = None
                    elif layer_cache.replay_ring is not None:
                        layer_cache.replay_ring.restore(ring_snap)
        for ple_spec in self.ple_spec_states.values():
            ple_spec.rollback()
        self._committed = False
        self._rolled_back = True


@dataclass
class Qwen4Cache:
    layers: list
    ple_states: dict[int, PLEState]

    def release_prefill_pooled_bf16(self) -> int:
        """Free transient BF16 `pooled_keys` across all QSA layers after prefill completes."""
        freed = 0
        for entry in self.layers:
            if isinstance(entry, BatchQSAKVCache):
                freed += entry.release_prefill_pooled_bf16()
        return freed

    def flush_replay_rings(self) -> None:
        """Flush any deferred ReplaySSM rings across all `DeltaSlotCache` layers."""
        for layer_idx, entry in enumerate(self.layers):
            if isinstance(entry, DeltaSlotCache):
                eff_mode = (
                    entry._eff_state_mode
                    if entry._eff_state_mode is not None
                    else (
                        "fp32"
                        if layer_idx == 0
                        else gdn_layer_state_mode(
                            normalize_gdn_state_mode(entry.state_mode), layer_idx
                        )
                    )
                )
                entry.flush_replay_ring(eff_mode=eff_mode)

    def snapshot_slot(
        self,
        slot_id: int = 0,
        *,
        materialize: bool = True,
        compress_gdn_state: bool | str | None = None,
        min_snr_db: float | None = None,
    ) -> dict[str, Any]:
        """Capture detached single-slot GDN, QSA, and PLE prefix snapshot."""
        override_codec = (
            None if compress_gdn_state is None else resolve_resting_gdn_codec(compress_gdn_state)
        )
        default_b1_codec = (
            resolve_resting_gdn_codec("auto") if override_codec is None else override_codec
        )
        eff_min_snr = _validate_min_snr_db(min_snr_db)
        if isinstance(slot_id, (bool, np.bool_)) or not isinstance(slot_id, (int, np.integer)):
            raise ValueError(f"slot_id must be a non-negative integer, got {slot_id!r}")
        s = int(slot_id)
        if s < 0:
            raise ValueError(f"slot_id must be >= 0, got {slot_id!r}")
        # Validate slot bounds and layer codecs BEFORE flushing any replay ring or evaluating arrays.
        for entry in self.layers:
            if isinstance(entry, RollingDeltaSlotCache):
                _validate_slot_id(s, entry.b_slots)
                if override_codec is None:
                    resolve_resting_gdn_codec(entry.resting_snapshot_codec)
            elif isinstance(entry, DeltaSlotCache):
                existing_b = _delta_b1_existing_batch_size(entry)
                if existing_b is not None:
                    _validate_slot_id(s, existing_b)
            elif isinstance(entry, BatchQSAKVCache):
                _validate_slot_id(s, entry.b_slots)
        for ple_state in self.ple_states.values():
            _validate_slot_id(s, int(ple_state.conv.shape[0]))

        self.flush_replay_rings()
        # Flush rolling rings and batch-eval eligible FP32 GDN states once before NEON encoding.
        pre_eval: list[mx.array] = []
        for entry in self.layers:
            if isinstance(entry, RollingDeltaSlotCache):
                layer_codec = (
                    resolve_resting_gdn_codec(entry.resting_snapshot_codec)
                    if override_codec is None
                    else override_codec
                )
                if layer_codec == RESTING_GDN_CODEC_RHT128:
                    entry.flush_replay_ring()
                    if entry.state_mode == "fp32" and _is_rht128_fp32_eligible(entry.rec_state):
                        pre_eval.append(entry.rec_state)
            elif isinstance(entry, DeltaSlotCache):
                if default_b1_codec == RESTING_GDN_CODEC_RHT128:
                    raw_r = entry.rec_state
                    if normalize_gdn_state_mode(entry.state_mode) == "fp32" and _is_rht128_fp32_eligible(raw_r):
                        pre_eval.append(raw_r)
        if pre_eval:
            mx.eval(*pre_eval)  # guard: allow-eval

        gdn_snaps: dict[int, Any] = {}
        qsa_snaps: dict[int, Any] = {}
        ple_snaps: dict[int, Any] = {}
        to_eval: list[mx.array] = []
        for i, entry in enumerate(self.layers):
            if isinstance(entry, RollingDeltaSlotCache):
                gs = entry.snapshot_slot(
                    s,
                    materialize=False,
                    compress_gdn_state=override_codec,
                    min_snr_db=eff_min_snr,
                    layer_idx=i,
                )
                gdn_snaps[i] = gs
                to_eval.extend(gs.arrays())
            elif isinstance(entry, DeltaSlotCache):
                existing_b = _delta_b1_existing_batch_size(entry)
                if existing_b is not None:
                    _validate_slot_id(s, existing_b)
                raw_rec = entry.rec_state
                conv = (
                    _detach_copy(entry.conv_state[s : s + 1])
                    if entry.conv_state is not None
                    else None
                )
                encoded = (
                    _encode_resting_gdn_slot_fp32(
                        raw_rec,
                        slot_id=s,
                        layer_idx=i,
                        min_snr_db=eff_min_snr,
                    )
                    if (
                        default_b1_codec == RESTING_GDN_CODEC_RHT128
                        and normalize_gdn_state_mode(entry.state_mode) == "fp32"
                        and raw_rec is not None
                        and not isinstance(raw_rec, tuple)
                    )
                    else None
                )
                if encoded is not None:
                    snap_kind, snap_rec, codec_meta = encoded
                    gs_b1 = DeltaSlotSnapshot(snap_kind, conv, snap_rec, codec_meta=codec_meta)
                    gdn_snaps[i] = gs_b1
                    to_eval.extend(gs_b1.arrays())
                else:
                    if isinstance(raw_rec, tuple):
                        rec: Any = tuple(_detach_copy(p[s : s + 1]) for p in raw_rec)
                        to_eval.extend(rec)
                    elif raw_rec is not None:
                        rec = _detach_copy(raw_rec[s : s + 1])
                        to_eval.append(rec)
                    else:
                        rec = None
                    if conv is not None:
                        to_eval.append(conv)
                    gdn_snaps[i] = ("delta_b1", entry.state_mode, conv, rec)
            elif isinstance(entry, BatchQSAKVCache):
                qs = entry.snapshot_slot(s, materialize=False)
                qsa_snaps[i] = qs
                to_eval.extend(qs.arrays())
        for i, ple_state in self.ple_states.items():
            ps = ple_state.snapshot(slot_ids=(s,), materialize=False)
            ple_snaps[i] = ps
            to_eval.append(ps.conv)
        if materialize and to_eval:
            mx.eval(*to_eval)  # guard: allow-eval
        return {"gdn": gdn_snaps, "qsa": qsa_snaps, "ple": ple_snaps}

    def restore_slot(
        self,
        slot_id: int,
        snapshot: dict[str, Any],
        *,
        model: "Qwen4LanguageModel | None" = None,
    ) -> None:
        """Atomically validate/decode and restore a `snapshot_slot` payload into `slot_id` (GDN, QSA, and PLE)."""
        if isinstance(slot_id, (bool, np.bool_)) or not isinstance(slot_id, (int, np.integer)):
            raise ValueError(f"slot_id must be a non-negative integer, got {slot_id!r}")
        s = int(slot_id)
        if s < 0:
            raise ValueError(f"slot_id must be >= 0, got {slot_id!r}")
        if not isinstance(snapshot, dict):
            raise TypeError(f"snapshot must be a dict, got {type(snapshot).__name__}")
        gdn_snaps = snapshot.get("gdn", {})
        qsa_snaps = snapshot.get("qsa", {})
        ple_snaps = snapshot.get("ple", {})
        if not isinstance(gdn_snaps, dict) or not isinstance(qsa_snaps, dict) or not isinstance(ple_snaps, dict):
            raise TypeError("snapshot 'gdn', 'qsa', and 'ple' entries must be dicts")

        # Phase 1: Validate every GDN/QSA/PLE layer & decode all compressed/copied GDN payloads before ANY mutation.
        prepared_rolling: dict[int, tuple[mx.array, mx.array | tuple[mx.array, ...]]] = {}
        prepared_b1: dict[int, tuple[mx.array | None, mx.array | tuple[mx.array, ...] | None]] = {}
        qsa_targets: list[tuple[BatchQSAKVCache, QSASnapshot, Any]] = []
        ple_targets: list[tuple[PLEState, PLESnapshot]] = []

        for i, entry in enumerate(self.layers):
            if isinstance(entry, RollingDeltaSlotCache) and i in gdn_snaps:
                _validate_slot_id(s, entry.b_slots)
                prepared_rolling[i] = entry._prepare_restore(gdn_snaps[i])
            elif isinstance(entry, DeltaSlotCache) and i in gdn_snaps:
                existing_b = _delta_b1_existing_batch_size(entry)
                if existing_b is not None and existing_b != 1:
                    raise ValueError(
                        f"DeltaSlotCache restore_slot requires a B=1 cache, got existing batch size {existing_b}"
                    )
                _validate_slot_id(s, 1)
                prepared_b1[i] = _prepare_delta_b1_restore(entry, gdn_snaps[i], repeat_b=1)
            elif isinstance(entry, BatchQSAKVCache) and i in qsa_snaps:
                if model is not None:
                    if i >= len(model.layers):
                        raise ValueError(
                            f"QSA cache layer {i} out of range for model with {len(model.layers)} layers"
                        )
                    idx_mod = None if model.layers[i].is_linear else model.layers[i].self_attn.indexer
                else:
                    idx_mod = None
                qs = qsa_snaps[i]
                _validate_qsa_restore_slot(entry, s, qs, indexer=idx_mod)
                qsa_targets.append((entry, qs, idx_mod))
        for i, ple_state in self.ple_states.items():
            if i in ple_snaps:
                ps = ple_snaps[i]
                _validate_ple_restore(ple_state, ps, slot_ids=(s,))
                ple_targets.append((ple_state, ps))

        # Phase 2: Commit validated updates across all banks.
        for entry, qs, idx_mod in qsa_targets:
            entry.restore_slot(s, qs, indexer=idx_mod)
        for i, (conv, rec) in prepared_rolling.items():
            entry = self.layers[i]
            assert isinstance(entry, RollingDeltaSlotCache)
            entry._apply_prepared_restore((s,), conv, rec)
        for i, (conv, rec) in prepared_b1.items():
            entry = self.layers[i]
            assert isinstance(entry, DeltaSlotCache)
            entry.conv_state = conv
            entry.rec_state = rec
        for ple_state, ps in ple_targets:
            ple_state.restore(ps, slot_ids=(s,))

    def attach_shared_prefix(
        self,
        snapshot: dict[str, Any],
        *,
        restore_gdn_ple: bool = True,
    ) -> int:
        """Atomically validate/decode and attach `1x` zero-copy QSA shared prefix across all slots (plus optional GDN/PLE)."""
        if not isinstance(snapshot, dict):
            raise TypeError(f"snapshot must be a dict, got {type(snapshot).__name__}")
        gdn_snaps = snapshot.get("gdn", {})
        qsa_snaps = snapshot.get("qsa", {})
        ple_snaps = snapshot.get("ple", {})
        if not isinstance(gdn_snaps, dict) or not isinstance(qsa_snaps, dict) or not isinstance(ple_snaps, dict):
            raise TypeError("snapshot 'gdn', 'qsa', and 'ple' entries must be dicts")
        b_slots = 1
        pfx_len = 0
        for entry in self.layers:
            if isinstance(entry, BatchQSAKVCache):
                b_slots = entry.b_slots
                break

        # Phase 1: Validate every QSA/GDN/PLE payload and decode compressed GDN once BEFORE ANY mutation.
        qsa_targets: list[tuple[BatchQSAKVCache, QSASnapshot]] = []
        prepared_rolling: dict[int, tuple[mx.array, mx.array | tuple[mx.array, ...]]] = {}
        prepared_b1: dict[int, tuple[mx.array | None, mx.array | tuple[mx.array, ...] | None]] = {}
        ple_targets: list[tuple[PLEState, PLESnapshot]] = []

        for i, entry in enumerate(self.layers):
            if isinstance(entry, BatchQSAKVCache) and i in qsa_snaps:
                qs = qsa_snaps[i]
                _validate_qsa_attach_shared_prefix(entry, qs)
                qsa_targets.append((entry, qs))
        if restore_gdn_ple:
            for i, entry in enumerate(self.layers):
                if isinstance(entry, RollingDeltaSlotCache) and i in gdn_snaps:
                    prepared_rolling[i] = entry._prepare_restore(gdn_snaps[i])
                elif isinstance(entry, DeltaSlotCache) and i in gdn_snaps:
                    prepared_b1[i] = _prepare_delta_b1_restore(entry, gdn_snaps[i], repeat_b=b_slots)
            for i, ple_state in self.ple_states.items():
                if i in ple_snaps:
                    ps = ple_snaps[i]
                    n_ple_slots = int(ple_state.conv.shape[0])
                    if n_ple_slots > 0:
                        _validate_ple_restore(ple_state, ps, slot_ids=(0,))
                    ple_targets.append((ple_state, ps))

        # Phase 2: Commit validated QSA, GDN, and PLE updates across all slots.
        for entry, qs in qsa_targets:
            pfx_len = entry.attach_shared_prefix(qs)
        if restore_gdn_ple:
            for i, (conv, rec) in prepared_rolling.items():
                entry = self.layers[i]
                assert isinstance(entry, RollingDeltaSlotCache)
                entry._apply_prepared_restore(tuple(range(entry.b_slots)), conv, rec)
            for i, (conv, rec) in prepared_b1.items():
                entry = self.layers[i]
                assert isinstance(entry, DeltaSlotCache)
                entry.conv_state = conv
                entry.rec_state = rec
            for ple_state, ps in ple_targets:
                for s in range(int(ple_state.conv.shape[0])):
                    ple_state.restore(ps, slot_ids=(s,))
        return pfx_len


def snapshot_cache_prefix(
    cache: Qwen4Cache,
    slot_id: int = 0,
    *,
    materialize: bool = True,
    compress_gdn_state: bool | str | None = None,
    min_snr_db: float | None = None,
) -> dict[str, Any]:
    """Capture a resting prefix snapshot from `cache` with optional RHT-128 GDN compression."""
    return cache.snapshot_slot(
        slot_id,
        materialize=materialize,
        compress_gdn_state=compress_gdn_state,
        min_snr_db=min_snr_db,
    )


def restore_cache_prefix(
    cache: Qwen4Cache,
    slot_id: int,
    snapshot: dict[str, Any],
    *,
    model: "Qwen4LanguageModel | None" = None,
) -> None:
    """Restore a resting prefix snapshot (compressed or legacy raw FP32) into `cache`."""
    cache.restore_slot(slot_id, snapshot, model=model)


class Qwen4LanguageModel(nn.Module):
    def __init__(self, config: Qwen4Config, *, load_mtp=False, fp32_router: bool = False):
        super().__init__()
        eff_fp32_router = bool(fp32_router)
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [
            Qwen4DecoderLayer(config, i, fp32_router=eff_fp32_router)
            for i in range(config.num_hidden_layers)
        ]
        self.hyper_connection_mixer = _mixer(config, use_combine=False)
        self.mtp = Qwen4MTPModule(config, fp32_router=eff_fp32_router) if load_mtp else None
        self.active_vocab_size = min(ACTIVE_VOCAB_SIZE, config.vocab_size)
        self.lm_head = HeadRows(
            self.embed_tokens.weight[: self.active_vocab_size]
            if config.tie_word_embeddings
            else mx.zeros((self.active_vocab_size, config.hidden_size))
        )
        self.sample_indices = None
        self._cold_lm_head = None
        self.ple_embeddings = {}
        self._fast_b1_weights = None
        self._model_dir = None
        self._fp32_router = eff_fp32_router
        self._expert_offload_pool = None
        self._cold_expert_offload_ratio = 0.0
        self._e8_dir = None
        self._e8_backend = None
        self._e8_load_stats = None
        self._gdn_chunkwise_wy: str | bool = "auto"

    def set_gdn_chunkwise_wy(self, mode: str | bool = "auto") -> None:
        """Configure Chunkwise WY GDN prefill mode across all linear-attention layers."""
        # Validate eagerly against resolve_gdn_chunkwise_wy
        resolve_gdn_chunkwise_wy(mode, t_len=0, exact_order=False, has_mask=False, dk=128, dv=128)
        self._gdn_chunkwise_wy = mode
        for layer in self.layers:
            if getattr(layer, "is_linear", False) and hasattr(layer, "linear_attn"):
                layer.linear_attn.gdn_chunkwise_wy = mode

    def _activation_dtype(self):
        return (
            self.embed_tokens.scales.dtype
            if isinstance(self.embed_tokens, nn.QuantizedEmbedding)
            else self.embed_tokens.weight.dtype
        )

    def make_cache(
        self,
        capacity,
        batch_size=1,
        *,
        gdn_state_mode="fp32",
        kv_mode="bf16",
        indexer_mode="bf16",
        indexer_jensen_beta=None,
        indexer_seed: int | None = None,
        indexer_transient_bf16_prefill: bool = False,
    ):
        c = self.config
        dtype = self._activation_dtype()
        return Qwen4Cache(
            [
                DeltaSlotCache(layer.linear_attn.state_mode(gdn_state_mode), layer_idx=i)
                if layer.is_linear
                else _qsa_cache(
                    c,
                    batch_size,
                    capacity,
                    dtype,
                    kv_mode,
                    indexer_mode=indexer_mode,
                    indexer_jensen_beta=indexer_jensen_beta,
                    layer_idx=i,
                    indexer_seed=indexer_seed,
                    transient_bf16_prefill=indexer_transient_bf16_prefill,
                )
                for i, layer in enumerate(self.layers)
            ],
            {
                i: PLEState(
                    batch_size,
                    c.hc_count * c.hidden_size,
                    state_len=layer.ple.short_conv_state_len,
                    context_len=c.ngram_size - 1,
                    eos_token_id=c.eos_id,
                    dtype=dtype,
                )
                for i, layer in enumerate(self.layers)
                if layer.ple is not None
            },
        )

    def make_rolling_cache(
        self,
        capacity,
        b_slots,
        *,
        gdn_state_mode="int8_ef4",
        kv_mode="bf16",
        indexer_mode="bf16",
        indexer_jensen_beta=None,
        indexer_seed: int | None = None,
        indexer_transient_bf16_prefill: bool = False,
        resting_snapshot_codec: bool | str = "auto",
    ) -> Qwen4Cache:
        """Allocate fixed `[b_slots, ...]` GDN, QSA, and PLE banks for continuous rolling decode."""
        c = self.config
        dtype = self._activation_dtype()
        resolve_resting_gdn_codec(resting_snapshot_codec)
        eff_indexer = (
            "bf16"
            if (indexer_mode == "composed_jensen_32b" and b_slots != 1)
            else indexer_mode
        )
        return Qwen4Cache(
            [
                RollingDeltaSlotCache(
                    b_slots,
                    layer.linear_attn.kernel_size - 1,
                    layer.linear_attn.channels,
                    layer.linear_attn.hv,
                    layer.linear_attn.dv,
                    layer.linear_attn.dk,
                    state_mode=layer.linear_attn.state_mode(gdn_state_mode),
                    conv_dtype=dtype,
                    layer_idx=i,
                    resting_snapshot_codec=resting_snapshot_codec,
                )
                if layer.is_linear
                else _qsa_cache(
                    c,
                    b_slots,
                    capacity,
                    dtype,
                    kv_mode,
                    indexer_mode=eff_indexer,
                    indexer_jensen_beta=indexer_jensen_beta if eff_indexer != "bf16" else None,
                    layer_idx=i,
                    indexer_seed=indexer_seed if eff_indexer != "bf16" else None,
                    transient_bf16_prefill=indexer_transient_bf16_prefill,
                )
                for i, layer in enumerate(self.layers)
            ],
            {
                i: PLEState(
                    b_slots,
                    c.hc_count * c.hidden_size,
                    state_len=layer.ple.short_conv_state_len,
                    context_len=c.ngram_size - 1,
                    eos_token_id=c.eos_id,
                    dtype=dtype,
                )
                for i, layer in enumerate(self.layers)
                if layer.ple is not None
            },
        )

    def pack(self, *, release_sources=False):
        for layer in self.layers:
            layer.pack(release_sources=release_sources)
        self.hyper_connection_mixer.pack(release_sources=release_sources)
        self._fast_b1_weights = None
        return self

    def can_use_fast_b1_decode(self, cache):
        if (
            cache is None
            or mx.default_device() != mx.gpu
            or not mx.metal.is_available()
        ):
            return False
        if self._fast_b1_weights is None:
            c = self.config
            supported = (
                (c.hidden_size, c.hc_count, c.hc_lowrank, c.num_experts_per_tok)
                == (2048, 4, 256, 8)
                and (
                    c.linear_num_key_heads,
                    c.linear_num_value_heads,
                    c.linear_key_head_dim,
                    c.linear_value_head_dim,
                )
                == (16, 32, 128, 128)
                and (c.num_attention_heads, c.num_key_value_heads, c.head_dim)
                == (16, 2, 256)
                and c.output_gate_type == "sigmoid"
                and self.layers
                and self.layers[0].ple is None
                and b1.supports_hc(self.hyper_connection_mixer)
                and all(
                    b1.supports_hc(layer.attn_hyper_connection)
                    and b1.supports_hc(layer.mlp_hyper_connection)
                    and (
                        (
                            layer.linear_attn if layer.is_linear else layer.self_attn
                        )._packed
                        is not None
                    )
                    and layer.mlp.shared_expert._packed is not None
                    for layer in self.layers
                )
            )
            self._fast_b1_weights = bool(supported)
        return self._fast_b1_weights and all(
            isinstance(entry, DeltaSlotCache)
            and entry.state_mode in ("fp32", "int8_ef4")
            if layer.is_linear
            else entry.b_slots == 1
            and entry.kv_mode in ("bf16", "q8", "q4_quarot")
            and entry.dtype == mx.bfloat16
            for layer, entry in zip(self.layers, cache.layers)
        )

    def _decode_b1_layer(self, i, h, normed, cache, ple_embeds=None):
        next_hc = (
            self.hyper_connection_mixer
            if i + 1 == len(self.layers)
            else self.layers[i + 1].attn_hyper_connection
            if self.layers[i + 1].ple is None
            else None
        )
        return self.layers[i].decode_b1(
            h,
            normed,
            cache.layers[i],
            ple_state=cache.ple_states.get(i),
            ple_embeds=ple_embeds,
            next_norm=next_hc.hc_norm if next_hc is not None else None,
        )

    def start_decode_b1(self, inputs, cache):
        trace_forward(self, 1)
        hidden = mx.tile(self.embed_tokens(inputs), (1, 1, self.config.hc_count))
        step = self._decode_b1_layer(0, hidden, None, cache)
        mx.async_eval(*(part for part in step if part is not None))
        return step

    def finish_decode_b1(
        self,
        first,
        cache,
        host_token_ids,
        *,
        ple_embeds_override=None,
        ple_packed_caches=None,
        return_streams=False,
    ):
        h, normed = first
        for i, layer in enumerate(self.layers[1:], 1):
            side = None
            if layer.ple is not None:
                side = (
                    ple_embeds_override.get(i)
                    if isinstance(ple_embeds_override, dict)
                    else ple_embeds_override
                )
                if side is None:
                    p_cache = (
                        ple_packed_caches.get(i)
                        if isinstance(ple_packed_caches, dict)
                        else None
                    )
                    side = cache.ple_states[i].lookup_cpu(
                        self.ple_embeddings[i], host_token_ids, packed_cache=p_cache
                    )
            h, normed = self._decode_b1_layer(i, h, normed, cache, side)
            if i % 4 == 0:
                mx.async_eval(h, normed) if normed is not None else mx.async_eval(h)
        mixed, _ = b1.hc_mix(self.hyper_connection_mixer, normed)
        return (mixed, h) if return_streams else mixed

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
        """Run all decoder layers and return unmixed `[M, T, hc_count * hidden_size]` streams."""
        b, t = int(inputs.shape[0]), int(inputs.shape[1])
        act_dtype = self._activation_dtype()
        if b == 0 or t == 0:
            return mx.zeros(
                (b, t, self.config.hc_count * self.config.hidden_size), dtype=act_dtype
            )
        eff_lengths = _valid_lengths(valid_lengths, b, t, active_mask)
        active = [i for i, val in enumerate(eff_lengths) if val > 0]
        if len(active) != b:
            out = mx.zeros(
                (b, t, self.config.hc_count * self.config.hidden_size), dtype=act_dtype
            )
            if active:
                rows_mx = mx.array(active, dtype=mx.int32)
                sub_host = None
                if host_token_ids is not None:
                    sub_host = np.asarray(host_token_ids)[active]
                sub_override = None
                if ple_embeds_override is not None:
                    if isinstance(ple_embeds_override, dict):
                        sub_override = {
                            k: v[rows_mx] for k, v in ple_embeds_override.items()
                        }
                    else:
                        sub_override = ple_embeds_override[rows_mx]
                sub_pos = (
                    position_ids[..., rows_mx, :]
                    if position_ids is not None and position_ids.ndim > 1
                    else position_ids
                )
                sub_slots = None
                if slot_ids is not None:
                    slots_all = tuple(slot_ids)
                    sub_slots = tuple(slots_all[i] for i in active)
                elif cache is not None:
                    sub_slots = tuple(active)
                sub_lens = tuple(eff_lengths[i] for i in active)
                sub_out = self.forward_streams(
                    inputs[rows_mx],
                    cache,
                    host_token_ids=sub_host,
                    ple_embeds_override=sub_override,
                    ple_packed_caches=ple_packed_caches,
                    position_ids=sub_pos,
                    slot_ids=sub_slots,
                    valid_lengths=sub_lens if any(val != t for val in sub_lens) else None,
                    exact=exact,
                )
                out[rows_mx] = (
                    sub_out if sub_out.dtype == out.dtype else sub_out.astype(out.dtype)
                )
            return out

        trace_forward(self, b)
        is_ragged = any(val != t for val in eff_lengths)
        eff_v_lens = tuple(eff_lengths) if is_ragged else None
        embeddings = self.embed_tokens(inputs)
        hidden = mx.tile(embeddings, (1, 1, self.config.hc_count))
        tokens_host = None
        for i, layer in enumerate(self.layers):
            state = cache.ple_states.get(i) if cache is not None else None
            precomputed = None
            if layer.ple is not None:
                precomputed = (
                    ple_embeds_override.get(i)
                    if isinstance(ple_embeds_override, dict)
                    else ple_embeds_override
                )
                if precomputed is None:
                    if tokens_host is None:
                        tokens_host = (
                            np.asarray(inputs)
                            if host_token_ids is None
                            else host_token_ids
                        )
                    table = self.ple_embeddings[i]
                    p_cache = (
                        ple_packed_caches.get(i)
                        if isinstance(ple_packed_caches, dict)
                        else None
                    )
                    if state is not None:
                        precomputed = state.lookup_cpu(
                            table,
                            tokens_host,
                            slot_ids=slot_ids,
                            valid_lengths=eff_v_lens,
                            packed_cache=p_cache,
                        )
                    else:
                        precomputed = table.lookup_cpu(
                            tokens_host, packed_cache=p_cache
                        )[0]
            hidden = layer(
                hidden,
                cache.layers[i] if cache is not None else None,
                ple_state=state,
                ple_embeds_override=precomputed,
                position_ids=position_ids,
                slot_ids=slot_ids,
                valid_lengths=eff_v_lens,
                exact=exact,
            )
            next_needs_ple = (
                i + 1 < len(self.layers)
                and self.layers[i + 1].ple is not None
                and (
                    ple_embeds_override is None
                    or (
                        isinstance(ple_embeds_override, dict)
                        and ple_embeds_override.get(i + 1) is None
                    )
                )
            )
            if mx.default_device() == mx.gpu and (next_needs_ple or (i + 1) % 8 == 0):
                mx.async_eval(hidden)
        if is_ragged:
            t_idx = mx.arange(t, dtype=mx.int32)[None, :]
            v_arr = mx.array(eff_lengths, dtype=mx.int32)[:, None]
            hidden = mx.where(
                (t_idx < v_arr)[:, :, None], hidden, mx.zeros_like(hidden)
            )
        return hidden

    def forward_hidden(
        self,
        inputs,
        cache=None,
        *,
        ple_embeds_override=None,
        ple_packed_caches=None,
        host_token_ids=None,
        position_ids=None,
        return_streams=False,
    ):
        if (
            inputs.shape == (1, 1)
            and position_ids is None
            and self.can_use_fast_b1_decode(cache)
        ):
            first = self.start_decode_b1(inputs, cache)
            tokens = np.asarray(inputs) if host_token_ids is None else host_token_ids
            return self.finish_decode_b1(
                first,
                cache,
                tokens,
                ple_embeds_override=ple_embeds_override,
                ple_packed_caches=ple_packed_caches,
                return_streams=return_streams,
            )
        is_rolling = cache is not None and any(
            isinstance(entry, RollingDeltaSlotCache) for entry in cache.layers
        )
        c = self.config
        if not is_rolling:
            embeddings = self.embed_tokens(inputs)
            hidden = mx.tile(embeddings, (1, 1, c.hc_count))
            use_fused_prefill = (
                hidden.ndim == 3
                and hidden.shape[0] == 1
                and hidden.shape[1] > 1
                and hidden.dtype == mx.bfloat16
                and position_ids is None
                and (c.hidden_size, c.hc_count, c.num_experts_per_tok) == (2048, 4, 8)
                and mx.default_device() == mx.gpu
                and mx.metal.is_available()
            )
            if use_fused_prefill:
                trace_forward(self, 1)
                normed = None
                for i, layer in enumerate(self.layers):
                    state = cache.ple_states.get(i) if cache is not None else None
                    precomputed = None
                    if layer.ple is not None:
                        precomputed = (
                            ple_embeds_override.get(i)
                            if isinstance(ple_embeds_override, dict)
                            else ple_embeds_override
                        )
                        if precomputed is None:
                            tokens = (
                                np.asarray(inputs)
                                if host_token_ids is None
                                else host_token_ids
                            )
                            table = self.ple_embeddings[i]
                            p_cache = (
                                ple_packed_caches.get(i)
                                if isinstance(ple_packed_caches, dict)
                                else None
                            )
                            precomputed = (
                                state.lookup_cpu(table, tokens, packed_cache=p_cache)
                                if state is not None
                                else table.lookup_cpu(tokens, packed_cache=p_cache)[0]
                            )
                    next_hc = (
                        self.hyper_connection_mixer
                        if i + 1 == len(self.layers)
                        else self.layers[i + 1].attn_hyper_connection
                        if self.layers[i + 1].ple is None
                        else None
                    )
                    hidden, normed = layer.prefill_fused(
                        hidden,
                        normed,
                        cache.layers[i] if cache is not None else None,
                        ple_state=state,
                        ple_embeds_override=precomputed,
                        position_ids=position_ids,
                        next_norm=next_hc.hc_norm if next_hc is not None else None,
                    )
                    next_needs_ple = (
                        i + 1 < len(self.layers)
                        and self.layers[i + 1].ple is not None
                        and (
                            ple_embeds_override is None
                            or (
                                isinstance(ple_embeds_override, dict)
                                and ple_embeds_override.get(i + 1) is None
                            )
                        )
                    )
                    if next_needs_ple or (i + 1) % 8 == 0:
                        mx.async_eval(
                            hidden, normed
                        ) if normed is not None else mx.async_eval(hidden)
                if normed is None:
                    normed = b1.hc_norm(hidden, self.hyper_connection_mixer.hc_norm)
                mixed = self.hyper_connection_mixer.mix_from_normed(normed)
                return (mixed, hidden) if return_streams else mixed
        hidden = self.forward_streams(
            inputs,
            cache,
            host_token_ids=host_token_ids,
            ple_embeds_override=ple_embeds_override,
            ple_packed_caches=ple_packed_caches,
            position_ids=position_ids,
        )
        mixed = self.hyper_connection_mixer(hidden)
        return (mixed, hidden) if return_streams else mixed

    def forward_verify_mtp(
        self,
        inputs: mx.array,
        cache: Qwen4Cache,
        *,
        position_ids: mx.array | None = None,
        host_token_ids=None,
        ple_embeds_override=None,
        ple_packed_caches=None,
        exact_order: bool = True,
        tree_parent_ids: mx.array | None = None,
        deferred_replay: bool = False,
    ) -> tuple[tuple[mx.array, mx.array], mx.array, _MtpTargetTransaction]:
        """Exact `B=1, 1 <= R <= 5` target verifier (or opt-in `exact_order=False` Tree-WY + ReplaySSM)."""
        if exact_order and (tree_parent_ids is not None or deferred_replay):
            raise ValueError(
                "forward_verify_mtp tree_parent_ids / deferred_replay requires exact_order=False"
            )
        if inputs.ndim != 2:
            raise ValueError(
                f"forward_verify_mtp requires [1, T] inputs, got {inputs.shape}"
            )
        b, t = int(inputs.shape[0]), int(inputs.shape[1])
        if b != 1:
            raise ValueError(f"forward_verify_mtp requires B == 1; got B={b}")
        max_r = 5 if exact_order else 32
        if not (1 <= t <= max_r):
            raise ValueError(
                f"forward_verify_mtp enforces 1 <= R <= {max_r}; got R={t}"
            )
        if cache is None:
            raise ValueError("forward_verify_mtp requires a live B=1 Qwen4Cache")
        if len(cache.layers) != len(self.layers):
            raise ValueError("cache layer count does not match model")
        if not exact_order and tree_parent_ids is not None:
            has_non_gdn = any((not layer.is_linear) or (layer.ple is not None) for layer in self.layers)
            if has_non_gdn and not _is_linear_chain_parents(tree_parent_ids, t):
                raise ValueError(
                    "forward_verify_mtp on hybrid QSA/PLE models supports only linear-chain tree_parent_ids; "
                    "branching trees require GDN-only layers or QSA tree-mask support"
                )

        gdn_sink: dict[
            int, list[tuple[mx.array | None, mx.array | tuple[mx.array, ...] | None]]
        ] = {}
        qsa_saved_offsets: dict[int, tuple[BatchQSAKVCache, int]] = {}
        ple_spec_states: dict[int, _PLESpeculativeState] = {}

        for i, (layer, entry) in enumerate(zip(self.layers, cache.layers)):
            if layer.is_linear:
                if not isinstance(entry, DeltaSlotCache):
                    raise ValueError(
                        "forward_verify_mtp requires DeltaSlotCache for linear layers"
                    )
                eff_layer_mode = layer.linear_attn.state_mode(entry.state_mode)
                entry._eff_state_mode = eff_layer_mode
                if exact_order:
                    if entry.replay_ring is not None and entry.replay_ring.has_pending:
                        entry.flush_replay_ring(eff_mode=eff_layer_mode)
                    gdn_sink[i] = [(entry.conv_state, entry.rec_state)]
                else:
                    gdn_sink[i] = [(entry.conv_state, entry._raw_rec_base())]
            else:
                if not isinstance(entry, BatchQSAKVCache) or entry.b_slots != 1:
                    raise ValueError(
                        "forward_verify_mtp requires B=1 BatchQSAKVCache for QSA layers"
                    )
                if int(entry.offsets[0]) + t > int(entry.cap):
                    raise ValueError(
                        f"QSA cache capacity exceeded at layer {i}: "
                        f"offset={entry.offsets[0]} + T={t} > cap={entry.cap}"
                    )
                qsa_saved_offsets[i] = (entry, int(entry.offsets[0]))
            if layer.ple is not None:
                has_override = (
                    isinstance(ple_embeds_override, dict) and i in ple_embeds_override
                ) or (
                    ple_embeds_override is not None
                    and not isinstance(ple_embeds_override, dict)
                )
                if not has_override and host_token_ids is None:
                    table = self.ple_embeddings.get(i)
                    if table is None or not getattr(table, "is_device_readable", False):
                        raise ValueError(
                            "Host-backed PLE requires host_token_ids or ple_embeds_override; "
                            "device-only verification requires a device-readable PLE backend"
                        )
                ple_state = cache.ple_states.get(i)
                if ple_state is not None:
                    ple_spec_states[i] = _PLESpeculativeState(
                        ple_state,
                        ple_state.snapshot(slot_ids=(0,), materialize=False),
                        slot_id=0,
                    )

        tx = _MtpTargetTransaction(
            cache,
            t,
            gdn_sink,
            qsa_saved_offsets,
            ple_spec_states,
            slot_id=0,
        )
        try:
            c = self.config
            embeddings = self.embed_tokens(inputs)
            hidden = mx.tile(embeddings, (1, 1, c.hc_count))
            use_fused_verify = (
                exact_order
                and hidden.ndim == 3
                and hidden.dtype == mx.bfloat16
                and (c.hidden_size, c.hc_count, c.num_experts_per_tok) == (2048, 4, 8)
                and mx.default_device() == mx.gpu
                and mx.metal.is_available()
            )
            trace_forward(self, 1)
            normed = None
            for i, layer in enumerate(self.layers):
                ple_state = cache.ple_states.get(i)
                precomputed = None
                if layer.ple is not None:
                    precomputed = (
                        ple_embeds_override.get(i)
                        if isinstance(ple_embeds_override, dict)
                        else ple_embeds_override
                    )
                    if precomputed is None:
                        table = self.ple_embeddings[i]
                        prev_host = (
                            ple_spec_states[i].pre_snapshot.prev_tokens
                            if i in ple_spec_states
                            else None
                        )
                        if host_token_ids is not None:
                            p_cache = (
                                ple_packed_caches.get(i)
                                if isinstance(ple_packed_caches, dict)
                                else None
                            )
                            precomputed = table.lookup_cpu(
                                host_token_ids, prev_host, packed_cache=p_cache
                            )[0]
                        else:
                            precomputed = table.lookup_device(inputs, prev_host)
                next_needs_ple = (
                    i + 1 < len(self.layers)
                    and self.layers[i + 1].ple is not None
                    and host_token_ids is not None
                    and (
                        ple_embeds_override is None
                        or (
                            isinstance(ple_embeds_override, dict)
                            and ple_embeds_override.get(i + 1) is None
                        )
                    )
                )
                if use_fused_verify:
                    next_hc = (
                        self.hyper_connection_mixer
                        if i + 1 == len(self.layers)
                        else self.layers[i + 1].attn_hyper_connection
                        if self.layers[i + 1].ple is None
                        else None
                    )
                    hidden, normed = layer.verify_fused(
                        hidden,
                        normed,
                        cache.layers[i],
                        ple_state=ple_state,
                        ple_embeds_override=precomputed,
                        position_ids=position_ids,
                        gdn_sink=gdn_sink,
                        ple_window_out=ple_spec_states.get(i),
                        next_norm=next_hc.hc_norm if next_hc is not None else None,
                    )
                    if next_needs_ple or (i + 1) % 8 == 0:
                        mx.async_eval(
                            hidden, normed
                        ) if normed is not None else mx.async_eval(hidden)
                else:
                    hidden = layer(
                        hidden,
                        cache.layers[i],
                        ple_state=ple_state,
                        ple_embeds_override=precomputed,
                        position_ids=position_ids,
                        exact_verify=True,
                        gdn_sink=gdn_sink,
                        ple_window_out=ple_spec_states.get(i),
                        tree_parent_ids=tree_parent_ids,
                        verify_exact_order=exact_order,
                        deferred_replay=deferred_replay,
                    )
                    if mx.default_device() == mx.gpu and (
                        next_needs_ple or (i + 1) % 8 == 0
                    ):
                        mx.async_eval(hidden)
            if use_fused_verify:
                if normed is None:
                    normed = b1.hc_norm(hidden, self.hyper_connection_mixer.hc_norm)
                mixed = self.hyper_connection_mixer.mix_from_normed(normed, exact=True)
            else:
                mixed = self.hyper_connection_mixer(hidden, exact=True)
            am_mx = lm_head_argmax_rows(mixed, self.lm_head)
            return (mixed, hidden), am_mx, tx
        except BaseException:
            tx.rollback()
            raise

    def lm_head_slice(self, x, sample_indices=None):
        """Score active rows, or explicit original token IDs without a full matmul."""
        if sample_indices is None:
            return self.lm_head(x)
        if self.sample_indices is None:
            return self.lm_head.select(sample_indices)(x)
        if self._cold_lm_head is not None:
            return self._cold_lm_head.rows(sample_indices)(x)
        raise ValueError(
            "scoring original rows outside a remapped head requires a cold head"
        )

    def compute_full_logits_1d(self, hidden):
        if self.sample_indices is not None and self._cold_lm_head is not None:
            return self._cold_lm_head.compute_full_logits_1d(hidden)
        return self.lm_head(hidden.reshape(-1))

    def lm_head_argmax(self, hidden, *, telemetry=False, valid_mask=None):
        row = hidden.reshape(-1)
        idx, stats = _argmax_bf16_single_pass(
            row, self.lm_head, telemetry=telemetry, valid_mask=valid_mask
        )
        return (row, idx, stats) if telemetry else (row, idx)

    def __call__(self, inputs, cache=None, **kwargs):
        return self.lm_head(self.forward_hidden(inputs, cache, **kwargs))

    def close(self):
        for embedding in self.ple_embeddings.values():
            embedding.close()
        if self._cold_lm_head is not None:
            self._cold_lm_head.close()
        if self._expert_offload_pool is not None:
            self._expert_offload_pool.close()
            self._expert_offload_pool = None


def load_qwen4_model(model_dir, **kwargs):
    """Load local checkpoint shards, materializing only tensors used by the text model.

    Pass ``e8_dir`` (and optional ``e8_backend``) to perform a zero-spike direct load of
    Conway-Sloane E8 routed experts while skipping base MoE tensors and MoE-only shards.
    """
    from ._checkpoint import load_qwen4_model as load

    return load(model_dir, **kwargs)


__all__ = [
    "ColdLMHead",
    "DeltaSlotCache",
    "DeltaSlotSnapshot",
    "Qwen4Cache",
    "Qwen4Config",
    "Qwen4DecoderLayer",
    "Qwen4GatedDeltaNet",
    "Qwen4LanguageModel",
    "Qwen4MTPModule",
    "Qwen4SparseMoeBlock",
    "RESTING_GDN_CODEC_RHT128",
    "RollingDeltaSlotCache",
    "load_qwen4_model",
    "resolve_resting_gdn_codec",
    "restore_cache_prefix",
    "snapshot_cache_prefix",
    "snapshot_nbytes",
]

"""Qwen Sparse Attention with pooled index keys and fixed-capacity KV slots."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from fast_shared._codec_trace import trace_selection
from fast_shared._kv_decode_metal import merge_attention_lse_log2
from fast_shared.hw_check import detect_apple10_d256_force_fused
from fast_shared.kv_quant import (
    _bf16_sdpa_with_lse,
    _scores_softmax_and_lse,
    fused_quantized_sdpa,
    get_hadamard_bank,
)
from fast_shared.kv_sketch import (
    can_use_qsa_zero_copy_block_gather,
    can_use_qsa_zero_copy_block_gather_batched,
    sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal,
    sparse_gather_sdpa_4d_th_qsa_blocks_metal,
)
from fast_shared.qsa_indexer_32b import (
    IndexerMode32B,
    QSAIndexer32BCache,
    QSAIndexer32BSnapshot,
)
from fast_shared.topk_metal import (
    hist11_fp16bin_topk_f32_metal,
    should_use_hist11_topk_metal,
)

from . import _decode_kernels as b1
from ._qsa_indexer_metal import (
    fused_qsa_indexer_score_and_mask_metal,
    should_use_qsa_indexer_score_metal,
)
from . import _qsa_prefill as _qsa_prefill_mod
from ._qsa_prefill import indexed_prefill
from .hc import Qwen4RMSNorm, _exact_linear, _pack_into, _project
from .ple import _slot_ids

_THETA = 10_000_000
_SECTION = (11, 11, 10)
# Up to 8K keys, Steel masked SDPA is the fallback for non-MMA-eligible shapes
# (T=1 without zero-copy gather, padded/ragged, exact, non-GQA-8, or L < 3072).
_MASKED_SDPA_MAX_KEYS = 8192
_MASKED_SDPA_MAX_MASK_ELEMS = 512 * 8192
# `fs-h7eq` / `fs-lwg0`: for narrow B=1 bf16 multi-token appends (`2 <= T <= 16`)
# on `2K < L <= 8K` (`exact=False`, unpadded, GQA-8 D=256 R=4), `fs-appn` Split-K
# / `fs-nje0` MMA `indexed_prefill` beats `_masked_dense` 1.26x-9.28x isolated.
_BF16_SMALL_T_SPARSE_MAX_T: int = 16
# `fs-gty4` (post-`fs-nje0`): for bf16 MMA-eligible sparse prefill/append
# (`sub_b * t >= _GQA8_MMA_MIN_BT`, `exact=False`, causal/unpadded, non-ragged,
# GQA-8 D=256 R=4), routing `L >= 3072` directly to `indexed_prefill` MMA beats
# `_masked_dense` 1.29x-3.22x isolated and cuts up to 1.37 GB peak dense mask RAM
# while preserving `_masked_dense` for `L < 3072`.
_BF16_MMA_SPARSE_MIN_KEYS: int = 3072
_QSA_INDEXER_BASE_SEED: int = 20261206
_QSA_INDEXER_LAYER_SEED_STRIDE: int = 1009
_LAST_B1_POS: tuple[int, mx.array] | None = None
_ZERO_I32: mx.array | None = None
_ZERO_U32: mx.array | None = None


def _has_32b_metal_backend() -> bool:
    return bool(mx.default_device() == mx.gpu and mx.metal.is_available())


def _should_use_bf16_sparse_indexed_prefill(
    *,
    indexed_ok: bool,
    is_quant_bank: bool,
    exact: bool,
    has_cache: bool,
    any_padded: bool,
    sub_ragged: bool,
    q_dtype: Any,
    n_heads: int,
    n_kv_heads: int,
    ratio: int,
    b: int,
    sub_b: int,
    t: int,
    sub_key_len: int,
) -> bool:
    """Return True when bf16 sparse prefill/append should bypass `_masked_dense` for `indexed_prefill`."""
    if not (
        indexed_ok
        and t > 1
        and not is_quant_bank
        and not exact
        and has_cache
        and not any_padded
        and not sub_ragged
        and q_dtype == mx.bfloat16
        and n_kv_heads > 0
        and n_heads % n_kv_heads == 0
        and (n_heads // n_kv_heads) == 8
        and ratio == 4
    ):
        return False
    small_t_bf16_sparse = (
        b == 1
        and 2 <= t <= _BF16_SMALL_T_SPARSE_MAX_T
        and sub_key_len > 2048
    )
    mma_bf16_sparse = (
        sub_b * t >= _qsa_prefill_mod._GQA8_MMA_MIN_BT
        and sub_key_len >= _BF16_MMA_SPARSE_MIN_KEYS
    )
    return small_t_bf16_sparse or mma_bf16_sparse


def _b1_pos_arr(pos: int) -> mx.array:
    global _LAST_B1_POS
    cached = _LAST_B1_POS
    if cached is not None and cached[0] == pos:
        return cached[1]
    arr = mx.array([pos], dtype=mx.int32)
    _LAST_B1_POS = (pos, arr)
    return arr


def _zero_i32() -> mx.array:
    global _ZERO_I32
    if _ZERO_I32 is None:
        _ZERO_I32 = mx.zeros((1,), dtype=mx.int32)
    return _ZERO_I32


def _zero_u32() -> mx.array:
    global _ZERO_U32
    if _ZERO_U32 is None:
        _ZERO_U32 = mx.zeros((1,), dtype=mx.uint32)
    return _ZERO_U32


@lru_cache(maxsize=32)
def _cached_u32_1(val: int) -> mx.array:
    return mx.array([int(val)], dtype=mx.uint32)


@mx.compile
def _rotate(x, angles):
    half = angles.shape[-1]
    c, s = mx.cos(angles)[:, None], mx.sin(angles)[:, None]
    a = x[..., :half].astype(mx.float32)
    b = x[..., half : 2 * half].astype(mx.float32)
    y = mx.concatenate([a * c - b * s, b * c + a * s], axis=-1).astype(x.dtype)
    return mx.concatenate([y, x[..., 2 * half :]], axis=-1)


@lru_cache(maxsize=1)
def _rotary_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_mrope",
        input_names=["x", "positions", "freq", "selector"],
        output_names=["y"],
        source="""
            uint i = thread_position_in_grid.x;
            uint width = x_shape[3];
            uint time = x_shape[2];
            uint heads = x_shape[1];
            uint batches = x_shape[0];
            uint lanes = width - HALF;
            if (i >= batches * heads * time * lanes) return;
            uint f = i % lanes;
            uint row = i / lanes;
            uint base = row * width;
            if (f >= HALF) {
                y[base + f + HALF] = x[base + f + HALF];
                return;
            }
            uint b = row / (heads * time);
            uint axis = MULTI ? uint(selector[f]) : 0;
            float angle = float(positions[(axis * batches + b) * time + row % time]) * freq[f];
            float c = metal::cos(angle);
            float s = metal::sin(angle);
            float a = float(x[base + f]);
            float z = float(x[base + f + HALF]);
            y[base + f] = static_cast<ACT>(a * c - z * s);
            y[base + f + HALF] = static_cast<ACT>(z * c + a * s);
        """,
    )


def _position_ids(position_ids, batch, length):
    if position_ids.ndim == 1:
        position_ids = mx.broadcast_to(position_ids[None], (batch, length))
    if position_ids.shape not in ((batch, length), (3, batch, length)):
        raise ValueError("positions must have shape [T], [B,T] or [3,B,T]")
    return position_ids


class Qwen4RotaryEmbedding:
    """Interleave MRoPE axes across frequencies, pairing the two rotary halves."""

    def __init__(self, dims, *, theta=_THETA, section=_SECTION):
        if dims < 0 or dims % 2 or len(section) != 3:
            raise ValueError("rotary dims must be even and MRoPE needs three sections")
        self.dims = dims
        self.inv_freq = (
            1.0 / (theta ** (mx.arange(0, dims, 2, dtype=mx.float32) / dims))
            if dims
            else mx.zeros((0,), dtype=mx.float32)
        )
        axes = [0] * (dims // 2)
        for axis in (1, 2):
            for i in range(axis, min(section[axis] * 3, len(axes)), 3):
                axes[i] = axis
        self.selector = mx.array(axes, dtype=mx.int32)

    def __call__(self, x, position_ids):
        if not self.dims:
            return x
        b, h, t, d = x.shape
        if self.dims > d:
            raise ValueError("rotary width exceeds head width")
        positions = _position_ids(position_ids, b, t)
        if mx.default_device() == mx.gpu and mx.metal.is_available():
            work = b * h * t * (d - self.dims // 2)
            return _rotary_kernel()(
                inputs=[x, positions, self.inv_freq, self.selector],
                template=[
                    ("ACT", x.dtype),
                    ("HALF", self.dims // 2),
                    ("MULTI", positions.ndim == 3),
                ],
                grid=(work, 1, 1),
                threadgroup=(min(work, 256), 1, 1),
                output_shapes=[x.shape],
                output_dtypes=[x.dtype],
            )[0]
        if positions.ndim == 3:
            positions = mx.take(positions, self.selector, axis=0).transpose(1, 2, 0)
        else:
            positions = positions[..., None]
        return _rotate(x, positions.astype(mx.float32) * self.inv_freq)


def _steps(length):
    return mx.arange(length, dtype=mx.int32)


def _detach_copy(arr: mx.array) -> mx.array:
    """Create a fresh contiguous allocation that does not pin a larger source bank."""
    if arr.size == 0:
        return mx.zeros(arr.shape, dtype=arr.dtype)
    return mx.contiguous(mx.take(arr, mx.arange(arr.shape[0], dtype=mx.int32), axis=0))


def _bank_nbytes(bank) -> int:
    if isinstance(bank, tuple):
        return sum(int(part.nbytes) for part in bank)
    return int(bank.nbytes)


def _valid_lengths(valid_lengths, batch: int, length: int, active_mask=None) -> list[int]:
    if valid_lengths is not None:
        if isinstance(valid_lengths, mx.array) or len(valid_lengths) != batch:
            raise ValueError("valid_lengths must contain one host integer per row")
        lens = []
        for raw in valid_lengths:
            if isinstance(raw, bool) or not isinstance(raw, int):
                if hasattr(raw, "item") and not isinstance(raw, mx.array):
                    raw = int(raw.item())
                else:
                    raise ValueError("valid_lengths entries must be host integers")
            if not 0 <= raw <= length:
                raise ValueError(f"valid_lengths entry {raw} out of range [0, {length}]")
            lens.append(int(raw))
    else:
        lens = [length] * batch
    if active_mask is not None:
        if isinstance(active_mask, mx.array) or len(active_mask) != batch:
            raise ValueError("active_mask must contain one host boolean per row")
        lens = [val if flag else 0 for val, flag in zip(lens, active_mask)]
    return lens


def _combine_lse_log2(lse1: mx.array, lse2: mx.array) -> mx.array:
    """Combine two FP32 base-2 log-sum-exp tensors safely (handling `-1e38` empty rows)."""
    l1 = lse1.astype(mx.float32)  # guard: allow-fp32
    l2 = lse2.astype(mx.float32)  # guard: allow-fp32
    neg_thr = mx.array(-1e37, dtype=mx.float32)  # guard: allow-fp32
    neg_inf = mx.array(-1e38, dtype=mx.float32)  # guard: allow-fp32
    one_f = mx.array(1.0, dtype=mx.float32)  # guard: allow-fp32
    v1 = l1 > neg_thr
    v2 = l2 > neg_thr
    m = mx.maximum(l1, l2)
    diff = mx.minimum(mx.abs(l1 - l2), mx.array(80.0, dtype=mx.float32))  # guard: allow-fp32
    both = m + mx.log2(one_f + mx.exp2(-diff))
    return mx.where(v1 & v2, both, mx.where(v1, l1, mx.where(v2, l2, neg_inf)))


def _concat_banks(a, b, *, axis: int = 1):
    if isinstance(a, tuple):
        return tuple(mx.concatenate([pa, pb], axis=axis) for pa, pb in zip(a, b))
    return mx.concatenate([a, b], axis=axis)


@dataclass(frozen=True)
class QSASnapshot:
    """Detached single-slot QSA state (`[1, n, ...]`) accountable by `PrefixTree`."""

    k: mx.array | tuple[mx.array, mx.array, mx.array]
    v: mx.array | tuple[mx.array, mx.array, mx.array]
    index_keys: mx.array
    positions: mx.array
    pooled_keys: mx.array
    kv_mode: str = "bf16"
    group_size: int = 64
    compress_ratio: int = 4
    indexer_32b: QSAIndexer32BSnapshot | None = None
    k_sink_bf16: mx.array | None = None
    v_sink_bf16: mx.array | None = None
    k_hot_bf16: mx.array | None = None
    v_hot_bf16: mx.array | None = None
    hot_start_rel: int = 0

    @property
    def nbytes(self) -> int:
        win_bytes = sum(
            int(arr.nbytes)
            for arr in (self.k_sink_bf16, self.v_sink_bf16, self.k_hot_bf16, self.v_hot_bf16)
            if arr is not None
        )
        return (
            _bank_nbytes(self.k)
            + _bank_nbytes(self.v)
            + int(self.index_keys.nbytes)
            + int(self.positions.nbytes)
            + int(self.pooled_keys.nbytes)
            + (self.indexer_32b.nbytes if self.indexer_32b is not None else 0)
            + win_bytes
        )

    def arrays(self) -> list[mx.array]:
        out: list[mx.array] = []
        out.extend(self.k if isinstance(self.k, tuple) else (self.k,))
        out.extend(self.v if isinstance(self.v, tuple) else (self.v,))
        out.extend((self.index_keys, self.positions, self.pooled_keys))
        if self.indexer_32b is not None:
            out.extend(self.indexer_32b.arrays())
        for arr in (self.k_sink_bf16, self.v_sink_bf16, self.k_hot_bf16, self.v_hot_bf16):
            if arr is not None:
                out.append(arr)
        return out


class BatchQSAKVCache:
    """Fixed-capacity [slot,time,head,dim] banks, appended via indexed scatter.

    Offsets and padding count physical columns (including supplied leading
    padding). The scheduler passes host slot IDs and active flags, so no
    device-to-host read is needed. Trim lowers the visible lengths of both
    banks. A re-completed block overwrites the invalid pooled entry.
    """

    def __init__(
        self,
        b_slots,
        cap,
        n_kv_heads=2,
        head_dim=256,
        index_head_dim=128,
        *,
        compress_ratio=4,
        left_padding=None,
        dtype=mx.bfloat16,
        kv_mode="bf16",
        group_size=64,
        indexer_mode: IndexerMode32B = "bf16",
        indexer_jensen_beta: float | None = None,
        index_tail_ring: int | None = 32,
        bf16_window: bool | None = None,
        n_sinks: int = 8,
        n_hot: int = 32,
        layer_idx: int = 0,
        indexer_seed: int | None = None,
        transient_bf16_prefill: bool = False,
    ):
        if min(b_slots, cap, n_kv_heads, head_dim, index_head_dim, compress_ratio) <= 0:
            raise ValueError("cache dimensions must be positive")
        if kv_mode not in ("bf16", "q8", "q4_quarot") or (
            kv_mode == "q8"
            and (group_size not in (32, 64, 128) or head_dim % group_size)
        ) or (
            kv_mode == "q4_quarot"
            and (group_size != 64 or head_dim % 64 != 0)
        ):
            raise ValueError("invalid QSA KV quantization")
        if indexer_mode not in ("bf16", "rb2_112_32b", "composed_jensen_32b"):
            raise ValueError(f"invalid QSA indexer_mode {indexer_mode!r}")
        if indexer_mode != "bf16" and index_head_dim != 128:
            raise ValueError("32B QSA indexer requires index_head_dim=128")
        if indexer_mode == "composed_jensen_32b" and b_slots != 1:
            raise ValueError(
                "composed_jensen_32b QSA indexer requires b_slots=1; use rb2_112_32b for batched caches"
            )
        if isinstance(layer_idx, bool) or not isinstance(layer_idx, int) or layer_idx < 0:
            raise ValueError(f"layer_idx must be a non-negative integer; got {layer_idx!r}")
        if indexer_seed is not None and (
            isinstance(indexer_seed, bool)
            or not isinstance(indexer_seed, int)
            or indexer_seed < 0
        ):
            raise ValueError(
                f"indexer_seed must be None or a non-negative integer; got {indexer_seed!r}"
            )
        if index_tail_ring is not None:
            if (
                isinstance(index_tail_ring, bool)
                or not isinstance(index_tail_ring, int)
                or index_tail_ring < compress_ratio
                or index_tail_ring % compress_ratio != 0
            ):
                raise ValueError(
                    "index_tail_ring must be None or a positive multiple of compress_ratio"
                )
        self.b_slots, self.cap = b_slots, cap
        self.n_kv_heads, self.head_dim, self.index_head_dim = (
            n_kv_heads,
            head_dim,
            index_head_dim,
        )
        self.compress_ratio, self.dtype, self.kv_mode, self.group_size = (
            compress_ratio,
            dtype,
            kv_mode,
            group_size,
        )
        self.kv_bits: int = 16 if kv_mode == "bf16" else (4 if kv_mode == "q4_quarot" else 8)
        self.use_quarot: bool = kv_mode == "q4_quarot"
        self.has_bf16_window: bool = (
            (kv_mode == "q4_quarot") if bf16_window is None else bool(bf16_window and kv_mode != "bf16")
        )
        self.n_sinks: int = int(n_sinks) if self.has_bf16_window else 0
        self.n_hot: int = int(n_hot) if self.has_bf16_window else 0
        if self.n_sinks < 0 or self.n_hot < 0:
            raise ValueError(f"Invalid QSA bf16_window config: n_sinks={self.n_sinks}, n_hot={self.n_hot}")
        self._shared_prefix: QSASnapshot | None = None
        self.indexer_mode: IndexerMode32B = indexer_mode
        self.indexer_jensen_beta: float | None = indexer_jensen_beta
        self.layer_idx: int = int(layer_idx)
        self.indexer_seed: int | None = None if indexer_seed is None else int(indexer_seed)
        self.index_tail_ring: int | None = index_tail_ring
        self._use_index_ring: bool = index_tail_ring is not None and cap > index_tail_ring
        self.offsets = [0] * b_slots
        self.rope_offset_delta: int = 0
        self.left_padding = (
            [0] * b_slots if left_padding is None else list(left_padding)
        )
        if len(self.left_padding) != b_slots or any(
            not isinstance(p, int) or not 0 <= p < cap for p in self.left_padding
        ):
            raise ValueError("invalid cache left padding")
        self._tail_floor: list[int] = list(self.left_padding)
        shape = (b_slots, cap, n_kv_heads)
        self.k_buf = self._kv_bank(shape)
        self.v_buf = self._kv_bank(shape)
        self.k_sink_bf16: mx.array | None = (
            mx.zeros((b_slots, self.n_sinks, n_kv_heads, head_dim), dtype=dtype)
            if (self.has_bf16_window and self.n_sinks > 0)
            else None
        )
        self.v_sink_bf16: mx.array | None = (
            mx.zeros((b_slots, self.n_sinks, n_kv_heads, head_dim), dtype=dtype)
            if (self.has_bf16_window and self.n_sinks > 0)
            else None
        )
        self.k_hot_bf16: mx.array | None = (
            mx.zeros((b_slots, self.n_hot, n_kv_heads, head_dim), dtype=dtype)
            if (self.has_bf16_window and self.n_hot > 0)
            else None
        )
        self.v_hot_bf16: mx.array | None = (
            mx.zeros((b_slots, self.n_hot, n_kv_heads, head_dim), dtype=dtype)
            if (self.has_bf16_window and self.n_hot > 0)
            else None
        )
        self._sink_valid_len: list[int] = [0] * b_slots
        self._hot_valid_start: list[int] = list(self.left_padding)
        self._hot_valid_end: list[int] = list(self.left_padding)
        self._hot_sealed_end: list[int] = list(self.left_padding)
        idx_cap = int(index_tail_ring) if self._use_index_ring and index_tail_ring is not None else cap
        self.index_keys = mx.zeros((b_slots, idx_cap, index_head_dim), dtype=dtype)
        _can_32b_drop = (
            indexer_mode == "rb2_112_32b"
            or (
                indexer_mode == "composed_jensen_32b"
                and b_slots == 1
                and self.left_padding[0] == 0
            )
        )
        self._drop_pooled_bf16: bool = bool(
            indexer_mode != "bf16"
            and _can_32b_drop
            and _has_32b_metal_backend()
        )
        self._transient_bf16_prefill_init: bool = bool(
            transient_bf16_prefill and self._drop_pooled_bf16 and b_slots == 1
        )
        self._transient_bf16_prefill: bool = self._transient_bf16_prefill_init
        alloc_pooled_bf16 = (not self._drop_pooled_bf16) or self._transient_bf16_prefill
        self.pooled_keys = mx.zeros(
            (b_slots, (cap // compress_ratio) if alloc_pooled_bf16 else 0, index_head_dim),
            dtype=dtype,
        )
        self._positions = mx.zeros((b_slots, cap, 3), dtype=mx.int32)
        self._indexer = None
        self._indexer_32b_slot_pos_ok: list[bool] = [
            True if indexer_mode == "rb2_112_32b" else (p == 0)
            for p in self.left_padding
        ]
        resolved_indexer_seed = (
            _QSA_INDEXER_BASE_SEED + self.layer_idx * _QSA_INDEXER_LAYER_SEED_STRIDE
            if self.indexer_seed is None
            else self.indexer_seed
        )
        self._indexer_32b: QSAIndexer32BCache | None = (
            QSAIndexer32BCache(
                mode=indexer_mode,
                compress_ratio=compress_ratio,
                jensen_beta=indexer_jensen_beta,
                jensen_mode="linear",
                seed=resolved_indexer_seed,
                b_slots=b_slots,
            )
            if indexer_mode != "bf16"
            else None
        )

    def _ensure_transient_pooled_bf16_allocated(self) -> None:
        """Lazily allocate transient BF16 `pooled_keys` on first block write/restore after reset."""
        if self._transient_bf16_prefill and self.pooled_keys.shape[1] == 0:
            want_blocks = self.cap // self.compress_ratio
            if want_blocks > 0:
                self.pooled_keys = mx.zeros(
                    (self.b_slots, want_blocks, self.index_head_dim), dtype=self.dtype
                )

    def release_prefill_pooled_bf16(self) -> int:
        """Free transient BF16 `pooled_keys` post-prefill so decode holds only `32 B/block` keys."""
        if (
            not self._drop_pooled_bf16
            or self._shared_prefix is not None
            or not all(self._indexer_32b_slot_pos_ok)
        ):
            return 0
        self._transient_bf16_prefill = False
        if self.pooled_keys.shape[1] == 0:
            return 0
        freed = int(self.pooled_keys.nbytes)
        self.pooled_keys = mx.zeros(
            (self.b_slots, 0, self.index_head_dim), dtype=self.dtype
        )
        return freed

    @property
    def _indexer_32b_pos_ok(self) -> bool:
        return bool(self._indexer_32b_slot_pos_ok[0])

    @_indexer_32b_pos_ok.setter
    def _indexer_32b_pos_ok(self, value: bool) -> None:
        self._indexer_32b_slot_pos_ok[0] = bool(value)

    def active_indexer_nbytes(self) -> int:
        """Active memory footprint of pooled QSA indexer keys (`32 B/blk` when 32B active, else `256 B/blk`)."""
        if self._indexer_32b is not None and self.pooled_keys.shape[1] == 0:
            return self._indexer_32b.active_nbytes()
        comp = sum(self.complete_counts)
        return int(comp * self.index_head_dim * self.dtype.size) + (
            self._indexer_32b.active_nbytes() if self._indexer_32b is not None else 0
        )

    def live_index_tail(self, slot_id: int) -> mx.array:
        """Return chronological `[rem, index_head_dim]` incomplete mod-`compress_ratio` tail tokens."""
        s = _slot_ids((slot_id,), 1, self.b_slots)[0]
        off = self.offsets[s]
        p = self.left_padding[s]
        rem = max(off - p, 0) % self.compress_ratio
        if rem == 0:
            return mx.zeros((0, self.index_head_dim), dtype=self.dtype)
        start = off - rem
        if self._use_index_ring and self.index_tail_ring is not None:
            cols = mx.remainder(mx.arange(start, off, dtype=mx.int32), self.index_tail_ring)
            return self.index_keys[s, cols]
        return self.index_keys[s, start:off]

    def _ensure_pooled_bf16(self, indexer=None) -> mx.array:
        """Lazily reconstruct BF16 `pooled_keys` from `index_keys` on rare fallback paths."""
        want_blocks = self.cap // self.compress_ratio
        if self.pooled_keys.shape[1] >= want_blocks:
            return self.pooled_keys
        eff_indexer = self._indexer if indexer is None else indexer
        bank = mx.zeros((self.b_slots, want_blocks, self.index_head_dim), dtype=self.dtype)
        ratio = self.compress_ratio
        exact_blocks = []
        evicted_blocks = []
        for s in range(self.b_slots):
            p = self.left_padding[s]
            comp = max(self.offsets[s] - p, 0) // ratio
            floor_s = self._tail_floor[s] if self._use_index_ring else p
            for i in range(comp):
                first = p + ratio * i
                if first >= floor_s:
                    exact_blocks.append((s, i, first))
                else:
                    evicted_blocks.append((s, i, first))
        if evicted_blocks:
            if self._indexer_32b is None:
                raise ValueError(
                    "Cannot reconstruct evicted BF16 pooled_keys when index_tail_ring is active without 32B indexer"
                )
            ev_by_slot: dict[int, list[int]] = {}
            for s, i, _ in evicted_blocks:
                ev_by_slot.setdefault(s, []).append(i)
            for s, blk_ids in ev_by_slot.items():
                idx_mx = mx.array(blk_ids, dtype=mx.int32)
                if self._indexer_32b.slot_calibrated[s]:
                    mu_s = self._indexer_32b.slot_mu(s)
                    assert mu_s is not None
                    bank[s, idx_mx] = mu_s.astype(self.dtype)
                else:
                    staged = self._indexer_32b.slot_staged_blocks(s)
                    if staged is None or int(staged.shape[0]) <= max(blk_ids):
                        raise ValueError(
                            f"Cannot reconstruct evicted BF16 pooled_keys for slot {s} when index_tail_ring is active without calibrated/staged 32B indexer"
                        )
                    bank[s, idx_mx] = staged[idx_mx].astype(self.dtype)
        if exact_blocks:
            b, i, first = (mx.array(col, dtype=mx.int32) for col in zip(*exact_blocks))
            cols = first[:, None] + _steps(ratio)
            if self._use_index_ring and self.index_tail_ring is not None:
                cols = mx.remainder(cols, self.index_tail_ring)
            raw = self.index_keys[b[:, None], cols]
            mean = mx.mean(raw.astype(mx.float32), axis=1).astype(self.dtype)
            if eff_indexer is not None:
                pos = self._positions[b, first].transpose(1, 0)[..., None]
                mean = eff_indexer.rotate_pooled(mean[:, None], pos)[:, 0]
            bank[b, i] = mean
        self.pooled_keys = bank
        return self.pooled_keys

    def _kv_bank(self, shape):
        if self.kv_mode == "bf16":
            return mx.zeros((*shape, self.head_dim), dtype=self.dtype)
        groups = (*shape, self.head_dim // self.group_size)
        pack_d = (self.head_dim * self.kv_bits) // 32
        return (
            mx.zeros((*shape, pack_d), dtype=mx.uint32),
            mx.zeros(groups, dtype=self.dtype),
            mx.zeros(groups, dtype=self.dtype),
        )

    @property
    def offset(self):
        return tuple(self.offsets)

    @property
    def complete_counts(self):
        return tuple(
            max(o - p, 0) // self.compress_ratio
            for o, p in zip(self.offsets, self.left_padding)
        )

    def _effective_local_n_sinks(self) -> int:
        if not self.has_bf16_window or self.n_sinks <= 0:
            return 0
        return max(0, self.n_sinks - self.shared_prefix_len)

    def _slot_bf16_window_bounds(
        self,
        slots: Sequence[int],
        *,
        end: int | None = None,
    ) -> tuple[list[int], list[int], list[int], bool]:
        """Return per-row `(sink_lens, hot_starts, hot_ends, any_active)` for `slots` clamped at `end`."""
        sink_lens: list[int] = []
        hot_starts: list[int] = []
        hot_ends: list[int] = []
        any_active = False
        if not self.has_bf16_window:
            zeros = [0] * len(slots)
            return zeros, zeros, zeros, False
        has_sk = self.k_sink_bf16 is not None and self.v_sink_bf16 is not None and self.n_sinks > 0
        has_ht = self.k_hot_bf16 is not None and self.v_hot_bf16 is not None and self.n_hot > 0
        for s in slots:
            pad = self.left_padding[s]
            lim = self.offsets[s] if end is None else min(self.offsets[s], int(end))
            n_sk = min(self._sink_valid_len[s], max(lim - pad, 0)) if has_sk else 0
            if has_ht:
                h_lo = max(pad + n_sk, self._hot_valid_start[s])
                h_hi = min(lim, self._hot_valid_end[s])
                if h_hi <= h_lo:
                    h_lo = lim
                    h_hi = lim
            else:
                h_lo = lim
                h_hi = lim
            sink_lens.append(n_sk)
            hot_starts.append(h_lo)
            hot_ends.append(h_hi)
            if n_sk > 0 or h_hi > h_lo:
                any_active = True
        return sink_lens, hot_starts, hot_ends, any_active

    def _write_kv(self, bank, idx, value, *, already_rotated: bool = False):
        value = value.astype(self.dtype)
        if self.kv_mode != "bf16":
            if self.use_quarot and not already_rotated:
                value = get_hadamard_bank(self.head_dim).transform(value, inverse=False)
            packed = mx.quantize(value, group_size=self.group_size, bits=self.kv_bits)
            for target, part in zip(bank, packed):
                target[idx] = part
        else:
            bank[idx] = value

    def _rotate_kv_pair(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        """Single-launch fused FWHT-64 rotation of `(keys, values)` along head axis (`axis=-2`)."""
        k_bf = keys.astype(self.dtype)
        v_bf = values.astype(self.dtype)
        if not self.use_quarot:
            return k_bf, v_bf
        bank = get_hadamard_bank(self.head_dim)
        kv_rot = bank.transform(mx.concatenate([k_bf, v_bf], axis=-2), inverse=False)
        return mx.split(kv_rot, [self.n_kv_heads], axis=-2)

    def _write_bf16_window(
        self,
        slots: Sequence[int],
        starts: Sequence[int],
        eff_lengths: Sequence[int],
        keys: mx.array,
        values: mx.array,
        *,
        already_rotated: bool = False,
    ) -> None:
        """Keep exact BF16 attention sinks `[0..eff_sinks)` and rolling hot ring `[end-n_hot..end)` in the matching basis (`fs-8pru`)."""
        if not self.has_bf16_window:
            return
        if self.use_quarot and not already_rotated:
            k_bf, v_bf = self._rotate_kv_pair(keys, values)
        else:
            k_bf = keys if keys.dtype == self.dtype else keys.astype(self.dtype)
            v_bf = values if values.dtype == self.dtype else values.astype(self.dtype)
        eff_sinks = self._effective_local_n_sinks()
        for r, (s, start, val) in enumerate(zip(slots, starts, eff_lengths)):
            if val <= 0:
                continue
            pad = self.left_padding[s]
            pos_end = start + val
            if self.k_sink_bf16 is not None and self.v_sink_bf16 is not None and eff_sinks > 0:
                sink_hi = pad + eff_sinks
                if start < sink_hi:
                    end_sink = min(pos_end, sink_hi)
                    n_copy = end_sink - start
                    dst_a = max(0, start - pad)
                    src_a = max(0, pad - start)
                    if dst_a < eff_sinks and src_a < val:
                        take = min(n_copy, eff_sinks - dst_a, val - src_a)
                        if take > 0:
                            self.k_sink_bf16[s, dst_a : dst_a + take] = k_bf[r, src_a : src_a + take]
                            self.v_sink_bf16[s, dst_a : dst_a + take] = v_bf[r, src_a : src_a + take]
                            if dst_a <= self._sink_valid_len[s]:
                                self._sink_valid_len[s] = max(self._sink_valid_len[s], dst_a + take)
            if self.k_hot_bf16 is not None and self.v_hot_bf16 is not None and self.n_hot > 0:
                if val == 1:
                    h_col = start % self.n_hot
                    self.k_hot_bf16[s, h_col : h_col + 1] = k_bf[r, 0:1]
                    self.v_hot_bf16[s, h_col : h_col + 1] = v_bf[r, 0:1]
                    keep = 1
                else:
                    keep = min(val, self.n_hot)
                    src_a = val - keep
                    dst_cols = mx.remainder(mx.arange(pos_end - keep, pos_end, dtype=mx.int32), self.n_hot)
                    self.k_hot_bf16[s, dst_cols] = k_bf[r, src_a:val]
                    self.v_hot_bf16[s, dst_cols] = v_bf[r, src_a:val]
                if self._hot_valid_end[s] == start and self._hot_valid_end[s] > self._hot_valid_start[s]:
                    self._hot_valid_start[s] = max(pad, self._hot_valid_start[s], pos_end - self.n_hot)
                    self._hot_valid_end[s] = pos_end
                else:
                    self._hot_valid_start[s] = max(pad, pos_end - keep)
                    self._hot_valid_end[s] = pos_end

    def _flush_hot_to_quant(self, s: int) -> None:
        """Seal deferred `append_b1` BF16 hot-ring tokens `[self._hot_sealed_end[s], self.offsets[s])` into `k_buf`/`v_buf`."""
        seal_hi = self.offsets[s]
        seal_lo = self._hot_sealed_end[s]
        if (
            seal_hi <= seal_lo
            or not self.has_bf16_window
            or self.kv_mode == "bf16"
            or self.k_hot_bf16 is None
            or self.v_hot_bf16 is None
            or self.n_hot <= 0
        ):
            self._hot_sealed_end[s] = seal_hi
            return
        seal_lo = max(seal_lo, self._hot_valid_start[s])
        if seal_hi <= seal_lo:
            self._hot_sealed_end[s] = seal_hi
            return
        n_seal = seal_hi - seal_lo
        r_lo = seal_lo % self.n_hot
        r_hi = seal_hi % self.n_hot
        if n_seal == self.n_hot and r_lo == 0:
            k_seg = self.k_hot_bf16[s]
            v_seg = self.v_hot_bf16[s]
        elif r_lo < r_hi and n_seal < self.n_hot:
            k_seg = self.k_hot_bf16[s, r_lo:r_hi]
            v_seg = self.v_hot_bf16[s, r_lo:r_hi]
        else:
            cols = mx.remainder(mx.arange(seal_lo, seal_hi, dtype=mx.int32), self.n_hot)
            k_seg = self.k_hot_bf16[s, cols]
            v_seg = self.v_hot_bf16[s, cols]
        sl = slice(seal_lo, seal_hi)
        self._write_kv(self.k_buf, (s, sl), k_seg, already_rotated=True)
        self._write_kv(self.v_buf, (s, sl), v_seg, already_rotated=True)
        self._hot_sealed_end[s] = seal_hi

    def apply_bf16_window_override(
        self,
        kv_bf16: mx.array,
        slots: Sequence[int],
        *,
        is_value: bool = False,
        end: int | None = None,
        rotated: bool = False,
    ) -> mx.array:
        """Overlay BF16 sinks and hot tail onto `[B, T, H_kv, D]` KV tensors (basis-consistent with `use_quarot`)."""
        if not self.has_bf16_window:
            return kv_bf16
        sink_bank = self.v_sink_bf16 if is_value else self.k_sink_bf16
        hot_bank = self.v_hot_bf16 if is_value else self.k_hot_bf16
        out = kv_bf16
        t_len = int(out.shape[1]) if end is None else min(int(out.shape[1]), int(end))
        sink_lens, hot_starts, hot_ends, any_win = self._slot_bf16_window_bounds(slots, end=t_len)
        if not any_win:
            return out
        need_inv = bool(self.use_quarot and not rotated)
        h_bank = get_hadamard_bank(self.head_dim) if need_inv else None
        for r, (s, n_sk, h_lo, h_hi) in enumerate(zip(slots, sink_lens, hot_starts, hot_ends)):
            pad = self.left_padding[s]
            if sink_bank is not None and n_sk > 0:
                sk_val = sink_bank[s, :n_sk]
                if h_bank is not None:
                    sk_val = h_bank.transform(sk_val, inverse=True).astype(out.dtype)
                out[r, pad : pad + n_sk] = sk_val
            if hot_bank is not None and h_hi > h_lo:
                src_cols = mx.remainder(mx.arange(h_lo, h_hi, dtype=mx.int32), self.n_hot)
                ht_val = hot_bank[s, src_cols]
                if h_bank is not None:
                    ht_val = h_bank.transform(ht_val, inverse=True).astype(out.dtype)
                out[r, h_lo:h_hi] = ht_val
        return out

    @property
    def shared_prefix_len(self) -> int:
        """Token count of attached zero-copy `[1, L_sys, ...]` shared prefix (`0` if detached)."""
        sp = getattr(self, "_shared_prefix", None)
        return 0 if sp is None else int(sp.positions.shape[1])

    def attach_shared_prefix(self, snapshot: QSASnapshot) -> int:
        """Attach a read-only `[1, L_sys, ...]` QSASnapshot shared zero-copy across all `b_slots` (`fs-gadf`, `fs-8pru`)."""
        if not isinstance(snapshot, QSASnapshot):
            raise TypeError("snapshot must be a QSASnapshot")
        if (
            snapshot.kv_mode != self.kv_mode
            or snapshot.group_size != self.group_size
            or snapshot.compress_ratio != self.compress_ratio
        ):
            raise ValueError("Shared prefix snapshot format does not match target BatchQSAKVCache")
        if any(o > p for o, p in zip(self.offsets, self.left_padding)):
            raise ValueError("Cannot attach shared prefix after local suffix tokens were appended")
        if self._drop_pooled_bf16 and int(self.pooled_keys.shape[1]) == 0:
            raise ValueError(
                "Cannot attach shared prefix onto a 32B QSA cache without materialized BF16 pooled_keys"
            )
        l_sys = int(snapshot.positions.shape[1])
        pre_comp = l_sys // self.compress_ratio
        if pre_comp > 0 and int(snapshot.pooled_keys.shape[1]) != pre_comp:
            raise ValueError(
                f"Shared prefix snapshot requires materialized BF16 pooled_keys of length {pre_comp}, "
                f"got {int(snapshot.pooled_keys.shape[1])}"
            )
        self._shared_prefix = snapshot
        return int(self.shared_prefix_len)

    def detach_shared_prefix(self) -> None:
        """Detach any attached zero-copy shared prefix."""
        self._shared_prefix = None

    def shared_prefix_kv_nbytes(self) -> int:
        """Byte footprint of attached read-only `[1, L_sys, ...]` shared-prefix K/V + BF16 window."""
        sp = self._shared_prefix
        if sp is None:
            return 0
        total = _bank_nbytes(sp.k) + _bank_nbytes(sp.v)
        for arr in (sp.k_sink_bf16, sp.v_sink_bf16, sp.k_hot_bf16, sp.v_hot_bf16):
            if arr is not None:
                total += int(arr.nbytes)
        return total

    def active_kv_nbytes(self, *, include_shared_prefix: bool = False) -> int:
        """Active K/V bytes across local slots (`1x` shared prefix when `include_shared_prefix=True`)."""
        total = self.shared_prefix_kv_nbytes() if include_shared_prefix else 0
        for s in range(self.b_slots):
            n_s = max(self.offsets[s] - self.left_padding[s], 0)
            if n_s <= 0:
                continue
            sl = slice(self.left_padding[s], self.offsets[s])
            total += _bank_nbytes(_map_bank(self.k_buf, lambda b: b[s : s + 1, sl]))
            total += _bank_nbytes(_map_bank(self.v_buf, lambda b: b[s : s + 1, sl]))
            if self.has_bf16_window:
                n_sk = self._sink_valid_len[s]
                n_ht = max(0, self._hot_valid_end[s] - self._hot_valid_start[s])
                if n_sk > 0 and self.k_sink_bf16 is not None and self.v_sink_bf16 is not None:
                    total += int(self.k_sink_bf16[s : s + 1, :n_sk].nbytes + self.v_sink_bf16[s : s + 1, :n_sk].nbytes)
                if n_ht > 0 and self.k_hot_bf16 is not None and self.v_hot_bf16 is not None:
                    total += int(self.k_hot_bf16[s : s + 1, :n_ht].nbytes + self.v_hot_bf16[s : s + 1, :n_ht].nbytes)
        return total

    def allocated_kv_nbytes(self, *, include_shared_prefix: bool = False) -> int:
        """Allocated K/V bytes for local capacity banks (+ `1x` shared prefix if requested)."""
        total = self.shared_prefix_kv_nbytes() if include_shared_prefix else 0
        total += _bank_nbytes(self.k_buf) + _bank_nbytes(self.v_buf)
        for arr in (self.k_sink_bf16, self.v_sink_bf16, self.k_hot_bf16, self.v_hot_bf16):
            if arr is not None:
                total += int(arr.nbytes)
        return total

    def shared_prefix_kv_broadcast(
        self,
        slots: Sequence[int],
        *,
        is_value: bool = False,
    ) -> Any:
        """Return zero-copy `[len(slots), L_sys, ...]` broadcast view of the shared prefix K or V bank."""
        sp = self._shared_prefix
        if sp is None:
            return None
        b_out = len(slots)
        src = sp.v if is_value else sp.k
        return _map_bank(src, lambda arr: mx.broadcast_to(arr, (b_out, *arr.shape[1:])))

    def shared_prefix_pooled_broadcast(self, slots: Sequence[int]) -> mx.array | None:
        """Return zero-copy `[len(slots), comp_sys, index_head_dim]` broadcast view of shared prefix pooled keys."""
        sp = self._shared_prefix
        if sp is None or int(sp.pooled_keys.shape[1]) == 0:
            return None
        return mx.broadcast_to(sp.pooled_keys, (len(slots), *sp.pooled_keys.shape[1:]))

    def dequantize_slot_kv(
        self,
        slots: Sequence[int],
        end: int,
        *,
        include_shared_prefix: bool = True,
    ) -> tuple[mx.array, mx.array]:
        """Dequantize `[len(slots), L, H_kv, D]` K/V overlaying rotated Sink/Hot BEFORE inverse FWHT-64."""
        slots_t = tuple(slots)
        h_bank = get_hadamard_bank(self.head_dim) if self.use_quarot else None

        def _deq_raw(bank: Any) -> mx.array:
            if not isinstance(bank, tuple):
                return bank
            w, s, b = bank
            return mx.dequantize(w, s, b, group_size=self.group_size, bits=self.kv_bits).astype(self.dtype)

        for s in slots_t:
            if self._hot_sealed_end[s] < self.offsets[s]:
                self._flush_hot_to_quant(s)
        k_sel = _map_bank(self.k_buf, lambda bank: self._select_rows(bank, slots_t, end))
        v_sel = _map_bank(self.v_buf, lambda bank: self._select_rows(bank, slots_t, end))
        k_suf = _deq_raw(k_sel)
        v_suf = _deq_raw(v_sel)
        if self.has_bf16_window:
            k_suf = self.apply_bf16_window_override(k_suf, slots_t, is_value=False, end=end, rotated=True)
            v_suf = self.apply_bf16_window_override(v_suf, slots_t, is_value=True, end=end, rotated=True)
        if h_bank is not None and int(k_suf.shape[1]) > 0:
            k_suf = h_bank.transform(k_suf, inverse=True).astype(self.dtype)
            v_suf = h_bank.transform(v_suf, inverse=True).astype(self.dtype)

        if include_shared_prefix and self._shared_prefix is not None and self.shared_prefix_len > 0:
            sp = self._shared_prefix
            k_pre = _deq_raw(sp.k)
            v_pre = _deq_raw(sp.v)
            if sp.k_sink_bf16 is not None and sp.v_sink_bf16 is not None and int(sp.k_sink_bf16.shape[1]) > 0:
                n_sk = int(sp.k_sink_bf16.shape[1])
                k_pre[0, :n_sk] = sp.k_sink_bf16[0]
                v_pre[0, :n_sk] = sp.v_sink_bf16[0]
            if sp.k_hot_bf16 is not None and sp.v_hot_bf16 is not None and int(sp.k_hot_bf16.shape[1]) > 0:
                n_ht = int(sp.k_hot_bf16.shape[1])
                h0 = int(sp.hot_start_rel)
                k_pre[0, h0 : h0 + n_ht] = sp.k_hot_bf16[0]
                v_pre[0, h0 : h0 + n_ht] = sp.v_hot_bf16[0]
            if h_bank is not None and int(k_pre.shape[1]) > 0:
                k_pre = h_bank.transform(k_pre, inverse=True).astype(self.dtype)
                v_pre = h_bank.transform(v_pre, inverse=True).astype(self.dtype)
            if len(slots_t) > 1:
                k_pre = mx.broadcast_to(k_pre, (len(slots_t), *k_pre.shape[1:]))
                v_pre = mx.broadcast_to(v_pre, (len(slots_t), *v_pre.shape[1:]))
            k_suf = mx.concatenate([k_pre, k_suf], axis=1)
            v_suf = mx.concatenate([v_pre, v_suf], axis=1)
        return k_suf, v_suf

    def append(
        self,
        keys,
        values,
        index_keys,
        *,
        position_ids=None,
        indexer=None,
        slot_ids=None,
        active_mask=None,
        valid_lengths=None,
    ):
        """Append B,T,H,D keys/values and B,T,I raw index keys."""
        batch, length = keys.shape[:2]
        slots = _slot_ids(slot_ids, batch, self.b_slots)
        if (
            keys.shape != (batch, length, self.n_kv_heads, self.head_dim)
            or values.shape != keys.shape
            or index_keys.shape != (batch, length, self.index_head_dim)
        ):
            raise ValueError("KV or index dimensions do not match cache")
        eff_lengths = _valid_lengths(valid_lengths, batch, length, active_mask)
        active = [i for i, val in enumerate(eff_lengths) if val > 0]
        if not active or not length:
            return
        if len(active) != batch:
            rows = mx.array(active, dtype=mx.int32)
            slots = tuple(slots[i] for i in active)
            eff_lengths = [eff_lengths[i] for i in active]
            keys, values, index_keys = keys[rows], values[rows], index_keys[rows]
            if position_ids is not None and position_ids.ndim > 1:
                position_ids = position_ids[..., rows, :]
        if self._indexer is not indexer and any(
            o > p for o, p in zip(self.offsets, self.left_padding)
        ):
            raise ValueError("the same indexer must be used for a live cache")
        starts = [self.offsets[s] for s in slots]
        ends = [start + val for start, val in zip(starts, eff_lengths)]
        if max(ends) > self.cap:
            raise ValueError("QSA KV capacity exceeded")
        for s in slots:
            if self._hot_sealed_end[s] < self.offsets[s]:
                self._flush_hot_to_quant(s)
        self._indexer = indexer
        positions = mx.array(starts, dtype=mx.int32)[:, None] + _steps(length)
        raw_pos_in = position_ids
        if position_ids is None:
            padding = mx.array([self.left_padding[s] for s in slots], dtype=mx.int32)
            delta = (int(self.rope_offset_delta) if slots == (0,) else 0) + self.shared_prefix_len
            position_ids = mx.maximum(positions - padding[:, None] + delta, 0)
        position_ids = _position_ids(position_ids, len(slots), length)
        if self._indexer_32b is not None and self.indexer_mode == "composed_jensen_32b":
            if (raw_pos_in is not None and raw_pos_in.ndim == 3) or int(self.rope_offset_delta) != 0:
                self._indexer_32b_pos_ok = False
        if position_ids.ndim == 2:
            position_ids = mx.broadcast_to(
                position_ids[..., None], (*position_ids.shape, 3)
            )
        else:
            position_ids = position_ids.transpose(1, 2, 0)

        if self.use_quarot:
            k_in, v_in = self._rotate_kv_pair(keys, values)
            already_rot = True
        else:
            k_in, v_in = keys, values
            already_rot = False

        uniform_len = eff_lengths[0] if len(set(eff_lengths)) == 1 else None
        if uniform_len is not None:
            slot_idx = mx.array(slots, dtype=mx.int32)
            if uniform_len == 1:
                idx = (slot_idx, positions[:, 0])
                self._write_kv(self.k_buf, idx, k_in[:, 0], already_rotated=already_rot)
                self._write_kv(self.v_buf, idx, v_in[:, 0], already_rotated=already_rot)
                if not self._use_index_ring:
                    self.index_keys[idx] = index_keys[:, 0].astype(self.dtype)
                self._positions[idx] = position_ids[:, 0]
            else:
                idx = (slot_idx[:, None], positions[:, :uniform_len])
                self._write_kv(self.k_buf, idx, k_in[:, :uniform_len], already_rotated=already_rot)
                self._write_kv(self.v_buf, idx, v_in[:, :uniform_len], already_rotated=already_rot)
                if not self._use_index_ring:
                    self.index_keys[idx] = index_keys[:, :uniform_len].astype(self.dtype)
                self._positions[idx] = position_ids[:, :uniform_len]
        else:
            for r, (s, start, end, val) in enumerate(
                zip(slots, starts, ends, eff_lengths)
            ):
                sl = slice(start, end)
                self._write_kv(self.k_buf, (s, sl), k_in[r, :val], already_rotated=already_rot)
                self._write_kv(self.v_buf, (s, sl), v_in[r, :val], already_rotated=already_rot)
                if not self._use_index_ring:
                    self.index_keys[s, sl] = index_keys[r, :val].astype(self.dtype)
                self._positions[s, sl] = position_ids[r, :val]
        if self.has_bf16_window:
            self._write_bf16_window(slots, starts, eff_lengths, k_in, v_in, already_rotated=already_rot)

        ratio = self.compress_ratio
        if self._use_index_ring and self.index_tail_ring is not None:
            ring = self.index_tail_ring
            ik_cast = index_keys.astype(self.dtype)
            batch_32b: list[tuple[int, mx.array]] = []
            for r, (s, a, z, val) in enumerate(zip(slots, starts, ends, eff_lengths)):
                p = self.left_padding[s]
                c_old = max(a - p, 0) // ratio
                c_new = max(z - p, 0) // ratio
                if c_new > c_old:
                    n_blk = c_new - c_old
                    tail_start = p + c_old * ratio
                    prev_tail = max(a - tail_start, 0)
                    parts = []
                    if prev_tail > 0:
                        cols = mx.remainder(
                            mx.arange(tail_start, a, dtype=mx.int32), ring
                        )
                        parts.append(self.index_keys[s, cols])
                    in_skip = max(tail_start - a, 0)
                    need_from_in = n_blk * ratio - prev_tail
                    parts.append(ik_cast[r, in_skip : in_skip + need_from_in])
                    joined = (
                        parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
                    )
                    mean = mx.mean(
                        joined.astype(mx.float32).reshape(
                            n_blk, ratio, self.index_head_dim
                        ),
                        axis=1,
                    ).astype(self.dtype)
                    if indexer is not None:
                        first_cols = mx.array(
                            [p + (c_old + j) * ratio for j in range(n_blk)],
                            dtype=mx.int32,
                        )
                        pos = self._positions[s, first_cols].transpose(1, 0)[..., None]
                        mean = indexer.rotate_pooled(mean[:, None], pos)[:, 0]
                    self._ensure_transient_pooled_bf16_allocated()
                    if self.pooled_keys.shape[1] > 0:
                        self.pooled_keys[s, c_old:c_new] = mean
                    if self._indexer_32b is not None and (
                        self.indexer_mode == "rb2_112_32b"
                        or (s == 0 and self.left_padding[0] == 0)
                    ):
                        if c_old < self._indexer_32b.slot_n_blocks[s]:
                            self._indexer_32b.rewind_slot(s, c_old)
                        if c_old == self._indexer_32b.slot_n_blocks[s]:
                            batch_32b.append((s, mean))
                        else:
                            self._indexer_32b_slot_pos_ok[s] = False
                keep = min(val, ring)
                src_start = val - keep
                dst_cols = mx.remainder(mx.arange(z - keep, z, dtype=mx.int32), ring)
                self.index_keys[s, dst_cols] = ik_cast[r, src_start:val]
                if val >= ring:
                    self._tail_floor[s] = max(p, z - ring)
                else:
                    self._tail_floor[s] = max(self._tail_floor[s], p, z - ring)
                self.offsets[s] = z
                self._hot_sealed_end[s] = z
            if batch_32b and self._indexer_32b is not None:
                self._indexer_32b.append_slots_blocks(batch_32b)
        else:
            blocks = []
            slot_ranges: list[tuple[int, int, int, int]] = []
            for s, a, z in zip(slots, starts, ends):
                p = self.left_padding[s]
                c_old = max(a - p, 0) // ratio
                c_new = max(z - p, 0) // ratio
                if c_new > c_old:
                    start_off = len(blocks)
                    blocks.extend(
                        (s, i, p + ratio * i)
                        for i in range(c_old, c_new)
                    )
                    slot_ranges.append((s, c_old, start_off, len(blocks)))
            if blocks:
                b, i, first = (mx.array(col, dtype=mx.int32) for col in zip(*blocks))
                raw = self.index_keys[b[:, None], first[:, None] + _steps(ratio)]
                mean = mx.mean(raw.astype(mx.float32), axis=1).astype(self.dtype)
                if indexer is not None:
                    pos = self._positions[b, first].transpose(1, 0)[..., None]
                    mean = indexer.rotate_pooled(mean[:, None], pos)[:, 0]
                self._ensure_transient_pooled_bf16_allocated()
                if self.pooled_keys.shape[1] > 0:
                    self.pooled_keys[b, i] = mean
                if self._indexer_32b is not None:
                    batch_32b_nr: list[tuple[int, mx.array]] = []
                    for s, c_old, off_a, off_z in slot_ranges:
                        if self.indexer_mode != "rb2_112_32b" and (
                            s != 0 or self.left_padding[0] != 0
                        ):
                            continue
                        if c_old < self._indexer_32b.slot_n_blocks[s]:
                            self._indexer_32b.rewind_slot(s, c_old)
                        if c_old == self._indexer_32b.slot_n_blocks[s]:
                            batch_32b_nr.append((s, mean[off_a:off_z]))
                        else:
                            self._indexer_32b_slot_pos_ok[s] = False
                    if batch_32b_nr:
                        self._indexer_32b.append_slots_blocks(batch_32b_nr)
            for s, end in zip(slots, ends):
                self.offsets[s] = end
                self._hot_sealed_end[s] = end

    def reset(self, *, left_padding=None) -> None:
        """Reset all slots and re-arm transient BF16 prefill state for the next request."""
        self.reset_slots(tuple(range(self.b_slots)), left_padding=left_padding)

    def reset_slots(self, slot_ids, *, left_padding=None):
        """Reset slot offsets and left padding in place without touching capacity banks."""
        slots = tuple(slot_ids)
        if not slots:
            return
        slots = _slot_ids(slots, len(slots), self.b_slots)
        if left_padding is None:
            pads = [0] * len(slots)
        elif isinstance(left_padding, int) and not isinstance(left_padding, bool):
            pads = [int(left_padding)] * len(slots)
        else:
            pads = list(left_padding)
            if len(pads) != len(slots):
                raise ValueError("left_padding must match slot_ids length")
        for p in pads:
            if isinstance(p, bool) or not isinstance(p, int) or not 0 <= p < self.cap:
                raise ValueError("invalid cache left padding")
        for s, p in zip(slots, pads):
            self.left_padding[s] = p
            self.offsets[s] = p
            self._tail_floor[s] = p
            self._sink_valid_len[s] = 0
            self._hot_valid_start[s] = p
            self._hot_valid_end[s] = p
            self._hot_sealed_end[s] = p
        if 0 in slots:
            self.rope_offset_delta = 0
        if self._indexer_32b is not None:
            for s in slots:
                self._indexer_32b_slot_pos_ok[s] = (
                    True if self.indexer_mode == "rb2_112_32b" else (self.left_padding[s] == 0)
                )
            self._indexer_32b.reset_slots(slots)
        if self._transient_bf16_prefill_init and all(
            o <= p for o, p in zip(self.offsets, self.left_padding)
        ):
            self._transient_bf16_prefill = True

    def snapshot_slot(self, slot_id, *, stop=None, materialize=True) -> QSASnapshot:
        """Capture a detached `[1, n, ...]` snapshot of valid columns `[pad, stop)` (+ shared prefix if attached)."""
        s = _slot_ids((slot_id,), 1, self.b_slots)[0]
        pad = self.left_padding[s]
        cur_end = self.offsets[s]
        end = cur_end if stop is None else int(stop)
        if end < pad or end > cur_end:
            raise ValueError(
                f"QSA snapshot stop={end} outside live slot range [{pad}, {cur_end}]"
            )
        n = end - pad
        complete = n // self.compress_ratio
        if self._hot_sealed_end[s] < cur_end:
            self._flush_hot_to_quant(s)
        k_snap = _map_bank(self.k_buf, lambda bank: _detach_copy(bank[s : s + 1, pad:end]))
        v_snap = _map_bank(self.v_buf, lambda bank: _detach_copy(bank[s : s + 1, pad:end]))
        if self._use_index_ring and self.index_tail_ring is not None:
            ring = self.index_tail_ring
            rem = n % self.compress_ratio
            avail_start = max(pad, self._tail_floor[s])
            if end >= avail_start:
                keep = min(n, ring, end - avail_start)
                if keep > 0:
                    cols = mx.remainder(mx.arange(end - keep, end, dtype=mx.int32), ring)
                    idx_snap = mx.contiguous(self.index_keys[s : s + 1, cols])
                else:
                    idx_snap = mx.zeros((1, 0, self.index_head_dim), dtype=self.dtype)
            elif rem == 0:
                idx_snap = mx.zeros((1, 0, self.index_head_dim), dtype=self.dtype)
            else:
                raise ValueError(
                    f"QSA snapshot stop={end} falls below retained index_tail_ring floor {avail_start} with unaligned tail"
                )
        else:
            idx_snap = _detach_copy(self.index_keys[s : s + 1, pad:end])
        pos_snap = _detach_copy(self._positions[s : s + 1, pad:end])
        idx32_snap: QSAIndexer32BSnapshot | None = None
        if (
            self._indexer_32b is not None
            and self._indexer_32b_slot_pos_ok[s]
            and (self.indexer_mode == "rb2_112_32b" or (s == 0 and self.left_padding[0] == 0))
            and self._indexer_32b.slot_n_blocks[s] >= complete
            and self._shared_prefix is None
        ):
            idx32_snap = self._indexer_32b.snapshot_slot(s, complete)
        if self.pooled_keys.shape[1] == 0 and idx32_snap is not None:
            pool_snap = mx.zeros((1, 0, self.index_head_dim), dtype=self.dtype)
        else:
            pool_bank = self._ensure_pooled_bf16() if self.pooled_keys.shape[1] == 0 else self.pooled_keys
            pool_snap = _detach_copy(pool_bank[s : s + 1, :complete])

        k_sink_snap: mx.array | None = None
        v_sink_snap: mx.array | None = None
        k_hot_snap: mx.array | None = None
        v_hot_snap: mx.array | None = None
        hot_start_rel: int = 0
        if self.has_bf16_window:
            s_lens, h_starts, h_ends, _ = self._slot_bf16_window_bounds((s,), end=end)
            n_sk = s_lens[0]
            h_lo = h_starts[0]
            h_hi = h_ends[0]
            if n_sk > 0 and self.k_sink_bf16 is not None and self.v_sink_bf16 is not None:
                k_sink_snap = _detach_copy(self.k_sink_bf16[s : s + 1, :n_sk])
                v_sink_snap = _detach_copy(self.v_sink_bf16[s : s + 1, :n_sk])
            if h_hi > h_lo and self.k_hot_bf16 is not None and self.v_hot_bf16 is not None:
                h_cols = mx.remainder(mx.arange(h_lo, h_hi, dtype=mx.int32), self.n_hot)
                k_hot_snap = mx.contiguous(self.k_hot_bf16[s : s + 1, h_cols])
                v_hot_snap = mx.contiguous(self.v_hot_bf16[s : s + 1, h_cols])
                hot_start_rel = h_lo - pad

        sp = self._shared_prefix
        if sp is not None and self.shared_prefix_len > 0:
            l_sys = self.shared_prefix_len
            if n == 0:
                k_snap = _map_bank(sp.k, _detach_copy)
                v_snap = _map_bank(sp.v, _detach_copy)
                idx_snap = _detach_copy(sp.index_keys)
                pos_snap = _detach_copy(sp.positions)
                pool_snap = _detach_copy(sp.pooled_keys)
                k_sink_snap = _detach_copy(sp.k_sink_bf16) if sp.k_sink_bf16 is not None else None
                v_sink_snap = _detach_copy(sp.v_sink_bf16) if sp.v_sink_bf16 is not None else None
                k_hot_snap = _detach_copy(sp.k_hot_bf16) if sp.k_hot_bf16 is not None else None
                v_hot_snap = _detach_copy(sp.v_hot_bf16) if sp.v_hot_bf16 is not None else None
                hot_start_rel = int(sp.hot_start_rel)
            else:
                k_snap = _concat_banks(sp.k, k_snap, axis=1)
                v_snap = _concat_banks(sp.v, v_snap, axis=1)
                pos_snap = mx.concatenate([sp.positions, pos_snap], axis=1)
                idx_snap = mx.concatenate([sp.index_keys, idx_snap], axis=1)
                if self._use_index_ring and self.index_tail_ring is not None and int(idx_snap.shape[1]) > self.index_tail_ring:
                    idx_snap = mx.contiguous(idx_snap[:, -self.index_tail_ring :])
                if int(sp.pooled_keys.shape[1]) == l_sys // self.compress_ratio and l_sys % self.compress_ratio == 0:
                    pool_snap = mx.concatenate([sp.pooled_keys, pool_snap], axis=1)
                else:
                    pool_snap = mx.zeros((1, 0, self.index_head_dim), dtype=self.dtype)
                # Merge sink window: shared prefix sinks + optional local sinks if l_sys < n_sinks
                sk_k_parts = [a for a in (sp.k_sink_bf16, k_sink_snap) if a is not None and int(a.shape[1]) > 0]
                sk_v_parts = [a for a in (sp.v_sink_bf16, v_sink_snap) if a is not None and int(a.shape[1]) > 0]
                if sk_k_parts:
                    k_sink_snap = mx.contiguous(
                        (sk_k_parts[0] if len(sk_k_parts) == 1 else mx.concatenate(sk_k_parts, axis=1))[:, : self.n_sinks]
                    )
                    v_sink_snap = mx.contiguous(
                        (sk_v_parts[0] if len(sk_v_parts) == 1 else mx.concatenate(sk_v_parts, axis=1))[:, : self.n_sinks]
                    )
                # Merge hot window: prefer local hot tail, prepend contiguous prefix hot if total < n_hot
                if k_hot_snap is not None and v_hot_snap is not None and int(k_hot_snap.shape[1]) > 0:
                    n_loc_h = int(k_hot_snap.shape[1])
                    abs_loc_lo = l_sys + hot_start_rel
                    if (
                        n_loc_h < self.n_hot
                        and sp.k_hot_bf16 is not None
                        and sp.v_hot_bf16 is not None
                        and int(sp.k_hot_bf16.shape[1]) > 0
                        and int(sp.hot_start_rel) + int(sp.k_hot_bf16.shape[1]) == abs_loc_lo
                    ):
                        take_pre = min(int(sp.k_hot_bf16.shape[1]), self.n_hot - n_loc_h)
                        k_hot_snap = mx.concatenate([sp.k_hot_bf16[:, -take_pre:], k_hot_snap], axis=1)
                        v_hot_snap = mx.concatenate([sp.v_hot_bf16[:, -take_pre:], v_hot_snap], axis=1)
                        hot_start_rel = abs_loc_lo - take_pre
                    else:
                        hot_start_rel = abs_loc_lo
                elif sp.k_hot_bf16 is not None and sp.v_hot_bf16 is not None and int(sp.k_hot_bf16.shape[1]) > 0:
                    k_hot_snap = _detach_copy(sp.k_hot_bf16)
                    v_hot_snap = _detach_copy(sp.v_hot_bf16)
                    hot_start_rel = int(sp.hot_start_rel)

        snap = QSASnapshot(
            k=k_snap,
            v=v_snap,
            index_keys=idx_snap,
            positions=pos_snap,
            pooled_keys=pool_snap,
            kv_mode=self.kv_mode,
            group_size=self.group_size,
            compress_ratio=self.compress_ratio,
            indexer_32b=idx32_snap,
            k_sink_bf16=k_sink_snap,
            v_sink_bf16=v_sink_snap,
            k_hot_bf16=k_hot_snap,
            v_hot_bf16=v_hot_snap,
            hot_start_rel=hot_start_rel,
        )
        if materialize:
            mx.eval(*snap.arrays())  # guard: allow-eval
        return snap

    def restore_slot(self, slot_id, snapshot: QSASnapshot, *, indexer=None) -> None:
        """Validate and restore a detached `QSASnapshot` into `slot_id` without touching peers."""
        s = _slot_ids((slot_id,), 1, self.b_slots)[0]
        if not isinstance(snapshot, QSASnapshot):
            raise TypeError("snapshot must be a QSASnapshot")
        if (
            snapshot.kv_mode != self.kv_mode
            or snapshot.group_size != self.group_size
            or snapshot.compress_ratio != self.compress_ratio
        ):
            raise ValueError("QSA snapshot format does not match target cache")
        n = int(snapshot.positions.shape[1])
        pad = self.left_padding[s]
        if pad + n > self.cap:
            raise ValueError("QSA snapshot exceeds slot capacity")
        complete = n // self.compress_ratio
        rem = n % self.compress_ratio
        k_tail = int(snapshot.index_keys.shape[1]) if snapshot.index_keys.ndim == 3 else -1
        compact_32b_snap = (
            snapshot.indexer_32b is not None
            and snapshot.indexer_32b.n_blocks == complete
            and snapshot.pooled_keys.shape == (1, 0, self.index_head_dim)
            and snapshot.pooled_keys.dtype == self.dtype
        )
        if (
            snapshot.index_keys.ndim != 3
            or snapshot.index_keys.shape[0] != 1
            or snapshot.index_keys.shape[2] != self.index_head_dim
            or k_tail < rem
            or k_tail > n
            or snapshot.index_keys.dtype != self.dtype
            or snapshot.positions.shape != (1, n, 3)
            or snapshot.positions.dtype != mx.int32
            or (
                not compact_32b_snap
                and (
                    snapshot.pooled_keys.shape != (1, complete, self.index_head_dim)
                    or snapshot.pooled_keys.dtype != self.dtype
                )
            )
        ):
            raise ValueError("QSA snapshot index/position/pool layout mismatch")
        if self.kv_mode != "bf16":
            if (
                not isinstance(snapshot.k, tuple)
                or not isinstance(snapshot.v, tuple)
                or len(snapshot.k) != 3
                or len(snapshot.v) != 3
            ):
                raise ValueError(f"{self.kv_mode} QSA snapshot must contain packed 3-tuples")
            for target_bank, src_bank in ((self.k_buf, snapshot.k), (self.v_buf, snapshot.v)):
                for target, part in zip(target_bank, src_bank):
                    if part.shape != (1, n, *target.shape[2:]) or part.dtype != target.dtype:
                        raise ValueError(f"{self.kv_mode} QSA snapshot tensor shape/dtype mismatch")
        else:
            if isinstance(snapshot.k, tuple) or isinstance(snapshot.v, tuple):
                raise ValueError("BF16 QSA cache cannot restore packed quantized snapshot")
            want_kv = (1, n, self.n_kv_heads, self.head_dim)
            if (
                snapshot.k.shape != want_kv
                or snapshot.v.shape != want_kv
                or snapshot.k.dtype != self.dtype
                or snapshot.v.dtype != self.dtype
            ):
                raise ValueError("BF16 QSA snapshot K/V shape/dtype mismatch")
        if indexer is not None:
            if self._indexer is not None and self._indexer is not indexer and any(
                o > p for i, (o, p) in enumerate(zip(self.offsets, self.left_padding)) if i != s
            ):
                raise ValueError("the same indexer must be used for a live cache")
            self._indexer = indexer
        if n > 0:
            sl = slice(pad, pad + n)
            if self.kv_mode != "bf16":
                for target, part in zip(self.k_buf, snapshot.k):
                    target[s, sl] = part[0]
                for target, part in zip(self.v_buf, snapshot.v):
                    target[s, sl] = part[0]
            else:
                self.k_buf[s, sl] = snapshot.k[0]
                self.v_buf[s, sl] = snapshot.v[0]
            if self._use_index_ring and self.index_tail_ring is not None:
                ring = self.index_tail_ring
                keep = min(k_tail, ring)
                if keep > 0:
                    dst_cols = mx.remainder(
                        mx.arange(pad + n - keep, pad + n, dtype=mx.int32), ring
                    )
                    self.index_keys[s, dst_cols] = snapshot.index_keys[0, k_tail - keep : k_tail]
                self._tail_floor[s] = pad + n - keep
            else:
                if k_tail > 0:
                    self.index_keys[s, pad + n - k_tail : pad + n] = snapshot.index_keys[0]
                self._tail_floor[s] = pad + n - k_tail
            self._positions[s, sl] = snapshot.positions[0]
            if complete > 0 and (self.pooled_keys.shape[1] > 0 or self._transient_bf16_prefill):
                if snapshot.pooled_keys.shape[1] == complete:
                    self._ensure_transient_pooled_bf16_allocated()
                    if self.pooled_keys.shape[1] > 0:
                        self.pooled_keys[s, :complete] = snapshot.pooled_keys[0]
                elif (
                    compact_32b_snap
                    and self._drop_pooled_bf16
                    and self._shared_prefix is None
                    and self._indexer_32b is not None
                    and snapshot.indexer_32b is not None
                    and snapshot.indexer_32b.mode == self.indexer_mode
                    and snapshot.indexer_32b.compress_ratio == self.compress_ratio
                    and (self.indexer_mode == "rb2_112_32b" or (s == 0 and pad == 0))
                    and (self.b_slots == 1 or int(snapshot.indexer_32b.seed) == self._indexer_32b.seed)
                ):
                    if (
                        self._transient_bf16_prefill_init
                        and not snapshot.indexer_32b.calibrated
                        and snapshot.indexer_32b.staged_k is not None
                        and int(snapshot.indexer_32b.staged_k.shape[0]) == complete
                    ):
                        self._transient_bf16_prefill = True
                        self._ensure_transient_pooled_bf16_allocated()
                        if self.pooled_keys.shape[1] > 0:
                            self.pooled_keys[s, :complete] = snapshot.indexer_32b.staged_k.astype(
                                self.dtype
                            )
                    else:
                        self._indexer_32b_slot_pos_ok[s] = True
                        self.release_prefill_pooled_bf16()
                else:
                    self.offsets[s] = pad + n
                    self.pooled_keys = mx.zeros((self.b_slots, 0, self.index_head_dim), dtype=self.dtype)
                    self._ensure_pooled_bf16(self._indexer)
        # Restore BF16 Sink8+Hot32 window state cleanly (or invalidate if legacy snapshot lacked window)
        self._sink_valid_len[s] = 0
        self._hot_valid_start[s] = pad + n
        self._hot_valid_end[s] = pad + n
        if self.has_bf16_window and n > 0:
            if (
                self.k_sink_bf16 is not None
                and self.v_sink_bf16 is not None
                and snapshot.k_sink_bf16 is not None
                and snapshot.v_sink_bf16 is not None
            ):
                n_sk = min(int(snapshot.k_sink_bf16.shape[1]), self._effective_local_n_sinks(), n)
                if n_sk > 0:
                    self.k_sink_bf16[s, :n_sk] = snapshot.k_sink_bf16[0, :n_sk].astype(self.dtype)
                    self.v_sink_bf16[s, :n_sk] = snapshot.v_sink_bf16[0, :n_sk].astype(self.dtype)
                    self._sink_valid_len[s] = n_sk
            if (
                self.k_hot_bf16 is not None
                and self.v_hot_bf16 is not None
                and self.n_hot > 0
                and snapshot.k_hot_bf16 is not None
                and snapshot.v_hot_bf16 is not None
            ):
                h_src = int(snapshot.k_hot_bf16.shape[1])
                keep = min(h_src, self.n_hot)
                if keep > 0:
                    src_off = h_src - keep
                    rel_lo = max(0, int(snapshot.hot_start_rel) + src_off)
                    rel_hi = min(n, rel_lo + keep)
                    eff_keep = rel_hi - rel_lo
                    if eff_keep > 0:
                        dst_lo = pad + rel_lo
                        dst_hi = pad + rel_hi
                        dst_cols = mx.remainder(mx.arange(dst_lo, dst_hi, dtype=mx.int32), self.n_hot)
                        self.k_hot_bf16[s, dst_cols] = snapshot.k_hot_bf16[0, src_off : src_off + eff_keep].astype(self.dtype)
                        self.v_hot_bf16[s, dst_cols] = snapshot.v_hot_bf16[0, src_off : src_off + eff_keep].astype(self.dtype)
                        self._hot_valid_start[s] = dst_lo
                        self._hot_valid_end[s] = dst_hi
        self.offsets[s] = pad + n
        self._hot_sealed_end[s] = pad + n
        if self._indexer_32b is not None and (self.indexer_mode == "rb2_112_32b" or s == 0):
            slot_pad_ok = True if self.indexer_mode == "rb2_112_32b" else (pad == 0)
            self._indexer_32b_slot_pos_ok[s] = slot_pad_ok
            if (
                snapshot.indexer_32b is not None
                and snapshot.indexer_32b.mode == self.indexer_mode
                and snapshot.indexer_32b.compress_ratio == self.compress_ratio
                and slot_pad_ok
                and (self.b_slots == 1 or int(snapshot.indexer_32b.seed) == self._indexer_32b.seed)
            ):
                self._indexer_32b.restore_slot(s, snapshot.indexer_32b)
            else:
                self._indexer_32b.reset_slots((s,))
                if complete > 0 and slot_pad_ok:
                    pool_src = (
                        snapshot.pooled_keys[0]
                        if snapshot.pooled_keys.shape[1] == complete
                        else self._ensure_pooled_bf16(self._indexer)[s, :complete]
                    )
                    self._indexer_32b.append_slots_blocks(((s, pool_src),))

    def extract_b1_cache(self, slot_id, capacity, *, indexer=None) -> "QSAKVCache":
        """Copy one slot's valid QSA history (+ shared prefix if attached) into an unpadded `B=1` `QSAKVCache`."""
        s = _slot_ids((slot_id,), 1, self.b_slots)[0]
        pad = self.left_padding[s]
        cur_end = self.offsets[s]
        n = max(cur_end - pad, 0)
        tot_n = self.shared_prefix_len + n
        eff_cap = max(int(capacity), tot_n, 1)
        preserve_32b = self.b_slots == 1 or self.indexer_mode == "rb2_112_32b"
        out = QSAKVCache(
            eff_cap,
            self.n_kv_heads,
            self.head_dim,
            self.index_head_dim,
            compress_ratio=self.compress_ratio,
            dtype=self.dtype,
            kv_mode=self.kv_mode,
            group_size=self.group_size,
            indexer_mode=self.indexer_mode if preserve_32b else "bf16",
            indexer_jensen_beta=self.indexer_jensen_beta if preserve_32b else None,
            bf16_window=self.has_bf16_window,
            n_sinks=self.n_sinks,
            n_hot=self.n_hot,
            layer_idx=self.layer_idx,
            indexer_seed=self.indexer_seed if preserve_32b else None,
            transient_bf16_prefill=bool(self._transient_bf16_prefill) if preserve_32b else False,
        )
        eff_indexer = self._indexer if indexer is None else indexer
        if tot_n > 0:
            snap = self.snapshot_slot(s, stop=cur_end, materialize=False)
            out.restore_slot(0, snap, indexer=eff_indexer)
        else:
            out._indexer = eff_indexer
        return out

    def append_b1(self, keys, values, index_keys, indexer):
        """Single unpadded slot (`bf16`, `q8`, or `q4_quarot`) with sequential (or M-RoPE shifted) positions."""
        pos = self.offsets[0]
        if pos >= self.cap:
            raise ValueError("QSA KV capacity exceeded")
        if self._indexer is not indexer and pos:
            raise ValueError("the same indexer must be used for a live cache")
        self._indexer = indexer
        rot_pos = pos + self.shared_prefix_len + int(self.rope_offset_delta)
        if self.use_quarot:
            k_in, v_in = self._rotate_kv_pair(keys, values)
            already_rot = True
        else:
            k_in, v_in = keys, values
            already_rot = False
        defer_quant = (
            self.has_bf16_window
            and self.kv_mode != "bf16"
            and self.n_hot > 0
            and pos >= self.left_padding[0] + self._effective_local_n_sinks()
        )
        if defer_quant:
            if pos - self._hot_sealed_end[0] >= self.n_hot:
                self._flush_hot_to_quant(0)
            self._write_bf16_window((0,), (pos,), (1,), k_in, v_in, already_rotated=already_rot)
        else:
            self._write_kv(self.k_buf, (0, slice(pos, pos + 1)), k_in[0], already_rotated=already_rot)
            self._write_kv(self.v_buf, (0, slice(pos, pos + 1)), v_in[0], already_rotated=already_rot)
            if self.has_bf16_window:
                self._write_bf16_window((0,), (pos,), (1,), k_in, v_in, already_rotated=already_rot)
            self._hot_sealed_end[0] = pos + 1
        if self._use_index_ring and self.index_tail_ring is not None:
            ring = self.index_tail_ring
            rpos = pos % ring
            self.index_keys[0, rpos : rpos + 1] = index_keys[0].astype(self.dtype)
        else:
            self.index_keys[0, pos : pos + 1] = index_keys[0].astype(self.dtype)
        self._positions[0, pos : pos + 1] = rot_pos
        end = pos + 1
        ratio = self.compress_ratio
        if end % ratio == 0:
            start = end - ratio
            blk_idx = start // ratio
            if self._use_index_ring and self.index_tail_ring is not None:
                # Since ring % ratio == 0 and start % ratio == 0, [rstart : rstart + ratio] never wraps!
                rstart = start % self.index_tail_ring
                raw = self.index_keys[:, rstart : rstart + ratio]
            else:
                raw = self.index_keys[:, start:end]
            if self.rope_offset_delta == 0 and self.shared_prefix_len == 0:
                pos_blk = mx.array([[start]], dtype=mx.int32)
            else:
                pos_blk = self._positions[0:1, start].transpose(1, 0)[..., None]
                if self.indexer_mode == "composed_jensen_32b":
                    self._indexer_32b_pos_ok = False
            pooled_blk = indexer.pool(raw, pos_blk)
            self._ensure_transient_pooled_bf16_allocated()
            if self.pooled_keys.shape[1] > 0:
                self.pooled_keys[:, blk_idx : blk_idx + 1] = pooled_blk
            if self._indexer_32b is not None:
                if blk_idx < self._indexer_32b.n_blocks:
                    self._indexer_32b.rewind_to(blk_idx)
                if blk_idx == self._indexer_32b.n_blocks:
                    self._indexer_32b.append_blocks(pooled_blk[0])
                else:
                    self._indexer_32b_pos_ok = False
        if self._use_index_ring and self.index_tail_ring is not None:
            self._tail_floor[0] = max(
                self._tail_floor[0], self.left_padding[0], end - self.index_tail_ring
            )
        self.offsets[0] = end

    def trim(self, n, *, slot_ids=None):
        """Roll back up to n physical columns per chosen slot, without copying banks."""
        if not isinstance(n, int) or n < 0:
            raise ValueError("trim needs a nonnegative integer")
        slots = tuple(range(self.b_slots)) if slot_ids is None else tuple(slot_ids)
        _slot_ids(slots, len(slots), self.b_slots)
        if self._use_index_ring:
            for s in slots:
                new_off = self.offsets[s] - min(n, self.offsets[s])
                p = self.left_padding[s]
                rem = max(new_off - p, 0) % self.compress_ratio
                if rem != 0 and (new_off - rem) < self._tail_floor[s]:
                    raise ValueError(
                        f"trim({n}) on slot {s} rolls below retained index_tail_ring floor "
                        f"{self._tail_floor[s]} (target={new_off})"
                    )
        taken = []
        for s in slots:
            k = min(n, self.offsets[s])
            self.offsets[s] -= k
            new_off = self.offsets[s]
            p = self.left_padding[s]
            if new_off <= p:
                self._tail_floor[s] = p
            self._sink_valid_len[s] = min(self._sink_valid_len[s], max(new_off - p, 0))
            self._hot_valid_end[s] = min(self._hot_valid_end[s], new_off)
            self._hot_sealed_end[s] = min(self._hot_sealed_end[s], new_off)
            if self._hot_valid_end[s] <= self._hot_valid_start[s]:
                clamped = max(new_off, p)
                self._hot_valid_start[s] = clamped
                self._hot_valid_end[s] = clamped
            taken.append(k)
        if self._indexer_32b is not None:
            for s in slots:
                comp_s = max(self.offsets[s] - self.left_padding[s], 0) // self.compress_ratio
                if comp_s < self._indexer_32b.slot_n_blocks[s]:
                    self._indexer_32b.rewind_slot(s, comp_s)
        return tuple(taken)

    def _select_rows(self, bank, slots, end):
        if slots == tuple(range(self.b_slots)):
            return bank[:, :end]
        if len(slots) == 1:
            return bank[slots[0] : slots[0] + 1, :end]
        return bank[mx.array(slots, dtype=mx.int32), :end]

    def _select_rows_slice(self, bank, slots, start: int, end: int):
        if slots == tuple(range(self.b_slots)):
            return bank[:, start:end]
        if len(slots) == 1:
            return bank[slots[0] : slots[0] + 1, start:end]
        return bank[mx.array(slots, dtype=mx.int32), start:end]

    def _select_hot_bf16(
        self,
        bank: mx.array,
        slots: Sequence[int],
        h_lo: int,
        h_hi: int,
        *,
        chronological: bool,
    ) -> mx.array:
        """Select `[len(slots), H_kv, h_hi - h_lo, D]` from ring buffer `bank` (`0`-copy when full & unordered)."""
        n_ht = h_hi - h_lo
        if not chronological and n_ht == self.n_hot:
            sel = self._select_rows(bank, slots, self.n_hot)
        else:
            r_lo = h_lo % self.n_hot
            r_hi = h_hi % self.n_hot
            if r_lo < r_hi:
                sel = self._select_rows_slice(bank, slots, r_lo, r_hi)
            else:
                cols = mx.remainder(mx.arange(h_lo, h_hi, dtype=mx.int32), self.n_hot)
                if len(slots) == 1:
                    sel = bank[slots[0] : slots[0] + 1, cols]
                elif slots == tuple(range(self.b_slots)):
                    sel = bank[:, cols]
                else:
                    sel = bank[mx.array(slots, dtype=mx.int32)[:, None], cols[None, :]]
        return sel.transpose(0, 2, 1, 3)


class QSAKVCache(BatchQSAKVCache):
    """One-slot QSA cache with scalar offset and rollback count."""

    def __init__(
        self,
        cap=4096,
        n_kv_heads=2,
        head_dim=256,
        index_head_dim=128,
        *,
        left_padding=0,
        **kwargs,
    ):
        super().__init__(
            1,
            cap,
            n_kv_heads,
            head_dim,
            index_head_dim,
            left_padding=[left_padding],
            **kwargs,
        )

    @property
    def offset(self):
        return self.offsets[0]

    def trim(self, n, *, slot_ids=None):
        return super().trim(n, slot_ids=slot_ids)[0]


@dataclass(frozen=True)
class QSASelection:
    blocks: mx.array
    complete: mx.array
    ends: mx.array
    padding: mx.array
    ratio: int
    key_len: int

    def indices(self):
        """Gather indices and a strict boolean mask for winners plus causal tail."""
        starts = self.padding[:, None] + self.complete * self.ratio
        blocks = mx.sort(self.blocks, axis=-1)
        block_tokens = (
            self.padding[:, None, None, None]
            + blocks[..., None] * self.ratio
            + _steps(self.ratio)
        )
        selected = block_tokens.reshape(*blocks.shape[:2], -1)
        valid_selected = mx.broadcast_to(
            (blocks >= 0)[..., None], block_tokens.shape
        ).reshape(selected.shape)
        tail = starts[..., None] + _steps(self.ratio - 1)
        indices = mx.concatenate([selected, tail], axis=-1)
        valid = mx.concatenate([valid_selected, tail < self.ends[..., None]], axis=-1)
        return mx.where(valid, indices, 0), valid

    def build_mask(self):
        if (
            mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and self.key_len <= 8192
            and self.ratio <= 256
        ):
            return b1.qsa_build_mask(
                self.blocks,
                self.complete,
                self.ends,
                self.padding,
                self.key_len,
                self.ratio,
            )
        indices, valid = self.indices()
        safe = mx.where(valid, indices, self.key_len)
        dense = mx.zeros((*indices.shape[:2], self.key_len + 1), dtype=mx.bool_)
        return mx.put_along_axis(dense, safe, valid, axis=-1)[..., : self.key_len][
            :, None
        ]


class Qwen4QSAIndexer(nn.Module):
    def __init__(
        self,
        hidden_size=2048,
        *,
        n_heads=4,
        head_dim=128,
        compress_ratio=4,
        block_topk=512,
        eps=1e-6,
        partial_rotary_factor=0.25,
        rope_theta=_THETA,
        mrope_section=_SECTION,
        rotary_dims=None,
        rotary_emb=None,
    ):
        super().__init__()
        if min(n_heads, head_dim, compress_ratio, block_topk) < 1:
            raise ValueError("invalid QSA index layout")
        self.n_heads, self.head_dim = n_heads, head_dim
        self.compress_ratio, self.block_topk = compress_ratio, block_topk
        self.token_budget = compress_ratio * block_topk
        object.__setattr__(self, "sparse_select_calls", 0)
        self.index_qk_proj = nn.Linear(
            hidden_size, (n_heads + 1) * head_dim, bias=False
        )
        self.q_layernorm = Qwen4RMSNorm(head_dim, eps=eps)
        self.k_layernorm = Qwen4RMSNorm(head_dim, eps=eps)
        if rotary_emb is not None and rotary_dims is None:
            if rotary_emb.dims > head_dim:
                raise ValueError("shared rotary width exceeds indexer head width")
            self.rotary_emb = rotary_emb
        else:
            dims = (
                int(head_dim * partial_rotary_factor)
                if rotary_dims is None
                else rotary_dims
            )
            self.rotary_emb = Qwen4RotaryEmbedding(
                dims, theta=rope_theta, section=mrope_section
            )

    def unpack(self, qk):
        qk = qk.reshape(*qk.shape[:-1], self.n_heads + 1, self.head_dim)
        return qk[..., : self.n_heads, :], qk[..., -1, :]

    def rotate_pooled(self, mean, position_ids):
        return self.rotary_emb(self.k_layernorm(mean)[:, None], position_ids)[:, 0]

    def pool(self, raw_keys, position_ids):
        ratio = self.compress_ratio
        b, length, d = raw_keys.shape
        complete = length // ratio
        mean = mx.mean(
            raw_keys[:, : complete * ratio]
            .astype(mx.float32)
            .reshape(b, complete, ratio, d),
            axis=2,
        ).astype(raw_keys.dtype)
        return self.rotate_pooled(mean, position_ids[..., : complete * ratio : ratio])

    def select(self, queries, pooled, position_ids, ends, padding, key_len):
        object.__setattr__(self, "sparse_select_calls", int(self.sparse_select_calls) + 1)
        query = self.rotary_emb(
            self.q_layernorm(queries).transpose(0, 2, 1, 3), position_ids
        )
        complete = mx.maximum(ends - padding[:, None], 0) // self.compress_ratio
        if should_use_qsa_indexer_score_metal(query, pooled):
            scores = fused_qsa_indexer_score_and_mask_metal(query, pooled, complete)
        else:
            scores = (
                query.astype(mx.float32)  # guard: allow-fp32
                @ pooled.astype(mx.float32).transpose(0, 2, 1)[:, None]  # guard: allow-fp32
            )
            scores = mx.sum(mx.maximum(scores, 0), axis=1) / math.sqrt(self.head_dim)
            scores = mx.where(
                _steps(pooled.shape[1]) < complete[..., None], scores, -mx.inf
            )
        n_rows = int(scores.shape[0]) * int(scores.shape[1])
        n_cols = int(scores.shape[2])
        if should_use_hist11_topk_metal(n_rows, n_cols, self.block_topk):
            blocks = hist11_fp16bin_topk_f32_metal(
                scores, complete, k=self.block_topk
            )
        else:
            if n_cols < self.block_topk:
                scores = mx.pad(
                    scores,
                    [(0, 0), (0, 0), (0, self.block_topk - n_cols)],
                    constant_values=-mx.inf,
                )
            blocks = mx.argpartition(scores, kth=-self.block_topk, axis=-1)[
                ..., -self.block_topk :
            ]
            blocks = mx.where(blocks < complete[..., None], blocks.astype(mx.int32), -1)
        return QSASelection(
            blocks, complete, ends, padding, self.compress_ratio, key_len
        )

    def can_use_32b(
        self,
        indexer_32b: QSAIndexer32BCache | None,
        complete_needed: int | Sequence[int],
        *,
        pos_ok: bool | Sequence[bool] = True,
        slot_ids: Sequence[int] | None = None,
    ) -> bool:
        if (
            indexer_32b is None
            or self.n_heads != 4
            or self.head_dim != 128
            or not _has_32b_metal_backend()
        ):
            return False
        if slot_ids is None:
            need_0 = int(complete_needed[0]) if isinstance(complete_needed, Sequence) else int(complete_needed)
            ok_0 = bool(pos_ok[0]) if isinstance(pos_ok, Sequence) else bool(pos_ok)
            return (
                (indexer_32b.slot_calibrated[0] or indexer_32b.slot_n_blocks[0] > 0)
                and indexer_32b.slot_n_blocks[0] >= need_0
                and (
                    indexer_32b.mode == "rb2_112_32b"
                    or (self.rotary_emb.dims == 64 and ok_0)
                )
            )
        slots = tuple(slot_ids)
        if not slots:
            return False
        if (len(slots) > 1 or indexer_32b.b_slots > 1) and indexer_32b.mode != "rb2_112_32b":
            return False
        for idx_i, s in enumerate(slots):
            if not 0 <= s < indexer_32b.b_slots:
                return False
            need_i = (
                int(complete_needed[idx_i])
                if isinstance(complete_needed, Sequence)
                else int(complete_needed)
            )
            ok_i = bool(pos_ok[idx_i]) if isinstance(pos_ok, Sequence) else bool(pos_ok)
            if not (indexer_32b.slot_calibrated[s] or indexer_32b.slot_n_blocks[s] > 0):
                return False
            if indexer_32b.slot_n_blocks[s] < need_i:
                return False
            if indexer_32b.mode == "rb2_112_32b":
                if not ok_i:
                    return False
            elif not (self.rotary_emb.dims == 64 and ok_i):
                return False
        return True

    def select_32b(
        self,
        queries,
        indexer_32b: QSAIndexer32BCache,
        position_ids,
        ends,
        padding,
        key_len,
        *,
        slot_ids: Sequence[int] | None = None,
        max_complete: int | None = None,
    ):
        """Single-launch `32 B/block` (`8x`) Metal QSA block selection (`fs-f7zm`, `fs-8uny`)."""
        object.__setattr__(
            self, "sparse_select_calls", int(self.sparse_select_calls) + 1
        )
        query = self.rotary_emb(
            self.q_layernorm(queries).transpose(0, 2, 1, 3), position_ids
        )
        complete = mx.maximum(ends - padding[:, None], 0) // self.compress_ratio
        iq_4d = mx.contiguous(query.transpose(0, 2, 1, 3))
        if slot_ids is None and indexer_32b.b_slots == 1:
            scores = indexer_32b.score_blocks(iq_4d, complete[0])
        else:
            scores = indexer_32b.score_slots(
                iq_4d,
                complete,
                slot_ids=slot_ids,
                out_len=max_complete,
            )
        n_rows = int(scores.shape[0]) * int(scores.shape[1])
        n_cols = int(scores.shape[2])
        if should_use_hist11_topk_metal(n_rows, n_cols, self.block_topk):
            blocks = hist11_fp16bin_topk_f32_metal(
                scores, complete, k=self.block_topk
            )
        else:
            if n_cols < self.block_topk:
                scores = mx.pad(
                    scores,
                    [(0, 0), (0, 0), (0, self.block_topk - n_cols)],
                    constant_values=-mx.inf,
                )
            blocks = mx.argpartition(scores, kth=-self.block_topk, axis=-1)[
                ..., -self.block_topk :
            ]
            blocks = mx.where(blocks < complete[..., None], blocks.astype(mx.int32), -1)
        return QSASelection(
            blocks, complete, ends, padding, self.compress_ratio, key_len
        )

    def __call__(self, x, position_ids=None):
        """Select causal blocks of an uncached sequence, or None below budget."""
        b, t, _ = x.shape
        if t // self.compress_ratio <= self.block_topk:
            return None
        positions = (
            mx.broadcast_to(_steps(t)[None], (b, t))
            if position_ids is None
            else _position_ids(position_ids, b, t)
        )
        queries, keys = self.unpack(self.index_qk_proj(x))
        return self.select(
            queries,
            self.pool(keys, positions),
            positions,
            mx.broadcast_to(_steps(t)[None] + 1, (b, t)),
            mx.zeros((b,), dtype=mx.int32),
            t,
        )


def _map_bank(bank, fn):
    return tuple(fn(part) for part in bank) if isinstance(bank, tuple) else fn(bank)


def _boolean_and_external(valid, mask):
    if mask is None:
        return valid
    if mask.dtype == mx.bool_:
        return valid & mask
    return mx.where(valid, mask, -mx.inf)


class Qwen4SparseAttention(nn.Module):
    def __init__(
        self,
        hidden_size=2048,
        *,
        n_heads=16,
        n_kv_heads=2,
        head_dim=256,
        index_heads=4,
        index_head_dim=128,
        compress_ratio=4,
        block_topk=512,
        eps=1e-6,
        attention_bias=False,
        partial_rotary_factor=0.25,
        rope_theta=_THETA,
        mrope_section=_SECTION,
        index_rotary_dims=None,
        gather_chunk_size=16,
        reference_bf16=False,
    ):
        super().__init__()
        if (
            min(n_heads, n_kv_heads, head_dim, gather_chunk_size) < 1
            or n_heads % n_kv_heads
        ):
            raise ValueError("invalid grouped-query attention layout")
        self.n_heads, self.n_kv_heads, self.head_dim = n_heads, n_kv_heads, head_dim
        self.scale = head_dim**-0.5
        self.gather_chunk_size = gather_chunk_size
        self.reference_bf16 = reference_bf16
        self.q_proj = nn.Linear(
            hidden_size, n_heads * head_dim * 2, bias=attention_bias
        )
        self.k_proj = nn.Linear(hidden_size, n_kv_heads * head_dim, bias=attention_bias)
        self.v_proj = nn.Linear(hidden_size, n_kv_heads * head_dim, bias=attention_bias)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden_size, bias=attention_bias)
        self.q_norm = Qwen4RMSNorm(head_dim, eps=eps)
        self.k_norm = Qwen4RMSNorm(head_dim, eps=eps)
        self.rotary_emb = Qwen4RotaryEmbedding(
            int(head_dim * partial_rotary_factor),
            theta=rope_theta,
            section=mrope_section,
        )
        shared_rotary = (
            self.rotary_emb
            if index_rotary_dims is None and self.rotary_emb.dims <= index_head_dim
            else None
        )
        self.indexer = Qwen4QSAIndexer(
            hidden_size,
            n_heads=index_heads,
            head_dim=index_head_dim,
            eps=eps,
            compress_ratio=compress_ratio,
            block_topk=block_topk,
            rope_theta=rope_theta,
            partial_rotary_factor=partial_rotary_factor,
            mrope_section=mrope_section,
            rotary_dims=index_rotary_dims,
            rotary_emb=shared_rotary,
        )
        self._force_fused = head_dim == 256 and detect_apple10_d256_force_fused()
        self._packed = None

    def _projections(self):
        return [
            ("q", self.q_proj),
            ("k", self.k_proj),
            ("v", self.v_proj),
            ("index", self.indexer.index_qk_proj),
        ]

    def pack(self, *, release_sources=False):
        _pack_into(
            self,
            self._projections(),
            release_sources=release_sources,
            sources=[(self, name) for name in ("q_proj", "k_proj", "v_proj")]
            + [(self.indexer, "index_qk_proj")],
        )
        return self

    fuse = pack

    def _sdpa(self, q, k, v, mask, cache=None, *, return_lse: bool = False, q_already_rotated: bool = False):
        if isinstance(k, tuple):
            kv_bits = getattr(cache, "kv_bits", 8)
            use_quarot = bool(getattr(cache, "use_quarot", False))
            q_in = (
                get_hadamard_bank(self.head_dim).transform(q, inverse=False)
                if (use_quarot and not q_already_rotated)
                else q
            )
            res = fused_quantized_sdpa(
                q_in,
                k,
                v,
                scale=self.scale,
                mask=mask,
                k_group_size=cache.group_size,
                v_group_size=cache.group_size,
                k_bits=kv_bits,
                v_bits=kv_bits,
                return_lse=return_lse,
            )
            if return_lse:
                return res
            out = res
            if use_quarot and not q_already_rotated:
                out = get_hadamard_bank(self.head_dim).transform(out, inverse=True)
            return out
        if return_lse:
            return _bf16_sdpa_with_lse(q, k, v, scale=self.scale, mask=mask)
        if (
            self._force_fused
            and mx.default_device() == mx.gpu
            and int(q.shape[2]) * (int(q.shape[1]) // int(k.shape[1])) <= 32
        ):
            return mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask=mask, force_fused=True
            )
        return mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.scale, mask=mask
        )

    def _attend_shared_prefix_dense(
        self,
        q_in: mx.array,
        cache: BatchQSAKVCache,
        mask_pre: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Zero-copy `B_kv == 1` dense attention over `cache._shared_prefix`, returning `(out, lse_log2)` in `q_in`'s basis."""
        sp = cache._shared_prefix
        assert sp is not None
        l_sys = int(sp.positions.shape[1])
        if l_sys <= 0:
            b_sz, h_q, t_q, _ = map(int, q_in.shape)
            return (
                mx.zeros_like(q_in),
                mx.full((b_sz, h_q, t_q, 1), -1e38, dtype=mx.float32),  # guard: allow-fp32
            )
        if not isinstance(sp.k, tuple):
            return _bf16_sdpa_with_lse(
                q_in,
                sp.k.transpose(0, 2, 1, 3),
                sp.v.transpose(0, 2, 1, 3),
                scale=self.scale,
                mask=mask_pre,
            )
        n_sk = int(sp.k_sink_bf16.shape[1]) if (sp.k_sink_bf16 is not None and sp.v_sink_bf16 is not None) else 0
        n_ht = int(sp.k_hot_bf16.shape[1]) if (sp.k_hot_bf16 is not None and sp.v_hot_bf16 is not None) else 0
        h_lo = max(n_sk, int(sp.hot_start_rel)) if n_ht > 0 else l_sys
        h_hi = (int(sp.hot_start_rel) + n_ht) if n_ht > 0 else l_sys
        eff_ht = max(0, h_hi - h_lo)
        if h_hi != l_sys:
            eff_ht = 0
            h_lo = l_sys
        n_mid = max(0, h_lo - n_sk)

        if n_mid == 0 and (n_sk > 0 or eff_ht > 0):
            k_parts = []
            v_parts = []
            if n_sk > 0:
                assert sp.k_sink_bf16 is not None and sp.v_sink_bf16 is not None
                k_parts.append(sp.k_sink_bf16[:, :n_sk])
                v_parts.append(sp.v_sink_bf16[:, :n_sk])
            if eff_ht > 0:
                assert sp.k_hot_bf16 is not None and sp.v_hot_bf16 is not None
                h_trim = n_ht - eff_ht
                k_parts.append(sp.k_hot_bf16[:, h_trim:])
                v_parts.append(sp.v_hot_bf16[:, h_trim:])
            k_bf = (k_parts[0] if len(k_parts) == 1 else mx.concatenate(k_parts, axis=1)).transpose(0, 2, 1, 3)
            v_bf = (v_parts[0] if len(v_parts) == 1 else mx.concatenate(v_parts, axis=1)).transpose(0, 2, 1, 3)
            return _bf16_sdpa_with_lse(q_in, k_bf, v_bf, scale=self.scale, mask=mask_pre)

        k_mid = _map_bank(sp.k, lambda bank: bank[:, n_sk:h_lo].transpose(0, 2, 1, 3))
        v_mid = _map_bank(sp.v, lambda bank: bank[:, n_sk:h_lo].transpose(0, 2, 1, 3))
        k_sk = sp.k_sink_bf16[:, :n_sk].transpose(0, 2, 1, 3) if n_sk > 0 else None  # type: ignore[index]
        v_sk = sp.v_sink_bf16[:, :n_sk].transpose(0, 2, 1, 3) if n_sk > 0 else None  # type: ignore[index]
        if eff_ht > 0:
            assert sp.k_hot_bf16 is not None and sp.v_hot_bf16 is not None
            h_trim = n_ht - eff_ht
            k_ht = sp.k_hot_bf16[:, h_trim:].transpose(0, 2, 1, 3)
            v_ht = sp.v_hot_bf16[:, h_trim:].transpose(0, 2, 1, 3)
        else:
            k_ht, v_ht = None, None
        res = fused_quantized_sdpa(
            q_in,
            k_mid,
            v_mid,
            scale=self.scale,
            mask=mask_pre,
            k_group_size=cache.group_size,
            v_group_size=cache.group_size,
            k_bits=cache.kv_bits,
            v_bits=cache.kv_bits,
            k_sink_bf16=k_sk,
            v_sink_bf16=v_sk,
            k_hot_bf16=k_ht,
            v_hot_bf16=v_ht,
            return_lse=True,
        )
        assert isinstance(res, tuple)
        return res

    def _dense_quant_sdpa(
        self,
        q: mx.array,
        cache: BatchQSAKVCache,
        slots: Sequence[int],
        key_len: int,
        causal_mask: str | mx.array | None,
        *,
        starts: Sequence[int],
        paddings: Sequence[int],
        is_ragged: bool,
        return_lse: bool = False,
        q_already_rotated: bool = False,
    ) -> mx.array | tuple[mx.array, mx.array]:
        """Zero-full-dequant dense quantized SDPA with active rotated Sink8+Hot32 BF16 window (`fs-8pru`)."""
        b_sz, h_q, t_q, d = map(int, q.shape)
        use_quarot = bool(cache.use_quarot)
        q_in = (
            get_hadamard_bank(self.head_dim).transform(q, inverse=False)
            if (use_quarot and not q_already_rotated)
            else q
        )
        if key_len <= 0:
            z_out = mx.zeros_like(q_in)
            if return_lse:
                return z_out, mx.full((b_sz, h_q, t_q, 1), -1e38, dtype=mx.float32)  # guard: allow-fp32
            return z_out

        sink_lens, hot_starts, hot_ends, any_win = cache._slot_bf16_window_bounds(slots, end=key_len)
        if not any_win:
            k_dense = _map_bank(cache.k_buf, lambda bank: cache._select_rows(bank, slots, key_len).transpose(0, 2, 1, 3))
            v_dense = _map_bank(cache.v_buf, lambda bank: cache._select_rows(bank, slots, key_len).transpose(0, 2, 1, 3))
            res = fused_quantized_sdpa(
                q_in,
                k_dense,
                v_dense,
                scale=self.scale,
                mask=causal_mask,
                k_group_size=cache.group_size,
                v_group_size=cache.group_size,
                k_bits=cache.kv_bits,
                v_bits=cache.kv_bits,
                return_lse=return_lse,
            )
            if return_lse:
                return res
            assert isinstance(res, mx.array)
            return (
                get_hadamard_bank(self.head_dim).transform(res, inverse=True)
                if (use_quarot and not q_already_rotated)
                else res
            )

        uniform_fast = (
            not isinstance(causal_mask, mx.array)
            and not any(paddings)
            and not is_ragged
            and min(starts) == max(starts)
            and len(set(sink_lens)) == 1
            and len(set(hot_starts)) == 1
            and len(set(hot_ends)) == 1
            and (hot_ends[0] == key_len or hot_ends[0] == hot_starts[0])
        )
        if uniform_fast:
            n_sk = sink_lens[0]
            h_lo = hot_starts[0] if hot_ends[0] == key_len else key_len
            h_hi = key_len
            n_ht = h_hi - h_lo
            n_mid = h_lo - n_sk

            k_sk = (
                cache._select_rows(cache.k_sink_bf16, slots, n_sk).transpose(0, 2, 1, 3)
                if (n_sk > 0 and cache.k_sink_bf16 is not None)
                else None
            )
            v_sk = (
                cache._select_rows(cache.v_sink_bf16, slots, n_sk).transpose(0, 2, 1, 3)
                if (n_sk > 0 and cache.v_sink_bf16 is not None)
                else None
            )
            k_ht = (
                cache._select_hot_bf16(cache.k_hot_bf16, slots, h_lo, h_hi, chronological=(t_q > 1))
                if (n_ht > 0 and cache.k_hot_bf16 is not None)
                else None
            )
            v_ht = (
                cache._select_hot_bf16(cache.v_hot_bf16, slots, h_lo, h_hi, chronological=(t_q > 1))
                if (n_ht > 0 and cache.v_hot_bf16 is not None)
                else None
            )
            if n_mid == 0:
                k_parts = [p for p in (k_sk, k_ht) if p is not None]
                v_parts = [p for p in (v_sk, v_ht) if p is not None]
                k_bf = k_parts[0] if len(k_parts) == 1 else mx.concatenate(k_parts, axis=2)
                v_bf = v_parts[0] if len(v_parts) == 1 else mx.concatenate(v_parts, axis=2)
                if return_lse:
                    return _bf16_sdpa_with_lse(q_in, k_bf, v_bf, scale=self.scale, mask=causal_mask)
                out_bf = self._sdpa(q_in, k_bf, v_bf, causal_mask, None)
                return (
                    get_hadamard_bank(self.head_dim).transform(out_bf, inverse=True)
                    if (use_quarot and not q_already_rotated)
                    else out_bf
                )

            k_mid = _map_bank(
                cache.k_buf,
                lambda bank: cache._select_rows_slice(bank, slots, n_sk, h_lo).transpose(0, 2, 1, 3),
            )
            v_mid = _map_bank(
                cache.v_buf,
                lambda bank: cache._select_rows_slice(bank, slots, n_sk, h_lo).transpose(0, 2, 1, 3),
            )
            res = fused_quantized_sdpa(
                q_in,
                k_mid,
                v_mid,
                scale=self.scale,
                mask=causal_mask,
                k_group_size=cache.group_size,
                v_group_size=cache.group_size,
                k_bits=cache.kv_bits,
                v_bits=cache.kv_bits,
                k_sink_bf16=k_sk,
                v_sink_bf16=v_sk,
                k_hot_bf16=k_ht,
                v_hot_bf16=v_ht,
                return_lse=return_lse,
            )
            if return_lse:
                return res
            assert isinstance(res, mx.array)
            return (
                get_hadamard_bank(self.head_dim).transform(res, inverse=True)
                if (use_quarot and not q_already_rotated)
                else res
            )

        # General dense quantized path (padded, ragged, uneven, or explicit mask):
        # 2-pass exact LSE merge between non-window packed Q4 bank and <=40-token BF16 Sink+Hot window (0 full dequant!).
        keys_ax = _steps(key_len)[None, :]  # [1, key_len]
        pad_arr = mx.array(paddings, dtype=mx.int32)[:, None]
        sk_end_arr = pad_arr + mx.array(sink_lens, dtype=mx.int32)[:, None]
        ht_lo_arr = mx.array(hot_starts, dtype=mx.int32)[:, None]
        ht_hi_arr = mx.array(hot_ends, dtype=mx.int32)[:, None]
        in_bf16 = ((keys_ax >= pad_arr) & (keys_ax < sk_end_arr)) | ((keys_ax >= ht_lo_arr) & (keys_ax < ht_hi_arr))

        if isinstance(causal_mask, mx.array):
            if causal_mask.dtype == mx.bool_:
                q4_mask: str | mx.array | None = causal_mask & (~in_bf16[:, None, None, :])
            else:
                q4_mask = mx.where(~in_bf16[:, None, None, :], causal_mask, -mx.inf)
        elif causal_mask == "causal" and t_q > 1:
            q_idx = mx.arange(key_len - t_q, key_len, dtype=mx.int32)[:, None]
            cb = _steps(key_len)[None, :] <= q_idx
            q4_mask = cb[None, None, :, :] & (~in_bf16[:, None, None, :])
        else:
            q4_mask = ~in_bf16[:, None, None, :]

        k_q4 = _map_bank(cache.k_buf, lambda bank: cache._select_rows(bank, slots, key_len).transpose(0, 2, 1, 3))
        v_q4 = _map_bank(cache.v_buf, lambda bank: cache._select_rows(bank, slots, key_len).transpose(0, 2, 1, 3))
        o_q, lse_q = fused_quantized_sdpa(
            q_in,
            k_q4,
            v_q4,
            scale=self.scale,
            mask=q4_mask,
            k_group_size=cache.group_size,
            v_group_size=cache.group_size,
            k_bits=cache.kv_bits,
            v_bits=cache.kv_bits,
            return_lse=True,
        )

        # Build compact per-row BF16 window bank (<= n_sinks + n_hot <= 40 tokens/row)
        win_counts = [sk + (he - hs) for sk, hs, he in zip(sink_lens, hot_starts, hot_ends)]
        max_win = max(win_counts)
        pos_rows: list[list[int]] = []
        val_rows: list[list[bool]] = []
        k_win_rows: list[mx.array] = []
        v_win_rows: list[mx.array] = []
        for s, p_s, n_sk, h_lo, h_hi in zip(slots, paddings, sink_lens, hot_starts, hot_ends):
            p_list: list[int] = []
            k_r_parts: list[mx.array] = []
            v_r_parts: list[mx.array] = []
            if n_sk > 0 and cache.k_sink_bf16 is not None and cache.v_sink_bf16 is not None:
                p_list.extend(range(p_s, p_s + n_sk))
                k_r_parts.append(cache.k_sink_bf16[s, :n_sk])
                v_r_parts.append(cache.v_sink_bf16[s, :n_sk])
            if h_hi > h_lo and cache.k_hot_bf16 is not None and cache.v_hot_bf16 is not None:
                p_list.extend(range(h_lo, h_hi))
                h_cols = mx.remainder(mx.arange(h_lo, h_hi, dtype=mx.int32), cache.n_hot)
                k_r_parts.append(cache.k_hot_bf16[s, h_cols])
                v_r_parts.append(cache.v_hot_bf16[s, h_cols])
            cur_w = len(p_list)
            pad_w = max_win - cur_w
            v_list = [True] * cur_w + [False] * pad_w
            if pad_w > 0:
                p_list.extend([0] * pad_w)
                k_r_parts.append(mx.zeros((pad_w, self.n_kv_heads, self.head_dim), dtype=q_in.dtype))
                v_r_parts.append(mx.zeros((pad_w, self.n_kv_heads, self.head_dim), dtype=q_in.dtype))
            pos_rows.append(p_list)
            val_rows.append(v_list)
            k_win_rows.append(k_r_parts[0] if len(k_r_parts) == 1 else mx.concatenate(k_r_parts, axis=0))
            v_win_rows.append(v_r_parts[0] if len(v_r_parts) == 1 else mx.concatenate(v_r_parts, axis=0))

        k_win = mx.stack(k_win_rows, axis=0).transpose(0, 2, 1, 3)
        v_win = mx.stack(v_win_rows, axis=0).transpose(0, 2, 1, 3)
        pos_mx = mx.array(pos_rows, dtype=mx.int32)  # [B, max_win]
        win_valid = mx.array(val_rows, dtype=mx.bool_)[:, None, None, :]  # [B, 1, 1, max_win]

        if isinstance(causal_mask, mx.array):
            cm = causal_mask
            if int(cm.shape[0]) == 1 and b_sz > 1:
                cm = mx.broadcast_to(cm, (b_sz, *cm.shape[1:]))
            gathered_m = mx.take_along_axis(cm, pos_mx[:, None, None, :], axis=-1)
            win_mask: mx.array = _boolean_and_external(win_valid, gathered_m)
        elif causal_mask == "causal" and t_q > 1:
            q_idx = mx.arange(key_len - t_q, key_len, dtype=mx.int32)[None, None, :, None]
            win_mask = win_valid & (pos_mx[:, None, None, :] <= q_idx)
        else:
            win_mask = win_valid

        o_bf, lse_bf = _bf16_sdpa_with_lse(q_in, k_win, v_win, scale=self.scale, mask=win_mask)
        out = merge_attention_lse_log2(o_q, lse_q, o_bf, lse_bf, out_dtype=q_in.dtype)
        if return_lse:
            return out, _combine_lse_log2(lse_q, lse_bf)
        return (
            get_hadamard_bank(self.head_dim).transform(out, inverse=True)
            if (use_quarot and not q_already_rotated)
            else out
        )

    def _masked_dense(self, q, k, v, selection, mask, cache, slots, *, padded=False):
        b, _, t, _ = q.shape
        qsa_mask = _boolean_and_external(selection.build_mask(), mask)

        if cache is not None and getattr(cache, "has_bf16_window", False) and isinstance(k, tuple):
            output = self._dense_quant_sdpa(
                q,
                cache,
                slots,
                selection.key_len,
                qsa_mask,
                starts=[0] * b,
                paddings=[cache.left_padding[s] for s in slots],
                is_ragged=False,
            )
            assert isinstance(output, mx.array)
        else:
            def dense(bank):
                selected = (
                    bank
                    if cache is None
                    else cache._select_rows(bank, slots, selection.key_len)
                )
                return selected.transpose(0, 2, 1, 3)

            output = self._sdpa(
                q, _map_bank(k, dense), _map_bank(v, dense), qsa_mask, cache
            )
        if mask is not None or padded:
            valid = qsa_mask if qsa_mask.dtype == mx.bool_ else qsa_mask > -mx.inf
            output = mx.where(mx.any(valid, axis=-1, keepdims=True), output, 0)
        return output.transpose(0, 2, 1, 3).reshape(b, t, -1)

    def _sparse(
        self,
        q,
        k,
        v,
        selection,
        mask,
        cache,
        slots,
        *,
        return_lse: bool = False,
        q_already_rotated: bool = False,
        sp_override: QSASnapshot | None = None,
    ):
        # Flatten the query positions into the batch so SDPA sees only their
        # own gathered keys. Chunking bounds the size of each gather.
        b, h, t, d = q.shape
        indices, valid = selection.indices()
        if sp_override is not None:
            rows = mx.zeros((b,), dtype=mx.int32)
        else:
            rows = mx.array(slots if cache is not None else tuple(range(b)), dtype=mx.int32)
        length = indices.shape[-1]

        is_quant = isinstance(k, tuple)
        use_quarot = bool(is_quant and cache is not None and cache.use_quarot)
        q_work = (
            get_hadamard_bank(self.head_dim).transform(q, inverse=False)
            if (use_quarot and not q_already_rotated)
            else q
        )

        # Prepare rotated BF16 Sink+Hot window (<= 40 tokens/row) without full-bank dequantization!
        use_win = False
        n_sinks_cap = 0
        n_hot_cap = 0
        hot_is_ring = True
        k_win: mx.array | None = None
        v_win: mx.array | None = None
        pad_3d: mx.array | None = None
        sk_end_3d: mx.array | None = None
        ht_lo_3d: mx.array | None = None
        ht_hi_3d: mx.array | None = None

        if is_quant and cache is not None:
            if sp_override is not None:
                n_sk_sp = (
                    int(sp_override.k_sink_bf16.shape[1])
                    if (sp_override.k_sink_bf16 is not None and sp_override.v_sink_bf16 is not None)
                    else 0
                )
                n_ht_sp = (
                    int(sp_override.k_hot_bf16.shape[1])
                    if (sp_override.k_hot_bf16 is not None and sp_override.v_hot_bf16 is not None)
                    else 0
                )
                if n_sk_sp > 0 or n_ht_sp > 0:
                    use_win = True
                    hot_is_ring = False
                    n_sinks_cap = n_sk_sp
                    n_hot_cap = n_ht_sp
                    kp = []
                    vp = []
                    if n_sk_sp > 0:
                        assert sp_override.k_sink_bf16 is not None and sp_override.v_sink_bf16 is not None
                        kp.append(sp_override.k_sink_bf16)
                        vp.append(sp_override.v_sink_bf16)
                    if n_ht_sp > 0:
                        assert sp_override.k_hot_bf16 is not None and sp_override.v_hot_bf16 is not None
                        kp.append(sp_override.k_hot_bf16)
                        vp.append(sp_override.v_hot_bf16)
                    k_win = (kp[0] if len(kp) == 1 else mx.concatenate(kp, axis=1)).transpose(0, 2, 1, 3)
                    v_win = (vp[0] if len(vp) == 1 else mx.concatenate(vp, axis=1)).transpose(0, 2, 1, 3)
                    if b > 1:
                        k_win = mx.broadcast_to(k_win, (b, *k_win.shape[1:]))
                        v_win = mx.broadcast_to(v_win, (b, *v_win.shape[1:]))
                    pad_3d = mx.zeros((b, 1, 1), dtype=mx.int32)
                    sk_end_3d = mx.full((b, 1, 1), n_sk_sp, dtype=mx.int32)
                    ht_lo_3d = mx.full((b, 1, 1), int(sp_override.hot_start_rel), dtype=mx.int32)
                    ht_hi_3d = mx.full((b, 1, 1), int(sp_override.hot_start_rel) + n_ht_sp, dtype=mx.int32)
            elif cache.has_bf16_window:
                s_lens, h_starts, h_ends, any_win = cache._slot_bf16_window_bounds(slots, end=selection.key_len)
                if any_win:
                    use_win = True
                    hot_is_ring = True
                    n_sinks_cap = cache.n_sinks if (cache.k_sink_bf16 is not None and cache.n_sinks > 0) else 0
                    n_hot_cap = cache.n_hot if (cache.k_hot_bf16 is not None and cache.n_hot > 0) else 0
                    kp = []
                    vp = []
                    if n_sinks_cap > 0 and cache.k_sink_bf16 is not None and cache.v_sink_bf16 is not None:
                        kp.append(cache._select_rows(cache.k_sink_bf16, slots, n_sinks_cap))
                        vp.append(cache._select_rows(cache.v_sink_bf16, slots, n_sinks_cap))
                    if n_hot_cap > 0 and cache.k_hot_bf16 is not None and cache.v_hot_bf16 is not None:
                        kp.append(cache._select_rows(cache.k_hot_bf16, slots, n_hot_cap))
                        vp.append(cache._select_rows(cache.v_hot_bf16, slots, n_hot_cap))
                    k_win = (kp[0] if len(kp) == 1 else mx.concatenate(kp, axis=1)).transpose(0, 2, 1, 3)
                    v_win = (vp[0] if len(vp) == 1 else mx.concatenate(vp, axis=1)).transpose(0, 2, 1, 3)
                    p_list = [cache.left_padding[s] for s in slots]
                    pad_3d = mx.array(p_list, dtype=mx.int32)[:, None, None]
                    sk_end_3d = mx.array([p + sk for p, sk in zip(p_list, s_lens)], dtype=mx.int32)[:, None, None]
                    ht_lo_3d = mx.array(h_starts, dtype=mx.int32)[:, None, None]
                    ht_hi_3d = mx.array(h_ends, dtype=mx.int32)[:, None, None]

        n_win = n_sinks_cap + n_hot_cap
        n_rep = h // self.n_kv_heads
        outputs = []
        lses = []
        for start in range(0, t, self.gather_chunk_size):
            stop = min(t, start + self.gather_chunk_size)
            width = stop - start
            idx = indices[:, start:stop]
            allowed = valid[:, None, start:stop]
            if mask is not None:
                current_mask = mask if mask.shape[-2] == 1 else mask[..., start:stop, :]
                current_mask = mx.take_along_axis(current_mask, idx[:, None], axis=-1)
                allowed = _boolean_and_external(allowed, current_mask)
            allowed = mx.broadcast_to(allowed, (b, allowed.shape[1], width, length))
            allowed = allowed.transpose(0, 2, 1, 3).reshape(b * width, -1, 1, length)

            def gather(bank):
                gathered = bank[rows[:, None, None], idx]
                return gathered.reshape(
                    b * width, length, self.n_kv_heads, -1
                ).transpose(0, 2, 1, 3)

            query = (
                q_work[:, :, start:stop].transpose(0, 2, 1, 3).reshape(b * width, h, 1, d)
            )
            if use_win and k_win is not None and v_win is not None:
                assert cache is not None and pad_3d is not None and sk_end_3d is not None
                assert ht_lo_3d is not None and ht_hi_3d is not None
                is_sink = (idx >= pad_3d) & (idx < sk_end_3d) if n_sinks_cap > 0 else mx.zeros(idx.shape, dtype=mx.bool_)
                is_hot = (
                    (~is_sink) & (idx >= ht_lo_3d) & (idx < ht_hi_3d)
                    if n_hot_cap > 0
                    else mx.zeros(idx.shape, dtype=mx.bool_)
                )
                is_bf16 = is_sink | is_hot
                if hot_is_ring:
                    hot_col = n_sinks_cap + mx.remainder(mx.maximum(idx, 0), max(n_hot_cap, 1))
                else:
                    hot_col = n_sinks_cap + mx.clip(idx - ht_lo_3d, 0, max(n_hot_cap - 1, 0))
                sink_col = mx.clip(idx - pad_3d, 0, max(n_sinks_cap - 1, 0))
                win_col = mx.where(
                    is_sink,
                    sink_col,
                    mx.where(is_hot, hot_col, mx.array(0, dtype=mx.int32)),
                )

                bw = b * width
                is_bf16_flat = is_bf16.reshape(bw, 1, 1, length)
                win_col_flat = win_col.reshape(bw, 1, 1, length)

                kq = _map_bank(k, gather)
                vq = _map_bank(v, gather)
                q_scaled = query * mx.array(self.scale, dtype=query.dtype)
                if n_rep > 1:
                    q_gqa = q_scaled.reshape(bw, self.n_kv_heads, n_rep, 1, d)
                    kq_e = tuple(mx.expand_dims(part, axis=2) for part in kq)
                    vq_e = tuple(mx.expand_dims(part, axis=2) for part in vq)
                else:
                    q_gqa = q_scaled
                    kq_e, vq_e = kq, vq
                scores_q = mx.quantized_matmul(
                    q_gqa,
                    kq_e[0],
                    kq_e[1],
                    kq_e[2],
                    transpose=True,
                    group_size=cache.group_size,
                    bits=cache.kv_bits,
                ).reshape(bw, h, 1, length)

                # <= 40-token BF16 score projection
                q_ch_s = q_work[:, :, start:stop] * mx.array(self.scale, dtype=q_work.dtype)
                if n_rep > 1:
                    s_win = mx.matmul(
                        q_ch_s.reshape(b, self.n_kv_heads, n_rep, width, d),
                        k_win[:, :, None, :, :].swapaxes(-1, -2),
                    ).reshape(b, h, width, n_win)
                else:
                    s_win = mx.matmul(q_ch_s, k_win.swapaxes(-1, -2))
                s_win_flat = s_win.transpose(0, 2, 1, 3).reshape(bw, h, 1, n_win)
                scores_bf = mx.take_along_axis(s_win_flat, win_col_flat, axis=-1)
                scores = mx.where(is_bf16_flat, scores_bf, scores_q)

                if allowed.dtype == mx.bool_:
                    valid_bool = allowed
                else:
                    valid_bool = allowed > -mx.inf
                    scores = scores + mx.where(valid_bool, allowed.astype(scores.dtype), mx.array(0.0, dtype=scores.dtype))

                probs, lse_ch = _scores_softmax_and_lse(scores, valid_bool=valid_bool, out_dtype=query.dtype)
                probs_q = mx.where(is_bf16_flat, mx.array(0.0, dtype=probs.dtype), probs)
                probs_q_gqa = probs_q.reshape(bw, self.n_kv_heads, n_rep, 1, length) if n_rep > 1 else probs_q
                out_q = mx.quantized_matmul(
                    probs_q_gqa,
                    vq_e[0],
                    vq_e[1],
                    vq_e[2],
                    transpose=False,
                    group_size=cache.group_size,
                    bits=cache.kv_bits,
                ).reshape(bw, h, 1, d)

                valid_bf = is_bf16_flat & valid_bool
                safe_col = mx.where(valid_bf, win_col_flat, mx.array(n_win, dtype=mx.int32))
                probs_bf = mx.where(valid_bf, probs, mx.array(0.0, dtype=probs.dtype))
                probs_win = mx.zeros((bw, h, 1, n_win + 1), dtype=probs.dtype)
                probs_win = mx.put_along_axis(
                    probs_win,
                    mx.broadcast_to(safe_col, probs.shape),
                    probs_bf,
                    axis=-1,
                )[..., :n_win]
                v_win_bw = mx.broadcast_to(
                    v_win[:, None, :, :, :], (b, width, self.n_kv_heads, n_win, d)
                ).reshape(bw, self.n_kv_heads, n_win, d)
                if n_rep > 1:
                    out_bf = mx.matmul(
                        probs_win.reshape(bw, self.n_kv_heads, n_rep, 1, n_win),
                        v_win_bw[:, :, None, :, :],
                    ).reshape(bw, h, 1, d)
                else:
                    out_bf = mx.matmul(probs_win, v_win_bw)
                output = out_q + out_bf
                if return_lse:
                    lses.append(lse_ch.reshape(b, width, h, 1).transpose(0, 2, 1, 3))
            else:
                res_ch = self._sdpa(
                    query,
                    _map_bank(k, gather),
                    _map_bank(v, gather),
                    allowed,
                    cache,
                    return_lse=return_lse,
                    q_already_rotated=True,
                )
                if return_lse:
                    assert isinstance(res_ch, tuple)
                    output, lse_ch = res_ch
                    lses.append(lse_ch.reshape(b, width, h, 1).transpose(0, 2, 1, 3))
                else:
                    assert isinstance(res_ch, mx.array)
                    output = res_ch
            any_allowed = mx.any(
                allowed if allowed.dtype == mx.bool_ else allowed > -mx.inf,
                axis=-1,
                keepdims=True,
            )
            output = mx.where(any_allowed, output, 0)
            outputs.append(output.reshape(b, width, h, d))
        out_cat = mx.concatenate(outputs, axis=1)
        if return_lse:
            out_4d = out_cat.transpose(0, 2, 1, 3)
            lse_4d = mx.concatenate(lses, axis=2)
            return out_4d, lse_4d
        if use_quarot and not q_already_rotated:
            out_cat = get_hadamard_bank(self.head_dim).transform(out_cat, inverse=True)
        return out_cat.reshape(b, t, h * d)

    def _can_fast_b1(
        self, x, mask, cache, position_ids, slot_ids, active_mask, valid_lengths=None
    ):
        return (
            x.shape == (1, 1, x.shape[-1])
            and x.dtype == mx.bfloat16
            and mask is None
            and position_ids is None
            and slot_ids is None
            and active_mask is None
            and valid_lengths is None
            and cache is not None
            and cache.b_slots == 1
            and cache.shared_prefix_len == 0
            and cache.kv_mode in ("bf16", "q8", "q4_quarot")
            and cache.dtype == mx.bfloat16
            and not cache.left_padding[0]
            and (self.n_heads, self.n_kv_heads, self.head_dim) == (16, 2, 256)
            and self.rotary_emb.dims == 64
            and self.q_norm.group_size is None
            and self.k_norm.group_size is None
            and self.q_norm.eps == self.k_norm.eps
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        )

    def _call_fast_b1(self, x, cache):
        ratio = self.indexer.compress_ratio
        if cache.compress_ratio != ratio:
            raise ValueError("QSA cache compression ratio differs from the indexer")
        pos = cache.offsets[0]
        rope_delta = int(getattr(cache, "rope_offset_delta", 0))
        rot_pos = pos + rope_delta
        key_len = pos + 1
        complete = key_len // ratio
        projected = _project(x, self._projections(), self._packed)
        pos_arr = _b1_pos_arr(rot_pos)
        if (
            "q" in projected
            and projected["q"].dtype == mx.bfloat16
            and projected["k"].dtype == mx.bfloat16
        ):
            q, gate, k = b1.qsa_prep_b1(
                projected["q"],
                projected["k"],
                self.q_norm.scale,
                self.k_norm.scale,
                self.rotary_emb.inv_freq,
                pos_arr,
                self.q_norm.eps,
            )
        else:
            positions = pos_arr[None]
            if "query" in projected:
                q = projected["query"].reshape(1, 1, 16, 256)
                gate = projected["gate"]
            else:
                q, gate = mx.split(projected["q"].reshape(1, 1, 16, 512), 2, axis=-1)
                gate = gate.reshape(1, 1, 4096)
            q = self.rotary_emb(self.q_norm(q).transpose(0, 2, 1, 3), positions)
            k = self.k_norm(projected["k"].reshape(1, 1, 2, 256))
            k = self.rotary_emb(k.transpose(0, 2, 1, 3), positions).transpose(
                0, 2, 1, 3
            )
        v = projected["v"].reshape(1, 1, 2, 256)
        iq, ik = self.indexer.unpack(projected["index"])
        cache.append_b1(k, v, ik, self.indexer)
        is_quant = isinstance(cache.k_buf, (tuple, list))
        if complete > self.indexer.block_topk:
            positions = pos_arr[None]
            ends_arr = (
                positions + 1
                if rope_delta == 0
                else mx.array([[key_len]], dtype=mx.int32)
            )
            use_transient_bf16 = bool(
                cache._transient_bf16_prefill and cache.pooled_keys.shape[1] > 0
            )
            if (
                not use_transient_bf16
                and self.indexer.can_use_32b(
                    cache._indexer_32b,
                    complete,
                    pos_ok=(cache._indexer_32b_pos_ok and rope_delta == 0),
                )
            ):
                assert cache._indexer_32b is not None
                trace_selection(self.indexer, cache, packed=True)
                selection = self.indexer.select_32b(
                    iq,
                    cache._indexer_32b,
                    positions,
                    ends_arr,
                    _zero_i32(),
                    key_len,
                )
            else:
                pooled_bank = (
                    cache.pooled_keys
                    if cache.pooled_keys.shape[1] >= complete
                    else cache._ensure_pooled_bf16(self.indexer)
                )
                trace_selection(self.indexer, cache, packed=False)
                selection = self.indexer.select(
                    iq,
                    pooled_bank[:, :complete],
                    positions,
                    ends_arr,
                    _zero_i32(),
                    key_len,
                )
            # In reference BF16 mode use the same masked SDPA reduction for
            # prefill and decode wherever the bounded dense mask fits.
            if (
                not is_quant
                and not (self.reference_bf16 and key_len <= _MASKED_SDPA_MAX_KEYS)
                and can_use_qsa_zero_copy_block_gather(
                    q, cache.k_buf, cache.v_buf, selection.blocks, ratio=ratio
                )
            ):
                # `fs-lwg0` Part B: direct 4D zero-copy QSA block gather beats
                # `_masked_dense` 1.46x-2.38x across 2.5K-8K bf16 T=1 decode
                # (skipping mask materialization and excess key reads).
                output = sparse_gather_sdpa_4d_th_qsa_blocks_metal(
                    q.reshape(self.n_heads, self.head_dim),
                    cache.k_buf,
                    cache.v_buf,
                    selection.blocks.reshape(-1),
                    tail_start=complete * ratio,
                    key_len=key_len,
                    ratio=ratio,
                    slot_id=0,
                    pad_offset=0,
                    num_splits=8,
                ).reshape(1, 1, self.n_heads * self.head_dim)
            elif (not is_quant) and key_len <= _MASKED_SDPA_MAX_KEYS:
                output = self._masked_dense(
                    q, cache.k_buf, cache.v_buf, selection, None, cache, (0,)
                )
            elif can_use_qsa_zero_copy_block_gather_batched(
                q,
                cache.k_buf,
                cache.v_buf,
                selection.blocks,
                ratio=ratio,
                group_size=cache.group_size,
            ):
                z0 = _zero_u32()
                win_kw: dict[str, Any] = {}
                if is_quant and cache.has_bf16_window:
                    s_lens, h_starts, h_ends, any_win = cache._slot_bf16_window_bounds((0,), end=key_len)
                    if any_win:
                        win_kw = {
                            "k_sink_bf16": cache.k_sink_bf16,
                            "v_sink_bf16": cache.v_sink_bf16,
                            "k_hot_bf16": cache.k_hot_bf16,
                            "v_hot_bf16": cache.v_hot_bf16,
                            "sink_lens": _cached_u32_1(s_lens[0]),
                            "hot_starts": mx.array(h_starts, dtype=mx.uint32),
                            "hot_ends": mx.array(h_ends, dtype=mx.uint32),
                        }
                output = sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal(
                    mx.contiguous(q).reshape(1, self.n_heads, self.head_dim),
                    cache.k_buf,
                    cache.v_buf,
                    mx.contiguous(selection.blocks).reshape(1, -1),
                    z0,
                    z0,
                    mx.array([complete * ratio], dtype=mx.uint32),
                    mx.array([key_len], dtype=mx.uint32),
                    bits=cache.kv_bits,
                    ratio=ratio,
                    num_splits=8,
                    use_quarot=cache.use_quarot,
                    **win_kw,
                ).reshape(1, 1, self.n_heads * self.head_dim)
            else:
                output = self._sparse(
                    q, cache.k_buf, cache.v_buf, selection, None, cache, (0,)
                )
        elif is_quant and cache.has_bf16_window:
            output = self._dense_quant_sdpa(
                q,
                cache,
                (0,),
                key_len,
                None,
                starts=(pos,),
                paddings=(0,),
                is_ragged=False,
            )
            assert isinstance(output, mx.array)
            output = output.reshape(1, 1, 4096)
        else:
            k_dense = _map_bank(
                cache.k_buf, lambda bank: bank[:, :key_len].transpose(0, 2, 1, 3)
            )
            v_dense = _map_bank(
                cache.v_buf, lambda bank: bank[:, :key_len].transpose(0, 2, 1, 3)
            )
            output = self._sdpa(
                q,
                k_dense,
                v_dense,
                None,
                cache,
            ).reshape(1, 1, 4096)
        if output.dtype == mx.bfloat16 and gate.dtype == mx.bfloat16:
            return self.o_proj(b1.qsa_gate_b1(output, gate))
        return self.o_proj(output.astype(gate.dtype) * mx.sigmoid(gate))

    def __call__(
        self,
        x,
        mask=None,
        cache=None,
        position_ids=None,
        *,
        slot_ids=None,
        active_mask=None,
        valid_lengths=None,
        fast_b1=False,
        exact=False,
    ):
        """Run causal attention. Boolean or additive masks can further restrict it."""
        b, t, _ = x.shape
        if t == 0:
            return x
        if fast_b1 and not exact and self._can_fast_b1(
            x, mask, cache, position_ids, slot_ids, active_mask, valid_lengths
        ):
            return self._call_fast_b1(x, cache)
        slots = _slot_ids(slot_ids, b, cache.b_slots if cache is not None else b)
        if isinstance(mask, str):
            if mask not in ("causal", "left_padded_decode"):
                raise ValueError("unsupported QSA mask mode")
            mask = None
        if mask is not None:
            if mask.ndim == 2:
                mask = mask[None, None]
            elif mask.ndim == 3:
                mask = mask[:, None]
            elif mask.ndim != 4:
                raise ValueError("attention mask must broadcast to [B,H,T,K]")
            if mask.dtype != mx.bool_ and not mx.issubdtype(mask.dtype, mx.floating):
                raise ValueError("attention mask must be boolean or floating")

        eff_lengths = _valid_lengths(valid_lengths, b, t, active_mask)
        active = [i for i, val in enumerate(eff_lengths) if val > 0]
        if len(active) != b:
            out = mx.zeros(x.shape, dtype=x.dtype)
            if active:
                rows = mx.array(active, dtype=mx.int32)
                submask = (
                    mask[rows]
                    if isinstance(mask, mx.array)
                    and mask.ndim == 4
                    and mask.shape[0] != 1
                    else mask
                )
                subpos = (
                    position_ids[..., rows, :]
                    if position_ids is not None and position_ids.ndim > 1
                    else position_ids
                )
                sub_lens = tuple(eff_lengths[i] for i in active)
                out[rows] = self(
                    x[rows],
                    submask,
                    cache,
                    subpos,
                    slot_ids=tuple(slots[i] for i in active)
                    if cache is not None
                    else None,
                    valid_lengths=sub_lens if any(val != t for val in sub_lens) else None,
                )
            return out

        is_ragged = any(val != t for val in eff_lengths)
        starts = [0] * b if cache is None else [cache.offsets[s] for s in slots]
        padding = [0] * b if cache is None else [cache.left_padding[s] for s in slots]
        pre_len = 0 if cache is None else cache.shared_prefix_len
        row_ends = [start + val for start, val in zip(starts, eff_lengths)]
        key_len = max(row_ends)
        pad = mx.array(padding, dtype=mx.int32)
        columns = mx.array(starts, dtype=mx.int32)[:, None] + _steps(t)
        rope_delta = (
            int(getattr(cache, "rope_offset_delta", 0))
            if (cache is not None and slots == (0,))
            else 0
        )
        positions = (
            mx.maximum(columns - pad[:, None] + pre_len + rope_delta, 0)
            if position_ids is None
            else _position_ids(position_ids, b, t)
        )
        if mask is not None:
            mask = mask[..., : pre_len + key_len]

        projected = _project(x, self._projections(), self._packed, exact=exact)
        if (
            b == 1
            and positions.ndim == 2
            and "q" in projected
            and projected["q"].dtype == mx.bfloat16
            and projected["k"].dtype == mx.bfloat16
            and (self.n_heads, self.n_kv_heads, self.head_dim) == (16, 2, 256)
            and self.rotary_emb.dims == 64
            and self.q_norm.group_size is None
            and self.k_norm.group_size is None
            and self.q_norm.eps == self.k_norm.eps
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        ):
            q, gate, k = b1.qsa_prep_b1(
                projected["q"],
                projected["k"],
                self.q_norm.scale,
                self.k_norm.scale,
                self.rotary_emb.inv_freq,
                positions[0],
                self.q_norm.eps,
            )
        else:
            if "query" in projected:
                q = projected["query"].reshape(b, t, self.n_heads, self.head_dim)
                gate = projected["gate"]
            else:
                q, gate = mx.split(
                    projected["q"].reshape(b, t, self.n_heads, -1), 2, axis=-1
                )
                gate = gate.reshape(b, t, -1)
            q = self.rotary_emb(self.q_norm(q).transpose(0, 2, 1, 3), positions)
            k = self.k_norm(
                projected["k"].reshape(b, t, self.n_kv_heads, self.head_dim)
            )
            k = self.rotary_emb(k.transpose(0, 2, 1, 3), positions).transpose(
                0, 2, 1, 3
            )
        v = projected["v"].reshape(k.shape)
        iq, ik = self.indexer.unpack(projected["index"])
        ratio = self.indexer.compress_ratio
        pre_comp = pre_len // ratio
        row_local_complete = [
            max(end - p, 0) // ratio for end, p in zip(row_ends, padding)
        ]
        row_complete = [pre_comp + c for c in row_local_complete]
        if exact and b == 1 and t > 1 and cache is not None and not is_ragged and pre_len == 0:
            if cache.compress_ratio != ratio:
                raise ValueError("QSA cache compression ratio differs from the indexer")
            # Append all T keys/values and newly completed pooled blocks once (0.0 ULP
            # identical to per-token appends). When all T verify rows are strictly in the
            # sparse QSA regime (`comp_0 > block_topk`, unmasked, unpadded, non-windowed,
            # GQA-8 D=256 R=4 on Metal GPU), collapse T serial select+gather launches into
            # ONE batched `select`/`select_32b` + ONE `fs-appn` GQA-8 `indexed_prefill`
            # dispatch (`fs-zswe`). Dense (`comp_0 <= block_topk`), boundary-crossing,
            # masked, padded, BF16-windowed (`fs-8pru`), CPU, and non-GQA-8 shapes stay
            # on the ordered singleton loop to preserve 0.0 ULP identity.
            slot_tuple = (slots[0],)
            slot_pad = padding[0]
            slot_pad_arr = mx.array([slot_pad], dtype=mx.int32)
            start_0 = starts[0]
            cache.append(
                k,
                v,
                ik,
                position_ids=positions,
                indexer=self.indexer,
                slot_ids=slot_tuple,
            )
            q_cast = q.astype(cache.dtype)
            end_last = start_0 + t
            comp_0 = max(start_0 + 1 - slot_pad, 0) // ratio
            comp_end = max(end_last - slot_pad, 0) // ratio
            is_quant_bank = isinstance(cache.k_buf, tuple)
            kv_dtype = cache.k_buf[1].dtype if is_quant_bank else cache.k_buf.dtype
            v_dtype = (
                cache.v_buf[1].dtype
                if isinstance(cache.v_buf, tuple)
                else cache.v_buf.dtype
            )
            indexed_quant_ok = (not is_quant_bank) or (
                isinstance(cache.v_buf, tuple)
                and cache.group_size == 64
                and cache.kv_bits in (4, 8)
                and not cache.has_bf16_window
            )
            if (
                comp_0 > self.indexer.block_topk
                and mask is None
                and slot_pad == 0
                and self.head_dim == 256
                and self.n_kv_heads > 0
                and self.n_heads % self.n_kv_heads == 0
                and (self.n_heads // self.n_kv_heads) == 8
                and ratio == 4
                and mx.default_device() == mx.gpu
                and mx.metal.is_available()
                and indexed_quant_ok
                and q_cast.dtype == kv_dtype == v_dtype
                and q_cast.dtype in (mx.bfloat16, mx.float16)
            ):
                ends_all = columns + 1
                s0 = slot_tuple[0]
                if (
                    not (cache._transient_bf16_prefill and cache.pooled_keys.shape[1] > 0)
                    and (
                        cache.indexer_mode == "rb2_112_32b"
                        or (slot_tuple == (0,) and slot_pad == 0)
                    )
                    and self.indexer.can_use_32b(
                        cache._indexer_32b,
                        (comp_end,),
                        pos_ok=(cache._indexer_32b_slot_pos_ok[s0],),
                        slot_ids=slot_tuple,
                    )
                ):
                    assert cache._indexer_32b is not None
                    trace_selection(self.indexer, cache, packed=True)
                    selection = self.indexer.select_32b(
                        iq,
                        cache._indexer_32b,
                        positions,
                        ends_all,
                        slot_pad_arr,
                        end_last,
                        slot_ids=slot_tuple,
                        max_complete=comp_end,
                    )
                else:
                    pooled_bank = (
                        cache.pooled_keys
                        if cache.pooled_keys.shape[1] >= comp_end
                        else cache._ensure_pooled_bf16(self.indexer)
                    )
                    pooled_all = cache._select_rows(pooled_bank, slot_tuple, comp_end)
                    trace_selection(self.indexer, cache, packed=False)
                    selection = self.indexer.select(
                        iq, pooled_all, positions, ends_all, slot_pad_arr, end_last
                    )
                output = indexed_prefill(
                    q_cast,
                    cache.k_buf,
                    cache.v_buf,
                    slot_tuple,
                    ends_all,
                    slot_pad_arr,
                    self.scale,
                    selection,
                    bits=cache.kv_bits if is_quant_bank else None,
                    use_quarot=bool(cache.use_quarot) if is_quant_bank else False,
                )
            else:
                step_outs = []
                for j in range(t):
                    pos_j = (
                        positions[..., j : j + 1]
                        if positions.ndim == 3
                        else positions[:, j : j + 1]
                    )
                    col_j = columns[:, j : j + 1]
                    q_j = q_cast[:, :, j : j + 1, :]
                    iq_j = iq[:, j : j + 1]
                    end_j = start_0 + j + 1
                    comp_j = max(end_j - slot_pad, 0) // ratio
                    mask_j = (
                        None
                        if mask is None
                        else mask[:, :, j : j + 1, :end_j]
                    )
                    if comp_j <= self.indexer.block_topk:
                        if mask_j is None and slot_pad == 0:
                            causal_j = None
                        else:
                            keys_ax = _steps(end_j)
                            valid_j = (keys_ax >= slot_pad_arr[:, None, None]) & (
                                keys_ax <= col_j[..., None]
                            )
                            causal_j = _boolean_and_external(valid_j[:, None], mask_j)
                        if is_quant_bank and cache.has_bf16_window:
                            out_j = self._dense_quant_sdpa(
                                q_j,
                                cache,
                                slot_tuple,
                                end_j,
                                causal_j,
                                starts=(start_0 + j,),
                                paddings=(slot_pad,),
                                is_ragged=False,
                            )
                            assert isinstance(out_j, mx.array)
                        else:
                            k_dense = _map_bank(
                                cache.k_buf,
                                lambda bank: cache._select_rows(bank, slot_tuple, end_j).transpose(0, 2, 1, 3),
                            )
                            v_dense = _map_bank(
                                cache.v_buf,
                                lambda bank: cache._select_rows(bank, slot_tuple, end_j).transpose(0, 2, 1, 3),
                            )
                            out_j = self._sdpa(q_j, k_dense, v_dense, causal_j, cache)
                        if isinstance(causal_j, mx.array):
                            valid_m = (
                                causal_j if causal_j.dtype == mx.bool_ else causal_j > -mx.inf
                            )
                            out_j = mx.where(mx.any(valid_m, axis=-1, keepdims=True), out_j, 0)
                        step_outs.append(out_j.transpose(0, 2, 1, 3).reshape(1, 1, -1))
                    else:
                        ends_j = col_j + 1
                        s0 = slot_tuple[0]
                        if (
                            not (cache._transient_bf16_prefill and cache.pooled_keys.shape[1] > 0)
                            and (cache.indexer_mode == "rb2_112_32b" or (slot_tuple == (0,) and slot_pad == 0))
                            and self.indexer.can_use_32b(
                                cache._indexer_32b,
                                (comp_j,),
                                pos_ok=(cache._indexer_32b_slot_pos_ok[s0],),
                                slot_ids=slot_tuple,
                            )
                        ):
                            assert cache._indexer_32b is not None
                            trace_selection(self.indexer, cache, packed=True)
                            sel_j = self.indexer.select_32b(
                                iq_j,
                                cache._indexer_32b,
                                pos_j,
                                ends_j,
                                slot_pad_arr,
                                end_j,
                                slot_ids=slot_tuple,
                                max_complete=comp_j,
                            )
                        else:
                            pooled_bank = (
                                cache.pooled_keys
                                if cache.pooled_keys.shape[1] >= comp_j
                                else cache._ensure_pooled_bf16(self.indexer)
                            )
                            pooled_j = cache._select_rows(pooled_bank, slot_tuple, comp_j)
                            trace_selection(self.indexer, cache, packed=False)
                            sel_j = self.indexer.select(
                                iq_j, pooled_j, pos_j, ends_j, slot_pad_arr, end_j
                            )
                        if (
                            not is_quant_bank
                            and end_j <= _MASKED_SDPA_MAX_KEYS
                        ):
                            out_j = self._masked_dense(
                                q_j,
                                cache.k_buf,
                                cache.v_buf,
                                sel_j,
                                mask_j,
                                cache,
                                slot_tuple,
                                padded=bool(slot_pad),
                            )
                        elif (
                            mask_j is None
                            and not is_quant_bank
                            and can_use_qsa_zero_copy_block_gather(
                                q_j, cache.k_buf, cache.v_buf, sel_j.blocks, ratio=ratio
                            )
                        ):
                            out_j = sparse_gather_sdpa_4d_th_qsa_blocks_metal(
                                q_j.reshape(self.n_heads, self.head_dim),
                                cache.k_buf,
                                cache.v_buf,
                                sel_j.blocks.reshape(-1),
                                tail_start=slot_pad + comp_j * ratio,
                                key_len=end_j,
                                ratio=ratio,
                                slot_id=slot_tuple[0],
                                pad_offset=slot_pad,
                                num_splits=8,
                            ).reshape(1, 1, self.n_heads * self.head_dim)
                        elif (
                            mask_j is None
                            and is_quant_bank
                            and can_use_qsa_zero_copy_block_gather_batched(
                                q_j,
                                cache.k_buf,
                                cache.v_buf,
                                sel_j.blocks,
                                ratio=ratio,
                                group_size=cache.group_size,
                            )
                        ):
                            win_kw_j: dict[str, Any] = {}
                            if cache.has_bf16_window:
                                s_l, h_s, h_e, any_w = cache._slot_bf16_window_bounds(slot_tuple, end=end_j)
                                if any_w:
                                    win_kw_j = {
                                        "k_sink_bf16": cache.k_sink_bf16,
                                        "v_sink_bf16": cache.v_sink_bf16,
                                        "k_hot_bf16": cache.k_hot_bf16,
                                        "v_hot_bf16": cache.v_hot_bf16,
                                        "sink_lens": mx.array(s_l, dtype=mx.uint32),
                                        "hot_starts": mx.array(h_s, dtype=mx.uint32),
                                        "hot_ends": mx.array(h_e, dtype=mx.uint32),
                                    }
                            out_j = sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal(
                                mx.contiguous(q_j).reshape(1, self.n_heads, self.head_dim),
                                cache.k_buf,
                                cache.v_buf,
                                mx.contiguous(sel_j.blocks).reshape(1, -1),
                                mx.array([slot_tuple[0]], dtype=mx.uint32),
                                mx.array([slot_pad], dtype=mx.uint32),
                                mx.array([slot_pad + comp_j * ratio], dtype=mx.uint32),
                                mx.array([end_j], dtype=mx.uint32),
                                bits=cache.kv_bits,
                                ratio=ratio,
                                num_splits=8,
                                use_quarot=cache.use_quarot,
                                **win_kw_j,
                            ).reshape(1, 1, self.n_heads * self.head_dim)
                        else:
                            out_j = self._sparse(
                                q_j,
                                cache.k_buf,
                                cache.v_buf,
                                sel_j,
                                mask_j,
                                cache,
                                slot_tuple,
                            )
                        step_outs.append(out_j)
                output = mx.concatenate(step_outs, axis=1)
            gated_out = (
                b1.qsa_gate_b1(output, gate)
                if (
                    output.dtype == mx.bfloat16
                    and gate.dtype == mx.bfloat16
                    and output.size % 4 == 0
                    and mx.default_device() == mx.gpu
                    and mx.metal.is_available()
                )
                else output.astype(gate.dtype) * mx.sigmoid(gate)
            )
            return _exact_linear(self.o_proj, gated_out)

        if cache is not None:
            if cache.compress_ratio != ratio:
                raise ValueError("QSA cache compression ratio differs from the indexer")
            if fast_b1 and not is_ragged and not padding[0] and pre_len == 0:
                cache.append_b1(k, v, ik, self.indexer)
            else:
                cache.append(
                    k,
                    v,
                    ik,
                    position_ids=positions,
                    indexer=self.indexer,
                    slot_ids=slots,
                    valid_lengths=eff_lengths if is_ragged else None,
                )
            k, v = cache.k_buf, cache.v_buf
            q = q.astype(cache.dtype)

        sparse_idx = [
            i for i, comp in enumerate(row_complete) if comp > self.indexer.block_topk
        ]
        dense_idx = [
            i for i, comp in enumerate(row_complete) if comp <= self.indexer.block_topk
        ]

        def _slice_mask(sub_idx, sub_key_len):
            if mask is None:
                return None, None
            m_sub = (
                mask[mx.array(sub_idx, dtype=mx.int32)]
                if len(sub_idx) != b and mask.shape[0] != 1
                else mask
            )
            if pre_len > 0:
                return m_sub[..., :pre_len], m_sub[..., pre_len : pre_len + sub_key_len]
            return None, m_sub[..., :sub_key_len]

        def _run_dense(sub_idx):
            all_rows = len(sub_idx) == b
            rows_mx = None if all_rows else mx.array(sub_idx, dtype=mx.int32)
            sub_b = len(sub_idx)
            sub_slots = slots if all_rows else tuple(slots[i] for i in sub_idx)
            sub_starts = [starts[i] for i in sub_idx]
            sub_pad_list = [padding[i] for i in sub_idx]
            sub_lens = [eff_lengths[i] for i in sub_idx]
            sub_key_len = max(row_ends[i] for i in sub_idx)
            sub_q = q if all_rows else q[rows_mx]
            sub_cols = columns if all_rows else columns[rows_mx]
            sub_pad = pad if all_rows else pad[rows_mx]
            sub_mask_pre, sub_mask = _slice_mask(sub_idx, sub_key_len)
            sub_ragged = any(val != t for val in sub_lens)
            is_quant_d = isinstance(k, tuple)

            def dense(bank):
                if cache is None:
                    selected = bank if all_rows else bank[rows_mx]
                    selected = selected[:, :sub_key_len]
                else:
                    selected = cache._select_rows(bank, sub_slots, sub_key_len)
                return selected.transpose(0, 2, 1, 3)

            if (
                sub_mask is None
                and not any(sub_pad_list)
                and not sub_ragged
                and min(sub_starts) == max(sub_starts)
            ):
                causal = "causal" if t > 1 else None
            else:
                keys_ax = _steps(sub_key_len)
                valid = (keys_ax >= sub_pad[:, None, None]) & (
                    keys_ax <= sub_cols[..., None]
                )
                if sub_ragged:
                    q_valid = _steps(t)[None, :] < mx.array(sub_lens, dtype=mx.int32)[:, None]
                    valid = valid & q_valid[..., None]
                causal = _boolean_and_external(valid[:, None], sub_mask)

            if cache is not None and pre_len > 0:
                use_qr = bool(is_quant_d and cache.use_quarot)
                q_work = get_hadamard_bank(self.head_dim).transform(sub_q, inverse=False) if use_qr else sub_q
                o_pre, lse_pre = self._attend_shared_prefix_dense(q_work, cache, mask_pre=sub_mask_pre)
                if is_quant_d:
                    loc_res = self._dense_quant_sdpa(
                        q_work,
                        cache,
                        sub_slots,
                        sub_key_len,
                        causal,
                        starts=sub_starts,
                        paddings=sub_pad_list,
                        is_ragged=sub_ragged,
                        return_lse=True,
                        q_already_rotated=True,
                    )
                    assert isinstance(loc_res, tuple)
                    o_loc, lse_loc = loc_res
                else:
                    o_loc, lse_loc = _bf16_sdpa_with_lse(
                        q_work, _map_bank(k, dense), _map_bank(v, dense), scale=self.scale, mask=causal
                    )
                out_sub = merge_attention_lse_log2(o_pre, lse_pre, o_loc, lse_loc, out_dtype=sub_q.dtype)
                if use_qr:
                    out_sub = get_hadamard_bank(self.head_dim).transform(out_sub, inverse=True)
                if sub_ragged:
                    q_v = (_steps(t)[None, :] < mx.array(sub_lens, dtype=mx.int32)[:, None])[:, None, :, None]
                    out_sub = mx.where(q_v, out_sub, 0)
                return out_sub.transpose(0, 2, 1, 3).reshape(sub_b, t, -1)

            if cache is not None and is_quant_d and cache.has_bf16_window:
                out_sub = self._dense_quant_sdpa(
                    sub_q,
                    cache,
                    sub_slots,
                    sub_key_len,
                    causal,
                    starts=sub_starts,
                    paddings=sub_pad_list,
                    is_ragged=sub_ragged,
                )
                assert isinstance(out_sub, mx.array)
            else:
                out_sub = self._sdpa(
                    sub_q, _map_bank(k, dense), _map_bank(v, dense), causal, cache
                )
            if isinstance(causal, mx.array):
                valid = causal if causal.dtype == mx.bool_ else causal > -mx.inf
                out_sub = mx.where(mx.any(valid, axis=-1, keepdims=True), out_sub, 0)
            return out_sub.transpose(0, 2, 1, 3).reshape(sub_b, t, -1)

        def _run_sparse(sub_idx):
            all_rows = len(sub_idx) == b
            rows_mx = None if all_rows else mx.array(sub_idx, dtype=mx.int32)
            sub_b = len(sub_idx)
            sub_slots = slots if all_rows else tuple(slots[i] for i in sub_idx)
            sub_pad_list = [padding[i] for i in sub_idx]
            sub_lens = [eff_lengths[i] for i in sub_idx]
            sub_ends_list = [row_ends[i] for i in sub_idx]
            sub_local_complete = max(row_local_complete[i] for i in sub_idx)
            sub_complete = max(row_complete[i] for i in sub_idx)
            sub_key_len = max(sub_ends_list)
            sub_q = q if all_rows else q[rows_mx]
            sub_iq = iq if all_rows else iq[rows_mx]
            sub_ik = ik if all_rows else ik[rows_mx]
            sub_pos = positions if all_rows else positions[..., rows_mx, :]
            sub_cols = columns if all_rows else columns[rows_mx]
            sub_pad = pad if all_rows else pad[rows_mx]
            sub_mask_pre, sub_mask = _slice_mask(sub_idx, sub_key_len)
            sub_ragged = any(val != t for val in sub_lens)
            sub_ends = sub_cols + 1
            if sub_ragged:
                sub_ends = mx.minimum(
                    sub_ends, mx.array(sub_ends_list, dtype=mx.int32)[:, None]
                )
            is_quant_bank = isinstance(k, tuple)

            if cache is not None and pre_len > 0:
                sp = cache._shared_prefix
                assert sp is not None
                if pre_len % ratio != 0:
                    raise ValueError(
                        f"Sparse QSA with attached shared prefix requires shared_prefix_len ({pre_len}) divisible by compress_ratio ({ratio})"
                    )
                pool_pre = mx.broadcast_to(sp.pooled_keys, (sub_b, pre_comp, cache.index_head_dim))
                if sub_local_complete > 0:
                    pool_loc = cache._select_rows(
                        cache._ensure_pooled_bf16(self.indexer), sub_slots, sub_local_complete
                    )
                    pool_all = mx.concatenate([pool_pre, pool_loc], axis=1)
                else:
                    pool_all = pool_pre
                tot_ends = sub_ends + pre_len
                trace_selection(self.indexer, cache, packed=False)
                sel_all = self.indexer.select(
                    sub_iq, pool_all, sub_pos, tot_ends, sub_pad, pre_len + sub_key_len
                )
                pre_blks = mx.where(
                    (sel_all.blocks >= 0) & (sel_all.blocks < pre_comp),
                    sel_all.blocks,
                    mx.array(-1, dtype=mx.int32),
                )
                loc_blks = mx.where(
                    sel_all.blocks >= pre_comp,
                    sel_all.blocks - pre_comp,
                    mx.array(-1, dtype=mx.int32),
                )
                zeros_b = mx.zeros((sub_b,), dtype=mx.int32)
                pre_sel = QSASelection(
                    pre_blks,
                    mx.full((sub_b, t), pre_comp, dtype=mx.int32),
                    mx.full((sub_b, t), pre_len, dtype=mx.int32),
                    zeros_b,
                    ratio,
                    pre_len,
                )
                loc_comp_arr = mx.maximum(sub_ends - sub_pad[:, None], 0) // ratio
                loc_sel = QSASelection(
                    loc_blks,
                    loc_comp_arr,
                    sub_ends,
                    sub_pad,
                    ratio,
                    sub_key_len,
                )
                use_qr = bool(is_quant_bank and cache.use_quarot)
                q_work = get_hadamard_bank(self.head_dim).transform(sub_q, inverse=False) if use_qr else sub_q
                o_pre, lse_pre = self._sparse(
                    q_work,
                    sp.k,
                    sp.v,
                    pre_sel,
                    sub_mask_pre,
                    cache,
                    (0,) * sub_b,
                    return_lse=True,
                    q_already_rotated=True,
                    sp_override=sp,
                )
                o_loc, lse_loc = self._sparse(
                    q_work,
                    k,
                    v,
                    loc_sel,
                    sub_mask,
                    cache,
                    sub_slots,
                    return_lse=True,
                    q_already_rotated=True,
                )
                out_4d = merge_attention_lse_log2(o_pre, lse_pre, o_loc, lse_loc, out_dtype=sub_q.dtype)
                if use_qr:
                    out_4d = get_hadamard_bank(self.head_dim).transform(out_4d, inverse=True)
                out_sub = out_4d.transpose(0, 2, 1, 3).reshape(sub_b, t, -1)
                if sub_ragged:
                    q_valid = _steps(t)[None, :] < mx.array(sub_lens, dtype=mx.int32)[:, None]
                    out_sub = mx.where(q_valid[..., None], out_sub, 0)
                return out_sub

            sub_row_complete = [row_complete[i] for i in sub_idx]
            use_transient_bf16 = bool(
                cache is not None
                and cache._transient_bf16_prefill
                and cache.pooled_keys.shape[1] > 0
            )
            if (
                not use_transient_bf16
                and cache is not None
                and (
                    cache.indexer_mode == "rb2_112_32b"
                    or (len(sub_idx) == 1 and sub_slots == (0,) and sub_pad_list[0] == 0)
                )
                and self.indexer.can_use_32b(
                    cache._indexer_32b,
                    sub_row_complete,
                    pos_ok=[cache._indexer_32b_slot_pos_ok[s] for s in sub_slots],
                    slot_ids=sub_slots,
                )
            ):
                assert cache._indexer_32b is not None
                trace_selection(self.indexer, cache, packed=True)
                selection = self.indexer.select_32b(
                    sub_iq,
                    cache._indexer_32b,
                    sub_pos,
                    sub_ends,
                    sub_pad,
                    sub_key_len,
                    slot_ids=sub_slots,
                    max_complete=sub_complete,
                )
            else:
                pooled = (
                    self.indexer.pool(sub_ik, sub_pos)
                    if cache is None
                    else cache._select_rows(
                        cache.pooled_keys
                        if cache.pooled_keys.shape[1] >= sub_complete
                        else cache._ensure_pooled_bf16(self.indexer),
                        sub_slots,
                        sub_complete,
                    )
                )
                trace_selection(self.indexer, cache, packed=False)
                selection = self.indexer.select(
                    sub_iq, pooled, sub_pos, sub_ends, sub_pad, sub_key_len
                )
            kv_dtype = k[1].dtype if is_quant_bank else k.dtype
            v_dtype = v[1].dtype if isinstance(v, tuple) else v.dtype
            indexed_quant_ok = (not is_quant_bank) or (
                cache is not None
                and isinstance(v, tuple)
                and cache.group_size == 64
                and cache.kv_bits in (4, 8)
            )
            indexed_ok = (
                t > 1
                and sub_mask is None
                and self.head_dim == 256
                and mx.default_device() == mx.gpu
                and mx.metal.is_available()
                and indexed_quant_ok
                and sub_q.dtype == kv_dtype == v_dtype
                and sub_q.dtype in (mx.bfloat16, mx.float16)
            )
            bf16_sparse_ip = not (self.reference_bf16 and b == 1) and _should_use_bf16_sparse_indexed_prefill(
                indexed_ok=indexed_ok,
                is_quant_bank=is_quant_bank,
                exact=exact,
                has_cache=cache is not None,
                any_padded=any(sub_pad_list),
                sub_ragged=sub_ragged,
                q_dtype=sub_q.dtype,
                n_heads=self.n_heads,
                n_kv_heads=self.n_kv_heads,
                ratio=ratio,
                b=b,
                sub_b=sub_b,
                t=t,
                sub_key_len=sub_key_len,
            )
            if (
                not is_quant_bank
                and not bf16_sparse_ip
                and sub_key_len <= _MASKED_SDPA_MAX_KEYS
                and t * sub_key_len <= _MASKED_SDPA_MAX_MASK_ELEMS
            ):
                k_src = k if (cache is not None or all_rows) else k[rows_mx, :sub_key_len]
                v_src = v if (cache is not None or all_rows) else v[rows_mx, :sub_key_len]
                out_sub = self._masked_dense(
                    sub_q,
                    k_src,
                    v_src,
                    selection,
                    sub_mask,
                    cache,
                    sub_slots,
                    padded=any(sub_pad_list),
                )
            elif indexed_ok:
                k_src = (
                    k
                    if (cache is not None or all_rows)
                    else _map_bank(k, lambda bank: bank[rows_mx, :sub_key_len])
                )
                v_src = (
                    v
                    if (cache is not None or all_rows)
                    else _map_bank(v, lambda bank: bank[rows_mx, :sub_key_len])
                )
                ip_win_kw: dict[str, Any] = {}
                if is_quant_bank and cache is not None and cache.has_bf16_window:
                    s_l, h_s, h_e, any_w = cache._slot_bf16_window_bounds(sub_slots, end=sub_key_len)
                    if any_w:
                        ip_win_kw = {
                            "k_sink_bf16": cache.k_sink_bf16,
                            "v_sink_bf16": cache.v_sink_bf16,
                            "k_hot_bf16": cache.k_hot_bf16,
                            "v_hot_bf16": cache.v_hot_bf16,
                            "sink_lens": mx.array(s_l, dtype=mx.int32),
                            "hot_starts": mx.array(h_s, dtype=mx.int32),
                            "hot_ends": mx.array(h_e, dtype=mx.int32),
                        }
                out_sub = indexed_prefill(
                    sub_q,
                    k_src,
                    v_src,
                    sub_slots if cache is not None else tuple(range(len(sub_idx))),
                    sub_ends,
                    sub_pad,
                    self.scale,
                    selection,
                    bits=cache.kv_bits if (is_quant_bank and cache is not None) else None,
                    use_quarot=bool(cache.use_quarot) if (is_quant_bank and cache is not None) else False,
                    **ip_win_kw,
                )
            elif (
                t == 1
                and len(sub_idx) == 1
                and sub_mask is None
                and cache is not None
                and not isinstance(k, tuple)
                and can_use_qsa_zero_copy_block_gather(
                    sub_q, k, v, selection.blocks, ratio=ratio
                )
            ):
                slot_0 = sub_slots[0]
                pad_0 = sub_pad_list[0]
                end_0 = sub_ends_list[0]
                out_sub = sparse_gather_sdpa_4d_th_qsa_blocks_metal(
                    mx.contiguous(sub_q).reshape(self.n_heads, self.head_dim),
                    k,
                    v,
                    mx.contiguous(selection.blocks).reshape(-1),
                    tail_start=pad_0 + sub_complete * ratio,
                    key_len=end_0,
                    ratio=ratio,
                    slot_id=slot_0,
                    pad_offset=pad_0,
                    num_splits=8,
                ).reshape(1, 1, self.n_heads * self.head_dim)
            elif (
                t == 1
                and sub_mask is None
                and cache is not None
                and can_use_qsa_zero_copy_block_gather_batched(
                    sub_q,
                    k,
                    v,
                    selection.blocks,
                    ratio=ratio,
                    group_size=cache.group_size,
                )
            ):
                tail_starts = [
                    sub_pad_list[i] + ((sub_ends_list[i] - sub_pad_list[i]) // ratio) * ratio
                    for i in range(sub_b)
                ]
                sp_win_kw: dict[str, Any] = {}
                if is_quant_bank and cache.has_bf16_window:
                    s_l, h_s, h_e, any_w = cache._slot_bf16_window_bounds(sub_slots, end=sub_key_len)
                    if any_w:
                        sp_win_kw = {
                            "k_sink_bf16": cache.k_sink_bf16,
                            "v_sink_bf16": cache.v_sink_bf16,
                            "k_hot_bf16": cache.k_hot_bf16,
                            "v_hot_bf16": cache.v_hot_bf16,
                            "sink_lens": mx.array(s_l, dtype=mx.uint32),
                            "hot_starts": mx.array(h_s, dtype=mx.uint32),
                            "hot_ends": mx.array(h_e, dtype=mx.uint32),
                        }
                out_sub = sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal(
                    mx.contiguous(sub_q).reshape(sub_b, self.n_heads, self.head_dim),
                    k,
                    v,
                    mx.contiguous(selection.blocks).reshape(sub_b, -1),
                    mx.array(sub_slots, dtype=mx.uint32),
                    mx.array(sub_pad_list, dtype=mx.uint32),
                    mx.array(tail_starts, dtype=mx.uint32),
                    mx.array(sub_ends_list, dtype=mx.uint32),
                    bits=cache.kv_bits,
                    ratio=ratio,
                    num_splits=8,
                    use_quarot=cache.use_quarot,
                    **sp_win_kw,
                ).reshape(sub_b, 1, self.n_heads * self.head_dim)
            else:
                k_src = k if (cache is not None or all_rows) else _map_bank(k, lambda bank: bank[rows_mx, :sub_key_len])
                v_src = v if (cache is not None or all_rows) else _map_bank(v, lambda bank: bank[rows_mx, :sub_key_len])
                out_sub = self._sparse(
                    sub_q, k_src, v_src, selection, sub_mask, cache, sub_slots
                )
            if sub_ragged:
                q_valid = _steps(t)[None, :] < mx.array(sub_lens, dtype=mx.int32)[:, None]
                out_sub = mx.where(q_valid[..., None], out_sub, 0)
            return out_sub

        if not sparse_idx:
            output = _run_dense(dense_idx)
        elif not dense_idx:
            output = _run_sparse(sparse_idx)
        else:
            dense_out = _run_dense(dense_idx)
            sparse_out = _run_sparse(sparse_idx)
            output = mx.zeros(
                (b, t, self.n_heads * self.head_dim), dtype=dense_out.dtype
            )
            output[mx.array(dense_idx, dtype=mx.int32)] = dense_out
            output[mx.array(sparse_idx, dtype=mx.int32)] = sparse_out.astype(
                output.dtype
            )

        gated_out = (
            b1.qsa_gate_b1(output, gate)
            if (
                output.dtype == mx.bfloat16
                and gate.dtype == mx.bfloat16
                and output.size % 4 == 0
                and mx.default_device() == mx.gpu
                and mx.metal.is_available()
            )
            else output.astype(gate.dtype) * mx.sigmoid(gate)
        )
        projected_out = (
            _exact_linear(self.o_proj, gated_out) if exact else self.o_proj(gated_out)
        )
        if is_ragged:
            q_valid = _steps(t)[None, :] < mx.array(eff_lengths, dtype=mx.int32)[:, None]
            projected_out = mx.where(q_valid[..., None], projected_out, 0)
        return projected_out

"""Qwen Sparse Attention with pooled index keys and fixed-capacity KV slots."""

from dataclasses import dataclass
from functools import lru_cache
import math

import mlx.core as mx
import mlx.nn as nn

from fast_shared.hw_check import detect_apple10_d256_force_fused
from fast_shared.kv_quant import fused_quantized_sdpa

from . import _decode_kernels as b1
from ._qsa_prefill import indexed_prefill
from .hc import Qwen4RMSNorm, _pack_into, _project
from .ple import _slot_ids

_THETA = 10_000_000
_SECTION = (11, 11, 10)
# Up to 8K keys, Steel masked SDPA is both faster than per-query gather/scalar
# indexed prefill (no K/V copy, hardware MMA) and bit-exact with canonical QSA.
_MASKED_SDPA_MAX_KEYS = 8192
_MASKED_SDPA_MAX_MASK_ELEMS = 512 * 8192
_LAST_B1_POS: tuple[int, mx.array] | None = None
_ZERO_I32: mx.array | None = None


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
    ):
        if min(b_slots, cap, n_kv_heads, head_dim, index_head_dim, compress_ratio) <= 0:
            raise ValueError("cache dimensions must be positive")
        if kv_mode not in ("bf16", "q8") or (
            kv_mode == "q8"
            and (group_size not in (32, 64, 128) or head_dim % group_size)
        ):
            raise ValueError("invalid QSA KV quantization")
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
        self.offsets = [0] * b_slots
        self.left_padding = (
            [0] * b_slots if left_padding is None else list(left_padding)
        )
        if len(self.left_padding) != b_slots or any(
            not isinstance(p, int) or not 0 <= p < cap for p in self.left_padding
        ):
            raise ValueError("invalid cache left padding")
        shape = (b_slots, cap, n_kv_heads)
        self.k_buf = self._kv_bank(shape)
        self.v_buf = self._kv_bank(shape)
        self.index_keys = mx.zeros((b_slots, cap, index_head_dim), dtype=dtype)
        self.pooled_keys = mx.zeros(
            (b_slots, cap // compress_ratio, index_head_dim), dtype=dtype
        )
        self._positions = mx.zeros((b_slots, cap, 3), dtype=mx.int32)
        self._indexer = None

    def _kv_bank(self, shape):
        if self.kv_mode == "bf16":
            return mx.zeros((*shape, self.head_dim), dtype=self.dtype)
        groups = (*shape, self.head_dim // self.group_size)
        return (
            mx.zeros((*shape, self.head_dim // 4), dtype=mx.uint32),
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

    def _write_kv(self, bank, idx, value):
        value = value.astype(self.dtype)
        if self.kv_mode == "q8":
            packed = mx.quantize(value, group_size=self.group_size, bits=8)
            for target, part in zip(bank, packed):
                target[idx] = part
        else:
            bank[idx] = value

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
        if active_mask is not None:
            if len(active_mask) != batch or isinstance(active_mask, mx.array):
                raise ValueError("active_mask must contain one host boolean per row")
            active = [i for i, enabled in enumerate(active_mask) if enabled]
            if not active:
                return
            rows = mx.array(active, dtype=mx.int32)
            slots = tuple(slots[i] for i in active)
            keys, values, index_keys = keys[rows], values[rows], index_keys[rows]
            if position_ids is not None and position_ids.ndim > 1:
                position_ids = position_ids[..., rows, :]
        if not length:
            return
        if self._indexer is not indexer and any(self.offsets):
            raise ValueError("the same indexer must be used for a live cache")
        starts = [self.offsets[s] for s in slots]
        ends = [start + length for start in starts]
        if max(ends) > self.cap:
            raise ValueError("QSA KV capacity exceeded")
        self._indexer = indexer
        positions = mx.array(starts, dtype=mx.int32)[:, None] + _steps(length)
        if position_ids is None:
            padding = mx.array([self.left_padding[s] for s in slots], dtype=mx.int32)
            position_ids = mx.maximum(positions - padding[:, None], 0)
        position_ids = _position_ids(position_ids, len(slots), length)
        if position_ids.ndim == 2:
            position_ids = mx.broadcast_to(
                position_ids[..., None], (*position_ids.shape, 3)
            )
        else:
            position_ids = position_ids.transpose(1, 2, 0)
        slot_idx = mx.array(slots, dtype=mx.int32)
        if length == 1:
            idx = (slot_idx, positions[:, 0])
            self._write_kv(self.k_buf, idx, keys[:, 0])
            self._write_kv(self.v_buf, idx, values[:, 0])
            self.index_keys[idx] = index_keys[:, 0].astype(self.dtype)
            self._positions[idx] = position_ids[:, 0]
        else:
            idx = (slot_idx[:, None], positions)
            self._write_kv(self.k_buf, idx, keys)
            self._write_kv(self.v_buf, idx, values)
            self.index_keys[idx] = index_keys.astype(self.dtype)
            self._positions[idx] = position_ids

        blocks = []
        ratio = self.compress_ratio
        for s, a, z in zip(slots, starts, ends):
            p = self.left_padding[s]
            blocks.extend(
                (s, i, p + ratio * i)
                for i in range(max(a - p, 0) // ratio, max(z - p, 0) // ratio)
            )
        if blocks:
            b, i, first = (mx.array(col, dtype=mx.int32) for col in zip(*blocks))
            raw = self.index_keys[b[:, None], first[:, None] + _steps(ratio)]
            mean = mx.mean(raw.astype(mx.float32), axis=1).astype(self.dtype)
            if indexer is not None:
                pos = self._positions[b, first].transpose(1, 0)[..., None]
                mean = indexer.rotate_pooled(mean[:, None], pos)[:, 0]
            self.pooled_keys[b, i] = mean
        for s, end in zip(slots, ends):
            self.offsets[s] = end

    def append_b1(self, keys, values, index_keys, indexer):
        """Single unpadded BF16 slot with ordinary sequential positions."""
        pos = self.offsets[0]
        if pos >= self.cap:
            raise ValueError("QSA KV capacity exceeded")
        if self._indexer is not indexer and pos:
            raise ValueError("the same indexer must be used for a live cache")
        self._indexer = indexer
        self.k_buf[0, pos : pos + 1] = keys[0]
        self.v_buf[0, pos : pos + 1] = values[0]
        self.index_keys[0, pos : pos + 1] = index_keys[0]
        self._positions[0, pos : pos + 1] = pos
        end = pos + 1
        ratio = self.compress_ratio
        if end % ratio == 0:
            start = end - ratio
            raw = self.index_keys[:, start:end]
            self.pooled_keys[:, start // ratio : start // ratio + 1] = indexer.pool(
                raw, mx.array([[start]], dtype=mx.int32)
            )
        self.offsets[0] = end

    def trim(self, n, *, slot_ids=None):
        """Roll back up to n physical columns per chosen slot, without copying banks."""
        if not isinstance(n, int) or n < 0:
            raise ValueError("trim needs a nonnegative integer")
        slots = tuple(range(self.b_slots)) if slot_ids is None else tuple(slot_ids)
        _slot_ids(slots, len(slots), self.b_slots)
        taken = []
        for s in slots:
            k = min(n, self.offsets[s])
            self.offsets[s] -= k
            taken.append(k)
        return tuple(taken)

    def _select_rows(self, bank, slots, end):
        if slots == tuple(range(self.b_slots)):
            return bank[:, :end]
        if len(slots) == 1:
            return bank[slots[0] : slots[0] + 1, :end]
        return bank[mx.array(slots, dtype=mx.int32), :end]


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
        query = self.rotary_emb(
            self.q_layernorm(queries).transpose(0, 2, 1, 3), position_ids
        )
        scores = (
            query.astype(mx.float32)
            @ pooled.astype(mx.float32).transpose(0, 2, 1)[:, None]
        )
        scores = mx.sum(mx.maximum(scores, 0), axis=1) / math.sqrt(self.head_dim)
        complete = mx.maximum(ends - padding[:, None], 0) // self.compress_ratio
        scores = mx.where(
            _steps(pooled.shape[1]) < complete[..., None], scores, -mx.inf
        )
        if pooled.shape[1] < self.block_topk:
            scores = mx.pad(
                scores,
                [(0, 0), (0, 0), (0, self.block_topk - pooled.shape[1])],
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

    def _sdpa(self, q, k, v, mask, cache=None):
        if isinstance(k, tuple):
            return fused_quantized_sdpa(
                q,
                k,
                v,
                scale=self.scale,
                mask=mask,
                k_group_size=cache.group_size,
                v_group_size=cache.group_size,
            )
        if self._force_fused and mx.default_device() == mx.gpu:
            return mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask=mask, force_fused=True
            )
        return mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.scale, mask=mask
        )

    def _masked_dense(self, q, k, v, selection, mask, cache, slots, *, padded=False):
        b, _, t, _ = q.shape
        qsa_mask = _boolean_and_external(selection.build_mask(), mask)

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

    def _sparse(self, q, k, v, selection, mask, cache, slots):
        # Flatten the query positions into the batch so SDPA sees only their
        # own gathered keys. Chunking bounds the size of each gather.
        b, h, t, d = q.shape
        indices, valid = selection.indices()
        rows = mx.array(slots if cache is not None else tuple(range(b)), dtype=mx.int32)
        length = indices.shape[-1]
        outputs = []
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
                q[:, :, start:stop].transpose(0, 2, 1, 3).reshape(b * width, h, 1, d)
            )
            output = self._sdpa(
                query, _map_bank(k, gather), _map_bank(v, gather), allowed, cache
            )
            any_allowed = mx.any(
                allowed if allowed.dtype == mx.bool_ else allowed > -mx.inf,
                axis=-1,
                keepdims=True,
            )
            output = mx.where(any_allowed, output, 0)
            outputs.append(output.reshape(b, width, h, d))
        return mx.concatenate(outputs, axis=1).reshape(b, t, h * d)

    def _can_fast_b1(self, x, mask, cache, position_ids, slot_ids, active_mask):
        return (
            x.shape == (1, 1, x.shape[-1])
            and x.dtype == mx.bfloat16
            and mask is None
            and position_ids is None
            and slot_ids is None
            and active_mask is None
            and cache is not None
            and cache.b_slots == 1
            and cache.kv_mode == "bf16"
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
        key_len = pos + 1
        complete = key_len // ratio
        projected = _project(x, self._projections(), self._packed)
        pos_arr = _b1_pos_arr(pos)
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
        if complete > self.indexer.block_topk:
            positions = pos_arr[None]
            selection = self.indexer.select(
                iq,
                cache.pooled_keys[:, :complete],
                positions,
                positions + 1,
                _zero_i32(),
                key_len,
            )
            if key_len <= _MASKED_SDPA_MAX_KEYS:
                output = self._masked_dense(
                    q, cache.k_buf, cache.v_buf, selection, None, cache, (0,)
                )
            else:
                output = self._sparse(
                    q, cache.k_buf, cache.v_buf, selection, None, cache, (0,)
                )
        else:
            output = self._sdpa(
                q,
                cache.k_buf[:, :key_len].transpose(0, 2, 1, 3),
                cache.v_buf[:, :key_len].transpose(0, 2, 1, 3),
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
        fast_b1=False,
    ):
        """Run causal attention. Boolean or additive masks can further restrict it."""
        b, t, _ = x.shape
        if t == 0:
            return x
        if fast_b1 and self._can_fast_b1(
            x, mask, cache, position_ids, slot_ids, active_mask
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

        if active_mask is not None:
            if isinstance(active_mask, mx.array) or len(active_mask) != b:
                raise ValueError("active_mask must contain one host boolean per row")
            active = [i for i, flag in enumerate(active_mask) if flag]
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
                    out[rows] = self(
                        x[rows],
                        submask,
                        cache,
                        subpos,
                        slot_ids=tuple(slots[i] for i in active)
                        if cache is not None
                        else None,
                    )
                return out

        starts = [0] * b if cache is None else [cache.offsets[s] for s in slots]
        padding = [0] * b if cache is None else [cache.left_padding[s] for s in slots]
        key_len = max(starts) + t
        pad = mx.array(padding, dtype=mx.int32)
        columns = mx.array(starts, dtype=mx.int32)[:, None] + _steps(t)
        positions = (
            mx.maximum(columns - pad[:, None], 0)
            if position_ids is None
            else _position_ids(position_ids, b, t)
        )
        if mask is not None:
            mask = mask[..., :key_len]

        projected = _project(x, self._projections(), self._packed)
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
        complete = max(max(a + t - p, 0) // ratio for a, p in zip(starts, padding))
        if cache is not None:
            if cache.compress_ratio != ratio:
                raise ValueError("QSA cache compression ratio differs from the indexer")
            if fast_b1 and not padding[0]:
                cache.append_b1(k, v, ik, self.indexer)
            else:
                cache.append(
                    k,
                    v,
                    ik,
                    position_ids=positions,
                    indexer=self.indexer,
                    slot_ids=slots,
                )
            k, v = cache.k_buf, cache.v_buf
            q = q.astype(cache.dtype)

        indexed_ok = (
            t > 1
            and mask is None
            and self.head_dim == 256
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and not isinstance(k, tuple)
            and q.dtype == k.dtype == v.dtype
            and q.dtype in (mx.bfloat16, mx.float16)
        )
        if complete > self.indexer.block_topk:
            pooled = (
                self.indexer.pool(ik, positions)
                if cache is None
                else cache._select_rows(cache.pooled_keys, slots, complete)
            )
            selection = self.indexer.select(
                iq, pooled, positions, columns + 1, pad, key_len
            )
            if (
                not isinstance(k, tuple)
                and key_len <= _MASKED_SDPA_MAX_KEYS
                and t * key_len <= _MASKED_SDPA_MAX_MASK_ELEMS
            ):
                output = self._masked_dense(
                    q, k, v, selection, mask, cache, slots, padded=any(padding)
                )
            elif indexed_ok:
                output = indexed_prefill(
                    q, k, v, slots, columns + 1, pad, self.scale, selection
                )
            else:
                output = self._sparse(q, k, v, selection, mask, cache, slots)
        else:

            def dense(bank):
                selected = (
                    bank if cache is None else cache._select_rows(bank, slots, key_len)
                )
                return selected.transpose(0, 2, 1, 3)

            if mask is None and not any(padding) and min(starts) == max(starts):
                causal = "causal" if t > 1 else None
            else:
                keys = _steps(key_len)
                valid = (keys >= pad[:, None, None]) & (keys <= columns[..., None])
                causal = _boolean_and_external(valid[:, None], mask)
            output = self._sdpa(
                q, _map_bank(k, dense), _map_bank(v, dense), causal, cache
            )
            if isinstance(causal, mx.array):
                valid = causal if causal.dtype == mx.bool_ else causal > -mx.inf
                output = mx.where(mx.any(valid, axis=-1, keepdims=True), output, 0)
            output = output.transpose(0, 2, 1, 3).reshape(b, t, -1)
        if (
            output.dtype == mx.bfloat16
            and gate.dtype == mx.bfloat16
            and output.size % 4 == 0
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        ):
            return self.o_proj(b1.qsa_gate_b1(output, gate))
        return self.o_proj(output.astype(gate.dtype) * mx.sigmoid(gate))

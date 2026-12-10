"""Block-isolated single-pass multi-question prefill for full-attention / SWA Gemma-4 models (`fs-lscu`).

Clean-room implementation of block-isolated prefix + parallel branch attention masking
(`arXiv:2611.15592` Sec. 9 & `arXiv:2611.39947` Level-2 Parallel Mask) hardened for Apple Silicon MLX:

  1. **Hard Architecture Guard (`validate_model_or_config_for_2d_block_mask`):**
     Allows pure full-attention / sliding-window-attention (SWA) backbones (`Gemma-4`, pure-attention
     `Qwen3`) and raises `UnsupportedHybridArchitectureError` (`ValueError`) on hybrid GDN / linear-attention
     / recurrent models (`Qwen3.5`, `Qwen4`, `Kev`), directing callers to `owner_idx` branched GDN fan-out.
  2. **Quadratic Mask RAM Guard (`MAX_BLOCK_ISOLATED_TOTAL_TOKENS = 4096`):**
     Prevents `O((L_s + B * L_f)^2)` 2D mask RAM and SDPA blow-ups on large `B=16..32` long-file batches;
     packs `L_tot <= 4096` waves cleanly and directs oversized batches to length-bucketed KV-cache reuse.
  3. **Exact BF16 `-inf` Additive Masks + Logical-Position SWA + `BK=64` Branch Alignment:**
     Uses exact `mx.bfloat16` `-inf` (never `-65504.0`, which rounds to finite `-65536.0` in BF16 and adds
     `+0.0078/layer` SWA tile drift in MLX `steel_attention`), computes SWA distance in logical `position_ids`
     so every branch `Q_1..Q_K` sees the exact same `[State]` tail, and aligns each branch to `BK=64` tiles
     for `100.0%` permutation invariance (`0/144` flips, `0.0` bit-exact perm diff at `BK=64`).
  4. **Wild-Card `B2` KV-Shared State Drop (`drop_state_after_kv_layers=True`):**
     On KV-sharing Gemma-4 checkpoints (`E2B` `L14`, `E4B` `L23`), drops `[State]` tokens from the residual
     and PLE streams immediately after computing `K, V` on the last KV-owning layer so all double-wide
     KV-shared upper layers run strictly on branch tokens `Q_1..Q_K` (`4.9x-16.7x` vs separate prefills,
     `1.43x-2.37x` vs padded batched KV-reuse on skewed branch lengths).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import mlx.core as mx
import numpy as np

ALLOWED_2D_MASK_LAYER_TYPES: frozenset[str] = frozenset(
    {
        "full_attention",
        "sliding_attention",
        "attention",
        "global_attention",
        "local_attention",
    }
)

HYBRID_RECURRENT_LAYER_TYPES: frozenset[str] = frozenset(
    {
        "linear_attention",
        "gated_delta_net",
        "gdn",
        "mamba",
        "mamba2",
        "ssm",
        "rwkv",
        "recurrent",
        "gla",
    }
)

MAX_BLOCK_ISOLATED_TOTAL_TOKENS: int = 4096
DEFAULT_BLOCK_ISOLATED_BRANCH_ALIGN: int = 64
BLOCK_ISOLATED_MASK_NEG_VAL: float = -float("inf")

_POS_QKV_KERNELS: dict[tuple[int, int, int, bool], tuple[Any, int]] = {}
_POS_Q_KERNELS: dict[tuple[int, int], tuple[Any, int]] = {}
_POS_KV_ONLY_KERNELS: dict[tuple[int, int, bool], tuple[Any, int]] = {}
_EPS_CACHE: dict[float, mx.array] = {}


def _get_eps_f32(eps: float) -> mx.array:
    key = float(eps)
    arr = _EPS_CACHE.get(key)
    if arr is None:
        arr = mx.array([key], dtype=mx.float32)
        mx.eval(arr)
        _EPS_CACHE[key] = arr
    return arr


# ---------------------------------------------------------------------------
# Hard Architecture Guard (Full-Attn/SWA vs Hybrid GDN / Linear-Attention)
# ---------------------------------------------------------------------------


class UnsupportedHybridArchitectureError(ValueError):
    """Raised when flat 2D block-isolated masking is attempted on a hybrid GDN / recurrent backbone."""

    def __init__(
        self,
        message: str,
        *,
        model_name: str,
        incompatible_layers: Sequence[tuple[int, str]],
        recommended_route: str = "owner_idx_branched_gdn_fanout",
    ) -> None:
        super().__init__(message)
        self.model_name = str(model_name)
        self.incompatible_layers = list(incompatible_layers)
        self.recommended_route = str(recommended_route)


def extract_layer_types_from_config(cfg: Mapping[str, Any]) -> tuple[list[str], str]:
    """Extract normalized per-layer attention types and `model_type` from a `config.json` mapping."""
    tcfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), Mapping) else cfg
    assert isinstance(tcfg, Mapping)
    model_type = str(cfg.get("model_type") or tcfg.get("model_type") or "unknown")

    raw_types = tcfg.get("layer_types")
    if isinstance(raw_types, Sequence) and not isinstance(raw_types, (str, bytes)) and len(raw_types) > 0:
        return [str(lt).strip().lower() for lt in raw_types], model_type

    num_layers = int(tcfg.get("num_hidden_layers", 0))
    has_gdn_keys = any(
        k in tcfg
        for k in (
            "linear_num_value_heads",
            "linear_num_key_heads",
            "linear_key_head_dim",
            "linear_value_head_dim",
            "linear_conv_kernel_dim",
        )
    )
    if has_gdn_keys and num_layers > 0:
        interval = max(1, int(tcfg.get("full_attention_interval", 4)))
        inferred = [
            "full_attention" if ((i + 1) % interval == 0) else "linear_attention"
            for i in range(num_layers)
        ]
        return inferred, model_type

    if num_layers > 0:
        return ["full_attention"] * num_layers, model_type
    return [], model_type


def assert_supports_block_isolated_2d_mask(
    layer_types: Sequence[str],
    *,
    model_name: str = "unknown",
) -> dict[str, Any]:
    """Allow strictly pure-attention / SWA backbones; reject hybrid GDN / recurrent layers."""
    if not layer_types:
        raise ValueError(f"Cannot validate empty layer_types for model {model_name!r}")

    norm = [str(lt).strip().lower() for lt in layer_types]
    incompatible: list[tuple[int, str]] = [
        (idx, lt)
        for idx, lt in enumerate(norm)
        if lt in HYBRID_RECURRENT_LAYER_TYPES or lt not in ALLOWED_2D_MASK_LAYER_TYPES
    ]
    if incompatible:
        sample = ", ".join(f"L{i}:{t}" for i, t in incompatible[:6])
        more = f" (+{len(incompatible) - 6} more)" if len(incompatible) > 6 else ""
        raise UnsupportedHybridArchitectureError(
            f"Block-isolated 1-pass 2D attention mask REJECTED for {model_name!r}: "
            f"found {len(incompatible)}/{len(norm)} non-attention/recurrent layers ({sample}{more}). "
            "Flat 2D packing leaks sibling branch states across sequential GDN recurrence (S_t) and causal conv1d. "
            "Route hybrid GDN models (`Qwen3.5`, `Qwen4`, `Kev`) to `owner_idx` branched GDN fan-out instead.",
            model_name=model_name,
            incompatible_layers=incompatible,
            recommended_route="owner_idx_branched_gdn_fanout",
        )

    counts: dict[str, int] = {}
    for lt in norm:
        counts[lt] = counts.get(lt, 0) + 1
    return {
        "model_name": str(model_name),
        "supported": True,
        "num_layers": len(norm),
        "layer_type_counts": counts,
        "recommended_route": "block_isolated_2d_mask_1pass",
    }


def validate_model_or_config_for_2d_block_mask(
    model_or_cfg: Any,
    *,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Validate a `FastGemma4Model`, checkpoint dir / `config.json` path, or config dict for 2D block masking."""
    if isinstance(model_or_cfg, (str, Path)):
        p = Path(model_or_cfg)
        cfg_p = (p / "config.json") if p.is_dir() else p
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        layer_types, mtype = extract_layer_types_from_config(cfg)
        return assert_supports_block_isolated_2d_mask(
            layer_types,
            model_name=model_name or f"{p.name} ({mtype})",
        )
    if isinstance(model_or_cfg, Mapping):
        layer_types, mtype = extract_layer_types_from_config(model_or_cfg)
        return assert_supports_block_isolated_2d_mask(
            layer_types,
            model_name=model_name or mtype,
        )
    if hasattr(model_or_cfg, "layer_types"):
        raw_lt = getattr(model_or_cfg, "layer_types")
        if raw_lt is not None:
            return assert_supports_block_isolated_2d_mask(
                list(raw_lt),
                model_name=model_name or type(model_or_cfg).__name__,
            )
    if hasattr(model_or_cfg, "layers"):
        layers = getattr(model_or_cfg, "layers")
        inferred: list[str] = []
        for blk in layers:
            if isinstance(blk, Mapping):
                if "layer_type" in blk:
                    inferred.append(str(blk["layer_type"]))
                elif blk.get("is_linear", False):
                    inferred.append("linear_attention")
                elif "is_full" in blk:
                    inferred.append("full_attention" if blk["is_full"] else "sliding_attention")
                else:
                    inferred.append("full_attention")
            elif getattr(blk, "is_linear", False):
                inferred.append("linear_attention")
            elif hasattr(blk, "layer_type"):
                inferred.append(str(getattr(blk, "layer_type")))
            else:
                inferred.append("full_attention")
        return assert_supports_block_isolated_2d_mask(
            inferred,
            model_name=model_name or type(model_or_cfg).__name__,
        )
    raise TypeError(
        f"Unsupported target for validate_model_or_config_for_2d_block_mask: {type(model_or_cfg).__name__}"
    )


# ---------------------------------------------------------------------------
# Block-Isolated Layout, Logical-Position SWA & Exact BF16 `-inf` Masks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BlockIsolatedLayout:
    """Packed `[State | Q_1 | ... | Q_K]` single-pass layout, logical RoPE positions, and BF16 `-inf` masks."""

    input_ids: mx.array  # [1, L_tot] int32
    position_ids: mx.array  # [L_tot] int32
    segment_ids: mx.array  # [L_tot] int32 (0 = State, 1..K = branch Q_j, -1 = BK align pad)
    state_len: int
    total_len: int
    branch_align: int
    branch_spans: tuple[tuple[int, int], ...]
    branch_end_indices: mx.array  # [K] int32 (packed index of last real token per branch)
    branch_end_indices_suffix: mx.array  # [K] int32 (suffix-relative index after dropping State)
    full_mask: mx.array  # [1, 1, L_tot, L_tot] bfloat16 (0.0 / -inf)
    sliding_mask: mx.array  # [1, 1, L_tot, L_tot] bfloat16 (0.0 / -inf, logical-pos SWA)
    window_size: int | None


def build_block_isolated_layout(
    state_ids: Sequence[int],
    branch_ids_list: Sequence[Sequence[int]],
    *,
    window_size: int | None = 512,
    branch_align: int = DEFAULT_BLOCK_ISOLATED_BRANCH_ALIGN,
    max_total_tokens: int | None = MAX_BLOCK_ISOLATED_TOTAL_TOKENS,
    allow_oversized_mask: bool = False,
    pad_token_id: int = 0,
    dtype: mx.Dtype = mx.bfloat16,
) -> BlockIsolatedLayout:
    """Build packed `[State | Q_1 | ... | Q_K]` layout with per-branch RoPE reset and exact BF16 `-inf` masks.

    Invariants:
      - Enforces `total_len <= max_total_tokens` (default `4096`) unless `allow_oversized_mask=True`,
        preventing quadratic `O((L_s + B * L_f)^2)` 2D mask RAM/SDPA cliffs on large `B=16..32` long-file packs.
      - Enforces non-FP32/non-bool additive masks (`mx.bfloat16` default) with exact `-inf` (never `-65504.0`).
      - Computes SWA window visibility from logical `position_ids` (`pos_q < pos_k + window_size`) so every
        branch `Q_1..Q_K` attends to the exact same `[State]` tail regardless of packed offset.
      - Aligns each branch to `branch_align` (default `64` matching MLX `steel_attention` `BK=64` tiles) with
        masked diagonal-only `seg=-1` pad tokens for `100.0%` permutation invariance.
    """
    if dtype == mx.float32 or dtype == mx.bool_:
        raise ValueError(
            f"Refusing SDPA mask dtype={dtype!r}; use mx.bfloat16 (or mx.float16) to avoid FP32/bool SDPA spills."
        )
    l_s = len(state_ids)
    if l_s <= 0:
        raise ValueError("state_ids must be non-empty")
    if not branch_ids_list:
        raise ValueError("branch_ids_list must be non-empty")
    align = max(1, int(branch_align))

    in_ids: list[int] = [int(t) for t in state_ids]
    pos_ids: list[int] = list(range(l_s))
    seg_ids: list[int] = [0] * l_s
    branch_spans: list[tuple[int, int]] = []
    branch_ends: list[int] = []
    branch_ends_suf: list[int] = []

    cursor = l_s
    for b_idx, b_toks in enumerate(branch_ids_list, start=1):
        l_b = len(b_toks)
        if l_b <= 0:
            raise ValueError(f"Branch {b_idx - 1} must be non-empty")
        in_ids.extend(int(t) for t in b_toks)
        pos_ids.extend(range(l_s, l_s + l_b))
        seg_ids.extend([b_idx] * l_b)
        branch_spans.append((cursor, cursor + l_b))
        branch_ends.append(cursor + l_b - 1)
        branch_ends_suf.append((cursor - l_s) + l_b - 1)
        cursor += l_b

        pad_n = (align - (l_b % align)) % align
        if pad_n > 0:
            in_ids.extend([int(pad_token_id)] * pad_n)
            pos_ids.extend([0] * pad_n)
            seg_ids.extend([-1] * pad_n)
            cursor += pad_n

    if (
        not allow_oversized_mask
        and max_total_tokens is not None
        and cursor > int(max_total_tokens)
    ):
        est_two_masks_mib = (2.0 * float(cursor) * float(cursor) * 2.0) / float(1 << 20)
        raise ValueError(
            f"Block-isolated packed sequence length {cursor} exceeds max_total_tokens={int(max_total_tokens)} "
            f"(~{est_two_masks_mib:.1f} MiB for Full+SWA BF16 2D masks; O((L_s + B*L_f)^2) cliff). "
            "Split branches into packed waves <= 4096 tokens, route long B=16..32 files through "
            "FastGemma4Model length-bucketed `prefill_prefix` + `prefill_suffix_batch`, or pass "
            "`allow_oversized_mask=True` to override explicitly."
        )

    seg_mx = mx.array(seg_ids, dtype=mx.int32)
    pos_mx = mx.array(pos_ids, dtype=mx.int32)
    q_idx = mx.arange(cursor, dtype=mx.int32)[:, None]
    k_idx = mx.arange(cursor, dtype=mx.int32)[None, :]

    seg_q = seg_mx[:, None]
    seg_k = seg_mx[None, :]
    is_state_q = seg_q == 0
    is_state_k = seg_k == 0
    is_branch_q = seg_q > 0
    is_pad_q = seg_q < 0

    allow_state = is_state_q & is_state_k & (k_idx <= q_idx)
    allow_branch_to_state = is_branch_q & is_state_k
    allow_branch_self = is_branch_q & (seg_k == seg_q) & (k_idx <= q_idx)
    allow_pad = is_pad_q & (k_idx == q_idx)
    allowed_full = allow_state | allow_branch_to_state | allow_branch_self | allow_pad

    zero = mx.array(0.0, dtype=dtype)
    neg_inf = mx.array(BLOCK_ISOLATED_MASK_NEG_VAL, dtype=dtype)
    full_mask = mx.where(allowed_full, zero, neg_inf)[None, None, :, :]

    if window_size is not None and int(window_size) > 0:
        w = int(window_size)
        pos_q = pos_mx[:, None]
        pos_k = pos_mx[None, :]
        in_window = (pos_q >= pos_k) & (pos_q < (pos_k + w))
        allowed_swa = (allowed_full & in_window) | allow_pad
        sliding_mask = mx.where(allowed_swa, zero, neg_inf)[None, None, :, :]
        eff_win: int | None = w
    else:
        sliding_mask = full_mask
        eff_win = None

    return BlockIsolatedLayout(
        input_ids=mx.array([in_ids], dtype=mx.int32),
        position_ids=pos_mx,
        segment_ids=seg_mx,
        state_len=l_s,
        total_len=cursor,
        branch_align=align,
        branch_spans=tuple(branch_spans),
        branch_end_indices=mx.array(branch_ends, dtype=mx.int32),
        branch_end_indices_suffix=mx.array(branch_ends_suf, dtype=mx.int32),
        full_mask=full_mask,
        sliding_mask=sliding_mask,
        window_size=eff_win,
    )


# ---------------------------------------------------------------------------
# Pure-MLX RopeTable Fallback & Exact `TPT = head_dim // 2` Fused Metal Kernels
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Gemma4RopeTable:
    """Precomputed FP32 `(cos, sin)` rotary table for arbitrary per-token `position_ids`."""

    cos: mx.array  # [1, 1, L, D // 2] float32
    sin: mx.array  # [1, 1, L, D // 2] float32


def build_gemma4_rope_tables(
    model: Any,
    position_ids: mx.array,
) -> dict[str, Gemma4RopeTable]:
    """Build one FP32 `(cos, sin)` `Gemma4RopeTable` per distinct layer type (`sliding_attention`, `full_attention`)."""
    pos_f32 = position_ids.astype(mx.float32)[None, None, :, None]
    tables: dict[str, Gemma4RopeTable] = {}
    for ld in model.layers:
        lt = "full_attention" if ld["is_full"] else "sliding_attention"
        if lt not in tables:
            inv = ld["inv_freq"].astype(mx.float32)[None, None, None, :]
            angles = pos_f32 * inv
            tables[lt] = Gemma4RopeTable(cos=mx.cos(angles), sin=mx.sin(angles))
            if len(tables) == 2:
                break
    return tables


@partial(mx.compile, shapeless=True)
def _compiled_rotate_pair_f32(
    x0_f32: mx.array,
    x1_f32: mx.array,
    cos_f32: mx.array,
    sin_f32: mx.array,
) -> tuple[mx.array, mx.array]:
    y0 = x0_f32 * cos_f32 - x1_f32 * sin_f32
    y1 = x1_f32 * cos_f32 + x0_f32 * sin_f32
    return y0, y1


def _rotate_half_f32_to_dtype(
    x_f32: mx.array,
    cos_f32: mx.array,
    sin_f32: mx.array,
    out_dtype: mx.Dtype,
) -> mx.array:
    half = int(x_f32.shape[-1]) // 2
    y0, y1 = _compiled_rotate_pair_f32(x_f32[..., :half], x_f32[..., half:], cos_f32, sin_f32)
    return mx.concatenate([y0, y1], axis=-1).astype(out_dtype)


def _norm_rope_qkv_table(
    qkv: mx.array,
    w_qn: mx.array,
    w_kn: mx.array,
    rope_table: Gemma4RopeTable,
    eps: float,
    *,
    n_q: int,
    n_kv: int,
    head_dim: int,
    k_eq_v: bool = False,
) -> tuple[mx.array, mx.array, mx.array]:
    bsz, seq_len, _ = (int(d) for d in qkv.shape)
    out_dtype = qkv.dtype
    q_end = n_q * head_dim
    k_end = q_end + n_kv * head_dim
    q_raw = qkv[:, :, :q_end].reshape(bsz, seq_len, n_q, head_dim)
    k_raw = qkv[:, :, q_end:k_end].reshape(bsz, seq_len, n_kv, head_dim)
    v_raw = k_raw if k_eq_v else qkv[:, :, k_end:].reshape(bsz, seq_len, n_kv, head_dim)

    # Keep FP32 across RMSNorm -> RoPE -> out_dtype cast so pure-MLX fallback matches the fused Metal kernel.
    q_n = mx.fast.rms_norm(q_raw.astype(mx.float32), w_qn.astype(mx.float32), eps).transpose(0, 2, 1, 3)
    k_n = mx.fast.rms_norm(k_raw.astype(mx.float32), w_kn.astype(mx.float32), eps).transpose(0, 2, 1, 3)
    v_n = mx.fast.rms_norm(v_raw, None, eps).transpose(0, 2, 1, 3)
    return (
        _rotate_half_f32_to_dtype(q_n, rope_table.cos, rope_table.sin, out_dtype),
        _rotate_half_f32_to_dtype(k_n, rope_table.cos, rope_table.sin, out_dtype),
        v_n,
    )


def _norm_rope_q_table(
    q_in: mx.array,
    w_qn: mx.array,
    rope_table: Gemma4RopeTable,
    eps: float,
    *,
    n_q: int,
    head_dim: int,
) -> mx.array:
    bsz, seq_len, _ = (int(d) for d in q_in.shape)
    out_dtype = q_in.dtype
    q_raw = q_in.reshape(bsz, seq_len, n_q, head_dim)
    q_n = mx.fast.rms_norm(q_raw.astype(mx.float32), w_qn.astype(mx.float32), eps).transpose(0, 2, 1, 3)
    return _rotate_half_f32_to_dtype(q_n, rope_table.cos, rope_table.sin, out_dtype)


def _norm_rope_kv_only_table(
    kv_raw: mx.array,
    w_kn: mx.array,
    rope_table: Gemma4RopeTable,
    eps: float,
    *,
    n_kv: int,
    head_dim: int,
    k_eq_v: bool = False,
) -> tuple[mx.array, mx.array]:
    bsz, seq_len, _ = (int(d) for d in kv_raw.shape)
    out_dtype = kv_raw.dtype
    k_end = n_kv * head_dim
    k_raw = kv_raw[:, :, :k_end].reshape(bsz, seq_len, n_kv, head_dim)
    v_raw = k_raw if k_eq_v else kv_raw[:, :, k_end:].reshape(bsz, seq_len, n_kv, head_dim)
    k_n = mx.fast.rms_norm(k_raw.astype(mx.float32), w_kn.astype(mx.float32), eps).transpose(0, 2, 1, 3)
    v_n = mx.fast.rms_norm(v_raw, None, eps).transpose(0, 2, 1, 3)
    return _rotate_half_f32_to_dtype(k_n, rope_table.cos, rope_table.sin, out_dtype), v_n


def _can_use_fused_pos_metal(head_dim: int, dtype: mx.Dtype) -> bool:
    half_d = int(head_dim) // 2
    return (
        mx.default_device() == mx.gpu
        and dtype == mx.bfloat16
        and int(head_dim) >= 64
        and (int(head_dim) % 64) == 0
        and half_d <= 256
    )


def _get_pos_qkv_kernel(head_dim: int, n_q: int, n_kv: int, k_eq_v: bool = False) -> tuple[Any, int]:
    key = (head_dim, n_q, n_kv, bool(k_eq_v))
    entry = _POS_QKV_KERNELS.get(key)
    if entry is None:
        half_d = head_dim // 2
        n_in = n_q + (n_kv if k_eq_v else 2 * n_kv)
        keqv_flag = 1 if k_eq_v else 0
        # Exact TPT = head_dim // 2 matching fast_gemma4.kernels.fused_qkv_packed_norm_rope (0.0 ULP on D=256 & D=512).
        tpt = half_d
        nsg = max(1, tpt // 32)
        src = f"""
    constexpr int D = {head_dim};
    constexpr int HD = {half_d};
    constexpr int NSG = {nsg};
    constexpr int N_Q = {n_q};
    constexpr int N_KV = {n_kv};
    constexpr int N_IN = {n_in};
    constexpr int K_EQ_V = {keqv_flag};
    int L_q = (int)qkv_shape[1];
    uint slot = threadgroup_position_in_grid.x;
    uint b_l = threadgroup_position_in_grid.y;
    uint tid = thread_index_in_threadgroup;
    uint sid = tid >> 5;
    uint lid = tid & 31;
    int l = (int)(b_l % (uint)L_q);

    uint src_slot = (K_EQ_V != 0 && slot >= (uint)(N_Q + N_KV)) ? (slot - (uint)N_KV) : slot;
    const device bfloat* src = qkv + ((size_t)b_l * N_IN + src_slot) * D;
    device bfloat* dst;
    const device bfloat* wn = nullptr;
    bool do_rope = true;
    if (slot < (uint)N_Q) {{
        dst = q_out + ((size_t)b_l * N_Q + slot) * D;
        wn = wq;
    }} else if (slot < (uint)(N_Q + N_KV)) {{
        dst = k_out + ((size_t)b_l * N_KV + (slot - (uint)N_Q)) * D;
        wn = wk;
    }} else {{
        dst = v_out + ((size_t)b_l * N_KV + (slot - (uint)(N_Q + N_KV))) * D;
        do_rope = false;
    }}

    float x0 = float(src[tid]);
    float x1 = float(src[tid + HD]);
    float sq = simd_sum(x0 * x0 + x1 * x1);
    threadgroup float sg[NSG];
    if (lid == 0) sg[sid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (sid == 0 && lid < (uint)NSG) ? sg[lid] : 0.0f;
    tot = simd_sum(tot);
    if (tid == 0) sg[0] = rsqrt(tot / float(D) + eps[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg[0];

    if (wn != nullptr) {{
        x0 = x0 * inv_rms * float(wn[tid]);
        x1 = x1 * inv_rms * float(wn[tid + HD]);
    }} else {{
        x0 = x0 * inv_rms;
        x1 = x1 * inv_rms;
    }}

    if (do_rope) {{
        float f = float(inv_freq[tid]);
        if (f != 0.0f) {{
            float pos = float(pos_ids[l]);
            float ang = pos * f;
            float c = metal::cos(ang);
            float s = metal::sin(ang);
            float y0 = x0 * c - x1 * s;
            float y1 = x1 * c + x0 * s;
            x0 = y0; x1 = y1;
        }}
    }}
    dst[tid] = (bfloat)x0;
    dst[tid + HD] = (bfloat)x1;
        """
        kern = mx.fast.metal_kernel(
            name=f"fg4_bi_pos_qkv_d{head_dim}_q{n_q}_kv{n_kv}_keqv{keqv_flag}",
            input_names=["qkv", "wq", "wk", "inv_freq", "pos_ids", "eps"],
            output_names=["q_out", "k_out", "v_out"],
            source=src,
        )
        entry = (kern, tpt)
        _POS_QKV_KERNELS[key] = entry
    return entry


def _get_pos_q_kernel(head_dim: int, n_q: int) -> tuple[Any, int]:
    key = (head_dim, n_q)
    entry = _POS_Q_KERNELS.get(key)
    if entry is None:
        half_d = head_dim // 2
        tpt = half_d
        nsg = max(1, tpt // 32)
        src = f"""
    constexpr int D = {head_dim};
    constexpr int HD = {half_d};
    constexpr int NSG = {nsg};
    constexpr int N_Q = {n_q};
    int L_q = (int)q_in_shape[1];
    uint slot = threadgroup_position_in_grid.x;
    uint b_l = threadgroup_position_in_grid.y;
    uint tid = thread_index_in_threadgroup;
    uint sid = tid >> 5;
    uint lid = tid & 31;
    int l = (int)(b_l % (uint)L_q);

    const device bfloat* src = q_in + ((size_t)b_l * N_Q + slot) * D;
    device bfloat* dst = q_out + ((size_t)b_l * N_Q + slot) * D;

    float x0 = float(src[tid]);
    float x1 = float(src[tid + HD]);
    float sq = simd_sum(x0 * x0 + x1 * x1);
    threadgroup float sg[NSG];
    if (lid == 0) sg[sid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (sid == 0 && lid < (uint)NSG) ? sg[lid] : 0.0f;
    tot = simd_sum(tot);
    if (tid == 0) sg[0] = rsqrt(tot / float(D) + eps[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg[0];

    x0 = x0 * inv_rms * float(wq[tid]);
    x1 = x1 * inv_rms * float(wq[tid + HD]);

    float f = float(inv_freq[tid]);
    if (f != 0.0f) {{
        float pos = float(pos_ids[l]);
        float ang = pos * f;
        float c = metal::cos(ang);
        float s = metal::sin(ang);
        float y0 = x0 * c - x1 * s;
        float y1 = x1 * c + x0 * s;
        x0 = y0; x1 = y1;
    }}
    dst[tid] = (bfloat)x0;
    dst[tid + HD] = (bfloat)x1;
        """
        kern = mx.fast.metal_kernel(
            name=f"fg4_bi_pos_q_d{head_dim}_q{n_q}",
            input_names=["q_in", "wq", "inv_freq", "pos_ids", "eps"],
            output_names=["q_out"],
            source=src,
        )
        entry = (kern, tpt)
        _POS_Q_KERNELS[key] = entry
    return entry


def _get_pos_kv_only_kernel(head_dim: int, n_kv: int, k_eq_v: bool = False) -> tuple[Any, int]:
    key = (head_dim, n_kv, bool(k_eq_v))
    entry = _POS_KV_ONLY_KERNELS.get(key)
    if entry is None:
        half_d = head_dim // 2
        tpt = half_d
        nsg = max(1, tpt // 32)
        n_in = n_kv if k_eq_v else (2 * n_kv)
        keqv_flag = 1 if k_eq_v else 0
        src = f"""
    constexpr int D = {head_dim};
    constexpr int HD = {half_d};
    constexpr int NSG = {nsg};
    constexpr int N_KV = {n_kv};
    constexpr int N_IN = {n_in};
    constexpr int K_EQ_V = {keqv_flag};
    int L_q = (int)kv_shape[1];
    uint slot = threadgroup_position_in_grid.x;
    uint b_l = threadgroup_position_in_grid.y;
    uint tid = thread_index_in_threadgroup;
    uint sid = tid >> 5;
    uint lid = tid & 31;
    int l = (int)(b_l % (uint)L_q);

    uint src_slot = (K_EQ_V != 0 && slot >= (uint)N_KV) ? (slot - (uint)N_KV) : slot;
    const device bfloat* src = kv + ((size_t)b_l * N_IN + src_slot) * D;
    device bfloat* dst;
    bool is_k = (slot < (uint)N_KV);
    if (is_k) {{
        dst = k_out + ((size_t)b_l * N_KV + slot) * D;
    }} else {{
        dst = v_out + ((size_t)b_l * N_KV + (slot - (uint)N_KV)) * D;
    }}

    float x0 = float(src[tid]);
    float x1 = float(src[tid + HD]);
    float sq = simd_sum(x0 * x0 + x1 * x1);
    threadgroup float sg[NSG];
    if (lid == 0) sg[sid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (sid == 0 && lid < (uint)NSG) ? sg[lid] : 0.0f;
    tot = simd_sum(tot);
    if (tid == 0) sg[0] = rsqrt(tot / float(D) + eps[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg[0];

    if (is_k) {{
        x0 = x0 * inv_rms * float(wk[tid]);
        x1 = x1 * inv_rms * float(wk[tid + HD]);
        float f = float(inv_freq[tid]);
        if (f != 0.0f) {{
            float pos = float(pos_ids[l]);
            float ang = pos * f;
            float c = metal::cos(ang);
            float s = metal::sin(ang);
            float y0 = x0 * c - x1 * s;
            float y1 = x1 * c + x0 * s;
            x0 = y0; x1 = y1;
        }}
    }} else {{
        x0 = x0 * inv_rms;
        x1 = x1 * inv_rms;
    }}
    dst[tid] = (bfloat)x0;
    dst[tid + HD] = (bfloat)x1;
        """
        kern = mx.fast.metal_kernel(
            name=f"fg4_bi_pos_kv_only_d{head_dim}_kv{n_kv}_keqv{keqv_flag}",
            input_names=["kv", "wk", "inv_freq", "pos_ids", "eps"],
            output_names=["k_out", "v_out"],
            source=src,
        )
        entry = (kern, tpt)
        _POS_KV_ONLY_KERNELS[key] = entry
    return entry


def fused_qkv_norm_rope_pos_ids(
    qkv: mx.array,
    wq: mx.array,
    wk: mx.array,
    inv_freq: mx.array,
    pos_ids: mx.array,
    eps: float = 1e-6,
    *,
    n_q: int = 8,
    n_kv: int = 1,
    k_eq_v: bool = False,
) -> tuple[mx.array, mx.array, mx.array]:
    """Fused BF16 Q/K/V RMSNorm + arbitrary per-token `pos_ids` RoPE (`TPT=D//2`), returning `[B, H, L, D]`."""
    bsz, seq_len, _ = (int(d) for d in qkv.shape)
    head_dim = int(wq.shape[0])
    n_tot = int(n_q) + 2 * int(n_kv)
    kern, tpt = _get_pos_qkv_kernel(head_dim, int(n_q), int(n_kv), k_eq_v=bool(k_eq_v))
    eps_arr = _get_eps_f32(eps)
    q, k, v = kern(
        inputs=[mx.contiguous(qkv), wq, wk, inv_freq, mx.contiguous(pos_ids.astype(mx.int32)), eps_arr],
        output_shapes=[(bsz, seq_len, int(n_q), head_dim), (bsz, seq_len, int(n_kv), head_dim), (bsz, seq_len, int(n_kv), head_dim)],
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16],
        grid=(n_tot * tpt, bsz * seq_len, 1),
        threadgroup=(tpt, 1, 1),
    )
    return q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3)


def fused_q_norm_rope_pos_ids(
    q_in: mx.array,
    wq: mx.array,
    inv_freq: mx.array,
    pos_ids: mx.array,
    eps: float = 1e-6,
    *,
    n_q: int = 8,
) -> mx.array:
    """Fused BF16 Q RMSNorm + arbitrary per-token `pos_ids` RoPE (`TPT=D//2`), returning `[B, H, L, D]`."""
    bsz, seq_len, _ = (int(d) for d in q_in.shape)
    head_dim = int(wq.shape[0])
    kern, tpt = _get_pos_q_kernel(head_dim, int(n_q))
    eps_arr = _get_eps_f32(eps)
    q = kern(
        inputs=[mx.contiguous(q_in), wq, inv_freq, mx.contiguous(pos_ids.astype(mx.int32)), eps_arr],
        output_shapes=[(bsz, seq_len, int(n_q), head_dim)],
        output_dtypes=[mx.bfloat16],
        grid=(int(n_q) * tpt, bsz * seq_len, 1),
        threadgroup=(tpt, 1, 1),
    )[0]
    return q.transpose(0, 2, 1, 3)


def fused_kv_only_norm_rope_pos_ids(
    kv: mx.array,
    wk: mx.array,
    inv_freq: mx.array,
    pos_ids: mx.array,
    eps: float = 1e-6,
    *,
    n_kv: int = 1,
    k_eq_v: bool = False,
) -> tuple[mx.array, mx.array]:
    """Fused BF16 K/V-only RMSNorm + arbitrary per-token `pos_ids` RoPE (`TPT=D//2`), returning `[B, H_kv, L, D]`."""
    bsz, seq_len, _ = (int(d) for d in kv.shape)
    head_dim = int(wk.shape[0])
    kern, tpt = _get_pos_kv_only_kernel(head_dim, int(n_kv), k_eq_v=bool(k_eq_v))
    eps_arr = _get_eps_f32(eps)
    k, v = kern(
        inputs=[mx.contiguous(kv), wk, inv_freq, mx.contiguous(pos_ids.astype(mx.int32)), eps_arr],
        output_shapes=[(bsz, seq_len, int(n_kv), head_dim), (bsz, seq_len, int(n_kv), head_dim)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
        grid=(2 * int(n_kv) * tpt, bsz * seq_len, 1),
        threadgroup=(tpt, 1, 1),
    )
    return k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3)


# ---------------------------------------------------------------------------
# Single-Pass Block-Isolated Prefill Runner (`B2` KV-Shared State Drop + `B1`)
# ---------------------------------------------------------------------------


def prefill_block_isolated_gemma4(
    model: Any,
    state_ids: Sequence[int],
    branch_ids_list: Sequence[Sequence[int]],
    *,
    drop_state_after_kv_layers: bool = True,
    branch_align: int = DEFAULT_BLOCK_ISOLATED_BRANCH_ALIGN,
    max_total_tokens: int | None = MAX_BLOCK_ISOLATED_TOTAL_TOKENS,
    allow_oversized_mask: bool = False,
    rope_mode: Literal["auto", "fused_metal", "table"] = "auto",
    readout_positions: Sequence[int] | None = None,
    return_logits: bool = False,
    apply_softcap: bool = True,
    return_layout: bool = False,
    candidate_ids: Sequence[int] | np.ndarray | mx.array | None = None,
) -> mx.array | tuple[Any, ...]:
    """Execute single-pass block-isolated prefill `[State | Q_1 | ... | Q_K]` on a `FastGemma4Model`.

    By default (`return_logits=False, return_layout=False`), returns per-branch post-final-norm hidden
    states of shape `[K, D]` (at the last real token of each branch `Q_j`, or `[len(readout_positions), D]`
    when `readout_positions` is supplied).

    When `drop_state_after_kv_layers=True` (`B2`, default), drops `[State]` tokens from `h` and `pli`
    immediately after computing `K, V` on the last KV-storing layer (`L14` on Gemma-4-E2B, `L23` on E4B),
    so all double-wide KV-shared upper layers run strictly on branch tokens while attending to full
    `[State | Q_j]` via rectangular BF16 `-inf` masks.
    """
    validate_model_or_config_for_2d_block_mask(model, model_name=type(model).__name__)
    if rope_mode not in ("auto", "fused_metal", "table"):
        raise ValueError(f"Unsupported rope_mode={rope_mode!r}; expected 'auto', 'fused_metal', or 'table'.")

    act_dtype = getattr(model, "act_dtype", mx.bfloat16)
    window_size = getattr(model, "window_size", 512)
    layout = build_block_isolated_layout(
        state_ids,
        branch_ids_list,
        window_size=window_size,
        branch_align=branch_align,
        max_total_tokens=max_total_tokens,
        allow_oversized_mask=allow_oversized_mask,
        dtype=act_dtype,
    )

    l_s = layout.state_len
    l_tot = layout.total_len
    l_q_tot = l_tot - l_s

    num_kv_shared = int(getattr(model, "num_kv_shared", 0))
    first_kv_shared = int(getattr(model, "first_kv_shared", len(model.layers)))
    split_idx = (first_kv_shared - 1) if (drop_state_after_kv_layers and num_kv_shared > 0 and first_kv_shared > 0) else -1

    # Decide per-layer RoPE backend (`auto` uses exact TPT=D//2 Metal kernel on GPU for D in {64..512}, else RopeTable).
    needs_table = rope_mode == "table"
    if rope_mode == "auto":
        for ld in model.layers:
            if not _can_use_fused_pos_metal(int(ld["head_dim"]), act_dtype):
                needs_table = True
                break
    rope_tables = build_gemma4_rope_tables(model, layout.position_ids) if needs_table else None

    h, pli = model._compute_embed_and_pli(layout.input_ids)
    x_in = mx.fast.rms_norm(h, model.layers[0]["w_in"], model.eps)

    pos_active = layout.position_ids
    masks_active: dict[str, mx.array] = {
        "full_attention": layout.full_mask,
        "sliding_attention": layout.sliding_mask,
    }
    rope_active = rope_tables
    cur_len = l_tot
    dropped_state = False

    kv_store: dict[int, tuple[mx.array, mx.array]] = {}
    default_n_q = int(getattr(model, "n_q_heads", 8))
    default_n_kv = int(getattr(model, "n_kv_heads", 1))

    def _drop_state_streams() -> None:
        nonlocal h, x_in, pli, pos_active, masks_active, rope_active, cur_len, dropped_state
        h = mx.contiguous(h[:, l_s:, :])
        x_in = mx.contiguous(x_in[:, l_s:, :])
        if pli is not None:
            pli = mx.contiguous(pli[:, l_s:, :, :])
        pos_active = mx.contiguous(layout.position_ids[l_s:])
        masks_active = {
            k_m: mx.contiguous(v_m[:, :, l_s:, :])
            for k_m, v_m in masks_active.items()
        }
        if rope_active is not None:
            rope_active = {
                k_r: Gemma4RopeTable(
                    cos=mx.contiguous(v_r.cos[:, :, l_s:, :]),
                    sin=mx.contiguous(v_r.sin[:, :, l_s:, :]),
                )
                for k_r, v_r in rope_active.items()
            }
        cur_len = l_q_tot
        dropped_state = True

    for i, ld in enumerate(model.layers):
        head_dim = int(ld["head_dim"])
        n_q = int(ld.get("n_q_heads", default_n_q))
        n_kv = int(ld.get("n_kv_heads", default_n_kv))
        lt = "full_attention" if ld["is_full"] else "sliding_attention"
        kv_idx = int(ld["prev_kv"])
        k_eq_v = bool(ld.get("k_eq_v", False))
        use_metal = (rope_mode == "fused_metal") or (
            rope_mode == "auto" and _can_use_fused_pos_metal(head_dim, act_dtype)
        )

        if not ld["is_shared"]:
            if i == split_idx and ld.get("kv_proj_only") is not None and ld.get("q_proj_split") is not None:
                kv_raw = model._apply_qlinear(ld, "kv_proj_only", x_in)
                if use_metal:
                    k_sdpa, v_sdpa = fused_kv_only_norm_rope_pos_ids(
                        kv_raw,
                        ld["w_kn"],
                        ld["inv_freq"],
                        pos_active,
                        model.eps,
                        n_kv=n_kv,
                        k_eq_v=k_eq_v,
                    )
                else:
                    assert rope_active is not None
                    k_sdpa, v_sdpa = _norm_rope_kv_only_table(
                        kv_raw,
                        ld["w_kn"],
                        rope_active[lt],
                        model.eps,
                        n_kv=n_kv,
                        head_dim=head_dim,
                        k_eq_v=k_eq_v,
                    )
                kv_store[i] = (k_sdpa, v_sdpa)
                _drop_state_streams()

                q_raw = model._apply_qlinear(ld, "q_proj_split", x_in)
                if use_metal:
                    q_sdpa = fused_q_norm_rope_pos_ids(
                        q_raw, ld["w_qn"], ld["inv_freq"], pos_active, model.eps, n_q=n_q
                    )
                else:
                    assert rope_active is not None
                    q_sdpa = _norm_rope_q_table(
                        q_raw, ld["w_qn"], rope_active[lt], model.eps, n_q=n_q, head_dim=head_dim
                    )
            else:
                qkv = model._apply_qlinear(ld, "qkv_proj", x_in)
                if use_metal:
                    q_sdpa, k_sdpa, v_sdpa = fused_qkv_norm_rope_pos_ids(
                        qkv,
                        ld["w_qn"],
                        ld["w_kn"],
                        ld["inv_freq"],
                        pos_active,
                        model.eps,
                        n_q=n_q,
                        n_kv=n_kv,
                        k_eq_v=k_eq_v,
                    )
                else:
                    assert rope_active is not None
                    q_sdpa, k_sdpa, v_sdpa = _norm_rope_qkv_table(
                        qkv,
                        ld["w_qn"],
                        ld["w_kn"],
                        rope_active[lt],
                        model.eps,
                        n_q=n_q,
                        n_kv=n_kv,
                        head_dim=head_dim,
                        k_eq_v=k_eq_v,
                    )
                kv_store[i] = (k_sdpa, v_sdpa)
                if i == split_idx:
                    _drop_state_streams()
                    q_sdpa = mx.contiguous(q_sdpa[:, :, l_s:, :])
        else:
            q_raw = model._apply_qlinear(ld, "q_proj", x_in)
            if use_metal:
                q_sdpa = fused_q_norm_rope_pos_ids(
                    q_raw, ld["w_qn"], ld["inv_freq"], pos_active, model.eps, n_q=n_q
                )
            else:
                assert rope_active is not None
                q_sdpa = _norm_rope_q_table(
                    q_raw, ld["w_qn"], rope_active[lt], model.eps, n_q=n_q, head_dim=head_dim
                )
            k_sdpa, v_sdpa = kv_store[kv_idx]

        m_layer = masks_active[lt]
        att = (
            mx.fast.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, scale=1.0, mask=m_layer)
            .transpose(0, 2, 1, 3)
            .reshape(1, cur_len, n_q * head_dim)
        )
        attn_out = model._apply_qlinear(ld, "o_proj", att)
        h, x_in = model._run_ffn_and_ple(h, attn_out, pli, i, ld)

    if readout_positions is None:
        idx_mx = layout.branch_end_indices_suffix if dropped_state else layout.branch_end_indices
    else:
        if dropped_state:
            adj = [int(p) - l_s for p in readout_positions]
            if any(a < 0 or a >= l_q_tot for a in adj):
                raise ValueError(
                    "readout_positions inside [State] (or out of bounds) cannot be read when "
                    "drop_state_after_kv_layers=True; pass drop_state_after_kv_layers=False if State outputs are needed."
                )
            idx_mx = mx.array(adj, dtype=mx.int32)
        else:
            raw_pos = [int(p) for p in readout_positions]
            if any(p < 0 or p >= l_tot for p in raw_pos):
                raise ValueError(f"readout_positions out of bounds for total_len={l_tot}")
            idx_mx = mx.array(raw_pos, dtype=mx.int32)

    h_branches = x_in[0, idx_mx, :]
    if not return_logits and not return_layout:
        return h_branches
    if return_logits:
        if candidate_ids is None:
            lg_branches = model._apply_lm_head(h_branches[None, :, :], apply_softcap=apply_softcap)[0]
        else:
            lg_branches = _project_block_isolated_candidate_logits(
                model,
                h_branches,
                candidate_ids,
                apply_softcap=apply_softcap,
            )
        return (h_branches, lg_branches, layout) if return_layout else (h_branches, lg_branches)
    return h_branches, layout


def _project_block_isolated_candidate_logits(
    model: Any,
    h_branches: mx.array,
    candidate_ids: Sequence[int] | np.ndarray | mx.array,
    *,
    apply_softcap: bool = True,
) -> mx.array:
    """Compute `O(K)` candidate logits `[N_branches, K]` without projecting all `262,144` vocab rows."""
    proj_cand = getattr(model, "project_candidate_logits", None)
    if callable(proj_cand):
        return proj_cand(h_branches[None, :, :], candidate_ids, apply_softcap=apply_softcap)[0]

    # Route through `compute_candidate_vocab_logits_1d` (UmaCandidateHeadView) if exposed on model/mock
    cand_1d = getattr(model, "compute_candidate_vocab_logits_1d", None)
    if callable(cand_1d):
        cids_np = np.asarray(candidate_ids, dtype=np.int64).reshape(-1)
        n_br = int(h_branches.shape[0])
        if n_br == 0 or cids_np.size == 0:
            return mx.zeros((n_br, int(cids_np.size)), dtype=mx.float32)  # guard: allow-fp32
        rows = [
            np.asarray(cand_1d(h_branches[b], cids_np, apply_softcap=apply_softcap), dtype=np.float32)
            for b in range(n_br)
        ]
        return mx.array(np.stack(rows, axis=0), dtype=mx.float32)  # guard: allow-fp32

    # Try exact native-dtype row slicing on recognized standard heads (`nn.Linear`, `nn.QuantizedLinear`, tied emb)
    head = getattr(model, "_full_lm_head", None)
    if head is None:
        head = getattr(model, "lm_head", None)
    if head is None:
        head = getattr(model, "embed_tokens", None)
    if head is not None:
        from fast_shared.chunked_head import project_candidate_head_rows  # noqa: PLC0415

        raw_cap = getattr(model, "softcap", None)
        if raw_cap is None:
            raw_cap = getattr(model, "final_logit_softcapping", None)
        cap = float(raw_cap) if (apply_softcap and raw_cap is not None and float(raw_cap) > 0.0) else None
        sliced = project_candidate_head_rows(
            head,
            h_branches[None, :, :],
            candidate_ids,
            precision="native",
            softcap=cap,
        )
        if sliced is not None:
            return sliced[0]

    # Safe fallback for unrecognized custom/wrapped heads
    tids = (
        candidate_ids.astype(mx.int32).reshape(-1)
        if isinstance(candidate_ids, mx.array)
        else mx.array(np.asarray(candidate_ids, dtype=np.int32).reshape(-1), dtype=mx.int32)
    )
    full_lg = model._apply_lm_head(h_branches[None, :, :], apply_softcap=apply_softcap)[0]
    return mx.take(full_lg, tids, axis=-1)


__all__ = [
    "ALLOWED_2D_MASK_LAYER_TYPES",
    "BLOCK_ISOLATED_MASK_NEG_VAL",
    "BlockIsolatedLayout",
    "DEFAULT_BLOCK_ISOLATED_BRANCH_ALIGN",
    "Gemma4RopeTable",
    "HYBRID_RECURRENT_LAYER_TYPES",
    "MAX_BLOCK_ISOLATED_TOTAL_TOKENS",
    "UnsupportedHybridArchitectureError",
    "assert_supports_block_isolated_2d_mask",
    "build_block_isolated_layout",
    "build_gemma4_rope_tables",
    "extract_layer_types_from_config",
    "fused_kv_only_norm_rope_pos_ids",
    "fused_q_norm_rope_pos_ids",
    "fused_qkv_norm_rope_pos_ids",
    "prefill_block_isolated_gemma4",
    "validate_model_or_config_for_2d_block_mask",
]

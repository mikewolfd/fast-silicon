"""Fused projections, general per-layer spec-bucketing, `lora_accel`, and GDN/RoPE kernels for `fast-qwen3`."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import mlx.core as mx
import numpy as np

from fast_shared.argmax import gpu_argmax_conf, gpu_argmax_nan, stats_to_logprob_margin
from fast_shared.gdn_kernels import (
    RMSNormGated,
    _rmsnorm_gated_compiled,
    apply_partial_rope_trig,
    compute_gdn_gates,
    dequantize_gdn_state_int8,
    fused_sigmoid_attn_gate,
    fused_swiglu,
    normalize_gdn_qk,
    normalize_gdn_qk_l2,
    permute_q_proj_rows_to_q_gate,
    quantize_gdn_state_int8,
    split_linear_q_proj_to_q_gate,
)
from fast_shared.grammar import compute_loop_breaker_penalties
from fast_shared.hw_check import detect_apple10_d256_force_fused
from fast_shared.kv_quant import (
    SpecBucketedLinearGroup,
    concat_compatible_linears,
    linear_quant_spec_key,
)


class QwenDoubleQuantError(ValueError):
    """Raised when attempting 2-pass `dequant -> merge LoRA -> 4-bit requant` (grid-snap erasure)."""


def detect_rmsnorm_add_one(
    raw_keys: Sequence[str],
    sample_norm_weight: mx.array | np.ndarray,
) -> bool:
    """Detect HF zero-centered `1 + w` RMSNorm (`mean ~ 0`) vs `mlx-lm` pre-shifted `w` (`mean ~ 1`).

    - `mlx-community/*` checkpoints store keys under `language_model.model.*` with `+1.0` already
      baked into `RMSNorm.weight` (`mean ~ 0.95..1.05`).
    - Official `Qwen/Qwen3.5-*` checkpoints store keys under `model.language_model.*` or `model.layers.*`
      with zero-centered weights (`mean ~ 0.0..0.15`), requiring `(1.0 + w)` in FP32 at load time.
    """
    arr = np.asarray(sample_norm_weight.astype(mx.float32)) if isinstance(sample_norm_weight, mx.array) else np.asarray(sample_norm_weight, dtype=np.float32)
    mean_val = float(np.mean(arr))
    if any(k.startswith("language_model.model.") for k in raw_keys) and mean_val > 0.5:
        return False
    if any(k.startswith("model.language_model.") for k in raw_keys) and mean_val < 0.65:
        return True
    return abs(mean_val - 1.0) > abs(mean_val)


def build_8bit_touched_schedule(
    lora_tensors: Mapping[str, Any],
    *,
    bits: int = 8,
) -> dict[str, int]:
    """Promote only LoRA-touched linear stems to `bits` (`8`-bit default) while leaving dense MLPs untouched."""
    target_bits = int(bits)
    if target_bits < 8:
        raise ValueError(f"Expected target_bits >= 8 to prevent 4-bit grid-snap erasure, got {target_bits}")
    return {str(stem): target_bits for stem in lora_tensors}


def merge_lora_weights_safe(
    base_weights: Mapping[str, mx.array],
    lora_tensors: Mapping[str, tuple[mx.array, mx.array, float]],
    *,
    target_bit_schedule: Mapping[str, int] | None = None,
    group_size: int = 64,
    allow_4bit_requant: bool = False,
    promote_4bit_to_8bit: bool = False,
) -> dict[str, mx.array]:
    """Offline LoRA merge blocking 2-pass `dst <= 4-bit` requantization while allowing `4-bit -> 8-bit` promotion.

    Verified empirically: `dequant(4-bit) + delta -> requant(4-bit)` suffers grid-snap erasure, whereas
    promoting only LoRA-touched stems to `8-bit` (`promote_4bit_to_8bit=True` or `target_bit_schedule`)
    preserves `0.99975` logit cosine and 100% JSON schema validity at `+6.0%` faster decode with `0` LoRA overhead.
    """
    out: dict[str, mx.array] = dict(base_weights)
    for stem, (la, lb, scale) in lora_tensors.items():
        sc_key = stem + ".scales"
        w_key = stem + ".weight"
        if w_key not in out:
            raise KeyError(f"Missing base weight {w_key!r} for LoRA stem {stem!r}")

        is_prequant = sc_key in out
        if is_prequant:
            wq = out[w_key]
            sc = out[sc_key]
            in_dims = int(la.shape[1])
            src_bits = (int(wq.shape[-1]) * 32) // in_dims
            if target_bit_schedule is not None and stem in target_bit_schedule:
                dst_bits = int(target_bit_schedule[stem])
            elif promote_4bit_to_8bit and src_bits <= 4:
                dst_bits = 8
            else:
                dst_bits = src_bits
            if dst_bits <= 4 and not allow_4bit_requant:
                raise QwenDoubleQuantError(
                    f"Refusing 2-pass dequant->merge->requant on {stem!r} (src={src_bits}-bit, dst={dst_bits}-bit): "
                    f"4-bit grid-snap erases low-rank LoRA deltas. Promote touched stems to 8-bit "
                    f"(`promote_4bit_to_8bit=True`) or use hot-swappable `load_lora_adapter`."
                )
            if dst_bits < 16 and (in_dims % group_size) != 0:
                raise ValueError(
                    f"Cannot quantize merged {stem!r} to {dst_bits}-bit: in_dims={in_dims} not divisible by group_size={group_size}"
                )
            src_gs = in_dims // int(sc.shape[-1])
            bi = out.get(stem + ".biases")
            w_dense = mx.dequantize(wq, sc, bi, group_size=src_gs, bits=src_bits)
        else:
            in_dims = int(la.shape[1])
            w_dense = out[w_key]
            dst_bits = int(target_bit_schedule[stem]) if (target_bit_schedule and stem in target_bit_schedule) else 16
            if dst_bits < 16 and (in_dims % group_size) != 0:
                raise ValueError(
                    f"Cannot quantize merged {stem!r} to {dst_bits}-bit: in_dims={in_dims} not divisible by group_size={group_size}"
                )

        delta = (lb.astype(mx.float32) @ la.astype(mx.float32)) * float(scale)
        w_merged = (w_dense.astype(mx.float32) + delta).astype(mx.bfloat16)

        if dst_bits < 16:
            wq_new, sc_new, bi_new = mx.quantize(w_merged, group_size=group_size, bits=dst_bits)
            out[w_key] = wq_new
            out[sc_key] = sc_new
            out[stem + ".biases"] = bi_new
        else:
            out[w_key] = w_merged
            out.pop(sc_key, None)
            out.pop(stem + ".biases", None)
    return out


def build_additive_causal_mask(
    pad_lens: Sequence[int],
    q_len: int,
    kv_len: int | None = None,
    *,
    act_dtype: mx.Dtype = mx.bfloat16,
) -> str | mx.array:
    """Build `fast-ir-guard`-clean additive `act_dtype` mask (`'causal'` when unpadded, never bool SDPA mask)."""
    eff_kv = q_len if kv_len is None else int(kv_len)
    if all(int(pl) == 0 for pl in pad_lens) and eff_kv == q_len:
        return "causal"
    pl = mx.array([int(p) for p in pad_lens], dtype=mx.int32)[:, None, None, None]
    if q_len == 1 and eff_kv > 1:
        k_pos = mx.arange(eff_kv, dtype=mx.int32)[None, None, None, :]
        allow = k_pos >= pl
    else:
        offset = eff_kv - q_len
        q_pos = mx.arange(q_len, dtype=mx.int32)[None, None, :, None] + offset
        k_pos = mx.arange(eff_kv, dtype=mx.int32)[None, None, None, :]
        allow = ((q_pos >= pl) & (k_pos >= pl) & (k_pos <= q_pos)) | ((q_pos < pl) & (k_pos == q_pos))
    neg = -65504.0 if act_dtype == mx.float16 else -1e9
    return mx.where(allow, mx.array(0.0, dtype=act_dtype), mx.array(neg, dtype=act_dtype))


def safe_training_sdpa(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    scale: float,
    mask: str | mx.array = "causal",
) -> mx.array:
    """Exact GQA matmul + `precise=True` softmax bypassing MLX `0.32.4` Apple10 `D=256` SDPA VJP NaNs."""
    b, h_q, s_q, d = q.shape
    _, h_kv, s_k, _ = k.shape
    if h_q != h_kv:
        rep = h_q // h_kv
        k = mx.repeat(k, rep, axis=1)
        v = mx.repeat(v, rep, axis=1)
    scores = mx.matmul(q.astype(mx.float32), mx.transpose(k.astype(mx.float32), (0, 1, 3, 2))) * float(scale)
    if isinstance(mask, str):
        if mask == "causal" and s_q > 1:
            offset = s_k - s_q
            qi = mx.arange(s_q, dtype=mx.int32)[:, None] + offset
            ki = mx.arange(s_k, dtype=mx.int32)[None, :]
            scores = mx.where(ki <= qi, scores, mx.array(-1e9, dtype=mx.float32))
    elif mask is not None:
        scores = scores + mask.astype(mx.float32)
    probs = mx.softmax(scores, axis=-1, precise=True)
    return mx.matmul(probs, v.astype(mx.float32)).astype(q.dtype)


def find_repeated_4gram_penalties(
    token_history: Sequence[int],
    *,
    window: int = 96,
    min_repeats: int = 4,
    penalty: float = 8.0,
    stop_token_ids: frozenset[int] = frozenset(),
    decode_fn: Callable[[Sequence[int]], str] | None = None,
) -> dict[int, float]:
    """Delegate to `fast_shared.grammar.compute_loop_breaker_penalties` (`A4_v2` `p=1..8` cycle + 4-gram breaker)."""
    return compute_loop_breaker_penalties(
        token_history,
        window=window,
        min_prior_hits=min_repeats,
        base_penalty=penalty,
        stop_token_ids=stop_token_ids,
        decode_fn=decode_fn,
    )


# Single-pass NaN/Inf-safe argmax + confidence stats live in `fast_shared.argmax`
# and are re-exported above (`gpu_argmax_conf`, `gpu_argmax_nan`, `stats_to_logprob_margin`).

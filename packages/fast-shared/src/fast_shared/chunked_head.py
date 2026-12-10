"""Reusable zero-materialization `lm_head` ops: `O(K)` candidate slicing & single-pass `@mx.custom_function` losses.

Provides two composable families for large-vocabulary (`150K–262K`) Apple Silicon MLX models:

1. **Native-Dtype & FP32 `O(K)` Candidate Row Slicing (`project_candidate_head_rows`):**
   Slices only the requested `K` vocabulary rows from dense `nn.Linear`, tied `nn.Embedding`,
   quantized `nn.QuantizedLinear` / `nn.QuantizedEmbedding` (Q4/Q8/affine/mxfp4), `MppQuantizedLinear`,
   `HeadRows`, `ColdLMHead`, or `PermutedTiedEmbedding` without running a full `[..., V]` projection.
   Matches full `lm_head(h) -> mx.take(ids)` bit-for-bit (`0.0 ULP`) in native BF16/FP16/Q4/Q8 precision,
   while returning `None` for unrecognized custom/wrapped heads so callers fall back safely.

2. **Single-Pass `@mx.custom_function` Chunked `lm_head` Reductions (`O(chunk_size * V)` RAM):**
   Computes scalar loss and analytical hidden-state gradient `dL/dh` in a single chunked pass over
   frozen `lm_head` weights using sequential `mx.depends` chunk chaining so peak transient logit RAM
   stays `O(1)` in sequence length (`>= 10x–32x` cut vs unchunked / plain-loop autograd):
     - `chunked_ce_loss`: FP32 cross-entropy with optional `softcap`, `bias`, `ignore_index`,
       `valid_mask`, and `token_weights`.
     - `chunked_forward_kl_loss`: Exact FP32 full-vocab `logsumexp` Forward KL against cached
       top-K teacher probabilities, full teacher logits, or streaming `teacher_h` (never materializes
       full `[B*T, V]` teacher logits).
     - `chunked_dynamic_kl_loss`: `OnQ` (arXiv:2610.29378 Eq. 3) Candidate-Wise Dynamic KL over
       `topK(p_T) U topK(q_S) U {bot}` with teacher smoothing `eps_t=1e-8`, unsmoothed log-space
       student tail `{bot}` gradient, and stop-gradient `alpha_v = sg(p_bar / (p_bar + q))`.
     - `chunked_token_entropies` & `chunked_hutchinson_head_grad`: Streaming per-token entropies
       and unbiased Rademacher Hutchinson head gradients for `mixed_bit_calibrator` without holding
       `[B*T, V]` reference logit tensors in memory.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Callable, Literal, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .cold_head import ColdLMHead, HeadRows
from .mpp_linear import MppQuantizedLinear
from .topk_metal import hist11_fp16bin_topk_f32_metal, should_use_hist11_topk_metal

DEFAULT_CHUNK_SIZE: int = 64
VALID_HEAD_PRECISIONS: tuple[str, ...] = ("native", "fp32")
VALID_DYNAMIC_KL_MODES: tuple[str, ...] = ("dynamic", "forward", "reverse")


def _cpu_only_env() -> bool:
    val = os.environ.get("FAST_SILICON_CPU_ONLY")
    return bool(val and val.strip().lower() in ("1", "true", "yes", "on"))


@dataclass(frozen=True)
class _ResolvedHead:
    """Normalized descriptor for a recognized dense, quantized, or cold `lm_head`."""

    kind: Literal["dense", "quantized", "cold", "callable"]
    weight: mx.array | None = None
    scales: mx.array | None = None
    biases: mx.array | None = None
    bias: mx.array | None = None
    group_size: int = 64
    bits: int = 4
    mode: str = "affine"
    vocab_size: int | None = None
    hidden_size: int | None = None
    old_to_perm_mx: mx.array | None = None
    cold: ColdLMHead | None = None
    fn: Callable[[mx.array], mx.array] | None = None


def _is_permuted_tied_embedding(obj: Any) -> bool:
    return (
        type(obj).__name__ == "PermutedTiedEmbedding"
        and hasattr(obj, "old_to_perm_mx")
        and hasattr(obj, "weight")
        and hasattr(obj, "is_quantized")
    )


def _unwrap_bound_as_linear(head: Any) -> Any:
    """Unwrap bound `nn.Embedding.as_linear` / `nn.QuantizedEmbedding.as_linear` methods."""
    if callable(head) and getattr(head, "__name__", None) == "as_linear":
        owner = getattr(head, "__self__", None)
        if type(owner) in (nn.Embedding, nn.QuantizedEmbedding) or _is_permuted_tied_embedding(owner):
            return owner
    return head


def _is_lora_wrapped_head(head: Any) -> bool:
    """Return True if `head` (or a bound method's `__self__`) carries LoRA adapter attributes."""
    owner = getattr(head, "__self__", None) if callable(head) else None
    for obj in (head, owner):
        if obj is None:
            continue
        if (
            hasattr(obj, "lora_a")
            or hasattr(obj, "lora_b")
            or hasattr(obj, "lora_A")
            or hasattr(obj, "lora_B")
        ):
            return True
    return False


def _is_exact_mpp_linear(obj: Any) -> bool:
    t = type(obj)
    if t is MppQuantizedLinear:
        return True
    return (
        isinstance(obj, MppQuantizedLinear)
        and t.__name__ == "MppQuantizedLinear"
        and t.__module__ == "fast_qwen3._mpp_linear"
    )


def _resolve_head(
    head: Any,
    *,
    bias: mx.array | None = None,
    allow_callable: bool,
) -> _ResolvedHead | None:
    """Resolve `head` into a structured descriptor.

    Strict exact-type checks guarantee that custom/wrapped `nn.Module` subclasses overriding
    `__call__` are NEVER bypassed during candidate slicing (`allow_callable=False`).
    """
    obj = _unwrap_bound_as_linear(head)

    if _is_exact_mpp_linear(obj):
        inner = getattr(obj, "linear", None)
        if type(inner) is not nn.QuantizedLinear:
            return None if not allow_callable else _ResolvedHead(kind="callable", fn=head, bias=bias)
        obj = inner

    if isinstance(obj, mx.array):
        if obj.ndim != 2:
            raise ValueError(f"Expected 2D [V, D] weight matrix, got shape {obj.shape}")
        return _ResolvedHead(
            kind="dense",
            weight=obj,
            bias=bias,
            vocab_size=int(obj.shape[0]),
            hidden_size=int(obj.shape[1]),
        )

    if type(obj) is ColdLMHead:
        return _ResolvedHead(kind="cold", cold=obj, bias=bias, vocab_size=int(obj.size))

    if type(obj) is HeadRows:
        eff_bias = bias if bias is not None else obj.bias
        active_sz = int(obj.size)
        w = obj.weight[:active_sz]
        if obj.spec is not None:
            s = obj.scales[:active_sz] if obj.scales is not None else None
            b = obj.biases[:active_sz] if obj.biases is not None else None
            if s is None:
                return None if not allow_callable else _ResolvedHead(kind="callable", fn=head, bias=bias)
            gs = int(obj.spec["group_size"])
            return _ResolvedHead(
                kind="quantized",
                weight=w,
                scales=s,
                biases=b,
                bias=(eff_bias[:active_sz] if eff_bias is not None else None),
                group_size=gs,
                bits=int(obj.spec["bits"]),
                mode=str(obj.spec.get("mode", "affine")),
                vocab_size=active_sz,
                hidden_size=int(s.shape[1]) * gs,
            )
        return _ResolvedHead(
            kind="dense",
            weight=w,
            bias=(eff_bias[:active_sz] if eff_bias is not None else None),
            vocab_size=active_sz,
            hidden_size=int(w.shape[1]),
        )

    if _is_permuted_tied_embedding(obj):
        perm_mx = obj.old_to_perm_mx
        if bool(obj.is_quantized):
            gs = int(obj.group_size)
            return _ResolvedHead(
                kind="quantized",
                weight=obj.weight,
                scales=obj.scales,
                biases=getattr(obj, "biases", None),
                bias=bias,
                group_size=gs,
                bits=int(obj.bits),
                mode=str(obj.mode),
                vocab_size=int(obj.full_vocab),
                hidden_size=int(obj.scales.shape[1]) * gs,
                old_to_perm_mx=perm_mx,
            )
        return _ResolvedHead(
            kind="dense",
            weight=obj.weight,
            bias=bias,
            vocab_size=int(obj.full_vocab),
            hidden_size=int(obj.weight.shape[1]),
            old_to_perm_mx=perm_mx,
        )

    obj_type = type(obj)
    if obj_type in (nn.QuantizedLinear, nn.QuantizedEmbedding):
        b_attr = obj["bias"] if "bias" in obj else getattr(obj, "bias", None)
        eff_bias = bias if bias is not None else b_attr
        gs = int(obj.group_size)
        return _ResolvedHead(
            kind="quantized",
            weight=obj.weight,
            scales=obj.scales,
            biases=getattr(obj, "biases", None),
            bias=eff_bias,
            group_size=gs,
            bits=int(obj.bits),
            mode=str(obj.mode),
            vocab_size=int(obj.weight.shape[0]),
            hidden_size=int(obj.scales.shape[1]) * gs,
        )

    if obj_type in (nn.Linear, nn.Embedding):
        b_attr = obj["bias"] if "bias" in obj else getattr(obj, "bias", None)
        eff_bias = bias if bias is not None else b_attr
        return _ResolvedHead(
            kind="dense",
            weight=obj.weight,
            bias=eff_bias,
            vocab_size=int(obj.weight.shape[0]),
            hidden_size=int(obj.weight.shape[1]),
        )

    if not allow_callable:
        return None

    if callable(head):
        if isinstance(head, (nn.Embedding, nn.QuantizedEmbedding)):
            return _ResolvedHead(kind="callable", fn=head.as_linear, bias=bias)
        return _ResolvedHead(kind="callable", fn=head, bias=bias)
    raise TypeError(f"Unsupported lm_head type: {type(head).__name__}")


def is_sliceable_lm_head(head: Any) -> bool:
    """Return True if `head` is a recognized standard head supporting exact `O(K)` row slicing."""
    return _resolve_head(head, allow_callable=False) is not None


def _apply_softcap_f32(x: mx.array, softcap: float | None) -> mx.array:
    x_f32 = x.astype(mx.float32)  # guard: allow-fp32
    if softcap is None or float(softcap) <= 0.0:
        return x_f32
    cap = float(softcap)
    inv_cap = 1.0 / cap
    return mx.tanh(x_f32 * inv_cap) * cap


# ---------------------------------------------------------------------------
# 1. Exact O(K) Native-Dtype & FP32 Candidate Row Slicing
# ---------------------------------------------------------------------------


def project_candidate_head_rows(
    head: Any,
    h: mx.array,
    candidate_ids: mx.array | Sequence[int] | np.ndarray,
    *,
    precision: Literal["native", "fp32"] = "native",
    softcap: float | None = None,
    bias: mx.array | None = None,
) -> mx.array | None:
    """Project only the `K` rows in `candidate_ids` from `head`, returning `None` for unrecognized heads.

    - `precision="native"` preserves exact `0.0 ULP` parity with full `head(h) -> mx.take(ids)` across
      dense BF16/FP16 (`nn.Linear` with `mx.addmm` when biased, `nn.Embedding.as_linear`), affine Q4/Q8
      (`nn.QuantizedLinear` / `nn.QuantizedEmbedding` via `mx.quantized_matmul`), `MppQuantizedLinear`,
      `PermutedTiedEmbedding`, `HeadRows`, and `ColdLMHead`.
    - `precision="fp32"` dequantizes/upcasts only the `K` target rows to FP32 before computing the dot
      product in FP32, avoiding full-vocab BF16 ULP binning.
    - Optional `softcap` applies `tanh(x_f32 * (1/cap)) * cap` matching Gemma-4 `logit_softcap`.
    """
    if precision not in VALID_HEAD_PRECISIONS:
        raise ValueError(f"Unsupported precision={precision!r}; expected one of {VALID_HEAD_PRECISIONS}")

    spec = _resolve_head(head, bias=bias, allow_callable=False)
    if spec is None:
        return None

    use_softcap = softcap is not None and float(softcap) > 0.0
    out_empty_dt = mx.float32 if (precision == "fp32" or use_softcap) else h.dtype

    oob_mask_mx: mx.array | None = None
    if isinstance(candidate_ids, mx.array):
        tids = candidate_ids.astype(mx.int32).reshape(-1)
        k_len = int(tids.size)
        if k_len == 0:
            return mx.zeros((*h.shape[:-1], 0), dtype=out_empty_dt)
        if spec.vocab_size is not None:
            if int(spec.vocab_size) <= 0:
                return mx.full((*h.shape[:-1], k_len), -mx.inf, dtype=out_empty_dt)
            in_bounds_mx = (tids >= 0) & (tids < int(spec.vocab_size))
            oob_mask_mx = in_bounds_mx
            tids = mx.where(in_bounds_mx, tids, mx.zeros_like(tids))
        tids_np: np.ndarray | None = None
    else:
        cids_np = np.asarray(candidate_ids, dtype=np.int64).reshape(-1)
        k_len = int(cids_np.size)
        if k_len == 0:
            return mx.zeros((*h.shape[:-1], 0), dtype=out_empty_dt)
        if spec.vocab_size is not None:
            in_bounds = (cids_np >= 0) & (cids_np < int(spec.vocab_size))
            if not bool(np.all(in_bounds)):
                if not bool(np.any(in_bounds)):
                    return mx.full((*h.shape[:-1], k_len), -mx.inf, dtype=out_empty_dt)
                oob_mask_mx = mx.array(in_bounds, dtype=mx.bool_)
                cids_np = np.where(in_bounds, cids_np, 0)
        tids_np = cids_np
        tids = mx.array(np.ascontiguousarray(cids_np, dtype=np.int32), dtype=mx.int32)

    if spec.kind == "cold":
        assert spec.cold is not None
        if tids_np is None:
            tids_np = np.asarray(tids, dtype=np.int64).reshape(-1)
        sub = spec.cold.rows(tids_np)
        eff_cold_bias = mx.take(spec.bias, tids, axis=0) if spec.bias is not None else sub.bias
        if precision == "fp32":
            if sub.spec is not None:
                s_sub = sub.scales.astype(mx.bfloat16) if sub.scales is not None else None
                b_sub = sub.biases.astype(mx.bfloat16) if sub.biases is not None else None
                w_f32 = mx.dequantize(
                    sub.weight,
                    s_sub,
                    b_sub,
                    group_size=int(sub.spec["group_size"]),
                    bits=int(sub.spec["bits"]),
                    mode=str(sub.spec.get("mode", "affine")),
                    dtype=mx.float32,  # guard: allow-fp32
                )
            else:
                w_f32 = sub.weight.astype(mx.bfloat16).astype(mx.float32)  # guard: allow-fp32
            out = mx.matmul(h.astype(mx.float32), w_f32.T)  # guard: allow-fp32
            if eff_cold_bias is not None:
                out = out + eff_cold_bias.astype(mx.float32)  # guard: allow-fp32
        else:
            h_cast = h.astype(mx.bfloat16) if h.dtype != mx.bfloat16 else h
            if sub.spec is not None:
                if sub.scales is not None and sub.scales.dtype != mx.bfloat16:
                    sub.scales = sub.scales.astype(mx.bfloat16)
                if sub.biases is not None and sub.biases.dtype != mx.bfloat16:
                    sub.biases = sub.biases.astype(mx.bfloat16)
            elif sub.weight.dtype != mx.bfloat16:
                sub.weight = sub.weight.astype(mx.bfloat16)
            if eff_cold_bias is not None:
                sub.bias = eff_cold_bias.astype(mx.bfloat16) if eff_cold_bias.dtype != mx.bfloat16 else eff_cold_bias
            out = sub(h_cast)
    else:
        row_ids = mx.take(spec.old_to_perm_mx, tids, axis=0) if spec.old_to_perm_mx is not None else tids
        # Always index caller/module bias by original token IDs `tids` (never permuted `row_ids`).
        bias_sub = mx.take(spec.bias, tids, axis=0) if spec.bias is not None else None
        if spec.kind == "quantized":
            assert spec.weight is not None and spec.scales is not None
            w_sub = mx.take(spec.weight, row_ids, axis=0)
            s_sub = mx.take(spec.scales, row_ids, axis=0)
            b_sub = mx.take(spec.biases, row_ids, axis=0) if spec.biases is not None else None
            if precision == "fp32":
                w_f32 = mx.dequantize(
                    w_sub,
                    s_sub,
                    b_sub,
                    group_size=spec.group_size,
                    bits=spec.bits,
                    mode=spec.mode,
                    dtype=mx.float32,  # guard: allow-fp32
                )
                out = mx.matmul(h.astype(mx.float32), w_f32.T)  # guard: allow-fp32
                if bias_sub is not None:
                    out = out + bias_sub.astype(mx.float32)  # guard: allow-fp32
            else:
                out = mx.quantized_matmul(
                    h,
                    w_sub,
                    scales=s_sub,
                    biases=b_sub,
                    transpose=True,
                    group_size=spec.group_size,
                    bits=spec.bits,
                    mode=spec.mode,
                )
                if bias_sub is not None:
                    out = out + bias_sub
        else:
            assert spec.weight is not None
            w_sub = mx.take(spec.weight, row_ids, axis=0)
            if precision == "fp32":
                out = mx.matmul(h.astype(mx.float32), w_sub.astype(mx.float32).T)  # guard: allow-fp32
                if bias_sub is not None:
                    out = out + bias_sub.astype(mx.float32)  # guard: allow-fp32
            else:
                if bias_sub is not None:
                    out = mx.addmm(bias_sub, h, w_sub.T)
                else:
                    out = mx.matmul(h, w_sub.T)

    if use_softcap:
        out = _apply_softcap_f32(out, softcap)
    if oob_mask_mx is not None:
        neg_inf = mx.array(-mx.inf, dtype=out.dtype)
        out = mx.where(oob_mask_mx, out, neg_inf)
    return out


# ---------------------------------------------------------------------------
# Internal Helpers for Single-Pass Chunked Linear Forward / Backward
# ---------------------------------------------------------------------------


def _chain_chunk_input(hc: mx.array, prev_deps: list[mx.array] | None) -> mx.array:
    """Enforce sequential chunk evaluation in MLX's graph scheduler (`O(1)` transient logit RAM)."""
    if prev_deps is None or not hasattr(mx, "depends"):
        return hc
    return mx.depends([hc], prev_deps)[0]


def _make_head_ops(
    head: Any,
    *,
    bias: mx.array | None = None,
    reject_lora_head: bool = False,
) -> tuple[
    _ResolvedHead,
    Callable[[mx.array], mx.array],
    Callable[[mx.array, mx.array, mx.Dtype], mx.array],
    Callable[[mx.array], mx.array] | None,
    mx.array | None,
]:
    """Build frozen `(spec, fwd_fn, bwd_dx_fn, gather_w_f32_fn, bias_f32)` primitives for chunked ops."""
    if reject_lora_head and _is_lora_wrapped_head(head):
        raise ValueError(
            "chunked_head custom-VJP losses treat `head` as frozen and differentiate only w.r.t. `h`; "
            "LoRA-wrapped trainable `lm_head` modules are not supported here (use standard autograd instead)."
        )
    spec = _resolve_head(head, bias=bias, allow_callable=True)
    assert spec is not None
    if spec.kind == "cold":
        raise TypeError("ColdLMHead is disk-backed and not supported for differentiable chunked head training")

    b_fixed = None if spec.bias is None else mx.stop_gradient(spec.bias)
    b_f32 = None if b_fixed is None else b_fixed.astype(mx.float32)  # guard: allow-fp32

    if spec.kind == "dense":
        assert spec.weight is not None
        w_fixed = mx.stop_gradient(spec.weight)
        w_dt = w_fixed.dtype
        perm_mx = None if spec.old_to_perm_mx is None else mx.stop_gradient(spec.old_to_perm_mx)

        def _fwd_dense(hc: mx.array) -> mx.array:
            if b_fixed is not None:
                return mx.addmm(b_fixed, hc, w_fixed.T)
            return mx.matmul(hc, w_fixed.T)

        def _bwd_dense(hc: mx.array, dz_f32: mx.array, z_dt: mx.Dtype) -> mx.array:
            _ = hc
            if z_dt == mx.float32 and w_dt != mx.float32:
                return mx.matmul(dz_f32, w_fixed.astype(mx.float32))  # guard: allow-fp32
            return mx.matmul(dz_f32.astype(w_dt), w_fixed).astype(mx.float32)  # guard: allow-fp32

        def _gather_dense(row_ids_flat: mx.array) -> mx.array:
            idx = mx.take(perm_mx, row_ids_flat, axis=0) if perm_mx is not None else row_ids_flat
            return mx.take(w_fixed, idx, axis=0).astype(mx.float32)  # guard: allow-fp32

        return spec, _fwd_dense, _bwd_dense, _gather_dense, b_f32

    if spec.kind == "quantized":
        assert spec.weight is not None and spec.scales is not None
        w_fixed = mx.stop_gradient(spec.weight)
        s_fixed = mx.stop_gradient(spec.scales)
        q_biases_fixed = None if spec.biases is None else mx.stop_gradient(spec.biases)
        gs, bits, mode = spec.group_size, spec.bits, spec.mode
        perm_mx = None if spec.old_to_perm_mx is None else mx.stop_gradient(spec.old_to_perm_mx)

        def _fwd_quant(hc: mx.array) -> mx.array:
            out = mx.quantized_matmul(
                hc,
                w_fixed,
                scales=s_fixed,
                biases=q_biases_fixed,
                transpose=True,
                group_size=gs,
                bits=bits,
                mode=mode,
            )
            if b_fixed is not None:
                out = out + b_fixed.astype(out.dtype)
            return out

        def _bwd_quant(hc: mx.array, dz_f32: mx.array, z_dt: mx.Dtype) -> mx.array:
            _ = hc
            return mx.quantized_matmul(
                dz_f32.astype(z_dt),
                w_fixed,
                scales=s_fixed,
                biases=q_biases_fixed,
                transpose=False,
                group_size=gs,
                bits=bits,
                mode=mode,
            ).astype(mx.float32)  # guard: allow-fp32

        def _gather_quant(row_ids_flat: mx.array) -> mx.array:
            idx = mx.take(perm_mx, row_ids_flat, axis=0) if perm_mx is not None else row_ids_flat
            w_sub = mx.take(w_fixed, idx, axis=0)
            s_sub = mx.take(s_fixed, idx, axis=0)
            b_sub = mx.take(q_biases_fixed, idx, axis=0) if q_biases_fixed is not None else None
            return mx.dequantize(
                w_sub,
                s_sub,
                b_sub,
                group_size=gs,
                bits=bits,
                mode=mode,
                dtype=mx.float32,  # guard: allow-fp32
            )

        return spec, _fwd_quant, _bwd_quant, _gather_quant, b_f32

    assert spec.fn is not None
    raw_fn = spec.fn

    def _fwd_call(hc: mx.array) -> mx.array:
        out = raw_fn(hc)
        if b_fixed is not None:
            out = out + b_fixed.astype(out.dtype)
        return out

    def _bwd_call(hc: mx.array, dz_f32: mx.array, z_dt: mx.Dtype) -> mx.array:
        _, (dh_c,) = mx.vjp(raw_fn, [hc], [dz_f32.astype(z_dt)])
        return dh_c.astype(mx.float32)  # guard: allow-fp32

    return spec, _fwd_call, _bwd_call, None, b_f32


def _resolve_weights_and_scale(
    m_tot: int,
    *,
    valid_mask: mx.array | None,
    token_weights: mx.array | None,
    extra_valid: mx.array | None,
    reduction: Literal["mean", "sum"],
) -> tuple[mx.array, mx.array]:
    """Compute frozen per-token `float32 [M]` multiplier `sc = eff_w * inv_denom`."""
    if reduction not in ("mean", "sum"):
        raise ValueError(f"Unsupported reduction={reduction!r}; expected 'mean' or 'sum'")

    w: mx.array | None = None
    if extra_valid is not None:
        w = mx.stop_gradient(extra_valid.reshape(m_tot).astype(mx.float32))  # guard: allow-fp32
    if valid_mask is not None:
        vm = mx.stop_gradient(valid_mask.reshape(m_tot).astype(mx.float32))  # guard: allow-fp32
        w = vm if w is None else (w * vm)
    if token_weights is not None:
        tw = mx.stop_gradient(token_weights.reshape(m_tot).astype(mx.float32))  # guard: allow-fp32
        w = tw if w is None else (w * tw)

    if w is None:
        w = mx.ones((m_tot,), dtype=mx.float32)  # guard: allow-fp32
        denom = (
            mx.array(float(m_tot), dtype=mx.float32)  # guard: allow-fp32
            if reduction == "mean"
            else mx.array(1.0, dtype=mx.float32)  # guard: allow-fp32
        )
    elif reduction == "sum":
        denom = mx.array(1.0, dtype=mx.float32)  # guard: allow-fp32
    else:
        floor_v = 1e-12 if token_weights is not None else 1.0
        denom = mx.maximum(mx.sum(w), mx.array(floor_v, dtype=mx.float32))  # guard: allow-fp32

    inv_denom = mx.array(1.0, dtype=mx.float32) / denom  # guard: allow-fp32
    return w, w * inv_denom


# ---------------------------------------------------------------------------
# 2. Single-Pass `@mx.custom_function` Chunked Cross-Entropy Loss
# ---------------------------------------------------------------------------


def chunked_ce_loss(
    head: Any,
    h: mx.array,
    targets: mx.array,
    *,
    bias: mx.array | None = None,
    softcap: float | None = None,
    ignore_index: int | None = None,
    valid_mask: mx.array | None = None,
    token_weights: mx.array | None = None,
    reduction: Literal["mean", "sum"] = "mean",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> mx.array:
    """Single-pass `@mx.custom_function` chunked cross-entropy with zero `[M, V]` autograd retention.

    Requires a **frozen `head`** (differentiates strictly w.r.t. hidden states `h`; raises
    `ValueError` if `head` is a LoRA-wrapped adapter module so trainable head adapters can never
    silently receive zero gradients). Supports dense, quantized, tied embedding, `MppQuantizedLinear`,
    `HeadRows`, or generic frozen callables, plus optional Gemma-4 tanh `softcap`, `ignore_index`
    (including negative values such as `-100`), `valid_mask`, and per-token `token_weights`.
    """
    cs = max(1, int(chunk_size))
    orig_shape = h.shape
    d_model = int(orig_shape[-1])
    h_flat_n = int(h.size) // d_model if d_model > 0 else 0
    if h_flat_n == 0:
        return mx.sum(h.astype(mx.float32)) * mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32

    spec, head_fwd, head_bwd, head_gather, _ = _make_head_ops(head, bias=bias, reject_lora_head=True)
    if spec.old_to_perm_mx is not None:
        raise ValueError("PermutedTiedEmbedding is not supported in chunked_ce_loss")

    y_1d = mx.stop_gradient(targets.reshape(h_flat_n).astype(mx.int32))
    if ignore_index is not None:
        valid_ign = y_1d != int(ignore_index)
        y_safe = mx.where(valid_ign, y_1d, mx.zeros_like(y_1d))
        extra_valid = valid_ign.astype(mx.float32)  # guard: allow-fp32
    else:
        y_safe = y_1d
        extra_valid = None

    _, sc_1d = _resolve_weights_and_scale(
        h_flat_n,
        valid_mask=valid_mask,
        token_weights=token_weights,
        extra_valid=extra_valid,
        reduction=reduction,
    )
    use_cap = softcap is not None and float(softcap) > 0.0
    cap_f = float(softcap) if use_cap else 0.0
    inv_cap_f = (1.0 / cap_f) if use_cap else 1.0
    # Clamp target IDs cleanly on masked-out tokens (e.g. if valid_mask zeroes out a sentinel target)
    if valid_mask is not None or token_weights is not None:
        y_safe = mx.maximum(y_safe, mx.zeros_like(y_safe))

    def _loss_and_dh(h_in: mx.array) -> tuple[mx.array, mx.array]:
        h_2d = h_in.reshape(h_flat_n, d_model)
        loss_sum = mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32
        dh_parts: list[mx.array] = []
        prev_deps: list[mx.array] | None = None

        for s0 in range(0, h_flat_n, cs):
            s1 = min(h_flat_n, s0 + cs)
            hc = _chain_chunk_input(h_2d[s0:s1], prev_deps)
            yc = y_safe[s0:s1]
            sc_c = sc_1d[s0:s1]

            z_raw = head_fwd(hc)
            z_dt = z_raw.dtype
            z_f32 = z_raw.astype(mx.float32)  # guard: allow-fp32
            if use_cap:
                t_c = mx.tanh(z_f32 * inv_cap_f)
                z_c = t_c * cap_f
            else:
                t_c = None
                z_c = z_f32

            lse = mx.logsumexp(z_c, axis=-1, keepdims=True)
            zy = mx.take_along_axis(z_c, yc[:, None], axis=-1)[:, 0]
            loss_c = mx.sum((lse[:, 0] - zy) * sc_c)
            loss_sum = loss_sum + loss_c

            q = mx.exp(z_c - lse)
            if head_gather is not None:
                if t_c is not None:
                    sech2 = mx.array(1.0, dtype=mx.float32) - t_c * t_c  # guard: allow-fp32
                    dz_pos = q * sech2
                    ty = mx.take_along_axis(t_c, yc[:, None], axis=-1)[:, 0]
                    neg_coeff = mx.array(1.0, dtype=mx.float32) - ty * ty  # guard: allow-fp32
                else:
                    dz_pos = q
                    neg_coeff = mx.ones((s1 - s0,), dtype=mx.float32)  # guard: allow-fp32
                gh_pos = head_bwd(hc, dz_pos, z_dt)
                w_y = head_gather(yc)
                dh_c = ((gh_pos - neg_coeff[:, None] * w_y) * sc_c[:, None]).astype(h_in.dtype)
            else:
                q_y = mx.take_along_axis(q, yc[:, None], axis=-1) - mx.array(1.0, dtype=mx.float32)  # guard: allow-fp32
                dz_z = mx.put_along_axis(q, yc[:, None], q_y, axis=-1)
                if t_c is not None:
                    dz_raw = dz_z * (mx.array(1.0, dtype=mx.float32) - t_c * t_c)  # guard: allow-fp32
                else:
                    dz_raw = dz_z
                dh_c = (head_bwd(hc, dz_raw, z_dt) * sc_c[:, None]).astype(h_in.dtype)

            dh_parts.append(dh_c)
            prev_deps = [loss_sum, dh_c]

        dh_full = mx.concatenate(dh_parts, axis=0).reshape(orig_shape)
        return loss_sum, dh_full

    @mx.custom_function
    def _ce_pair(h_in: mx.array) -> tuple[mx.array, mx.array]:
        return _loss_and_dh(h_in)

    @_ce_pair.vjp
    def _ce_pair_vjp(primals: Any, cotangents: Any, outputs: Any) -> tuple[mx.array]:
        _ = primals
        ct_loss = cotangents[0]
        _, dh = outputs
        return (dh * ct_loss.astype(dh.dtype),)

    loss, _ = _ce_pair(h)
    return loss


# ---------------------------------------------------------------------------
# 3. Single-Pass `@mx.custom_function` Chunked Exact Forward KL Loss
# ---------------------------------------------------------------------------


def chunked_forward_kl_loss(
    head: Any,
    h: mx.array,
    *,
    topk_ids: mx.array | None = None,
    topk_probs: mx.array | None = None,
    teacher_logits: mx.array | None = None,
    teacher_h: mx.array | None = None,
    teacher_head: Any | None = None,
    bias: mx.array | None = None,
    teacher_bias: mx.array | None = None,
    softcap: float | None = None,
    temperature: float = 1.0,
    valid_mask: mx.array | None = None,
    token_weights: mx.array | None = None,
    reduction: Literal["mean", "sum"] = "mean",
    include_teacher_entropy: bool = True,
    renormalize_topk: bool = True,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> mx.array:
    """Single-pass `@mx.custom_function` exact FP32 full-vocab `logsumexp` Forward KL loss.

    Requires a **frozen `head`** (differentiates strictly w.r.t. hidden states `h`; raises
    `ValueError` if `head` is a LoRA-wrapped adapter module).

    Supports three teacher specifications (provide exactly one):
      1. **Top-K teacher (`topk_ids`, `topk_probs`)**: `KL(p_topK || q_full)` over exact full-vocab
         student `logsumexp` in `chunk_size` slices.
      2. **Streaming teacher hidden states (`teacher_h`, optional `teacher_head`)**: projects teacher
         logits per chunk (never materializing full `[M, V]` teacher logits!).
      3. **Precomputed teacher logits (`teacher_logits`)**: raw pre-softcap logits (same space as
         `head(h)`); sliced `[s0:s1, V]` per chunk and softcapped consistently when `softcap > 0`.

    Set `include_teacher_entropy=False` to return teacher cross-entropy `H(p, q)` (identical gradient
    w.r.t. `h`, matching `playbook_compiler` distillation loss).
    """
    has_topk = topk_ids is not None or topk_probs is not None
    has_t_logits = teacher_logits is not None
    has_t_h = teacher_h is not None
    n_modes = int(has_topk) + int(has_t_logits) + int(has_t_h)
    if n_modes != 1:
        raise ValueError(
            "Provide exactly one teacher source: (topk_ids + topk_probs), teacher_logits, or teacher_h"
        )
    if has_topk and (topk_ids is None or topk_probs is None):
        raise ValueError("Both topk_ids and topk_probs must be provided together")
    temp = float(temperature)
    if temp <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature!r}")

    cs = max(1, int(chunk_size))
    orig_shape = h.shape
    d_model = int(orig_shape[-1])
    h_flat_n = int(h.size) // d_model if d_model > 0 else 0
    if h_flat_n == 0:
        return mx.sum(h.astype(mx.float32)) * mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32

    spec, head_fwd, head_bwd, head_gather, _ = _make_head_ops(head, bias=bias, reject_lora_head=True)
    if spec.old_to_perm_mx is not None:
        raise ValueError("PermutedTiedEmbedding is not supported in chunked_forward_kl_loss")

    t_fwd: Callable[[mx.array], mx.array] | None = None
    t_h_2d: mx.array | None = None
    t_logits_2d: mx.array | None = None
    ids_2d: mx.array | None = None
    probs_2d: mx.array | None = None
    k_top = 0

    if has_topk:
        assert topk_ids is not None and topk_probs is not None
        k_top = int(topk_ids.shape[-1])
        ids_2d = mx.stop_gradient(topk_ids.reshape(h_flat_n, k_top).astype(mx.int32))
        probs_2d = mx.stop_gradient(topk_probs.reshape(h_flat_n, k_top).astype(mx.float32))  # guard: allow-fp32
    elif has_t_h:
        assert teacher_h is not None
        t_d = int(teacher_h.shape[-1])
        t_h_2d = mx.stop_gradient(teacher_h.reshape(h_flat_n, t_d))
        if teacher_head is None and teacher_bias is None:
            t_fwd = head_fwd
        else:
            t_src = head if teacher_head is None else teacher_head
            _, t_fwd, _, _, _ = _make_head_ops(t_src, bias=teacher_bias)
    else:
        assert teacher_logits is not None
        v_dim = int(teacher_logits.shape[-1])
        t_logits_2d = mx.stop_gradient(teacher_logits.reshape(h_flat_n, v_dim))

    _, sc_1d = _resolve_weights_and_scale(
        h_flat_n,
        valid_mask=valid_mask,
        token_weights=token_weights,
        extra_valid=None,
        reduction=reduction,
    )
    use_cap = softcap is not None and float(softcap) > 0.0
    cap_f = float(softcap) if use_cap else 0.0
    inv_cap_f = (1.0 / cap_f) if use_cap else 1.0
    inv_t = 1.0 / temp

    def _loss_and_dh(h_in: mx.array) -> tuple[mx.array, mx.array]:
        h_2d = h_in.reshape(h_flat_n, d_model)
        loss_sum = mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32
        dh_parts: list[mx.array] = []
        prev_deps: list[mx.array] | None = None

        for s0 in range(0, h_flat_n, cs):
            s1 = min(h_flat_n, s0 + cs)
            c = s1 - s0
            hc = _chain_chunk_input(h_2d[s0:s1], prev_deps)
            sc_c = sc_1d[s0:s1]

            z_raw = head_fwd(hc)
            z_dt = z_raw.dtype
            z_f32 = z_raw.astype(mx.float32)  # guard: allow-fp32
            if use_cap:
                t_c = mx.tanh(z_f32 * inv_cap_f)
                z_cap = t_c * cap_f
            else:
                t_c = None
                z_cap = z_f32

            z_s = z_cap * inv_t if inv_t != 1.0 else z_cap
            lse_s = mx.logsumexp(z_s, axis=-1, keepdims=True)
            q = mx.exp(z_s - lse_s)

            if has_topk:
                assert ids_2d is not None and probs_2d is not None
                ic = ids_2d[s0:s1]
                pc = probs_2d[s0:s1]
                if renormalize_topk:
                    pc = pc / mx.maximum(
                        mx.sum(pc, axis=-1, keepdims=True),
                        mx.array(1e-12, dtype=mx.float32),  # guard: allow-fp32
                    )
                p_sum = mx.sum(pc, axis=-1)

                z_topk = mx.take_along_axis(z_s, ic, axis=-1)
                ce_tok = p_sum * lse_s[:, 0] - mx.sum(pc * z_topk, axis=-1)
                if include_teacher_entropy:
                    ent_p = -mx.sum(
                        pc * mx.log(mx.maximum(pc, mx.array(1e-12, dtype=mx.float32))),  # guard: allow-fp32
                        axis=-1,
                    )
                    loss_tok = ce_tok - ent_p
                else:
                    loss_tok = ce_tok
                loss_sum = loss_sum + mx.sum(loss_tok * sc_c)

                sc_t = sc_c * inv_t
                if head_gather is not None:
                    if t_c is not None:
                        sech2 = mx.array(1.0, dtype=mx.float32) - t_c * t_c  # guard: allow-fp32
                        dz_pos = q * sech2
                        t_topk = mx.take_along_axis(t_c, ic, axis=-1)
                        sech2_topk = mx.array(1.0, dtype=mx.float32) - t_topk * t_topk  # guard: allow-fp32
                        coeff_p = pc * sech2_topk
                    else:
                        dz_pos = q
                        coeff_p = pc
                    gh_q = p_sum[:, None] * head_bwd(hc, dz_pos, z_dt)
                    w_topk = head_gather(ic.reshape(-1)).reshape(c, k_top, d_model)
                    gh_p = mx.sum(coeff_p[:, :, None] * w_topk, axis=1)
                    dh_c = ((gh_q - gh_p) * sc_t[:, None]).astype(h_in.dtype)
                else:
                    # Generic callable path: scatter-add handles duplicate token IDs cleanly
                    dz_z = p_sum[:, None] * q
                    row_idx = mx.arange(c, dtype=mx.int32)[:, None]
                    dz_z = dz_z.at[row_idx, ic].add(-pc)
                    if t_c is not None:
                        dz_raw = dz_z * (mx.array(1.0, dtype=mx.float32) - t_c * t_c)  # guard: allow-fp32
                    else:
                        dz_raw = dz_z
                    dh_c = (head_bwd(hc, dz_raw, z_dt) * sc_t[:, None]).astype(h_in.dtype)
            else:
                if has_t_h:
                    assert t_h_2d is not None and t_fwd is not None
                    htc = _chain_chunk_input(t_h_2d[s0:s1], prev_deps)
                    zt_raw = t_fwd(htc)
                else:
                    assert t_logits_2d is not None
                    zt_raw = _chain_chunk_input(t_logits_2d[s0:s1], prev_deps)
                zt_cap = _apply_softcap_f32(zt_raw, softcap) if use_cap else zt_raw.astype(mx.float32)  # guard: allow-fp32
                zt_s = zt_cap * inv_t if inv_t != 1.0 else zt_cap
                lse_t = mx.logsumexp(zt_s, axis=-1, keepdims=True)
                p = mx.exp(zt_s - lse_t)

                if include_teacher_entropy:
                    loss_tok = (lse_s[:, 0] - lse_t[:, 0]) + mx.sum(p * (zt_s - z_s), axis=-1)
                else:
                    loss_tok = lse_s[:, 0] - mx.sum(p * z_s, axis=-1)
                loss_sum = loss_sum + mx.sum(loss_tok * sc_c)

                sc_t = sc_c * inv_t
                dz_z = q - p
                if t_c is not None:
                    dz_raw = dz_z * (mx.array(1.0, dtype=mx.float32) - t_c * t_c)  # guard: allow-fp32
                else:
                    dz_raw = dz_z
                dh_c = (head_bwd(hc, dz_raw, z_dt) * sc_t[:, None]).astype(h_in.dtype)

            dh_parts.append(dh_c)
            prev_deps = [loss_sum, dh_c]

        dh_full = mx.concatenate(dh_parts, axis=0).reshape(orig_shape)
        return loss_sum, dh_full

    @mx.custom_function
    def _kl_pair(h_in: mx.array) -> tuple[mx.array, mx.array]:
        return _loss_and_dh(h_in)

    @_kl_pair.vjp
    def _kl_pair_vjp(primals: Any, cotangents: Any, outputs: Any) -> tuple[mx.array]:
        _ = primals
        ct_loss = cotangents[0]
        _, dh = outputs
        return (dh * ct_loss.astype(dh.dtype),)

    loss, _ = _kl_pair(h)
    return loss


# ---------------------------------------------------------------------------
# 4. Single-Pass `@mx.custom_function` OnQ Dynamic KL Loss (arXiv:2610.29378)
# ---------------------------------------------------------------------------


def chunked_dynamic_kl_loss(
    head: Any,
    h: mx.array,
    h_teacher: mx.array,
    t_lse: mx.array,
    t_top_ids: mx.array,
    t_top_probs: mx.array,
    *,
    teacher_head: Any | None = None,
    bias: mx.array | None = None,
    teacher_bias: mx.array | None = None,
    softcap: float | None = None,
    valid_mask: mx.array | None = None,
    token_weights: mx.array | None = None,
    k_cand: int = 20,
    eps_t: float = 1e-8,
    mode: Literal["dynamic", "forward", "reverse"] = "dynamic",
    reduction: Literal["mean", "sum"] = "mean",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> mx.array:
    """Single-pass `@mx.custom_function` `OnQ` Candidate-Wise Dynamic KL (arXiv:2610.29378 Eq. 3).

    Requires a **frozen `head`** (differentiates strictly w.r.t. hidden states `h`; raises
    `ValueError` if `head` is a LoRA-wrapped adapter module).

    For each token in `chunk_size` slices:
      - Forms exact deduplicated candidate union `S_cand = topK_T U topK_S` (no host sync) and
        tail bucket `{bot} = V \\ S_cand` (safely omitted when `|S_cand| == V` or `V == 1`).
      - Computes exact teacher probabilities on student top-K via tiny `[c, k_s, D]` row dot
        product (`exp(z_t_on_s - t_lse)`, zero second full-vocab matmul!).
      - Applies teacher smoothing `p_bar_v = (p_v + eps_t) / (1 + |S| * eps_t)` (`eps_t=1e-8`)
        while keeping student `q_v` and `q_bot` unsmoothed in exact log-space.
      - Uses stop-gradient candidate-wise weight `alpha_v = sg(p_bar_v / (p_bar_v + q_v))`
        (or fixed `1.0`/`0.0` for `mode="forward"`/`"reverse"` ablations) with singularity-free
        analytical `q_bot` gradient chained via `mx.depends` (`O(1)` transient logit RAM in `M`).
    """
    if mode not in VALID_DYNAMIC_KL_MODES:
        raise ValueError(f"Unsupported mode={mode!r}; expected one of {VALID_DYNAMIC_KL_MODES}")

    cs = max(1, int(chunk_size))
    orig_shape = h.shape
    d_model = int(orig_shape[-1])
    h_flat_n = int(h.size) // d_model if d_model > 0 else 0
    if h_flat_n == 0:
        return mx.sum(h.astype(mx.float32)) * mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32

    spec, head_fwd, head_bwd, head_gather, b_f32 = _make_head_ops(head, bias=bias, reject_lora_head=True)
    if spec.old_to_perm_mx is not None:
        raise ValueError("PermutedTiedEmbedding is not supported in chunked_dynamic_kl_loss")

    if teacher_head is None and teacher_bias is None:
        t_fwd, t_gather, t_bias_f32 = head_fwd, head_gather, b_f32
    else:
        t_src = head if teacher_head is None else teacher_head
        t_spec, t_fwd, _, t_gather, t_bias_f32 = _make_head_ops(t_src, bias=teacher_bias)
        if t_spec.old_to_perm_mx is not None:
            raise ValueError("PermutedTiedEmbedding is not supported as teacher_head")

    ht_d = int(h_teacher.shape[-1])
    ht_2d = mx.stop_gradient(h_teacher.reshape(h_flat_n, ht_d))
    lse_t_1d = mx.stop_gradient(t_lse.reshape(h_flat_n).astype(mx.float32))  # guard: allow-fp32
    k_t = int(t_top_ids.shape[-1])
    t_ids_2d = mx.stop_gradient(t_top_ids.reshape(h_flat_n, k_t).astype(mx.int32))
    t_probs_2d = mx.stop_gradient(t_top_probs.reshape(h_flat_n, k_t).astype(mx.float32))  # guard: allow-fp32

    _, sc_1d = _resolve_weights_and_scale(
        h_flat_n,
        valid_mask=valid_mask,
        token_weights=token_weights,
        extra_valid=None,
        reduction=reduction,
    )
    use_cap = softcap is not None and float(softcap) > 0.0
    cap_f = float(softcap) if use_cap else 0.0
    inv_cap_f = (1.0 / cap_f) if use_cap else 1.0
    eps_f = float(eps_t)
    k_cand_req = max(1, int(k_cand))

    def _loss_and_dh(h_in: mx.array) -> tuple[mx.array, mx.array]:
        h_2d = h_in.reshape(h_flat_n, d_model)
        loss_sum = mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32
        dh_parts: list[mx.array] = []
        prev_deps: list[mx.array] | None = None

        for s0 in range(0, h_flat_n, cs):
            s1 = min(h_flat_n, s0 + cs)
            c = s1 - s0
            hc = _chain_chunk_input(h_2d[s0:s1], prev_deps)
            htc = _chain_chunk_input(ht_2d[s0:s1], prev_deps)
            lse_tc = lse_t_1d[s0:s1]
            tid_c = t_ids_2d[s0:s1]
            tp_c = t_probs_2d[s0:s1]
            sc_c = sc_1d[s0:s1]

            # 1. Student full-vocab logits & exact FP32 log-sum-exp
            z_raw = head_fwd(hc)
            z_dt = z_raw.dtype
            v_dim = int(z_raw.shape[-1])
            if v_dim < 1:
                raise ValueError(f"chunked_dynamic_kl_loss requires vocab_size >= 1, got {v_dim}")
            z_f32 = z_raw.astype(mx.float32)  # guard: allow-fp32
            if use_cap:
                t_c = mx.tanh(z_f32 * inv_cap_f)
                z_s = t_c * cap_f
            else:
                t_c = None
                z_s = z_f32
            lse_s = mx.logsumexp(z_s, axis=-1)

            # 2. Student top-k_s candidate IDs (handles v_dim == 1 safely without out-of-bounds argpartition)
            if v_dim == 1:
                k_s = 1
                s_ids = mx.zeros((c, 1), dtype=mx.int32)
            else:
                k_s = min(k_cand_req, v_dim - 1)
                if c > 1 and not _cpu_only_env() and should_use_hist11_topk_metal(c, v_dim, k_s):
                    s_ids = hist11_fp16bin_topk_f32_metal(z_s, k=k_s)
                else:
                    s_ids = mx.argpartition(z_s, kth=-k_s, axis=-1)[:, -k_s:].astype(mx.int32)

            # 3. Exact teacher probs on s_ids via tiny [c, k_s, D] dot product
            if t_gather is not None:
                wt_s = t_gather(s_ids.reshape(-1)).reshape(c, k_s, ht_d)
                z_t_on_s = mx.sum(wt_s * htc.astype(mx.float32)[:, None, :], axis=-1)  # guard: allow-fp32
                if t_bias_f32 is not None:
                    z_t_on_s = z_t_on_s + mx.take(t_bias_f32, s_ids, axis=0)
                if use_cap:
                    z_t_on_s = mx.tanh(z_t_on_s * inv_cap_f) * cap_f
            else:
                zt_full = _apply_softcap_f32(t_fwd(htc), softcap)
                z_t_on_s = mx.take_along_axis(zt_full, s_ids, axis=-1)
                wt_s = None
            p_on_s = mx.exp(mx.minimum(z_t_on_s - lse_tc[:, None], mx.array(0.0, dtype=mx.float32)))  # guard: allow-fp32

            # 4. Exact deduplicated union S_cand = t_top U s_top
            is_new_s = mx.all(s_ids[:, :, None] != tid_c[:, None, :], axis=-1).astype(mx.float32)  # guard: allow-fp32
            m_cand = mx.concatenate([mx.ones((c, k_t), dtype=mx.float32), is_new_s], axis=-1)  # guard: allow-fp32
            cand_ids = mx.concatenate([tid_c, s_ids], axis=-1)
            p_cand_raw = mx.concatenate([tp_c, p_on_s], axis=-1) * m_cand

            # 5. Exact unsmoothed student log-probs on S_cand and exact log-space tail bucket {bot}
            one_f = mx.array(1.0, dtype=mx.float32)  # guard: allow-fp32
            zero_f = mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32
            eps_mx = mx.array(eps_f, dtype=mx.float32)  # guard: allow-fp32
            tiny_f = mx.array(1e-30, dtype=mx.float32)  # guard: allow-fp32

            z_cand = mx.take_along_axis(z_s, cand_ids, axis=-1)
            log_q_cand = z_cand - lse_s[:, None]
            q_cand = mx.exp(log_q_cand) * m_cand

            card_cand = mx.sum(m_cand, axis=-1)
            has_tail = card_cand < float(v_dim)
            has_tail_f = has_tail.astype(mx.float32)  # guard: allow-fp32

            neg_big = mx.full(cand_ids.shape, -mx.inf, dtype=mx.float32)  # guard: allow-fp32
            z_tail = mx.put_along_axis(z_s, cand_ids, neg_big, axis=-1)
            lse_tail_raw = mx.logsumexp(z_tail, axis=-1)
            lse_tail_safe = mx.where(has_tail, lse_tail_raw, zero_f)
            log_q_bot = mx.where(has_tail, lse_tail_safe - lse_s, zero_f)
            q_bot = mx.where(has_tail, mx.exp(log_q_bot), zero_f)
            r_tail = mx.where(has_tail[:, None], mx.exp(z_tail - lse_tail_safe[:, None]), zero_f)

            # 6. Teacher smoothing eps_t on S = S_cand U ({bot} if has_tail else empty)
            p_bot_raw = mx.where(has_tail, mx.maximum(zero_f, one_f - mx.sum(p_cand_raw, axis=-1)), zero_f)
            card_s = card_cand + has_tail_f
            norm_t = one_f + card_s * eps_mx

            p_bar_cand = ((p_cand_raw + eps_mx) / norm_t[:, None]) * m_cand
            p_bar_bot = mx.where(has_tail, (p_bot_raw + eps_mx) / norm_t, zero_f)

            log_p_bar_cand = mx.log(mx.maximum(p_bar_cand, tiny_f)) * m_cand
            log_p_bar_bot = mx.where(has_tail, mx.log(mx.maximum(p_bar_bot, tiny_f)), zero_f)

            # 7. Stop-gradient candidate-wise weight alpha_v = sg(p_bar / (p_bar + q))
            if mode == "dynamic":
                alpha_cand = mx.stop_gradient(
                    p_bar_cand / mx.maximum(p_bar_cand + q_cand, tiny_f)
                ) * m_cand
                alpha_bot = mx.stop_gradient(
                    mx.where(has_tail, p_bar_bot / mx.maximum(p_bar_bot + q_bot, tiny_f), zero_f)
                )
            elif mode == "forward":
                alpha_cand = m_cand
                alpha_bot = has_tail_f
            else:
                alpha_cand = mx.zeros_like(m_cand)
                alpha_bot = mx.zeros((c,), dtype=mx.float32)  # guard: allow-fp32

            # 8. OnQ Eq. 3 Loss per token (zero {bot} terms cleanly when |S_cand| == V)
            diff_cand = log_p_bar_cand - log_q_cand
            loss_cand = mx.sum(
                m_cand * (alpha_cand * p_bar_cand * diff_cand - (one_f - alpha_cand) * q_cand * diff_cand),
                axis=-1,
            )
            diff_bot = mx.where(has_tail, log_p_bar_bot - log_q_bot, zero_f)
            loss_bot = mx.where(
                has_tail,
                alpha_bot * p_bar_bot * diff_bot - (one_f - alpha_bot) * q_bot * diff_bot,
                zero_f,
            )
            loss_sum = loss_sum + mx.sum((loss_cand + loss_bot) * sc_c)

            # 9. Exact singularity-free analytical gradient d(loss_tok)/dz_s:
            #    c_v = q_v * dL/dq_v = -alpha_v * p_bar_v + (1 - alpha_v) * q_v * (log_q_v - log_p_bar_v + 1)
            #    g_bar = sum_{v in S} c_v
            c_cand = m_cand * (
                -alpha_cand * p_bar_cand + (one_f - alpha_cand) * q_cand * (-diff_cand + one_f)
            )
            c_bot = mx.where(
                has_tail,
                -alpha_bot * p_bar_bot + (one_f - alpha_bot) * q_bot * (-diff_bot + one_f),
                zero_f,
            )
            g_bar = mx.sum(c_cand, axis=-1) + c_bot

            coeff_cand = m_cand * (c_cand - q_cand * g_bar[:, None])
            coeff_bot = mx.where(has_tail, c_bot - q_bot * g_bar, zero_f)

            if head_gather is not None:
                if t_c is not None:
                    sech2 = one_f - t_c * t_c
                    t_cand = mx.take_along_axis(t_c, cand_ids, axis=-1)
                    coeff_cand = coeff_cand * (one_f - t_cand * t_cand)
                    r_tail_unit = r_tail * sech2
                else:
                    r_tail_unit = r_tail

                w_t = head_gather(tid_c.reshape(-1)).reshape(c, k_t, d_model)
                if teacher_head is None and wt_s is not None:
                    w_s = wt_s
                else:
                    w_s = head_gather(s_ids.reshape(-1)).reshape(c, k_s, d_model)
                w_cand = mx.concatenate([w_t, w_s], axis=1)
                gh_cand = mx.sum(coeff_cand[:, :, None] * w_cand, axis=1)
                r_w = head_bwd(hc, r_tail_unit, z_dt)
                gh_bot = coeff_bot[:, None] * r_w
                dh_c = ((gh_cand + gh_bot) * sc_c[:, None]).astype(h_in.dtype)
            else:
                dz_z = coeff_bot[:, None] * r_tail
                row_idx = mx.arange(c, dtype=mx.int32)[:, None]
                dz_z = dz_z.at[row_idx, cand_ids].add(coeff_cand)
                if t_c is not None:
                    dz_raw = dz_z * (one_f - t_c * t_c)
                else:
                    dz_raw = dz_z
                dh_c = (head_bwd(hc, dz_raw, z_dt) * sc_c[:, None]).astype(h_in.dtype)

            dh_parts.append(dh_c)
            prev_deps = [loss_sum, dh_c]

        dh_full = mx.concatenate(dh_parts, axis=0).reshape(orig_shape)
        return loss_sum, dh_full

    @mx.custom_function
    def _dynkl_pair(h_in: mx.array) -> tuple[mx.array, mx.array]:
        return _loss_and_dh(h_in)

    @_dynkl_pair.vjp
    def _dynkl_pair_vjp(primals: Any, cotangents: Any, outputs: Any) -> tuple[mx.array]:
        _ = primals
        ct_loss = cotangents[0]
        _, dh = outputs
        return (dh * ct_loss.astype(dh.dtype),)

    loss, _ = _dynkl_pair(h)
    return loss


# ---------------------------------------------------------------------------
# 5. Streaming Calibration Helpers (Zero Full `[B*T, V]` Materialization)
# ---------------------------------------------------------------------------


def chunked_token_entropies(
    head: Any,
    h: mx.array,
    *,
    bias: mx.array | None = None,
    softcap: float | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> mx.array:
    """Compute exact per-token FP32 Shannon entropies `H(p_t)` in `chunk_size` slices (zero `[M, V]` retention)."""
    cs = max(1, int(chunk_size))
    lead_shape = h.shape[:-1]
    d_model = int(h.shape[-1])
    m_tot = int(h.size) // d_model if d_model > 0 else 0
    if m_tot == 0:
        return mx.zeros(lead_shape, dtype=mx.float32)  # guard: allow-fp32

    _, head_fwd, _, _, _ = _make_head_ops(head, bias=bias)
    h_2d = h.reshape(m_tot, d_model)
    ent_parts: list[mx.array] = []
    prev_deps: list[mx.array] | None = None

    for s0 in range(0, m_tot, cs):
        s1 = min(m_tot, s0 + cs)
        hc = _chain_chunk_input(h_2d[s0:s1], prev_deps)
        z_c = _apply_softcap_f32(head_fwd(hc), softcap)
        lse = mx.logsumexp(z_c, axis=-1, keepdims=True)
        log_p = z_c - lse
        p = mx.exp(log_p)
        ent_c = -mx.sum(p * log_p, axis=-1)
        ent_parts.append(ent_c)
        prev_deps = [ent_c]

    return mx.concatenate(ent_parts, axis=0).reshape(lead_shape)


def chunked_hutchinson_head_grad(
    head: Any,
    h_2d: mx.array,
    *,
    inv_scale: float = 1.0,
    bias: mx.array | None = None,
    softcap: float | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> mx.array:
    """Compute unbiased FP32 Rademacher Hutchinson head gradients `g_h` in `chunk_size` slices.

    Eliminates `[M, V]` materialization of logits `z`, probabilities `p`, Rademacher probes `eps`,
    and Fisher score vectors `v = (sqrt(p)*eps - p*sum(sqrt(p)*eps)) * inv_scale` in
    `mixed_bit_calibrator.calibrate_qwen3_hutchinson_kkt`.
    """
    cs = max(1, int(chunk_size))
    m_tot, d_model = int(h_2d.shape[0]), int(h_2d.shape[1])
    if m_tot == 0:
        return mx.zeros((0, d_model), dtype=mx.float32)  # guard: allow-fp32

    _, head_fwd, head_bwd, _, _ = _make_head_ops(head, bias=bias)
    use_cap = softcap is not None and float(softcap) > 0.0
    cap_f = float(softcap) if use_cap else 0.0
    inv_cap_f = (1.0 / cap_f) if use_cap else 1.0
    scale_f = float(inv_scale)

    g_parts: list[mx.array] = []
    prev_deps: list[mx.array] | None = None
    for s0 in range(0, m_tot, cs):
        s1 = min(m_tot, s0 + cs)
        hc = _chain_chunk_input(h_2d[s0:s1], prev_deps)
        z_raw = head_fwd(hc)
        z_dt = z_raw.dtype
        z_f32 = z_raw.astype(mx.float32)  # guard: allow-fp32
        if use_cap:
            t_c = mx.tanh(z_f32 * inv_cap_f)
            z_c = t_c * cap_f
        else:
            t_c = None
            z_c = z_f32

        lse = mx.logsumexp(z_c, axis=-1, keepdims=True)
        p_c = mx.exp(z_c - lse)
        eps_c = (mx.random.randint(0, 2, shape=p_c.shape) * 2 - 1).astype(mx.float32)  # guard: allow-fp32
        sp_c = mx.sqrt(mx.maximum(p_c, 0.0)) * eps_c
        v_c = sp_c - p_c * mx.sum(sp_c, axis=-1, keepdims=True)
        if t_c is not None:
            v_c = v_c * (mx.array(1.0, dtype=mx.float32) - t_c * t_c)  # guard: allow-fp32
        g_c = (head_bwd(hc, v_c, z_dt) * scale_f).astype(mx.float32)  # guard: allow-fp32
        g_parts.append(g_c)
        prev_deps = [g_c]

    return mx.concatenate(g_parts, axis=0)


__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "VALID_DYNAMIC_KL_MODES",
    "VALID_HEAD_PRECISIONS",
    "chunked_ce_loss",
    "chunked_dynamic_kl_loss",
    "chunked_forward_kl_loss",
    "chunked_hutchinson_head_grad",
    "chunked_token_entropies",
    "is_sliceable_lm_head",
    "project_candidate_head_rows",
]

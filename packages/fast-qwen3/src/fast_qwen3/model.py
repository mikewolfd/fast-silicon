"""Hybrid `GatedDeltaNet` + Full-Attention + `SparseMoeBlock` `FastQwen3Model` for Qwen3.5 & Qwen3.6."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
import gc
import glob
import json
import math
import os
from pathlib import Path
import struct
from typing import Any, Literal

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from fast_shared.chunked_head import project_candidate_head_rows
from fast_shared.cold_head import ColdLMHead, _TILE_ROWS as _COLD_LM_HEAD_TILE_ROWS
from fast_shared.exact_linear_kernels import multi_row_gemv_exact_bf16, multi_row_qmv_exact_bf16
from fast_shared.kv_quant import (
    KVMode,
    QuantizedKVCache,
    _bf16_sdpa_with_lse,
    get_hadamard_bank,
    kv_dequant_eval_disabled,
    normalize_kv_mode,
)
from fast_shared._kv_decode_metal import merge_attention_lse_log2
from fast_shared.kv_sketch import (
    ROPE_QWEN35_D256,
    RoPEProfile,
    SketchKVCache,
    can_use_sparse_gather_4d,
    can_use_sparse_gather_4d_quant_ht,
    sparse_gather_sdpa_4d_metal,
    sparse_gather_sdpa_4d_quant_ht_metal,
    zero_copy_gather_disabled,
)
from fast_shared.moe_router_metal import moe_gate_logits_fp32

from ._mpp_linear import install_qwen_mpp_linears
from .gdn_kernels import (
    GDN_BLK32_STATE_MODES,
    ReplaySsmRingBuffer,
    dequantize_gdn_state,
    gdn_chunkwise_wy_prefill,
    gdn_delta_update,
    gdn_layer_state_mode,
    gdn_replay_ssm_flush,
    gdn_tree_wy_verify,
    normalize_gdn_chunkwise_wy_mode,
    normalize_gdn_state_mode,
    quantize_gdn_state_blk32,
    quantize_gdn_state_ef4,
    resolve_gdn_chunkwise_wy,
    resolve_gdn_state_mode,
    resolve_replay_ssm_policy,
)
from .kernels import (
    RMSNormGated,
    SpecBucketedLinearGroup,
    apply_partial_rope_trig,
    build_additive_causal_mask,
    compute_gdn_gates,
    detect_apple10_d256_force_fused,
    detect_rmsnorm_add_one,
    fused_sigmoid_attn_gate,
    fused_swiglu,
    normalize_gdn_qk,
    permute_q_proj_rows_to_q_gate,
    quantize_gdn_state_int8,
    safe_training_sdpa,
    split_linear_q_proj_to_q_gate,
)
from .tokenizer import DEFAULT_QWEN_VOCAB_SIZE, QwenVocabRemapper


def inspect_safetensor_header_keys(shard_path: str | Path) -> set[str]:
    """Read only the 8-byte + JSON safetensors header (`0` tensor bytes read from disk)."""
    with open(shard_path, "rb") as fp:
        raw_len = fp.read(8)
        if len(raw_len) != 8:
            return set()
        hdr_len = struct.unpack("<Q", raw_len)[0]
        if hdr_len <= 0 or hdr_len > (64 << 20):
            return set()
        hdr = json.loads(fp.read(hdr_len).decode("utf-8"))
    if not isinstance(hdr, dict):
        return set()
    return {str(k) for k in hdr.keys() if k != "__metadata__"}


def normalize_qwen3_weight_key(raw_key: str) -> str | None:
    """Map VLM-wrapped or standalone HF/MLX Qwen3.5/3.6 keys into canonical namespace, dropping vision keys."""
    if raw_key.startswith(("vision_tower.", "model.visual.", "visual.")):
        return None
    if raw_key.startswith("language_model.model."):
        return "model." + raw_key[len("language_model.model.") :]
    if raw_key.startswith("model.language_model."):
        return "model." + raw_key[len("model.language_model.") :]
    if raw_key.startswith("language_model.lm_head."):
        return "lm_head." + raw_key[len("language_model.lm_head.") :]
    if raw_key.startswith("language_model.mtp."):
        return "mtp." + raw_key[len("language_model.mtp.") :]
    if raw_key.startswith("model.mtp."):
        return "mtp." + raw_key[len("model.mtp.") :]
    if raw_key.startswith(("model.", "lm_head.", "mtp.")):
        return raw_key
    if raw_key.startswith(("layers.", "embed_tokens.", "norm.")):
        return "model." + raw_key
    return None


def normalize_lora_stem(raw_key: str) -> tuple[str, str] | None:
    """Normalize PEFT `base_model.model...lora_A.weight` keys into `(canonical_stem, 'lora_A'|'lora_B')`."""
    k = raw_key
    for pfx in ("base_model.model.", "base_model."):
        if k.startswith(pfx):
            k = k[len(pfx) :]
    norm = normalize_qwen3_weight_key(k)
    if norm is None:
        return None
    for tag in ("lora_A", "lora_B", "lora_a", "lora_b"):
        suf_w = f".{tag}.weight"
        suf_d = f".{tag}.default.weight"
        suf_bare = f".{tag}"
        canon_tag = "lora_A" if tag.lower() == "lora_a" else "lora_B"
        if norm.endswith(suf_w):
            return norm[: -len(suf_w)], canon_tag
        if norm.endswith(suf_d):
            return norm[: -len(suf_d)], canon_tag
        if norm.endswith(suf_bare):
            return norm[: -len(suf_bare)], canon_tag
    return None


@dataclass(frozen=True)
class Qwen3Config:
    """Parsed `Qwen3.5` / `Qwen3.6` configuration supporting dense and sparse MoE hybrids."""

    model_type: str = "qwen3_5_text"
    hidden_size: int = 2560
    intermediate_size: int = 9216
    num_hidden_layers: int = 32
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 256
    rms_norm_eps: float = 1e-6
    vocab_size: int = DEFAULT_QWEN_VOCAB_SIZE
    tie_word_embeddings: bool = True
    full_attention_interval: int = 4
    layer_types: tuple[str, ...] = ()
    linear_num_value_heads: int = 32
    linear_num_key_heads: int = 16
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    rope_theta: float = 10000000.0
    partial_rotary_factor: float = 0.25
    attention_bias: bool = False
    # Sparse MoE (`Qwen3.5/3.6-35B-A3B`)
    num_experts: int = 0
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 0
    shared_expert_intermediate_size: int = 0
    # Native 1-layer Multi-Token Prediction (`MTP`)
    mtp_num_hidden_layers: int = 0
    mtp_file: str | None = None

    def __post_init__(self) -> None:
        if not self.layer_types:
            types: list[str] = []
            interval = max(1, int(self.full_attention_interval))
            for i in range(int(self.num_hidden_layers)):
                is_full = ((i + 1) % interval == 0)
                types.append("full_attention" if is_full else "linear_attention")
            object.__setattr__(self, "layer_types", tuple(types))

    @property
    def is_moe(self) -> bool:
        return int(self.num_experts) > 0

    @property
    def rot_dims(self) -> int:
        return int(round(self.head_dim * self.partial_rotary_factor))

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Qwen3Config:
        tcfg = dict(raw.get("text_config") or raw)
        rope_p = dict(tcfg.get("rope_parameters") or tcfg.get("rope_scaling") or {})
        num_layers = int(tcfg.get("num_hidden_layers", 32))
        num_q = int(tcfg.get("num_attention_heads", 16))
        hidden = int(tcfg.get("hidden_size", 2560))
        head_dim = int(tcfg.get("head_dim") or (hidden // max(1, num_q)))
        tie_val = tcfg.get("tie_word_embeddings", raw.get("tie_word_embeddings", True))
        raw_ltypes = tcfg.get("layer_types")
        ltypes = tuple(str(x) for x in raw_ltypes[:num_layers]) if isinstance(raw_ltypes, Sequence) and not isinstance(raw_ltypes, str) else ()
        extra_t = raw.get("mlx_lm_extra_tensors")
        mtp_file = raw.get("mtp_file") or (extra_t.get("mtp_file") if isinstance(extra_t, Mapping) else None)
        mtp_layers = int(tcfg.get("mtp_num_hidden_layers", raw.get("mtp_num_hidden_layers", 0)) or 0)
        return cls(
            model_type=str(tcfg.get("model_type", raw.get("model_type", "qwen3_5_text"))),
            hidden_size=hidden,
            intermediate_size=int(tcfg.get("intermediate_size", hidden * 3)),
            num_hidden_layers=num_layers,
            num_attention_heads=num_q,
            num_key_value_heads=int(tcfg.get("num_key_value_heads", num_q)),
            head_dim=head_dim,
            rms_norm_eps=float(tcfg.get("rms_norm_eps", 1e-6)),
            vocab_size=int(tcfg.get("vocab_size", DEFAULT_QWEN_VOCAB_SIZE)),
            tie_word_embeddings=bool(tie_val),
            full_attention_interval=int(tcfg.get("full_attention_interval", 4)),
            layer_types=ltypes,
            linear_num_value_heads=int(tcfg.get("linear_num_value_heads", num_q * 2)),
            linear_num_key_heads=int(tcfg.get("linear_num_key_heads", num_q)),
            linear_key_head_dim=int(tcfg.get("linear_key_head_dim", 128)),
            linear_value_head_dim=int(tcfg.get("linear_value_head_dim", 128)),
            linear_conv_kernel_dim=int(tcfg.get("linear_conv_kernel_dim", 4)),
            rope_theta=float(rope_p.get("rope_theta", tcfg.get("rope_theta", 10000000.0))),
            partial_rotary_factor=float(rope_p.get("partial_rotary_factor", tcfg.get("partial_rotary_factor", 0.25))),
            attention_bias=bool(tcfg.get("attention_bias", False)),
            num_experts=int(tcfg.get("num_experts", tcfg.get("num_local_experts", 0)) or 0),
            num_experts_per_tok=int(tcfg.get("num_experts_per_tok", 8)),
            moe_intermediate_size=int(tcfg.get("moe_intermediate_size", 0) or 0),
            shared_expert_intermediate_size=int(tcfg.get("shared_expert_intermediate_size", 0) or 0),
            mtp_num_hidden_layers=mtp_layers,
            mtp_file=str(mtp_file) if mtp_file else None,
        )


def _use_gdn_metal_override() -> bool | None:
    raw = os.environ.get("FAST_QWEN3_USE_GDN_METAL", "").strip().lower()
    if not raw:
        return None
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return None


_GDN_EXACT_ORDER: ContextVar[bool | None] = ContextVar("fast_qwen3_gdn_exact_order", default=None)
_GDN_FORCE_NATIVE: ContextVar[bool] = ContextVar("fast_qwen3_gdn_force_native", default=False)
_GDN_CHUNKWISE_WY: ContextVar[bool | str | None] = ContextVar("fast_qwen3_gdn_chunkwise_wy", default=None)
_EXACT_VERIFY_MODE: ContextVar[bool] = ContextVar("fast_qwen3_exact_verify_mode", default=False)
_GDN_EXACT_AUTO_MAX_T: int = 16


@lru_cache(maxsize=1)
def _auto_exact_gdn_min_t() -> int:
    """Minimum `s_len` for default auto `exact_order=True` FP32 Metal GDN (`fs-viwu`).

    - Apple10 (M5) or MLX >= 0.32.5: `min_t = 1` (+2.0% Qwen3.5-4B / +2.5% OvisOCR2 on Base M5
      and eliminates MLX 0.32.5 `mx.fast.gated_delta_update` drift).
    - Earlier Apple Silicon on MLX < 0.32.5 (e.g., M4 Pro / MLX 0.32.4): `min_t = 2` so `T=1`
      retains native `mx.fast.gated_delta_update` throughput (`1.00x`) while `T=2..16` verify
      gets single-pass `exact_order=True` (`0.0 ULP`). Explicit `exact_gdn_order(True)` forces
      `T>=1` everywhere.
    """
    ver_raw = str(getattr(mx, "__version__", "") or "")
    ver_parts: list[int] = []
    for tok in ver_raw.split(".")[:3]:
        digits = "".join(ch for ch in tok if ch.isdigit())
        if not digits:
            break
        ver_parts.append(int(digits))
    while len(ver_parts) < 3:
        ver_parts.append(0)
    if tuple(ver_parts[:3]) >= (0, 32, 5):
        return 1
    try:
        dev_info = mx.device_info() if hasattr(mx, "device_info") else {}
        arch = str(dev_info.get("architecture", "") or "").lower()
        if "applegpu_g17" in arch or "apple10" in arch or "m5" in arch:
            return 1
    except Exception:
        pass
    return 2


@contextmanager
def exact_gdn_order(enabled: bool = True) -> Iterator[None]:
    """Force bit-exact multi-token GDN recurrence (`True`) or native fallback (`False`) within a block."""
    token = _GDN_EXACT_ORDER.set(bool(enabled))
    try:
        yield
    finally:
        _GDN_EXACT_ORDER.reset(token)


@contextmanager
def chunkwise_wy_gdn(mode: bool | str = "on") -> Iterator[None]:
    """Set Chunkwise WY GDN prefill mode (`'auto'`, `'on'`, `'off'`, or bool) within a block."""
    norm_mode = normalize_gdn_chunkwise_wy_mode(mode)
    token = _GDN_CHUNKWISE_WY.set(norm_mode)
    try:
        yield
    finally:
        _GDN_CHUNKWISE_WY.reset(token)


@contextmanager
def exact_verify_context(enabled: bool = True) -> Iterator[None]:
    """Enable 0.0-ULP `B=1` multi-token verify (`multi_row_qmv_exact_bf16` + `exact_gdn_order(True)` + singleton SDPA)."""
    tok_v = _EXACT_VERIFY_MODE.set(bool(enabled))
    tok_g = _GDN_EXACT_ORDER.set(True) if enabled else None
    try:
        yield
    finally:
        if tok_g is not None:
            _GDN_EXACT_ORDER.reset(tok_g)
        _EXACT_VERIFY_MODE.reset(tok_v)


def should_use_apple10_force_fused_sdpa(
    use_apple10_force_fused: bool,
    q: mx.array,
    k: mx.array,
) -> bool:
    """Gate Apple10 D=256 `force_fused=True` SDPA strictly to GPU calls with `q_len * gqa <= 32`."""
    if not use_apple10_force_fused or int(q.shape[-1]) != 256:
        return False
    dev = mx.default_device()
    if getattr(dev, "type", dev) != mx.DeviceType.gpu:
        return False
    h_q = int(q.shape[1])
    h_kv = max(1, int(k.shape[1]))
    gqa = max(1, h_q // h_kv)
    return (int(q.shape[2]) * gqa) <= 32


def _exact_verify_linear(mod: Any, x: mx.array) -> mx.array:
    """Project `x` with single-row MLX rounding (`multi_row_qmv_exact_bf16` / `multi_row_gemv_exact_bf16`)."""
    raw_mod = (
        mod.linear
        if (hasattr(mod, "linear") and isinstance(mod.linear, (nn.QuantizedLinear, nn.Linear)))
        else mod
    )
    orig_shape = x.shape
    in_d = int(orig_shape[-1])
    n_rows = int(x.size // in_d) if in_d > 0 else 0
    if n_rows <= 1:
        return mod(x)
    x_3d = x if x.ndim == 3 else x.reshape(1, n_rows, in_d)
    result: mx.array | None = None
    if isinstance(raw_mod, nn.QuantizedLinear):
        biases = getattr(raw_mod, "biases", None)
        if raw_mod.mode == "affine" and biases is not None and 2 <= n_rows <= 16:
            result = multi_row_qmv_exact_bf16(
                x_3d,
                raw_mod.weight,
                raw_mod.scales,
                biases,
                group_size=int(raw_mod.group_size),
                bits=int(raw_mod.bits),
            )
    elif isinstance(raw_mod, nn.Linear):
        if 2 <= n_rows <= 16:
            result = multi_row_gemv_exact_bf16(x_3d, raw_mod.weight)
    if result is not None:
        bias = getattr(raw_mod, "bias", None)
        if bias is not None:
            result = result + bias
        return result.reshape(*orig_shape[:-1], int(result.shape[-1]))
    flat = x.reshape(n_rows, 1, in_d)
    pieces = [raw_mod(flat[j : j + 1]) for j in range(n_rows)]
    return mx.concatenate(pieces, axis=0).reshape(*orig_shape[:-1], int(pieces[0].shape[-1]))


def _apply_maybe_exact_linear(mod: Any, x: mx.array) -> mx.array:
    if _EXACT_VERIFY_MODE.get() and x.ndim == 3 and int(x.shape[0]) == 1 and 2 <= int(x.shape[1]) <= 16:
        return _exact_verify_linear(mod, x)
    return mod(x)


def _apply_maybe_exact_group(group: Any, x: mx.array) -> dict[str, mx.array]:
    if _EXACT_VERIFY_MODE.get() and x.ndim == 3 and int(x.shape[0]) == 1 and 2 <= int(x.shape[1]) <= 16:
        inner = (
            group.group
            if (hasattr(group, "group") and isinstance(group.group, SpecBucketedLinearGroup))
            else group
        )
        if isinstance(inner, SpecBucketedLinearGroup):
            return inner(x, project_fn=_exact_verify_linear)
    return group(x)


def _exact_verify_embedding_as_linear(
    emb: Any,
    h: mx.array,
    *,
    full_vocab: bool = False,
) -> mx.array:
    """Project `h` `[1, 2..16, D]` through tied `Embedding`/`QuantizedEmbedding`/`PermutedTiedEmbedding` at 0.0 ULP."""
    n_rows = int(h.shape[1])
    result: mx.array | None = None
    if isinstance(emb, PermutedTiedEmbedding):
        use_slice = emb.use_leading_slice and not full_vocab
        if use_slice and emb.has_lead_override:
            if emb.lead_mode == "affine" and emb.lb is not None:
                result = multi_row_qmv_exact_bf16(
                    h,
                    emb.lw,
                    emb.ls,
                    emb.lb,
                    group_size=int(emb.lead_group_size),
                    bits=int(emb.lead_bits),
                )
        elif emb.is_quantized:
            b_src = emb.b_lead if use_slice else emb.biases
            if emb.mode == "affine" and b_src is not None:
                result = multi_row_qmv_exact_bf16(
                    h,
                    emb.w_lead if use_slice else emb.weight,
                    emb.s_lead if use_slice else emb.scales,
                    b_src,
                    group_size=int(emb.group_size),
                    bits=int(emb.bits),
                )
        else:
            w_src = emb.w_lead if use_slice else emb.weight
            result = multi_row_gemv_exact_bf16(h, w_src)
        if result is not None:
            return result
        return mx.concatenate([emb.as_linear(h[:, j : j + 1, :], full_vocab=full_vocab) for j in range(n_rows)], axis=1)

    if isinstance(emb, nn.QuantizedEmbedding):
        biases = getattr(emb, "biases", None)
        if emb.mode == "affine" and biases is not None:
            result = multi_row_qmv_exact_bf16(
                h,
                emb.weight,
                emb.scales,
                biases,
                group_size=int(emb.group_size),
                bits=int(emb.bits),
            )
            if result is not None:
                return result
        return mx.concatenate([emb.as_linear(h[:, j : j + 1, :]) for j in range(n_rows)], axis=1)

    result = multi_row_gemv_exact_bf16(h, emb.weight)
    if result is not None:
        return result
    w_t = emb.weight.T
    return mx.concatenate([mx.matmul(h[:, j : j + 1, :], w_t) for j in range(n_rows)], axis=1)


def _resolve_gdn_exact_order(exact_order: bool | None) -> bool | None:
    """Return explicit `True`/`False` when set by argument or `exact_gdn_order(...)`, else `None` (auto)."""
    if exact_order is not None:
        return bool(exact_order)
    return _GDN_EXACT_ORDER.get()


def _run_gdn_recurrence(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    prev_rec: mx.array | tuple[mx.array, ...] | None,
    *,
    state_mode: str,
    exact_order: bool | None = None,
    chunkwise_wy: bool | str | None = None,
) -> tuple[mx.array, mx.array | tuple[mx.array, ...]]:
    eff_exact = _resolve_gdn_exact_order(exact_order)
    if chunkwise_wy is None:
        ctx_wy = _GDN_CHUNKWISE_WY.get()
        raw_wy: bool | str = "auto" if ctx_wy is None else ctx_wy
    else:
        raw_wy = chunkwise_wy
    eff_wy = normalize_gdn_chunkwise_wy_mode(raw_wy)
    force_native = _GDN_FORCE_NATIVE.get()
    env_metal = False if force_native else _use_gdn_metal_override()
    use_gdn_kernel = (
        state_mode in GDN_BLK32_STATE_MODES
        or (state_mode == "bf16" and env_metal is not False)
        or (env_metal is True)
    )
    b_sz = int(q.shape[0]) if q.ndim >= 1 else 0
    s_len = int(q.shape[1]) if q.ndim >= 2 else 0
    hk = int(q.shape[2]) if q.ndim >= 3 else 0
    dk = int(q.shape[-1]) if q.ndim >= 1 else 0
    hv = int(v.shape[2]) if v.ndim >= 3 else 0
    dv = int(v.shape[3]) if v.ndim >= 4 else 0

    prev_is_fp32_compat = (
        prev_rec is None
        or isinstance(prev_rec, tuple)
        or prev_rec.dtype == mx.float32
    )
    g_is_3d_compat = g.ndim == 3 or (g.ndim == 4 and int(g.shape[-1]) == 1)
    metal_gpu_ok = mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu
    fp32_exact_metal_ok = (
        state_mode == "fp32"
        and dk == 128
        and prev_is_fp32_compat
        and g_is_3d_compat
        and metal_gpu_ok
    )

    if eff_exact is True and s_len >= 1:
        if fp32_exact_metal_ok:
            # Single-launch exact-order FP32 Metal kernel (`_gdn_exact_decode_kernel`, 1*(R+W) state DRAM)
            # preserves full FP32 `g` precision and routes both `T=1` and `T>1` through the identical
            # reduction tree (`0.0 ULP` across `T=1..16` on MLX 0.32.4/Apple9 and MLX 0.32.5/Apple10).
            return gdn_delta_update(
                q,
                k,
                v,
                g,
                beta,
                prev_rec,
                state_mode="fp32",
                exact_order=True,
            )
        if s_len > 1:
            # Fallback for non-128 `dk`, quantized/BF16 states (which requantize per step), or CPU:
            # replay sequential `T=1` steps so outputs and state match `T=1` decode to `0.0 ULP`.
            rec = prev_rec
            ys: list[mx.array] = []
            for j in range(s_len):
                yj, rec = _run_gdn_recurrence(
                    q[:, j : j + 1],
                    k[:, j : j + 1],
                    v[:, j : j + 1],
                    g[:, j : j + 1],
                    beta[:, j : j + 1],
                    rec,
                    state_mode=state_mode,
                    exact_order=False,
                )
                ys.append(yj)
            return mx.concatenate(ys, axis=1), rec

    # fs-viwu: default FP32 dk==128 T<=16 decode/verify on Metal GPU to exact_order=True Metal kernel
    # (min_t=1 on Apple10/MLX>=0.32.5 for +2.0-2.5% M5 decode + cross-MLX parity; min_t=2 on Apple9/MLX<0.32.5
    # to preserve 1.00x M4 Pro T=1 decode; s_len>16/CPU/quant/False always fall back cleanly).
    if (
        eff_exact is None
        and env_metal is not False
        and _auto_exact_gdn_min_t() <= s_len <= _GDN_EXACT_AUTO_MAX_T
        and fp32_exact_metal_ok
    ):
        return gdn_delta_update(
            q,
            k,
            v,
            g,
            beta,
            prev_rec,
            state_mode="fp32",
            exact_order=True,
        )

    # Unconditionally block Chunkwise WY under `_GDN_FORCE_NATIVE` or `FAST_QWEN3_USE_GDN_METAL=0`
    # (`env_metal is False`) so autograd/VJP callers never dispatch into non-differentiable Metal kernels.
    wy_blocked_by_env = force_native or (env_metal is False)
    if (
        not wy_blocked_by_env
        and eff_exact is not True
        and metal_gpu_ok
        and g_is_3d_compat
        and hk > 0
        and hv > 0
        and (hv % hk == 0)
        and resolve_gdn_chunkwise_wy(
            eff_wy,
            t_len=s_len,
            exact_order=False,
            has_mask=False,
            dk=dk,
            dv=dv,
            batch_size=b_sz,
            state_mode=state_mode,
        )
    ):
        return gdn_chunkwise_wy_prefill(
            q,
            k,
            v,
            g,
            beta,
            prev_rec,
            state_mode=state_mode,
            use_kernel=True,
        )

    if use_gdn_kernel:
        return gdn_delta_update(
            q,
            k,
            v,
            g,
            beta,
            prev_rec,
            state_mode=state_mode,
            chunkwise_wy="off",
        )
    if isinstance(prev_rec, tuple):
        prev_dense: mx.array | None = dequantize_gdn_state(prev_rec, dtype=mx.float32)
    else:
        prev_dense = prev_rec
    y, new_rec = mx.fast.gated_delta_update(q, k, v, g, beta, prev_dense)
    if state_mode == "bf16" and new_rec.dtype != mx.bfloat16:
        new_rec = new_rec.astype(mx.bfloat16)
    return y, new_rec


_VALID_GDN_VERIFY_STRATEGIES: frozenset[str] = frozenset({"exact_replay", "trace", "tree_wy_replay"})


def _apply_tree_depthwise_conv1d(
    conv_in: mx.array,
    conv_weight: mx.array,
    parent_ids: mx.array | Sequence[int] | np.ndarray,
    conv_k: int,
) -> mx.array:
    """Apply depthwise causal `conv1d` along tree parent links `[B, N]` without host sync."""
    b_sz = int(conv_in.shape[0])
    hist_len = int(conv_k) - 1
    n_len = int(conv_in.shape[1]) - hist_len
    if isinstance(parent_ids, mx.array):
        p = parent_ids if parent_ids.dtype == mx.int32 else parent_ids.astype(mx.int32)
        p_2d = mx.broadcast_to(p[None, :], (b_sz, n_len)) if p.ndim == 1 else mx.broadcast_to(p, (b_sz, n_len))
    else:
        p_np = np.asarray(parent_ids, dtype=np.int32)
        if p_np.ndim == 1:
            p_np = np.broadcast_to(p_np[None, :], (b_sz, n_len))
        p_2d = mx.array(np.ascontiguousarray(p_np, dtype=np.int32), dtype=mx.int32)

    w_2d = conv_weight[..., 0].astype(mx.float32)  # [C, K]  # guard: allow-fp32
    cur = mx.broadcast_to(mx.arange(n_len, dtype=mx.int32)[None, :], (b_sz, n_len))
    past = mx.zeros((b_sz, n_len), dtype=mx.int32)
    idx_last = hist_len + cur
    acc = mx.take_along_axis(conv_in, idx_last[:, :, None], axis=1).astype(mx.float32) * w_2d[:, conv_k - 1][None, None, :]  # guard: allow-fp32
    neg_one = mx.array(-1, dtype=mx.int32)
    zero_i = mx.array(0, dtype=mx.int32)
    for step in range(1, conv_k):
        in_tree = cur >= 0
        safe_cur = mx.maximum(cur, zero_i)
        next_p = mx.take_along_axis(p_2d, safe_cur, axis=1)
        cur = mx.where(in_tree, next_p, neg_one)
        past = mx.where(cur < 0, past + 1, zero_i)
        tap_idx = mx.where(cur >= 0, hist_len + cur, mx.maximum(hist_len - past, zero_i))
        tap_val = mx.take_along_axis(conv_in, tap_idx[:, :, None], axis=1).astype(mx.float32)  # guard: allow-fp32
        acc = acc + tap_val * w_2d[:, conv_k - 1 - step][None, None, :]
    return acc.astype(conv_in.dtype)


class DeltaSlotCache:
    """Fixed-size `O(1)` depthwise-conv + recurrent state for a `GatedDeltaNet` layer, with zero-GEMM rollback."""

    def __init__(
        self,
        conv_state: mx.array | None = None,
        rec_state: mx.array | None = None,
        *,
        state_mode: str = "fp32",
        rec_codes: mx.array | None = None,
        rec_scales: mx.array | None = None,
        rec_ef: mx.array | None = None,
        verify_strategy: str = "exact_replay",
        replay_window: int = 16,
    ) -> None:
        if verify_strategy not in _VALID_GDN_VERIFY_STRATEGIES:
            raise ValueError(
                f"Unsupported verify_strategy={verify_strategy!r}; expected one of {sorted(_VALID_GDN_VERIFY_STRATEGIES)}"
            )
        if int(replay_window) < 1:
            raise ValueError(f"replay_window must be >= 1, got {replay_window}")
        self.conv_state = conv_state
        self.state_mode: str = normalize_gdn_state_mode(state_mode)
        self.verify_strategy: str = str(verify_strategy)
        self.replay_window: int = int(replay_window)
        self._rec_state: mx.array | None = None
        self.rec_codes: mx.array | None = None
        self.rec_scales: mx.array | None = None
        self.rec_ef: mx.array | None = None
        self._replay_ring: ReplaySsmRingBuffer | None = (
            ReplaySsmRingBuffer(window_size=self.replay_window)
            if self.verify_strategy == "tree_wy_replay"
            else None
        )
        self.record_verify_trace: bool = False
        self._verify_trace: (
            tuple[
                mx.array,
                mx.array,
                mx.array,
                mx.array,
                mx.array,
                mx.array,
                mx.array | tuple[mx.array, ...] | None,
            ]
            | None
        ) = None
        self._tree_wy_pending: (
            tuple[
                mx.array,
                mx.array | None,
                mx.array,
                mx.array,
                mx.array,
                mx.array | Sequence[int] | np.ndarray | None,
            ]
            | None
        ) = None
        self._verify_trace_exact_order: bool = False
        if rec_codes is not None and rec_scales is not None:
            self.rec_state = (rec_codes, rec_scales, rec_ef)
        elif rec_state is not None:
            self.rec_state = rec_state

    @property
    def rec_state(self) -> mx.array | None:
        packed = self._raw_rec_snapshot()
        if isinstance(packed, tuple):
            return dequantize_gdn_state(packed, dtype=mx.float32)
        return packed

    @rec_state.setter
    def rec_state(self, value: mx.array | tuple[mx.array | None, ...] | None) -> None:
        if self._replay_ring is not None:
            self._replay_ring.reset()
        self._tree_wy_pending = None
        mode = self.state_mode
        if value is None:
            self._store_rec_output(None)
            return
        if isinstance(value, tuple):
            if mode == "int8_blk32":
                self._store_rec_output((value[0], value[1]))
            elif mode == "int8_ef4":
                ef = value[2] if len(value) > 2 else None
                if ef is None:
                    ef = mx.zeros((*value[0].shape[:3], int(value[0].shape[3]) // 4), dtype=mx.uint16)
                self._store_rec_output((value[0], value[1], ef))
            else:
                target_dt = mx.bfloat16 if mode == "bf16" else mx.float32
                self._store_rec_output(dequantize_gdn_state(value, dtype=target_dt))
            return
        if (
            mode in GDN_BLK32_STATE_MODES
            and value.ndim == 4
            and int(value.shape[-1]) >= 32
            and int(value.shape[-1]) % 32 == 0
        ):
            self._store_rec_output(
                quantize_gdn_state_ef4(value) if mode == "int8_ef4" else quantize_gdn_state_blk32(value)
            )
        elif mode == "bf16" and value.dtype != mx.bfloat16:
            self._store_rec_output(value.astype(mx.bfloat16))
        elif mode == "fp32" and value.dtype != mx.float32:
            self._store_rec_output(value.astype(mx.float32))
        else:
            self._store_rec_output(value)

    def _raw_rec_base(self) -> mx.array | tuple[mx.array, ...] | None:
        if self.state_mode in GDN_BLK32_STATE_MODES and self.rec_codes is not None and self.rec_scales is not None:
            if self.rec_ef is not None:
                return (self.rec_codes, self.rec_scales, self.rec_ef)
            return (self.rec_codes, self.rec_scales)
        return self._rec_state

    def flush_replay_ring(self) -> None:
        """Flush any deferred ReplaySSM ring entries into base `rec_state` in FP32."""
        if self._replay_ring is not None and self._replay_ring.has_pending:
            flushed = self._replay_ring.flush(
                self._raw_rec_base(),
                state_mode=self.state_mode,
                exact_order=False,
            )
            self._store_rec_output(flushed)

    def _raw_rec_snapshot(self) -> mx.array | tuple[mx.array, ...] | None:
        self.flush_replay_ring()
        return self._raw_rec_base()

    def _store_rec_output(self, new_rec: mx.array | tuple[mx.array, ...] | None) -> None:
        if isinstance(new_rec, tuple):
            self.rec_codes, self.rec_scales = new_rec[0], new_rec[1]
            self.rec_ef = new_rec[2] if len(new_rec) > 2 else None
            self._rec_state = None
        else:
            self._rec_state = new_rec
            self.rec_codes = None
            self.rec_scales = None
            self.rec_ef = None

    def eval_arrays(self) -> list[mx.array]:
        """Return live MLX arrays (`conv_state`, base `rec_state`, and pending ring buffers) without flushing."""
        arrs: list[mx.array] = []
        if self.conv_state is not None:
            arrs.append(self.conv_state)
        base = self._raw_rec_base()
        if isinstance(base, tuple):
            arrs.extend(base)
        elif base is not None:
            arrs.append(base)
        if self._replay_ring is not None and self._replay_ring.has_pending:
            arrs.extend(self._replay_ring.arrays())
        return arrs

    def clear_verify_trace(self, *, discard_pending: bool = False) -> None:
        if self._tree_wy_pending is not None and not discard_pending:
            raise RuntimeError(
                "DeltaSlotCache has uncommitted Tree-WY verify trace; "
                "call commit_full_accepted() / rollback_to_accepted() or clear_verify_trace(discard_pending=True)"
            )
        self._verify_trace = None
        self._tree_wy_pending = None
        self.record_verify_trace = False
        self._verify_trace_exact_order = False

    def commit_full_accepted(self, conv_k: int) -> None:
        """Commit all tokens from a full-accept verify pass (`tree_wy_replay`) or clear legacy trace."""
        if self._tree_wy_pending is not None:
            n_full = int(self._tree_wy_pending[2].shape[1])
            self.rollback_to_accepted(n_full, conv_k, exact_order=False)
            return
        self.clear_verify_trace()

    def rollback_to_accepted(
        self,
        accepted_tokens: int,
        conv_k: int,
        *,
        exact_order: bool | None = None,
        accepted_indices: Sequence[int] | None = None,
    ) -> None:
        """Advance pre-verify state across `accepted_tokens` using already-computed `(q, k, v, g, beta)` (`0` GEMMs)."""
        if self._tree_wy_pending is not None:
            eff_exact_tw = (
                bool(exact_order)
                if exact_order is not None
                else bool(self._verify_trace_exact_order or (_GDN_EXACT_ORDER.get() is True))
            )
            if eff_exact_tw:
                raise ValueError(
                    "DeltaSlotCache tree_wy_replay commit/rollback requires exact_order=False"
                )
            conv_in, orig_conv, k_all, vt_all, g_all, _ = self._tree_wy_pending
            b_sz_tw = int(k_all.shape[0])
            if self._replay_ring is None:
                eff_w = min(self.replay_window, 8) if b_sz_tw >= 16 else self.replay_window
                self._replay_ring = ReplaySsmRingBuffer(window_size=eff_w)
            if accepted_indices is not None:
                idx_list = [int(i) for i in accepted_indices]
                if len(idx_list) != int(accepted_tokens):
                    raise ValueError(
                        f"len(accepted_indices)={len(idx_list)} must equal accepted_tokens={accepted_tokens}"
                    )
                n_acc = len(idx_list)
            else:
                idx_list = None
                n_acc = int(accepted_tokens)
            k_hist = int(conv_k) - 1
            if n_acc <= 0:
                self.conv_state = (
                    orig_conv
                    if orig_conv is not None
                    else mx.contiguous(conv_in[:, :k_hist, :])
                )
                self._replay_ring.record_rollback()
            else:
                if idx_list is None:
                    self.conv_state = mx.contiguous(conv_in[:, n_acc : n_acc + k_hist, :])
                    k_acc = k_all[:, :n_acc]
                    vt_acc = vt_all[:, :n_acc]
                    g_acc = g_all[:, :n_acc]
                else:
                    idx_mx = mx.array(idx_list, dtype=mx.int32)
                    qkv_acc = mx.take(conv_in[:, k_hist:, :], idx_mx, axis=1)
                    hist_qkv = mx.concatenate([conv_in[:, :k_hist, :], qkv_acc], axis=1)
                    self.conv_state = mx.contiguous(hist_qkv[:, -k_hist:, :])
                    k_acc = mx.take(k_all, idx_mx, axis=1)
                    vt_acc = mx.take(vt_all, idx_mx, axis=1)
                    g_acc = mx.take(g_all, idx_mx, axis=1)
                new_base, flushed = self._replay_ring.append_and_maybe_flush(
                    self._raw_rec_base(),
                    k_acc,
                    vt_acc,
                    g=g_acc,
                    state_mode=self.state_mode,
                    exact_order=False,
                )
                if flushed:
                    self._store_rec_output(new_base)
            self.clear_verify_trace(discard_pending=True)
            return

        if self._verify_trace is None:
            raise RuntimeError("No verify trace recorded on DeltaSlotCache")
        conv_in, q, k, v, g, beta, prev_rec = self._verify_trace
        eff_exact: bool | None
        if exact_order is not None:
            eff_exact = bool(exact_order)
        elif self._verify_trace_exact_order:
            eff_exact = True
        else:
            eff_exact = _GDN_EXACT_ORDER.get()
        n_acc = int(accepted_tokens)
        if n_acc <= 0:
            self.conv_state = mx.contiguous(conv_in[:, : conv_k - 1, :])
            self._store_rec_output(prev_rec)
        else:
            self.conv_state = mx.contiguous(conv_in[:, n_acc : n_acc + conv_k - 1, :])
            _, new_rec = _run_gdn_recurrence(
                q[:, :n_acc],
                k[:, :n_acc],
                v[:, :n_acc],
                g[:, :n_acc],
                beta[:, :n_acc],
                prev_rec,
                state_mode=self.state_mode,
                exact_order=eff_exact,
            )
            self._store_rec_output(new_rec)
        self.clear_verify_trace()

    def commit_tree_path(self, accepted_indices: Sequence[int], conv_k: int) -> None:
        """Commit a root-anchored accepted tree path into the ReplaySSM ring (deferred FP32 flush)."""
        self.rollback_to_accepted(
            len(accepted_indices),
            conv_k,
            exact_order=False,
            accepted_indices=accepted_indices,
        )


class GrowingKVCache:
    """Chunk-allocated `O(1)` decode KV cache supporting `bf16`, fused-`qmm` `q8`, `q4_quarot`, and opt-in 32B `Hist11Exact` sketch shortlisting."""

    def __init__(
        self,
        step: int = 256,
        *,
        kv_i8: bool | str = False,
        kv_sketch_k: int | None = None,
        kv_sketch_min_len: int = 16384,
        kv_sketch_n_sinks: int = 16,
        kv_sketch_n_local: int = 128,
        kv_sketch_profile: RoPEProfile = ROPE_QWEN35_D256,
        kv_bf16_window: bool | None = None,
    ) -> None:
        self.step: int = int(step)
        self.kv_mode: KVMode = normalize_kv_mode(kv_i8)
        self.kv_i8: bool = self.kv_mode != "bf16"
        self.use_quarot: bool = self.kv_mode == "q4_quarot"
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.k_scales: mx.array | None = None
        self.v_scales: mx.array | None = None
        self._offset: int = 0
        self._shared_prefix_bf16: tuple[mx.array, mx.array] | None = None
        self.kv_sketch_k: int | None = None if kv_sketch_k is None else int(kv_sketch_k)
        self.kv_sketch_min_len: int = int(kv_sketch_min_len)
        self.kv_sketch_n_sinks: int = int(kv_sketch_n_sinks)
        self.kv_sketch_n_local: int = int(kv_sketch_n_local)
        self.kv_sketch_profile: RoPEProfile = kv_sketch_profile
        self._sketch: SketchKVCache | None = None
        if self.kv_sketch_k is not None:
            if self.kv_sketch_k <= self.kv_sketch_n_sinks + self.kv_sketch_n_local:
                raise ValueError("kv_sketch_k must exceed kv_sketch_n_sinks + kv_sketch_n_local")
        # Default Sink8+Hot32 BF16 window ON for q4_quarot when kv_sketch_k is inactive (`fs-gadf`, `fs-hnqq`)
        eff_bf16_win = self.use_quarot if kv_bf16_window is None else bool(kv_bf16_window)
        use_window = eff_bf16_win and self.kv_sketch_k is None
        self._qcache: QuantizedKVCache | None = (
            QuantizedKVCache(
                step=self.step,
                bits=4 if self.use_quarot else 8,
                group_size=64,
                use_quarot=self.use_quarot,
                bf16_window=use_window,
            )
            if self.kv_mode != "bf16"
            else None
        )

    @property
    def shared_prefix_len(self) -> int:
        if self._qcache is not None:
            return self._qcache.shared_prefix_len
        if self._shared_prefix_bf16 is not None:
            return int(self._shared_prefix_bf16[0].shape[2])
        return 0

    @property
    def offset(self) -> int:
        if self._qcache is not None:
            return self._qcache.offset
        return self.shared_prefix_len + self._offset

    @offset.setter
    def offset(self, value: int) -> None:
        val = int(value)
        if self._qcache is not None:
            if val <= self._qcache.offset:
                self._qcache.rewind_to(val)
            else:
                self._qcache.offset = val
        else:
            pre = self.shared_prefix_len
            self._offset = max(0, val - pre)
        if self._sketch is not None and val < self._sketch.offset:
            self._sketch.rewind_to(val)

    def attach_shared_prefix(self, prefix_cache: GrowingKVCache) -> None:
        """Attach a `B=1` shared-prefix `GrowingKVCache` zero-copy (`1x` KV RAM across all `B` batch slots)."""
        if self._qcache is not None:
            if prefix_cache._qcache is None:
                raise TypeError("Quantized GrowingKVCache requires a quantized prefix_cache")
            self._qcache.attach_shared_prefix(prefix_cache._qcache)
            return
        if prefix_cache._qcache is not None:
            raise TypeError("BF16 GrowingKVCache requires a BF16 prefix_cache")
        if self._offset != 0:
            raise ValueError(f"attach_shared_prefix requires an empty local cache (local offset={self._offset})")
        pre_off = prefix_cache.offset
        if pre_off <= 0:
            self._shared_prefix_bf16 = None
            return
        if prefix_cache._shared_prefix_bf16 is not None:
            kp, vp = prefix_cache._shared_prefix_bf16
            if prefix_cache._offset > 0:
                assert prefix_cache.keys is not None and prefix_cache.values is not None
                kp = mx.concatenate([kp, prefix_cache.keys[:, :, : prefix_cache._offset, :]], axis=2)
                vp = mx.concatenate([vp, prefix_cache.values[:, :, : prefix_cache._offset, :]], axis=2)
        else:
            assert prefix_cache.keys is not None and prefix_cache.values is not None
            kp = prefix_cache.keys[:, :, :pre_off, :]
            vp = prefix_cache.values[:, :, :pre_off, :]
        if int(kp.shape[0]) != 1:
            raise ValueError(f"Shared prefix must have batch size 1, got {kp.shape[0]}")
        self._shared_prefix_bf16 = (kp, vp)

    def detach_shared_prefix(self) -> None:
        """Detach any attached zero-copy shared prefix."""
        if self._qcache is not None:
            self._qcache.detach_shared_prefix()
        else:
            self._shared_prefix_bf16 = None

    def shared_prefix_nbytes(self) -> int:
        if self._qcache is not None:
            return (
                self._qcache._shared_prefix.active_nbytes()
                if self._qcache._shared_prefix is not None
                else 0
            )
        if self._shared_prefix_bf16 is not None:
            return int(self._shared_prefix_bf16[0].nbytes + self._shared_prefix_bf16[1].nbytes)
        return 0

    def _ensure_capacity(self, b: int, h_kv: int, needed: int, d: int, dtype: mx.Dtype) -> int:
        prev = self._offset
        if self.keys is None or needed > int(self.keys.shape[2]) or int(self.keys.shape[0]) != b:
            alloc = ((needed + self.step - 1) // self.step) * self.step
            new_k = mx.zeros((b, h_kv, alloc, d), dtype=dtype)
            new_v = mx.zeros((b, h_kv, alloc, d), dtype=dtype)
            if self.keys is not None and prev > 0 and int(self.keys.shape[0]) == b:
                new_k[:, :, :prev, :] = self.keys[:, :, :prev, :]
                new_v[:, :, :prev, :] = self.values[:, :, :prev, :]  # type: ignore[index]
            self.keys = new_k
            self.values = new_v
        return prev

    def _append_sketch_post_rope(
        self,
        k_post_rope: mx.array,
        *,
        q_prefill: mx.array | None = None,
    ) -> None:
        if self.kv_sketch_k is None:
            return
        b, h_kv, _s, d = k_post_rope.shape
        if b == 1 and d == 256:
            if self._sketch is None:
                self._sketch = SketchKVCache(
                    n_kv_heads=h_kv,
                    head_dim=d,
                    profile=self.kv_sketch_profile,
                    n_sinks=self.kv_sketch_n_sinks,
                    n_local=self.kv_sketch_n_local,
                    k_total=self.kv_sketch_k,
                    cal_tokens=2048,
                )
            self._sketch.append_mx(
                k_post_rope[0],
                q_prefill_mx=q_prefill[0] if q_prefill is not None else None,
            )
        else:
            self._sketch = None

    def _write_bf16(
        self,
        k: mx.array,
        v: mx.array,
        *,
        q_prefill: mx.array | None = None,
        k_sketch: mx.array | None = None,
    ) -> int:
        if self._qcache is not None:
            needed = self._qcache.write(k, v)
            self._append_sketch_post_rope(k if k_sketch is None else k_sketch, q_prefill=q_prefill)
            return needed
        b, h_kv, s, d = k.shape
        needed = self._offset + s
        prev = self._ensure_capacity(b, h_kv, needed, d, k.dtype)
        assert self.keys is not None and self.values is not None
        self.keys[:, :, prev:needed, :] = k
        self.values[:, :, prev:needed, :] = v
        self._offset = needed
        self._append_sketch_post_rope(k if k_sketch is None else k_sketch, q_prefill=q_prefill)
        return needed

    def append_cached_bf16(self, k: mx.array, v: mx.array, *, src_quarot: bool = False) -> None:
        """Append prefilled `BF16` KV slices during prefix restore, adjusting `QuaRot` basis if needed."""
        k_post_rope = (
            get_hadamard_bank(int(k.shape[-1])).transform(k, inverse=True)
            if (src_quarot and self.kv_sketch_k is not None)
            else k
        )
        if src_quarot != self.use_quarot:
            bank = get_hadamard_bank(int(k.shape[-1]))
            k = bank.transform(k, inverse=src_quarot)
            v = bank.transform(v, inverse=src_quarot)
        self._write_bf16(k, v, k_sketch=k_post_rope)

    def append_cached_i8(self, kq: mx.array, ks: mx.array, vq: mx.array, vs: mx.array) -> None:
        """Legacy helper converting symmetric `INT8` + `BF16` scale slices into the active cache."""
        k_bf = kq.astype(mx.bfloat16) * ks.astype(mx.bfloat16)
        v_bf = vq.astype(mx.bfloat16) * vs.astype(mx.bfloat16)
        self.append_cached_bf16(k_bf, v_bf, src_quarot=False)

    def extract_chunk_payload(self, start: int, end: int) -> tuple[Any, ...]:
        """Extract `[start:end]` KV chunk payload for `PrefixTree` (`0` dequantization)."""
        if self._qcache is not None:
            if self._qcache.has_bf16_window:
                return self._qcache.extract_window_payload(start, end)
            kw, ks, kb, vw, vs, vb = self._qcache.slice_quantized(start, end)
            mx.eval(kw, ks, kb, vw, vs, vb)  # guard: allow-eval
            return (self.kv_mode.encode("ascii"), kw, ks, kb, vw, vs, vb)
        assert self.keys is not None and self.values is not None
        kc = mx.contiguous(self.keys[:, :, start:end, :])
        vc = mx.contiguous(self.values[:, :, start:end, :])
        mx.eval(kc, vc)  # guard: allow-eval
        return (kc, vc)

    def append_chunk_payloads(self, chunks: Sequence[tuple[Any, ...]]) -> None:
        """Restore concatenated `PrefixTree` KV chunks (`0` double-quantization when modes match)."""
        if not chunks:
            return
        sample = chunks[0]
        if len(sample) == 3 and sample[0] == b"kv_win_v1":
            if self._qcache is not None:
                self._qcache.append_window_payloads(chunks)
                if self.kv_sketch_k is not None:
                    k_dq, _ = self._qcache.fetch_dequantized(out_dtype=mx.bfloat16)
                    if int(k_dq.shape[0]) == 1:
                        k_sk = (
                            get_hadamard_bank(int(k_dq.shape[-1])).transform(k_dq, inverse=True)
                            if self.use_quarot
                            else k_dq
                        )
                        self._append_sketch_post_rope(k_sk)
                return
            for ch in chunks:
                _, src_bits, src_gs, _, _, _, src_quarot = QuantizedKVCache._parse_window_signature_bytes(ch[1])
                for seg in ch[2]:
                    if seg[0] == b"bf16":
                        self.append_cached_bf16(seg[1], seg[2], src_quarot=src_quarot)
                    elif seg[0] == b"quant":
                        _, kw, ks, kb, vw, vs, vb = seg
                        k_dq = mx.dequantize(kw, ks, kb, group_size=src_gs, bits=src_bits, dtype=mx.bfloat16)
                        v_dq = mx.dequantize(vw, vs, vb, group_size=src_gs, bits=src_bits, dtype=mx.bfloat16)
                        self.append_cached_bf16(k_dq, v_dq, src_quarot=src_quarot)
            return
        if len(sample) == 7 and isinstance(sample[0], (bytes, str)):
            src_mode = sample[0].decode("ascii") if isinstance(sample[0], bytes) else str(sample[0])
            kw_cat = mx.concatenate([ch[1] for ch in chunks], axis=2)
            ks_cat = mx.concatenate([ch[2] for ch in chunks], axis=2)
            kb_cat = mx.concatenate([ch[3] for ch in chunks], axis=2)
            vw_cat = mx.concatenate([ch[4] for ch in chunks], axis=2)
            vs_cat = mx.concatenate([ch[5] for ch in chunks], axis=2)
            vb_cat = mx.concatenate([ch[6] for ch in chunks], axis=2)
            if self._qcache is not None and src_mode == self.kv_mode:
                self._qcache.append_cached_quantized(kw_cat, ks_cat, kb_cat, vw_cat, vs_cat, vb_cat)
                if self.kv_sketch_k is not None and int(kw_cat.shape[0]) == 1:
                    src_bits = 4 if src_mode == "q4_quarot" else 8
                    k_sk = mx.dequantize(kw_cat, ks_cat, kb_cat, group_size=64, bits=src_bits, dtype=mx.bfloat16)
                    if src_mode == "q4_quarot":
                        k_sk = get_hadamard_bank(int(k_sk.shape[-1])).transform(k_sk, inverse=True)
                    self._append_sketch_post_rope(k_sk)
                return
            src_bits = 4 if src_mode == "q4_quarot" else 8
            k_dq = mx.dequantize(kw_cat, ks_cat, kb_cat, group_size=64, bits=src_bits, dtype=mx.bfloat16)
            v_dq = mx.dequantize(vw_cat, vs_cat, vb_cat, group_size=64, bits=src_bits, dtype=mx.bfloat16)
            self.append_cached_bf16(k_dq, v_dq, src_quarot=(src_mode == "q4_quarot"))
            return
        if len(sample) == 4:
            kq_cat = mx.concatenate([ch[0] for ch in chunks], axis=2)
            ks_cat = mx.concatenate([ch[1] for ch in chunks], axis=2)
            vq_cat = mx.concatenate([ch[2] for ch in chunks], axis=2)
            vs_cat = mx.concatenate([ch[3] for ch in chunks], axis=2)
            self.append_cached_i8(kq_cat, ks_cat, vq_cat, vs_cat)
            return
        k_cat = mx.concatenate([ch[0] for ch in chunks], axis=2)
        v_cat = mx.concatenate([ch[1] for ch in chunks], axis=2)
        self.append_cached_bf16(k_cat, v_cat, src_quarot=False)

    def update_and_fetch(
        self,
        k: mx.array,
        v: mx.array,
        *,
        q_prefill: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        needed = self._write_bf16(k, v, q_prefill=q_prefill)
        if self._qcache is not None:
            return self._qcache.fetch_dequantized(out_dtype=k.dtype)
        assert self.keys is not None and self.values is not None
        k_loc = self.keys[:, :, :needed, :]
        v_loc = self.values[:, :, :needed, :]
        if self._shared_prefix_bf16 is not None:
            kp, vp = self._shared_prefix_bf16
            b = int(k_loc.shape[0])
            if b > 1:
                kp = mx.broadcast_to(kp, (b, int(kp.shape[1]), int(kp.shape[2]), int(kp.shape[3])))
                vp = mx.broadcast_to(vp, (b, int(vp.shape[1]), int(vp.shape[2]), int(vp.shape[3])))
            return mx.concatenate([kp, k_loc], axis=2), mx.concatenate([vp, v_loc], axis=2)
        return k_loc, v_loc

    def attend(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        *,
        scale: float,
        mask: str | mx.array | None = "causal",
        use_apple10_force_fused: bool = False,
        allow_kv_sketch: bool = True,
        q_sketch: mx.array | None = None,
        k_sketch: mx.array | None = None,
        valid_lengths: mx.array | Sequence[int] | None = None,
    ) -> mx.array:
        """Write `(k, v)` and execute `fused_quantized_sdpa` (`q8`/`q4_quarot`), quantized 4D gather, or `BF16` Flash SDPA."""
        s_len = int(q.shape[2])
        exact_singleton = bool(
            _EXACT_VERIFY_MODE.get()
            and s_len > 1
            and int(q.shape[0]) == 1
            and mask in (None, "causal")
            and valid_lengths is None
        )
        if self._qcache is not None:
            if exact_singleton:
                q_outs: list[mx.array] = []
                for j in range(s_len):
                    q_outs.append(
                        self.attend(
                            q[:, :, j : j + 1, :],
                            k[:, :, j : j + 1, :],
                            v[:, :, j : j + 1, :],
                            scale=scale,
                            mask="causal",
                            use_apple10_force_fused=use_apple10_force_fused,
                            allow_kv_sketch=allow_kv_sketch,
                            q_sketch=(q_sketch[:, :, j : j + 1, :] if q_sketch is not None else None),
                            k_sketch=(k_sketch[:, :, j : j + 1, :] if k_sketch is not None else None),
                        )
                    )
                return mx.concatenate(q_outs, axis=2)
            q_sk = q if q_sketch is None else q_sketch
            k_sk = k if k_sketch is None else k_sketch
            q_cal = (
                q_sk
                if (
                    allow_kv_sketch
                    and self.kv_sketch_k is not None
                    and (self._sketch is None or not self._sketch.calibrated)
                    and s_len > 1
                )
                else None
            )
            self._append_sketch_post_rope(k_sk, q_prefill=q_cal)
            if (
                allow_kv_sketch
                and self._sketch is not None
                and (self._sketch.calibrated or self._sketch.offset > 0)
                and self.kv_sketch_k is not None
                and s_len == 1
                and int(q.shape[0]) == 1
                and (self._qcache.offset + 1) >= max(self.kv_sketch_min_len, self.kv_sketch_k)
                and not self._qcache.defer_seal_active
                and mask in (None, "causal")
                and abs(float(scale) - (1.0 / math.sqrt(int(q.shape[-1])))) < 1e-6
                and self._qcache.group_size == 64
                and self._qcache.bits in (4, 8)
                and not zero_copy_gather_disabled()
                and mx.metal.is_available()
                and mx.default_device().type == mx.DeviceType.gpu
                and q.dtype == mx.bfloat16
            ):
                self._qcache.write(k, v)
                assert self._qcache.k_w is not None and self._qcache.k_s is not None and self._qcache.k_b is not None
                assert self._qcache.v_w is not None and self._qcache.v_s is not None and self._qcache.v_b is not None
                q_sk_2d = mx.contiguous(q_sk[0, :, 0, :])
                surv = self._sketch.shortlist(q_sk_2d, k_total=self.kv_sketch_k)
                q_2d = mx.contiguous(q[0, :, 0, :])
                k_bank = (self._qcache.k_w, self._qcache.k_s, self._qcache.k_b)
                v_bank = (self._qcache.v_w, self._qcache.v_s, self._qcache.v_b)
                if can_use_sparse_gather_4d_quant_ht(
                    q_2d, k_bank, v_bank, surv, bits=self._qcache.bits, group_size=self._qcache.group_size
                ):
                    out_2d = sparse_gather_sdpa_4d_quant_ht_metal(
                        q_2d,
                        k_bank,
                        v_bank,
                        surv,
                        bits=self._qcache.bits,  # type: ignore[arg-type]
                        slot_id=0,
                        num_splits=4,
                    )
                    return out_2d[None, :, None, :]
                needed = self._qcache.offset
                eff_mask_q: str | mx.array | None = None if mask == "causal" else mask
                from fast_shared.kv_quant import fused_quantized_sdpa  # noqa: PLC0415

                return fused_quantized_sdpa(
                    q,
                    (k_bank[0][:, :, :needed, :], k_bank[1][:, :, :needed, :], k_bank[2][:, :, :needed, :]),
                    (v_bank[0][:, :, :needed, :], v_bank[1][:, :, :needed, :], v_bank[2][:, :, :needed, :]),
                    scale=scale,
                    mask=eff_mask_q,
                    k_bits=self._qcache.bits,
                    k_group_size=self._qcache.group_size,
                    v_bits=self._qcache.bits,
                    v_group_size=self._qcache.group_size,
                )
            return self._qcache.attend(
                q,
                k,
                v,
                scale=scale,
                mask=mask,
                use_apple10_force_fused=should_use_apple10_force_fused_sdpa(
                    use_apple10_force_fused, q, k
                ),
                valid_lengths=valid_lengths,
            )
        if exact_singleton:
            if (allow_kv_sketch and self.kv_sketch_k is not None) or self._shared_prefix_bf16 is not None:
                s_outs: list[mx.array] = []
                for j in range(s_len):
                    s_outs.append(
                        self.attend(
                            q[:, :, j : j + 1, :],
                            k[:, :, j : j + 1, :],
                            v[:, :, j : j + 1, :],
                            scale=scale,
                            mask="causal",
                            use_apple10_force_fused=use_apple10_force_fused,
                            allow_kv_sketch=allow_kv_sketch,
                        )
                    )
                return mx.concatenate(s_outs, axis=2)
            k_all, v_all = self.update_and_fetch(k, v, q_prefill=None)
            prev_off = self.offset - s_len
            eff_ff_single = should_use_apple10_force_fused_sdpa(
                use_apple10_force_fused, q[:, :, :1, :], k_all
            )
            step_outs: list[mx.array] = []
            for j in range(s_len):
                end_j = prev_off + j + 1
                qj = q[:, :, j : j + 1, :]
                kj = k_all[:, :, :end_j, :]
                vj = v_all[:, :, :end_j, :]
                if eff_ff_single:
                    step_outs.append(
                        mx.fast.scaled_dot_product_attention(
                            qj, kj, vj, scale=scale, mask=None, force_fused=True
                        )
                    )
                else:
                    step_outs.append(
                        mx.fast.scaled_dot_product_attention(qj, kj, vj, scale=scale, mask=None)
                    )
            return mx.concatenate(step_outs, axis=2)
        q_cal = (
            q
            if (
                allow_kv_sketch
                and self.kv_sketch_k is not None
                and (self._sketch is None or not self._sketch.calibrated)
                and s_len > 1
            )
            else None
        )
        if self._shared_prefix_bf16 is not None:
            needed_loc = self._write_bf16(k, v, q_prefill=q_cal)
            assert self.keys is not None and self.values is not None
            kp, vp = self._shared_prefix_bf16
            pre_len = int(kp.shape[2])
            b, _, _, d = map(int, q.shape)
            h_kv = int(k.shape[1])
            needed_tot = pre_len + needed_loc
            k_loc = self.keys[:, :, :needed_loc, :]
            v_loc = self.values[:, :, :needed_loc, :]
            eff_mask_sp: str | mx.array | None = None if (s_len == 1 and mask == "causal") else mask
            if s_len <= 8:
                if isinstance(eff_mask_sp, mx.array):
                    mask_pre: str | mx.array | None = eff_mask_sp[..., :pre_len]
                    mask_loc: str | mx.array | None = eff_mask_sp[..., pre_len : pre_len + needed_loc]
                else:
                    mask_pre = None
                    mask_loc = eff_mask_sp
                o_pre, lse_pre = _bf16_sdpa_with_lse(q, kp, vp, scale=scale, mask=mask_pre)
                o_loc, lse_loc = _bf16_sdpa_with_lse(q, k_loc, v_loc, scale=scale, mask=mask_loc)
                return merge_attention_lse_log2(o_pre, lse_pre, o_loc, lse_loc, out_dtype=q.dtype)
            # Prefill (`s_len > 8`): enforce `B * needed >= 8192` / 32 MiB batch-chunking guard (`fs-iw0g`)
            elem_bytes = 4 if q.dtype == mx.float32 else 2
            mat_nbytes = 2 * b * h_kv * needed_tot * d * elem_bytes
            should_chunk = (
                b > 1
                and (not kv_dequant_eval_disabled())
                and (b * needed_tot >= 8192 or mat_nbytes > 32 * 1024 * 1024)
            )
            force_fused_d256 = use_apple10_force_fused and d == 256
            if should_chunk:
                row_bytes = max(1, 2 * h_kv * needed_tot * d * elem_bytes)
                b_chunk = max(1, (32 * 1024 * 1024) // row_bytes)
                out_chunks: list[mx.array] = []
                for b0 in range(0, b, b_chunk):
                    b1 = min(b, b0 + b_chunk)
                    bc = b1 - b0
                    kp_b = mx.broadcast_to(kp, (bc, h_kv, pre_len, d)) if bc > 1 else kp
                    vp_b = mx.broadcast_to(vp, (bc, h_kv, pre_len, d)) if bc > 1 else vp
                    k_ch = mx.concatenate([kp_b, k_loc[b0:b1]], axis=2)
                    v_ch = mx.concatenate([vp_b, v_loc[b0:b1]], axis=2)
                    mask_ch: str | mx.array | None = (
                        eff_mask_sp[b0:b1]
                        if (
                            isinstance(eff_mask_sp, mx.array)
                            and eff_mask_sp.ndim >= 1
                            and int(eff_mask_sp.shape[0]) == b
                        )
                        else eff_mask_sp
                    )
                    if force_fused_d256:
                        out_ch = mx.fast.scaled_dot_product_attention(
                            q[b0:b1], k_ch, v_ch, scale=scale, mask=mask_ch, force_fused=True
                        )
                    else:
                        out_ch = mx.fast.scaled_dot_product_attention(
                            q[b0:b1], k_ch, v_ch, scale=scale, mask=mask_ch
                        )
                    del k_ch, v_ch
                    mx.eval(out_ch)  # guard: allow-eval
                    out_chunks.append(out_ch)
                return mx.concatenate(out_chunks, axis=0)
            kp_b = mx.broadcast_to(kp, (b, h_kv, pre_len, d)) if b > 1 else kp
            vp_b = mx.broadcast_to(vp, (b, h_kv, pre_len, d)) if b > 1 else vp
            k_all_sp = mx.concatenate([kp_b, k_loc], axis=2)
            v_all_sp = mx.concatenate([vp_b, v_loc], axis=2)
            if force_fused_d256:
                return mx.fast.scaled_dot_product_attention(
                    q, k_all_sp, v_all_sp, scale=scale, mask=eff_mask_sp, force_fused=True
                )
            return mx.fast.scaled_dot_product_attention(q, k_all_sp, v_all_sp, scale=scale, mask=eff_mask_sp)
        k_all, v_all = self.update_and_fetch(k, v, q_prefill=q_cal)
        if (
            allow_kv_sketch
            and self._sketch is not None
            and (self._sketch.calibrated or self._sketch.offset > 0)
            and self.kv_sketch_k is not None
            and s_len == 1
            and int(q.shape[0]) == 1
            and self._offset >= max(self.kv_sketch_min_len, self.kv_sketch_k)
            and mask in (None, "causal")
            and abs(float(scale) - (1.0 / math.sqrt(int(q.shape[-1])))) < 1e-6
            and self.keys is not None
            and self.values is not None
            and not zero_copy_gather_disabled()
            and mx.metal.is_available()
            and mx.default_device().type == mx.DeviceType.gpu
            and q.dtype == self.keys.dtype == self.values.dtype == mx.bfloat16
        ):
            q_2d = mx.contiguous(q[0, :, 0, :])
            surv = self._sketch.shortlist(q_2d, k_total=self.kv_sketch_k)
            if can_use_sparse_gather_4d(q_2d, self.keys, self.values, surv, layout="ht"):
                out_2d = sparse_gather_sdpa_4d_metal(
                    q_2d,
                    self.keys,
                    self.values,
                    surv,
                    layout="ht",
                    slot_id=0,
                    num_splits=4,
                )
                return out_2d[None, :, None, :]
        eff_mask: str | mx.array | None = None if (s_len == 1 and mask == "causal") else mask
        if should_use_apple10_force_fused_sdpa(use_apple10_force_fused, q, k_all):
            return mx.fast.scaled_dot_product_attention(
                q, k_all, v_all, scale=scale, mask=eff_mask, force_fused=True
            )
        return mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=scale, mask=eff_mask)

    def sketch_nbytes(self) -> int:
        return self._sketch.active_nbytes() if self._sketch is not None else 0

    def active_nbytes(self, *, include_shared_prefix: bool = False) -> int:
        if self._qcache is not None:
            return self._qcache.active_nbytes(include_shared_prefix=include_shared_prefix)
        total = self.shared_prefix_nbytes() if include_shared_prefix else 0
        if self.keys is None or self._offset <= 0:
            return total
        off = self._offset
        return total + int(self.keys[:, :, :off, :].nbytes + self.values[:, :, :off, :].nbytes)  # type: ignore[index]

    def rewind_to(self, new_offset: int) -> None:
        if self._qcache is not None:
            self._qcache.rewind_to(new_offset)
            if self._sketch is not None and int(new_offset) < self._sketch.offset:
                self._sketch.rewind_to(int(new_offset))
            return
        pre = self.shared_prefix_len
        cur = pre + self._offset
        if new_offset < pre or new_offset > cur:
            raise ValueError(
                f"Invalid rewind offset {new_offset} for current offset {cur} (shared_prefix_len={pre})"
            )
        self._offset = int(new_offset) - pre
        if self._sketch is not None and new_offset < self._sketch.offset:
            self._sketch.rewind_to(new_offset)


@dataclass(frozen=True)
class HybridPrefixSnapshot:
    """Compressed LCP prefix snapshot (`1/4` KV slices + `3/4` `BF16` conv + block-32 `INT8` GDN state)."""

    prefix_tokens: tuple[int, ...]
    layer_states: tuple[Any, ...]


def snapshot_hybrid_cache(
    prefix_tokens: Sequence[int],
    cache: Sequence[DeltaSlotCache | GrowingKVCache],
    *,
    compress_gdn_int8: bool = False,
) -> HybridPrefixSnapshot:
    """Snapshot a `B=1` hybrid cache, keeping shared-prefix GDN states in exact `FP32` by default (opt-in `INT8`)."""
    saved: list[Any] = []
    for entry in cache:
        if isinstance(entry, DeltaSlotCache):
            conv = mx.contiguous(entry.conv_state) if entry.conv_state is not None else None
            packed = entry._raw_rec_snapshot()
            if isinstance(packed, tuple):
                if compress_gdn_int8:
                    arrs = [mx.contiguous(a) for a in packed]
                    mx.eval(*([conv] if conv is not None else []), *arrs)
                    if len(arrs) == 3:
                        saved.append(("gdn_i8ef4", conv, *arrs))
                    else:
                        saved.append(("gdn_i8", conv, *arrs, mx.float32))
                else:
                    rec = mx.contiguous(dequantize_gdn_state(packed, dtype=mx.float32))
                    if conv is not None:
                        mx.eval(conv, rec)
                    else:
                        mx.eval(rec)
                    saved.append(("gdn_raw", conv, rec))
            elif entry._rec_state is None:
                if conv is not None:
                    mx.eval(conv)
                saved.append(("gdn_none", conv))
            elif compress_gdn_int8 and int(entry._rec_state.shape[-1]) % 32 == 0:
                codes, scales = quantize_gdn_state_int8(entry._rec_state)
                if conv is not None:
                    mx.eval(conv, codes, scales)
                else:
                    mx.eval(codes, scales)
                saved.append(("gdn_i8", conv, codes, scales, entry._rec_state.dtype))
            else:
                rec = mx.contiguous(entry._rec_state)
                if conv is not None:
                    mx.eval(conv, rec)
                else:
                    mx.eval(rec)
                saved.append(("gdn_raw", conv, rec))
        elif isinstance(entry, GrowingKVCache):
            off = entry.offset
            if off > 0 and entry._qcache is not None:
                if entry._qcache.has_bf16_window or entry._qcache.defer_seal_active:
                    pl = entry._qcache.extract_window_payload(0, off)
                    saved.append(("kv_qwin", entry.kv_mode, off, pl))
                elif entry._qcache.k_w is not None:
                    kw, ks, kb, vw, vs, vb = entry._qcache.slice_quantized(0, off)
                    mx.eval(kw, ks, kb, vw, vs, vb)
                    saved.append(("kv_q", entry.kv_mode, off, kw, ks, kb, vw, vs, vb))
                else:
                    saved.append(("kv", 0, None, None))
            elif off > 0 and (entry.keys is not None or entry._shared_prefix_bf16 is not None):
                if entry._shared_prefix_bf16 is not None:
                    kp, vp = entry._shared_prefix_bf16
                    if entry._offset > 0 and entry.keys is not None and entry.values is not None:
                        ks = mx.contiguous(mx.concatenate([kp, entry.keys[:, :, : entry._offset, :]], axis=2))
                        vs = mx.contiguous(mx.concatenate([vp, entry.values[:, :, : entry._offset, :]], axis=2))
                    else:
                        ks = mx.contiguous(kp)
                        vs = mx.contiguous(vp)
                else:
                    assert entry.keys is not None and entry.values is not None
                    ks = mx.contiguous(entry.keys[:, :, :off, :])
                    vs = mx.contiguous(entry.values[:, :, :off, :])
                mx.eval(ks, vs)
                saved.append(("kv", off, ks, vs))
            else:
                saved.append(("kv", 0, None, None))
        else:
            raise TypeError(f"Unexpected cache entry {type(entry)}")
    return HybridPrefixSnapshot(prefix_tokens=tuple(int(t) for t in prefix_tokens), layer_states=tuple(saved))


def restore_hybrid_cache(
    snapshot: HybridPrefixSnapshot,
    *,
    batch_size: int = 1,
    kv_step: int = 256,
    kv_i8: bool | str = False,
    gdn_state_mode: str = "auto",
    kv_sketch_k: int | None = None,
    kv_sketch_min_len: int = 16384,
    kv_sketch_n_sinks: int = 16,
    kv_sketch_n_local: int = 128,
    kv_sketch_profile: RoPEProfile = ROPE_QWEN35_D256,
) -> list[DeltaSlotCache | GrowingKVCache]:
    """Materialize an isolated `B=batch_size` hybrid cache from a `HybridPrefixSnapshot`."""
    b = max(1, int(batch_size))
    eff_sketch_k = kv_sketch_k if b == 1 else None
    inferred_dk = 128
    for item in snapshot.layer_states:
        if item[0] in ("gdn_i8", "gdn_i8ef4", "gdn_raw"):
            inferred_dk = int(item[2].shape[-1])
            break
    restored: list[DeltaSlotCache | GrowingKVCache] = []
    for layer_idx, item in enumerate(snapshot.layer_states):
        kind = item[0]
        if kind == "gdn_none":
            conv = item[1]
            c_b = mx.repeat(conv, b, axis=0) if (conv is not None and b > 1) else conv
            eff_mode = gdn_layer_state_mode(
                resolve_gdn_state_mode(gdn_state_mode, batch_size=b, head_k_dim=inferred_dk), layer_idx
            )
            restored.append(DeltaSlotCache(conv_state=c_b, rec_state=None, state_mode=eff_mode))
        elif kind in ("gdn_i8", "gdn_i8ef4"):
            conv, packed = item[1], (item[2], item[3], item[4] if kind == "gdn_i8ef4" else None)
            orig_dtype = item[4] if kind == "gdn_i8" else mx.float32
            dk_i = int(packed[0].shape[-1])
            eff_mode = gdn_layer_state_mode(
                resolve_gdn_state_mode(gdn_state_mode, batch_size=b, head_k_dim=dk_i), layer_idx
            )
            c_b = mx.repeat(conv, b, axis=0) if (conv is not None and b > 1) else conv
            if eff_mode in GDN_BLK32_STATE_MODES:
                codes_b, scales_b, ef_b = (
                    mx.repeat(a, b, axis=0) if (a is not None and b > 1) else a for a in packed
                )
                restored.append(
                    DeltaSlotCache(
                        conv_state=c_b,
                        state_mode=eff_mode,
                        rec_codes=codes_b,
                        rec_scales=scales_b,
                        rec_ef=ef_b,
                    )
                )
            else:
                target_dt = mx.bfloat16 if eff_mode == "bf16" else orig_dtype
                rec1 = dequantize_gdn_state(packed, dtype=target_dt)
                r_b = mx.repeat(rec1, b, axis=0) if b > 1 else rec1
                restored.append(DeltaSlotCache(conv_state=c_b, rec_state=r_b, state_mode=eff_mode))
        elif kind == "gdn_raw":
            _, conv, rec1 = item
            dk_i = int(rec1.shape[-1])
            eff_mode = gdn_layer_state_mode(
                resolve_gdn_state_mode(gdn_state_mode, batch_size=b, head_k_dim=dk_i), layer_idx
            )
            c_b = mx.repeat(conv, b, axis=0) if (conv is not None and b > 1) else conv
            if eff_mode in GDN_BLK32_STATE_MODES and dk_i >= 32 and (dk_i % 32 == 0):
                if eff_mode == "int8_ef4":
                    q_c, q_s, q_ef = quantize_gdn_state_ef4(rec1)
                    codes_b = mx.repeat(q_c, b, axis=0) if b > 1 else q_c
                    scales_b = mx.repeat(q_s, b, axis=0) if b > 1 else q_s
                    ef_b = mx.repeat(q_ef, b, axis=0) if b > 1 else q_ef
                else:
                    q_c, q_s = quantize_gdn_state_blk32(rec1)
                    codes_b = mx.repeat(q_c, b, axis=0) if b > 1 else q_c
                    scales_b = mx.repeat(q_s, b, axis=0) if b > 1 else q_s
                    ef_b = None
                restored.append(
                    DeltaSlotCache(
                        conv_state=c_b,
                        state_mode=eff_mode,
                        rec_codes=codes_b,
                        rec_scales=scales_b,
                        rec_ef=ef_b,
                    )
                )
            else:
                target_dt = mx.bfloat16 if eff_mode == "bf16" else rec1.dtype
                r1 = rec1 if rec1.dtype == target_dt else rec1.astype(target_dt)
                r_b = mx.repeat(r1, b, axis=0) if b > 1 else r1
                restored.append(DeltaSlotCache(conv_state=c_b, rec_state=r_b, state_mode=eff_mode))
        elif kind == "kv_qwin":
            _, src_mode, off, pl = item
            target_mode = normalize_kv_mode(kv_i8)
            kv = GrowingKVCache(
                step=kv_step,
                kv_i8=kv_i8,
                kv_sketch_k=eff_sketch_k,
                kv_sketch_min_len=kv_sketch_min_len,
                kv_sketch_n_sinks=kv_sketch_n_sinks,
                kv_sketch_n_local=kv_sketch_n_local,
                kv_sketch_profile=kv_sketch_profile,
                kv_bf16_window=(target_mode == "q4_quarot" and eff_sketch_k is None),
            )
            if off > 0:
                if b > 1:
                    # Zero-copy 1x shared prefix across all B batch slots (`fs-8pru` / `fs-k7w2`)
                    pre_kv = GrowingKVCache(
                        step=max(1, int(off)),
                        kv_i8=kv_i8,
                        kv_bf16_window=(target_mode == "q4_quarot"),
                    )
                    if pre_kv._qcache is not None:
                        pre_kv._qcache.append_window_payloads([pl], repeat_batch=1)
                    else:
                        _, src_bits, src_gs, _, _, _, src_quarot = QuantizedKVCache._parse_window_signature_bytes(pl[1])
                        for seg in pl[2]:
                            if seg[0] == b"bf16":
                                pre_kv.append_cached_bf16(seg[1], seg[2], src_quarot=src_quarot)
                            elif seg[0] == b"quant":
                                _, kw, ks, kb, vw, vs, vb = seg
                                k_dq = mx.dequantize(kw, ks, kb, group_size=src_gs, bits=src_bits, dtype=mx.bfloat16)
                                v_dq = mx.dequantize(vw, vs, vb, group_size=src_gs, bits=src_bits, dtype=mx.bfloat16)
                                pre_kv.append_cached_bf16(k_dq, v_dq, src_quarot=src_quarot)
                    kv.attach_shared_prefix(pre_kv)
                elif kv._qcache is not None:
                    kv._qcache.append_window_payloads([pl], repeat_batch=1)
                    if kv.kv_sketch_k is not None:
                        k_dq, _ = kv._qcache.fetch_dequantized(out_dtype=mx.bfloat16)
                        k_sk = (
                            get_hadamard_bank(int(k_dq.shape[-1])).transform(k_dq, inverse=True)
                            if kv.use_quarot
                            else k_dq
                        )
                        kv._append_sketch_post_rope(k_sk)
                else:
                    _, src_bits, src_gs, _, _, _, src_quarot = QuantizedKVCache._parse_window_signature_bytes(pl[1])
                    for seg in pl[2]:
                        if seg[0] == b"bf16":
                            kv.append_cached_bf16(seg[1], seg[2], src_quarot=src_quarot)
                        elif seg[0] == b"quant":
                            _, kw, ks, kb, vw, vs, vb = seg
                            k_dq = mx.dequantize(kw, ks, kb, group_size=src_gs, bits=src_bits, dtype=mx.bfloat16)
                            v_dq = mx.dequantize(vw, vs, vb, group_size=src_gs, bits=src_bits, dtype=mx.bfloat16)
                            kv.append_cached_bf16(k_dq, v_dq, src_quarot=src_quarot)
            restored.append(kv)
        elif kind == "kv_q":
            _, src_mode, off, kw, ks, kb, vw, vs, vb = item
            kv = GrowingKVCache(
                step=kv_step,
                kv_i8=kv_i8,
                kv_sketch_k=eff_sketch_k,
                kv_sketch_min_len=kv_sketch_min_len,
                kv_sketch_n_sinks=kv_sketch_n_sinks,
                kv_sketch_n_local=kv_sketch_n_local,
                kv_sketch_profile=kv_sketch_profile,
            )
            if off > 0:
                if b > 1:
                    pre_kv = GrowingKVCache(
                        step=max(1, int(off)),
                        kv_i8=kv_i8,
                        kv_bf16_window=(kv._qcache.has_bf16_window if kv._qcache is not None else False),
                    )
                    if pre_kv._qcache is not None and pre_kv.kv_mode == src_mode:
                        pre_kv._qcache.append_cached_quantized(kw, ks, kb, vw, vs, vb)
                    else:
                        src_bits = 4 if src_mode == "q4_quarot" else 8
                        k_dq = mx.dequantize(kw, ks, kb, group_size=64, bits=src_bits, dtype=mx.bfloat16)
                        v_dq = mx.dequantize(vw, vs, vb, group_size=64, bits=src_bits, dtype=mx.bfloat16)
                        pre_kv.append_cached_bf16(k_dq, v_dq, src_quarot=(src_mode == "q4_quarot"))
                    kv.attach_shared_prefix(pre_kv)
                elif kv._qcache is not None and kv.kv_mode == src_mode:
                    kv._qcache.append_cached_quantized(kw, ks, kb, vw, vs, vb)
                    if kv.kv_sketch_k is not None:
                        src_bits = 4 if src_mode == "q4_quarot" else 8
                        k_sk = mx.dequantize(kw, ks, kb, group_size=64, bits=src_bits, dtype=mx.bfloat16)
                        if src_mode == "q4_quarot":
                            k_sk = get_hadamard_bank(int(k_sk.shape[-1])).transform(k_sk, inverse=True)
                        kv._append_sketch_post_rope(k_sk)
                else:
                    src_bits = 4 if src_mode == "q4_quarot" else 8
                    k_dq = mx.dequantize(kw, ks, kb, group_size=64, bits=src_bits, dtype=mx.bfloat16)
                    v_dq = mx.dequantize(vw, vs, vb, group_size=64, bits=src_bits, dtype=mx.bfloat16)
                    kv.append_cached_bf16(k_dq, v_dq, src_quarot=(src_mode == "q4_quarot"))
            restored.append(kv)
        elif kind == "kv":
            _, off, ks, vs = item
            kv = GrowingKVCache(
                step=kv_step,
                kv_i8=kv_i8,
                kv_sketch_k=eff_sketch_k,
                kv_sketch_min_len=kv_sketch_min_len,
                kv_sketch_n_sinks=kv_sketch_n_sinks,
                kv_sketch_n_local=kv_sketch_n_local,
                kv_sketch_profile=kv_sketch_profile,
            )
            if ks is not None and vs is not None and off > 0:
                if b > 1:
                    if kv._qcache is not None:
                        pre_kv = GrowingKVCache(
                            step=max(1, int(off)),
                            kv_i8=kv_i8,
                            kv_bf16_window=kv._qcache.has_bf16_window,
                        )
                        pre_kv.append_cached_bf16(ks, vs, src_quarot=False)
                        kv.attach_shared_prefix(pre_kv)
                    else:
                        kv._shared_prefix_bf16 = (ks, vs)
                else:
                    kv.append_cached_bf16(ks, vs, src_quarot=False)
            restored.append(kv)
        else:
            raise ValueError(f"Unknown snapshot kind {kind!r}")
    return restored


def compact_hybrid_cache(
    cache: Sequence[DeltaSlotCache | GrowingKVCache],
    keep_rows: Sequence[int],
) -> list[int]:
    """Compact batch axis=0 in-place across all DeltaSlotCache and GrowingKVCache layers."""
    kept = [int(r) for r in keep_rows]
    idx_mx = mx.array(kept, dtype=mx.int32)
    to_eval: list[mx.array] = []
    for entry in cache:
        if isinstance(entry, DeltaSlotCache):
            if entry.conv_state is not None:
                entry.conv_state = mx.take(entry.conv_state, idx_mx, axis=0)
                to_eval.append(entry.conv_state)
            packed = entry._raw_rec_base()
            if isinstance(packed, tuple):
                entry._store_rec_output(tuple(mx.take(a, idx_mx, axis=0) for a in packed))
                to_eval.extend(a for a in (entry.rec_codes, entry.rec_scales, entry.rec_ef) if a is not None)
            elif entry._rec_state is not None:
                entry._rec_state = mx.take(entry._rec_state, idx_mx, axis=0)
                to_eval.append(entry._rec_state)
            if entry._replay_ring is not None and entry._replay_ring.has_pending:
                entry._replay_ring.compact_slots(kept)
                to_eval.extend(entry._replay_ring.arrays())
        elif isinstance(entry, GrowingKVCache):
            if entry.keys is not None:
                entry.keys = mx.take(entry.keys, idx_mx, axis=0)
                to_eval.append(entry.keys)
            if entry.values is not None:
                entry.values = mx.take(entry.values, idx_mx, axis=0)
                to_eval.append(entry.values)
            if entry.k_scales is not None:
                entry.k_scales = mx.take(entry.k_scales, idx_mx, axis=0)
                to_eval.append(entry.k_scales)
            if entry.v_scales is not None:
                entry.v_scales = mx.take(entry.v_scales, idx_mx, axis=0)
                to_eval.append(entry.v_scales)
            qc = entry._qcache
            if qc is not None:
                to_eval.extend(qc.compact_rows(idx_mx))
    if to_eval:
        mx.eval(*to_eval)  # guard: allow-eval
    return kept


def build_linear_from_weights(
    weights: Mapping[str, mx.array],
    stem: str,
    in_dims: int,
    out_dims: int,
    *,
    has_bias: bool = False,
    quantize_bf16_bits: int | None = None,
    quantize_group_size: int = 64,
) -> nn.Module:
    """Build `QuantizedLinear` (when `.scales` present or runtime quant requested) or `Linear`."""
    sc = weights.get(stem + ".scales")
    if sc is not None:
        wq = weights[stem + ".weight"]
        gs = in_dims // int(sc.shape[-1])
        bits = (int(wq.shape[-1]) * 32) // in_dims
        has_qb = (stem + ".biases") in weights
        has_lb = has_bias and ((stem + ".bias") in weights)
        lin = nn.QuantizedLinear(in_dims, out_dims, bias=has_lb, group_size=gs, bits=bits)
        lin.weight = wq
        lin.scales = sc.astype(mx.bfloat16)
        if has_qb:
            lin.biases = weights[stem + ".biases"].astype(mx.bfloat16)
        if has_lb:
            lin.bias = weights[stem + ".bias"].astype(mx.bfloat16)
        return lin

    w_raw = weights[stem + ".weight"].astype(mx.bfloat16)
    has_lb = has_bias and ((stem + ".bias") in weights)
    if quantize_bf16_bits is not None and in_dims % quantize_group_size == 0:
        wq, sc_new, bi_new = mx.quantize(w_raw, group_size=quantize_group_size, bits=quantize_bf16_bits)
        lin_q = nn.QuantizedLinear(
            in_dims, out_dims, bias=has_lb, group_size=quantize_group_size, bits=quantize_bf16_bits
        )
        lin_q.weight = wq
        lin_q.scales = sc_new
        lin_q.biases = bi_new
        if has_lb:
            lin_q.bias = weights[stem + ".bias"].astype(mx.bfloat16)
        return lin_q

    lin_d = nn.Linear(in_dims, out_dims, bias=has_lb)
    lin_d.weight = w_raw
    if has_lb:
        lin_d.bias = weights[stem + ".bias"].astype(mx.bfloat16)
    return lin_d


class SwiGLUMLP(nn.Module):
    """Spec-bucketed `SwiGLU` MLP (`1` GEMM when `gate/up` match bit-width, `2` GEMMs on mixed `OptiQ`)."""

    def __init__(
        self,
        in_dims: int,
        intermediate_dims: int,
        weights: Mapping[str, mx.array],
        prefix: str,
        *,
        enable_fusion: bool = True,
        quantize_bf16_bits: int | None = None,
        quantize_group_size: int = 64,
    ) -> None:
        super().__init__()
        l_gate = build_linear_from_weights(
            weights,
            f"{prefix}.gate_proj",
            in_dims,
            intermediate_dims,
            quantize_bf16_bits=quantize_bf16_bits,
            quantize_group_size=quantize_group_size,
        )
        l_up = build_linear_from_weights(
            weights,
            f"{prefix}.up_proj",
            in_dims,
            intermediate_dims,
            quantize_bf16_bits=quantize_bf16_bits,
            quantize_group_size=quantize_group_size,
        )
        self.gate_up = SpecBucketedLinearGroup(
            [("gate", l_gate), ("up", l_up)],
            enable_fusion=enable_fusion,
        )
        self.down_proj = build_linear_from_weights(
            weights,
            f"{prefix}.down_proj",
            intermediate_dims,
            in_dims,
            quantize_bf16_bits=quantize_bf16_bits,
            quantize_group_size=quantize_group_size,
        )
        self._down_lora: tuple[mx.array, mx.array, float] | None = None

    def clear_lora(self) -> None:
        self.gate_up.clear_lora()
        self._down_lora = None

    def set_lora(
        self,
        *,
        gate: tuple[mx.array, mx.array, float] | None = None,
        up: tuple[mx.array, mx.array, float] | None = None,
        down: tuple[mx.array, mx.array, float] | None = None,
    ) -> None:
        slices: list[tuple[str, mx.array, mx.array, float]] = []
        if gate is not None:
            slices.append(("gate", gate[0], gate[1], gate[2]))
        if up is not None:
            slices.append(("up", up[0], up[1], up[2]))
        self.gate_up.set_lora_slices(slices)
        if down is not None:
            self._down_lora = (
                mx.contiguous(down[0].astype(mx.bfloat16).T),
                mx.contiguous(down[1].astype(mx.bfloat16).T),
                float(down[2]),
            )
        else:
            self._down_lora = None

    def __call__(self, x: mx.array) -> mx.array:
        gu = _apply_maybe_exact_group(self.gate_up, x)
        mid = fused_swiglu(gu["gate"], gu["up"])
        out = _apply_maybe_exact_linear(self.down_proj, mid)
        if self._down_lora is not None:
            la_t, lb_t, sc = self._down_lora
            delta = (mx.matmul(mx.matmul(mid.astype(mx.bfloat16), la_t), lb_t) * sc).astype(out.dtype)
            out = out + delta
        return out


class SparseMoeBlock(nn.Module):
    """Qwen3.5 / Qwen3.6 Sparse MoE (`FP32` top-k softmax over unquantized `gate` + `SwitchGLU` + `shared_expert`)."""

    def __init__(
        self,
        cfg: Qwen3Config,
        weights: Mapping[str, mx.array],
        prefix: str,
        *,
        enable_fusion: bool = True,
        quantize_bf16_bits: int | None = None,
        quantize_group_size: int = 64,
        fp32_router: bool = True,
    ) -> None:
        super().__init__()
        self.num_experts = int(cfg.num_experts)
        self.top_k = int(cfg.num_experts_per_tok)
        self.hidden_size = int(cfg.hidden_size)
        self.moe_inter = int(cfg.moe_intermediate_size)
        self.fp32_router = bool(fp32_router)

        # Router gates stay unquantized BF16 (never runtime-quantized) per CoreAI & Splash invariants,
        # while still loading pre-quantized `.scales` checkpoints cleanly into `nn.QuantizedLinear`.
        self.gate = build_linear_from_weights(
            weights,
            f"{prefix}.gate",
            self.hidden_size,
            self.num_experts,
            has_bias=True,
            quantize_bf16_bits=None,
        )
        self.shared_expert_gate = build_linear_from_weights(
            weights,
            f"{prefix}.shared_expert_gate",
            self.hidden_size,
            1,
            has_bias=True,
            quantize_bf16_bits=None,
        )

        self.shared_expert = SwiGLUMLP(
            self.hidden_size,
            int(cfg.shared_expert_intermediate_size),
            weights,
            f"{prefix}.shared_expert",
            enable_fusion=enable_fusion,
            quantize_bf16_bits=quantize_bf16_bits,
            quantize_group_size=quantize_group_size,
        )

        # Support both `mlx-lm` `switch_mlp.{gate,up,down}_proj` and HF stacked `experts.{gate_up_proj,down_proj}`
        sw_pfx = f"{prefix}.switch_mlp"
        if f"{sw_pfx}.gate_proj.scales" in weights:
            wq_g = weights[f"{sw_pfx}.gate_proj.weight"]
            sc_g = weights[f"{sw_pfx}.gate_proj.scales"].astype(mx.bfloat16)
            self.exp_bits = (int(wq_g.shape[-1]) * 32) // self.hidden_size
            self.exp_gs = self.hidden_size // int(sc_g.shape[-1])
            self.exp_quant = True
            self.gate_w = wq_g
            self.gate_s = sc_g
            self.gate_b = weights.get(f"{sw_pfx}.gate_proj.biases")
            self.up_w = weights[f"{sw_pfx}.up_proj.weight"]
            self.up_s = weights[f"{sw_pfx}.up_proj.scales"].astype(mx.bfloat16)
            self.up_b = weights.get(f"{sw_pfx}.up_proj.biases")
            self.down_w = weights[f"{sw_pfx}.down_proj.weight"]
            self.down_s = weights[f"{sw_pfx}.down_proj.scales"].astype(mx.bfloat16)
            self.down_b = weights.get(f"{sw_pfx}.down_proj.biases")
        elif f"{sw_pfx}.gate_proj.weight" in weights:
            self.exp_quant = False
            self.gate_w = weights[f"{sw_pfx}.gate_proj.weight"].astype(mx.bfloat16)
            self.up_w = weights[f"{sw_pfx}.up_proj.weight"].astype(mx.bfloat16)
            self.down_w = weights[f"{sw_pfx}.down_proj.weight"].astype(mx.bfloat16)
        else:
            gu = weights[f"{prefix}.experts.gate_up_proj"].astype(mx.bfloat16)
            gw, uw = mx.split(gu, 2, axis=1)
            dw = weights[f"{prefix}.experts.down_proj"].astype(mx.bfloat16)
            if quantize_bf16_bits is not None and self.hidden_size % quantize_group_size == 0 and self.moe_inter % quantize_group_size == 0:
                self.exp_quant = True
                self.exp_bits = int(quantize_bf16_bits)
                self.exp_gs = int(quantize_group_size)
                self.gate_w, self.gate_s, self.gate_b = mx.quantize(gw, group_size=self.exp_gs, bits=self.exp_bits)
                self.up_w, self.up_s, self.up_b = mx.quantize(uw, group_size=self.exp_gs, bits=self.exp_bits)
                self.down_w, self.down_s, self.down_b = mx.quantize(dw, group_size=self.exp_gs, bits=self.exp_bits)
            else:
                self.exp_quant = False
                self.gate_w, self.up_w, self.down_w = gw, uw, dw

    def _run_experts(self, x_flat: mx.array, indices: mx.array) -> mx.array:
        # Sort expert assignments so `gather_qmm` / `gather_mm` coalesces expert weight tiles (`sorted_indices=True`).
        n_tok = int(x_flat.shape[0])
        fl = indices.reshape(-1)
        ord_i = mx.argsort(fl)
        inv_i = mx.argsort(ord_i)
        sorted_exp = fl[ord_i].astype(mx.uint32)
        lhs_idx = (ord_i // self.top_k).astype(mx.uint32)
        x_3d = x_flat.reshape(n_tok, 1, self.hidden_size)

        if self.exp_quant:
            g = mx.gather_qmm(
                x_3d,
                self.gate_w,
                self.gate_s,
                self.gate_b,
                lhs_indices=lhs_idx,
                rhs_indices=sorted_exp,
                transpose=True,
                group_size=self.exp_gs,
                bits=self.exp_bits,
                sorted_indices=True,
            )
            u = mx.gather_qmm(
                x_3d,
                self.up_w,
                self.up_s,
                self.up_b,
                lhs_indices=lhs_idx,
                rhs_indices=sorted_exp,
                transpose=True,
                group_size=self.exp_gs,
                bits=self.exp_bits,
                sorted_indices=True,
            )
            act = fused_swiglu(g, u)
            d = mx.gather_qmm(  # guard: allow-lhs-indices
                act,
                self.down_w,
                self.down_s,
                self.down_b,
                rhs_indices=sorted_exp,
                transpose=True,
                group_size=self.exp_gs,
                bits=self.exp_bits,
                sorted_indices=True,
            )
            return d[inv_i].reshape(n_tok, self.top_k, self.hidden_size)

        g_d = mx.gather_mm(
            x_3d,
            mx.swapaxes(self.gate_w, -1, -2),
            lhs_indices=lhs_idx,
            rhs_indices=sorted_exp,
            sorted_indices=True,
        )
        u_d = mx.gather_mm(
            x_3d,
            mx.swapaxes(self.up_w, -1, -2),
            lhs_indices=lhs_idx,
            rhs_indices=sorted_exp,
            sorted_indices=True,
        )
        act_d = fused_swiglu(g_d, u_d)
        d_d = mx.gather_mm(
            act_d,
            mx.swapaxes(self.down_w, -1, -2),
            rhs_indices=sorted_exp,
            sorted_indices=True,
        )
        return d_d[inv_i].reshape(n_tok, self.top_k, self.hidden_size)

    def _project_router_logits(self, proj: nn.Module, x_2d: mx.array) -> mx.array:
        if self.fp32_router:
            if type(proj) is nn.Linear:
                return moe_gate_logits_fp32(
                    x_2d,
                    proj.weight,
                    bias=getattr(proj, "bias", None),
                )
            if type(proj) is nn.QuantizedLinear:
                w_deq = mx.dequantize(
                    proj.weight,
                    proj.scales,
                    getattr(proj, "biases", None),
                    group_size=proj.group_size,
                    bits=proj.bits,
                    mode=proj.mode,
                    dtype=mx.float32,
                )
                return moe_gate_logits_fp32(
                    x_2d,
                    w_deq,
                    bias=getattr(proj, "bias", None),
                )
        return proj(x_2d).astype(mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        orig_shape = x.shape
        n_tok = int(math.prod(orig_shape[:-1]))
        if n_tok == 0:
            return mx.zeros(orig_shape, dtype=x.dtype)
        x_2d = x.reshape(n_tok, self.hidden_size)

        router_logits = self._project_router_logits(self.gate, x_2d)
        neg_idx = mx.argpartition(-router_logits, kth=self.top_k - 1, axis=-1)[:, : self.top_k]
        top_logits = mx.take_along_axis(router_logits, neg_idx, axis=-1)
        scores_f32 = mx.softmax(top_logits, axis=-1, precise=True)

        expert_y = self._run_experts(x_2d, neg_idx.astype(mx.uint32))
        routed = mx.sum(expert_y.astype(mx.float32) * scores_f32[:, :, None], axis=1).astype(x.dtype)

        sh_gate = mx.sigmoid(self._project_router_logits(self.shared_expert_gate, x_2d)).astype(x.dtype)
        shared = sh_gate * self.shared_expert(x_2d)
        return (routed + shared).reshape(orig_shape)


class GatedDeltaLayer(nn.Module):
    """`GatedDeltaNet` (`3/4` of layers) with general spec-bucketing, left-pad invariance, and rollback trace."""

    def __init__(
        self,
        layer_idx: int,
        cfg: Qwen3Config,
        weights: Mapping[str, mx.array],
        *,
        prefix: str | None = None,
        enable_fusion: bool = True,
        quantize_bf16_bits: int | None = None,
        quantize_group_size: int = 64,
    ) -> None:
        super().__init__()
        px = prefix or f"model.layers.{layer_idx}.linear_attn"
        self.num_k_heads = int(cfg.linear_num_key_heads)
        self.num_v_heads = int(cfg.linear_num_value_heads)
        self.head_k_dim = int(cfg.linear_key_head_dim)
        self.head_v_dim = int(cfg.linear_value_head_dim)
        self.conv_k = int(cfg.linear_conv_kernel_dim)
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self._inv_scale = self.head_k_dim**-0.5
        self._rms_eps = 1e-6 * (self._inv_scale * self._inv_scale)

        hidden = int(cfg.hidden_size)
        l_qkv = build_linear_from_weights(
            weights, f"{px}.in_proj_qkv", hidden, self.conv_dim,
            quantize_bf16_bits=quantize_bf16_bits, quantize_group_size=quantize_group_size,
        )
        l_z = build_linear_from_weights(
            weights, f"{px}.in_proj_z", hidden, self.value_dim,
            quantize_bf16_bits=quantize_bf16_bits, quantize_group_size=quantize_group_size,
        )
        l_b = build_linear_from_weights(
            weights, f"{px}.in_proj_b", hidden, self.num_v_heads,
            quantize_bf16_bits=quantize_bf16_bits, quantize_group_size=quantize_group_size,
        )
        l_a = build_linear_from_weights(
            weights, f"{px}.in_proj_a", hidden, self.num_v_heads,
            quantize_bf16_bits=quantize_bf16_bits, quantize_group_size=quantize_group_size,
        )
        self.in_group = SpecBucketedLinearGroup(
            [("qkv", l_qkv), ("z", l_z), ("b", l_b), ("a", l_a)],
            enable_fusion=enable_fusion,
        )
        self.out_proj = build_linear_from_weights(
            weights, f"{px}.out_proj", self.value_dim, hidden,
            quantize_bf16_bits=quantize_bf16_bits, quantize_group_size=quantize_group_size,
        )
        self._out_lora: tuple[mx.array, mx.array, float] | None = None

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_k,
            groups=self.conv_dim,
            padding=0,
        )
        cw = weights[f"{px}.conv1d.weight"].astype(mx.bfloat16)
        # MLX Conv1d expects (out_channels, kernel_size, in_channels // groups) = (conv_dim, conv_k, 1)
        if cw.ndim == 3 and int(cw.shape[1]) == 1 and int(cw.shape[2]) == self.conv_k:
            cw = mx.swapaxes(cw, 1, 2)
        self.conv1d.weight = mx.contiguous(cw)
        self.dt_bias = weights[f"{px}.dt_bias"].astype(mx.float32)
        self.A_log = weights[f"{px}.A_log"].astype(mx.float32)
        self.norm = RMSNormGated(weights[f"{px}.norm.weight"], eps=cfg.rms_norm_eps)
        self.gdn_chunkwise_wy: bool | str = "auto"

    def clear_lora(self) -> None:
        self.in_group.clear_lora()
        self._out_lora = None

    def set_lora(
        self,
        *,
        qkv: tuple[mx.array, mx.array, float] | None = None,
        z: tuple[mx.array, mx.array, float] | None = None,
        b: tuple[mx.array, mx.array, float] | None = None,
        a: tuple[mx.array, mx.array, float] | None = None,
        out: tuple[mx.array, mx.array, float] | None = None,
    ) -> None:
        slices: list[tuple[str, mx.array, mx.array, float]] = []
        for nm, entry in (("qkv", qkv), ("z", z), ("b", b), ("a", a)):
            if entry is not None:
                slices.append((nm, entry[0], entry[1], entry[2]))
        self.in_group.set_lora_slices(slices)
        if out is not None:
            self._out_lora = (
                mx.contiguous(out[0].astype(mx.bfloat16).T),
                mx.contiguous(out[1].astype(mx.bfloat16).T),
                float(out[2]),
            )
        else:
            self._out_lora = None

    def __call__(
        self,
        x: mx.array,
        cache: DeltaSlotCache | None = None,
        *,
        valid_token_scale: mx.array | None = None,
        valid_lengths: mx.array | None = None,
        exact_order: bool | None = None,
        tree_parent_ids: mx.array | Sequence[int] | np.ndarray | None = None,
    ) -> mx.array:
        b_sz, s_len, _ = x.shape
        eff_exact = _resolve_gdn_exact_order(exact_order)
        if (eff_exact is True) and tree_parent_ids is not None:
            raise ValueError("GatedDeltaLayer tree_parent_ids requires exact_order=False")

        ins = _apply_maybe_exact_group(self.in_group, x)
        qkv = ins["qkv"]
        z = ins["z"].reshape(b_sz, s_len, self.num_v_heads, self.head_v_dim)
        b_gate = ins["b"]
        a_gate = ins["a"]

        if valid_token_scale is not None:
            qkv = qkv * valid_token_scale.astype(qkv.dtype)

        use_tree_wy = (eff_exact is not True) and (
            tree_parent_ids is not None
            or (
                cache is not None
                and cache.verify_strategy == "tree_wy_replay"
                and cache.record_verify_trace
            )
        )

        if use_tree_wy:
            orig_conv = None if cache is None else cache.conv_state
            prev_base = None if cache is None else cache._raw_rec_base()
            ring_buf = None if cache is None else cache._replay_ring
            if orig_conv is None:
                conv_in = mx.pad(qkv, [(0, 0), (self.conv_k - 1, 0), (0, 0)])
            else:
                conv_in = mx.concatenate([orig_conv, qkv], axis=1)
            if tree_parent_ids is not None:
                conv_lin = _apply_tree_depthwise_conv1d(
                    conv_in, self.conv1d.weight, tree_parent_ids, self.conv_k
                )
            else:
                conv_lin = self.conv1d(conv_in)
            conv_out = nn.silu(conv_lin)
            if valid_token_scale is not None:
                conv_out = conv_out * valid_token_scale.astype(conv_out.dtype)

            q_raw, k_raw, v_raw = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
            q = q_raw.reshape(b_sz, s_len, self.num_k_heads, self.head_k_dim)
            k = k_raw.reshape(b_sz, s_len, self.num_k_heads, self.head_k_dim)
            v = v_raw.reshape(b_sz, s_len, self.num_v_heads, self.head_v_dim)

            q, k = normalize_gdn_qk(q, k, self._inv_scale, self._rms_eps)
            g, beta = compute_gdn_gates(self.A_log, a_gate, self.dt_bias, b_gate)

            if valid_token_scale is not None:
                vmask = valid_token_scale
                g = mx.where(vmask > 0, g, mx.ones_like(g))
                beta = mx.where(vmask > 0, beta, mx.zeros_like(beta))

            state_mode = cache.state_mode if cache is not None else "fp32"
            y, v_tilde = gdn_tree_wy_verify(
                q,
                k,
                v,
                g,
                beta,
                prev_base,
                tree_parent_ids,
                state_mode=state_mode,
                exact_order=False,
                ring_buffer=ring_buf,
            )
            if cache is not None and (cache.record_verify_trace or tree_parent_ids is not None):
                cache._verify_trace = None
                cache._tree_wy_pending = (conv_in, orig_conv, k, v_tilde, g, tree_parent_ids)
                cache._verify_trace_exact_order = False
        else:
            prev_rec = None if cache is None else cache._raw_rec_snapshot()
            if cache is None or cache.conv_state is None:
                conv_in = mx.pad(qkv, [(0, 0), (self.conv_k - 1, 0), (0, 0)])
            else:
                conv_in = mx.concatenate([cache.conv_state, qkv], axis=1)

            if cache is not None:
                if valid_lengths is not None:
                    # Gather exact last (conv_k - 1) valid tokens per slot (works for len=0, 1..s_len without branching!)
                    tap_offsets = mx.arange(self.conv_k - 1, dtype=mx.int32)[None, :, None]
                    gather_idx = valid_lengths.astype(mx.int32)[:, None, None] + tap_offsets
                    cache.conv_state = mx.contiguous(mx.take_along_axis(conv_in, gather_idx, axis=1))
                else:
                    cache.conv_state = mx.contiguous(conv_in[:, -(self.conv_k - 1) :, :])

            conv_out = nn.silu(self.conv1d(conv_in))
            if valid_token_scale is not None:
                conv_out = conv_out * valid_token_scale.astype(conv_out.dtype)

            q_raw, k_raw, v_raw = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
            q = q_raw.reshape(b_sz, s_len, self.num_k_heads, self.head_k_dim)
            k = k_raw.reshape(b_sz, s_len, self.num_k_heads, self.head_k_dim)
            v = v_raw.reshape(b_sz, s_len, self.num_v_heads, self.head_v_dim)

            q, k = normalize_gdn_qk(q, k, self._inv_scale, self._rms_eps)
            g, beta = compute_gdn_gates(self.A_log, a_gate, self.dt_bias, b_gate)

            if valid_token_scale is not None:
                vmask = valid_token_scale
                g = mx.where(vmask > 0, g, mx.ones_like(g))
                beta = mx.where(vmask > 0, beta, mx.zeros_like(beta))

            if cache is not None and cache.record_verify_trace:
                cache._verify_trace = (conv_in, q, k, v, g, beta, prev_rec)
                cache._tree_wy_pending = None
                cache._verify_trace_exact_order = bool(eff_exact is True)

            state_mode = cache.state_mode if cache is not None else "fp32"
            ctx_wy = _GDN_CHUNKWISE_WY.get()
            eff_wy_arg = ctx_wy if ctx_wy is not None else getattr(self, "gdn_chunkwise_wy", "auto")
            y, new_rec = _run_gdn_recurrence(
                q,
                k,
                v,
                g,
                beta,
                prev_rec,
                state_mode=state_mode,
                exact_order=eff_exact,
                chunkwise_wy=eff_wy_arg,
            )
            if cache is not None:
                cache._store_rec_output(new_rec)

        normed = self.norm(y, z).reshape(b_sz, s_len, self.value_dim)
        res = _apply_maybe_exact_linear(self.out_proj, normed)
        if self._out_lora is not None:
            la_t, lb_t, sc = self._out_lora
            delta = (mx.matmul(mx.matmul(normed.astype(mx.bfloat16), la_t), lb_t) * sc).astype(res.dtype)
            res = res + delta
        return res


class FullAttentionLayer(nn.Module):
    """Gated `GQA` (`1/4` of layers) with `0.0`-ULP `[Q|Gate]` split, spec-bucketing, and autograd VJP guards."""

    def __init__(
        self,
        layer_idx: int,
        cfg: Qwen3Config,
        weights: Mapping[str, mx.array],
        *,
        norm_add_one: bool,
        use_apple10_force_fused: bool = False,
        prefix: str | None = None,
        enable_fusion: bool = True,
        quantize_bf16_bits: int | None = None,
        quantize_group_size: int = 64,
    ) -> None:
        super().__init__()
        px = prefix or f"model.layers.{layer_idx}.self_attn"
        self.num_q_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(cfg.head_dim)
        self.q_dim = self.num_q_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.scale = self.head_dim**-0.5
        self.rot_dims = int(cfg.rot_dims)
        self._use_apple10_force_fused = bool(use_apple10_force_fused)

        hidden = int(cfg.hidden_size)
        has_bias = bool(cfg.attention_bias)
        l_q_interleaved = build_linear_from_weights(
            weights, f"{px}.q_proj", hidden, 2 * self.q_dim, has_bias=has_bias,
            quantize_bf16_bits=quantize_bf16_bits, quantize_group_size=quantize_group_size,
        )
        l_q_only, l_gate_only = split_linear_q_proj_to_q_gate(
            l_q_interleaved, self.num_q_heads, self.head_dim
        )
        l_k = build_linear_from_weights(
            weights, f"{px}.k_proj", hidden, self.kv_dim, has_bias=has_bias,
            quantize_bf16_bits=quantize_bf16_bits, quantize_group_size=quantize_group_size,
        )
        l_v = build_linear_from_weights(
            weights, f"{px}.v_proj", hidden, self.kv_dim, has_bias=has_bias,
            quantize_bf16_bits=quantize_bf16_bits, quantize_group_size=quantize_group_size,
        )
        self.qkvg_group = SpecBucketedLinearGroup(
            [("q", l_q_only), ("k", l_k), ("v", l_v), ("gate", l_gate_only)],
            enable_fusion=enable_fusion,
        )
        self.o_proj = build_linear_from_weights(
            weights, f"{px}.o_proj", self.q_dim, hidden, has_bias=has_bias,
            quantize_bf16_bits=quantize_bf16_bits, quantize_group_size=quantize_group_size,
        )
        self._o_lora: tuple[mx.array, mx.array, float] | None = None

        self.q_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        qw = weights[f"{px}.q_norm.weight"].astype(mx.float32)
        self.q_norm.weight = (qw + 1.0 if norm_add_one else qw).astype(mx.bfloat16)

        self.k_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        kw = weights[f"{px}.k_norm.weight"].astype(mx.float32)
        self.k_norm.weight = (kw + 1.0 if norm_add_one else kw).astype(mx.bfloat16)

        self.rope = nn.RoPE(self.rot_dims, traditional=False, base=cfg.rope_theta)

    def clear_lora(self) -> None:
        self.qkvg_group.clear_lora()
        self._o_lora = None

    def set_lora(
        self,
        *,
        q: tuple[mx.array, mx.array, float] | None = None,
        k: tuple[mx.array, mx.array, float] | None = None,
        v: tuple[mx.array, mx.array, float] | None = None,
        o: tuple[mx.array, mx.array, float] | None = None,
    ) -> None:
        slices: list[tuple[str, mx.array, mx.array, float]] = []
        if q is not None:
            la, lb, sc = q
            bq, bg = permute_q_proj_rows_to_q_gate(lb, self.num_q_heads, self.head_dim)
            slices.append(("q", la, bq, sc))
            slices.append(("gate", la, bg, sc))
        if k is not None:
            slices.append(("k", k[0], k[1], k[2]))
        if v is not None:
            slices.append(("v", v[0], v[1], v[2]))
        self.qkvg_group.set_lora_slices(slices)
        if o is not None:
            self._o_lora = (
                mx.contiguous(o[0].astype(mx.bfloat16).T),
                mx.contiguous(o[1].astype(mx.bfloat16).T),
                float(o[2]),
            )
        else:
            self._o_lora = None

    def __call__(
        self,
        x: mx.array,
        cache: GrowingKVCache | None = None,
        *,
        attn_mask: str | mx.array = "causal",
        rope_trig: tuple[mx.array, mx.array] | None = None,
        rope_offset_delta: int = 0,
        valid_lengths: mx.array | None = None,
        stateless_flash_sdpa: bool = False,
    ) -> mx.array:
        b_sz, s_len, _ = x.shape
        parts = _apply_maybe_exact_group(self.qkvg_group, x)
        q = self.q_norm(parts["q"].reshape(b_sz, s_len, self.num_q_heads, self.head_dim)).transpose(0, 2, 1, 3)
        k = self.k_norm(parts["k"].reshape(b_sz, s_len, self.num_kv_heads, self.head_dim)).transpose(0, 2, 1, 3)
        v = parts["v"].reshape(b_sz, s_len, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        gate = parts["gate"]

        use_quarot = bool(cache is not None and getattr(cache, "use_quarot", False))
        need_sketch_raw = bool(use_quarot and cache is not None and getattr(cache, "kv_sketch_k", None) is not None)
        q_sketch_raw: mx.array | None = None
        k_sketch_raw: mx.array | None = None
        if rope_trig is not None:
            cos_a, sin_a = rope_trig
            q = apply_partial_rope_trig(q, cos_a, sin_a, self.rot_dims)
            k = apply_partial_rope_trig(k, cos_a, sin_a, self.rot_dims)
            if use_quarot:
                if need_sketch_raw:
                    q_sketch_raw, k_sketch_raw = q, k
                bank = get_hadamard_bank(self.head_dim)
                qkv = bank.transform(mx.concatenate([q, k, v], axis=1), inverse=False)
                q, k, v = mx.split(qkv, [self.num_q_heads, self.num_q_heads + self.num_kv_heads], axis=1)
        elif cache is not None:
            # Cached inference: fuse [Q, K] into 1 RoPE kernel launch (+ [Q, K, V] single-launch FWHT-64 under QuaRot)
            qk = mx.concatenate([q, k], axis=1)
            qk = self.rope(qk, offset=cache.offset + int(rope_offset_delta))
            if use_quarot:
                if need_sketch_raw:
                    q_sketch_raw, k_sketch_raw = mx.split(qk, [self.num_q_heads], axis=1)
                bank = get_hadamard_bank(self.head_dim)
                qkv = bank.transform(mx.concatenate([qk, v], axis=1), inverse=False)
                q, k, v = mx.split(qkv, [self.num_q_heads, self.num_q_heads + self.num_kv_heads], axis=1)
            else:
                q, k = mx.split(qk, [self.num_q_heads], axis=1)
        else:
            # Training / uncached (`cache is None`): keep Q and K RoPE separate to avoid MLX 0.32.4 B=1 split VJP bug
            q = self.rope(q)
            k = self.rope(k)

        if cache is not None:
            attn_out = cache.attend(
                q,
                k,
                v,
                scale=self.scale,
                mask=attn_mask,
                use_apple10_force_fused=self._use_apple10_force_fused,
                allow_kv_sketch=(rope_trig is None and int(rope_offset_delta) == 0),
                q_sketch=q_sketch_raw,
                k_sketch=k_sketch_raw,
                valid_lengths=valid_lengths,
            )
            if use_quarot:
                # CRITICAL ALGEBRAIC INVARIANT: invert V FWHT-64 BEFORE elementwise `fused_sigmoid_attn_gate`!
                attn_out = get_hadamard_bank(self.head_dim).transform(attn_out, inverse=True)
        else:
            if stateless_flash_sdpa:
                # Stateless single-pass inference (`fs-qybv`): bypass O(S^2) safe_training_sdpa
                # with Apple10 D=256 force_fused parity strictly on GPU BF16/FP16 two-regime calls.
                eff_mask: str | mx.array | None = None if (attn_mask == "causal" and s_len <= 1) else attn_mask
                dev = mx.default_device()
                gqa = max(1, self.num_q_heads // max(1, self.num_kv_heads))
                use_ff = (
                    self._use_apple10_force_fused
                    and int(self.head_dim) == 256
                    and getattr(dev, "type", dev) == mx.DeviceType.gpu
                    and s_len >= 1
                    and q.dtype in (mx.bfloat16, mx.float16)
                    and ((s_len * gqa) <= 32 or s_len >= 128)
                )
                if use_ff:
                    attn_out = mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=self.scale, mask=eff_mask, force_fused=True
                    )
                else:
                    attn_out = mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=self.scale, mask=eff_mask
                    )
            elif self.head_dim >= 256:
                # Training / uncached path: bypass Apple10 D=256 SDPA VJP NaNs when head_dim >= 256
                attn_out = safe_training_sdpa(q, k, v, scale=self.scale, mask=attn_mask)
            else:
                attn_out = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=self.scale, mask=attn_mask
                )

        attn_flat = attn_out.transpose(0, 2, 1, 3).reshape(b_sz, s_len, self.q_dim)
        gated = fused_sigmoid_attn_gate(attn_flat, gate)
        res = _apply_maybe_exact_linear(self.o_proj, gated)
        if self._o_lora is not None:
            la_t, lb_t, sc = self._o_lora
            delta = (mx.matmul(mx.matmul(gated.astype(mx.bfloat16), la_t), lb_t) * sc).astype(res.dtype)
            res = res + delta
        return res


class Qwen3DecoderBlock(nn.Module):
    """Single hybrid decoder block (`linear_attention` or `full_attention` + `SwiGLUMLP` or `SparseMoeBlock`)."""

    def __init__(
        self,
        layer_idx: int,
        cfg: Qwen3Config,
        weights: Mapping[str, mx.array],
        *,
        norm_add_one: bool,
        use_apple10_force_fused: bool = False,
        layer_prefix: str | None = None,
        force_full_attention: bool = False,
        enable_fusion: bool = True,
        quantize_bf16_bits: int | None = None,
        quantize_group_size: int = 64,
        fp32_router: bool = True,
    ) -> None:
        super().__init__()
        px = layer_prefix or f"model.layers.{layer_idx}"
        self.layer_type = "full_attention" if force_full_attention else cfg.layer_types[layer_idx]
        self.is_linear = self.layer_type == "linear_attention"
        self.fp32_router = bool(fp32_router)

        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        iw = weights[f"{px}.input_layernorm.weight"].astype(mx.float32)
        self.input_layernorm.weight = (iw + 1.0 if norm_add_one else iw).astype(mx.bfloat16)

        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        pw = weights[f"{px}.post_attention_layernorm.weight"].astype(mx.float32)
        self.post_attention_layernorm.weight = (pw + 1.0 if norm_add_one else pw).astype(mx.bfloat16)

        if self.is_linear:
            self.linear_attn = GatedDeltaLayer(
                layer_idx,
                cfg,
                weights,
                prefix=f"{px}.linear_attn",
                enable_fusion=enable_fusion,
                quantize_bf16_bits=quantize_bf16_bits,
                quantize_group_size=quantize_group_size,
            )
        else:
            self.self_attn = FullAttentionLayer(
                layer_idx,
                cfg,
                weights,
                norm_add_one=norm_add_one,
                use_apple10_force_fused=use_apple10_force_fused,
                prefix=f"{px}.self_attn",
                enable_fusion=enable_fusion,
                quantize_bf16_bits=quantize_bf16_bits,
                quantize_group_size=quantize_group_size,
            )

        if cfg.is_moe:
            self.mlp: nn.Module = SparseMoeBlock(
                cfg,
                weights,
                f"{px}.mlp",
                enable_fusion=enable_fusion,
                quantize_bf16_bits=quantize_bf16_bits,
                quantize_group_size=quantize_group_size,
                fp32_router=fp32_router,
            )
        else:
            self.mlp = SwiGLUMLP(
                cfg.hidden_size,
                cfg.intermediate_size,
                weights,
                f"{px}.mlp",
                enable_fusion=enable_fusion,
                quantize_bf16_bits=quantize_bf16_bits,
                quantize_group_size=quantize_group_size,
            )

    def __call__(
        self,
        x: mx.array,
        cache: DeltaSlotCache | GrowingKVCache | None = None,
        *,
        valid_token_scale: mx.array | None = None,
        valid_lengths: mx.array | None = None,
        attn_mask: str | mx.array = "causal",
        rope_trig: tuple[mx.array, mx.array] | None = None,
        rope_offset_delta: int = 0,
        exact_order: bool | None = None,
        stateless_flash_sdpa: bool = False,
    ) -> mx.array:
        if self.is_linear:
            h = x + self.linear_attn(
                self.input_layernorm(x),
                cache,  # type: ignore[arg-type]
                valid_token_scale=valid_token_scale,
                valid_lengths=valid_lengths,
                exact_order=exact_order,
            )
        else:
            h = x + self.self_attn(
                self.input_layernorm(x),
                cache,  # type: ignore[arg-type]
                attn_mask=attn_mask,
                rope_trig=rope_trig,
                rope_offset_delta=rope_offset_delta,
                valid_lengths=valid_lengths,
                stateless_flash_sdpa=stateless_flash_sdpa,
            )
        return h + self.mlp(self.post_attention_layernorm(h))


class PermutedTiedEmbedding(nn.Module):
    """Zero-extra-RAM row-permuted tied embedding/lm_head supporting full or leading-slice projection."""

    def __init__(
        self,
        orig_emb: nn.Embedding | nn.QuantizedEmbedding,
        perm_to_old: np.ndarray,
        leading_k: int,
    ) -> None:
        super().__init__()
        perm = np.asarray(perm_to_old, dtype=np.int32)
        vocab_sz = int(orig_emb.weight.shape[0])
        if perm.ndim != 1 or perm.size != vocab_sz:
            raise ValueError(f"Expected 1D permutation of length {vocab_sz}, got {perm.shape}")
        if not (0 < int(leading_k) <= vocab_sz):
            raise ValueError(f"leading_k={leading_k} out of bounds for vocab_size={vocab_sz}")

        self.full_vocab = vocab_sz
        self.leading_k = int(leading_k)
        self.perm_to_old = perm
        old_to_perm = np.empty(vocab_sz, dtype=np.int32)
        old_to_perm[perm] = np.arange(vocab_sz, dtype=np.int32)
        self.old_to_perm = old_to_perm
        self.old_to_perm_mx = mx.array(old_to_perm, dtype=mx.int32)
        self.use_leading_slice: bool = False
        self.has_lead_override: bool = False

        perm_mx = mx.array(perm, dtype=mx.int32)
        self.is_quantized = isinstance(orig_emb, nn.QuantizedEmbedding)
        self.weight = mx.contiguous(mx.take(orig_emb.weight, perm_mx, axis=0))
        self.w_lead = self.weight[: self.leading_k]
        if self.is_quantized:
            self.dims = int(orig_emb.dims)
            self.group_size = int(orig_emb.group_size)
            self.bits = int(orig_emb.bits)
            self.mode = orig_emb.mode
            self.scales = mx.contiguous(mx.take(orig_emb.scales, perm_mx, axis=0))
            self.s_lead = self.scales[: self.leading_k]
            orig_biases = getattr(orig_emb, "biases", None)
            self.biases = mx.contiguous(mx.take(orig_biases, perm_mx, axis=0)) if orig_biases is not None else None
            self.b_lead = self.biases[: self.leading_k] if self.biases is not None else None
            mx.eval(self.weight, self.scales, self.old_to_perm_mx)
            if self.biases is not None:
                mx.eval(self.biases)
        else:
            self.dims = int(orig_emb.weight.shape[1])
            mx.eval(self.weight, self.old_to_perm_mx)

    def __call__(self, indices: mx.array) -> mx.array:
        mapped = mx.take(self.old_to_perm_mx, indices, axis=0)
        if self.is_quantized:
            return mx.dequantize(
                mx.take(self.weight, mapped, axis=0),
                mx.take(self.scales, mapped, axis=0),
                mx.take(self.biases, mapped, axis=0) if self.biases is not None else None,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
                dtype=mx.bfloat16,
            )
        return mx.take(self.weight, mapped, axis=0)

    def attach_lead_override(
        self,
        weight: mx.array,
        scales: mx.array,
        biases: mx.array,
        *,
        bits: int,
        group_size: int,
        mode: str = "affine",
    ) -> None:
        """Attach a separately quantized copy of the leading-slice rows, used only by the slice projection.

        Token lookup and the full-vocab fallback projection keep the base tensors, so the engine's
        margin / raw-byte verification re-scores suspect steps at the base precision.
        """
        if int(weight.shape[0]) != self.leading_k or int(scales.shape[0]) != self.leading_k:
            raise ValueError(
                f"Lead override rows {int(weight.shape[0])}/{int(scales.shape[0])} != leading_k={self.leading_k}"
            )
        if int(weight.shape[-1]) * 32 != self.dims * int(bits):
            raise ValueError(
                f"Lead override packed width {int(weight.shape[-1])} inconsistent with dims={self.dims}, bits={bits}"
            )
        self.lw = weight
        self.ls = scales
        self.lb = biases
        self.lead_bits = int(bits)
        self.lead_group_size = int(group_size)
        self.lead_mode = str(mode)
        self.has_lead_override = True
        mx.eval(self.lw, self.ls, self.lb)

    def as_linear(self, x: mx.array, *, full_vocab: bool = False) -> mx.array:
        use_slice = self.use_leading_slice and not full_vocab
        if use_slice and self.has_lead_override:
            return mx.quantized_matmul(
                x,
                self.lw,
                scales=self.ls,
                biases=self.lb,
                transpose=True,
                group_size=self.lead_group_size,
                bits=self.lead_bits,
                mode=self.lead_mode,
            )
        if self.is_quantized:
            return mx.quantized_matmul(
                x,
                self.w_lead if use_slice else self.weight,
                scales=self.s_lead if use_slice else self.scales,
                biases=self.b_lead if use_slice else self.biases,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
            )
        w = self.w_lead if use_slice else self.weight
        return mx.matmul(x, w.T)


def _project_cold_lm_head(cold: ColdLMHead, h: mx.array) -> mx.array:
    """Project `h` (*lead, D) through disk-backed `ColdLMHead` in bounded tiles (`wired_bytes=0`)."""
    orig_shape = tuple(int(d) for d in h.shape)
    h_bf16 = h.astype(mx.bfloat16)
    h_2d = h_bf16.reshape(-1, orig_shape[-1])
    n_rows = int(h_2d.shape[0])
    if n_rows == 0:
        return mx.zeros((*orig_shape[:-1], cold.size), dtype=mx.bfloat16)
    tiles: list[mx.array] = []
    for start in range(0, cold.size, _COLD_LM_HEAD_TILE_ROWS):
        tile = cold.rows(slice(start, start + _COLD_LM_HEAD_TILE_ROWS))
        if tile.spec is not None:
            if tile.scales is not None and tile.scales.dtype != mx.bfloat16:
                tile.scales = tile.scales.astype(mx.bfloat16)
            if tile.biases is not None and tile.biases.dtype != mx.bfloat16:
                tile.biases = tile.biases.astype(mx.bfloat16)
        elif tile.weight.dtype != mx.bfloat16:
            tile.weight = tile.weight.astype(mx.bfloat16)
        if tile.bias is not None and tile.bias.dtype != mx.bfloat16:
            tile.bias = tile.bias.astype(mx.bfloat16)
        if n_rows == 1:
            y = tile.exact_row(h_2d[0]).reshape(1, -1)
        elif _EXACT_VERIFY_MODE.get() and n_rows <= 16:
            y = mx.concatenate([tile.exact_row(h_2d[r]).reshape(1, -1) for r in range(n_rows)], axis=0)
        else:
            y = tile(h_2d)
        mx.eval(y)  # guard: allow-eval
        tiles.append(y)
    return mx.concatenate(tiles, axis=-1).reshape(*orig_shape[:-1], cold.size)


def _try_open_cold_lm_head(
    lm_head_sources: Mapping[str, tuple[str, str]],
    *,
    hidden: int,
    vocab_sz: int,
    raw_cfg: Mapping[str, Any],
) -> ColdLMHead | None:
    """Open a zero-wired-RAM `ColdLMHead` from safetensor shard headers if format is supported."""
    if "weight" not in lm_head_sources:
        return None
    q_cfg = raw_cfg.get("quantization")
    q_mode = str(q_cfg.get("mode", "affine")) if isinstance(q_cfg, Mapping) else "affine"
    if "scales" in lm_head_sources and q_mode != "affine":
        return None
    cold: ColdLMHead | None = None
    try:
        cold = ColdLMHead(lm_head_sources, vocab_sz, spec=None)
        w_t = cold._tensors["weight"]
        if len(w_t.shape) != 2 or int(w_t.shape[0]) < vocab_sz:
            cold.close()
            return None
        if "scales" in cold._tensors:
            sc_t = cold._tensors["scales"]
            if (
                len(sc_t.shape) != 2
                or int(sc_t.shape[0]) < vocab_sz
                or int(sc_t.shape[1]) <= 0
                or hidden % int(sc_t.shape[1]) != 0
                or (int(w_t.shape[1]) * 32) % hidden != 0
            ):
                cold.close()
                return None
            gs = hidden // int(sc_t.shape[1])
            bits = (int(w_t.shape[1]) * 32) // hidden
            cold.spec = {"group_size": gs, "bits": bits, "mode": q_mode}
        elif int(w_t.shape[1]) != hidden:
            cold.close()
            return None
        return cold
    except (ValueError, KeyError, OSError):
        if cold is not None:
            cold.close()
        return None


class FastQwen3Model(nn.Module):
    """Self-contained MLX `Qwen3.5` / `Qwen3.6` causal LM with header-filtered shard loading & `lora_accel`."""

    def __init__(
        self,
        cfg: Qwen3Config,
        weights: Mapping[str, mx.array],
        *,
        norm_add_one: bool = False,
        vocab_remap: QwenVocabRemapper | None = None,
        enable_fusion: bool = True,
        quantize_bf16_bits: int | None = None,
        quantize_group_size: int = 64,
        model_dir: Path | None = None,
        cold_lm_head: ColdLMHead | None = None,
        enable_mpp_linear: bool | None = None,
        mpp_w8a8: bool | None = None,
        apple10_nax: bool | None = None,
        fp32_router: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.model_dir = model_dir
        self.norm_add_one = bool(norm_add_one)
        self.enable_fusion = bool(enable_fusion)
        self.fp32_router = bool(fp32_router)
        self.vocab_remap = vocab_remap
        self.use_apple10_force_fused = detect_apple10_d256_force_fused()

        hidden = int(cfg.hidden_size)
        vocab_sz = int(cfg.vocab_size)
        emb_sc = weights.get("model.embed_tokens.scales")
        if emb_sc is not None:
            wq = weights["model.embed_tokens.weight"]
            gs = hidden // int(emb_sc.shape[-1])
            bits = (int(wq.shape[-1]) * 32) // hidden
            self.embed_tokens: Any = nn.QuantizedEmbedding(vocab_sz, hidden, group_size=gs, bits=bits)
            self.embed_tokens.weight = wq
            self.embed_tokens.scales = emb_sc.astype(mx.bfloat16)
            if "model.embed_tokens.biases" in weights:
                self.embed_tokens.biases = weights["model.embed_tokens.biases"].astype(mx.bfloat16)
        elif quantize_bf16_bits is not None and hidden % quantize_group_size == 0:
            eb_bits = max(8, int(quantize_bf16_bits))
            wq, sc_e, bi_e = mx.quantize(
                weights["model.embed_tokens.weight"].astype(mx.bfloat16),
                group_size=quantize_group_size,
                bits=eb_bits,
            )
            self.embed_tokens = nn.QuantizedEmbedding(vocab_sz, hidden, group_size=quantize_group_size, bits=eb_bits)
            self.embed_tokens.weight = wq
            self.embed_tokens.scales = sc_e
            self.embed_tokens.biases = bi_e
        else:
            self.embed_tokens = nn.Embedding(vocab_sz, hidden)
            self.embed_tokens.weight = weights["model.embed_tokens.weight"].astype(mx.bfloat16)

        self.layers = [
            Qwen3DecoderBlock(
                i,
                cfg,
                weights,
                norm_add_one=norm_add_one,
                use_apple10_force_fused=self.use_apple10_force_fused,
                enable_fusion=enable_fusion,
                quantize_bf16_bits=quantize_bf16_bits,
                quantize_group_size=quantize_group_size,
                fp32_router=fp32_router,
            )
            for i in range(cfg.num_hidden_layers)
        ]

        self.norm = nn.RMSNorm(hidden, eps=cfg.rms_norm_eps)
        nw = weights["model.norm.weight"].astype(mx.float32)
        self.norm.weight = (nw + 1.0 if norm_add_one else nw).astype(mx.bfloat16)
        self._gdn_chunkwise_wy: bool | str = "auto"

        self._cold_lm_head: nn.Module | ColdLMHead | None = None
        if (
            not cfg.tie_word_embeddings
            and cold_lm_head is not None
            and vocab_remap is not None
            and vocab_remap.vocab_size < vocab_sz
        ):
            self._cold_lm_head = cold_lm_head
            sub_rows = cold_lm_head.rows(vocab_remap.new_to_old)
            if sub_rows.spec is not None:
                sub = nn.QuantizedLinear(
                    hidden,
                    vocab_remap.vocab_size,
                    bias=False,
                    group_size=int(sub_rows.spec["group_size"]),
                    bits=int(sub_rows.spec["bits"]),
                    mode=str(sub_rows.spec.get("mode", "affine")),
                )
                sub.weight = sub_rows.weight
                if sub_rows.scales is not None:
                    sub.scales = sub_rows.scales.astype(mx.bfloat16)
                if sub_rows.biases is not None:
                    sub.biases = sub_rows.biases.astype(mx.bfloat16)
                self.lm_head: Any = sub
            else:
                sub_d = nn.Linear(hidden, vocab_remap.vocab_size, bias=False)
                sub_d.weight = sub_rows.weight.astype(mx.bfloat16)
                self.lm_head = sub_d
        elif not cfg.tie_word_embeddings and "lm_head.weight" in weights:
            lm_bits = max(8, int(quantize_bf16_bits)) if quantize_bf16_bits is not None else None
            full_head = build_linear_from_weights(
                weights, "lm_head", hidden, vocab_sz,
                quantize_bf16_bits=lm_bits, quantize_group_size=quantize_group_size,
            )
            if vocab_remap is not None and vocab_remap.vocab_size < vocab_sz:
                self._cold_lm_head = full_head
                idx_arr = mx.array(vocab_remap.new_to_old, dtype=mx.int32)
                if isinstance(full_head, nn.QuantizedLinear):
                    sub = nn.QuantizedLinear(
                        hidden, vocab_remap.vocab_size, bias=False,
                        group_size=full_head.group_size, bits=full_head.bits,
                    )
                    sub.weight = mx.take(full_head.weight, idx_arr, axis=0)
                    sub.scales = mx.take(full_head.scales, idx_arr, axis=0)
                    if getattr(full_head, "biases", None) is not None:
                        sub.biases = mx.take(full_head.biases, idx_arr, axis=0)
                    self.lm_head = sub
                else:
                    sub_d = nn.Linear(hidden, vocab_remap.vocab_size, bias=False)
                    sub_d.weight = mx.take(full_head.weight, idx_arr, axis=0)
                    self.lm_head = sub_d
            else:
                self.lm_head = full_head
        elif vocab_remap is not None and vocab_remap.vocab_size < vocab_sz:
            # Slice tied `embed_tokens` rows so `--vocab-out` accelerates tied 0.8B/2B/4B checkpoints too.
            idx_arr = mx.array(vocab_remap.new_to_old, dtype=mx.int32)
            if isinstance(self.embed_tokens, nn.QuantizedEmbedding):
                sub = nn.QuantizedLinear(
                    hidden, vocab_remap.vocab_size, bias=False,
                    group_size=self.embed_tokens.group_size, bits=self.embed_tokens.bits,
                )
                sub.weight = mx.take(self.embed_tokens.weight, idx_arr, axis=0)
                sub.scales = mx.take(self.embed_tokens.scales, idx_arr, axis=0)
                if getattr(self.embed_tokens, "biases", None) is not None:
                    sub.biases = mx.take(self.embed_tokens.biases, idx_arr, axis=0)
                self.lm_head = sub
            else:
                sub_d = nn.Linear(hidden, vocab_remap.vocab_size, bias=False)
                sub_d.weight = mx.take(self.embed_tokens.weight, idx_arr, axis=0)
                self.lm_head = sub_d
        else:
            self.lm_head = None

        rot = cfg.rot_dims
        self._inv_freq = mx.array(
            [1.0 / (cfg.rope_theta ** (float(i) / float(rot))) for i in range(0, rot, 2)],
            dtype=mx.float32,
        )
        self._mpp_state = install_qwen_mpp_linears(
            self,
            enabled=enable_mpp_linear,
            allow_w8a8=mpp_w8a8,
            apple10_nax=apple10_nax,
        )
        self._l5_dir: Path | None = None
        self._l5_backend: str | None = None
        self._l5_load_stats: dict[str, Any] | None = None

    def clear_mpp_packed_weights(self) -> int:
        """Release cached Apple10 NAX packed weight buffers under memory pressure."""
        st = getattr(self, "_mpp_state", None)
        return int(st.clear()) if st is not None else 0

    def close(self) -> None:
        """Release packed MPP caches and close any disk-backed `ColdLMHead` mmap handles."""
        self.clear_mpp_packed_weights()
        cold = getattr(self, "_cold_lm_head", None)
        if isinstance(cold, ColdLMHead):
            cold.close()
            self._cold_lm_head = None

    def __del__(self) -> None:
        try:
            cold = getattr(self, "_cold_lm_head", None)
            if isinstance(cold, ColdLMHead):
                cold.close()
        except Exception:
            pass

    def set_gdn_chunkwise_wy(self, mode: bool | str = "auto") -> None:
        """Set Chunkwise WY GDN prefill mode (`'auto'`, `'on'`, `'off'`, or bool) on all linear layers."""
        norm_mode = normalize_gdn_chunkwise_wy_mode(mode)
        self._gdn_chunkwise_wy = norm_mode
        for layer in self.layers:
            if layer.is_linear:
                layer.linear_attn.gdn_chunkwise_wy = norm_mode

    def mpp_linear_stats(self) -> dict[str, Any]:
        """Return Apple10 NAX prefill MPP activation & lazy-pack telemetry."""
        st = getattr(self, "_mpp_state", None)
        if st is None:
            return {"enabled": False, "packed_modules": 0, "packed_bytes": 0}
        return {
            "enabled": bool(st.enabled),
            "allow_w8a8": bool(st.allow_w8a8),
            "packed_modules": len(st.packed_weights),
            "packed_bytes": int(st.packed_bytes),
            "max_pack_bytes": int(st.max_pack_bytes),
            "w4_calls": int(st.w4_calls),
            "w8_calls": int(st.w8_calls),
            "shared_quant_calls": int(st.shared_quant_calls),
            "budget_skips": int(st.budget_skips),
        }

    @property
    def vocab_n(self) -> int:
        if self.lm_head is not None:
            return int(self.lm_head.weight.shape[0])
        return int(self.cfg.vocab_size)

    def _kv_sketch_rope_profile(self) -> RoPEProfile:
        head_dim = int(self.cfg.head_dim)
        rope_dims = max(2, min(head_dim, int(self.cfg.rot_dims)))
        if rope_dims % 2 != 0:
            rope_dims -= 1
        theta = float(self.cfg.rope_theta)
        if head_dim == 256 and rope_dims == 64 and theta == 10_000_000.0:
            return ROPE_QWEN35_D256
        return RoPEProfile(
            name=f"qwen3_d{head_dim}_r{rope_dims}",
            head_dim=head_dim,
            rope_dims=rope_dims,
            theta=theta,
        )

    def make_cache(
        self,
        *,
        kv_step: int = 256,
        kv_i8: bool | str = False,
        gdn_state_mode: str | None = "auto",
        batch_size: int = 1,
        kv_sketch_k: int | None = None,
        kv_sketch_min_len: int = 16384,
        kv_sketch_n_sinks: int = 16,
        kv_sketch_n_local: int = 128,
        kv_bf16_window: bool | None = None,
        verify_strategy: str = "exact_replay",
        replay_window: int | None = None,
    ) -> list[DeltaSlotCache | GrowingKVCache]:
        resolved_gdn = resolve_gdn_state_mode(
            gdn_state_mode,
            batch_size=int(batch_size),
            head_k_dim=int(self.cfg.linear_key_head_dim),
        )
        _, eff_replay_w = resolve_replay_ssm_policy(
            b_slots=int(batch_size),
            has_rollback=(str(verify_strategy) == "tree_wy_replay"),
            window_size=replay_window,
        )
        eff_sketch_k = kv_sketch_k if int(batch_size) == 1 else None
        sketch_profile = self._kv_sketch_rope_profile() if eff_sketch_k is not None else ROPE_QWEN35_D256
        eff_bf16_window = (
            (normalize_kv_mode(kv_i8) == "q4_quarot" and eff_sketch_k is None)
            if kv_bf16_window is None
            else (bool(kv_bf16_window) and eff_sketch_k is None)
        )
        return [
            DeltaSlotCache(
                state_mode=gdn_layer_state_mode(resolved_gdn, layer_idx),
                verify_strategy=verify_strategy,
                replay_window=eff_replay_w,
            )
            if layer.is_linear
            else GrowingKVCache(
                step=kv_step,
                kv_i8=kv_i8,
                kv_sketch_k=eff_sketch_k,
                kv_sketch_min_len=kv_sketch_min_len,
                kv_sketch_n_sinks=kv_sketch_n_sinks,
                kv_sketch_n_local=kv_sketch_n_local,
                kv_sketch_profile=sketch_profile,
                kv_bf16_window=eff_bf16_window,
            )
            for layer_idx, layer in enumerate(self.layers)
        ]

    def precompute_rope_trig(self, pos_2d: mx.array) -> tuple[mx.array, mx.array]:
        angles = (pos_2d.astype(mx.float32)[:, None, :, None]) * self._inv_freq[None, None, None, :]
        return mx.cos(angles).astype(mx.bfloat16), mx.sin(angles).astype(mx.bfloat16)

    def forward_hidden(
        self,
        input_ids: mx.array | None = None,
        cache: Sequence[DeltaSlotCache | GrowingKVCache] | None = None,
        *,
        inputs_embeds: mx.array | None = None,
        valid_token_scale: mx.array | None = None,
        valid_lengths: mx.array | None = None,
        attn_mask: str | mx.array = "causal",
        rope_trig: tuple[mx.array, mx.array] | None = None,
        rope_offset_delta: int = 0,
        exact_order: bool | None = None,
        keep_from_col: int = 0,
    ) -> mx.array:
        if inputs_embeds is not None:
            h = inputs_embeds
        elif input_ids is not None:
            h = self.embed_tokens(input_ids)
        else:
            raise ValueError("Either input_ids or inputs_embeds must be provided")
        if cache is None:
            for layer in self.layers:
                h = layer(
                    h,
                    None,
                    valid_token_scale=valid_token_scale,
                    valid_lengths=valid_lengths,
                    attn_mask=attn_mask,
                    rope_trig=rope_trig,
                    rope_offset_delta=rope_offset_delta,
                    exact_order=exact_order,
                )
        else:
            for layer, c in zip(self.layers, cache):
                h = layer(
                    h,
                    c,
                    valid_token_scale=valid_token_scale,
                    valid_lengths=valid_lengths,
                    attn_mask=attn_mask,
                    rope_trig=rope_trig,
                    rope_offset_delta=rope_offset_delta,
                    exact_order=exact_order,
                )
        kfc = int(keep_from_col)
        if kfc < 0:
            raise ValueError(f"keep_from_col must be >= 0, got {kfc}")
        if kfc > 0:
            s_len = int(h.shape[1])
            if kfc >= s_len:
                raise ValueError(f"Expected 0 <= keep_from_col < seq_len ({s_len}), got {kfc}")
            h = h[:, kfc:, :]
        return self.norm(h)

    def forward_hidden_stateless_rk3(
        self,
        input_ids: mx.array | None = None,
        *,
        inputs_embeds: mx.array | None = None,
        start_layer: int = 12,
        end_layer: int = 15,
        k_steps: int = 3,
        beta: float = 0.0,
        keep_from_col: int = 0,
        exact_order: bool = False,
    ) -> mx.array:
        """Stateless FlashSDPA forward pass with RK3 ODE-damped looping across ``start_layer..end_layer``.

        Implements the audited ``fs-6p4x`` / ``fs-qybv`` hook (default ``L12..L15, K=3, beta=0.0``):
        runs every decoder block with ``cache=None``, native FP32 GDN recurrence (``exact_order=False``),
        and direct ``mx.fast.scaled_dot_product_attention`` (bypassing ``safe_training_sdpa`` with
        Apple10 ``D=256`` ``force_fused`` parity) on FullAttention layers.
        """
        n_layers = len(self.layers)
        if (
            isinstance(start_layer, bool)
            or isinstance(end_layer, bool)
            or not isinstance(start_layer, (int, np.integer))
            or not isinstance(end_layer, (int, np.integer))
        ):
            raise ValueError("start_layer and end_layer must be integers")
        s_l = int(start_layer)
        e_l = int(end_layer)
        if not (0 <= s_l <= e_l < n_layers):
            raise ValueError(
                f"Expected 0 <= start_layer ({s_l}) <= end_layer ({e_l}) < num_layers ({n_layers})"
            )
        if isinstance(k_steps, bool) or not isinstance(k_steps, (int, np.integer)) or int(k_steps) < 1:
            raise ValueError(f"k_steps must be an integer >= 1, got {k_steps!r}")
        k_int = int(k_steps)
        if isinstance(beta, bool):
            raise ValueError(f"beta must be a finite float in [0.0, 1.0], got {beta!r}")
        try:
            beta_f = float(beta)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"beta must be a finite float in [0.0, 1.0], got {beta!r}") from exc
        if not math.isfinite(beta_f) or beta_f < 0.0 or beta_f > 1.0:
            raise ValueError(f"beta must be a finite float in [0.0, 1.0], got {beta!r}")
        if isinstance(keep_from_col, bool) or not isinstance(keep_from_col, (int, np.integer)):
            raise ValueError(f"keep_from_col must be an integer >= 0, got {keep_from_col!r}")
        kfc = int(keep_from_col)
        if kfc < 0:
            raise ValueError(f"keep_from_col must be >= 0, got {kfc}")

        if inputs_embeds is not None:
            if inputs_embeds.ndim != 3:
                raise ValueError(
                    f"Expected 3D inputs_embeds [B, S, D], got shape {tuple(int(d) for d in inputs_embeds.shape)}"
                )
            s_len_in = int(inputs_embeds.shape[1])
            if s_len_in < 1:
                raise ValueError("input sequence must be non-empty (seq_len >= 1)")
            if kfc >= s_len_in:
                raise ValueError(f"Expected 0 <= keep_from_col < seq_len ({s_len_in}), got {kfc}")
            h = inputs_embeds
        elif input_ids is not None:
            if input_ids.ndim != 2:
                raise ValueError(
                    f"Expected 2D input_ids [B, S], got shape {tuple(int(d) for d in input_ids.shape)}"
                )
            s_len_in = int(input_ids.shape[1])
            if s_len_in < 1:
                raise ValueError("input sequence must be non-empty (seq_len >= 1)")
            if kfc >= s_len_in:
                raise ValueError(f"Expected 0 <= keep_from_col < seq_len ({s_len_in}), got {kfc}")
            h = self.embed_tokens(input_ids)
        else:
            raise ValueError("Either input_ids or inputs_embeds must be provided")

        def _run_window(cur: mx.array) -> mx.array:
            for li in range(s_l, e_l + 1):
                cur = self.layers[li](
                    cur,
                    None,
                    attn_mask="causal",
                    exact_order=exact_order,
                    stateless_flash_sdpa=True,
                )
            return cur

        gdn_tok = _GDN_FORCE_NATIVE.set(True)
        try:
            for i in range(s_l):
                h = self.layers[i](
                    h,
                    None,
                    attn_mask="causal",
                    exact_order=exact_order,
                    stateless_flash_sdpa=True,
                )

            h0 = h
            x_tilde = _run_window(h0)
            if k_int > 1 and beta_f < 1.0:
                step = 1.0 / float(k_int)
                orig_dt = h0.dtype
                h0_f32 = h0.astype(mx.float32)  # guard: allow-fp32
                xt_f32 = x_tilde.astype(mx.float32)  # guard: allow-fp32
                h_cur = (h0_f32 + step * (xt_f32 - h0_f32)).astype(orig_dt)
                for _ in range(k_int - 1):
                    g_h = _run_window(h_cur)
                    hc_f32 = h_cur.astype(mx.float32)  # guard: allow-fp32
                    gh_f32 = g_h.astype(mx.float32)  # guard: allow-fp32
                    h_cur = (hc_f32 + step * (gh_f32 - hc_f32)).astype(orig_dt)
                if beta_f == 0.0:
                    h = h_cur
                else:
                    h = (
                        beta_f * xt_f32
                        + (1.0 - beta_f) * h_cur.astype(mx.float32)  # guard: allow-fp32
                    ).astype(orig_dt)
            else:
                h = x_tilde

            for i in range(e_l + 1, n_layers):
                h = self.layers[i](
                    h,
                    None,
                    attn_mask="causal",
                    exact_order=exact_order,
                    stateless_flash_sdpa=True,
                )
        finally:
            _GDN_FORCE_NATIVE.reset(gdn_tok)

        if kfc > 0:
            h = h[:, kfc:, :]
        return self.norm(h)

    @property
    def leading_vocab_k(self) -> int | None:
        if isinstance(self.embed_tokens, PermutedTiedEmbedding):
            return self.embed_tokens.leading_k
        return None

    def install_leading_vocab_permutation(self, perm_to_old: np.ndarray, leading_k: int) -> None:
        """Permute tied embedding/lm_head rows in place so a leading slice can run with 0 duplicate RAM."""
        if not self.cfg.tie_word_embeddings or self.lm_head is not None or self.vocab_remap is not None:
            raise ValueError("Leading vocab permutation requires full untrimmed tied word embeddings")
        old_emb = self.embed_tokens
        if not isinstance(old_emb, (nn.Embedding, nn.QuantizedEmbedding)):
            raise TypeError(f"Unsupported tied embedding module {type(old_emb).__name__}")
        perm_emb = PermutedTiedEmbedding(old_emb, perm_to_old, leading_k)
        self.embed_tokens = perm_emb
        del old_emb
        gc.collect()
        mx.clear_cache()

    def set_leading_vocab_slice(self, enabled: bool) -> None:
        """Toggle leading-slice projection on an installed `PermutedTiedEmbedding`."""
        if isinstance(self.embed_tokens, PermutedTiedEmbedding):
            self.embed_tokens.use_leading_slice = bool(enabled)

    @property
    def has_full_vocab_fallback(self) -> bool:
        return bool(
            self._cold_lm_head is not None
            or (self.vocab_remap is not None and self.cfg.tie_word_embeddings)
            or isinstance(self.embed_tokens, PermutedTiedEmbedding)
        )

    def project_logits(self, h: mx.array, *, full_vocab: bool = False) -> mx.array:
        exact_multi = bool(
            _EXACT_VERIFY_MODE.get() and h.ndim == 3 and int(h.shape[0]) == 1 and 2 <= int(h.shape[1]) <= 16
        )
        if isinstance(self.embed_tokens, PermutedTiedEmbedding) and self.lm_head is None and not (full_vocab and self._cold_lm_head is not None):
            if exact_multi:
                return _exact_verify_embedding_as_linear(self.embed_tokens, h, full_vocab=full_vocab)
            return self.embed_tokens.as_linear(h, full_vocab=full_vocab)
        if full_vocab:
            if self._cold_lm_head is not None:
                if isinstance(self._cold_lm_head, ColdLMHead):
                    return _project_cold_lm_head(self._cold_lm_head, h)
                return _apply_maybe_exact_linear(self._cold_lm_head, h)
            if self.cfg.tie_word_embeddings:
                if exact_multi:
                    return _exact_verify_embedding_as_linear(self.embed_tokens, h, full_vocab=True)
                if isinstance(self.embed_tokens, nn.QuantizedEmbedding):
                    return self.embed_tokens.as_linear(h)
                return mx.matmul(h, self.embed_tokens.weight.T)
        if self.lm_head is not None:
            return _apply_maybe_exact_linear(self.lm_head, h)
        if exact_multi:
            return _exact_verify_embedding_as_linear(self.embed_tokens, h, full_vocab=False)
        if isinstance(self.embed_tokens, nn.QuantizedEmbedding):
            return self.embed_tokens.as_linear(h)
        return mx.matmul(h, self.embed_tokens.weight.T)

    def project_candidate_logits(
        self,
        h: mx.array,
        token_ids: mx.array,
        *,
        precision: Literal["native", "fp32"] = "native",
        full_vocab: bool = False,
    ) -> mx.array:
        """Project only the requested `K` candidate token rows in native (`0.0 ULP`) or FP32 precision.

        - `precision="native"` slices only `K` rows of `lm_head` / tied `embed_tokens` and runs the
          exact native-dtype matmul / `quantized_matmul` (matching `project_logits(h) -> mx.take(ids)`
          bit-for-bit at `0.0 ULP` while avoiding the full `248,320`-row GEMM).
        - `precision="fp32"` dequantizes/upcasts only the `K` target rows to FP32 to avoid BF16 ULP binning.
        - Unrecognized custom/wrapped heads safely fall back to `project_logits` + `mx.take`.
        """
        proj: Any
        if full_vocab and self._cold_lm_head is not None:
            proj = self._cold_lm_head
        elif full_vocab and self.vocab_remap is not None and self.cfg.tie_word_embeddings:
            proj = self.embed_tokens
        elif self.lm_head is not None:
            proj = self.lm_head
        else:
            proj = self.embed_tokens

        softcap = getattr(self.cfg, "final_logit_softcapping", None)
        sliced = project_candidate_head_rows(
            proj,
            h,
            token_ids,
            precision=precision,
            softcap=softcap,
        )
        if sliced is not None:
            return sliced

        tids = token_ids.astype(mx.int32)
        if isinstance(proj, PermutedTiedEmbedding):
            tids = mx.take(proj.old_to_perm_mx, tids, axis=0)
        sub = mx.take(self.project_logits(h, full_vocab=full_vocab), tids, axis=-1)
        return sub.astype(mx.float32) if precision == "fp32" else sub  # guard: allow-fp32

    def project_candidate_logits_fp32(
        self, h: mx.array, token_ids: mx.array, *, full_vocab: bool = False,
    ) -> mx.array:
        """Project only the requested candidate token rows directly in float32 to avoid full-vocab BF16 ULP binning."""
        return self.project_candidate_logits(
            h,
            token_ids,
            precision="fp32",
            full_vocab=full_vocab,
        )

    def __call__(
        self,
        input_ids: mx.array | None = None,
        cache: Sequence[DeltaSlotCache | GrowingKVCache] | None = None,
        *,
        inputs_embeds: mx.array | None = None,
        valid_token_scale: mx.array | None = None,
        valid_lengths: mx.array | None = None,
        attn_mask: str | mx.array = "causal",
        rope_trig: tuple[mx.array, mx.array] | None = None,
        rope_offset_delta: int = 0,
        exact_order: bool | None = None,
        keep_from_col: int = 0,
    ) -> mx.array:
        h = self.forward_hidden(
            input_ids,
            cache,
            inputs_embeds=inputs_embeds,
            valid_token_scale=valid_token_scale,
            valid_lengths=valid_lengths,
            attn_mask=attn_mask,
            rope_trig=rope_trig,
            rope_offset_delta=rope_offset_delta,
            exact_order=exact_order,
            keep_from_col=keep_from_col,
        )
        return self.project_logits(h)

    def clear_lora_adapters(self) -> None:
        for layer in self.layers:
            if layer.is_linear:
                layer.linear_attn.clear_lora()
            else:
                layer.self_attn.clear_lora()
            if isinstance(layer.mlp, SwiGLUMLP):
                layer.mlp.clear_lora()

    def apply_lora_tensors(
        self,
        lora_map: Mapping[str, tuple[mx.array, mx.array, float]],
    ) -> int:
        """Hot-attach `R1`, `R2`, or `R3` PEFT LoRA tensors (`stem -> (lora_A[r, in], lora_B[out, r], scale)`)."""
        self.clear_lora_adapters()
        applied = 0
        for i, layer in enumerate(self.layers):
            lpx = f"model.layers.{i}"
            if layer.is_linear:
                gpx = f"{lpx}.linear_attn"
                qkv = lora_map.get(f"{gpx}.in_proj_qkv")
                z = lora_map.get(f"{gpx}.in_proj_z")
                b = lora_map.get(f"{gpx}.in_proj_b")
                a = lora_map.get(f"{gpx}.in_proj_a")
                out = lora_map.get(f"{gpx}.out_proj")
                if any(x is not None for x in (qkv, z, b, a, out)):
                    layer.linear_attn.set_lora(qkv=qkv, z=z, b=b, a=a, out=out)
                    applied += sum(1 for x in (qkv, z, b, a, out) if x is not None)
            else:
                apx = f"{lpx}.self_attn"
                q = lora_map.get(f"{apx}.q_proj")
                k = lora_map.get(f"{apx}.k_proj")
                v = lora_map.get(f"{apx}.v_proj")
                o = lora_map.get(f"{apx}.o_proj")
                if any(x is not None for x in (q, k, v, o)):
                    layer.self_attn.set_lora(q=q, k=k, v=v, o=o)
                    applied += sum(1 for x in (q, k, v, o) if x is not None)

            if isinstance(layer.mlp, SwiGLUMLP):
                mpx = f"{lpx}.mlp"
                g = lora_map.get(f"{mpx}.gate_proj")
                u = lora_map.get(f"{mpx}.up_proj")
                d = lora_map.get(f"{mpx}.down_proj")
                if any(x is not None for x in (g, u, d)):
                    layer.mlp.set_lora(gate=g, up=u, down=d)
                    applied += sum(1 for x in (g, u, d) if x is not None)
        return applied

    def _lora_stem_dims(self) -> dict[str, tuple[int, int]]:
        """Expected `(in_features, out_features)` for every linear target that supports hot-swap LoRA."""
        dims: dict[str, tuple[int, int]] = {}
        hidden = int(self.cfg.hidden_size)
        inter = int(self.cfg.intermediate_size)
        for i, layer in enumerate(self.layers):
            lpx = f"model.layers.{i}"
            if layer.is_linear:
                la = layer.linear_attn
                gpx = f"{lpx}.linear_attn"
                dims[f"{gpx}.in_proj_qkv"] = (hidden, int(la.conv_dim))
                dims[f"{gpx}.in_proj_z"] = (hidden, int(la.value_dim))
                dims[f"{gpx}.in_proj_b"] = (hidden, int(la.num_v_heads))
                dims[f"{gpx}.in_proj_a"] = (hidden, int(la.num_v_heads))
                dims[f"{gpx}.out_proj"] = (int(la.value_dim), hidden)
            else:
                sa = layer.self_attn
                apx = f"{lpx}.self_attn"
                dims[f"{apx}.q_proj"] = (hidden, 2 * int(sa.q_dim))
                dims[f"{apx}.k_proj"] = (hidden, int(sa.kv_dim))
                dims[f"{apx}.v_proj"] = (hidden, int(sa.kv_dim))
                dims[f"{apx}.o_proj"] = (int(sa.q_dim), hidden)
            if isinstance(layer.mlp, SwiGLUMLP):
                mpx = f"{lpx}.mlp"
                dims[f"{mpx}.gate_proj"] = (hidden, inter)
                dims[f"{mpx}.up_proj"] = (hidden, inter)
                dims[f"{mpx}.down_proj"] = (inter, hidden)
        return dims

    def load_lora_adapter(self, adapter_dir_or_file: str | Path) -> int:
        """Load a PEFT or MLX LoRA `.safetensors` directory/file onto the frozen fused model."""
        p = Path(adapter_dir_or_file).expanduser()
        scale_default = 2.0
        if p.is_dir():
            cfg_p = p / "adapter_config.json"
            if cfg_p.is_file():
                acfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                r = float(acfg.get("r", 16) or 16)
                alpha = float(acfg.get("lora_alpha", r * 2.0) or (r * 2.0))
                scale_default = alpha / r
            st_files = sorted(p.glob("*.safetensors"))
            if not st_files:
                raise FileNotFoundError(f"No .safetensors found in adapter dir {p}")
            raw_tensors: dict[str, mx.array] = {}
            for sf in st_files:
                raw_tensors.update(mx.load(str(sf)))  # type: ignore[arg-type]
        else:
            raw_tensors = dict(mx.load(str(p)))  # type: ignore[arg-type]

        by_stem: dict[str, dict[str, Any]] = {}
        for rk, val in raw_tensors.items():
            if rk.endswith(".scale"):
                norm_s = normalize_qwen3_weight_key(rk[: -len(".scale")])
                if norm_s:
                    by_stem.setdefault(norm_s, {})["scale"] = float(np.asarray(val.astype(mx.float32)).item())
                continue
            parsed = normalize_lora_stem(rk)
            if parsed is None:
                continue
            stem, tag = parsed
            # MLX LoRALinear stores lora_a as (in, r) and lora_b as (r, out); PEFT stores (r, in) and (out, r)
            entry = by_stem.setdefault(stem, {})
            entry[tag] = val
            if ".lora_a" in rk or ".lora_b" in rk:
                entry["is_mlx"] = True

        expected_dims = self._lora_stem_dims()
        packed: dict[str, tuple[mx.array, mx.array, float]] = {}
        for stem, d in by_stem.items():
            if "lora_A" not in d or "lora_B" not in d:
                continue
            la, lb = d["lora_A"], d["lora_B"]
            la_s = (int(la.shape[0]), int(la.shape[1]))
            lb_s = (int(lb.shape[0]), int(lb.shape[1]))
            exp = expected_dims.get(stem)
            if exp is not None:
                in_d, out_d = exp
                peft_ok = la_s[1] == in_d and lb_s[0] == out_d and la_s[0] == lb_s[1]
                mlx_ok = la_s[0] == in_d and lb_s[1] == out_d and la_s[1] == lb_s[0]
                if mlx_ok and (not peft_ok or d.get("is_mlx")):
                    la = mx.contiguous(la.T)
                    lb = mx.contiguous(lb.T)
                elif not peft_ok:
                    if la_s[0] == in_d and la_s[1] != in_d:
                        la = mx.contiguous(la.T)
                    if lb_s[1] == out_d and lb_s[0] != out_d:
                        lb = mx.contiguous(lb.T)
            else:
                # Normalize by heuristic only when target linear shape is unknown
                if la_s[0] > la_s[1]:
                    la = mx.contiguous(la.T)
                if lb_s[0] < lb_s[1]:
                    lb = mx.contiguous(lb.T)
            sc = float(d.get("scale", scale_default))
            packed[stem] = (la, lb, sc)
        return self.apply_lora_tensors(packed)

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        vocab_remap: QwenVocabRemapper | None = None,
        enable_fusion: bool = True,
        quantize_bf16_bits: int | None = None,
        quantize_group_size: int = 64,
        load_mtp_tensors: bool = True,
        allow_oversubscribe: bool = False,
        enable_mpp_linear: bool | None = None,
        mpp_w8a8: bool | None = None,
        apple10_nax: bool | None = None,
        use_cold_lm_head: bool = True,
        l5_dir: str | Path | None = None,
        l5_backend: str = "auto",
        fp32_router: bool = True,
    ) -> tuple[FastQwen3Model, dict[str, mx.array]]:
        """Stream-load Qwen3.5/3.6 shards skipping `vision_tower`/`visual` (and optional `l5_dir`) shards."""
        if l5_backend not in ("auto", "nax", "simdgroup"):
            raise ValueError(
                f"Unsupported l5_backend={l5_backend!r}; expected 'auto', 'nax', or 'simdgroup'"
            )
        if l5_dir is not None:
            from ._l5_loader import load_qwen3_model_with_l5_dir

            return load_qwen3_model_with_l5_dir(
                model_dir,
                l5_dir=l5_dir,
                l5_backend=l5_backend,
                vocab_remap=vocab_remap,
                enable_fusion=enable_fusion,
                quantize_bf16_bits=quantize_bf16_bits,
                quantize_group_size=quantize_group_size,
                load_mtp_tensors=load_mtp_tensors,
                allow_oversubscribe=allow_oversubscribe,
                enable_mpp_linear=enable_mpp_linear,
                mpp_w8a8=mpp_w8a8,
                apple10_nax=apple10_nax,
                use_cold_lm_head=use_cold_lm_head,
                fp32_router=fp32_router,
            )
        mdir = Path(model_dir).expanduser().resolve()
        raw_cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
        cfg = Qwen3Config.from_dict(raw_cfg)

        # Host RAM guard for 30B+ MoE / 27B dense on <= 24 GB machines
        if not allow_oversubscribe and (cfg.num_experts >= 64 or cfg.hidden_size >= 5120):
            try:
                from fast_shared.hw_check import probe_host_hardware

                hw = probe_host_hardware()
                mem_gb = float(hw.get("memory_gb") or hw.get("mem_gb") or 0.0)
                if 0.0 < mem_gb <= 24.5:
                    raise MemoryError(
                        f"Model at {mdir.name!r} exceeds safe 80% working-set ceiling on a {mem_gb:.0f} GB host. "
                        f"Use Qwen3.5-4B / 9B on 24 GB hosts or pass allow_oversubscribe=True."
                    )
            except ImportError:
                pass

        shards = sorted(glob.glob(str(mdir / "*.safetensors")))
        if not shards:
            shards = [
                sp
                for sp in sorted(glob.glob(str(mdir / "optiq" / "*.safetensors")))
                if Path(sp).name != "mtp.safetensors"
            ]
        if not shards:
            raise FileNotFoundError(f"No .safetensors shards found in {mdir}")

        norm_weights: dict[str, mx.array] = {}
        mtp_weights: dict[str, mx.array] = {}
        raw_keys_seen: list[str] = []

        shard_headers: list[tuple[str, set[str]]] = []
        lm_head_sources: dict[str, tuple[str, str]] = {}
        for sp in shards:
            hdr_keys = inspect_safetensor_header_keys(sp)
            shard_headers.append((sp, hdr_keys))
            for rk in hdr_keys:
                nk = normalize_qwen3_weight_key(rk)
                if nk in ("lm_head.weight", "lm_head.scales", "lm_head.biases"):
                    lm_head_sources[nk.split(".", 1)[1]] = (sp, rk)

        cold_lm_head: ColdLMHead | None = None
        if (
            use_cold_lm_head
            and vocab_remap is not None
            and vocab_remap.vocab_size < cfg.vocab_size
            and not cfg.tie_word_embeddings
            and (quantize_bf16_bits is None or "scales" in lm_head_sources)
        ):
            cold_lm_head = _try_open_cold_lm_head(
                lm_head_sources,
                hidden=int(cfg.hidden_size),
                vocab_sz=int(cfg.vocab_size),
                raw_cfg=raw_cfg,
            )

        try:
            for sp, hdr_keys in shard_headers:
                useful = [
                    k
                    for k in hdr_keys
                    if (nk := normalize_qwen3_weight_key(k)) is not None
                    and not (cold_lm_head is not None and nk.startswith("lm_head."))
                ]
                if not useful:
                    continue
                raw_keys_seen.extend(useful)
                loaded: dict[str, mx.array] = mx.load(sp)  # type: ignore[assignment]
                for rk, tensor in loaded.items():
                    nk = normalize_qwen3_weight_key(rk)
                    if nk is None:
                        continue
                    if cold_lm_head is not None and nk.startswith("lm_head."):
                        continue
                    if nk.startswith("mtp."):
                        if load_mtp_tensors:
                            mtp_weights[nk] = tensor
                    else:
                        norm_weights[nk] = tensor
                del loaded
                mx.clear_cache()

            eff_mtp_rel = cfg.mtp_file or ("optiq/mtp.safetensors" if (mdir / "optiq" / "mtp.safetensors").is_file() else None)
            if load_mtp_tensors and eff_mtp_rel:
                mtp_p = mdir / eff_mtp_rel
                if mtp_p.is_file():
                    extra_mtp: dict[str, mx.array] = mx.load(str(mtp_p))  # type: ignore[assignment]
                    for rk, tensor in extra_mtp.items():
                        nk = normalize_qwen3_weight_key(rk)
                        if nk is not None and nk.startswith("mtp."):
                            mtp_weights[nk] = tensor
                        elif rk.startswith("layers.") or rk in ("fc.weight", "fc.scales", "fc.biases", "norm.weight", "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight"):
                            mtp_weights["mtp." + rk] = tensor
                    del extra_mtp
                    mx.clear_cache()

            sample_nw = norm_weights.get("model.layers.0.post_attention_layernorm.weight")
            if sample_nw is None:
                sample_nw = norm_weights.get("model.layers.0.input_layernorm.weight")
            if sample_nw is None:
                sample_nw = norm_weights["model.norm.weight"]
            norm_add_one = detect_rmsnorm_add_one(raw_keys_seen, sample_nw)
            model = cls(
                cfg,
                norm_weights,
                norm_add_one=norm_add_one,
                vocab_remap=vocab_remap,
                enable_fusion=enable_fusion,
                quantize_bf16_bits=quantize_bf16_bits,
                quantize_group_size=quantize_group_size,
                model_dir=mdir,
                cold_lm_head=cold_lm_head,
                enable_mpp_linear=enable_mpp_linear,
                mpp_w8a8=mpp_w8a8,
                apple10_nax=apple10_nax,
                fp32_router=fp32_router,
            )
        except BaseException:
            if cold_lm_head is not None:
                cold_lm_head.close()
            raise
        del norm_weights
        gc.collect()
        mx.clear_cache()
        return model, mtp_weights

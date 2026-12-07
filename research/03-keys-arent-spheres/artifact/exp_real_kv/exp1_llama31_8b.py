#!/usr/bin/env python3
"""Experiment 1 (Non-QK-Norm Real-LLM): Meta-Llama-3.1-8B-Instruct-4bit (D=128, GQA 4:1).

Part A — Stage-0 Non-QK-Norm Real-Key Geometry Taxonomy & 16K Real-Key D=128 Codec Shootout:
  1. Pure-MLX Llama-3.1-8B-Instruct-4bit loader with exact Llama-3.1 scaled RoPE
     (theta=500000.0, factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0,
     original_max_position_embeddings=8192, full 128/128 RoPE, NO QK-Norm).
  2. Greedy generation sanity verification ("The capital of France is") and exact
     Llama-3.1 RoPE alignment check (max_abs_diff <= 0.02 vs manual pre-RoPE -> RoPE).
  3. Real pre-RoPE & post-RoPE keys + decode queries extracted across ALL 32 layers
     (256 KV heads total) on real 8K and 16K NoLiMa prompts under /tmp/m4_gpu_validation.lock.
  4. Immediately releases GPU lock, then computes full geometric invariants (including
     radial CV & sink ratios vs QK-Norm models, per-layer breakdown) and runs the
     8-codec 16K real-key D=128 shootout on CPU.

Also exports `Llama3Tokenizer`, `Llama3Model`, `Llama3KVCache`, and Llama-3.1 scaled RoPE
helpers for reuse by `exp2_llama31_8b_leakfree.py`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import kv_codecs as kvc  # noqa: E402
import common_utils as cu  # noqa: E402

from fast_qwen4.rung2_eval import build_nolima_case, score_nolima_response  # noqa: E402

LLAMA31_DIR = EXP_DIR / "hf_scratch_cache" / "llama31_8b_4bit"

LLAMA31_ROPE_DIMS = 128
LLAMA31_ROPE_THETA = 500000.0
LLAMA31_ROPE_FACTOR = 8.0
LLAMA31_LOW_FREQ_FACTOR = 1.0
LLAMA31_HIGH_FREQ_FACTOR = 4.0
LLAMA31_ORIG_MAX_POS = 8192


# ---------------------------------------------------------------------------
# Exact Llama-3.1 Scaled RoPE Math (Full 128/128 dims, non-traditional split)
# ---------------------------------------------------------------------------

def llama31_rope_inv_freq_np(
    dim: int = LLAMA31_ROPE_DIMS,
    theta: float = LLAMA31_ROPE_THETA,
    factor: float = LLAMA31_ROPE_FACTOR,
    low_freq_factor: float = LLAMA31_LOW_FREQ_FACTOR,
    high_freq_factor: float = LLAMA31_HIGH_FREQ_FACTOR,
    original_max_position_embeddings: int = LLAMA31_ORIG_MAX_POS,
) -> np.ndarray:
    """Exact Llama-3.1 scaled RoPE inverse frequencies [dim // 2] in float32."""
    inv_freq = 1.0 / (theta ** (np.arange(0, dim, 2, dtype=np.float64) / float(dim)))
    wavelen = 2.0 * math.pi / inv_freq
    low_freq_wavelen = float(original_max_position_embeddings) / float(low_freq_factor)
    high_freq_wavelen = float(original_max_position_embeddings) / float(high_freq_factor)

    out = np.empty_like(inv_freq)
    for i in range(inv_freq.shape[0]):
        wl = float(wavelen[i])
        if wl < high_freq_wavelen:
            out[i] = inv_freq[i]
        elif wl > low_freq_wavelen:
            out[i] = inv_freq[i] / factor
        else:
            smooth = (float(original_max_position_embeddings) / wl - low_freq_factor) / (
                high_freq_factor - low_freq_factor
            )
            out[i] = (1.0 - smooth) * (inv_freq[i] / factor) + smooth * inv_freq[i]
    return out.astype(np.float32)


def llama31_rope_freqs_div_mx(cfg: dict[str, Any] | None = None) -> mx.array:
    """Return MLX `freqs` divisor array (1 / inv_freq) for `mx.fast.rope(..., base=None, freqs=...)`."""
    if cfg is None:
        inv_f = llama31_rope_inv_freq_np()
    else:
        rs = cfg.get("rope_scaling") or {}
        head_dim = int(cfg["hidden_size"]) // int(cfg["num_attention_heads"])
        inv_f = llama31_rope_inv_freq_np(
            dim=head_dim,
            theta=float(cfg.get("rope_theta", LLAMA31_ROPE_THETA)),
            factor=float(rs.get("factor", LLAMA31_ROPE_FACTOR)),
            low_freq_factor=float(rs.get("low_freq_factor", LLAMA31_LOW_FREQ_FACTOR)),
            high_freq_factor=float(rs.get("high_freq_factor", LLAMA31_HIGH_FREQ_FACTOR)),
            original_max_position_embeddings=int(
                rs.get("original_max_position_embeddings", LLAMA31_ORIG_MAX_POS)
            ),
        )
    return mx.array((1.0 / inv_f.astype(np.float64)).astype(np.float32), dtype=mx.float32)


def apply_llama31_rope_np(
    x: np.ndarray,
    positions: np.ndarray,
    inv_freq: np.ndarray | None = None,
) -> np.ndarray:
    """Apply exact Llama-3.1 full-dim scaled RoPE to x of shape (..., L, D)."""
    x32 = np.asarray(x, dtype=np.float32)
    pos = np.asarray(positions, dtype=np.float32)
    if inv_freq is None:
        inv_freq = llama31_rope_inv_freq_np(dim=x32.shape[-1])
    half = x32.shape[-1] // 2
    ang = pos[:, None] * inv_freq[None, :]  # (L, half)
    c = np.cos(ang).astype(np.float32)
    s = np.sin(ang).astype(np.float32)
    while c.ndim < x32.ndim:
        c = c[None, ...]
        s = s[None, ...]
    a = x32[..., :half]
    b = x32[..., half:]
    out = np.empty_like(x32)
    out[..., :half] = a * c - b * s
    out[..., half:] = b * c + a * s
    return out


def precompute_llama31_rope_cs_np(
    positions: np.ndarray,
    inv_freq: np.ndarray | None = None,
) -> np.ndarray:
    """Precompute [L, 128] = concat([cos(pos*w), sin(pos*w)]) using exact Llama-3.1 scaled inv_freq."""
    pos = np.asarray(positions, dtype=np.float32)
    if inv_freq is None:
        inv_freq = llama31_rope_inv_freq_np()
    ang = pos[:, None] * inv_freq[None, :]  # (L, 64)
    return np.concatenate([np.cos(ang), np.sin(ang)], axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------
# Pure-tokenizers Llama-3.1 Tokenizer Wrapper (Compatible with rung2_eval.py!)
# ---------------------------------------------------------------------------

class Llama3Tokenizer:
    """Lightweight HuggingFace `tokenizers` wrapper matching Llama-3.1-Instruct chat template."""

    BOS_ID = 128000
    EOT_ID = 128009
    EOM_ID = 128008
    EOS_ID = 128001
    START_HEADER_ID = 128006
    END_HEADER_ID = 128007

    def __init__(self, model_dir: Path = LLAMA31_DIR) -> None:
        self._tok = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
        self.bos_token_id = self.BOS_ID
        self.eos_token_id = self.EOT_ID
        self.stop_token_ids = {self.EOS_ID, self.EOM_ID, self.EOT_ID}

        self._user_prefix_ids = (
            [self.BOS_ID, self.START_HEADER_ID]
            + self.encode("system")
            + [self.END_HEADER_ID]
            + self.encode("\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n")
            + [self.EOT_ID, self.START_HEADER_ID]
            + self.encode("user")
            + [self.END_HEADER_ID]
            + self.encode("\n\n")
        )
        self._assistant_suffix_ids = (
            [self.EOT_ID, self.START_HEADER_ID]
            + self.encode("assistant")
            + [self.END_HEADER_ID]
            + self.encode("\n\n")
        )

    def encode(self, text: str, *, allow_special: bool = False, add_special_tokens: bool = False) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=bool(add_special_tokens or allow_special)).ids)

    def decode(self, ids: list[int] | tuple[int, ...], *, skip_special_tokens: bool = True) -> str:
        return str(self._tok.decode(list(ids), skip_special_tokens=skip_special_tokens))

    def encode_chat(self, user_content: str) -> list[int]:
        body = self.encode(user_content.strip())
        return self._user_prefix_ids + body + self._assistant_suffix_ids

    def encode_chat_split(self, hay_str: str, q_str: str) -> tuple[list[int], list[int]]:
        """Encode full prompt and split cleanly at haystack/question boundary (bit-exact concat!)."""
        full_content = (hay_str + q_str).strip()
        full_body = self.encode(full_content)
        full_ids = self._user_prefix_ids + full_body + self._assistant_suffix_ids

        hay_trimmed = hay_str.lstrip()
        hay_body_est = len(self.encode(hay_trimmed))
        # Stay safely before question boundary so NO question token leaks into haystack!
        hay_len = min(len(full_ids) - 16, max(256, len(self._user_prefix_ids) + hay_body_est - 2))
        q_len = len(full_ids) - hay_len
        if q_len < 32:
            hay_len = len(full_ids) - 48
        elif q_len > 180:
            hay_len = len(full_ids) - 160
        return full_ids[:hay_len], full_ids[hay_len:]


# ---------------------------------------------------------------------------
# Pure-MLX Quantized Llama-3.1-8B-Instruct-4bit Model + Preallocated KV Cache
# ---------------------------------------------------------------------------

class QLinear:
    __slots__ = ("weight", "scales", "biases", "group_size", "bits")

    def __init__(
        self,
        weight: mx.array,
        scales: mx.array,
        biases: mx.array,
        *,
        group_size: int = 64,
        bits: int = 4,
    ) -> None:
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self.group_size = group_size
        self.bits = bits

    def __call__(self, x: mx.array) -> mx.array:
        return mx.quantized_matmul(
            x,
            self.weight,
            self.scales,
            self.biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode="affine",
        )


class QEmbedding:
    __slots__ = ("weight", "scales", "biases", "group_size", "bits")

    def __init__(
        self,
        weight: mx.array,
        scales: mx.array,
        biases: mx.array,
        *,
        group_size: int = 64,
        bits: int = 4,
    ) -> None:
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self.group_size = group_size
        self.bits = bits

    def __call__(self, x: mx.array) -> mx.array:
        return mx.dequantize(
            self.weight[x],
            self.scales[x],
            self.biases[x],
            group_size=self.group_size,
            bits=self.bits,
            mode="affine",
        )


class Llama3KVCache:
    """Preallocated 4D [1, H_kv, cap, D] KV cache with O(1) zero-copy rewind."""

    def __init__(self, n_kv_heads: int, cap: int, head_dim: int, dtype: mx.Dtype) -> None:
        self.k_buf = mx.zeros((1, n_kv_heads, cap, head_dim), dtype=dtype)
        self.v_buf = mx.zeros((1, n_kv_heads, cap, head_dim), dtype=dtype)
        self.offset = 0
        self.cap = cap

    def update(self, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array, int]:
        t = int(k.shape[2])
        start = self.offset
        end = start + t
        assert end <= self.cap, f"KV cache overflow: {end} > {self.cap}"
        self.k_buf[:, :, start:end, :] = k
        self.v_buf[:, :, start:end, :] = v
        self.offset = end
        return self.k_buf[:, :, :end, :], self.v_buf[:, :, :end, :], end

    def rewind_to(self, pos: int) -> None:
        assert 0 <= pos <= self.cap
        self.offset = pos


class Llama3Layer:
    def __init__(
        self,
        lid: int,
        weights: dict[str, mx.array],
        *,
        n_q_heads: int,
        n_kv_heads: int,
        head_dim: int,
        rms_eps: float,
        rope_freqs: mx.array,
        group_size: int,
        bits: int,
    ) -> None:
        self.lid = lid
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.scale = 1.0 / math.sqrt(float(head_dim))
        self.rms_eps = rms_eps
        self.rope_freqs = rope_freqs

        p = f"model.layers.{lid}"
        self.in_norm_w = weights[f"{p}.input_layernorm.weight"]
        self.post_norm_w = weights[f"{p}.post_attention_layernorm.weight"]

        def _ql(sub: str) -> QLinear:
            return QLinear(
                weights[f"{p}.{sub}.weight"],
                weights[f"{p}.{sub}.scales"],
                weights[f"{p}.{sub}.biases"],
                group_size=group_size,
                bits=bits,
            )

        self.q_proj = _ql("self_attn.q_proj")
        self.k_proj = _ql("self_attn.k_proj")
        self.v_proj = _ql("self_attn.v_proj")
        self.o_proj = _ql("self_attn.o_proj")
        self.gate_proj = _ql("mlp.gate_proj")
        self.up_proj = _ql("mlp.up_proj")
        self.down_proj = _ql("mlp.down_proj")

    def __call__(
        self,
        x: mx.array,
        cache: Llama3KVCache,
        *,
        attn_hook: Any | None = None,
    ) -> mx.array:
        h = mx.fast.rms_norm(x, self.in_norm_w, self.rms_eps)
        b_sz, t_len, _ = h.shape

        q_pre = self.q_proj(h).reshape(b_sz, t_len, self.n_q_heads, self.head_dim).transpose(0, 2, 1, 3)
        k_pre = self.k_proj(h).reshape(b_sz, t_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(h).reshape(b_sz, t_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        offset = cache.offset
        q = mx.fast.rope(
            q_pre, dims=self.head_dim, traditional=False, base=None, scale=1.0, offset=offset, freqs=self.rope_freqs
        )
        k = mx.fast.rope(
            k_pre, dims=self.head_dim, traditional=False, base=None, scale=1.0, offset=offset, freqs=self.rope_freqs
        )

        if attn_hook is not None:
            attn_out = attn_hook(self, q_pre, k_pre, q, k, v, cache)
        else:
            k_all, v_all, _ = cache.update(k, v)
            mask = "causal" if t_len > 1 else None
            attn_out = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=self.scale, mask=mask)

        attn_flat = attn_out.transpose(0, 2, 1, 3).reshape(b_sz, t_len, self.n_q_heads * self.head_dim)
        x = x + self.o_proj(attn_flat)

        h2 = mx.fast.rms_norm(x, self.post_norm_w, self.rms_eps)
        x = x + self.down_proj(nn.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class Llama3Model:
    """Pure-MLX Meta-Llama-3.1-8B-Instruct-4bit (NO QK-Norm, D=128, H_q=32, H_kv=8, 32 layers)."""

    def __init__(self, model_dir: Path = LLAMA31_DIR) -> None:
        self.model_dir = Path(model_dir)
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        qcfg = self.config.get("quantization") or {"group_size": 64, "bits": 4}
        self.group_size = int(qcfg["group_size"])
        self.bits = int(qcfg["bits"])
        self.hidden_size = int(self.config["hidden_size"])
        self.n_layers = int(self.config["num_hidden_layers"])
        self.n_q_heads = int(self.config["num_attention_heads"])
        self.n_kv_heads = int(self.config["num_key_value_heads"])
        self.head_dim = self.hidden_size // self.n_q_heads
        self.rms_eps = float(self.config.get("rms_norm_eps", 1e-5))
        self.rope_freqs = llama31_rope_freqs_div_mx(self.config)

        weights = mx.load(str(self.model_dir / "model.safetensors"))
        self.compute_dtype = weights["model.norm.weight"].dtype
        self.embed_tokens = QEmbedding(
            weights["model.embed_tokens.weight"],
            weights["model.embed_tokens.scales"],
            weights["model.embed_tokens.biases"],
            group_size=self.group_size,
            bits=self.bits,
        )
        self.layers = [
            Llama3Layer(
                i,
                weights,
                n_q_heads=self.n_q_heads,
                n_kv_heads=self.n_kv_heads,
                head_dim=self.head_dim,
                rms_eps=self.rms_eps,
                rope_freqs=self.rope_freqs,
                group_size=self.group_size,
                bits=self.bits,
            )
            for i in range(self.n_layers)
        ]
        self.norm_w = weights["model.norm.weight"]
        self.lm_head = QLinear(
            weights["lm_head.weight"],
            weights["lm_head.scales"],
            weights["lm_head.biases"],
            group_size=self.group_size,
            bits=self.bits,
        )
        mx.eval(self.rope_freqs, self.norm_w)

    def make_caches(self, cap: int, kv_dtype: mx.Dtype | None = None) -> list[Llama3KVCache]:
        dt = kv_dtype if kv_dtype is not None else self.compute_dtype
        caches = [Llama3KVCache(self.n_kv_heads, cap, self.head_dim, dt) for _ in range(self.n_layers)]
        mx.eval(*[c.k_buf for c in caches], *[c.v_buf for c in caches])
        return caches

    def forward_hidden(
        self,
        tokens: mx.array,
        caches: list[Llama3KVCache],
        *,
        attn_hook: Any | None = None,
    ) -> mx.array:
        x = self.embed_tokens(tokens)
        for ly, c in zip(self.layers, caches):
            x = ly(x, c, attn_hook=attn_hook)
        return mx.fast.rms_norm(x, self.norm_w, self.rms_eps)

    def project_logits(self, h: mx.array) -> mx.array:
        return self.lm_head(h)

    def prefill_chunked(
        self,
        token_ids: list[int],
        caches: list[Llama3KVCache],
        *,
        chunk_size: int = 512,
        attn_hook: Any | None = None,
    ) -> mx.array:
        last_h = None
        n = len(token_ids)
        for c0 in range(0, n, chunk_size):
            ch = token_ids[c0 : min(n, c0 + chunk_size)]
            h = self.forward_hidden(mx.array([ch], dtype=mx.int32), caches, attn_hook=attn_hook)
            mx.eval(h)
            last_h = h[:, -1:, :]
        assert last_h is not None
        return last_h

    def greedy_generate(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        stop_ids: set[int],
        *,
        chunk_size: int = 512,
    ) -> list[int]:
        caches = self.make_caches(len(prompt_ids) + max_tokens + 16)
        last_h = self.prefill_chunked(prompt_ids, caches, chunk_size=chunk_size)
        lg = self.project_logits(last_h)
        mx.eval(lg)
        cur = int(mx.argmax(lg[0, 0]).item())
        out: list[int] = []
        for _ in range(max_tokens):
            if cur in stop_ids:
                break
            out.append(cur)
            if len(out) >= max_tokens:
                break
            hs = self.forward_hidden(mx.array([[cur]], dtype=mx.int32), caches)
            lg = self.project_logits(hs)
            mx.eval(lg)
            cur = int(mx.argmax(lg[0, 0]).item())
        return out


# ---------------------------------------------------------------------------
# Stage-0 Extraction (GPU Window under /tmp/m4_gpu_validation.lock!)
# ---------------------------------------------------------------------------

def _make_nolima_prompt(tokenizer: Llama3Tokenizer, target_len: int, seed: int) -> dict[str, Any]:
    case = {
        "id": f"nolima_{target_len}_geom",
        "task": "nolima",
        "builder": "nolima",
        "needle_id": "0401",
        "test_id": "T17_C02",
        "question_type": "onehop",
        "book": "haystack/rand_shuffle/rand_book_1.txt",
        "depth": 0.45,
        "shift": 131,
        "seed": seed,
        "target_context_tokens": target_len,
        "max_tokens": 32,
        "metric": "contains",
    }
    return build_nolima_case(case, tokenizer, cache_dir=kvc.NOLIMA_CACHE_DIR)


def extract_llama31_8b(lengths: list[int], n_decode_steps: int = 8) -> dict[str, Any]:
    swap_start = kvc.get_swap_used_mib()
    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()

    tokenizer = Llama3Tokenizer(LLAMA31_DIR)
    cases_by_len = {
        tlen: _make_nolima_prompt(tokenizer, tlen, seed=16100 + tlen) for tlen in lengths
    }

    extracted: dict[int, dict[str, Any]] = {}
    sanity: dict[str, Any] = {}
    t0_all = time.perf_counter()

    with cu.gpu_lock("exp1_extract_llama31_8b") as lk:
        model = Llama3Model(LLAMA31_DIR)
        print(
            f"[Llama-3.1-8B] Loaded: layers={model.n_layers}, H_q={model.n_q_heads}, "
            f"H_kv={model.n_kv_heads}, D={model.head_dim}, dtype={model.compute_dtype}"
        )
        try:
            # 1. Greedy generation sanity check BEFORE benchmarks
            raw_ids = [tokenizer.BOS_ID] + tokenizer.encode("The capital of France is")
            raw_gen = model.greedy_generate(raw_ids, max_tokens=16, stop_ids=tokenizer.stop_token_ids)
            raw_txt = tokenizer.decode(raw_gen, skip_special_tokens=True)

            chat_ids = tokenizer.encode_chat("What is the capital of France? Reply with just the city name.")
            chat_gen = model.greedy_generate(chat_ids, max_tokens=16, stop_ids=tokenizer.stop_token_ids)
            chat_txt = tokenizer.decode(chat_gen, skip_special_tokens=True)
            sanity = {
                "compute_dtype": str(model.compute_dtype),
                "raw_prompt": "The capital of France is",
                "raw_output": raw_txt,
                "chat_output": chat_txt,
                "raw_contains_paris": ("paris" in raw_txt.lower()),
                "chat_contains_paris": ("paris" in chat_txt.lower()),
            }
            print(f"[Llama-3.1-8B Sanity] raw={raw_txt!r} | chat={chat_txt!r}")
            assert sanity["raw_contains_paris"], f"Sanity check failed! raw_output={raw_txt!r}"
            mx.clear_cache()

            # 2. Extract real pre-RoPE & post-RoPE keys + decode queries on 8K and 16K NoLiMa
            for target_len in lengths:
                case = cases_by_len[target_len]
                tok_ids = tokenizer.encode_chat(case["prompt"])
                n_prompt = len(tok_ids)
                print(f"[Llama-3.1-8B] Extracting L={target_len} (actual prompt tokens={n_prompt})...")

                k_pre_chunks: dict[int, list[np.ndarray]] = {i: [] for i in range(model.n_layers)}
                k_post_chunks: dict[int, list[np.ndarray]] = {i: [] for i in range(model.n_layers)}
                q_dec_steps: dict[int, list[np.ndarray]] = {i: [] for i in range(model.n_layers)}
                mode_box = {"mode": "prefill"}

                def _capture_hook(ly: Llama3Layer, q_pre, k_pre, q, k, v, cache: Llama3KVCache):
                    if mode_box["mode"] == "prefill":
                        mx.eval(k_pre, k)
                        k_pre_chunks[ly.lid].append(np.array(k_pre[0].astype(mx.float16), copy=True))
                        k_post_chunks[ly.lid].append(np.array(k[0].astype(mx.float16), copy=True))
                    elif mode_box["mode"] == "decode":
                        mx.eval(q)
                        q_dec_steps[ly.lid].append(np.array(q[0, :, 0, :].astype(mx.float32), copy=True))
                    k_all, v_all, _ = cache.update(k, v)
                    mask = "causal" if int(q.shape[2]) > 1 else None
                    return mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=ly.scale, mask=mask)

                caches = model.make_caches(n_prompt + n_decode_steps + 32)
                last_h = model.prefill_chunked(tok_ids, caches, chunk_size=512, attn_hook=_capture_hook)
                lg0 = model.project_logits(last_h)
                mx.eval(lg0)
                next_tok = int(mx.argmax(lg0[0, 0]).item())
                gen_ids = [next_tok]

                mode_box["mode"] = "decode"
                stopped = next_tok in tokenizer.stop_token_ids
                ans_ids = [] if stopped else [next_tok]
                cur_tok = next_tok
                for _ in range(n_decode_steps):
                    hs = model.forward_hidden(mx.array([[cur_tok]], dtype=mx.int32), caches, attn_hook=_capture_hook)
                    lg = model.project_logits(hs)
                    mx.eval(lg)
                    cur_tok = int(mx.argmax(lg[0, 0]).item())
                    gen_ids.append(cur_tok)
                    if not stopped:
                        if cur_tok in tokenizer.stop_token_ids:
                            stopped = True
                        else:
                            ans_ids.append(cur_tok)

                ans_text = (
                    tokenizer.decode(ans_ids, skip_special_tokens=True)
                    if ans_ids
                    else tokenizer.decode(gen_ids[:8], skip_special_tokens=True)
                )
                nolima_ok = score_nolima_response(ans_text, case["gold_answers"])
                print(
                    f"[Llama-3.1-8B] L={target_len} answer={ans_text!r} "
                    f"gold={case['gold_answers']} score={nolima_ok}"
                )

                layer_data = {}
                for lid in range(model.n_layers):
                    layer_data[lid] = {
                        "k_pre": np.concatenate(k_pre_chunks[lid], axis=1),   # (8, L, 128) f16
                        "k_post": np.concatenate(k_post_chunks[lid], axis=1), # (8, L, 128) f16
                        "q_dec": np.stack(q_dec_steps[lid], axis=0),          # (N_dec, 32, 128) f32
                    }

                extracted[target_len] = {
                    "actual_prompt_tokens": n_prompt,
                    "gold_answers": case["gold_answers"],
                    "answer_text": ans_text,
                    "nolima_score": nolima_ok,
                    "n_layers": model.n_layers,
                    "layers": layer_data,
                }
                del caches, last_h, lg0, k_pre_chunks, k_post_chunks, q_dec_steps
                mx.clear_cache()
        finally:
            del model
            gc.collect()
            mx.clear_cache()

        mem = kvc.memory_report(swap_start)

    return {
        "model_id": "Meta-Llama-3.1-8B-Instruct-4bit",
        "sanity": sanity,
        "extract_wall_s": round(time.perf_counter() - t0_all, 3),
        "lock": lk,
        "memory": mem,
        "extracted": extracted,
    }


# ---------------------------------------------------------------------------
# CPU Analysis: Geometry Taxonomy & Full 16K Real-Key D=128 Shootout (Zero GPU!)
# ---------------------------------------------------------------------------

def build_single_head_geometry_stats_llama31(
    k_pre: np.ndarray,
    k_post: np.ndarray,
    rope_cs: np.ndarray,
    *,
    prefill_len: int = 2048,
) -> dict[str, float]:
    """Exact same geometric invariants as kv_codecs.build_single_head_geometry_stats,
    adapted for Llama-3.1 full-dim (128/128) scaled RoPE."""
    seq_len, d = k_post.shape
    assert d == 128
    plen = min(prefill_len, seq_len)
    kp = np.asarray(k_pre, dtype=np.float64)
    k = np.asarray(k_post, dtype=np.float64)

    # 1. Pre-RoPE additive carrier fraction (all 128 dims are rotated!)
    c_pre = kp[:plen].mean(axis=0)
    e_kp = float(np.mean(np.sum(kp ** 2, axis=1)))
    carrier_frac_all = float(np.sum(c_pre ** 2)) / max(e_kp, 1e-12)

    # 2. Post-RoPE additive centroid fraction
    mu = k[:plen].mean(axis=0)
    e_k = float(np.mean(np.sum(k ** 2, axis=1)))
    centroid_frac_all = float(np.sum(mu ** 2)) / max(e_k, 1e-12)

    # 3. Post-RoPE residual cone-axis fraction along e0 = mu/||mu|| AND top-1 PC1
    kc = k - mu[None, :]
    e_kc = float(np.mean(np.sum(kc ** 2, axis=1)))
    mu_norm = float(np.linalg.norm(mu))
    e0 = mu / mu_norm if mu_norm > 1e-9 else np.eye(1, d)[0]
    proj_e0 = kc @ e0
    cone_axis_e0_frac = float(np.mean(proj_e0 ** 2)) / max(e_kc, 1e-12)

    cov_kc = (kc.T @ kc) / float(seq_len)
    evals, evecs = np.linalg.eigh(cov_kc)
    pc1 = evecs[:, -1]
    pc1_frac = float(evals[-1]) / max(float(np.sum(evals)), 1e-12)
    pc1_e0_abs_cos = float(abs(np.dot(pc1, e0)))
    top4_frac = float(np.sum(evals[-4:])) / max(float(np.sum(evals)), 1e-12)

    # Post-carrier residual spectrum (using EXACT Llama-3.1 scaled RoPE rope_cs!)
    _, k_car_res = kvc.compose_carrier_residual_np(kp.astype(np.float32), rope_cs, plen, rot_dims=128)
    kcr64 = k_car_res.astype(np.float64)
    kcr_mu = kcr64[:plen].mean(axis=0)
    kcr_c = kcr64 - kcr_mu[None, :]
    cov_kcr = (kcr_c.T @ kcr_c) / float(seq_len)
    ev_kcr, _ = np.linalg.eigh(cov_kcr)
    post_carrier_pc1_frac = float(ev_kcr[-1]) / max(float(np.sum(ev_kcr)), 1e-12)
    post_carrier_energy_ratio = float(np.mean(np.sum(kcr64 ** 2, axis=1))) / max(e_kc, 1e-12)

    # 4. Radial CV & Sink-to-Median Radius Ratio (THE key non-QK-Norm comparison!)
    norms = np.linalg.norm(k, axis=1)
    norms_nosink = norms[16:] if seq_len > 32 else norms
    radial_cv_all = float(np.std(norms) / max(float(np.mean(norms)), 1e-12))
    radial_cv_nosink = float(np.std(norms_nosink) / max(float(np.mean(norms_nosink)), 1e-12))
    med_nosink = float(np.median(norms_nosink))
    sink_max_ratio = float(np.max(norms[:16])) / max(med_nosink, 1e-12) if seq_len > 16 else 1.0
    sink_mean_ratio = float(np.mean(norms[:16])) / max(med_nosink, 1e-12) if seq_len > 16 else 1.0

    c_norms = np.linalg.norm(kc, axis=1)
    c_norms_ns = c_norms[16:] if seq_len > 32 else c_norms
    centered_radial_cv = float(np.std(c_norms) / max(float(np.mean(c_norms)), 1e-12))
    centered_sink_max_ratio = (
        float(np.max(c_norms[:16])) / max(float(np.median(c_norms_ns)), 1e-12) if seq_len > 16 else 1.0
    )

    kappa_eff = mu_norm / max(math.sqrt(max(e_kc, 1e-12)), 1e-12)

    return {
        "pre_rope_carrier_frac": round(carrier_frac_all, 6),
        "pre_rope_carrier_frac_rot": round(carrier_frac_all, 6),
        "pre_rope_carrier_frac_nope": 0.0,
        "rope_energy_share": 1.0,
        "post_rope_centroid_frac": round(centroid_frac_all, 6),
        "post_rope_centroid_frac_rot": round(centroid_frac_all, 6),
        "post_rope_centroid_frac_nope": 0.0,
        "post_rope_cone_e0_frac": round(cone_axis_e0_frac, 6),
        "post_rope_cone_e0_vs_iso_x": round(cone_axis_e0_frac * float(d), 3),
        "post_rope_pc1_frac": round(pc1_frac, 6),
        "post_rope_pc1_vs_iso_x": round(pc1_frac * float(d), 3),
        "post_rope_pc1_e0_abs_cos": round(pc1_e0_abs_cos, 6),
        "post_rope_top4_frac": round(top4_frac, 6),
        "post_carrier_pc1_frac": round(post_carrier_pc1_frac, 6),
        "post_carrier_energy_vs_centered": round(post_carrier_energy_ratio, 6),
        "kappa_eff": round(kappa_eff, 4),
        "radial_cv_all": round(radial_cv_all, 6),
        "radial_cv_nosink": round(radial_cv_nosink, 6),
        "sink_max_to_median_ratio": round(sink_max_ratio, 4),
        "sink_mean_to_median_ratio": round(sink_mean_ratio, 4),
        "centered_radial_cv": round(centered_radial_cv, 6),
        "centered_sink_max_ratio": round(centered_sink_max_ratio, 4),
    }


def _summarize_dicts(dicts: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    keys = list(dicts[0].keys())
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = np.array([d[k] for d in dicts], dtype=np.float64)
        out[k] = {
            "mean": round(float(np.mean(vals)), 5),
            "median": round(float(np.median(vals)), 5),
            "p10": round(float(np.percentile(vals, 10)), 5),
            "p90": round(float(np.percentile(vals, 90)), 5),
            "min": round(float(np.min(vals)), 5),
            "max": round(float(np.max(vals)), 5),
        }
    return out


def analyze_llama31_d128(
    extracted: dict[int, dict[str, Any]],
    *,
    eval_len: int = 16384,
    prefill_len: int = 2048,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run full geometry taxonomy (8K & 16K) AND 8-codec 16K real-key D=128 shootout on CPU."""
    inv_freq = llama31_rope_inv_freq_np()
    geom_by_len: dict[str, Any] = {}

    per_layer_keys = [
        "pre_rope_carrier_frac",
        "post_rope_centroid_frac",
        "post_rope_cone_e0_frac",
        "post_rope_cone_e0_vs_iso_x",
        "post_rope_pc1_frac",
        "post_rope_pc1_vs_iso_x",
        "post_rope_pc1_e0_abs_cos",
        "post_rope_top4_frac",
        "post_carrier_pc1_frac",
        "post_carrier_energy_vs_centered",
        "kappa_eff",
        "radial_cv_all",
        "radial_cv_nosink",
        "sink_max_to_median_ratio",
        "sink_mean_to_median_ratio",
        "centered_radial_cv",
        "centered_sink_max_ratio",
    ]

    for tlen, rec in sorted(extracted.items()):
        n_prompt = rec["actual_prompt_tokens"]
        pos = np.arange(n_prompt, dtype=np.float32)
        rope_cs = precompute_llama31_rope_cs_np(pos, inv_freq=inv_freq)
        per_head: list[dict[str, Any]] = []
        per_layer_summary: list[dict[str, Any]] = []
        rope_max_err = 0.0
        rope_rel_err = 0.0
        chk_idx = np.concatenate([np.arange(0, 256), np.arange(max(256, n_prompt - 256), n_prompt)])

        for lid in range(rec["n_layers"]):
            ld = rec["layers"][lid]
            k_pre = ld["k_pre"].astype(np.float32)    # (8, L, 128)
            k_post = ld["k_post"].astype(np.float32)  # (8, L, 128)
            h_kv = k_post.shape[0]

            k_chk = apply_llama31_rope_np(k_pre[0, chk_idx], pos[chk_idx], inv_freq=inv_freq)
            abs_diff = float(np.max(np.abs(k_chk - k_post[0, chk_idx])))
            rel_diff = abs_diff / max(float(np.max(np.abs(k_post[0, chk_idx]))), 1e-6)
            rope_max_err = max(rope_max_err, abs_diff)
            rope_rel_err = max(rope_rel_err, rel_diff)

            layer_heads: list[dict[str, float]] = []
            for h in range(h_kv):
                st = build_single_head_geometry_stats_llama31(
                    k_pre[h], k_post[h], rope_cs, prefill_len=prefill_len
                )
                layer_heads.append(st)
                per_head.append({"layer": int(lid), "kv_head": int(h), **st})

            lsum: dict[str, Any] = {"layer": int(lid)}
            for k in per_layer_keys:
                vals = [d[k] for d in layer_heads]
                lsum[f"{k}_mean"] = round(float(np.mean(vals)), 5)
                lsum[f"{k}_max"] = round(float(np.max(vals)), 5)
            per_layer_summary.append(lsum)

        print(
            f"[Geometry L={tlen}] rope_alignment_max_abs_diff = {rope_max_err:.6f} "
            f"(rel={rope_rel_err:.6e}, assert <= 0.02)"
        )
        assert rope_max_err <= 0.02, f"Llama-3.1 RoPE alignment FAILED at L={tlen}: {rope_max_err}"

        geom_by_len[str(tlen)] = {
            "actual_prompt_tokens": n_prompt,
            "answer_text": rec["answer_text"],
            "gold_answers": rec["gold_answers"],
            "nolima_score": rec["nolima_score"],
            "n_kv_heads_total": len(per_head),
            "rope_alignment_max_abs_diff": round(rope_max_err, 6),
            "rope_alignment_max_rel_diff": round(rope_rel_err, 6),
            "aggregate": _summarize_dicts(
                [{k: v for k, v in d.items() if k not in ("layer", "kv_head")} for d in per_head]
            ),
            "per_layer_summary": per_layer_summary,
            "per_head": per_head,
        }

    # 16K Real-Key D=128 Codec Shootout across ALL 32 layers (256 KV heads, 16 sinks + 128 local guard)
    rec = extracted[eval_len]
    n_prompt = rec["actual_prompt_tokens"]
    pos = np.arange(n_prompt, dtype=np.float32)
    rope_cs = precompute_llama31_rope_cs_np(pos, inv_freq=inv_freq)
    scale = 1.0 / math.sqrt(128.0)

    codec_names = [
        "raw_gw_256b_unweighted_32b",
        "centered_gw_256b_34b",
        "carrier_gw_256b_34b",
        "rb2_112_32b",
        "keysketch_defl128_32b_mean",
        "keysketch_defl128_32b_pc1",
        "composed_carrier_defl128_32b_mu",
        "composed_carrier_defl128_32b_pc1",
    ]
    per_head_metrics: dict[str, list[dict[str, float]]] = {c: [] for c in codec_names}
    per_kv_shared_metrics: dict[str, list[dict[str, float]]] = {c: [] for c in codec_names}
    per_layer_shootout: list[dict[str, Any]] = []

    t_sh0 = time.perf_counter()
    for lid in range(rec["n_layers"]):
        ld = rec["layers"][lid]
        k_pre = ld["k_pre"].astype(np.float32)    # (8, L, 128)
        k_post = ld["k_post"].astype(np.float32)  # (8, L, 128)
        q_dec = ld["q_dec"].astype(np.float32)    # (N_dec, 32, 128)
        h_kv = k_post.shape[0]
        n_dec, h_q, _ = q_dec.shape
        gqa = h_q // h_kv

        layer_m: dict[str, list[dict[str, float]]] = {c: [] for c in codec_names}

        for kvh in range(h_kv):
            kp_h = k_pre[kvh]   # (L, 128)
            ko_h = k_post[kvh]  # (L, 128)
            q_sub = q_dec[:, kvh * gqa : (kvh + 1) * gqa, :].reshape(n_dec * gqa, 128)
            exact_scores = q_sub @ ko_h.T  # (N_q, L)

            seed_base = 5000 + 1000 * lid + 37 * kvh
            ap_map: dict[str, np.ndarray] = {}

            # 1-3: 256-bit GW baselines (exact 32B unweighted, 34B centered, 34B Llama-3.1 carrier)
            ap_map["raw_gw_256b_unweighted_32b"] = kvc.score_gw_head_np(
                q_sub, ko_h, mode="raw_unweighted", prefill_len=prefill_len,
                seed=seed_base + 1, n_hyperplanes=256,
            )
            ap_map["centered_gw_256b_34b"] = kvc.score_gw_head_np(
                q_sub, ko_h, mode="centered", prefill_len=prefill_len,
                seed=seed_base + 2, n_hyperplanes=256,
            )
            ap_map["carrier_gw_256b_34b"] = kvc.score_gw_head_np(
                q_sub, ko_h, mode="carrier", prefill_len=prefill_len,
                seed=seed_base + 3, k_pre=kp_h, rope_cs=rope_cs, rot_dims=128, n_hyperplanes=256,
            )

            # 4: Non-deflated RB2-112 (32 B/key)
            ap_map["rb2_112_32b"] = kvc.score_rb2_112_head_np(
                q_sub, ko_h, np.random.default_rng(seed_base + 4), prefill_len=prefill_len
            )

            # 5: Standalone KeySketchDeflated32B (e0 = mu/||mu||, 32 B/key)
            pk_dm = kvc.encode_defl128_head_np(
                ko_h, np.random.default_rng(seed_base + 5), prefill_len=prefill_len, axis_mode="mean"
            )
            ap_map["keysketch_defl128_32b_mean"] = kvc.score_defl128_head_np(q_sub, pk_dm)

            # 6: Standalone KeySketchDeflated32B (e0 = PC1, 32 B/key)
            pk_dp = kvc.encode_defl128_head_np(
                ko_h, np.random.default_rng(seed_base + 6), prefill_len=prefill_len, axis_mode="pc1"
            )
            ap_map["keysketch_defl128_32b_pc1"] = kvc.score_defl128_head_np(q_sub, pk_dp)

            # 7 & 8: Composed Pre-RoPE Carrier + Defl128 (exact 32 B/key!)
            c_pre, k_res = kvc.compose_carrier_residual_np(kp_h, rope_cs, prefill_len=prefill_len, rot_dims=128)
            c_scores = kvc.carrier_rope_scores_np(q_sub, c_pre, rope_cs, rot_dims=128)

            mu_post = ko_h[: min(prefill_len, n_prompt)].mean(axis=0)
            pk_cm = kvc.encode_defl128_head_np(
                k_res, np.random.default_rng(seed_base + 7), prefill_len=prefill_len,
                axis_mode="custom", custom_e0=mu_post,
            )
            ap_map["composed_carrier_defl128_32b_mu"] = c_scores + kvc.score_defl128_head_np(q_sub, pk_cm)

            pk_cp = kvc.encode_defl128_head_np(
                k_res, np.random.default_rng(seed_base + 8), prefill_len=prefill_len, axis_mode="pc1"
            )
            ap_map["composed_carrier_defl128_32b_pc1"] = c_scores + kvc.score_defl128_head_np(q_sub, pk_cp)

            # Evaluate metrics (per-Q + shared-KV)
            mid_lo, mid_hi = 16, n_prompt - 128
            ex_g = exact_scores.reshape(n_dec, gqa, n_prompt)
            p_g_list = []
            g_mass_list = []
            for s_i in range(n_dec):
                ex_s = ex_g[s_i] * scale
                ex_s = ex_s - np.max(ex_s, axis=-1, keepdims=True)
                p_s = np.exp(np.clip(ex_s, -60.0, 0.0))
                p_s /= np.maximum(np.sum(p_s, axis=-1, keepdims=True), 1e-12)
                p_g_list.append(p_s)
                g_mass_list.append(np.sum(p_s[:, :mid_lo], axis=-1) + np.sum(p_s[:, mid_hi:], axis=-1))

            for cname in codec_names:
                ap = ap_map[cname]
                m = kvc.eval_real_attention_metrics(
                    exact_scores, ap, scale=scale, ks=(64, 128, 256, 512), n_sinks=16, n_local=128
                )
                per_head_metrics[cname].append(m)
                layer_m[cname].append(m)

                ap_g = ap.reshape(n_dec, gqa, n_prompt)
                ap_gc = ap_g - np.max(ap_g, axis=-1, keepdims=True)
                shared_sc = np.max(ap_gc, axis=1)  # (n_dec, L)
                sm256, sm512 = [], []
                for s_i in range(n_dec):
                    p_s = p_g_list[s_i]
                    gm = g_mass_list[s_i]
                    sc_mid = shared_sc[s_i, mid_lo:mid_hi]
                    for k_tot, out_l in ((256, sm256), (512, sm512)):
                        k_mid = k_tot - 144
                        idx_m = np.argpartition(-sc_mid, k_mid - 1)[:k_mid] + mid_lo
                        out_l.append(float(np.mean(gm + np.sum(p_s[:, idx_m], axis=-1))))
                per_kv_shared_metrics[cname].append({
                    "shared_kv_guarded_256_mass_pct": round(float(np.mean(sm256)) * 100.0, 2),
                    "shared_kv_guarded_512_mass_pct": round(float(np.mean(sm512)) * 100.0, 2),
                })

        per_layer_shootout.append({
            "layer": int(lid),
            **{
                cname: {
                    "scaled_logit_mse": round(float(np.mean([d["scaled_logit_mse"] for d in layer_m[cname]])), 5),
                    "centered_score_corr": round(float(np.mean([d["centered_score_corr"] for d in layer_m[cname]])), 5),
                    "mid_rec_at_64_pct": round(float(np.mean([d["mid_rec_at_64_pct"] for d in layer_m[cname]])), 2),
                    "guarded_total_256_mass_pct": round(float(np.mean([d["guarded_total_256_mass_pct"] for d in layer_m[cname]])), 2),
                    "guarded_total_512_mass_pct": round(float(np.mean([d["guarded_total_512_mass_pct"] for d in layer_m[cname]])), 2),
                }
                for cname in ("rb2_112_32b", "keysketch_defl128_32b_mean", "keysketch_defl128_32b_pc1", "composed_carrier_defl128_32b_pc1")
            },
        })
        if (lid + 1) % 8 == 0:
            print(f"[Shootout 16K] Finished layer {lid + 1}/{rec['n_layers']} ({time.perf_counter() - t_sh0:.1f}s)")

    shootout_summary = {}
    for cname in codec_names:
        agg_q = _summarize_dicts(per_head_metrics[cname])
        agg_kv = _summarize_dicts(per_kv_shared_metrics[cname])
        shootout_summary[cname] = {
            **{k: v["mean"] for k, v in agg_q.items()},
            **{k: v["mean"] for k, v in agg_kv.items()},
            "median_mid_rec_at_64_pct": agg_q["mid_rec_at_64_pct"]["median"],
            "p10_guarded_512_mass_pct": agg_q["guarded_total_512_mass_pct"]["p10"],
            "p10_shared_kv_512_mass_pct": agg_kv["shared_kv_guarded_512_mass_pct"]["p10"],
        }

    return geom_by_len, {
        "eval_len": eval_len,
        "actual_prompt_tokens": n_prompt,
        "prefill_len": prefill_len,
        "n_layers": rec["n_layers"],
        "n_kv_heads_total": rec["n_layers"] * 8,
        "shootout_wall_s": round(time.perf_counter() - t_sh0, 2),
        "codecs": shootout_summary,
        "per_layer": per_layer_shootout,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lengths", default="8192,16384")
    p.add_argument("--eval-len", type=int, default=16384)
    p.add_argument("--prefill-len", type=int, default=2048)
    p.add_argument("--n-decode-steps", type=int, default=8)
    p.add_argument("--out", default=str(EXP_DIR / "exp1_llama31_8b.json"))
    args = p.parse_args()

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    ext = extract_llama31_8b(lengths, n_decode_steps=args.n_decode_steps)
    geom_by_len, shootout = analyze_llama31_d128(
        ext["extracted"], eval_len=args.eval_len, prefill_len=args.prefill_len
    )

    out_doc = {
        "model_id": ext["model_id"],
        "arch": {
            "n_layers": 32,
            "n_q_heads": 32,
            "n_kv_heads": 8,
            "gqa_ratio": 4,
            "head_dim": 128,
            "rot_dims": 128,
            "qk_norm": False,
            "rope_theta": LLAMA31_ROPE_THETA,
            "rope_scaling": {
                "rope_type": "llama3",
                "factor": LLAMA31_ROPE_FACTOR,
                "low_freq_factor": LLAMA31_LOW_FREQ_FACTOR,
                "high_freq_factor": LLAMA31_HIGH_FREQ_FACTOR,
                "original_max_position_embeddings": LLAMA31_ORIG_MAX_POS,
            },
        },
        "sanity": ext["sanity"],
        "extract_wall_s": ext["extract_wall_s"],
        "lock": ext["lock"],
        "memory": ext["memory"],
        "main_kv_d128_geometry": geom_by_len,
        "main_kv_d128_shootout_16k": shootout,
    }
    cu.save_json(Path(args.out), out_doc)

    print(f"\n=== EXP 1 SUMMARY: {out_doc['model_id']} (extract={out_doc['extract_wall_s']}s, lock_hold={out_doc['lock']['hold_s']}s) ===")
    print(f"Memory: peak_phys={out_doc['memory']['peak_phys_footprint_gib']} GiB, swap_delta={out_doc['memory'].get('swap_delta_mib')} MiB")
    for tlen_s, gd in geom_by_len.items():
        ag = gd["aggregate"]
        print(
            f"  [Geom L={tlen_s} (toks={gd['actual_prompt_tokens']}, rope_err={gd['rope_alignment_max_abs_diff']})]\n"
            f"    pre_rope_carrier={ag['pre_rope_carrier_frac']['mean']:.4f} (med {ag['pre_rope_carrier_frac']['median']:.4f}, p90 {ag['pre_rope_carrier_frac']['p90']:.4f})\n"
            f"    post_rope_centroid={ag['post_rope_centroid_frac']['mean']:.4f}, e0_cone={ag['post_rope_cone_e0_frac']['mean']:.4f} ({ag['post_rope_cone_e0_vs_iso_x']['mean']:.2f}x iso)\n"
            f"    pc1={ag['post_rope_pc1_frac']['mean']:.4f} ({ag['post_rope_pc1_vs_iso_x']['mean']:.2f}x iso), top4={ag['post_rope_top4_frac']['mean']:.4f}, post_car_pc1={ag['post_carrier_pc1_frac']['mean']:.4f}\n"
            f"    radial_cv_all={ag['radial_cv_all']['mean']:.4f} (nosink={ag['radial_cv_nosink']['mean']:.4f}), "
            f"sink_max/med={ag['sink_max_to_median_ratio']['mean']:.3f}x (p90={ag['sink_max_to_median_ratio']['p90']:.3f}x, max={ag['sink_max_to_median_ratio']['max']:.3f}x)\n"
            f"    centered_radial_cv={ag['centered_radial_cv']['mean']:.4f}, centered_sink_max={ag['centered_sink_max_ratio']['mean']:.3f}x (max={ag['centered_sink_max_ratio']['max']:.3f}x)"
        )

    print("\n16K Real-Key D=128 Codec Shootout (all 32 layers / 256 KV heads):")
    for cname, m in shootout["codecs"].items():
        print(
            f"  {cname:36s} | sc_mse={m['scaled_logit_mse']:.4f} | corr={m['centered_score_corr']:.4f} "
            f"| Rec@64={m['rec_at_64_pct']:5.1f}% | MidRec@64={m['mid_rec_at_64_pct']:5.1f}% "
            f"| Mass@64={m['mass_at_64_pct']:5.1f}% | G256={m['guarded_total_256_mass_pct']:5.1f}% "
            f"| G512={m['guarded_total_512_mass_pct']:5.1f}% (Oracle {m['guarded_total_512_oracle_mass_pct']:5.1f}%)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

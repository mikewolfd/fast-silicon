"""Qwen4-Exp text model, hybrid caches, and optional multi-token prediction."""

from dataclasses import dataclass, field, fields, replace
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from fast_shared.gdn_kernels import (
    RMSNormGated,
    fused_gdn_pre_recurrence,
    fused_swiglu,
    gdn_delta_update,
    gdn_layer_state_mode,
    normalize_gdn_state_mode,
)

from . import _decode_kernels as b1
from ._head import ACTIVE_VOCAB_SIZE, ColdLMHead, HeadRows, _argmax_bf16_single_pass
from .hc import (
    Qwen4GatedResidual,
    Qwen4RMSNorm,
    _linear_rows,
    _pack_into,
    _project,
    hc_write,
)
from .ple import PLEState
from .qsa import BatchQSAKVCache, Qwen4SparseAttention


_BATCH_SLOTS_CACHE: dict[int, mx.array] = {}


def _batch_slots(batch: int) -> mx.array:
    arr = _BATCH_SLOTS_CACHE.get(batch)
    if arr is None:
        arr = mx.arange(batch, dtype=mx.int32)
        if len(_BATCH_SLOTS_CACHE) < 32:
            _BATCH_SLOTS_CACHE[batch] = arr
    return arr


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
    mtp: dict = field(default_factory=dict)

    def __post_init__(self):
        self.rope_parameters = {
            **_default_rope(),
            **(self.rope_parameters or {}),
        }
        self.quantization = self.quantization or {}
        self.quantization_config = self.quantization_config or {}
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


@dataclass
class DeltaSlotCache:
    """Keep the convolution window and recurrence state between calls."""

    state_mode: str = "fp32"
    conv_state: mx.array | None = None
    rec_state: mx.array | tuple[mx.array, ...] | None = None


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
        cache: DeltaSlotCache | None = None,
        *,
        valid_lengths=None,
        fast_b1=False,
    ):
        b, t, _ = x.shape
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
        y, state = gdn_delta_update(
            q,
            k,
            v,
            g,
            beta,
            state,
            state_mode="fp32" if cache is None else self.state_mode(cache.state_mode),
            exact_order=True,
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
    def __init__(self, config):
        super().__init__()
        e, h, i = config.num_experts, config.hidden_size, config.moe_intermediate_size
        self.gate_up_proj = _ExpertProjection(e, 2 * i, h)
        self.down_proj = _ExpertProjection(e, h, i)

    def forward_sorted(self, x, experts):
        order = mx.argsort(experts.reshape(-1))
        rhs = experts.reshape(-1)[order]
        lhs = order // experts.shape[-1]
        x_sorted = x[lhs][:, None, :]
        gate, up = mx.split(self.gate_up_proj(x_sorted, None, rhs), 2, axis=-1)
        down = self.down_proj(fused_swiglu(gate, up), None, rhs)
        return down, mx.argsort(order).astype(mx.uint32)

    def __call__(self, x, experts):
        if experts.size < 64:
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

    def __call__(self, x):
        p = _project(x, self._projections(), self._packed)
        return self.down_proj(fused_swiglu(p["gate"], p["up"]))


class Qwen4SparseMoeBlock(nn.Module):
    def __init__(self, config: Qwen4Config, *, fp32_router=False):
        super().__init__()
        h = config.hidden_size
        self.gate = nn.Linear(h, config.num_experts, bias=False)
        self.switch_mlp = _SwitchGLU(config)
        self.shared_expert = _SharedExpert(h, config.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(h, 1, bias=False)
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.fp32_router = fp32_router

    def pack(self, *, release_sources=False):
        self.shared_expert.pack(release_sources=release_sources)
        return self

    def route(self, x):
        if self.fp32_router:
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
            logits = x.astype(mx.float32) @ weight.astype(mx.float32).T
        elif isinstance(self.gate, nn.QuantizedLinear):
            logits = self.gate(x.astype(mx.bfloat16)).astype(mx.bfloat16)
        else:
            logits = x.astype(mx.bfloat16) @ self.gate.weight.astype(mx.bfloat16).T
        probs = mx.softmax(logits, axis=-1, precise=True)
        indices = mx.stop_gradient(
            mx.argpartition(probs, kth=-self.top_k, axis=-1)[..., -self.top_k :]
        )
        scores = mx.take_along_axis(probs, indices, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        return indices, scores

    def _can_fast_b1_route(self, flat):
        return (
            flat.shape == (1, 2048)
            and flat.dtype == mx.bfloat16
            and not self.fp32_router
            and self.top_k == 8
            and self.norm_topk_prob
            and not isinstance(self.gate, nn.QuantizedLinear)
            and self.gate.weight.shape == (256, 2048)
            and self.gate.weight.dtype == mx.bfloat16
            and self.gate.get("bias") is None
            and not isinstance(self.shared_expert_gate, nn.QuantizedLinear)
            and self.shared_expert_gate.weight.shape == (1, 2048)
            and self.shared_expert_gate.weight.dtype == mx.bfloat16
            and self.shared_expert_gate.get("bias") is None
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        )

    def components_sorted(self, x):
        flat = x.reshape(-1, x.shape[-1])
        indices, scores = self.route(flat)
        down, inv_order = self.switch_mlp.forward_sorted(flat, indices)
        shared = self.shared_expert(flat)
        shared_gate = mx.sigmoid(_linear_rows(self.shared_expert_gate, flat))
        return (
            down,
            inv_order,
            scores if scores.dtype == down.dtype else scores.astype(down.dtype),
            shared,
            shared_gate,
        )

    def components(self, x, *, fast_b1=False):
        flat = x.reshape(-1, x.shape[-1])
        if fast_b1 and self._can_fast_b1_route(flat):
            logits = self.gate(flat)
            indices, scores, shared_gate = b1.moe_route_b1(
                logits, flat, self.shared_expert_gate.weight
            )
            y = self.switch_mlp(flat, indices)
            shared = self.shared_expert(flat)
            return y, scores if scores.dtype == y.dtype else scores.astype(y.dtype), shared, shared_gate
        indices, scores = self.route(flat)
        y = self.switch_mlp(flat, indices)
        shared = self.shared_expert(flat)
        shared_gate = mx.sigmoid(_linear_rows(self.shared_expert_gate, flat))
        return y, scores.astype(y.dtype), shared, shared_gate

    def __call__(self, x, *, fast_b1=False):
        y, scores, shared, shared_gate = self.components(x, fast_b1=fast_b1)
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
        fp32_router=False,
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
            return b1.moe_write_norm_prefill(
                hidden, down, inv_order, scores, shared, shared_gate, gates, next_norm
            )
        mlp_out = self.mlp(mixed)
        if next_norm is None:
            return hc_write(hidden, mlp_out, gates), None
        return b1.hc_write_norm(hidden, mlp_out, gates, next_norm)

    def __call__(
        self,
        hidden,
        cache=None,
        *,
        ple_state=None,
        ple_embeds_override=None,
        position_ids=None,
        valid_lengths=None,
    ):
        if self.ple is not None:
            if ple_embeds_override is None:
                raise ValueError("PLE requires token IDs or precomputed embeddings")
            hidden = hidden + self.ple(
                hidden, ple_embeds_override.astype(hidden.dtype), ple_state
            )
        mixed, streams, gates = self.attn_hyper_connection(hidden)
        if self.is_linear:
            branch = self.linear_attn(mixed, cache, valid_lengths=valid_lengths)
        else:
            branch = self.self_attn(mixed, cache=cache, position_ids=position_ids)
        hidden = hc_write(streams, branch, gates)
        mixed, streams, gates = self.mlp_hyper_connection(hidden)
        return hc_write(streams, self.mlp(mixed), gates)


def _mixer(config, *, use_combine=True):
    return Qwen4GatedResidual(
        config.hidden_size,
        config.hc_count,
        config.hc_lowrank,
        config.rms_norm_eps,
        use_combine=use_combine,
    )


def _qsa_cache(config, batch_size, capacity, dtype, kv_mode="bf16"):
    return BatchQSAKVCache(
        batch_size,
        capacity,
        config.num_key_value_heads,
        config.head_dim,
        config.indexer_head_dim,
        compress_ratio=config.indexer_compress_ratio,
        dtype=dtype,
        kv_mode=kv_mode,
    )


class Qwen4MTPModule(nn.Module):
    """Predict from a new token embedding and the target's unmixed streams."""

    def __init__(self, config: Qwen4Config, *, fp32_router=False):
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

    def fuse_inputs(self, token_embed, hidden_4stream):
        c = self.config
        streams = hidden_4stream.reshape(
            *token_embed.shape[:-1], c.hc_count * c.hidden_size
        )
        normed = self.pre_fc_norm_hidden(streams).reshape(
            *streams.shape[:-1], c.hc_count, c.hidden_size
        )
        emb = self.fc_embedding(self.pre_fc_norm_embedding(token_embed))
        return (emb[..., None, :] + self.fc_hidden(normed)).reshape(streams.shape)

    def __call__(self, token_embed, hidden_4stream, cache=None, *, position_ids=None):
        h = self.layers[0](
            self.fuse_inputs(token_embed, hidden_4stream),
            cache,
            position_ids=position_ids,
        )
        return self.hyper_connection_mixer(h), h


@dataclass
class Qwen4Cache:
    layers: list
    ple_states: dict[int, PLEState]


class Qwen4LanguageModel(nn.Module):
    def __init__(self, config: Qwen4Config, *, load_mtp=False, fp32_router=False):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [
            Qwen4DecoderLayer(config, i, fp32_router=fp32_router)
            for i in range(config.num_hidden_layers)
        ]
        self.hyper_connection_mixer = _mixer(config, use_combine=False)
        self.mtp = Qwen4MTPModule(config, fp32_router=fp32_router) if load_mtp else None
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

    def make_cache(
        self, capacity, batch_size=1, *, gdn_state_mode="fp32", kv_mode="bf16"
    ):
        c = self.config
        dtype = (
            self.embed_tokens.scales.dtype
            if isinstance(self.embed_tokens, nn.QuantizedEmbedding)
            else self.embed_tokens.weight.dtype
        )
        return Qwen4Cache(
            [
                DeltaSlotCache(layer.linear_attn.state_mode(gdn_state_mode))
                if layer.is_linear
                else _qsa_cache(c, batch_size, capacity, dtype, kv_mode)
                for layer in self.layers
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
            entry.state_mode == "fp32"
            if layer.is_linear
            else entry.b_slots == 1
            and entry.kv_mode == "bf16"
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
                    side = cache.ple_states[i].lookup_cpu(
                        self.ple_embeddings[i], host_token_ids
                    )
            h, normed = self._decode_b1_layer(i, h, normed, cache, side)
            if i % 4 == 0:
                mx.async_eval(h, normed) if normed is not None else mx.async_eval(h)
        mixed, _ = b1.hc_mix(self.hyper_connection_mixer, normed)
        return (mixed, h) if return_streams else mixed

    def forward_hidden(
        self,
        inputs,
        cache=None,
        *,
        ple_embeds_override=None,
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
                return_streams=return_streams,
            )
        embeddings = self.embed_tokens(inputs)
        hidden = mx.tile(embeddings, (1, 1, self.config.hc_count))
        c = self.config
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
                        precomputed = (
                            state.lookup_cpu(table, tokens)
                            if state is not None
                            else table.lookup_cpu(tokens)[0]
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
                if (i + 1) % 8 == 0:
                    mx.async_eval(hidden, normed) if normed is not None else mx.async_eval(
                        hidden
                    )
            if normed is None:
                normed = b1.hc_norm(hidden, self.hyper_connection_mixer.hc_norm)
            mixed = self.hyper_connection_mixer.mix_from_normed(normed)
            return (mixed, hidden) if return_streams else mixed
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
                        np.asarray(inputs) if host_token_ids is None else host_token_ids
                    )
                    table = self.ple_embeddings[i]
                    precomputed = (
                        state.lookup_cpu(table, tokens)
                        if state is not None
                        else table.lookup_cpu(tokens)[0]
                    )
            hidden = layer(
                hidden,
                cache.layers[i] if cache is not None else None,
                ple_state=state,
                ple_embeds_override=precomputed,
                position_ids=position_ids,
            )
        mixed = self.hyper_connection_mixer(hidden)
        return (mixed, hidden) if return_streams else mixed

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


def load_qwen4_model(model_dir, **kwargs):
    """Load local checkpoint shards, materializing only tensors used by the text model."""
    from ._checkpoint import load_qwen4_model as load

    return load(model_dir, **kwargs)


__all__ = [
    "ColdLMHead",
    "DeltaSlotCache",
    "Qwen4Cache",
    "Qwen4Config",
    "Qwen4DecoderLayer",
    "Qwen4GatedDeltaNet",
    "Qwen4LanguageModel",
    "Qwen4MTPModule",
    "Qwen4SparseMoeBlock",
    "load_qwen4_model",
]

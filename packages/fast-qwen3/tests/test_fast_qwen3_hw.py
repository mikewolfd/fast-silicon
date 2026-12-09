"""Hardware tests for `fast-qwen3` on Apple Silicon: real checkpoints (`@pytest.mark.gpu_ane`) and Metal kernels."""

from __future__ import annotations

import fcntl
import gc
import os
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_qwen3 import (
    FastQwen3Engine,
    FastQwen3Model,
    FastQwen3Tokenizer,
    Qwen3MtpDrafter,
    resolve_paths,
)
from fast_qwen3.gdn_kernels import (
    dequantize_gdn_state,
    dequantize_gdn_state_ef4,
    gated_delta_update_fallback,
    gdn_delta_update,
    gdn_delta_update_slot_indexed,
    quantize_gdn_state_blk32,
    quantize_gdn_state_ef4,
)
from test_fast_qwen3_gdn_state_cpu import make_gdn_trace, rel_err, rollout_gdn

LOCK_PATH = Path("/tmp/m4_gpu_validation.lock")


def _find_cached_qwen35_checkpoints() -> list[tuple[str, Path]]:
    paths = resolve_paths()
    found: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for preset in ("4b", "0.8b", "0.8b-bf16", "2b"):
        try:
            snap = paths.resolve_model_dir(preset, local_files_only=True)
            if snap not in seen:
                seen.add(snap)
                found.append((preset, snap))
        except Exception:
            continue
    return found


@pytest.mark.gpu_ane
def test_real_qwen35_strict_json_fusion_ulp_and_speculative() -> None:
    ckpts = _find_cached_qwen35_checkpoints()
    if not ckpts and os.environ.get("FAST_QWEN3_ALLOW_DOWNLOAD") != "1":
        pytest.skip("No cached Qwen3.5 checkpoint found locally (run `fast-qwen3 setup-weights --allow-download`)")

    preset, snap = ckpts[0] if ckpts else ("4b", resolve_paths().resolve_model_dir("4b", local_files_only=False))
    mx.set_cache_limit(512 << 20)
    LOCK_PATH.touch(exist_ok=True)
    with open(LOCK_PATH, "r+", encoding="utf-8") as lock_fp:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
        tok = FastQwen3Tokenizer(snap)

        # 1. Verify 0.0-ULP fusion parity between SpecBucketedLinearGroup and unfused projections
        m_unfused, _ = FastQwen3Model.from_pretrained(snap, enable_fusion=False)
        probe_ids = tok.encode_chat(
            "Acme Robotics submitted its annual safety audit in 2025.",
            system_prompt="Extract company and year as JSON.",
            enable_thinking=False,
        )
        inp = mx.array([probe_ids], dtype=mx.int32)
        logits_u = m_unfused(inp, m_unfused.make_cache(kv_step=128))
        mx.eval(logits_u)
        del m_unfused
        gc.collect()
        mx.clear_cache()

        m_fused, mtp_w = FastQwen3Model.from_pretrained(snap, enable_fusion=True)
        logits_f = m_fused(inp, m_fused.make_cache(kv_step=128))
        mx.eval(logits_f)
        lf_last = logits_f[0, -1].astype(mx.float32)
        lu_last = logits_u[0, -1].astype(mx.float32)
        cos_sim = float(
            (mx.sum(lf_last * lu_last) / (mx.sqrt(mx.sum(lf_last * lf_last)) * mx.sqrt(mx.sum(lu_last * lu_last)) + 1e-12)).item()
        )
        max_diff = float(mx.max(mx.abs(lf_last - lu_last)).item())
        assert cos_sim >= 0.999, f"Expected >=0.999 32-layer BF16 cosine parity on {preset}, got {cos_sim}"
        assert max_diff <= 1.5, f"Expected <=1.5 BF16 logit diff on {preset}, got {max_diff}"
        assert int(mx.argmax(lf_last).item()) == int(mx.argmax(lu_last).item())
        del logits_u, logits_f

        # 2. Verify strict JSON extraction + LCP prefix cache + left-pad B=2 batching + speculative greedy match
        drafter = Qwen3MtpDrafter.from_mtp_weights(m_fused, mtp_w)
        eng = FastQwen3Engine(model=m_fused, tokenizer=tok, mtp_drafter=drafter)
        try:
            schema = {
                "type": "object",
                "properties": {
                    "company": {"type": "string"},
                    "year": {"type": "integer"},
                },
                "required": ["company", "year"],
                "additionalProperties": False,
            }
            sys_p = (
                "You are a deterministic structured extraction assistant. "
                "Extract the exact company name and integer filing year as strict JSON."
            )
            batch = eng.generate_batch(
                [
                    "Acme Robotics submitted its annual safety audit in 2025.",
                    "Northstar BioLabs published clinical phase-3 results in 2026.",
                ],
                system_prompt=sys_p,
                json_schema=schema,
                max_tokens=64,
                batch_size=2,
            )
            assert len(batch.items) == 2
            for item in batch.items:
                assert item.valid_json is True
                assert item.valid_schema is True
                assert isinstance(item.parsed["year"], int)

            # Speculative greedy T=0 factual coherence & prefix agreement (allowing qmv vs qmm BF16 1-ULP tie-breaks)
            sp_on = eng.generate("Answer in one word: what is the capital of France?", max_tokens=16, speculative=True)
            sp_off = eng.generate("Answer in one word: what is the capital of France?", max_tokens=16, speculative=False)
            assert "Paris" in sp_on.text and "Paris" in sp_off.text
            assert sp_on.token_ids[:2] == sp_off.token_ids[:2]
        finally:
            eng.close()
            del m_fused
            gc.collect()
            mx.clear_cache()


@pytest.mark.gpu_ane
def test_apple10_mpp_prefill_parity_on_real_checkpoint() -> None:
    from fast_shared.hw_check import supports_apple10_nax

    ckpts = _find_cached_qwen35_checkpoints()
    if not ckpts:
        pytest.skip("No cached Qwen3.5 checkpoint found locally")

    preset, snap = ckpts[0]
    LOCK_PATH.touch(exist_ok=True)
    with open(LOCK_PATH, "r+", encoding="utf-8") as lock_fp:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
        tok = FastQwen3Tokenizer(snap)
        ids = tok.encode_chat(
            "Summarize the quarterly municipal water infrastructure report and safety audit. " * 24,
            system_prompt="Return concise JSON.",
            enable_thinking=False,
        )
        assert len(ids) >= 128
        inp = mx.array([ids], dtype=mx.int32)

        m_ref, _ = FastQwen3Model.from_pretrained(snap, enable_fusion=True, enable_mpp_linear=False)
        lg_ref = m_ref(inp, m_ref.make_cache(kv_step=256))[:, -1, :].astype(mx.float32)
        mx.eval(lg_ref)
        del m_ref
        gc.collect()
        mx.clear_cache()

        m_mpp, _ = FastQwen3Model.from_pretrained(snap, enable_fusion=True, enable_mpp_linear=True, mpp_w8a8=True)
        lg_mpp = m_mpp(inp, m_mpp.make_cache(kv_step=256))[:, -1, :].astype(mx.float32)
        mx.eval(lg_mpp)

        st = m_mpp.mpp_linear_stats()
        if not supports_apple10_nax():
            assert st["enabled"] is False
            assert st["packed_modules"] == 0
            assert int(mx.argmax(lg_mpp[0]).item()) == int(mx.argmax(lg_ref[0]).item())
        else:
            assert st["enabled"] is True
            assert st["w4_calls"] > 0
            logit_cos = float(
                (mx.sum(lg_ref[0] * lg_mpp[0]) / (mx.sqrt(mx.sum(lg_ref[0] ** 2)) * mx.sqrt(mx.sum(lg_mpp[0] ** 2)) + 1e-12)).item()
            )
            p_ref = mx.softmax(lg_ref[0], axis=-1)
            p_mpp = mx.softmax(lg_mpp[0], axis=-1)
            prob_cos = float(
                (mx.sum(p_ref * p_mpp) / (mx.sqrt(mx.sum(p_ref ** 2)) * mx.sqrt(mx.sum(p_mpp ** 2)) + 1e-12)).item()
            )
            assert logit_cos >= 0.995, f"Apple10 MPP logit parity regression on {preset}: logit_cos={logit_cos}"
            assert prob_cos >= 0.99, f"Apple10 MPP softmax parity regression on {preset}: prob_cos={prob_cos}"
            assert int(mx.argmax(lg_mpp[0]).item()) == int(mx.argmax(lg_ref[0]).item())
        del m_mpp, lg_ref, lg_mpp
        gc.collect()
        mx.clear_cache()


@pytest.mark.gpu_ane
def test_generate_batch_multimodal_parity_on_real_checkpoint() -> None:
    import json
    from PIL import Image, ImageDraw
    from fast_qwen3 import FastQwen3Engine

    from fast_shared.qwen35_vision import _inspect_hdr_keys, _normalize_vision_key

    candidates: list[tuple[str, Path]] = list(_find_cached_qwen35_checkpoints())
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    for repo_glob in ("models--Qwen--Qwen3.5-*", "models--mlx-community--Qwen3.5-*"):
        for snap in sorted(hf_hub.glob(f"{repo_glob}/snapshots/*")):
            if (snap / "config.json").is_file() and list(snap.glob("*.safetensors")):
                candidates.append((snap.parent.parent.name, snap))

    vlm_ckpts: list[tuple[str, Path]] = []
    seen_snaps: set[Path] = set()
    for preset, snap in candidates:
        res_snap = snap.resolve()
        if res_snap in seen_snaps:
            continue
        seen_snaps.add(res_snap)
        if "vision_config" not in json.loads((snap / "config.json").read_text(encoding="utf-8")):
            continue
        if any(
            _normalize_vision_key(k) is not None
            for sp in sorted(snap.glob("*.safetensors"))
            for k in _inspect_hdr_keys(sp)
        ):
            vlm_ckpts.append((preset, snap))
    if not vlm_ckpts:
        pytest.skip("No cached multimodal Qwen3.5 checkpoint found locally")

    _preset, snap = vlm_ckpts[0]
    imgs = []
    prompts = []
    for idx, word in enumerate(("ALFA", "BETA", "GAMMA", "DELTA")):
        im = Image.new("RGB", (280 + idx * 32, 180 + (idx % 2) * 32), (255, 255, 255))
        ImageDraw.Draw(im).text((24, 56), f"Code: {word}", fill=(0, 0, 0))
        imgs.append([im])
        prompts.append("Return the code shown in the image in JSON.")

    sch = {
        "type": "object",
        "properties": {"code": {"type": "string"}},
        "required": ["code"],
        "additionalProperties": False,
    }
    LOCK_PATH.touch(exist_ok=True)
    with open(LOCK_PATH, "r+", encoding="utf-8") as lock_fp:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
        with FastQwen3Engine(model_dir=snap, warmup=False) as eng:
            ref = [
                eng.generate(p, images=im, json_schema=sch, max_tokens=24, temperature=0.0, speculative=False)
                for p, im in zip(prompts, imgs)
            ]
            bat = eng.generate_batch(
                prompts,
                images=imgs,
                json_schema=sch,
                max_tokens=24,
                temperature=0.0,
                batch_size=4,
                compact_active=True,
            )
            assert len(bat.items) == 4
            assert int(bat.stats["waves"]) >= 1
            for r_item, b_item in zip(ref, bat.items):
                assert b_item.text == r_item.text
                assert b_item.parsed == r_item.parsed


needs_metal = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU not available")


def _gdn_inputs(rng: np.random.Generator, b_sz: int, t_len: int, *, hk: int = 2, hv: int = 4, dk: int = 64, dv: int = 32):
    q = mx.array(rng.normal(0.0, 0.15, (b_sz, t_len, hk, dk)).astype(np.float32), dtype=mx.bfloat16)
    k = mx.array(rng.normal(0.0, 0.15, (b_sz, t_len, hk, dk)).astype(np.float32), dtype=mx.bfloat16)
    v = mx.array(rng.normal(0.0, 0.25, (b_sz, t_len, hv, dv)).astype(np.float32), dtype=mx.bfloat16)
    g = mx.array(np.clip(0.95 + rng.normal(0.0, 0.03, (b_sz, t_len, hv)), 0.7, 0.998).astype(np.float32))
    beta = mx.array(rng.uniform(0.05, 0.5, (b_sz, t_len, hv)).astype(np.float32), dtype=mx.bfloat16)
    return q, k, v, g, beta


def _bits(a: mx.array) -> np.ndarray:
    return np.asarray(a.view(mx.uint16) if a.dtype == mx.bfloat16 else a)


def _same_bits(a: tuple[mx.array, ...], b: tuple[mx.array, ...]) -> bool:
    return len(a) == len(b) and all(np.array_equal(_bits(x), _bits(y)) for x, y in zip(a, b))


@needs_metal
def test_int8_ef4_metal_kernels_match_reference_and_production_int8_hw() -> None:
    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        rng = np.random.default_rng(2026)
        hv, dv, dk = 4, 32, 64
        st0 = quantize_gdn_state_ef4(mx.array(rng.normal(0.0, 0.35, (3, hv, dv, dk)).astype(np.float32)))

        # 1. Fused kernel vs pure-MLX reference: decode (T=1) and prefill tiles (T=16, 19), from empty and live state.
        for b_sz, t_len in ((1, 1), (3, 1), (3, 16), (2, 19)):
            q, k, v, g, beta = _gdn_inputs(rng, b_sz, t_len)
            for init in (None, tuple(a[:b_sz] for a in st0)):
                y_m, s_m = gdn_delta_update(q, k, v, g, beta, init, state_mode="int8_ef4")
                y_r, s_r = gated_delta_update_fallback(q, k, v, g, beta, init, state_mode="int8_ef4")
                mx.eval(y_m, *s_m, y_r, *s_r)
                assert len(s_m) == 3 and s_m[2].dtype == mx.uint16 and s_m[2].shape == (b_sz, hv, dv, dk // 4)
                label = f"B={b_sz} T={t_len} init={'state' if init else 'none'}"
                y_diff = float(mx.max(mx.abs(y_m.astype(mx.float32) - y_r.astype(mx.float32))).item())
                s_diff = float(mx.max(mx.abs(dequantize_gdn_state(s_m) - dequantize_gdn_state(s_r))).item())
                # Measured max 1.2e-4 (y) / 2.3e-4 (state) on M4 Pro; only the recurrence's sum order differs.
                assert y_diff < 2e-3 and s_diff < 2e-3, (label, y_diff, s_diff)
                assert float(mx.mean((s_m[0] == s_r[0]).astype(mx.float32)).item()) > 0.999, label

        # 2. With a zero residual the EF4 kernel is bit-identical to the production int8_blk32 kernel.
        c8, s8 = quantize_gdn_state_blk32(dequantize_gdn_state(st0))
        for t_len in (1, 16):
            q, k, v, g, beta = _gdn_inputs(rng, 3, t_len)
            y8, st8 = gdn_delta_update(q, k, v, g, beta, (c8, s8), state_mode="int8_blk32")
            ye, ste = gdn_delta_update(q, k, v, g, beta, (c8, s8), state_mode="int8_ef4")
            mx.eval(y8, *st8, ye, *ste)
            assert _same_bits((y8, *st8), (ye, ste[0], ste[1])), f"T={t_len}"

        # 3. A no-op step (g=1, beta=0) re-encodes the state exactly as the Python codec does.
        q, k, v, g, beta = _gdn_inputs(rng, 3, 1)
        _, s_noop = gdn_delta_update(q, k, v, mx.ones_like(g), mx.zeros_like(beta), st0, state_mode="int8_ef4")
        ref = quantize_gdn_state_ef4(dequantize_gdn_state_ef4(*st0))
        mx.eval(*s_noop, *ref)
        assert _same_bits(s_noop, ref)

        # 4. Slot-indexed decode reads the pool rows it is given and matches the in-place kernel bit for bit.
        pool = quantize_gdn_state_ef4(mx.array(rng.normal(0.0, 0.35, (6, hv, dv, dk)).astype(np.float32)))
        sid = mx.array([4, 1, 5], dtype=mx.int32)
        y_s, s_s = gdn_delta_update_slot_indexed(
            q, k, v, g, beta, sid, codes_pool=pool[0], scales_pool=pool[1], ef_pool=pool[2], state_mode="int8_ef4"
        )
        y_i, s_i = gdn_delta_update(q, k, v, g, beta, tuple(mx.take(a, sid, axis=0) for a in pool), state_mode="int8_ef4")
        mx.eval(y_s, *s_s, y_i, *s_i)
        assert _same_bits((y_s, *s_s), (y_i, *s_i))

        # 5. A NaN block keeps the 0x7FC0 scale and an empty residual; other heads stay finite.
        bad = np.zeros((1, hv, dv, dk), dtype=np.float32)
        bad[0, 1, 3, 40] = np.nan
        _, s_bad = gdn_delta_update(
            q[:1], k[:1], v[:1], g[:1], beta[:1], quantize_gdn_state_ef4(mx.array(bad)), state_mode="int8_ef4"
        )
        mx.eval(*s_bad)
        assert _bits(s_bad[1])[0, 1, 3, 1] == 0x7FC0
        assert np.all(np.asarray(s_bad[2])[0, 1, 3, 8:16] == 0)
        assert np.all(np.isfinite(np.asarray(s_bad[1][:, 0].astype(mx.float32))))

        # 6. Segmented (per-row freeze) masks match the reference.
        q, k, v, g, beta = _gdn_inputs(rng, 3, 6)
        mask_np = np.ones((3, 6), dtype=np.uint8)
        mask_np[0, 3:] = 0
        mask_np[2, 5] = 0
        y_ms, s_ms = gdn_delta_update(q, k, v, g, beta, st0, mx.array(mask_np), state_mode="int8_ef4")
        y_rs, s_rs = gated_delta_update_fallback(q, k, v, g, beta, st0, mx.array(mask_np), state_mode="int8_ef4")
        mx.eval(y_ms, *s_ms, y_rs, *s_rs)
        assert float(mx.max(mx.abs(y_ms.astype(mx.float32) - y_rs.astype(mx.float32))).item()) < 2e-3
        assert float(mx.max(mx.abs(dequantize_gdn_state(s_ms) - dequantize_gdn_state(s_rs))).item()) < 2e-3
    finally:
        mx.set_default_device(prev_dev)


@needs_metal
def test_int8_ef4_metal_200_step_drift_below_bf16_and_int8_hw() -> None:
    """Metal kernels: 32-token prefill + 200 decode steps; EF4 drifts from FP32 less than BF16 state, far less than int8."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        trace = make_gdn_trace(seed=2026, hk=4, hv=8, dk=128, dv=64, t_len=232)
        y_ref, s_ref = rollout_gdn(trace, "fp32")
        drift = {m: (rel_err(y, y_ref), rel_err(s, s_ref)) for m in ("bf16", "int8_blk32", "int8_ef4") for y, s in [rollout_gdn(trace, m)]}
        (dy_bf, ds_bf), (dy_i8, ds_i8), (dy_ef, ds_ef) = drift["bf16"], drift["int8_blk32"], drift["int8_ef4"]
        assert dy_ef < 0.15 * dy_i8 and ds_ef < 0.15 * ds_i8, drift
        assert dy_ef < dy_bf and ds_ef < ds_bf, drift
    finally:
        mx.set_default_device(prev_dev)


def _make_synthetic_moe_block_weights(
    cfg: Any,
    *,
    rng: np.random.Generator,
    prefix: str = "model.layers.0.mlp",
    with_bias: bool = False,
) -> dict[str, mx.array]:
    h = cfg.hidden_size
    e = cfg.num_experts
    mi = cfg.moe_intermediate_size
    si = cfg.shared_expert_intermediate_size
    w: dict[str, mx.array] = {
        f"{prefix}.gate.weight": mx.array((rng.normal(0.0, 0.04, size=(e, h))).astype(np.float32), dtype=mx.bfloat16),
        f"{prefix}.shared_expert_gate.weight": mx.array(
            (rng.normal(0.0, 0.06, size=(1, h))).astype(np.float32), dtype=mx.bfloat16
        ),
        f"{prefix}.shared_expert.gate_proj.weight": mx.array(
            (rng.normal(0.0, 0.03, size=(si, h))).astype(np.float32), dtype=mx.bfloat16
        ),
        f"{prefix}.shared_expert.up_proj.weight": mx.array(
            (rng.normal(0.0, 0.03, size=(si, h))).astype(np.float32), dtype=mx.bfloat16
        ),
        f"{prefix}.shared_expert.down_proj.weight": mx.array(
            (rng.normal(0.0, 0.03, size=(h, si))).astype(np.float32), dtype=mx.bfloat16
        ),
        f"{prefix}.experts.gate_up_proj": mx.array(
            (rng.normal(0.0, 0.03, size=(e, 2 * mi, h))).astype(np.float32), dtype=mx.bfloat16
        ),
        f"{prefix}.experts.down_proj": mx.array(
            (rng.normal(0.0, 0.03, size=(e, h, mi))).astype(np.float32), dtype=mx.bfloat16
        ),
    }
    if with_bias:
        w[f"{prefix}.gate.bias"] = mx.array((rng.normal(0.0, 0.05, size=(e,))).astype(np.float32), dtype=mx.bfloat16)
        w[f"{prefix}.shared_expert_gate.bias"] = mx.array(np.array([0.125], dtype=np.float32), dtype=mx.bfloat16)
    return w


@needs_metal
def test_sparse_moe_fp32_router_metal_end_to_end_zero_ulp_parity_hw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero-checkpoint Metal GPU parity test for `fs-2xvd` (`SparseMoeBlock` hoisted FP32 router).

    Verifies on Metal GPU:
      1. `B=1` vs `B=16` vs `B=32` `0.0 ULP` `uint32` bit-equality on BOTH `gate` (aligned + non-multiple-of-64 `H`
         tail) AND `shared_expert_gate` (`E=1`, `<= 4 KiB` constant promotion) with `bias=False` and `bias=True`.
      2. `NaN`/`+Inf`/`-Inf`/`0.0`/`1e4` peer-row isolation inside the SAME `simdgroup_float8x8` tile (`rows 0..7`).
      3. CPU-vs-GPU and FP64 parity (`< 1e-5`) and zero top-k flips on adversarial sub-BF16-ULP tie-heavy weights.
      4. `nn.QuantizedLinear` fallback, `3D [B, T, H]` + `T=0` inputs, and `fp32_router=False` legacy bypass.
    """
    import fast_qwen3.model as q3_model_mod
    from fast_qwen3.model import Qwen3Config, SparseMoeBlock

    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        prefix = "model.layers.0.mlp"

        # 1. Both aligned tie-heavy `(H=128, E=32)` and non-multiple-of-64 tail `(H=131, E=35)`, bias=False/True
        for shape_idx, (h, e, top_k, mi, si) in enumerate(((128, 32, 4, 64, 64), (131, 35, 4, 32, 32))):
            for with_bias in (False, True):
                rng = np.random.default_rng(202610 + shape_idx * 10 + int(with_bias))
                cfg = Qwen3Config(
                    hidden_size=h,
                    intermediate_size=h,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    head_dim=32,
                    vocab_size=64,
                    tie_word_embeddings=True,
                    full_attention_interval=1,
                    layer_types=("full_attention",),
                    linear_num_value_heads=2,
                    linear_num_key_heads=1,
                    linear_key_head_dim=32,
                    linear_value_head_dim=32,
                    linear_conv_kernel_dim=4,
                    num_experts=e,
                    num_experts_per_tok=top_k,
                    moe_intermediate_size=mi,
                    shared_expert_intermediate_size=si,
                )
                w = _make_synthetic_moe_block_weights(cfg, rng=rng, prefix=prefix, with_bias=with_bias)

                # Craft adversarial sub-BF16-ULP tie-heavy router weights on experts `top_k - 1` and `top_k`
                w_gate_np = (rng.normal(0.0, 0.03, size=(e, h))).astype(np.float32)
                w_gate_np[: top_k + 1, : top_k + 2] = 0.0
                for k in range(top_k - 1):
                    w_gate_np[k, k] = 3.0
                base_row = (rng.normal(0.0, 0.04, size=(h,))).astype(np.float32)
                base_row[: top_k + 2] = 0.0
                w_gate_np[top_k - 1] = base_row.copy()
                w_gate_np[top_k] = base_row.copy()
                w_gate_np[top_k - 1, top_k - 1] = 1.0
                w_gate_np[top_k, top_k] = 1.0
                w_gate_np[top_k - 1, top_k + 1] = 1.0 / 1024.0
                w_gate_np[top_k, top_k + 1] = -1.0 / 1024.0
                w[f"{prefix}.gate.weight"] = mx.array(w_gate_np, dtype=mx.bfloat16)
                if with_bias:
                    # Keep tie-heavy pair's biases equal so sub-BF16-ULP tie cliff stays active
                    b_np = (rng.normal(0.0, 0.05, size=(e,))).astype(np.float32)
                    b_np[top_k] = b_np[top_k - 1]
                    w[f"{prefix}.gate.bias"] = mx.array(b_np, dtype=mx.bfloat16)

                moe = SparseMoeBlock(cfg, w, prefix, fp32_router=True)
                assert type(moe.gate) is nn.Linear and type(moe.shared_expert_gate) is nn.Linear
                # Confirm shared_expert_gate weight <= 4 KiB (exercises MLX constant address-space promotion!)
                assert moe.shared_expert_gate.weight.nbytes <= 4096

                x_np = (rng.normal(0.0, 0.3, size=(32, h))).astype(np.float32)
                x_np[:, : top_k - 1] = 1.0
                for r in range(32):
                    x_np[r, top_k - 1] = 1.0
                    x_np[r, top_k] = 1.0
                    x_np[r, top_k + 1] = 1.0 if (r % 2 == 0) else -1.0
                x_32 = mx.array(x_np, dtype=mx.bfloat16)
                mx.eval(moe.gate.weight, moe.shared_expert_gate.weight, x_32)

                # Non-vacuous check: BF16 `nn.Linear` collapses sub-BF16-ULP ties on the tie-heavy pair
                bf16_leg = np.asarray(moe.gate(x_32).astype(mx.float32))
                assert int(np.sum(np.abs(bf16_leg[:, top_k - 1] - bf16_leg[:, top_k]) == 0.0)) >= 16

                # Exact FP64 truth on exact BF16 wire values
                x_f64 = np.asarray(x_32.astype(mx.float32), dtype=np.float64)
                w_f64 = np.asarray(moe.gate.weight.astype(mx.float32), dtype=np.float64)
                sg_f64 = np.asarray(moe.shared_expert_gate.weight.astype(mx.float32), dtype=np.float64)
                ref_gate_f64 = x_f64 @ w_f64.T
                ref_sg_f64 = x_f64 @ sg_f64.T
                if with_bias:
                    ref_gate_f64 = ref_gate_f64 + np.asarray(moe.gate.bias.astype(mx.float32), dtype=np.float64)
                    ref_sg_f64 = ref_sg_f64 + np.asarray(
                        moe.shared_expert_gate.bias.astype(mx.float32), dtype=np.float64
                    )
                ref_top_sets = [set(np.argsort(ref_gate_f64[r])[-top_k:].tolist()) for r in range(32)]

                # CPU fallback reference on exact same tensors
                mx.set_default_device(mx.cpu)
                cpu_gate = np.asarray(moe._project_router_logits(moe.gate, x_32))
                cpu_sg = np.asarray(moe._project_router_logits(moe.shared_expert_gate, x_32))
                mx.set_default_device(mx.gpu)

                # Spy end-to-end through `SparseMoeBlock.__call__` on Metal GPU
                orig_router_fn = q3_model_mod.moe_gate_logits_fp32
                orig_run_experts = moe._run_experts
                captured: dict[str, list[mx.array]] = {"gate": [], "shared_gate": [], "expert_ids": []}

                def spy_router(x_in: mx.array, w_in: mx.array, *, bias: mx.array | None = None) -> mx.array:
                    out = orig_router_fn(x_in, w_in, bias=bias)
                    if int(w_in.shape[0]) == e:
                        captured["gate"].append(out)
                    elif int(w_in.shape[0]) == 1:
                        captured["shared_gate"].append(out)
                    return out

                def spy_run_experts(x_flat: mx.array, indices: mx.array) -> mx.array:
                    captured["expert_ids"].append(indices)
                    return orig_run_experts(x_flat, indices)

                with monkeypatch.context() as mp:
                    mp.setattr(q3_model_mod, "moe_gate_logits_fp32", spy_router)
                    mp.setattr(moe, "_run_experts", spy_run_experts)

                    # B=1 row-by-row GPU reference
                    b1_gate_list, b1_sg_list, b1_ids_list = [], [], []
                    for r in range(32):
                        captured["gate"].clear()
                        captured["shared_gate"].clear()
                        captured["expert_ids"].clear()
                        y_r = moe(x_32[r : r + 1])
                        mx.eval(y_r, captured["gate"][0], captured["shared_gate"][0], captured["expert_ids"][0])
                        assert len(captured["gate"]) == 1 and len(captured["shared_gate"]) == 1
                        b1_gate_list.append(np.asarray(captured["gate"][0][0]))
                        b1_sg_list.append(np.asarray(captured["shared_gate"][0][0]))
                        b1_ids_list.append(np.asarray(captured["expert_ids"][0][0]))
                    b1_gate = np.stack(b1_gate_list, axis=0)
                    b1_sg = np.stack(b1_sg_list, axis=0)
                    b1_ids = np.stack(b1_ids_list, axis=0)

                    # FP64 + CPU-vs-GPU parity (< 1e-5) & zero top-k flips
                    assert float(np.max(np.abs(b1_gate.astype(np.float64) - ref_gate_f64))) < 1e-5
                    assert float(np.max(np.abs(b1_sg.astype(np.float64) - ref_sg_f64))) < 1e-5
                    assert float(np.max(np.abs(b1_gate - cpu_gate))) < 1e-5
                    assert float(np.max(np.abs(b1_sg - cpu_sg))) < 1e-5
                    for r in range(32):
                        assert set(int(v) for v in b1_ids[r]) == ref_top_sets[r]

                    # B=16 and B=32 -> 0.0 ULP uint32 bit-exact vs B=1
                    for batch in (16, 32):
                        captured["gate"].clear()
                        captured["shared_gate"].clear()
                        captured["expert_ids"].clear()
                        y_b = moe(x_32[:batch])
                        mx.eval(y_b, captured["gate"][0], captured["shared_gate"][0], captured["expert_ids"][0])
                        assert y_b.shape == (batch, h) and int(mx.sum(mx.isnan(y_b)).item()) == 0
                        assert np.array_equal(
                            np.asarray(captured["gate"][0]).view(np.uint32), b1_gate[:batch].view(np.uint32)
                        )
                        assert np.array_equal(
                            np.asarray(captured["shared_gate"][0]).view(np.uint32), b1_sg[:batch].view(np.uint32)
                        )
                        assert np.array_equal(np.asarray(captured["expert_ids"][0]), b1_ids[:batch])

                    # 3D `[B, T, H]` input (`(4, 8, H)`) + empty `T=0` (`(1, 0, H)`) on Metal GPU
                    captured["gate"].clear()
                    captured["shared_gate"].clear()
                    captured["expert_ids"].clear()
                    y_3d = moe(x_32.reshape(4, 8, h))
                    mx.eval(y_3d, captured["gate"][0], captured["shared_gate"][0], captured["expert_ids"][0])
                    assert y_3d.shape == (4, 8, h) and int(mx.sum(mx.isnan(y_3d)).item()) == 0
                    assert np.array_equal(np.asarray(captured["gate"][0]).view(np.uint32), b1_gate.view(np.uint32))
                    assert np.array_equal(np.asarray(captured["shared_gate"][0]).view(np.uint32), b1_sg.view(np.uint32))
                    assert np.array_equal(np.asarray(captured["expert_ids"][0]), b1_ids)

                    y_t0 = moe(mx.zeros((1, 0, h), dtype=mx.bfloat16))
                    mx.eval(y_t0)
                    assert y_t0.shape == (1, 0, h) and y_t0.dtype == mx.bfloat16

                    # Adversarial peer rows inside the SAME 8-row `simdgroup_float8x8` tile (rows 0..7)
                    # AND second tile (rows 16..23) must NEVER perturb clean rows (incl. rows 0, 6, 7)!
                    x_adv_np = np.asarray(x_32.astype(mx.float32)).copy()
                    poison_rows = {1: np.nan, 2: np.inf, 3: -np.inf, 4: 0.0, 5: 1e4, 17: np.nan, 18: np.inf, 19: 0.0}
                    for pr, val in poison_rows.items():
                        x_adv_np[pr, :] = val
                    x_adv = mx.array(x_adv_np, dtype=mx.bfloat16)
                    captured["gate"].clear()
                    captured["shared_gate"].clear()
                    captured["expert_ids"].clear()
                    y_adv = moe(x_adv)
                    mx.eval(y_adv, captured["gate"][0], captured["shared_gate"][0], captured["expert_ids"][0])
                    clean_rows = [r for r in range(32) if r not in poison_rows]
                    assert np.array_equal(
                        np.asarray(captured["gate"][0])[clean_rows].view(np.uint32),
                        b1_gate[clean_rows].view(np.uint32),
                    )
                    assert np.array_equal(
                        np.asarray(captured["shared_gate"][0])[clean_rows].view(np.uint32),
                        b1_sg[clean_rows].view(np.uint32),
                    )
                    assert np.array_equal(np.asarray(captured["expert_ids"][0])[clean_rows], b1_ids[clean_rows])

        # 2. `nn.QuantizedLinear` fallback + `fp32_router=False` legacy bypass on Metal GPU
        rng_q = np.random.default_rng(202699)
        cfg_q = Qwen3Config(
            hidden_size=128,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=32,
            vocab_size=64,
            tie_word_embeddings=True,
            full_attention_interval=1,
            layer_types=("full_attention",),
            linear_num_value_heads=2,
            linear_num_key_heads=1,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_conv_kernel_dim=4,
            num_experts=16,
            num_experts_per_tok=2,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
        )
        w_q = _make_synthetic_moe_block_weights(cfg_q, rng=rng_q, prefix=prefix, with_bias=True)
        x_q = mx.array((rng_q.normal(0.0, 0.35, size=(16, 128))).astype(np.float32), dtype=mx.bfloat16)

        for use_bias in (False, True):
            w_cur = dict(w_q)
            if not use_bias:
                w_cur.pop(f"{prefix}.gate.bias")
                w_cur.pop(f"{prefix}.shared_expert_gate.bias")
            gq_w, gq_s, gq_b = mx.quantize(w_cur[f"{prefix}.gate.weight"], group_size=64, bits=4)
            sgq_w, sgq_s, sgq_b = mx.quantize(w_cur[f"{prefix}.shared_expert_gate.weight"], group_size=64, bits=4)
            w_cur[f"{prefix}.gate.weight"] = gq_w
            w_cur[f"{prefix}.gate.scales"] = gq_s
            w_cur[f"{prefix}.gate.biases"] = gq_b
            w_cur[f"{prefix}.shared_expert_gate.weight"] = sgq_w
            w_cur[f"{prefix}.shared_expert_gate.scales"] = sgq_s
            w_cur[f"{prefix}.shared_expert_gate.biases"] = sgq_b

            moe_q = SparseMoeBlock(cfg_q, w_cur, prefix, fp32_router=True)
            assert type(moe_q.gate) is nn.QuantizedLinear and type(moe_q.shared_expert_gate) is nn.QuantizedLinear
            y_q = moe_q(x_q)
            rl_b1 = np.stack(
                [np.asarray(moe_q._project_router_logits(moe_q.gate, x_q[i : i + 1])[0]) for i in range(16)],
                axis=0,
            )
            rl_b16 = np.asarray(moe_q._project_router_logits(moe_q.gate, x_q))
            sg_b1 = np.stack(
                [
                    np.asarray(moe_q._project_router_logits(moe_q.shared_expert_gate, x_q[i : i + 1])[0])
                    for i in range(16)
                ],
                axis=0,
            )
            sg_b16 = np.asarray(moe_q._project_router_logits(moe_q.shared_expert_gate, x_q))
            mx.eval(y_q)
            assert y_q.shape == (16, 128) and int(mx.sum(mx.isnan(y_q)).item()) == 0
            assert np.array_equal(rl_b16.view(np.uint32), rl_b1.view(np.uint32))
            assert np.array_equal(sg_b16.view(np.uint32), sg_b1.view(np.uint32))

        # Legacy `fp32_router=False` bypasses `moe_gate_logits_fp32` completely on Metal GPU
        legacy_calls = 0
        orig_router_fn = q3_model_mod.moe_gate_logits_fp32

        def count_router(*args: Any, **kwargs: Any) -> mx.array:
            nonlocal legacy_calls
            legacy_calls += 1
            return orig_router_fn(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(q3_model_mod, "moe_gate_logits_fp32", count_router)
            moe_leg = SparseMoeBlock(cfg_q, w_q, prefix, fp32_router=False)
            y_leg = moe_leg(x_q)
            rl_leg = moe_leg._project_router_logits(moe_leg.gate, x_q)
            rl_std = moe_leg.gate(x_q).astype(mx.float32)
            sg_leg = moe_leg._project_router_logits(moe_leg.shared_expert_gate, x_q)
            sg_std = moe_leg.shared_expert_gate(x_q).astype(mx.float32)
            mx.eval(y_leg, rl_leg, rl_std, sg_leg, sg_std)
            assert legacy_calls == 0
            assert np.array_equal(np.asarray(rl_leg).view(np.uint32), np.asarray(rl_std).view(np.uint32))
            assert np.array_equal(np.asarray(sg_leg).view(np.uint32), np.asarray(sg_std).view(np.uint32))
            assert int(mx.sum(mx.isnan(y_leg)).item()) == 0
    finally:
        mx.clear_cache()
        mx.set_default_device(prev_dev)



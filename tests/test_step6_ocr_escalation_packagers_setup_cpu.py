"""Pure-CPU tests for Step 6 wiring (`fs-xtav` & `fs-3mre`).

Strictly forces `mx.set_default_device(mx.cpu)` so zero Metal GPU work runs.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
from PIL import Image
import pytest

mx.set_default_device(mx.cpu)


def test_fast_ocr_hard_page_qwen4_escalation_and_sequential_handoff(tmp_path: Path) -> None:
    """Verify fs-xtav: AutoOCRPipeline releases Ovis BEFORE loading Qwen4 and recovers flagged pages."""
    from fast_ocr.pipeline import FastOCR, OCRResult

    events: list[str] = []

    class _FakeOvis:
        def ocr_images(self, sources: Any, **_kw: Any) -> list[OCRResult]:
            events.append("ovis_run")
            return [
                OCRResult(
                    text="Clean page 0 text",
                    raw_text="Clean page 0 text",
                    backend_used="ovis",
                    output_format="markdown",
                    table_mode="html",
                    page_index=0,
                    metadata={"logprob_confidence": {"low_conf_frac": 0.01, "mean_margin": 12.0, "min_window_margin": 8.0}},
                ),
                OCRResult(
                    text="garbled scan ???",
                    raw_text="garbled scan ???",
                    backend_used="ovis",
                    output_format="markdown",
                    table_mode="html",
                    page_index=1,
                    metadata={"logprob_confidence": {"low_conf_frac": 0.25, "mean_margin": 3.0, "min_window_margin": 0.5}},
                ),
            ]

        def close(self) -> None:
            events.append("ovis_closed")

    class _FakeQwen4:
        model_name = "Qwen4-35B-A3B-fake"
        last_mtp_stats = {"accepted": 3}

        def __init__(self, model_dir: Any, *, load_vision: bool = False, **_kw: Any) -> None:
            assert load_vision is True
            events.append("qwen4_loaded")

        def __enter__(self) -> _FakeQwen4:
            return self

        def __exit__(self, *_a: Any) -> None:
            events.append("qwen4_closed")

        def ocr_image(self, _img: Any, **_kw: Any) -> Any:
            events.append("qwen4_ocr")
            return SimpleNamespace(text="Recovered Qwen4 text", prompt_tokens=120, completion_tokens=40, finish_reason="stop")

    imgs = [Image.new("RGB", (64, 64), (255, 255, 255)) for _ in range(2)]
    ocr = FastOCR(
        backend="ovis",
        ovis_engine=_FakeOvis(),
        escalate_qwen4=True,
        qwen4_engine_factory=_FakeQwen4,
    )
    outs = ocr.ocr_images(imgs)
    assert len(outs) == 2
    assert outs[0].text == "Clean page 0 text"
    assert outs[1].text == "Recovered Qwen4 text"
    assert outs[1].backend_used.startswith("qwen4_vlm:")
    assert ocr.last_qwen4_escalation_summary is not None
    assert ocr.last_qwen4_escalation_summary["escalated_indices"] == [1]
    # Critical 24 GB M5 invariant: Ovis MUST close BEFORE Qwen4 loads!
    assert events.index("ovis_closed") < events.index("qwen4_loaded")


def test_qwen3_hutchinson_kkt_packager_and_qwen4_fp16_scales(tmp_path: Path) -> None:
    """Verify fs-3mre: fast-qwen3 packager consumes fast-hutchinson-kkt JSON with FP16 scales & d=0.20, and Qwen4 packager exposes FP16 scales + d=0.20."""
    from fast_qwen3.packager import (
        DEFAULT_GPTQ_DAMP_RATIO as Q3_DAMP,
        FP16_SCALE_MAX_ABS as Q3_MAX,
        pack_qwen3_hutchinson_kkt_checkpoint,
    )
    from fast_qwen4.packager import (
        DEFAULT_GPTQ_DAMP_RATIO as Q4_DAMP,
        FP16_SCALE_MAX_ABS as Q4_MAX,
        _slice_or_quantize_experts,
    )

    assert Q3_DAMP == 0.20 and Q4_DAMP == 0.20
    assert Q3_MAX == 32768.0 and Q4_MAX == 32768.0

    # Build tiny synthetic 2-layer Qwen3 checkpoint
    src_dir = tmp_path / "q3_src"
    src_dir.mkdir()
    rng = np.random.default_rng(11)
    tensors = {}
    for li in (0, 1):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            tensors[f"model.layers.{li}.mlp.{proj}.weight"] = mx.array(
                (rng.standard_normal((64, 64)) * 0.05).astype(np.float32)
            ).astype(mx.bfloat16)
        tensors[f"model.layers.{li}.input_layernorm.weight"] = mx.ones((64,), dtype=mx.bfloat16)
    mx.save_safetensors(str(src_dir / "model.safetensors"), tensors)
    (src_dir / "config.json").write_text(json.dumps({"num_hidden_layers": 2, "hidden_size": 64}), encoding="utf-8")

    # Write a fast-hutchinson-kkt receipt allocating layer 0 -> 4b, layer 1 -> 3b
    kkt_json = tmp_path / "kkt.json"
    kkt_json.write_text(
        json.dumps({"kkt_allocation": {"layers_4b": [0], "k_layers_4b": 1}, "calibration": {"lambda_mlp": [10.0, 1.0]}}),
        encoding="utf-8",
    )
    out_dir = tmp_path / "q3_packed"
    rep = pack_qwen3_hutchinson_kkt_checkpoint(src_dir, out_dir, kkt_json=kkt_json, device="cpu")
    assert rep.layers_4b == (0,) and rep.layers_3b == (1,)
    assert rep.scale_dtype == "bfloat16"
    assert rep.tensors_requantized == 6
    out_loaded = mx.load(str(out_dir / "model.safetensors"))
    assert out_loaded["model.layers.0.mlp.gate_proj.scales"].dtype == mx.bfloat16
    assert out_loaded["model.layers.1.mlp.down_proj.scales"].dtype == mx.bfloat16
    cfg_out = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg_out["quantization"]["model.layers.0.mlp.gate_proj"]["bits"] == 4
    assert cfg_out["quantization"]["model.layers.1.mlp.down_proj"]["bits"] == 3

    # Explicit opt-in float16 scales also emit float16 when safe
    out_dir_f16 = tmp_path / "q3_packed_f16"
    rep_f16 = pack_qwen3_hutchinson_kkt_checkpoint(
        src_dir, out_dir_f16, kkt_json=kkt_json, scale_dtype="float16", device="cpu"
    )
    assert rep_f16.scale_dtype == "float16"
    out_loaded_f16 = mx.load(str(out_dir_f16 / "model.safetensors"))
    assert out_loaded_f16["model.layers.0.mlp.gate_proj.scales"].dtype == mx.float16

    # Verify Qwen4 _slice_or_quantize_experts defaults to BF16 for bits<=4, emits FP16 on opt-in when safe, and falls back to BF16 on >32768 overflow
    proj_safe = {"weight": mx.array((rng.standard_normal((4, 64, 64)) * 0.05).astype(np.float32)).astype(mx.bfloat16)}
    (_, s_def, _), exact = _slice_or_quantize_experts(proj_safe, np.array([0, 1]), target_bits=3)
    assert not exact and s_def.dtype == mx.bfloat16
    (_, s_fp16, _), exact_f16 = _slice_or_quantize_experts(
        proj_safe, np.array([0, 1]), target_bits=3, scale_dtype="float16"
    )
    assert not exact_f16 and s_fp16.dtype == mx.float16

    w_huge = np.ones((2, 64, 64), dtype=np.float32) * 50000.0
    proj_huge = {"weight": mx.array(w_huge).astype(mx.bfloat16)}
    (_, s_bf16, _), _ = _slice_or_quantize_experts(proj_huge, np.array([0]), target_bits=3, scale_dtype="float16")
    assert s_bf16.dtype == mx.bfloat16


def test_setup_all_registers_qwen4_and_ovisocr3_x4v_and_clis_expose_step6_flags(tmp_path: Path) -> None:
    """Verify setup_all.py registers qwen4 & ovisocr3-x4v, and CLIs expose ocr, convert-x4v, pack-kkt, self-consistency."""
    setup_path = Path(__file__).resolve().parents[1] / "scripts" / "setup_all.py"
    spec = importlib.util.spec_from_file_location("test_setup_all_step6", setup_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["test_setup_all_step6"] = mod
    spec.loader.exec_module(mod)

    assert "qwen4" in mod.PACKAGE_ORDER
    assert mod.parse_packages_arg("fast-qwen4") == ("qwen4",)
    _, q4_plans = mod.build_setup_plan(
        packages=("qwen4",),
        artifacts_root=tmp_path,
        skip_native=True,
        hf_checker=lambda _r: False,
    )
    assert len(q4_plans) == 1 and q4_plans[0].package == "qwen4" and q4_plans[0].has_pending is True

    _, x4v_plans = mod.build_setup_plan(
        packages=("ocr",),
        artifacts_root=tmp_path,
        skip_native=True,
        ocr_model="ovisocr3-x4v",
        hf_checker=lambda _r: False,
        ovis3_checker=lambda: (None, False, False),
    )
    assert any(a.kind == "ovis3_x4v_stage" for a in x4v_plans[0].actions)

    # CLI flag verification
    from fast_gemma4.cli import build_parser as g4_p
    from fast_ocr.cli import build_parser as ocr_p
    from fast_qwen3.cli import build_parser as q3_p
    from fast_qwen4.cli import build_parser as q4_p

    o_run = ocr_p().parse_args(["run", "doc.png", "--escalate-qwen4", "--qwen4-low-conf-threshold", "0.10"])
    assert o_run.escalate_qwen4 is True and o_run.qwen4_low_conf_threshold == 0.10
    o_x4v = ocr_p().parse_args(["convert-x4v", "--force"])
    assert o_x4v.force is True

    q4_ocr = q4_p().parse_args(["ocr", "page.png", "--json"])
    assert q4_ocr.images == ["page.png"] and q4_ocr.json is True
    q4_gen = q4_p().parse_args(["generate", "2+2?", "--self-consistency-samples", "4", "--self-consistency-adaptive"])
    assert q4_gen.self_consistency_samples == 4 and q4_gen.self_consistency_adaptive is True

    q3_gen = q3_p().parse_args(["generate", "2+2?", "--self-consistency-samples", "4"])
    assert q3_gen.self_consistency_samples == 4
    q3_kkt = q3_p().parse_args(["pack-kkt", "--kkt-json", "kkt.json", "--output", "out"])
    assert q3_kkt.gptq_damp_ratio == 0.20

    g4_gen = g4_p().parse_args(["generate", "2+2?", "--self-consistency-samples", "4"])
    assert g4_gen.self_consistency_samples == 4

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


@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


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
    assert q3_kkt.scale_dtype == "bfloat16"

    g4_gen = g4_p().parse_args(["generate", "2+2?", "--self-consistency-samples", "4"])
    assert g4_gen.self_consistency_samples == 4


def test_bug7_qwen4_escalation_default_threshold_parity_and_grammar_confidence_collection_cpu() -> None:
    """Verify BUG-7: unified 2.5 min_window_margin default across pipeline/CLI/vision + collect_logprob_confidence=True."""
    from fast_ocr.cli import _build_ocr_from_args, build_parser as ocr_p
    from fast_ocr.pipeline import (
        DEFAULT_CONFIDENCE_ESCALATE_MIN_WINDOW_MARGIN,
        AutoOCRPipeline,
        FastOCR,
    )
    from fast_ocr.types import OCRResult
    from fast_qwen4.vision import DEFAULT_OCR_MIN_WINDOW_MARGIN_THRESHOLD

    assert DEFAULT_OCR_MIN_WINDOW_MARGIN_THRESHOLD == pytest.approx(2.5)
    assert DEFAULT_CONFIDENCE_ESCALATE_MIN_WINDOW_MARGIN == pytest.approx(2.5)
    assert AutoOCRPipeline().qwen4_min_window_margin_threshold == pytest.approx(2.5)

    parsed_run = ocr_p().parse_args(["run", "doc.png", "--escalate-qwen4"])
    assert parsed_run.qwen4_min_window_margin == pytest.approx(2.5)
    built = _build_ocr_from_args(parsed_run)
    assert built.qwen4_min_window_margin_threshold == pytest.approx(2.5)

    # Grammar batch path MUST pass collect_logprob_confidence=True when escalate_qwen4=True (even with confidence_escalate_dpi=None!)
    seen_batch_kw: list[dict[str, Any]] = []
    seen_qwen4: list[int] = []

    class _FakeOvisGrammar:
        def ocr_images(self, sources: Any, **kw: Any) -> list[OCRResult]:
            seen_batch_kw.append(dict(kw))
            return [
                OCRResult(
                    text="localized blurry output",
                    raw_text="localized blurry output",
                    backend_used="ovis",
                    output_format="markdown",
                    table_mode="hybrid",
                    page_index=0,
                    # min_window_margin=2.25 lies in (2.0, 2.5) -> proves unified 2.5 default triggers escalation!
                    metadata={
                        "logprob_confidence": {
                            "n_tokens": 200,
                            "low_conf_frac": 0.02,
                            "mean_margin": 9.5,
                            "min_window_margin": 2.25,
                        }
                    },
                )
            ]

        def close(self) -> None:
            pass

    class _FakeQ4:
        model_name = "Qwen4-35B-A3B-fake"
        last_mtp_stats = None

        def __init__(self, _model_dir: Any, *, load_vision: bool = False, **_kw: Any) -> None:
            assert load_vision is True

        def __enter__(self) -> _FakeQ4:
            return self

        def __exit__(self, *_a: Any) -> None:
            pass

        def ocr_image(self, _img: Any, **_kw: Any) -> Any:
            seen_qwen4.append(1)
            return SimpleNamespace(text="Recovered 2.5 threshold", prompt_tokens=80, completion_tokens=12, finish_reason="stop")

    ocr = FastOCR(
        backend="ovis",
        strict_markdown_grammar=True,
        confidence_escalate_dpi=None,
        escalate_qwen4=True,
        ovis_engine=_FakeOvisGrammar(),
        qwen4_engine_factory=_FakeQ4,
    )
    outs = ocr.ocr_images([Image.new("RGB", (64, 64), "white")])
    assert seen_batch_kw and seen_batch_kw[0].get("collect_logprob_confidence") is True
    assert seen_qwen4 == [1]
    assert outs[0].text == "Recovered 2.5 threshold"
    assert outs[0].backend_used.startswith("qwen4_vlm:")


def test_bug7_qwen4_escalation_pdf_auto_adaptive_triage_and_ocr_image_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify BUG-7: _maybe_escalate_qwen4_pages fires on ocr_pdf(auto+adaptive), ocr_pdf(triage_dpi=72), and ocr_image(ovis & auto)."""
    from fast_ocr.pipeline import FastOCR
    from fast_ocr.types import OCRResult, PageAnalysis

    def _make_vision_res(page_idx: int, *, needs_vlm: bool, text: str) -> OCRResult:
        return OCRResult(
            text=text,
            raw_text=text,
            backend_used="apple-vision:accurate:b3",
            output_format="markdown",
            table_mode="hybrid",
            page_index=page_idx,
            analysis=PageAnalysis(
                width=180,
                height=180,
                line_count=10,
                char_count=200,
                digit_ratio=0.1,
                currency_hits=0,
                mean_confidence=0.95,
                low_conf_line_ratio=0.0,
                median_line_height=0.04,
                inferred_rotation_cw=0,
                ink_crop_box_px=None,
                ink_area_ratio=0.4,
                estimated_columns=1,
                table_score=0.8 if needs_vlm else 0.0,
                needs_vlm=needs_vlm,
                escalation_reasons=("dense_table",) if needs_vlm else (),
            ),
        )

    def _make_bad_ovis_res(page_idx: int) -> OCRResult:
        return OCRResult(
            text="garbled ovis",
            raw_text="garbled ovis",
            backend_used="ovis",
            output_format="markdown",
            table_mode="hybrid",
            page_index=page_idx,
            metadata={
                "logprob_confidence": {
                    "n_tokens": 120,
                    "low_conf_frac": 0.22,
                    "mean_margin": 4.1,
                    "min_window_margin": 1.1,
                }
            },
        )

    # 1. ocr_pdf(backend="auto", adaptive_resolution=True) — default PDF path
    events_auto: list[str] = []
    q4_seen_sizes_auto: list[tuple[int, int]] = []

    class _FakeVisionAuto:
        def recognize_image(self, _src: Any, *, page_index: int = 0, **_kw: Any) -> OCRResult:
            return _make_vision_res(page_index, needs_vlm=(page_index == 1), text=f"vision_p{page_index}")

    class _FakeOvisAuto:
        def ocr_images(self, sources: Any, **kw: Any) -> list[OCRResult]:
            assert kw.get("collect_logprob_confidence") is True
            events_auto.append("ovis_run")
            return [_make_bad_ovis_res(int(i)) for i in kw["page_indices"]]

        def close(self) -> None:
            events_auto.append("ovis_closed")

    class _FakeQ4Auto:
        model_name = "Qwen4-35B-A3B-fake"
        last_mtp_stats = None

        def __init__(self, _model_dir: Any, *, load_vision: bool = False, **_kw: Any) -> None:
            assert load_vision is True
            events_auto.append("qwen4_loaded")

        def __enter__(self) -> _FakeQ4Auto:
            return self

        def __exit__(self, *_a: Any) -> None:
            events_auto.append("qwen4_closed")

        def ocr_image(self, img: Image.Image, **_kw: Any) -> Any:
            q4_seen_sizes_auto.append(img.size)
            events_auto.append("qwen4_ocr")
            return SimpleNamespace(text="Qwen4 auto PDF fixed", prompt_tokens=90, completion_tokens=15, finish_reason="stop")

    pipe_auto = FastOCR(
        backend="auto",
        adaptive_resolution=True,
        deskew="off",
        normalize_faded_scans=False,
        strip_headers_footers=False,
        escalate_qwen4=True,
        vision_ocr=_FakeVisionAuto(),
        ovis_engine=_FakeOvisAuto(),
        qwen4_engine_factory=_FakeQ4Auto,
    )
    monkeypatch.setattr(pipe_auto, "_run_vision_batch", lambda srcs, idxs, **_kw: [
        _make_vision_res(int(i), needs_vlm=(int(i) == 1), text=f"vision_p{int(i)}") for i in idxs
    ])
    monkeypatch.setattr(
        pipe_auto,
        "_render_pdf_subset",
        lambda _pdf, *, dpi, page_indices=None, **_kw: (
            [Image.new("RGB", (int(dpi), int(dpi)), "white") for _ in (page_indices or [0, 1])],
            list(page_indices or [0, 1]),
            1.0,
        ),
    )

    outs_auto = pipe_auto._run_raster_pdf_pages(
        tmp_path / "doc.pdf",
        dpi=180,
        triage_dpi=None,
        page_indices=[0, 1],
        output_format="markdown",
        table_mode="hybrid",
        batch_size=4,
    )
    assert len(outs_auto) == 2
    assert outs_auto[0].text == "vision_p0" and outs_auto[0].backend_used.startswith("apple-vision")
    assert outs_auto[1].text == "Qwen4 auto PDF fixed" and outs_auto[1].backend_used.startswith("qwen4_vlm:")
    assert q4_seen_sizes_auto == [(180, 180)]
    assert events_auto.index("ovis_closed") < events_auto.index("qwen4_loaded")

    # 2. ocr_pdf(backend="auto", triage_dpi=72) — fast-ocr parquet two-stage triage path
    events_tri: list[str] = []
    q4_seen_sizes_tri: list[tuple[int, int]] = []

    class _FakeOvisTri:
        def ocr_images(self, sources: Any, **kw: Any) -> list[OCRResult]:
            assert kw.get("collect_logprob_confidence") is True
            events_tri.append("ovis_run")
            return [_make_bad_ovis_res(int(i)) for i in kw["page_indices"]]

        def close(self) -> None:
            events_tri.append("ovis_closed")

    class _FakeQ4Tri:
        model_name = "Qwen4-35B-A3B-fake"
        last_mtp_stats = None

        def __init__(self, _model_dir: Any, *, load_vision: bool = False, **_kw: Any) -> None:
            assert load_vision is True
            events_tri.append("qwen4_loaded")

        def __enter__(self) -> _FakeQ4Tri:
            return self

        def __exit__(self, *_a: Any) -> None:
            events_tri.append("qwen4_closed")

        def ocr_image(self, img: Image.Image, **_kw: Any) -> Any:
            q4_seen_sizes_tri.append(img.size)
            events_tri.append("qwen4_ocr")
            return SimpleNamespace(text="Qwen4 triage PDF fixed", prompt_tokens=90, completion_tokens=15, finish_reason="stop")

    pipe_tri = FastOCR(
        backend="auto",
        adaptive_resolution=True,
        deskew="off",
        normalize_faded_scans=False,
        strip_headers_footers=False,
        escalate_qwen4=True,
        vision_ocr=_FakeVisionAuto(),
        ovis_engine=_FakeOvisTri(),
        qwen4_engine_factory=_FakeQ4Tri,
    )
    monkeypatch.setattr(pipe_tri, "_run_vision_batch", lambda srcs, idxs, **_kw: [
        _make_vision_res(int(i), needs_vlm=(int(i) == 1), text=f"vision_p{int(i)}") for i in idxs
    ])
    monkeypatch.setattr(
        pipe_tri,
        "_render_pdf_subset",
        lambda _pdf, *, dpi, page_indices=None, **_kw: (
            [Image.new("RGB", (int(dpi), int(dpi)), "white") for _ in (page_indices or [0, 1])],
            list(page_indices or [0, 1]),
            1.0,
        ),
    )

    outs_tri = pipe_tri._run_raster_pdf_pages(
        tmp_path / "doc.pdf",
        dpi=180,
        triage_dpi=72,
        page_indices=[0, 1],
        output_format="markdown",
        table_mode="hybrid",
        batch_size=4,
    )
    assert len(outs_tri) == 2
    assert outs_tri[0].text == "vision_p0" and outs_tri[0].backend_used.startswith("apple-vision")
    assert outs_tri[1].text == "Qwen4 triage PDF fixed" and outs_tri[1].backend_used.startswith("qwen4_vlm:")
    # MUST feed the high-DPI (180) raster image, NOT the 72 DPI triage image!
    assert q4_seen_sizes_tri == [(180, 180)]
    assert events_tri.index("ovis_closed") < events_tri.index("qwen4_loaded")

    # 3. ocr_image() on BOTH backend="ovis" and backend="auto"
    for backend_name in ("ovis", "auto"):
        ev_img: list[str] = []
        seen_img_kw: list[dict[str, Any]] = []

        class _FakeOvisSingle:
            def ocr_image(self, _src: Any, **kw: Any) -> OCRResult:
                seen_img_kw.append(dict(kw))
                ev_img.append("ovis_single")
                return _make_bad_ovis_res(0)

            def close(self) -> None:
                ev_img.append("ovis_closed")

        class _FakeQ4Single:
            model_name = "Qwen4-35B-A3B-fake"
            last_mtp_stats = None

            def __init__(self, _model_dir: Any, *, load_vision: bool = False, **_kw: Any) -> None:
                assert load_vision is True
                ev_img.append("qwen4_loaded")

            def __enter__(self) -> _FakeQ4Single:
                return self

            def __exit__(self, *_a: Any) -> None:
                ev_img.append("qwen4_closed")

            def ocr_image(self, _img: Any, **_kw: Any) -> Any:
                ev_img.append("qwen4_ocr")
                return SimpleNamespace(text=f"Qwen4 single {backend_name}", prompt_tokens=64, completion_tokens=10, finish_reason="stop")

        pipe_img = FastOCR(
            backend=backend_name,  # type: ignore[arg-type]
            deskew="off",
            normalize_faded_scans=False,
            escalate_qwen4=True,
            vision_ocr=SimpleNamespace(recognize_image=lambda _s, **_kw: _make_vision_res(0, needs_vlm=True, text="vis")),
            ovis_engine=_FakeOvisSingle(),
            qwen4_engine_factory=_FakeQ4Single,
        )
        res_img = pipe_img.ocr_image(Image.new("RGB", (64, 64), "white"))
        assert seen_img_kw and seen_img_kw[0].get("collect_logprob_confidence") is True
        assert res_img.text == f"Qwen4 single {backend_name}"
        assert res_img.backend_used.startswith("qwen4_vlm:")
        assert ev_img.index("ovis_closed") < ev_img.index("qwen4_loaded")


def test_bug7_finish_reason_rotation_cw_and_markdown_validation_refresh_cpu() -> None:
    """Verify BUG-7 in fast_qwen4.vision: finish_reason length/loop trigger, rotation_applied_cw=90 orientation, and refreshed markdown_validation."""
    from fast_ocr.markdown_struct import validate_markdown
    from fast_ocr.types import OCRResult
    from fast_qwen4.vision import escalate_flagged_ocr_pages, should_escalate_ocr_result

    # 1. finish_reason in ("length", "loop") MUST trigger escalation even without confidence metadata!
    stale_invalid = validate_markdown("```python\ntruncated unclosed fence", allow_html_tables=True)
    assert stale_invalid.valid is False
    r_len = OCRResult(
        text="```python\ntruncated unclosed fence",
        raw_text="```python\ntruncated unclosed fence",
        backend_used="ovis",
        output_format="markdown",
        table_mode="hybrid",
        rotation_applied_cw=90,
        finish_reason="length",
        markdown_validation=stale_invalid,
        metadata={},
    )
    flag_len, reason_len = should_escalate_ocr_result(r_len)
    assert flag_len is True and reason_len == "finish_reason=length"

    r_loop = OCRResult(
        text="repeat repeat repeat",
        raw_text="repeat repeat repeat",
        backend_used="ovis",
        output_format="markdown",
        table_mode="hybrid",
        finish_reason="loop",
        metadata={"logprob_confidence": {"n_tokens": 500, "low_conf_frac": 0.0, "mean_margin": 12.0, "min_window_margin": 9.0}},
    )
    flag_loop, reason_loop = should_escalate_ocr_result(r_loop)
    assert flag_loop is True and reason_loop == "finish_reason=loop"

    # 2. Asymmetric 100x40 image with red marker at top-left (0, 0) -> after 90° CW rotation, size MUST be (40, 100) with red at top-right (39, 0)!
    img_raw = Image.new("RGB", (100, 40), (255, 255, 255))
    img_raw.putpixel((0, 0), (255, 0, 0))
    received_imgs: list[Image.Image] = []

    class _FakeQ4Inspect:
        model_name = "Qwen4-35B-A3B-fake"
        last_mtp_stats = None

        def __init__(self, _model_dir: Any, *, load_vision: bool = False, **_kw: Any) -> None:
            assert load_vision is True

        def __enter__(self) -> _FakeQ4Inspect:
            return self

        def __exit__(self, *_a: Any) -> None:
            pass

        def ocr_image(self, pil_img: Image.Image, **_kw: Any) -> Any:
            received_imgs.append(pil_img.copy())
            return SimpleNamespace(
                text="# Recovered Page\n\nClean **Markdown** output.\n",
                prompt_tokens=100,
                completion_tokens=20,
                finish_reason="stop",
            )

    merged, summary = escalate_flagged_ocr_pages(
        [r_len],
        [img_raw],
        engine_factory=_FakeQ4Inspect,
    )
    assert summary["escalated_indices"] == [0]
    assert len(received_imgs) == 1
    assert received_imgs[0].size == (40, 100)
    assert received_imgs[0].getpixel((39, 0)) == (255, 0, 0)
    assert merged[0].finish_reason == "stop"
    assert merged[0].metadata["qwen4_vlm_escalation"]["rotation_applied_cw"] == 90
    # Stale valid=False MUST be recomputed to valid=True on recovered clean Markdown!
    assert merged[0].markdown_validation is not None
    assert merged[0].markdown_validation.valid is True
    assert merged[0].markdown_validation.errors == ()

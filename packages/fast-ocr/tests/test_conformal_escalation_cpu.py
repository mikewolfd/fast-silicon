"""Pure-CPU unit tests for `fs-m03c` Split-Conformal Risk Control (`Split-CRC`) OvisOCR3 escalation."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any, Sequence

from PIL import Image
import pytest

from fast_ocr.cli import _build_ocr_from_args, build_parser, main as cli_main
from fast_ocr.conformal_escalation import (
    CONFORMAL_CALIBRATION_SCHEMA_VERSION,
    CONFORMAL_SCORE_NAME,
    DEFAULT_CONFORMAL_CALIBRATION_SOURCE,
    DEFAULT_CONFORMAL_LOSS_NAME,
    DEFAULT_CONFORMAL_MODEL,
    DEFAULT_CONFORMAL_WINDOW_SIZE,
    DEFAULT_OVISOCR3_X4V_CALIBRATION,
    ConformalCalibrationDataset,
    build_conformal_threshold_table,
    calibrate_conformal_escalation,
    validate_target_unescalated_risk,
)
from fast_ocr.pipeline import (
    DEFAULT_CONFIDENCE_ESCALATE_MIN_WINDOW_MARGIN,
    AutoOCRPipeline,
    FastOCR,
)
from fast_ocr.types import OCRResult, OCRTimings
from fast_shared.croq import calibrate_split_crc


def _make_result(
    page_index: int,
    text: str,
    *,
    min_window_margin: float | None = 9.0,
    mean_margin: float = 10.5,
    low_conf_frac: float = 0.01,
    mean_logprob: float = -0.02,
    n_tokens: int = 128,
    backend_used: str = "ovis:ovisocr3_x4v",
    finish_reason: str = "stop",
    include_conf: bool = True,
    rotation_applied_cw: int = 0,
) -> OCRResult:
    meta: dict[str, Any] = {}
    if include_conf:
        conf: dict[str, Any] = {
            "n_tokens": int(n_tokens),
            "mean_logprob": float(mean_logprob),
            "low_conf_frac": float(low_conf_frac),
            "mean_margin": float(mean_margin),
            "window_size": 16,
        }
        if min_window_margin is not None:
            conf["min_window_margin"] = min_window_margin
        meta["logprob_confidence"] = conf
    return OCRResult(
        text=text,
        raw_text=text,
        backend_used=backend_used,
        page_index=int(page_index),
        output_format="markdown",
        table_mode="hybrid",
        rotation_applied_cw=int(rotation_applied_cw),
        timings=OCRTimings(decode_ms=4.0, total_ms=8.0, generated_tokens=max(0, int(n_tokens))),
        finish_reason=finish_reason,
        metadata=meta,
    )


def test_shipped_stage0_table_provenance_and_exact_split_crc_parity_cpu() -> None:
    """Built-in Stage-0 N=64 calibration table matches `fast_shared.croq.calibrate_split_crc` bit-for-bit."""
    ds = DEFAULT_OVISOCR3_X4V_CALIBRATION
    assert ds.model == DEFAULT_CONFORMAL_MODEL == "OvisOCR3-x4v"
    assert ds.score_name == CONFORMAL_SCORE_NAME == "neg_min_window_margin"
    assert ds.loss_name == DEFAULT_CONFORMAL_LOSS_NAME == "binary_err_lt_085"
    assert ds.window_size == DEFAULT_CONFORMAL_WINDOW_SIZE == 16
    assert ds.bound_b == 1.0
    assert ds.strict_lt is True
    assert ds.n_cal == 64
    assert int(round(sum(ds.losses))) == 16
    assert ds.empirical_loss_rate == pytest.approx(0.25)

    expected = {
        0.05: (-9.21875, 9.21875, 22),
        0.10: (-8.34375, 8.34375, 35),
        0.15: (-7.77832, 7.77832, 46),
        0.20: (-2.90625, 2.90625, 59),
    }
    for alpha, (exp_lam, exp_cutoff, exp_acc) in expected.items():
        t0 = time.perf_counter()
        rule = calibrate_conformal_escalation(alpha)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        direct = calibrate_split_crc(ds.cal_scores, ds.losses, alpha=alpha, bound_b=1.0)
        assert rule.calibration == direct
        assert rule.threshold_kind == "finite"
        assert rule.threshold == exp_lam
        assert rule.min_window_margin_cutoff == exp_cutoff
        assert rule.finite_min_window_margin_cutoff == exp_cutoff
        assert rule.calibration.cal_n_accepted == exp_acc
        assert rule.feasible is True
        assert rule.calibration_source == DEFAULT_CONFORMAL_CALIBRATION_SOURCE
        assert elapsed_ms < 50.0
        # RFC 8259 strict JSON audit payload
        encoded = json.dumps(rule.summary_dict(), allow_nan=False)
        assert json.loads(encoded)["min_window_margin_cutoff"] == exp_cutoff

    # Arbitrary alpha grid parity against calibrate_split_crc
    for a_pct in (1, 2, 7, 12, 18, 25, 30, 50, 99):
        alpha = a_pct / 100.0
        rule = calibrate_conformal_escalation(alpha)
        direct = calibrate_split_crc(ds.cal_scores, ds.losses, alpha=alpha, bound_b=1.0)
        assert rule.calibration == direct

    table = build_conformal_threshold_table((0.05, 0.10, 0.15, 0.20))
    assert set(table.keys()) == {"0.05", "0.1", "0.15", "0.2"}
    assert table["0.1"]["threshold"] == -8.34375
    assert table["0.1"]["min_window_margin_cutoff"] == 8.34375

    # P2 #4: `str(rule.alpha)` prevents 6-sig-fig key collision (0.1 vs 0.10000001)
    fine_table = build_conformal_threshold_table((0.1, 0.10000001))
    assert set(fine_table.keys()) == {"0.1", "0.10000001"}


def test_exact_strict_lt_tie_sign_flip_semantics_cpu() -> None:
    """Exact ties at `-min_window_margin == hat_lam` MUST escalate; +1 ULP above cutoff MUST accept."""
    # Real Stage-0 tie: 8.34375 appears twice (one 0, one 1) and is the exact alpha=0.10 cutoff.
    rule_10 = calibrate_conformal_escalation(0.10)
    assert rule_10.threshold == -8.34375
    assert rule_10.min_window_margin_cutoff == 8.34375

    tie_mwm = 8.34375
    just_above = math.nextafter(tie_mwm, math.inf)
    just_below = math.nextafter(tie_mwm, -math.inf)

    assert rule_10.should_escalate_margin(tie_mwm) is True
    assert rule_10.should_escalate_margin(just_below) is True
    assert rule_10.should_escalate_margin(just_above) is False

    dec_tie = rule_10.evaluate_result(_make_result(0, "tie", min_window_margin=tie_mwm))
    assert dec_tie.should_escalate is True
    assert dec_tie.evaluated is True
    assert "<=" in dec_tie.reason
    assert dec_tie.score == -tie_mwm

    dec_above = rule_10.evaluate_result(_make_result(1, "above", min_window_margin=just_above))
    assert dec_above.should_escalate is False
    assert dec_above.evaluated is True

    # Signed zero boundary: calibration threshold lam_hat == 0.0 -> mwm in {0.0, -0.0} MUST escalate!
    ds_zero = ConformalCalibrationDataset(
        model="synthetic",
        min_window_margins=(2.0, 1.0, 0.0, 0.0, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0),
        losses=(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    )
    # n=10, B=1 -> (0 + 1)/11 = 0.0909 <= 0.15 < (1 + 1)/11 = 0.1818 => hat_lam = 0.0 (normalized +0.0)
    rule_zero = ds_zero.calibrate(0.15)
    assert rule_zero.threshold_kind == "finite"
    assert rule_zero.threshold == 0.0
    assert math.copysign(1.0, rule_zero.threshold) == 1.0
    assert rule_zero.min_window_margin_cutoff == 0.0
    assert math.copysign(1.0, rule_zero.min_window_margin_cutoff) == 1.0
    assert "-0.0" not in json.dumps(rule_zero.summary_dict(), allow_nan=False)
    assert rule_zero.should_escalate_margin(0.0) is True
    assert rule_zero.should_escalate_margin(-0.0) is True
    assert rule_zero.should_escalate_margin(math.nextafter(0.0, math.inf)) is False
    assert rule_zero.should_escalate_margin(math.nextafter(0.0, -math.inf)) is True

    # Exact +B/(n+1) boundary feasibility: n=9, B=1.0 -> 1/(9+1) = 0.10
    ds_n9 = ConformalCalibrationDataset(
        model="synthetic",
        min_window_margins=(5.0, 4.0, 3.0, 2.0, 1.0, 0.5, 0.4, 0.3, 0.2),
        losses=(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0),
    )
    rule_feas = ds_n9.calibrate(0.10)
    assert rule_feas.feasible is True
    assert rule_feas.threshold_kind == "finite"
    assert rule_feas.min_window_margin_cutoff == 0.5
    assert rule_feas.should_escalate_margin(0.5) is True
    assert rule_feas.should_escalate_margin(math.nextafter(0.5, math.inf)) is False

    rule_infeas = ds_n9.calibrate(math.nextafter(0.10, 0.0))
    assert rule_infeas.feasible is False
    assert rule_infeas.threshold_kind == "neg_inf"
    assert rule_infeas.escalate_all is True
    assert rule_infeas.should_escalate_margin(100.0) is True


def test_infeasible_alpha_fail_closed_and_pos_inf_and_edge_cases_cpu() -> None:
    """`alpha < B/(n+1)` fails closed (`neg_inf` escalate-all); `pos_inf` accepts finite; NaN/missing fail closed."""
    # alpha = 0.01 < 1/65 -> infeasible -> fail-closed escalate-all
    rule_infeas = calibrate_conformal_escalation(0.01)
    assert rule_infeas.feasible is False
    assert rule_infeas.min_n_required == 99
    assert rule_infeas.threshold_kind == "neg_inf"
    assert rule_infeas.threshold is None
    assert rule_infeas.escalate_all is True
    assert rule_infeas.escalate_none is False
    assert rule_infeas.min_window_margin_cutoff == float("inf")
    assert rule_infeas.finite_min_window_margin_cutoff is None
    assert rule_infeas.should_escalate_margin(1000.0) is True
    assert rule_infeas.should_escalate_margin(float("inf")) is True
    assert rule_infeas.should_escalate_margin(None) is True
    # P2 #3: bool rejection runs even under `neg_inf` escalate_all
    with pytest.raises(ValueError, match="bool"):
        rule_infeas.should_escalate_margin(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        rule_infeas.should_escalate_margin(False)  # type: ignore[arg-type]

    # Even a super-confident Ovis page or 0-token Ovis page escalates when escalate_all is active,
    # while native/apple-vision pages are NOT evaluated or escalated.
    dec_ovis = rule_infeas.evaluate_result(_make_result(0, "clean", min_window_margin=15.0))
    assert dec_ovis.evaluated is True and dec_ovis.should_escalate is True
    dec_empty_infeas = rule_infeas.evaluate_result(_make_result(1, "", min_window_margin=0.0, n_tokens=0))
    assert dec_empty_infeas.evaluated is True and dec_empty_infeas.should_escalate is True
    dec_native = rule_infeas.evaluate_result(_make_result(2, "native", backend_used="native"))
    assert dec_native.evaluated is False and dec_native.should_escalate is False
    dec_vision = rule_infeas.evaluate_result(_make_result(3, "vision", backend_used="apple-vision:accurate:b1"))
    assert dec_vision.evaluated is False and dec_vision.should_escalate is False
    # Strict RFC 8259 JSON serializability under neg_inf
    json.dumps(rule_infeas.summary_dict(), allow_nan=False)
    json.dumps(dec_ovis.to_dict(), allow_nan=False)

    # alpha = 0.30 >= (16 + 1) / 65 -> pos_inf (escalate none for finite margins)
    rule_pos = calibrate_conformal_escalation(0.30)
    assert rule_pos.feasible is True
    assert rule_pos.threshold_kind == "pos_inf"
    assert rule_pos.threshold is None
    assert rule_pos.escalate_none is True
    assert rule_pos.min_window_margin_cutoff == float("-inf")
    assert rule_pos.finite_min_window_margin_cutoff is None
    assert rule_pos.should_escalate_margin(0.001) is False
    assert rule_pos.should_escalate_margin(-10.0) is False
    assert rule_pos.should_escalate_margin(float("nan")) is True
    assert rule_pos.should_escalate_margin(None) is True
    json.dumps(rule_pos.summary_dict(), allow_nan=False)

    # Finite rule edge cases: NaN, missing metadata, missing min_window_margin, truncation, empty n_tokens=0
    rule_15 = calibrate_conformal_escalation(0.15)
    assert rule_15.evaluate_result(_make_result(0, "nan", min_window_margin=float("nan"))).should_escalate is True
    assert rule_15.evaluate_result(_make_result(1, "no_conf", include_conf=False)).should_escalate is True
    assert rule_15.evaluate_result(_make_result(2, "no_mwm", min_window_margin=None)).should_escalate is True
    assert rule_15.evaluate_result(_make_result(3, "trunc", min_window_margin=12.0, finish_reason="length")).should_escalate is True
    assert rule_15.evaluate_result(_make_result(4, "loop", min_window_margin=12.0, finish_reason="loop")).should_escalate is True
    assert rule_15.evaluate_result(_make_result(5, "", min_window_margin=0.0, n_tokens=0)).should_escalate is False
    assert rule_15.evaluate_result(_make_result(6, "neg_inf", min_window_margin=float("-inf"))).should_escalate is True
    assert rule_15.evaluate_result(_make_result(7, "pos_inf", min_window_margin=float("inf"))).should_escalate is False
    with pytest.raises(ValueError, match="bool"):
        rule_15.should_escalate_margin(True)  # type: ignore[arg-type]

    # P1 #1: `n_tokens` guard only exempts genuine non-bool integer <= 0; malformed values fail CLOSED
    def _make_raw_nt_result(raw_nt: Any) -> OCRResult:
        return OCRResult(
            text="sample",
            raw_text="sample",
            backend_used="ovis:ovisocr3_x4v",
            page_index=0,
            metadata={"logprob_confidence": {"n_tokens": raw_nt, "min_window_margin": 11.0}},
        )

    dec_nt_zero = rule_15.evaluate_result(_make_raw_nt_result(0))
    assert dec_nt_zero.should_escalate is False and dec_nt_zero.reason == "empty_confidence_metadata"
    dec_nt_zero_f = rule_15.evaluate_result(_make_raw_nt_result(0.0))
    assert dec_nt_zero_f.should_escalate is False and dec_nt_zero_f.reason == "empty_confidence_metadata"
    dec_nt_pos_f = rule_15.evaluate_result(_make_raw_nt_result(64.0))
    assert dec_nt_pos_f.should_escalate is False and dec_nt_pos_f.reason.startswith("conformal_split_crc_accepted")

    for bad_nt in (None, False, True, "abc", "0", float("nan"), float("inf"), float("-inf"), 1.5, -0.5):
        dec_bad = rule_15.evaluate_result(_make_raw_nt_result(bad_nt))
        assert dec_bad.evaluated is True
        assert dec_bad.should_escalate is True
        assert dec_bad.reason == "conformal_invalid_n_tokens"


def test_custom_calibration_json_roundtrip_and_validation_cpu(tmp_path: Path) -> None:
    """Custom calibration JSON supports lossless round-trip, `cal_scores` alias, and strict validation."""
    dst = tmp_path / "stage0_copy.json"
    DEFAULT_OVISOCR3_X4V_CALIBRATION.save_json(dst)
    loaded = ConformalCalibrationDataset.load_json(dst)
    assert loaded == DEFAULT_OVISOCR3_X4V_CALIBRATION
    assert calibrate_conformal_escalation(0.10, calibration_path=dst).threshold == -8.34375

    # Custom JSON using `cal_scores` + `cal_losses` with non-unit bound_b=2.0
    custom_path = tmp_path / "custom_scores.json"
    custom_payload = {
        "schema_version": CONFORMAL_CALIBRATION_SCHEMA_VERSION,
        "model": "custom-ovis-model",
        "score_name": CONFORMAL_SCORE_NAME,
        "loss_name": "weighted_err",
        "window_size": 16,
        "bound_b": 2.0,
        "strict_lt": True,
        "n_cal": 10,
        "cal_scores": [-9.0, -8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, -0.5],
        "cal_losses": [0.0, 0.0, 0.0, 0.5, 0.0, 2.0, 2.0, 2.0, 2.0, 2.0],
    }
    custom_path.write_text(json.dumps(custom_payload), encoding="utf-8")
    rule = calibrate_conformal_escalation(0.25, calibration_path=custom_path)
    # (sum_lt + 2.0) / 11 <= 0.25 => sum_lt <= 0.75 -> accepts up to score -5.0 (sum=0.5), stops at -4.0!
    assert rule.threshold_kind == "finite"
    assert rule.threshold == -4.0
    assert rule.min_window_margin_cutoff == 4.0
    assert rule.model == "custom-ovis-model"
    assert rule.bound_b == 2.0
    assert rule.should_escalate_margin(4.0) is True
    assert rule.should_escalate_margin(4.0001) is False

    # Validation error checks
    with pytest.raises(FileNotFoundError):
        ConformalCalibrationDataset.load_json(tmp_path / "missing.json")
    with pytest.raises(ValueError, match="schema_version"):
        ConformalCalibrationDataset.from_dict({**custom_payload, "schema_version": 2})
    with pytest.raises(ValueError, match="strict_lt"):
        ConformalCalibrationDataset.from_dict({**custom_payload, "strict_lt": False})
    with pytest.raises(ValueError, match="score_name"):
        ConformalCalibrationDataset.from_dict({**custom_payload, "score_name": "p05_margin"})
    with pytest.raises(ValueError, match="n_cal"):
        ConformalCalibrationDataset.from_dict({**custom_payload, "n_cal": 99})
    with pytest.raises(ValueError, match="outside"):
        ConformalCalibrationDataset.from_dict({**custom_payload, "cal_losses": [3.0] + [0.0] * 9})
    with pytest.raises(ValueError, match="Inconsistent"):
        ConformalCalibrationDataset.from_dict({**custom_payload, "min_window_margins": [1.0] * 10})
    with pytest.raises(ValueError, match="both"):
        calibrate_conformal_escalation(0.10, calibration=loaded, calibration_path=dst)

    # P2 #5: reject non-int / bool / float for int fields and non-str (e.g. None) for str fields
    for bad_ver in (1.0, 1.5, True, False, "1", None):
        with pytest.raises(ValueError, match="schema_version"):
            ConformalCalibrationDataset.from_dict({**custom_payload, "schema_version": bad_ver})
    for bad_ncal in (10.0, 10.5, True, False, "10", None):
        with pytest.raises(ValueError, match="n_cal"):
            ConformalCalibrationDataset.from_dict({**custom_payload, "n_cal": bad_ncal})
    for bad_win in (16.0, 16.5, True, False, "16", None, 0):
        with pytest.raises(ValueError, match="window_size"):
            ConformalCalibrationDataset.from_dict({**custom_payload, "window_size": bad_win})
    for bad_bound in (True, False, None, "1.0", 0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="bound_b"):
            ConformalCalibrationDataset.from_dict({**custom_payload, "bound_b": bad_bound})
    for str_field in ("model", "loss_name", "score_name", "calibration_split", "notes", "prompt_mode", "source"):
        for bad_str in (None, 123, True, ["x"]):
            with pytest.raises(ValueError, match=str_field):
                ConformalCalibrationDataset.from_dict({**custom_payload, str_field: bad_str})

    for bad_alpha in (0.0, -0.05, 1.0, 1.2, float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError):
            validate_target_unescalated_risk(bad_alpha)  # type: ignore[arg-type]


def test_backward_compatibility_when_target_unescalated_risk_unset_cpu() -> None:
    """When `target_unescalated_risk=None`, pipeline & CLI defaults are 100% unchanged and zero MLX is imported."""
    sig = inspect.signature(AutoOCRPipeline.__init__).parameters
    assert sig["target_unescalated_risk"].default is None
    assert sig["conformal_calibration_path"].default is None

    default_ocr = FastOCR()
    assert default_ocr.target_unescalated_risk is None
    assert default_ocr.conformal_calibration_path is None
    assert default_ocr.conformal_escalation_rule is None
    assert default_ocr.last_conformal_escalation_summary is None
    assert default_ocr.qwen4_min_window_margin_threshold == pytest.approx(
        DEFAULT_CONFIDENCE_ESCALATE_MIN_WINDOW_MARGIN
    )
    assert default_ocr.confidence_escalate_min_window_margin == pytest.approx(
        DEFAULT_CONFIDENCE_ESCALATE_MIN_WINDOW_MARGIN
    )

    seen_kw: list[dict[str, Any]] = []

    class _FakeOvis:
        def ocr_images(self, sources: Sequence[Any], **kw: Any) -> list[OCRResult]:
            seen_kw.append(dict(kw))
            return [
                _make_result(0, "p0", min_window_margin=5.0),
                _make_result(1, "p1", min_window_margin=1.5),
            ]

    imgs = [Image.new("RGB", (32, 32), "white") for _ in range(2)]
    ocr = FastOCR(backend="ovis", ovis_engine=_FakeOvis())
    outs = ocr.ocr_images(imgs)
    assert [r.text for r in outs] == ["p0", "p1"]
    assert all("conformal_escalation" not in r.metadata for r in outs)
    assert "collect_logprob_confidence" not in seen_kw[0]
    assert ocr.last_conformal_escalation_summary is None
    assert ocr.last_qwen4_escalation_summary is None

    # Standalone `import fast_ocr` + calibration must NOT eagerly import `mlx`
    src_dir = Path(__file__).resolve().parents[1] / "src"
    sub_code = (
        "import sys\n"
        f"sys.path.insert(0, {str(src_dir)!r})\n"
        "import fast_ocr\n"
        "r = fast_ocr.calibrate_conformal_escalation(0.10)\n"
        "assert r.threshold == -8.34375\n"
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", sub_code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_cli_flags_max_error_rate_and_conformal_calibration_cpu(tmp_path: Path) -> None:
    """CLI parses `--max-error-rate` and `--conformal-calibration`, rejects invalid alphas, and wires `FastOCR`."""
    parser = build_parser()

    # Unset -> 100% legacy default
    args_def = parser.parse_args(["run", "doc.png", "--escalate-qwen4"])
    assert args_def.max_error_rate is None
    assert args_def.conformal_calibration is None
    ocr_def = _build_ocr_from_args(args_def)
    assert ocr_def.conformal_escalation_rule is None
    assert ocr_def.qwen4_min_window_margin_threshold == pytest.approx(2.5)

    # Valid --max-error-rate on run, bench, and parquet
    for argv in (
        ["run", "doc.png", "--escalate-qwen4", "--max-error-rate", "0.10"],
        ["bench", "doc.png", "--max-error-rate", "0.10"],
        ["parquet", "in.parquet", "out.parquet", "--max-error-rate", "0.10"],
    ):
        parsed = parser.parse_args(argv)
        assert parsed.max_error_rate == pytest.approx(0.10)
        built = _build_ocr_from_args(parsed)
        assert built.conformal_escalation_rule is not None
        assert built.conformal_escalation_rule.threshold == -8.34375
        assert built.qwen4_min_window_margin_threshold == pytest.approx(8.34375)

    # Custom calibration JSON via CLI
    custom_path = tmp_path / "custom_cal.json"
    ConformalCalibrationDataset(
        model="custom-cli",
        min_window_margins=(10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0),
        losses=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0),
    ).save_json(custom_path)
    args_custom = parser.parse_args(
        ["run", "doc.png", "--escalate-qwen4", "--max-error-rate", "0.15", "--conformal-calibration", str(custom_path)]
    )
    ocr_custom = _build_ocr_from_args(args_custom)
    assert ocr_custom.conformal_escalation_rule is not None
    assert ocr_custom.conformal_escalation_rule.model == "custom-cli"
    # n=10, alpha=0.15 -> (0 + 1)/11 = 0.0909 <= 0.15 < 2/11 => lam = -4.0, cutoff = 4.0
    assert ocr_custom.conformal_escalation_rule.threshold == -4.0
    assert ocr_custom.conformal_escalation_rule.min_window_margin_cutoff == 4.0

    # Invalid --max-error-rate values rejected cleanly with SystemExit(2)
    for bad in ("0", "0.0", "-0.05", "1", "1.0", "1.5", "nan", "inf", "-inf", "abc"):
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["run", "doc.png", "--max-error-rate", bad])
        assert exc_info.value.code == 2

    # --conformal-calibration without --max-error-rate rejected cleanly
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["run", "doc.png", "--conformal-calibration", str(custom_path)])
    assert exc_info.value.code == 2
    with pytest.raises(ValueError, match="target_unescalated_risk"):
        FastOCR(conformal_calibration_path=custom_path)


def test_end_to_end_pipeline_conformal_qwen4_and_dpi_escalation_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end `FastOCR` conformal escalation honors exact ties, sequential handoff, `neg_inf`, `pos_inf`, and DPI retry."""
    events: list[str] = []
    seen_ovis_kw: list[dict[str, Any]] = []

    class _FakeOvis:
        def __init__(self, margins: Sequence[float]) -> None:
            self._margins = list(margins)

        def ocr_images(self, sources: Sequence[Any], **kw: Any) -> list[OCRResult]:
            events.append("ovis_run")
            seen_ovis_kw.append(dict(kw))
            return [
                _make_result(i, f"ovis_p{i}", min_window_margin=m)
                for i, m in enumerate(self._margins)
            ]

        def close(self) -> None:
            events.append("ovis_closed")

    class _FakeQwen4:
        model_name = "Qwen4-35B-A3B-test"
        last_mtp_stats = None

        def __init__(self, model_dir: Any, *, load_vision: bool = False, **_kw: Any) -> None:
            assert load_vision is True
            events.append("qwen4_loaded")

        def __enter__(self) -> _FakeQwen4:
            return self

        def __exit__(self, *_a: Any) -> None:
            events.append("qwen4_closed")

        def ocr_image(self, _img: Any, **_kw: Any) -> Any:
            events.append("qwen4_ocr_single")
            return SimpleNamespace(text="QWEN4_SINGLE", prompt_tokens=64, completion_tokens=12, finish_reason="stop")

        def ocr_images_batch(self, imgs: Sequence[Any], **_kw: Any) -> list[Any]:
            events.append(f"qwen4_ocr_batch_{len(imgs)}")
            return [
                SimpleNamespace(
                    text=f"QWEN4_FIXED_{j}",
                    prompt_tokens=64,
                    completion_tokens=16,
                    finish_reason="stop",
                )
                for j in range(len(imgs))
            ]

    imgs = [Image.new("RGB", (32, 32), "white") for _ in range(3)]

    # 1. alpha=0.10 (cutoff=8.34375): p0=math.nextafter(8.34375,+inf) accepted; p1=8.34375 exact tie & p2=2.0 escalated!
    ocr = FastOCR(
        backend="ovis",
        ovis_engine=_FakeOvis([math.nextafter(8.34375, math.inf), 8.34375, 2.0]),
        escalate_qwen4=True,
        qwen4_engine_factory=_FakeQwen4,
        target_unescalated_risk=0.10,
    )
    outs = ocr.ocr_images(imgs)
    assert seen_ovis_kw[-1].get("collect_logprob_confidence") is True
    assert events.index("ovis_closed") < events.index("qwen4_loaded")
    assert outs[0].text == "ovis_p0" and outs[0].backend_used.startswith("ovis:")
    assert outs[0].metadata["conformal_escalation"]["should_escalate"] is False
    assert outs[1].text == "QWEN4_FIXED_0" and outs[1].backend_used == "qwen4_vlm:Qwen4-35B-A3B-test"
    assert outs[1].metadata["conformal_escalation"]["should_escalate"] is True
    assert outs[1].metadata["qwen4_vlm_escalation"]["escalated"] is True
    assert outs[2].text == "QWEN4_FIXED_1" and outs[2].backend_used == "qwen4_vlm:Qwen4-35B-A3B-test"
    assert ocr.last_qwen4_escalation_summary is not None
    assert ocr.last_qwen4_escalation_summary["escalated_indices"] == [1, 2]
    assert ocr.last_qwen4_escalation_summary["conformal"]["threshold"] == -8.34375
    json.dumps(ocr.last_qwen4_escalation_summary, allow_nan=False)

    # 2. alpha=0.30 (pos_inf): zero pages escalated -> NEVER releases Ovis and NEVER loads Qwen4!
    events.clear()
    ocr_pos = FastOCR(
        backend="ovis",
        ovis_engine=_FakeOvis([1.0, 2.0, 3.0]),
        escalate_qwen4=True,
        qwen4_engine_factory=_FakeQwen4,
        target_unescalated_risk=0.30,
    )
    outs_pos = ocr_pos.ocr_images(imgs)
    assert [r.text for r in outs_pos] == ["ovis_p0", "ovis_p1", "ovis_p2"]
    assert "ovis_closed" not in events and "qwen4_loaded" not in events
    assert ocr_pos.last_qwen4_escalation_summary is not None
    assert ocr_pos.last_qwen4_escalation_summary["escalated_count"] == 0

    # 3. alpha=0.01 (neg_inf infeasible): fail-closed escalates ALL 3 Ovis pages even with huge margins!
    events.clear()
    ocr_infeas = FastOCR(
        backend="ovis",
        ovis_engine=_FakeOvis([12.0, 11.5, 10.9]),
        escalate_qwen4=True,
        qwen4_engine_factory=_FakeQwen4,
        target_unescalated_risk=0.01,
    )
    outs_infeas = ocr_infeas.ocr_images(imgs)
    assert [r.text for r in outs_infeas] == ["QWEN4_FIXED_0", "QWEN4_FIXED_1", "QWEN4_FIXED_2"]
    assert ocr_infeas.last_qwen4_escalation_summary is not None
    assert ocr_infeas.last_qwen4_escalation_summary["escalated_indices"] == [0, 1, 2]
    assert ocr_infeas.last_qwen4_escalation_summary["conformal"]["threshold_kind"] == "neg_inf"

    # 4. Metadata-only mode (`escalate_qwen4=False`, `target_unescalated_risk=0.10`): tags decisions without Qwen4
    events.clear()
    ocr_meta = FastOCR(
        backend="ovis",
        ovis_engine=_FakeOvis([9.5, 8.34375, 4.0]),
        escalate_qwen4=False,
        target_unescalated_risk=0.10,
    )
    outs_meta = ocr_meta.ocr_images(imgs)
    assert [r.text for r in outs_meta] == ["ovis_p0", "ovis_p1", "ovis_p2"]
    assert [r.metadata["conformal_escalation"]["should_escalate"] for r in outs_meta] == [False, True, True]
    assert ocr_meta.last_conformal_escalation_summary is not None
    assert ocr_meta.last_conformal_escalation_summary["escalated_indices"] == [1, 2]
    assert ocr_meta.last_qwen4_escalation_summary is None

    # 5. PDF confidence DPI escalation (`confidence_escalate_dpi=300` + `target_unescalated_risk=0.10`)
    render_calls: list[list[int]] = []

    def _fake_render(_pdf: Any, *, dpi: int, page_indices: Any = None, **_kw: Any):
        idxs = [int(i) for i in (page_indices or [])]
        render_calls.append(idxs)
        return [Image.new("RGB", (32, 32), "white") for _ in idxs], idxs, 1.0

    class _FakeRetryOvis:
        def ocr_images(self, sources: Sequence[Any], **kw: Any) -> list[OCRResult]:
            return [_make_result(int(idx), f"DPI_RETRIED_{idx}", min_window_margin=11.0) for idx in kw["page_indices"]]

    pipe_dpi = AutoOCRPipeline(
        backend="ovis",
        confidence_escalate_dpi=300,
        target_unescalated_risk=0.10,
        ovis_engine=_FakeRetryOvis(),
    )
    monkeypatch.setattr(pipe_dpi, "_render_pdf_subset", _fake_render)
    dpi_outs = pipe_dpi._maybe_escalate_low_confidence_pdf_pages(
        tmp_path / "dummy.pdf",
        [
            _make_result(0, "p0_ok", min_window_margin=9.0),
            _make_result(1, "p1_tie", min_window_margin=8.34375),
            _make_result(2, "p2_native", min_window_margin=0.5, backend_used="native"),
        ],
        base_dpi=180,
        output_format="markdown",
        table_mode="hybrid",
        batch_size=4,
        max_pixels=None,
    )
    assert render_calls == [[1]]
    assert dpi_outs[0].text == "p0_ok"
    assert dpi_outs[1].text == "DPI_RETRIED_1"
    conf_esc_meta = dpi_outs[1].metadata["confidence_escalation"]
    assert conf_esc_meta["conformal_escalation"]["should_escalate"] is True
    assert conf_esc_meta["conformal_target_unescalated_risk"] == pytest.approx(0.10)
    assert conf_esc_meta["conformal_min_window_margin_cutoff"] == pytest.approx(8.34375)
    assert conf_esc_meta["conformal_threshold_kind"] == "finite"
    assert "threshold_mean_logprob" not in conf_esc_meta
    assert dpi_outs[2].text == "p2_native"


def test_pdf_raster_dpi_retry_precedes_conformal_and_qwen4_escalation_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1 #2: `_run_raster_pdf_pages` runs 300-DPI retry BEFORE conformal/Qwen4 across `ovis` and `auto` (`adaptive_resolution=False`)."""
    dummy_pdf = tmp_path / "scan.pdf"

    # Case A: `backend="ovis"`, `escalate_qwen4=True` — page 1 recovers at 300 DPI (must NOT hit Qwen4),
    # page 2 stays below cutoff at 300 DPI (escalates to Qwen4 AFTER 300-DPI retry).
    events: list[str] = []

    def _fake_render(_pdf: Any, *, dpi: int, page_indices: Any = None, **_kw: Any):
        idxs = [0, 1, 2] if page_indices is None else [int(i) for i in page_indices]
        events.append(f"render_{dpi}:{idxs}")
        return [Image.new("RGB", (32, 32), "white") for _ in idxs], idxs, 1.0

    class _FakeTwoStageOvis:
        def __init__(self) -> None:
            self.call_num = 0

        def ocr_images(self, sources: Sequence[Any], **kw: Any) -> list[OCRResult]:
            self.call_num += 1
            idxs = [int(i) for i in kw["page_indices"]]
            events.append(f"ovis_{self.call_num}:{idxs}")
            if self.call_num == 1:
                margins = {0: 10.0, 1: 5.0, 2: 4.0}
                return [_make_result(i, f"ovis180_p{i}", min_window_margin=margins[i]) for i in idxs]
            # 300-DPI retry: page 1 clears cutoff (>8.34375), page 2 remains below cutoff
            retry_margins = {1: 10.5, 2: 6.0}
            return [_make_result(i, f"ovis300_p{i}", min_window_margin=retry_margins[i]) for i in idxs]

        def close(self) -> None:
            events.append("ovis_closed")

    class _FakeQwen4:
        model_name = "Qwen4-35B-A3B-test"
        last_mtp_stats = None

        def __init__(self, _model_dir: Any, *, load_vision: bool = False, **_kw: Any) -> None:
            assert load_vision is True
            events.append("qwen4_loaded")

        def __enter__(self) -> _FakeQwen4:
            return self

        def __exit__(self, *_a: Any) -> None:
            events.append("qwen4_closed")

        def ocr_image(self, _img: Any, **_kw: Any) -> Any:
            events.append("qwen4_ocr_single")
            return SimpleNamespace(text="QWEN4_P2", prompt_tokens=64, completion_tokens=10, finish_reason="stop")

    pipe_a = AutoOCRPipeline(
        backend="ovis",
        confidence_escalate_dpi=300,
        escalate_qwen4=True,
        target_unescalated_risk=0.10,
        ovis_engine=_FakeTwoStageOvis(),
        qwen4_engine_factory=_FakeQwen4,
    )
    monkeypatch.setattr(pipe_a, "_render_pdf_subset", _fake_render)
    outs_a = pipe_a._run_raster_pdf_pages(
        dummy_pdf,
        dpi=180,
        triage_dpi=None,
        page_indices=None,
        output_format="markdown",
        table_mode="hybrid",
        batch_size=4,
        max_pixels=None,
    )
    assert events.index("render_300:[1, 2]") < events.index("ovis_closed") < events.index("qwen4_loaded")
    assert outs_a[0].text == "ovis180_p0" and outs_a[0].metadata["conformal_escalation"]["should_escalate"] is False
    assert outs_a[1].text == "ovis300_p1"
    assert outs_a[1].metadata["confidence_escalation"]["triggered"] is True
    assert "threshold_mean_logprob" not in outs_a[1].metadata["confidence_escalation"]
    assert outs_a[1].metadata["conformal_escalation"]["should_escalate"] is False
    assert outs_a[1].metadata["conformal_escalation"]["min_window_margin"] == pytest.approx(10.5)
    assert outs_a[2].text == "QWEN4_P2" and outs_a[2].backend_used == "qwen4_vlm:Qwen4-35B-A3B-test"
    assert pipe_a.last_qwen4_escalation_summary is not None
    assert pipe_a.last_qwen4_escalation_summary["escalated_indices"] == [2]

    # Case B: `backend="ovis"`, `escalate_qwen4=True`, ALL flagged pages recover at 300 DPI -> Qwen4 NEVER loads!
    events.clear()

    class _FakeFullRecoveryOvis:
        def __init__(self) -> None:
            self.call_num = 0

        def ocr_images(self, sources: Sequence[Any], **kw: Any) -> list[OCRResult]:
            self.call_num += 1
            idxs = [int(i) for i in kw["page_indices"]]
            if self.call_num == 1:
                return [_make_result(i, f"ovis180_p{i}", min_window_margin=10.0 if i == 0 else 4.0) for i in idxs]
            return [_make_result(i, f"ovis300_p{i}", min_window_margin=10.5) for i in idxs]

        def close(self) -> None:
            events.append("ovis_closed")

    pipe_b = AutoOCRPipeline(
        backend="ovis",
        confidence_escalate_dpi=300,
        escalate_qwen4=True,
        target_unescalated_risk=0.10,
        ovis_engine=_FakeFullRecoveryOvis(),
        qwen4_engine_factory=_FakeQwen4,
    )
    monkeypatch.setattr(pipe_b, "_render_pdf_subset", _fake_render)
    outs_b = pipe_b._run_raster_pdf_pages(
        dummy_pdf,
        dpi=180,
        triage_dpi=None,
        page_indices=None,
        output_format="markdown",
        table_mode="hybrid",
        batch_size=4,
        max_pixels=None,
    )
    assert "ovis_closed" not in events and "qwen4_loaded" not in events
    assert [r.text for r in outs_b] == ["ovis180_p0", "ovis300_p1", "ovis300_p2"]
    assert all(r.metadata["conformal_escalation"]["should_escalate"] is False for r in outs_b)
    assert pipe_b.last_qwen4_escalation_summary is not None
    assert pipe_b.last_qwen4_escalation_summary["escalated_count"] == 0

    # Case C: `backend="ovis"`, `escalate_qwen4=False` -> post-300-DPI conformal metadata & summary are fresh!
    pipe_c = AutoOCRPipeline(
        backend="ovis",
        confidence_escalate_dpi=300,
        escalate_qwen4=False,
        target_unescalated_risk=0.10,
        ovis_engine=_FakeFullRecoveryOvis(),
    )
    monkeypatch.setattr(pipe_c, "_render_pdf_subset", _fake_render)
    outs_c = pipe_c._run_raster_pdf_pages(
        dummy_pdf,
        dpi=180,
        triage_dpi=None,
        page_indices=None,
        output_format="markdown",
        table_mode="hybrid",
        batch_size=4,
        max_pixels=None,
    )
    assert outs_c[1].text == "ovis300_p1"
    assert outs_c[1].metadata["conformal_escalation"]["should_escalate"] is False
    assert outs_c[1].metadata["conformal_escalation"]["min_window_margin"] == pytest.approx(10.5)
    assert pipe_c.last_conformal_escalation_summary is not None
    assert pipe_c.last_conformal_escalation_summary["escalated_count"] == 0
    assert pipe_c.last_qwen4_escalation_summary is None

    # Case D: `backend="auto"`, `adaptive_resolution=False`, `triage_dpi=None` shares identical 1->2->3 ordering!
    events.clear()

    class _FakeVisionNeedsVlm:
        def recognize_image(self, _src: Any, *, page_index: int = 0, **_kw: Any) -> OCRResult:
            from fast_ocr.types import PageAnalysis

            an = PageAnalysis(
                width=32,
                height=32,
                line_count=1,
                char_count=10,
                digit_ratio=0.0,
                currency_hits=0,
                mean_confidence=0.9,
                low_conf_line_ratio=0.0,
                median_line_height=0.05,
                inferred_rotation_cw=0,
                ink_crop_box_px=None,
                ink_area_ratio=0.5,
                estimated_columns=1,
                table_score=0.9,
                needs_vlm=True,
            )
            return OCRResult(
                text=f"vis_{page_index}",
                raw_text=f"vis_{page_index}",
                backend_used="apple-vision:accurate:b1",
                page_index=page_index,
                analysis=an,
            )

    pipe_d = AutoOCRPipeline(
        backend="auto",
        adaptive_resolution=False,
        deskew="off",
        normalize_faded_scans=False,
        confidence_escalate_dpi=300,
        escalate_qwen4=True,
        target_unescalated_risk=0.10,
        vision_ocr=_FakeVisionNeedsVlm(),
        ovis_engine=_FakeTwoStageOvis(),
        qwen4_engine_factory=_FakeQwen4,
    )
    monkeypatch.setattr(pipe_d, "_render_pdf_subset", _fake_render)
    outs_d = pipe_d._run_raster_pdf_pages(
        dummy_pdf,
        dpi=180,
        triage_dpi=None,
        page_indices=None,
        output_format="markdown",
        table_mode="hybrid",
        batch_size=4,
        max_pixels=None,
    )
    assert events.index("render_300:[1, 2]") < events.index("ovis_closed") < events.index("qwen4_loaded")
    assert outs_d[1].text == "ovis300_p1"
    assert outs_d[2].text == "QWEN4_P2"
    assert pipe_d.last_qwen4_escalation_summary is not None
    assert pipe_d.last_qwen4_escalation_summary["escalated_indices"] == [2]


def test_parquet_resume_run_config_and_cli_help_conformal_hardening_cpu(tmp_path: Path) -> None:
    """P2 #7: Parquet manifest omits conformal keys when unset, records & invalidates on conformal changes, and CLI help is accurate."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    img_p = tmp_path / "p0.png"
    Image.new("RGB", (32, 32), "white").save(img_p)
    in_pq = tmp_path / "input.parquet"
    pq.write_table(pa.table({"image_path": [str(img_p)]}), in_pq)

    class _CountingOvis:
        def __init__(self) -> None:
            self.calls = 0

        def ocr_images(self, sources: Sequence[Any], **kw: Any) -> list[OCRResult]:
            self.calls += 1
            return [_make_result(0, f"run_{self.calls}", min_window_margin=9.0)]

    # 1. Default (`target_unescalated_risk=None`) -> zero conformal keys in manifest.json
    out_def = tmp_path / "out_default"
    eng_def = _CountingOvis()
    with FastOCR(backend="ovis", ovis_engine=eng_def) as ocr_def:
        ocr_def.ocr_parquet(in_pq, out_def, shard_rows=1, batch_size=1)
    man_def = json.loads((out_def / "manifest.json").read_text(encoding="utf-8"))
    assert "target_unescalated_risk" not in man_def["config"]
    assert "conformal_calibration_sha256" not in man_def["config"]

    # 2. Conformal enabled -> manifest records conformal config, resumes on identical alpha, invalidates on changed alpha
    out_conf = tmp_path / "out_conformal"
    eng_10 = _CountingOvis()
    with FastOCR(backend="ovis", ovis_engine=eng_10, target_unescalated_risk=0.10) as ocr_10:
        s1 = ocr_10.ocr_parquet(in_pq, out_conf, shard_rows=1, batch_size=1, resume=True)
    assert s1["processed_rows"] == 1 and eng_10.calls == 1
    man_10 = json.loads((out_conf / "manifest.json").read_text(encoding="utf-8"))
    assert man_10["config"]["target_unescalated_risk"] == pytest.approx(0.10)
    assert man_10["config"]["conformal_threshold"] == -8.34375
    assert isinstance(man_10["config"]["conformal_calibration_sha256"], str)
    assert len(man_10["config"]["conformal_calibration_sha256"]) == 64

    # Same alpha resumes without reprocessing
    eng_10_resume = _CountingOvis()
    with FastOCR(backend="ovis", ovis_engine=eng_10_resume, target_unescalated_risk=0.10) as ocr_10r:
        s2 = ocr_10r.ocr_parquet(in_pq, out_conf, shard_rows=1, batch_size=1, resume=True)
    assert s2["skipped_rows"] == 1 and eng_10_resume.calls == 0

    # Different alpha invalidates stale shards and reprocesses!
    eng_05 = _CountingOvis()
    with FastOCR(backend="ovis", ovis_engine=eng_05, target_unescalated_risk=0.05) as ocr_05:
        s3 = ocr_05.ocr_parquet(in_pq, out_conf, shard_rows=1, batch_size=1, resume=True)
    assert s3["processed_rows"] == 1 and eng_05.calls == 1
    man_05 = json.loads((out_conf / "manifest.json").read_text(encoding="utf-8"))
    assert man_05["config"]["target_unescalated_risk"] == pytest.approx(0.05)
    assert man_05["config"]["conformal_threshold"] == -9.21875

    # 3. CLI `--max-error-rate` help accurately documents superseded heuristic triggers
    parser = build_parser()
    run_help = " ".join(parser._subparsers._group_actions[0].choices["run"].format_help().split())  # type: ignore[union-attr]
    assert "supersedes heuristic escalation thresholds" in run_help
    assert "low_conf_frac" in run_help and "mean_margin" in run_help and "word_disagree" in run_help and "mean_logprob" in run_help

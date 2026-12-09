"""Pure-CPU tests for Step 7 wiring:
- parallel_coreml wired into fast_shared.coreai_pipeline.compile_coreml_buckets_parallel
- fast_pplx.coreai_export wired into fast-pplx CLI `export-coreai`
- fast_shared.ane_ffn wired into fast_gemma4.ane_pipeline.Gemma4AneFfnHadamardBridge
- fast_shared.embedding_rank wired into fast-embeddinggemma-2 CLI `check-rank` & fast-silicon-audit
- fast_shared.mtp_breaker wired into fast_gemma4.mtp_drafter & fast_qwen3.mtp_drafter
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest


def _square_worker(x: int) -> int:
    return int(x) * int(x)


def test_parallel_coreml_wired_into_coreai_pipeline() -> None:
    from fast_shared.coreai_pipeline import compile_coreml_buckets_parallel

    results = compile_coreml_buckets_parallel([2, 3, 4], _square_worker, max_workers=1)
    assert [r.value for r in results] == [4, 9, 16]


def test_gemma4_ane_ffn_hadamard_bridge() -> None:
    from fast_gemma4.ane_pipeline import Gemma4AneFfnHadamardBridge
    from fast_shared.ane_ffn import eval_ffn_fp32_ref

    rng = np.random.default_rng(7)
    d, inter = 128, 512
    w_g = (rng.standard_normal((inter, d)) * 0.08).astype(np.float32)
    w_u = (rng.standard_normal((inter, d)) * 0.08).astype(np.float32)
    w_d = (rng.standard_normal((d, inter)) * 0.08).astype(np.float32)
    x = (rng.standard_normal((4, d)) * 0.5).astype(np.float32)

    bridge = Gemma4AneFfnHadamardBridge(use_hadamard_w8a8=True)
    w8 = bridge.prepare_layer_weights(w_g, w_u, w_d)
    y_hat = bridge.eval_layer(x, w8)
    y_ref = eval_ffn_fp32_ref(x, w_g, w_u, w_d, activation="gelu_tanh")
    assert y_hat.shape == y_ref.shape and np.all(np.isfinite(y_hat))
    cos = float(np.dot(y_hat.ravel(), y_ref.ravel()) / (np.linalg.norm(y_hat) * np.linalg.norm(y_ref) + 1e-12))
    assert cos > 0.98, f"Expected Hadamard W8A8 FFN cos > 0.98, got {cos:.4f}"


def test_embedding_rank_wired_into_eg2_cli_and_roofline_audit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from fast_embeddinggemma_2.cli import main as eg2_main
    from fast_shared.roofline import main_audit

    rng = np.random.default_rng(19)
    ref = rng.standard_normal((32, 64)).astype(np.float32)
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    cand = ref + (rng.standard_normal((32, 64)) * 0.02).astype(np.float32)
    cand /= np.linalg.norm(cand, axis=1, keepdims=True)

    ref_p = tmp_path / "ref.npy"
    cand_p = tmp_path / "cand.npy"
    np.save(ref_p, ref)
    np.save(cand_p, cand)

    rc = eg2_main(["check-rank", str(cand_p), "--reference", str(ref_p)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["spectral_effective_rank"] > 10.0
    assert out["drift_gate"]["passed"] is True
    assert out["drift_gate"]["embedding_rank"] >= 0.97

    # Also exercise fast-silicon-audit --check-embedding-rank
    import struct

    model_dir = tmp_path / "tiny_model"
    model_dir.mkdir()
    hdr = json.dumps({"w.weight": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [0, 32]}}).encode("utf-8")
    (model_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + bytes(32))
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "num_hidden_layers": 2,
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": 1000,
            }
        ),
        encoding="utf-8",
    )
    npz_p = tmp_path / "pair.npz"
    np.savez(npz_p, ref=ref, cand=cand)
    main_audit([str(model_dir), "--check-embedding-rank", str(npz_p)])
    audit_out = capsys.readouterr().out
    assert "EMBEDDING RANK DRIFT GATE" in audit_out
    assert "passed=True" in audit_out


def test_pplx_export_coreai_parser_and_mtp_circuit_breakers() -> None:
    from fast_gemma4.mtp_drafter import Gemma4MtpDrafter
    from fast_pplx.cli import build_parser as pplx_parser
    from fast_qwen3.mtp_drafter import Qwen3MtpDrafter
    from fast_shared.mtp_breaker import MtpCircuitBreaker

    p_args = pplx_parser().parse_args(["export-coreai", "--out-dir", "/tmp/out", "--preset", "w8", "--seq-len", "64"])
    assert p_args.command == "export-coreai" and p_args.preset == "w8" and p_args.seq_len == 64

    b_g4 = Gemma4MtpDrafter.make_circuit_breaker(has_grammar=True, single_submission=True)
    b_q3 = Qwen3MtpDrafter.make_circuit_breaker(has_grammar=False, single_submission=False)
    assert isinstance(b_g4, MtpCircuitBreaker)
    assert isinstance(b_q3, MtpCircuitBreaker)

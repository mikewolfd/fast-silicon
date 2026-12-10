"""Pure-CPU tests for Step 7 wiring:
- parallel_coreml wired into fast_shared.coreai_pipeline.compile_coreml_buckets_parallel
- fast_pplx.coreai_export wired into fast-pplx CLI `export-coreai`
- fast_shared.embedding_rank wired into fast-embeddinggemma-2 CLI `check-rank` & fast-silicon-audit
- fast_shared.mtp_breaker wired into fast_qwen3.mtp_drafter (`make_circuit_breaker` factory)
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
    import mlx.core as mx

    from fast_gemma4.mtp_drafter import Gemma4MtpDrafter
    from fast_pplx.cli import build_parser as pplx_parser
    from fast_qwen3.model import Qwen3Config
    from fast_qwen3.mtp_drafter import Qwen3MtpDrafter
    from fast_shared.mtp_breaker import MtpCircuitBreaker

    p_args = pplx_parser().parse_args(["export-coreai", "--out-dir", "/tmp/out", "--preset", "w8", "--seq-len", "64"])
    assert p_args.command == "export-coreai" and p_args.preset == "w8" and p_args.seq_len == 64

    # Gemma-4 decorative MtpCircuitBreaker pruned (fs-6swi); Qwen3 keeps static per-request factory without unused attr.
    assert not hasattr(Gemma4MtpDrafter, "make_circuit_breaker")
    b_q3 = Qwen3MtpDrafter.make_circuit_breaker(has_grammar=False, single_submission=False)
    b_q3_grammar = Qwen3MtpDrafter.make_circuit_breaker(has_grammar=True, single_submission=True)
    assert isinstance(b_q3, MtpCircuitBreaker)
    assert isinstance(b_q3_grammar, MtpCircuitBreaker)
    assert b_q3 is not b_q3_grammar

    # Real Qwen3MtpDrafter.__init__ instantiation on CPU must NOT set an unused `self.circuit_breaker` attribute
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cfg = Qwen3Config(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=32,
            vocab_size=64,
            full_attention_interval=1,
            mtp_num_hidden_layers=1,
        )
        h, inter, hd = cfg.hidden_size, cfg.intermediate_size, cfg.head_dim
        q_dim = cfg.num_attention_heads * hd
        kv_dim = cfg.num_key_value_heads * hd
        w_mtp = {
            "mtp.pre_fc_norm_embedding.weight": mx.ones((h,), dtype=mx.bfloat16),
            "mtp.pre_fc_norm_hidden.weight": mx.ones((h,), dtype=mx.bfloat16),
            "mtp.fc.weight": mx.zeros((h, 2 * h), dtype=mx.bfloat16),
            "mtp.norm.weight": mx.ones((h,), dtype=mx.bfloat16),
            "mtp.layers.0.input_layernorm.weight": mx.ones((h,), dtype=mx.bfloat16),
            "mtp.layers.0.post_attention_layernorm.weight": mx.ones((h,), dtype=mx.bfloat16),
            "mtp.layers.0.self_attn.q_proj.weight": mx.zeros((2 * q_dim, h), dtype=mx.bfloat16),
            "mtp.layers.0.self_attn.k_proj.weight": mx.zeros((kv_dim, h), dtype=mx.bfloat16),
            "mtp.layers.0.self_attn.v_proj.weight": mx.zeros((kv_dim, h), dtype=mx.bfloat16),
            "mtp.layers.0.self_attn.o_proj.weight": mx.zeros((h, q_dim), dtype=mx.bfloat16),
            "mtp.layers.0.self_attn.q_norm.weight": mx.ones((hd,), dtype=mx.bfloat16),
            "mtp.layers.0.self_attn.k_norm.weight": mx.ones((hd,), dtype=mx.bfloat16),
            "mtp.layers.0.mlp.gate_proj.weight": mx.zeros((inter, h), dtype=mx.bfloat16),
            "mtp.layers.0.mlp.up_proj.weight": mx.zeros((inter, h), dtype=mx.bfloat16),
            "mtp.layers.0.mlp.down_proj.weight": mx.zeros((h, inter), dtype=mx.bfloat16),
        }
        drafter = Qwen3MtpDrafter(cfg, w_mtp, norm_add_one=False)
        assert not hasattr(drafter, "circuit_breaker")
        assert isinstance(drafter.make_circuit_breaker(has_grammar=False, single_submission=False), MtpCircuitBreaker)
    finally:
        mx.set_default_device(prev_dev)

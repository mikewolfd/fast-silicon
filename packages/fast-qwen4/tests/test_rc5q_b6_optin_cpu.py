"""Pure-CPU boundary tests for `fs-rc5q` (24 GB Mac opt-in B=6 when resident weights <= 15.0 GiB)."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest

from fast_qwen4 import FastQwen4Engine, FastQwen4RollingEngine, Qwen4Tokenizer
from fast_qwen4 import engine as engine_mod
from fast_qwen4 import rolling as rolling_mod
from fast_qwen4.rolling import (
    _COMPACT_24G_MAX_WEIGHT_GIB,
    _default_b_slots,
    _estimate_resident_weight_gib,
    _max_b_slots,
)

from test_fast_qwen4_rolling_cpu import _build_toy_model
from test_fast_qwen4_tokenizer_cpu import toy_dir  # noqa: F401


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(19)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(previous)


@pytest.mark.parametrize(
    ("host_gib", "weight_gib", "expected"),
    [
        # Default / None stays hard-capped at 4 on <= 24 GB (and < 36 GB) Macs
        (24.0, None, 4),
        (32.0, None, 4),
        # Compact resident checkpoints <= 15.0 GiB unlock opt-in max 6 (never > 6)
        (24.0, 14.88, 6),
        (24.0, 14.9, 6),
        (24.0, 15.0, 6),
        (32.0, 15.0, 6),
        # Above 15.0 GiB (e.g. oQ3e at 15.54 GiB) remains hard-capped at 4
        (24.0, 15.01, 4),
        (24.0, 15.1, 4),
        (24.0, 15.54, 4),
        # Invalid / non-positive / non-finite / bool fail closed to 4
        (24.0, 0.0, 4),
        (24.0, -1.0, 4),
        (24.0, float("nan"), 4),
        (24.0, float("inf"), 4),
        (24.0, True, 4),
        # >= 36 GiB hosts keep max 8 regardless of resident_weight_gib
        (36.0, None, 8),
        (36.0, 15.54, 8),
        (48.0, 14.88, 8),
        (48.0, 22.0, 8),
    ],
)
def test_max_b_slots_boundary_contract_cpu(
    host_gib: float, weight_gib: float | bool | None, expected: int
) -> None:
    assert _COMPACT_24G_MAX_WEIGHT_GIB == 15.0
    assert _max_b_slots(host_gib, resident_weight_gib=weight_gib) == expected  # type: ignore[arg-type]


def test_default_b_slots_unchanged_respects_fs_6ebs_kill_cpu() -> None:
    """Default batch_size=None must remain unchanged (never auto-default B=6)."""
    assert _default_b_slots(24.0) == 2
    assert _default_b_slots(36.0) == 4
    assert _default_b_slots(48.0) == 8


def test_estimate_resident_weight_gib_offload_and_dedup_cpu(
    tmp_path: Path, toy_dir: Path  # noqa: F811
) -> None:
    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "full_attention"],
        seed=41,
        with_ple=False,
    )
    est = _estimate_resident_weight_gib(model)
    assert est is not None and math.isfinite(est) and est > 0.0

    # Offloaded models must fail closed to None (hard-capped at B=4 on 24 GB Macs).
    model._cold_expert_offload_ratio = 0.5
    assert _estimate_resident_weight_gib(model) is None
    model._cold_expert_offload_ratio = 0.0
    model._expert_offload_pool = SimpleNamespace()
    assert _estimate_resident_weight_gib(model) is None
    model._expert_offload_pool = None
    assert _estimate_resident_weight_gib(None) is None


def test_rolling_and_engine_generate_batch_opt_in_b6_gate_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, toy_dir: Path  # noqa: F811
) -> None:
    """Verify opt-in B=6 on 24 GB Mac strictly requires <=15.0 GiB, keeps default unchanged, and blocks B>6."""
    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "full_attention"],
        seed=42,
        with_ple=False,
    )
    monkeypatch.setattr(rolling_mod, "host_phys_memory_gib", lambda: 24.0)
    monkeypatch.setattr(engine_mod, "host_phys_memory_gib", lambda: 24.0)

    prompts = [[2, 3, 4, 5, 6] for _ in range(8)]

    with FastQwen4Engine(
        model=model, tokenizer=tok, prefill_chunk_size=128, gdn_state_mode="int8_ef4"
    ) as eng:
        # 1. Default batch_size=None stays at _default_b_slots(24.0) == 2 even when <= 15.0 GiB!
        r_def = eng.generate_batch(
            prompts, max_tokens=2, use_chat_template=False, loop_abort=False, resident_weight_gib=14.9
        )
        assert r_def.stats["effective_b_slots"] == 2

        # 2. Compact <= 15.0 GiB allows opt-in batch_size=6 (14.9 and exact 15.0 GiB)
        for compact_gib in (14.9, 15.0):
            r6 = eng.generate_batch(
                prompts,
                max_tokens=2,
                batch_size=6,
                use_chat_template=False,
                loop_abort=False,
                resident_weight_gib=compact_gib,
            )
            assert r6.stats["effective_b_slots"] == 6

            # Never allows B > 6 on 24 GB (respects fs-ackf B=8 kill)
            r8 = eng.generate_batch(
                prompts,
                max_tokens=2,
                batch_size=8,
                use_chat_template=False,
                loop_abort=False,
                resident_weight_gib=compact_gib,
            )
            assert r8.stats["effective_b_slots"] == 6

        # 3. > 15.0 GiB (e.g. 15.1 GiB / oQ3e 15.54 GiB) stays hard-capped at 4
        r_over = eng.generate_batch(
            prompts,
            max_tokens=2,
            batch_size=6,
            use_chat_template=False,
            loop_abort=False,
            resident_weight_gib=15.1,
        )
        assert r_over.stats["effective_b_slots"] == 4

        # 4. Direct FastQwen4RollingEngine boundary validation
        sched_ok = FastQwen4RollingEngine(
            eng, b_slots=6, prefix_budget_bytes=0, ple_cache_bytes=0, resident_weight_gib=15.0
        )
        assert sched_ok.b_slots == 6

        with pytest.raises(ValueError, match="exceeds host cap 6"):
            FastQwen4RollingEngine(
                eng, b_slots=7, prefix_budget_bytes=0, ple_cache_bytes=0, resident_weight_gib=14.9
            )
        with pytest.raises(ValueError, match="exceeds host cap 4"):
            FastQwen4RollingEngine(
                eng, b_slots=6, prefix_budget_bytes=0, ple_cache_bytes=0, resident_weight_gib=15.1
            )

        # 5. Offloaded model automatically fails closed to B=4 even when resident_weight_gib=None
        model._cold_expert_offload_ratio = 0.5
        r_offload = eng.generate_batch(
            prompts,
            max_tokens=2,
            batch_size=6,
            use_chat_template=False,
            loop_abort=False,
        )
        assert r_offload.stats["effective_b_slots"] == 4
        with pytest.raises(ValueError, match="exceeds host cap 4"):
            FastQwen4RollingEngine(
                eng, b_slots=6, prefix_budget_bytes=0, ple_cache_bytes=0
            )

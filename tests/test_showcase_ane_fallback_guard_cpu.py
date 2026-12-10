"""Pure-CPU tests for Showcase W1 truthful ANE fallback telemetry & gate warnings (`fs-ikad`)."""

from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any
import warnings

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
_FAST_SHARED_SRC = _REPO_ROOT / "packages" / "fast-shared" / "src"
for _p in (_FAST_SHARED_SRC, _SCRIPTS_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bench_lib import showcase  # noqa: E402


def _mock_w1_worker_harness(monkeypatch: pytest.MonkeyPatch) -> None:
    import fast_shared.bench as fs_bench
    import fast_shared.worker_hooks as fs_hooks

    monkeypatch.setattr(fs_bench, "wired_limit", lambda *_a, **_kw: nullcontext(None))
    monkeypatch.setattr(fs_hooks, "maybe_dvfs_prewarm_from_env", lambda: {"ran": False})
    monkeypatch.setattr(fs_bench.DeviceMemoryGuard, "arm", lambda self: None)
    monkeypatch.setattr(fs_bench.DeviceMemoryGuard, "check", lambda self: (SimpleNamespace(active_gb=0.5), None))
    monkeypatch.setattr(showcase, "load_lockfile", lambda *_a, **_kw: ({}, "deadbeef"))
    monkeypatch.setattr(
        showcase,
        "load_nanobeir_subset",
        lambda *_a, **_kw: {
            "corpus": {"d0": "alpha contract clause", "d1": "beta physics note"},
            "queries": {"q0": "alpha clause"},
            "qrels": {"q0": {"d0": 1.0}},
        },
    )
    monkeypatch.setattr(
        showcase,
        "load_legalbench_rag",
        lambda *_a, **_kw: {"corpus_texts": {"l0": "indemnity covenant text"}},
    )


def test_w1_worker_records_truthful_gpu_fallback_no_ane_and_warns_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "mlx" not in sys.modules
    _mock_w1_worker_harness(monkeypatch)

    class _DegradedEmb2:
        def __init__(self, **_kw: Any) -> None:
            self.ane_available = False
            self.default_mode = "gpu"
            self.effective_encode_mode = "gpu_fallback_no_ane"
            fake_mac_home = "/" + "Users" + "/alice/.cache/fast-embeddinggemma-2"
            self.ane_fallback_reason = f"missing artifacts/ane_models under {fake_mac_home}"

        def encode_texts(self, texts: list[str], **_kw: Any) -> np.ndarray:
            arr = np.ones((len(texts), 8), dtype=np.float32)
            return arr / np.linalg.norm(arr, axis=1, keepdims=True)

        def close(self) -> None:
            pass

    monkeypatch.setitem(sys.modules, "fast_embeddinggemma_2", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "fast_embeddinggemma_2.engine", SimpleNamespace(FastEmbeddingGemma2=_DegradedEmb2))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = showcase._execute_isolated_worker_task(
            {
                "kind": "bulk_indexing",
                "package": "fast-embeddinggemma-2",
                "encode_mode": "hetero",
                "passage_cap": 8,
                "smoke": True,
            }
        )

    assert res["status"] == "ok"
    assert res["encode_mode"] == "gpu_fallback_no_ane"
    assert res["ane_available"] is False
    fb_str = str(res.get("ane_fallback_reason"))
    assert "missing artifacts/ane_models under $HOME/.cache/fast-embeddinggemma-2" in fb_str
    assert "alice" not in fb_str and ("/" + "Users" + "/") not in fb_str and ("~" + "/") not in fb_str
    assert any(
        issubclass(w.category, RuntimeWarning)
        and "gpu_fallback_no_ane" in str(w.message)
        and "alice" not in str(w.message)
        for w in caught
    )

    # Healthy hetero engine records encode_mode="hetero", ane_available=True, zero fallback warnings
    class _HealthyEmb2:
        def __init__(self, **_kw: Any) -> None:
            self.ane_available = True
            self.default_mode = "hetero"
            self.effective_encode_mode = "hetero"
            self.ane_fallback_reason = None

        def encode_texts(self, texts: list[str], **_kw: Any) -> np.ndarray:
            arr = np.ones((len(texts), 8), dtype=np.float32)
            return arr / np.linalg.norm(arr, axis=1, keepdims=True)

        def close(self) -> None:
            pass

    monkeypatch.setitem(sys.modules, "fast_embeddinggemma_2.engine", SimpleNamespace(FastEmbeddingGemma2=_HealthyEmb2))
    with warnings.catch_warnings(record=True) as caught_ok:
        warnings.simplefilter("always")
        res_ok = showcase._execute_isolated_worker_task(
            {
                "kind": "bulk_indexing",
                "package": "fast-embeddinggemma-2",
                "encode_mode": "hetero",
                "passage_cap": 8,
                "smoke": True,
            }
        )
    assert res_ok["status"] == "ok"
    assert res_ok["encode_mode"] == "hetero"
    assert res_ok["ane_available"] is True
    assert "ane_fallback_reason" not in res_ok
    assert not [w for w in caught_ok if issubclass(w.category, RuntimeWarning)]

    # FastBgeSmall without effective_encode_mode property still flags gpu_fallback_no_ane via ane_available=False
    class _DegradedBge:
        def __init__(self, **_kw: Any) -> None:
            self.ane_available = False
            self.default_mode = "gpu"

        def encode_texts(self, texts: list[str], **_kw: Any) -> np.ndarray:
            arr = np.ones((len(texts), 8), dtype=np.float32)
            return arr / np.linalg.norm(arr, axis=1, keepdims=True)

        def close(self) -> None:
            pass

    monkeypatch.setitem(sys.modules, "fast_bge_small", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "fast_bge_small.engine", SimpleNamespace(FastBgeSmall=_DegradedBge))
    with warnings.catch_warnings(record=True) as caught_bge:
        warnings.simplefilter("always")
        res_bge = showcase._execute_isolated_worker_task(
            {
                "kind": "bulk_indexing",
                "package": "fast-bge-small",
                "encode_mode": "hetero",
                "passage_cap": 8,
                "smoke": True,
            }
        )
    assert res_bge["status"] == "ok"
    assert res_bge["encode_mode"] == "gpu_fallback_no_ane"
    assert res_bge["ane_available"] is False
    assert any(issubclass(w.category, RuntimeWarning) for w in caught_bge)


def test_w1_fast_pplx_worker_flags_gpu_fallback_no_ane_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_w1_worker_harness(monkeypatch)
    monkeypatch.setattr(
        showcase,
        "load_longembed_subset",
        lambda sub, **kw: {
            "subset": sub,
            "corpus": {"d0": "passkey 98765 text"},
            "queries": {"q0": "passkey 98765"},
            "query_context_lengths": {"q0": (kw.get("context_lengths") or [4096])[0]},
            "qrels": {"q0": {"d0": 1.0}},
        },
    )

    class _DegradedPplx:
        def __init__(self, **_kw: Any) -> None:
            self.ane_available = False
            self._ane_init_error = "missing pplx ane_models under " + ("/" + "home" + "/bob/.cache/fast-pplx")

        def encode_queries(self, txts: list[str], **_kw: Any) -> np.ndarray:
            return np.ones((len(txts), 4), dtype=np.float32) / 2.0

        def encode_documents_multivector(self, txts: list[str], **_kw: Any) -> tuple[np.ndarray, np.ndarray]:
            return np.ones((len(txts), 4), dtype=np.float32) / 2.0, np.arange(len(txts) + 1, dtype=np.int32)

        def close(self) -> None:
            pass

    monkeypatch.setitem(sys.modules, "fast_pplx", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "fast_pplx.engine", SimpleNamespace(FastPplx=_DegradedPplx))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = showcase._execute_isolated_worker_task(
            {
                "kind": "bulk_indexing",
                "package": "fast-pplx",
                "context_lengths": [4096],
                "smoke": True,
            }
        )
    assert res["status"] == "ok"
    assert res["encode_mode"] == "gpu_fallback_no_ane"
    assert res["ane_available"] is False
    assert "$HOME/.cache/fast-pplx" in str(res.get("ane_fallback_reason"))
    assert "bob" not in str(res.get("ane_fallback_reason"))
    assert any(
        issubclass(w.category, RuntimeWarning)
        and "gpu_fallback_no_ane" in str(w.message)
        and "reason=" in str(w.message)
        and "bob" not in str(w.message)
        for w in caught
    )


def test_evaluate_showcase_gates_warns_on_zero_neural_footprint_and_fallback_mode_cpu() -> None:
    def _mem4(neural_bytes: int, *, available: bool = True) -> dict[str, Any]:
        return {
            "task_vm_info": {
                "available": available,
                "ledger_tag_neural_footprint_bytes": 0,
                "ledger_tag_neural_nofootprint_bytes": neural_bytes,
                "ledger_tag_neural_nofootprint_total_bytes": neural_bytes,
            }
        }

    report = {
        "workloads": {
            "bulk_indexing": {
                "status": "ok",
                "arms": [
                    # 1. Healthy hetero arm -> zero warnings
                    {
                        "package": "fast-bge-small",
                        "arm": "fast",
                        "status": "ok",
                        "encode_mode": "hetero",
                        "ane_available": True,
                        "swap_delta_mib": 0.0,
                        "memory_4bucket_gb": _mem4(321_748_992),
                    },
                    # 2. Silent runtime fallback (encode_mode='hetero' yet neural_nofootprint_bytes==0) -> MUST warn!
                    {
                        "package": "fast-embeddinggemma-2",
                        "arm": "fast",
                        "status": "ok",
                        "encode_mode": "hetero",
                        "ane_available": True,
                        "swap_delta_mib": 0.0,
                        "memory_4bucket_gb": _mem4(0),
                    },
                    # 3. Explicit gpu_fallback_no_ane on non-Darwin with raw host path -> redacted to $HOME!
                    {
                        "package": "fast-pplx",
                        "arm": "fast",
                        "status": "ok",
                        "encode_mode": "gpu_fallback_no_ane",
                        "ane_available": False,
                        "ane_fallback_reason": "missing ane_models under " + ("/" + "Users" + "/alice/.cache/fast-pplx"),
                        "swap_delta_mib": 0.0,
                        "memory_4bucket_gb": _mem4(0, available=False),
                    },
                    # 4. Partial task_vm_info lacking neural keys or with non-numeric values -> NO false warning / crash!
                    {
                        "package": "fast-bge-small",
                        "arm": "fast",
                        "status": "ok",
                        "encode_mode": "hetero",
                        "ane_available": True,
                        "swap_delta_mib": 0.0,
                        "memory_4bucket_gb": {"task_vm_info": {"available": True, "phys_footprint_bytes": 123}},
                    },
                    {
                        "package": "fast-bge-small",
                        "arm": "fast",
                        "status": "ok",
                        "encode_mode": "hetero",
                        "ane_available": True,
                        "swap_delta_mib": 0.0,
                        "memory_4bucket_gb": {
                            "task_vm_info": {
                                "available": True,
                                "ledger_tag_neural_nofootprint_bytes": "not_an_int",
                            }
                        },
                    },
                    # 5. CPU AMX arm with neural_nofootprint_bytes==0 -> ZERO warning!
                    {
                        "package": "fast-embeddinggemma-2",
                        "arm": "fast_cpu_amx",
                        "status": "ok",
                        "encode_mode": "cpu",
                        "swap_delta_mib": 0.0,
                        "memory_4bucket_gb": _mem4(0),
                    },
                    # 6. Stock MLX arm with neural_nofootprint_bytes==0 -> ZERO warning!
                    {
                        "package": "public-embeddinggemma-2",
                        "arm": "stock_length_sorted",
                        "status": "ok",
                        "swap_delta_mib": 0.0,
                        "memory_4bucket_gb": _mem4(0),
                    },
                ],
            }
        }
    }

    gs = showcase.evaluate_showcase_gates(report)
    assert gs["passed"] is True
    assert gs["failures"] == []
    assert len(gs["warnings"]) == 2
    assert any("fast-embeddinggemma-2:fast" in w and "neural_nofootprint_bytes==0" in w for w in gs["warnings"])
    pplx_warn = next(w for w in gs["warnings"] if "fast-pplx:fast" in w)
    assert "gpu_fallback_no_ane" in pplx_warn
    assert "$HOME/.cache/fast-pplx" in pplx_warn
    assert "alice" not in pplx_warn and ("/" + "Users" + "/") not in pplx_warn and ("~" + "/") not in pplx_warn

    md = showcase.render_showcase_markdown(
        {
            "host": {"chip": "Apple M4 Pro", "mem_gb": 48.0},
            "selected_workloads": ["bulk_indexing"],
            "workloads": report["workloads"],
            "gate_summary": gs,
        }
    )
    assert "warnings=2" in md
    assert "- **Warning:**" in md
    assert "$HOME/.cache/fast-pplx" in md
    assert "alice" not in md and ("/" + "Users" + "/") not in md and ("~" + "/") not in md


def test_evaluate_showcase_gates_catches_committed_m4pro_w1_bge_emb2_forensic_regression_cpu() -> None:
    baseline_path = _REPO_ROOT / "docs" / "benchmarks" / "baselines" / "m4pro_48gb" / "w1_bge_emb2.json"
    if not baseline_path.is_file():
        pytest.skip("m4pro_48gb/w1_bge_emb2.json not present in checkout")
    doc = json.loads(baseline_path.read_text(encoding="utf-8"))
    emb2_fast = next(
        a
        for a in doc["workloads"]["bulk_indexing"]["arms"]
        if a.get("package") == "fast-embeddinggemma-2" and a.get("arm") == "fast"
    )
    emb2_neural = int(
        (emb2_fast.get("memory_4bucket_gb") or {})
        .get("task_vm_info", {})
        .get("ledger_tag_neural_nofootprint_bytes", 0)
    )
    gs = showcase.evaluate_showcase_gates(doc)
    assert gs["passed"] is True
    assert not any("fast-bge-small:fast" in w for w in gs["warnings"])
    if emb2_neural <= 0:
        assert any(
            "fast-embeddinggemma-2:fast" in w and "neural_nofootprint_bytes==0" in w
            for w in gs["warnings"]
        )
    else:
        # After Part B recaptures the baseline with live ANE, warning must clear cleanly!
        assert not any("fast-embeddinggemma-2:fast" in w for w in gs["warnings"])

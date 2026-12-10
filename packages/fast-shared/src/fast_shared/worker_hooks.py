"""Pure-stdlib runtime hooks bridging ``fast-worker`` environment hints into ``fast-shared``.

Consumed lazily by inference / benchmark workers launched under ``fast-worker``:
- ``FAST_WORKER_DVFS_PREWARM``: triggers sustained GPU DVFS pre-warming before
  timed benchmark windows to escape idle Apple Silicon AGX P1/P3 collapse.
- ``FAST_WORKER_SAFE_WIRED_LIMIT_BYTES``: applies a safe Metal wired-memory ceiling
  via ``mlx.core.set_wired_limit`` (clamped to ``max_recommended_working_set_size``).

Hard invariant: bare ``import fast_shared.worker_hooks`` uses only Python stdlib
and never imports ``mlx``, ``torch``, ``transformers``, or ``numpy``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math
import os
import platform
import sys
import time
from typing import Any

DVFS_PREWARM_ENV = "FAST_WORKER_DVFS_PREWARM"
SAFE_WIRED_LIMIT_BYTES_ENV = "FAST_WORKER_SAFE_WIRED_LIMIT_BYTES"

_TRUTHY_ENV_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})


def dvfs_prewarm_requested(env: Mapping[str, str] | None = None) -> bool:
    """Return True when ``FAST_WORKER_DVFS_PREWARM`` is set to a truthy flag."""
    source = os.environ if env is None else env
    raw = source.get(DVFS_PREWARM_ENV)
    if not isinstance(raw, str):
        return False
    return raw.strip().lower() in _TRUTHY_ENV_VALUES


is_dvfs_prewarm_env_enabled = dvfs_prewarm_requested


def _is_darwin_arm64() -> bool:
    return sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")


def _run_mlx_dvfs_fallback(duration_ms: float) -> tuple[bool, str | None]:
    """Run a 4-deep ``mx.async_eval`` FP16 GEMM ring on Darwin arm64 to warm AGX DVFS."""
    try:
        import mlx.core as mx
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"

    try:
        a = mx.ones((2048, 2048), dtype=mx.float16)
        b = mx.ones((2048, 2048), dtype=mx.float16)
        mx.eval(a, b)
        sync_fn = getattr(mx, "synchronize", None)
        if callable(sync_fn):
            sync_fn()
        async_eval = getattr(mx, "async_eval", None)
        deadline = time.perf_counter() + (duration_ms / 1000.0)
        max_steps = max(4, int(duration_ms * 8.0))
        if callable(async_eval):
            in_flight: list[Any] = []
            for _ in range(4):
                c = mx.matmul(a, b)
                async_eval(c)
                in_flight.append(c)
            for _ in range(max_steps):
                if time.perf_counter() >= deadline:
                    break
                mx.eval(in_flight.pop(0))  # guard: allow-eval (paces 4-deep async_eval ring)
                c = mx.matmul(a, b)
                async_eval(c)
                in_flight.append(c)
            mx.eval(in_flight[-1])
        else:
            for _ in range(max_steps):
                outs = [mx.matmul(a, b) for _ in range(4)]
                mx.eval(*outs)  # guard: allow-eval (fallback when mx.async_eval unavailable)
                if time.perf_counter() >= deadline:
                    break
        if callable(sync_fn):
            sync_fn()
        return True, None
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def maybe_dvfs_prewarm_from_env(
    duration_ms: float = 15.0,
    *,
    env: Mapping[str, str] | None = None,
    prewarm_fn: Callable[[float], Any] | None = None,
) -> dict[str, Any]:
    """Run fail-soft AGX DVFS pre-warm when requested via ``FAST_WORKER_DVFS_PREWARM``."""
    if not dvfs_prewarm_requested(env):
        return {"ran": False, "reason": "env_not_set"}

    try:
        dur_ms = float(duration_ms)
    except (TypeError, ValueError) as exc:
        return {
            "ran": False,
            "backend": "none",
            "duration_ms": 0.0,
            "error": f"{type(exc).__name__}: {exc}",
        }
    if not math.isfinite(dur_ms) or dur_ms <= 0.0:
        return {
            "ran": False,
            "backend": "none",
            "duration_ms": 0.0,
            "error": "duration_ms must be finite and > 0",
        }

    t0 = time.perf_counter()
    agx_prewarm: Any = None
    agx_import_err: str | None = None
    if prewarm_fn is not None:
        if not callable(prewarm_fn):
            return {
                "ran": False,
                "backend": "agx_telemetry",
                "duration_ms": 0.0,
                "error": f"prewarm_fn is not callable: {type(prewarm_fn).__name__}",
            }
        agx_prewarm = prewarm_fn
    else:
        try:
            from fast_shared.agx_telemetry import gpu_dvfs_prewarm as _agx_prewarm

            if callable(_agx_prewarm):
                agx_prewarm = _agx_prewarm
        except ImportError as exc:
            agx_import_err = str(exc)
        except Exception as exc:
            agx_import_err = f"{type(exc).__name__}: {exc}"

    if agx_prewarm is not None:
        try:
            try:
                ok = bool(agx_prewarm(duration_ms=dur_ms))
            except TypeError as exc:
                msg = str(exc)
                if "unexpected keyword" in msg or "positional" in msg:
                    ok = bool(agx_prewarm(dur_ms))
                else:
                    raise
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return {
                "ran": ok,
                "backend": "agx_telemetry",
                "duration_ms": elapsed_ms,
                "error": None if ok else "gpu_dvfs_prewarm returned False",
            }
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return {
                "ran": False,
                "backend": "agx_telemetry",
                "duration_ms": elapsed_ms,
                "error": f"{type(exc).__name__}: {exc}",
            }

    if not _is_darwin_arm64():
        return {
            "ran": False,
            "backend": "none",
            "duration_ms": 0.0,
            "error": agx_import_err or "unsupported_platform",
        }

    ran, err = _run_mlx_dvfs_fallback(dur_ms)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "ran": ran,
        "backend": "mlx_fallback",
        "duration_ms": elapsed_ms,
        "error": err,
    }


def safe_wired_limit_bytes_from_env(env: Mapping[str, str] | None = None) -> int | None:
    """Parse positive integer byte limit from ``FAST_WORKER_SAFE_WIRED_LIMIT_BYTES``."""
    source = os.environ if env is None else env
    raw = source.get(SAFE_WIRED_LIMIT_BYTES_ENV)
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        value = int(text, 10)
    except ValueError:
        return None
    return value if value > 0 else None


_MIN_REAL_WIRED_LIMIT_BYTES: int = 1 << 20  # 1 MiB (XNU iogpu.wired_limit_mb granularity)


def _safe_finite_int(raw: Any) -> int | None:
    """Convert numeric ``raw`` to ``int``, rejecting bools, NaN/inf, and invalid types."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    if isinstance(raw, float) and not math.isfinite(raw):
        return None
    try:
        return int(raw)
    except (TypeError, ValueError, OverflowError):
        return None


def _probe_mlx_device_memory_info(mx_mod: Any | None = None) -> tuple[int, int]:
    """Lazily read ``(max_recommended_working_set_size, memory_size)`` from MLX (fail-soft)."""
    mx = mx_mod
    if mx is None:
        try:
            import mlx.core as _mx

            mx = _mx
        except Exception:
            return 0, 0
    metal_mod = getattr(mx, "metal", None)
    dev_info_fn = getattr(mx, "device_info", None)
    if not callable(dev_info_fn) and metal_mod is not None:
        dev_info_fn = getattr(metal_mod, "device_info", None)
    if not callable(dev_info_fn):
        return 0, 0
    try:
        dev_info = dev_info_fn()
    except Exception:
        return 0, 0
    if not isinstance(dev_info, Mapping):
        return 0, 0

    rec_max_bytes = 0
    dev_mem_bytes = 0
    parsed_max = _safe_finite_int(dev_info.get("max_recommended_working_set_size"))
    if parsed_max is not None and parsed_max > 0:
        rec_max_bytes = parsed_max
    parsed_mem = _safe_finite_int(dev_info.get("memory_size"))
    if parsed_mem is not None and parsed_mem > 0:
        dev_mem_bytes = parsed_mem
    return rec_max_bytes, dev_mem_bytes


def apply_worker_wired_limit_from_env(
    *,
    env: Mapping[str, str] | None = None,
    host_bytes: int | None = None,
    never_raise_existing: bool = False,
) -> int | None:
    """Apply ``FAST_WORKER_SAFE_WIRED_LIMIT_BYTES`` via ``mlx.core.set_wired_limit`` (fail-soft).

    Always clamps the applied cap to
    ``min(env_cap, recommended_safe_wired_limit_bytes(host_bytes, rec_max_bytes))``
    (falling back cleanly to ``rec_max_bytes`` when host/runtime helpers are unavailable)
    so worker env hints never exceed unified-memory-safe limits. When
    ``never_raise_existing=True``, preserves an already-active stricter Metal wired limit
    (``>= 1 MiB`` and ``< target``) instead of raising it.
    """
    requested = safe_wired_limit_bytes_from_env(env)
    if requested is None:
        return None

    try:
        import mlx.core as mx
    except Exception:
        return None

    metal_mod = getattr(mx, "metal", None)
    is_available = getattr(metal_mod, "is_available", None) if metal_mod is not None else None
    if callable(is_available):
        try:
            if not is_available():
                return None
        except Exception:
            return None

    set_wired = getattr(mx, "set_wired_limit", None)
    if not callable(set_wired) and metal_mod is not None:
        set_wired = getattr(metal_mod, "set_wired_limit", None)
    if not callable(set_wired):
        return None

    rec_max_bytes, dev_mem_bytes = _probe_mlx_device_memory_info(mx)

    eff_host_bytes = 0
    if host_bytes is not None and int(host_bytes) > 0:
        eff_host_bytes = int(host_bytes)
    elif dev_mem_bytes > 0:
        eff_host_bytes = dev_mem_bytes
    else:
        try:
            from fast_shared.hw_check import host_phys_memory_bytes

            eff_host_bytes = int(host_phys_memory_bytes(default=0))
        except Exception:
            try:
                eff_host_bytes = int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
            except Exception:
                eff_host_bytes = 0

    safe_cap = rec_max_bytes
    try:
        from fast_shared.runtime_lessons import recommended_safe_wired_limit_bytes

        safe_cap = int(recommended_safe_wired_limit_bytes(eff_host_bytes, rec_max_bytes))
    except Exception:
        safe_cap = rec_max_bytes

    target = requested
    if safe_cap > 0:
        target = min(target, safe_cap)
    if rec_max_bytes > 0:
        target = min(target, rec_max_bytes)

    if target <= 0:
        return None

    try:
        raw_prev = set_wired(target)
    except Exception:
        return None
    if never_raise_existing:
        prev = _safe_finite_int(raw_prev)
        if prev is not None and _MIN_REAL_WIRED_LIMIT_BYTES <= prev < target:
            try:
                set_wired(prev)
                return prev
            except Exception:
                return target
    return target


__all__ = [
    "DVFS_PREWARM_ENV",
    "SAFE_WIRED_LIMIT_BYTES_ENV",
    "apply_worker_wired_limit_from_env",
    "dvfs_prewarm_requested",
    "is_dvfs_prewarm_env_enabled",
    "maybe_dvfs_prewarm_from_env",
    "safe_wired_limit_bytes_from_env",
]

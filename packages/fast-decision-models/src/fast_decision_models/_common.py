"""Stdlib-only math and hardware-lock utilities shared across decision-model runners."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
from hashlib import sha256
import math
import os
from pathlib import Path
import time
from typing import Any, Iterator, Mapping, Sequence

HW_LOCK_PATH = Path("/tmp/m4_gpu_validation.lock")


def runtime_fingerprint(
    *, model_id: str, model_revision: str, backend: str, batch_size: int, template: str, **resolved: object,
) -> dict[str, object]:
    """Identify a loaded scorer using engine-resolved settings and the current host."""
    from fast_shared.hw_check import probe_host_hardware

    hardware = probe_host_hardware()
    return {
        **resolved,
        "model_id": model_id,
        "model_revision": model_revision,
        "backend": backend,
        "batch_size": batch_size,
        "template_digest": sha256(template.encode("utf-8")).hexdigest(),
        "macos_build": hardware["macos_build"],
        "mlx_version": hardware["mlx_version"],
        "mlx_enable_tf32": hardware["mlx_enable_tf32"],
        "mlx_metal_no_nax": hardware["mlx_metal_no_nax"],
        "chip_family": hardware["chip_family"],
    }


def compare_runtime_setup(
    runtime: Mapping[str, Any], setups: Sequence[tuple[Mapping[str, Any], str | None]], *, exact: bool,
) -> tuple[str | None, str | None]:
    """Return a setup refusal or an informational note from the closest declared setup."""
    def changed(expected: Mapping[str, Any]) -> list[str]:
        return [
            key for key, value in expected.items()
            if key not in runtime or type(runtime[key]) is not type(value)
            or (runtime[key] != value and (not exact or key != "macos_build"))
        ]

    def distance(row: tuple[Mapping[str, Any], str | None]) -> tuple[int, int]:
        expected, _ = row
        extra = len(runtime.keys() - expected.keys())
        return len(changed(expected)) + (0 if exact else extra), extra

    expected, required_digest = min(setups, key=distance)
    missing = sorted(expected.keys() - runtime.keys())
    if missing:
        return "missing runtime fields: " + ", ".join(missing), None
    changed_fields = changed(expected)
    for key, label in (("mlx_version", "MLX"), ("chip_family", "chip family")):
        if key in changed_fields:
            return f"{label} {runtime[key]} not verified", None
    if changed_fields:
        key = changed_fields[0]
        return f"{key} {runtime[key]} does not match the profile", None
    extra_fields = sorted(runtime.keys() - expected.keys())
    note = "unrecorded runtime fields: " + ", ".join(extra_fields) if extra_fields else None
    return (None, note) if exact else (note or required_digest, None)


@contextmanager
def acquire_hw_lock(label: str) -> Iterator[None]:
    """Serialize Apple Silicon GPU/ANE/CoreML work on `/tmp/m4_gpu_validation.lock`."""
    if os.environ.get("M4_GPU_LOCK_HELD") == "1" or os.environ.get("FAST_SILICON_CPU_ONLY") == "1":
        yield
        return
    HW_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(HW_LOCK_PATH), os.O_CREAT | os.O_RDWR, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()} {label} {time.time():.3f}\n".encode("utf-8"))
        prev = os.environ.get("M4_GPU_LOCK_HELD")
        os.environ["M4_GPU_LOCK_HELD"] = "1"
        try:
            yield
        finally:
            if prev is None:
                os.environ.pop("M4_GPU_LOCK_HELD", None)
            else:
                os.environ["M4_GPU_LOCK_HELD"] = prev
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def margin_for_cutoff(cutoff: float, *, noise_band: float = 0.0) -> float:
    """Return the largest ``margin >= 0`` keeping ``noise_band + margin < cutoff``."""
    if cutoff <= noise_band:
        return 0.0
    margin = max(0.0, math.nextafter(cutoff, 0.0) - noise_band)
    # Keep the combined width below the cutoff when the addition rounds up.
    return math.nextafter(margin, 0.0) if noise_band + margin >= cutoff else margin


def confidence_margin_for_coverage(
    distances: Sequence[float], coverage: float, *, noise_band: float = 0.0,
) -> float:
    """Include every score at the selected distance from the decision boundary."""
    cutoff = sorted(distances, reverse=True)[math.ceil(coverage * len(distances)) - 1]
    return margin_for_cutoff(cutoff, noise_band=noise_band)


def softmax_vec(logits: Sequence[float], temp: float, *, min_temp: float = 1e-5) -> list[float]:
    """Numerically stable temperature-scaled softmax returning calibrated option probabilities."""
    if not logits:
        return []
    inv_t = 1.0 / max(float(temp), min_temp)
    scaled = [float(z) * inv_t for z in logits]
    m_z = max(scaled)
    exps = [math.exp(z - m_z) for z in scaled]
    denom = sum(exps)
    return [e / denom for e in exps]


def softmax_2(z0: float, z1: float, temp: float, *, min_temp: float = 1e-5) -> tuple[float, float]:
    """Fast two-option temperature-scaled softmax returning `(P(false), P(true))`."""
    inv_t = 1.0 / max(float(temp), min_temp)
    a = float(z0) * inv_t
    b = float(z1) * inv_t
    m = a if a > b else b
    ea = math.exp(a - m)
    eb = math.exp(b - m)
    denom = ea + eb
    return ea / denom, eb / denom

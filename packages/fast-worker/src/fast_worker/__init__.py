"""fast-worker: Zero-dependency hardware-aware multi-machine job queue.

Pure Python 3.12+ standard library core (zero MLX, numpy, or fast_shared imports).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"

if TYPE_CHECKING:
    from .models import (
        ACTIVE_JOB_STATES,
        ANE_WORKLOAD_CLASSES,
        CPU_WORKLOAD_CLASSES,
        FAILED_JOB_STATES,
        GPU_WORKLOAD_CLASSES,
        NON_PAUSABLE_WORKLOAD_CLASSES,
        PROFILE_PRESETS,
        RECEIPT_SCHEMA_VERSION,
        TERMINAL_JOB_STATES,
        BurdenState,
        CoreTier,
        JobReceipt,
        JobRecord,
        JobSpec,
        JobState,
        NodeCapabilities,
        NodeConfig,
        NodeRecord,
        NodeTelemetry,
        Profile,
        QueueConfig,
        QuiesceMode,
        WorkloadClass,
        apply_profile,
    )
    from .protocol import (
        API_PREFIX,
        API_VERSION,
        DEFAULT_COORDINATOR_HOST,
        DEFAULT_COORDINATOR_PORT,
        DEFAULT_HEARTBEAT_INTERVAL_SEC,
        DEFAULT_LEASE_TTL_SEC,
        MAX_BUNDLE_BYTES,
        MAX_LOG_READ_LIMIT,
        AuthError,
        ClaimResult,
        ClusterStatus,
        ConflictError,
        CoordinatorClient,
        FastWorkerError,
        FencingAbortError,
        LeaseHeartbeatResult,
        LogChunk,
        NotFoundError,
        ValidationError,
        error_from_http,
    )
    from .scheduler import (
        AdmissionDecision,
        BoPFAgedSJFPolicy,
        JobScore,
        NodeScore,
        SchedulingPolicy,
        SelectionResult,
    )
    from .store import StateStore

_EXPORTS: dict[str, tuple[str, str]] = {
    # models
    "ACTIVE_JOB_STATES": ("models", "ACTIVE_JOB_STATES"),
    "ANE_WORKLOAD_CLASSES": ("models", "ANE_WORKLOAD_CLASSES"),
    "BurdenState": ("models", "BurdenState"),
    "CPU_WORKLOAD_CLASSES": ("models", "CPU_WORKLOAD_CLASSES"),
    "CoreTier": ("models", "CoreTier"),
    "FAILED_JOB_STATES": ("models", "FAILED_JOB_STATES"),
    "GPU_WORKLOAD_CLASSES": ("models", "GPU_WORKLOAD_CLASSES"),
    "JobReceipt": ("models", "JobReceipt"),
    "JobRecord": ("models", "JobRecord"),
    "JobSpec": ("models", "JobSpec"),
    "JobState": ("models", "JobState"),
    "NON_PAUSABLE_WORKLOAD_CLASSES": ("models", "NON_PAUSABLE_WORKLOAD_CLASSES"),
    "NodeCapabilities": ("models", "NodeCapabilities"),
    "NodeConfig": ("models", "NodeConfig"),
    "NodeRecord": ("models", "NodeRecord"),
    "NodeTelemetry": ("models", "NodeTelemetry"),
    "PROFILE_PRESETS": ("models", "PROFILE_PRESETS"),
    "Profile": ("models", "Profile"),
    "QueueConfig": ("models", "QueueConfig"),
    "QuiesceMode": ("models", "QuiesceMode"),
    "RECEIPT_SCHEMA_VERSION": ("models", "RECEIPT_SCHEMA_VERSION"),
    "TERMINAL_JOB_STATES": ("models", "TERMINAL_JOB_STATES"),
    "WorkloadClass": ("models", "WorkloadClass"),
    "apply_profile": ("models", "apply_profile"),
    # protocol
    "API_PREFIX": ("protocol", "API_PREFIX"),
    "API_VERSION": ("protocol", "API_VERSION"),
    "AuthError": ("protocol", "AuthError"),
    "ClaimResult": ("protocol", "ClaimResult"),
    "ClusterStatus": ("protocol", "ClusterStatus"),
    "ConflictError": ("protocol", "ConflictError"),
    "CoordinatorClient": ("protocol", "CoordinatorClient"),
    "DEFAULT_COORDINATOR_HOST": ("protocol", "DEFAULT_COORDINATOR_HOST"),
    "DEFAULT_COORDINATOR_PORT": ("protocol", "DEFAULT_COORDINATOR_PORT"),
    "DEFAULT_HEARTBEAT_INTERVAL_SEC": ("protocol", "DEFAULT_HEARTBEAT_INTERVAL_SEC"),
    "DEFAULT_LEASE_TTL_SEC": ("protocol", "DEFAULT_LEASE_TTL_SEC"),
    "FastWorkerError": ("protocol", "FastWorkerError"),
    "FencingAbortError": ("protocol", "FencingAbortError"),
    "LeaseHeartbeatResult": ("protocol", "LeaseHeartbeatResult"),
    "LogChunk": ("protocol", "LogChunk"),
    "MAX_BUNDLE_BYTES": ("protocol", "MAX_BUNDLE_BYTES"),
    "MAX_LOG_READ_LIMIT": ("protocol", "MAX_LOG_READ_LIMIT"),
    "NotFoundError": ("protocol", "NotFoundError"),
    "ValidationError": ("protocol", "ValidationError"),
    "error_from_http": ("protocol", "error_from_http"),
    # scheduler
    "AdmissionDecision": ("scheduler", "AdmissionDecision"),
    "BoPFAgedSJFPolicy": ("scheduler", "BoPFAgedSJFPolicy"),
    "JobScore": ("scheduler", "JobScore"),
    "NodeScore": ("scheduler", "NodeScore"),
    "SchedulingPolicy": ("scheduler", "SchedulingPolicy"),
    "SelectionResult": ("scheduler", "SelectionResult"),
    # store
    "StateStore": ("store", "StateStore"),
}

__all__ = ["__version__", *sorted(_EXPORTS.keys())]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    from importlib import import_module

    module = import_module(f".{mod_name}", __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return list(__all__)

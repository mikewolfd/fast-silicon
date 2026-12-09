"""fast-worker: Zero-dependency hardware-aware multi-machine job queue.

Pure Python 3.12+ standard library core (zero MLX, numpy, or fast_shared imports).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"

if TYPE_CHECKING:
    from .agent import (
        AgentConfig as AgentConfig,
        WorkerAgent as WorkerAgent,
    )
    from .cli import main as main
    from .client import (
        HttpCoordinatorClient as HttpCoordinatorClient,
        connect_or_autostart as connect_or_autostart,
    )
    from .coordinator import (
        CoordinatorConfig as CoordinatorConfig,
        CoordinatorServer as CoordinatorServer,
    )
    from .models import (
        ACTIVE_JOB_STATES as ACTIVE_JOB_STATES,
        ANE_WORKLOAD_CLASSES as ANE_WORKLOAD_CLASSES,
        CPU_WORKLOAD_CLASSES as CPU_WORKLOAD_CLASSES,
        FAILED_JOB_STATES as FAILED_JOB_STATES,
        GPU_WORKLOAD_CLASSES as GPU_WORKLOAD_CLASSES,
        NON_PAUSABLE_WORKLOAD_CLASSES as NON_PAUSABLE_WORKLOAD_CLASSES,
        PROFILE_PRESETS as PROFILE_PRESETS,
        RECEIPT_SCHEMA_VERSION as RECEIPT_SCHEMA_VERSION,
        TERMINAL_JOB_STATES as TERMINAL_JOB_STATES,
        BurdenState as BurdenState,
        CoreTier as CoreTier,
        JobReceipt as JobReceipt,
        JobRecord as JobRecord,
        JobSpec as JobSpec,
        JobState as JobState,
        NodeCapabilities as NodeCapabilities,
        NodeConfig as NodeConfig,
        NodeRecord as NodeRecord,
        NodeTelemetry as NodeTelemetry,
        Profile as Profile,
        QueueConfig as QueueConfig,
        QuiesceMode as QuiesceMode,
        WorkloadClass as WorkloadClass,
        apply_profile as apply_profile,
    )
    from .protocol import (
        API_PREFIX as API_PREFIX,
        API_VERSION as API_VERSION,
        DEFAULT_COORDINATOR_HOST as DEFAULT_COORDINATOR_HOST,
        DEFAULT_COORDINATOR_PORT as DEFAULT_COORDINATOR_PORT,
        DEFAULT_HEARTBEAT_INTERVAL_SEC as DEFAULT_HEARTBEAT_INTERVAL_SEC,
        DEFAULT_LEASE_TTL_SEC as DEFAULT_LEASE_TTL_SEC,
        MAX_BUNDLE_BYTES as MAX_BUNDLE_BYTES,
        MAX_LOG_READ_LIMIT as MAX_LOG_READ_LIMIT,
        AuthError as AuthError,
        ClaimResult as ClaimResult,
        ClusterStatus as ClusterStatus,
        ConflictError as ConflictError,
        CoordinatorClient as CoordinatorClient,
        FastWorkerError as FastWorkerError,
        FencingAbortError as FencingAbortError,
        LeaseHeartbeatResult as LeaseHeartbeatResult,
        LogChunk as LogChunk,
        NotFoundError as NotFoundError,
        ValidationError as ValidationError,
        error_from_http as error_from_http,
    )
    from .scheduler import (
        AdmissionDecision as AdmissionDecision,
        BoPFAgedSJFPolicy as BoPFAgedSJFPolicy,
        JobScore as JobScore,
        NodeScore as NodeScore,
        SchedulingPolicy as SchedulingPolicy,
        SelectionResult as SelectionResult,
    )
    from .store import StateStore as StateStore
    from .sync import (
        HttpBundleSyncer as HttpBundleSyncer,
        LocalCwdSyncer as LocalCwdSyncer,
    )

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
    # coordinator & client (Wave 2A)
    "CoordinatorConfig": ("coordinator", "CoordinatorConfig"),
    "CoordinatorServer": ("coordinator", "CoordinatorServer"),
    "HttpCoordinatorClient": ("client", "HttpCoordinatorClient"),
    "connect_or_autostart": ("client", "connect_or_autostart"),
    # agent (Wave 2B)
    "AgentConfig": ("agent", "AgentConfig"),
    "WorkerAgent": ("agent", "WorkerAgent"),
    # sync & cli (Wave 2C)
    "HttpBundleSyncer": ("sync", "HttpBundleSyncer"),
    "LocalCwdSyncer": ("sync", "LocalCwdSyncer"),
    "main": ("cli", "main"),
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

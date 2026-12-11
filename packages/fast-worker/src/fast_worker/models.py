"""Typed data models, profile presets, and strict validation for fast-worker.

Pure Python 3.12+ standard library only (zero MLX, numpy, or fast_shared imports).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
import hashlib
import math
from pathlib import Path
from typing import Any


class WorkloadClass(StrEnum):
    """Hardware-oriented workload classification used by PhaseGate and placement."""

    EXCLUSIVE_BENCH = "exclusive_bench"
    GPU_DECODE = "gpu_decode"
    GPU_PREFILL = "gpu_prefill"
    GPU_TRAIN = "gpu_train"
    ANE_LIGHT = "ane_light"
    ANE_HEAVY = "ane_heavy"
    CPU_COMPUTE = "cpu_compute"
    CPU_IO = "cpu_io"
    MEM_HEAVY = "mem_heavy"


class Profile(StrEnum):
    """Ergonomic job preset profiles."""

    BENCH = "bench"
    GPU = "gpu"
    CPU = "cpu"
    ANE = "ane"
    MEM_HEAVY = "mem-heavy"
    EXPRESS = "express"


class QuiesceMode(StrEnum):
    """Host quiescence requirement before/during job execution."""

    NONE = "none"
    SOFT = "soft"
    HEADROOM = "headroom"
    STRICT = "strict"


class CoreTier(StrEnum):
    """CPU cluster / QoS placement tier."""

    AUTO = "auto"
    PERF = "perf"
    UTILITY = "utility"
    EFF = "eff"
    BG = "bg"


class BurdenState(StrEnum):
    """Live machine burden classification reported by node agents."""

    IDLE = "idle"
    BUSY_MANAGED = "busy_managed"
    RESERVING_STRICT = "reserving_strict"
    CONTENDED_EXTERNAL = "contended_external"
    PRESSURED = "pressured"
    DRAINING = "draining"


class JobState(StrEnum):
    """Lifecycle states of a job in the coordinator store."""

    PENDING = "pending"
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"
    LEASE_LOST = "lease_lost"
    MEM_LIMIT_EXCEEDED = "mem_limit_exceeded"
    DEP_FAILED = "dep_failed"


GPU_WORKLOAD_CLASSES: frozenset[WorkloadClass] = frozenset(
    {
        WorkloadClass.EXCLUSIVE_BENCH,
        WorkloadClass.GPU_DECODE,
        WorkloadClass.GPU_PREFILL,
        WorkloadClass.GPU_TRAIN,
    }
)
ANE_WORKLOAD_CLASSES: frozenset[WorkloadClass] = frozenset(
    {
        WorkloadClass.ANE_LIGHT,
        WorkloadClass.ANE_HEAVY,
    }
)
CPU_WORKLOAD_CLASSES: frozenset[WorkloadClass] = frozenset(
    {
        WorkloadClass.CPU_COMPUTE,
        WorkloadClass.CPU_IO,
    }
)
MEM_WORKLOAD_CLASSES: frozenset[WorkloadClass] = frozenset(
    {
        WorkloadClass.MEM_HEAVY,
    }
)
NON_PAUSABLE_WORKLOAD_CLASSES: frozenset[WorkloadClass] = (
    GPU_WORKLOAD_CLASSES | ANE_WORKLOAD_CLASSES | MEM_WORKLOAD_CLASSES
)

TERMINAL_JOB_STATES: frozenset[JobState] = frozenset(
    {
        JobState.SUCCEEDED,
        JobState.FAILED,
        JobState.TIMED_OUT,
        JobState.CANCELLED,
        JobState.LEASE_LOST,
        JobState.MEM_LIMIT_EXCEEDED,
        JobState.DEP_FAILED,
    }
)
FAILED_JOB_STATES: frozenset[JobState] = TERMINAL_JOB_STATES - {JobState.SUCCEEDED}
ACTIVE_JOB_STATES: frozenset[JobState] = frozenset(
    {
        JobState.PENDING,
        JobState.QUEUED,
        JobState.RUNNING,
    }
)

VALID_ON_DEP_FAIL: frozenset[str] = frozenset({"cancel", "run", "continue"})
VALID_SYNC_MODES: frozenset[str] = frozenset({"none", "bundle"})
VALID_ARTIFACT_SYNC_MODES: frozenset[str] = frozenset({"http", "rsync"})
VALID_PYTHON_MODES: frozenset[str] = frozenset(
    {"auto", "inherit", "venv", "system", "uv", "none"}
)
VALID_THERMAL_STATES: frozenset[str] = frozenset(
    {"nominal", "fair", "serious", "critical"}
)
VALID_VM_PRESSURES: frozenset[str] = frozenset({"normal", "warn", "critical"})
VALID_NODE_STATUSES: frozenset[str] = frozenset({"online", "stale", "offline"})

MAX_JOB_TAGS = 32
MAX_JOB_TAG_LENGTH = 64
MAX_DEDUPE_KEY_LENGTH = 128
MAX_LAST_LOG_LINE_LENGTH = 240
MAX_OWNER_LENGTH = 64
PREEMPT_REQUEUE_EXIT_CODE = 75

RECEIPT_SCHEMA_VERSION = "fast-worker.receipt.v1"

PROFILE_PRESETS: dict[Profile, dict[str, Any]] = {
    Profile.BENCH: {
        "queue": "gpu",
        "workload_class": WorkloadClass.GPU_DECODE,
        "quiesce": QuiesceMode.HEADROOM,
        "core_tier": CoreTier.PERF,
        "cpu_cores": 1,
        "mem_gb": 8.0,
        "min_free_mem_gb": 6.0,
        "demotable": False,
        "pausable": False,
        "dvfs_prewarm_hint": True,
    },
    Profile.GPU: {
        "queue": "gpu",
        "workload_class": WorkloadClass.GPU_DECODE,
        "quiesce": QuiesceMode.SOFT,
        "core_tier": CoreTier.PERF,
        "cpu_cores": 1,
        "mem_gb": 6.0,
        "min_free_mem_gb": 4.0,
        "demotable": False,
        "pausable": False,
        "dvfs_prewarm_hint": False,
    },
    Profile.CPU: {
        "queue": "cpu",
        "workload_class": WorkloadClass.CPU_COMPUTE,
        "quiesce": QuiesceMode.NONE,
        "core_tier": CoreTier.AUTO,
        "cpu_cores": 1,
        "mem_gb": 2.0,
        "min_free_mem_gb": 2.0,
        "demotable": True,
        "pausable": False,
        "dvfs_prewarm_hint": False,
    },
    Profile.ANE: {
        "queue": "ane",
        "workload_class": WorkloadClass.ANE_LIGHT,
        "quiesce": QuiesceMode.NONE,
        "core_tier": CoreTier.AUTO,
        "cpu_cores": 1,
        "mem_gb": 1.0,
        "min_free_mem_gb": 2.0,
        "demotable": False,
        "pausable": False,
        "dvfs_prewarm_hint": False,
    },
    Profile.MEM_HEAVY: {
        "queue": "mem",
        "workload_class": WorkloadClass.MEM_HEAVY,
        "quiesce": QuiesceMode.NONE,
        "core_tier": CoreTier.AUTO,
        "cpu_cores": 2,
        "mem_gb": 6.0,
        "min_free_mem_gb": 2.0,
        "min_free_swap_mb": 2048.0,
        "demotable": False,
        "pausable": False,
        "dvfs_prewarm_hint": False,
    },
    Profile.EXPRESS: {
        "queue": "gpu",
        "workload_class": WorkloadClass.GPU_DECODE,
        "quiesce": QuiesceMode.NONE,
        "core_tier": CoreTier.PERF,
        "cpu_cores": 1,
        "est_sec": 20.0,
        "timeout_sec": 60.0,
        "mem_gb": 4.0,
        "min_free_mem_gb": 2.0,
        "demotable": False,
        "pausable": False,
        "dvfs_prewarm_hint": False,
    },
}


def _raise_validation(message: str) -> None:
    """Raise protocol.ValidationError without introducing import cycles."""
    from .protocol import ValidationError

    raise ValidationError(message)


def _is_real_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


_INT_SELECTOR_KEYS: frozenset[str] = frozenset(
    {
        "min_p_cores",
        "min_perf_cores",
        "min_cpu_cores",
        "min_gpu_cores",
        "min_ane_cores",
    }
)
_BOOL_SELECTOR_KEYS: frozenset[str] = frozenset(
    {
        "has_nax",
        "has_eff_cores",
        "uses_sme2",
    }
)


def _validate_selector_dict(field_name: str, mapping: Any) -> None:
    if not isinstance(mapping, dict):
        _raise_validation(f"{field_name} must be a dict")
    for key, val in mapping.items():
        if not isinstance(key, str):
            _raise_validation(f"{field_name} keys must be strings")
        if val is None:
            continue
        if key == "min_mem_gb":
            if not _is_real_number(val) or not math.isfinite(float(val)) or float(val) < 0.0:
                _raise_validation(
                    f"{field_name}['min_mem_gb'] must be a finite number >= 0"
                )
        elif key in _INT_SELECTOR_KEYS:
            if not _is_real_int(val) or val < 0:
                _raise_validation(f"{field_name}[{key!r}] must be an integer >= 0")
        elif key in _BOOL_SELECTOR_KEYS:
            if not isinstance(val, bool):
                _raise_validation(f"{field_name}[{key!r}] must be a boolean")


def _parse_strict_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    _raise_validation(f"{field_name} must be a boolean, got {value!r}")
    raise AssertionError("unreachable")  # pragma: no cover


def _parse_float(
    value: Any,
    field_name: str,
    *,
    allow_none: bool = False,
    none_default: float | None = None,
) -> float | None:
    if value is None:
        if allow_none:
            return None
        if none_default is not None:
            return none_default
        _raise_validation(f"{field_name} must be a finite number, got None")
    if isinstance(value, bool):
        _raise_validation(f"{field_name} must be a finite number, got boolean {value!r}")
    try:
        result = float(value)
    except (TypeError, ValueError):
        _raise_validation(f"{field_name} must be a valid number, got {value!r}")
        raise AssertionError("unreachable")  # pragma: no cover
    if not math.isfinite(result):
        _raise_validation(f"{field_name} must be a finite number, got {value!r}")
    return result


def _parse_int(
    value: Any,
    field_name: str,
    *,
    allow_none: bool = False,
    none_default: int | None = None,
) -> int | None:
    if value is None:
        if allow_none:
            return None
        if none_default is not None:
            return none_default
        _raise_validation(f"{field_name} must be an integer, got None")
    if isinstance(value, bool):
        _raise_validation(f"{field_name} must be an integer, got boolean {value!r}")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            _raise_validation(f"{field_name} must be an integer, got {value!r}")
        return int(value)
    try:
        return int(value)
    except (TypeError, ValueError):
        _raise_validation(f"{field_name} must be a valid integer, got {value!r}")
        raise AssertionError("unreachable")  # pragma: no cover


def _parse_list(value: Any, field_name: str) -> list[Any]:
    if not isinstance(value, (list, tuple)):
        _raise_validation(f"{field_name} must be a list, got {type(value).__name__}")
    return list(value)


def _coerce_enum_soft[E: StrEnum](enum_cls: type[E], value: Any) -> Any:
    """Convert valid string values to enum_cls; preserve invalid values for validate()."""
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        try:
            return enum_cls(value)
        except ValueError:
            return value
    return value


def _infer_workload_class_from_queue(queue: str) -> WorkloadClass:
    q = queue.strip().lower()
    if q == "cpu" or q.startswith("cpu"):
        return WorkloadClass.CPU_COMPUTE
    if q == "ane" or q.startswith("ane"):
        return WorkloadClass.ANE_LIGHT
    if q == "mem" or q.startswith("mem"):
        return WorkloadClass.MEM_HEAVY
    if q == "bench" or q.startswith("bench"):
        return WorkloadClass.EXCLUSIVE_BENCH
    return WorkloadClass.GPU_DECODE


def _infer_queue_from_workload_class(workload_class: Any) -> str:
    if workload_class in CPU_WORKLOAD_CLASSES:
        return "cpu"
    if workload_class in ANE_WORKLOAD_CLASSES:
        return "ane"
    if workload_class in MEM_WORKLOAD_CLASSES:
        return "mem"
    return "gpu"


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


_HOST_SUFFIXES: tuple[str, ...] = (".local", ".lan", ".home", ".internal", ".arpa", ".localdomain")


def sanitize_owner(raw: str | None) -> str:
    """Sanitize a job/session owner identifier so hostnames, paths, and control chars are never persisted (fs-yard)."""
    if not isinstance(raw, str):
        return ""
    cleaned = raw.strip()
    if not cleaned:
        return ""
    # Reject filesystem paths outright so home directories/usernames never leak via path basenames.
    if cleaned.startswith(("~", "/", "\\")) or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        return ""
    # Strip host part from user@host style strings.
    if "@" in cleaned:
        cleaned = cleaned.split("@", 1)[0].strip()
    low = cleaned.lower()
    for suf in _HOST_SUFFIXES:
        if low.endswith(suf):
            cleaned = cleaned[: -len(suf)]
            low = cleaned.lower()
    # Keep strictly safe slug characters [A-Za-z0-9_:-] (no dots/hostnames/spaces/control chars).
    out_chars: list[str] = []
    for ch in cleaned:
        if ch.isalnum() or ch in ("_", "-", ":"):
            out_chars.append(ch)
        elif ch in (" ", "."):
            out_chars.append("-")
    result = "".join(out_chars).strip("-_:")
    if len(result) > MAX_OWNER_LENGTH:
        result = result[:MAX_OWNER_LENGTH].rstrip("-_:")
    return result


def sanitize_log_line(
    line: str | None,
    *,
    max_len: int = MAX_LAST_LOG_LINE_LENGTH,
) -> str | None:
    """Strip ANSI/control characters and bound a live log preview line to ``max_len``."""
    if line is None:
        return None
    out: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        # Strip ANSI CSI escape sequences (\x1b[...<final byte 0x40..0x7e>).
        if ch == "\x1b" and i + 1 < n and line[i + 1] == "[":
            i += 2
            while i < n and not (0x40 <= ord(line[i]) <= 0x7E):
                i += 1
            if i < n:
                i += 1
            continue
        code = ord(ch)
        if ch in ("\r", "\n", "\t"):
            out.append(" ")
        elif code < 32 or code == 127 or (0x80 <= code <= 0x9F):
            pass
        else:
            out.append(ch)
        i += 1
    cleaned = " ".join("".join(out).split())
    if len(cleaned) > max_len:
        return cleaned[:max_len]
    return cleaned


def effective_wall_timeout_sec(job_or_spec: JobSpec | JobRecord) -> float | None:
    """Resolve effective wall-clock timeout for a JobSpec or JobRecord.

    Returns explicit ``timeout_sec`` when set, ``None`` when ``unbounded`` is True,
    or ``max(3.0 * float(est_sec), float(est_sec) + 600.0)`` otherwise.
    """
    spec = job_or_spec.spec if isinstance(job_or_spec, JobRecord) else job_or_spec
    if spec.timeout_sec is not None:
        return float(spec.timeout_sec)
    if spec.unbounded:
        return None
    est = max(0.0, float(spec.est_sec))
    return max(3.0 * est, est + 600.0)


def apply_profile(
    profile: Profile | str,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a JobSpec keyword dictionary from a named profile and explicit overrides.

    Keys in ``overrides`` whose value is ``None`` do not clobber non-None profile
    defaults (useful when forwarding parsed CLI flags), while explicit non-None
    values always override the preset.
    """
    try:
        prof = profile if isinstance(profile, Profile) else Profile(str(profile))
    except ValueError:
        valid = ", ".join(p.value for p in Profile)
        _raise_validation(f"invalid profile {profile!r}; expected one of: {valid}")
        raise  # pragma: no cover

    merged: dict[str, Any] = dict(PROFILE_PRESETS[prof])
    explicit_wc = overrides.get("workload_class") if overrides else None
    if overrides:
        for key, value in overrides.items():
            if value is None and key in merged:
                continue
            merged[key] = value
    if prof == Profile.BENCH:
        if explicit_wc is None and merged["quiesce"] == QuiesceMode.STRICT:
            merged["workload_class"] = WorkloadClass.EXCLUSIVE_BENCH
        elif explicit_wc == WorkloadClass.EXCLUSIVE_BENCH and overrides.get("quiesce") is None:
            merged["quiesce"] = QuiesceMode.STRICT
    return merged


@dataclass
class JobSpec:
    """Immutable-at-execution specification of a submitted job and its knobs."""

    cmd: list[str]
    cwd: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    label: str = ""
    group: str = ""
    owner: str = ""
    queue: str = ""
    workload_class: WorkloadClass | str | None = None
    priority: int = 0
    est_sec: float = 120.0
    max_wait_sec: float | None = None
    max_strict_wait_sec: float | None = None
    max_jumps: int = 4
    timeout_sec: float | None = None
    kill_grace_sec: float = 15.0
    cpu_cores: int = 1
    cpu_threads: int | None = None
    core_tier: CoreTier | str = CoreTier.AUTO
    pin_cores: list[int] | None = None
    mem_gb: float = 2.0
    mem_limit_gb: float | None = None
    min_free_mem_gb: float = 4.0
    quiesce: QuiesceMode | str | None = None
    demotable: bool | None = None
    pausable: bool = False
    preemptible: bool = False
    dvfs_prewarm_hint: bool = False
    require: dict[str, Any] = field(default_factory=dict)
    prefer: dict[str, Any] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)
    on_dep_fail: str = "cancel"
    retries: int = 0
    retry_backoff_sec: float = 5.0
    retry_on_lease_loss: bool = False
    rerun_on_contention: int = 0
    sync_mode: str = "none"
    bundle_id: str | None = None
    artifacts: list[str] = field(default_factory=list)
    python_mode: str = "auto"
    tags: tuple[str, ...] = ()
    dedupe_key: str | None = None
    unbounded: bool = False
    stall_timeout_sec: float | None = None
    preflight_cmd: str | None = None
    min_free_swap_mb: float = 0.0
    cow_overlay: bool = False
    artifact_sync_mode: str = "http"
    est_sec_auto: bool = False

    def __post_init__(self) -> None:
        if self.workload_class is None:
            if isinstance(self.queue, str) and self.queue.strip():
                self.workload_class = _infer_workload_class_from_queue(self.queue)
            else:
                self.workload_class = WorkloadClass.GPU_DECODE
        else:
            self.workload_class = _coerce_enum_soft(WorkloadClass, self.workload_class)

        if not isinstance(self.queue, str) or not self.queue.strip():
            if isinstance(self.queue, str):
                self.queue = _infer_queue_from_workload_class(self.workload_class)

        if self.quiesce is None:
            self.quiesce = (
                QuiesceMode.STRICT
                if self.workload_class == WorkloadClass.EXCLUSIVE_BENCH
                else QuiesceMode.NONE
            )
        else:
            self.quiesce = _coerce_enum_soft(QuiesceMode, self.quiesce)

        self.core_tier = _coerce_enum_soft(CoreTier, self.core_tier)

        if self.demotable is None:
            self.demotable = self.workload_class in CPU_WORKLOAD_CLASSES

        if self.cpu_threads is None and _is_real_int(self.cpu_cores):
            self.cpu_threads = max(0, self.cpu_cores)

        # Account for the actual thread budget even if only --cpu-threads was supplied.
        if (
            self.quiesce == QuiesceMode.HEADROOM
            and _is_real_int(self.cpu_cores)
            and self.cpu_cores >= 0
            and _is_real_int(self.cpu_threads)
        ):
            self.cpu_cores = max(1, self.cpu_cores, self.cpu_threads)

        if (
            self.max_wait_sec is None
            and _is_real_number(self.est_sec)
            and math.isfinite(float(self.est_sec))
            and float(self.est_sec) >= 0.0
        ):
            self.max_wait_sec = max(1800.0, 3.0 * max(1.0, float(self.est_sec)))

        if isinstance(self.tags, (list, tuple)) and all(
            isinstance(t, str) for t in self.tags
        ):
            seen_tags: dict[str, None] = {}
            for raw_tag in self.tags:
                cleaned_tag = raw_tag.strip()
                if cleaned_tag:
                    seen_tags[cleaned_tag] = None
            self.tags = tuple(seen_tags.keys())

        if isinstance(self.dedupe_key, str):
            cleaned_key = self.dedupe_key.strip()
            self.dedupe_key = cleaned_key if cleaned_key else None

        if isinstance(self.owner, str) and self.owner:
            # Keep raw invalid path/control strings intact only if explicitly invalid? No, sanitize safely.
            self.owner = sanitize_owner(self.owner)

    @property
    def effective_est_sec(self) -> float:
        """Floored estimate (>= 1.0s) used in hyperbolic Aged-SJF scoring."""
        return max(1.0, float(self.est_sec))

    @property
    def effective_max_wait_sec(self) -> float:
        """Resolved maximum wait threshold for BoPF anti-starvation promotion."""
        if self.max_wait_sec is not None:
            return float(self.max_wait_sec)
        return max(1800.0, 3.0 * self.effective_est_sec)

    @classmethod
    def from_profile(
        cls,
        profile: Profile | str,
        cmd: list[str],
        **overrides: Any,
    ) -> JobSpec:
        """Construct and validate a JobSpec from a preset profile and overrides."""
        merged = apply_profile(profile, overrides)
        merged["cmd"] = list(cmd)
        spec = cls(**merged)
        spec.validate()
        return spec

    def validate(self) -> None:
        """Strictly validate all JobSpec fields and hardware invariants."""
        if not isinstance(self.cmd, list) or len(self.cmd) == 0:
            _raise_validation("cmd must be a non-empty list of strings")
        for idx, arg in enumerate(self.cmd):
            if not isinstance(arg, str):
                _raise_validation(f"cmd[{idx}] must be a string")
        if not self.cmd[0].strip():
            _raise_validation("cmd[0] must be a non-empty executable string")

        if self.cwd is not None and (not isinstance(self.cwd, str) or not self.cwd.strip()):
            _raise_validation("cwd must be a non-empty string or None")

        if not isinstance(self.env, dict):
            _raise_validation("env must be a dict[str, str]")
        for k, v in self.env.items():
            if not isinstance(k, str) or not isinstance(v, str):
                _raise_validation("env keys and values must be strings")

        if not isinstance(self.label, str):
            _raise_validation("label must be a string")
        if not isinstance(self.group, str):
            _raise_validation("group must be a string")
        if not isinstance(self.owner, str):
            _raise_validation("owner must be a string")
        if len(self.owner) > MAX_OWNER_LENGTH or _has_control_chars(self.owner) or "/" in self.owner or "\\" in self.owner:
            _raise_validation("owner must be a sanitized identifier without paths or control characters")

        if not isinstance(self.queue, str) or not self.queue.strip():
            _raise_validation("queue must be a non-empty string")

        if not isinstance(self.workload_class, WorkloadClass):
            valid = ", ".join(w.value for w in WorkloadClass)
            _raise_validation(
                f"invalid workload_class {self.workload_class!r}; expected one of: {valid}"
            )

        if not isinstance(self.quiesce, QuiesceMode):
            valid = ", ".join(q.value for q in QuiesceMode)
            _raise_validation(
                f"invalid quiesce {self.quiesce!r}; expected one of: {valid}"
            )

        if not isinstance(self.core_tier, CoreTier):
            valid = ", ".join(t.value for t in CoreTier)
            _raise_validation(
                f"invalid core_tier {self.core_tier!r}; expected one of: {valid}"
            )

        if not _is_real_int(self.priority):
            _raise_validation("priority must be an integer")

        if not _is_real_number(self.est_sec) or not math.isfinite(float(self.est_sec)):
            _raise_validation("est_sec must be a finite number >= 0")
        if float(self.est_sec) < 0.0:
            _raise_validation("est_sec must be >= 0")

        if self.max_wait_sec is not None:
            if not _is_real_number(self.max_wait_sec) or not math.isfinite(
                float(self.max_wait_sec)
            ):
                _raise_validation("max_wait_sec must be a finite number >= 0")
            if float(self.max_wait_sec) < 0.0:
                _raise_validation("max_wait_sec must be >= 0")

        if self.max_strict_wait_sec is not None:
            if not _is_real_number(self.max_strict_wait_sec) or not math.isfinite(
                float(self.max_strict_wait_sec)
            ):
                _raise_validation("max_strict_wait_sec must be a finite number >= 0")
            if float(self.max_strict_wait_sec) < 0.0:
                _raise_validation("max_strict_wait_sec must be >= 0")

        if not _is_real_int(self.max_jumps) or self.max_jumps < 0:
            _raise_validation("max_jumps must be an integer >= 0")

        if self.timeout_sec is not None:
            if not _is_real_number(self.timeout_sec) or not math.isfinite(
                float(self.timeout_sec)
            ):
                _raise_validation("timeout_sec must be a finite number > 0")
            if float(self.timeout_sec) <= 0.0:
                _raise_validation("timeout_sec must be > 0")

        if not _is_real_number(self.kill_grace_sec) or not math.isfinite(
            float(self.kill_grace_sec)
        ):
            _raise_validation("kill_grace_sec must be a finite number >= 0")
        if float(self.kill_grace_sec) < 0.0:
            _raise_validation("kill_grace_sec must be >= 0")

        if not _is_real_int(self.cpu_cores) or self.cpu_cores < 0:
            _raise_validation("cpu_cores must be an integer >= 0")

        if self.cpu_threads is not None:
            if not _is_real_int(self.cpu_threads) or self.cpu_threads < 0:
                _raise_validation("cpu_threads must be an integer >= 0")

        if self.pin_cores is not None:
            if not isinstance(self.pin_cores, list) or not all(
                _is_real_int(c) and c >= 0 for c in self.pin_cores
            ):
                _raise_validation("pin_cores must be a list of non-negative integers or None")

        if not _is_real_number(self.mem_gb) or not math.isfinite(float(self.mem_gb)):
            _raise_validation("mem_gb must be a finite number >= 0")
        if float(self.mem_gb) < 0.0:
            _raise_validation("mem_gb must be >= 0")

        if self.mem_limit_gb is not None:
            if not _is_real_number(self.mem_limit_gb) or not math.isfinite(
                float(self.mem_limit_gb)
            ):
                _raise_validation("mem_limit_gb must be a finite number > 0")
            if float(self.mem_limit_gb) <= 0.0:
                _raise_validation("mem_limit_gb must be > 0")

        if not _is_real_number(self.min_free_mem_gb) or not math.isfinite(
            float(self.min_free_mem_gb)
        ):
            _raise_validation("min_free_mem_gb must be a finite number >= 0")
        if float(self.min_free_mem_gb) < 0.0:
            _raise_validation("min_free_mem_gb must be >= 0")

        if not isinstance(self.demotable, bool):
            _raise_validation("demotable must be a boolean")
        if not isinstance(self.pausable, bool):
            _raise_validation("pausable must be a boolean")
        if not isinstance(self.preemptible, bool):
            _raise_validation("preemptible must be a boolean")
        if (
            self.quiesce == QuiesceMode.HEADROOM
            and self.workload_class == WorkloadClass.EXCLUSIVE_BENCH
        ):
            _raise_validation("exclusive_bench requires strict admission; omit --class with --quiesce headroom")
        if self.preemptible and (
            self.workload_class == WorkloadClass.EXCLUSIVE_BENCH
            or self.quiesce == QuiesceMode.STRICT
        ):
            _raise_validation(
                "preemptible=True is forbidden for strict/exclusive_bench workloads "
                "(strict benchmarks are non-preemptible by default)"
            )
        if not isinstance(self.dvfs_prewarm_hint, bool):
            _raise_validation("dvfs_prewarm_hint must be a boolean")

        # Hard safety invariant (P1-2): SIGSTOP/SIGCONT is forbidden on GPU/ANE/bench
        # workloads because suspended Metal/ANE/flock processes retain wired heaps and locks.
        if self.pausable and self.workload_class in NON_PAUSABLE_WORKLOAD_CLASSES:
            _raise_validation(
                f"pausable=True is forbidden for workload_class={self.workload_class.value!r}; "
                "only cpu_compute and cpu_io workloads may opt into SIGSTOP pausing"
            )

        _validate_selector_dict("require", self.require)
        _validate_selector_dict("prefer", self.prefer)

        if not isinstance(self.depends_on, list) or not all(
            isinstance(d, str) and d.strip() for d in self.depends_on
        ):
            _raise_validation("depends_on must be a list of non-empty job ID strings")

        if self.on_dep_fail not in VALID_ON_DEP_FAIL:
            valid = ", ".join(sorted(VALID_ON_DEP_FAIL))
            _raise_validation(
                f"invalid on_dep_fail {self.on_dep_fail!r}; expected one of: {valid}"
            )

        if not _is_real_int(self.retries) or self.retries < 0:
            _raise_validation("retries must be an integer >= 0")

        if not _is_real_number(self.retry_backoff_sec) or not math.isfinite(
            float(self.retry_backoff_sec)
        ):
            _raise_validation("retry_backoff_sec must be a finite number >= 0")
        if float(self.retry_backoff_sec) < 0.0:
            _raise_validation("retry_backoff_sec must be >= 0")

        if not isinstance(self.retry_on_lease_loss, bool):
            _raise_validation("retry_on_lease_loss must be a boolean")

        if not _is_real_int(self.rerun_on_contention) or self.rerun_on_contention < 0:
            _raise_validation("rerun_on_contention must be an integer >= 0")

        if self.sync_mode not in VALID_SYNC_MODES:
            valid = ", ".join(sorted(VALID_SYNC_MODES))
            _raise_validation(
                f"invalid sync_mode {self.sync_mode!r}; expected one of: {valid}"
            )

        if self.bundle_id is not None and (
            not isinstance(self.bundle_id, str) or not self.bundle_id.strip()
        ):
            _raise_validation("bundle_id must be a non-empty string or None")

        if not isinstance(self.artifacts, list) or not all(
            isinstance(a, str) and a.strip() for a in self.artifacts
        ):
            _raise_validation("artifacts must be a list of non-empty path/glob strings")

        if self.python_mode not in VALID_PYTHON_MODES:
            valid = ", ".join(sorted(VALID_PYTHON_MODES))
            _raise_validation(
                f"invalid python_mode {self.python_mode!r}; expected one of: {valid}"
            )

        if not isinstance(self.tags, (tuple, list)):
            _raise_validation("tags must be a tuple or list of strings")
        if len(self.tags) > MAX_JOB_TAGS:
            _raise_validation(f"tags count must be <= {MAX_JOB_TAGS}, got {len(self.tags)}")
        for idx, tag in enumerate(self.tags):
            if not isinstance(tag, str) or not tag.strip():
                _raise_validation(f"tags[{idx}] must be a non-empty string")
            if len(tag) > MAX_JOB_TAG_LENGTH:
                _raise_validation(
                    f"tags[{idx}] exceeds maximum length {MAX_JOB_TAG_LENGTH}"
                )
            if _has_control_chars(tag):
                _raise_validation(f"tags[{idx}] must not contain control characters")

        if self.dedupe_key is not None:
            if not isinstance(self.dedupe_key, str) or not self.dedupe_key.strip():
                _raise_validation("dedupe_key must be a non-empty string or None")
            if len(self.dedupe_key) > MAX_DEDUPE_KEY_LENGTH:
                _raise_validation(
                    f"dedupe_key exceeds maximum length {MAX_DEDUPE_KEY_LENGTH}"
                )
            if _has_control_chars(self.dedupe_key):
                _raise_validation("dedupe_key must not contain control characters")

        if not isinstance(self.unbounded, bool):
            _raise_validation("unbounded must be a boolean")

        if self.stall_timeout_sec is not None:
            if not _is_real_number(self.stall_timeout_sec) or not math.isfinite(
                float(self.stall_timeout_sec)
            ):
                _raise_validation("stall_timeout_sec must be a finite number > 0")
            if float(self.stall_timeout_sec) <= 0.0:
                _raise_validation("stall_timeout_sec must be > 0")

        if self.preflight_cmd is not None:
            if not isinstance(self.preflight_cmd, str) or not self.preflight_cmd.strip():
                _raise_validation("preflight_cmd must be a non-empty string or None")
            if "\x00" in self.preflight_cmd:
                _raise_validation("preflight_cmd must not contain NUL bytes")

        if not _is_real_number(self.min_free_swap_mb) or not math.isfinite(
            float(self.min_free_swap_mb)
        ):
            _raise_validation("min_free_swap_mb must be a finite number >= 0")
        if float(self.min_free_swap_mb) < 0.0:
            _raise_validation("min_free_swap_mb must be >= 0")

        if not isinstance(self.cow_overlay, bool):
            _raise_validation("cow_overlay must be a boolean")

        if self.artifact_sync_mode not in VALID_ARTIFACT_SYNC_MODES:
            valid = ", ".join(sorted(VALID_ARTIFACT_SYNC_MODES))
            _raise_validation(
                f"invalid artifact_sync_mode {self.artifact_sync_mode!r}; expected one of: {valid}"
            )

        if not isinstance(self.est_sec_auto, bool):
            _raise_validation("est_sec_auto must be a boolean")

    def to_dict(self) -> dict[str, Any]:
        return {
            "cmd": list(self.cmd),
            "cwd": self.cwd,
            "env": dict(self.env),
            "label": self.label,
            "group": self.group,
            "owner": self.owner,
            "queue": self.queue,
            "workload_class": str(self.workload_class),
            "priority": self.priority,
            "est_sec": float(self.est_sec) if _is_real_number(self.est_sec) else self.est_sec,
            "max_wait_sec": (
                float(self.max_wait_sec)
                if self.max_wait_sec is not None and _is_real_number(self.max_wait_sec)
                else self.max_wait_sec
            ),
            "max_jumps": self.max_jumps,
            "timeout_sec": (
                float(self.timeout_sec)
                if self.timeout_sec is not None and _is_real_number(self.timeout_sec)
                else self.timeout_sec
            ),
            "kill_grace_sec": float(self.kill_grace_sec),
            "cpu_cores": self.cpu_cores,
            "cpu_threads": self.cpu_threads,
            "core_tier": str(self.core_tier),
            "pin_cores": list(self.pin_cores) if self.pin_cores is not None else None,
            "mem_gb": float(self.mem_gb),
            "mem_limit_gb": (
                float(self.mem_limit_gb) if self.mem_limit_gb is not None else None
            ),
            "min_free_mem_gb": float(self.min_free_mem_gb),
            "quiesce": str(self.quiesce),
            "demotable": self.demotable,
            "pausable": self.pausable,
            "preemptible": bool(self.preemptible),
            "dvfs_prewarm_hint": self.dvfs_prewarm_hint,
            "require": dict(self.require),
            "prefer": dict(self.prefer),
            "depends_on": list(self.depends_on),
            "on_dep_fail": self.on_dep_fail,
            "retries": self.retries,
            "retry_backoff_sec": float(self.retry_backoff_sec),
            "retry_on_lease_loss": self.retry_on_lease_loss,
            "rerun_on_contention": int(self.rerun_on_contention),
            "sync_mode": self.sync_mode,
            "bundle_id": self.bundle_id,
            "artifacts": list(self.artifacts),
            "python_mode": self.python_mode,
            "tags": list(self.tags),
            "dedupe_key": self.dedupe_key,
            "unbounded": self.unbounded,
            "stall_timeout_sec": (
                float(self.stall_timeout_sec)
                if self.stall_timeout_sec is not None
                and _is_real_number(self.stall_timeout_sec)
                else self.stall_timeout_sec
            ),
            "preflight_cmd": self.preflight_cmd,
            "min_free_swap_mb": float(self.min_free_swap_mb),
            "cow_overlay": self.cow_overlay,
            "artifact_sync_mode": self.artifact_sync_mode,
            "est_sec_auto": self.est_sec_auto,
            "max_strict_wait_sec": (
                float(self.max_strict_wait_sec)
                if self.max_strict_wait_sec is not None
                and _is_real_number(self.max_strict_wait_sec)
                else self.max_strict_wait_sec
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> JobSpec:
        if not isinstance(data, Mapping):
            _raise_validation("JobSpec payload must be a mapping")
        if "cmd" not in data:
            _raise_validation("JobSpec payload missing required field 'cmd'")
        raw_cmd = data["cmd"]
        cmd = list(raw_cmd) if isinstance(raw_cmd, (list, tuple)) else raw_cmd
        raw_pin = data.get("pin_cores")
        pin_cores = list(raw_pin) if isinstance(raw_pin, (list, tuple)) else raw_pin
        raw_deps = data.get("depends_on", [])
        deps = list(raw_deps) if isinstance(raw_deps, (list, tuple)) else raw_deps
        raw_artifacts = data.get("artifacts", [])
        artifacts = (
            list(raw_artifacts)
            if isinstance(raw_artifacts, (list, tuple))
            else raw_artifacts
        )
        raw_tags = data.get("tags", ())
        tags: Any = (
            tuple(raw_tags)
            if isinstance(raw_tags, (list, tuple))
            else raw_tags
        )
        return cls(
            cmd=cmd,
            cwd=data.get("cwd"),
            env=dict(data["env"]) if isinstance(data.get("env"), Mapping) else data.get("env", {}),
            label=data.get("label", ""),
            group=data.get("group", ""),
            owner=data.get("owner", ""),
            queue=data.get("queue", ""),
            workload_class=data.get("workload_class"),
            priority=data.get("priority", 0),
            est_sec=data.get("est_sec", 120.0),
            max_wait_sec=data.get("max_wait_sec"),
            max_strict_wait_sec=data.get("max_strict_wait_sec"),
            max_jumps=data.get("max_jumps", 4),
            timeout_sec=data.get("timeout_sec"),
            kill_grace_sec=data.get("kill_grace_sec", 15.0),
            cpu_cores=data.get("cpu_cores", 1),
            cpu_threads=data.get("cpu_threads"),
            core_tier=data.get("core_tier", CoreTier.AUTO),
            pin_cores=pin_cores,
            mem_gb=data.get("mem_gb", 2.0),
            mem_limit_gb=data.get("mem_limit_gb"),
            min_free_mem_gb=data.get("min_free_mem_gb", 4.0),
            quiesce=data.get("quiesce"),
            demotable=data.get("demotable"),
            pausable=data.get("pausable", False),
            preemptible=data.get("preemptible", False),
            dvfs_prewarm_hint=data.get("dvfs_prewarm_hint", False),
            require=(
                dict(data["require"])
                if isinstance(data.get("require"), Mapping)
                else data.get("require", {})
            ),
            prefer=(
                dict(data["prefer"])
                if isinstance(data.get("prefer"), Mapping)
                else data.get("prefer", {})
            ),
            depends_on=deps,
            on_dep_fail=data.get("on_dep_fail", "cancel"),
            retries=data.get("retries", 0),
            retry_backoff_sec=data.get("retry_backoff_sec", 5.0),
            retry_on_lease_loss=data.get("retry_on_lease_loss", False),
            rerun_on_contention=data.get("rerun_on_contention", 0),
            sync_mode=data.get("sync_mode", "none"),
            bundle_id=data.get("bundle_id"),
            artifacts=artifacts,
            python_mode=data.get("python_mode", "auto"),
            tags=tags,
            dedupe_key=data.get("dedupe_key"),
            unbounded=data.get("unbounded", False),
            stall_timeout_sec=data.get("stall_timeout_sec"),
            preflight_cmd=data.get("preflight_cmd"),
            min_free_swap_mb=data.get("min_free_swap_mb", 0.0),
            cow_overlay=data.get("cow_overlay", False),
            artifact_sync_mode=data.get("artifact_sync_mode", "http"),
            est_sec_auto=data.get("est_sec_auto", False),
        )


@dataclass
class JobRecord:
    """Persisted coordinator job record combining JobSpec with runtime lease state."""

    job_id: str
    spec: JobSpec
    state: JobState = JobState.QUEUED
    created_at: float = 0.0
    enqueued_at: float = 0.0
    started_at: float | None = None
    finished_at: float | None = None
    not_before: float | None = None
    node_id: str | None = None
    fencing_token: int = 0
    lease_expires_at: float | None = None
    cancel_requested: bool = False
    attempts: int = 0
    jumps_suffered: int = 0
    exit_code: int | None = None
    failure_reason: str | None = None
    receipt: dict[str, Any] | None = None
    artifact_ids: list[str] = field(default_factory=list)
    last_output_at: float | None = None
    last_log_line: str | None = None
    phase: str | None = None
    paused_since: float | None = None
    paused_sec: float = 0.0
    paused_count: int = 0
    last_probe_at: float | None = None
    contended_midrun: bool = False
    prior_receipts: list[dict[str, Any]] = field(default_factory=list)
    preempt_requested: bool = False
    preempted_by: str | None = None

    def __post_init__(self) -> None:
        self.state = _coerce_enum_soft(JobState, self.state)
        if self.last_log_line is not None and isinstance(self.last_log_line, str):
            self.last_log_line = sanitize_log_line(self.last_log_line)

    # Ergonomic read-only delegations to JobSpec fields so scheduler/CLI/agent
    # can reference either job.spec.<field> or job.<field>.
    @property
    def cmd(self) -> list[str]:
        return self.spec.cmd

    @property
    def cwd(self) -> str | None:
        return self.spec.cwd

    @property
    def env(self) -> dict[str, str]:
        return self.spec.env

    @property
    def label(self) -> str:
        return self.spec.label

    @property
    def group(self) -> str:
        return self.spec.group

    @property
    def owner(self) -> str:
        return self.spec.owner

    @property
    def queue(self) -> str:
        return self.spec.queue

    @property
    def workload_class(self) -> WorkloadClass:
        assert isinstance(self.spec.workload_class, WorkloadClass)
        return self.spec.workload_class

    @property
    def priority(self) -> int:
        return self.spec.priority

    @property
    def est_sec(self) -> float:
        return float(self.spec.est_sec)

    @property
    def effective_est_sec(self) -> float:
        return self.spec.effective_est_sec

    @property
    def max_wait_sec(self) -> float:
        return self.spec.effective_max_wait_sec

    @property
    def max_strict_wait_sec(self) -> float | None:
        return self.spec.max_strict_wait_sec

    @property
    def max_jumps(self) -> int:
        return self.spec.max_jumps

    @property
    def timeout_sec(self) -> float | None:
        return self.spec.timeout_sec

    @property
    def kill_grace_sec(self) -> float:
        return self.spec.kill_grace_sec

    @property
    def cpu_cores(self) -> int:
        return self.spec.cpu_cores

    @property
    def cpu_threads(self) -> int | None:
        return self.spec.cpu_threads

    @property
    def core_tier(self) -> CoreTier:
        assert isinstance(self.spec.core_tier, CoreTier)
        return self.spec.core_tier

    @property
    def pin_cores(self) -> list[int] | None:
        return self.spec.pin_cores

    @property
    def mem_gb(self) -> float:
        return float(self.spec.mem_gb)

    @property
    def mem_limit_gb(self) -> float | None:
        return self.spec.mem_limit_gb

    @property
    def min_free_mem_gb(self) -> float:
        return float(self.spec.min_free_mem_gb)

    @property
    def quiesce(self) -> QuiesceMode:
        assert isinstance(self.spec.quiesce, QuiesceMode)
        return self.spec.quiesce

    @property
    def demotable(self) -> bool:
        return bool(self.spec.demotable)

    @property
    def pausable(self) -> bool:
        return bool(self.spec.pausable)

    @property
    def preemptible(self) -> bool:
        return bool(self.spec.preemptible)

    @property
    def dvfs_prewarm_hint(self) -> bool:
        return bool(self.spec.dvfs_prewarm_hint)

    @property
    def require(self) -> dict[str, Any]:
        return self.spec.require

    @property
    def prefer(self) -> dict[str, Any]:
        return self.spec.prefer

    @property
    def depends_on(self) -> list[str]:
        return self.spec.depends_on

    @property
    def on_dep_fail(self) -> str:
        return self.spec.on_dep_fail

    @property
    def retries(self) -> int:
        return self.spec.retries

    @property
    def retry_backoff_sec(self) -> float:
        return self.spec.retry_backoff_sec

    @property
    def retry_on_lease_loss(self) -> bool:
        return self.spec.retry_on_lease_loss

    @property
    def rerun_on_contention(self) -> int:
        return int(self.spec.rerun_on_contention)

    @property
    def sync_mode(self) -> str:
        return self.spec.sync_mode

    @property
    def bundle_id(self) -> str | None:
        return self.spec.bundle_id

    @property
    def artifacts(self) -> list[str]:
        return self.spec.artifacts

    @property
    def python_mode(self) -> str:
        return self.spec.python_mode

    @property
    def tags(self) -> tuple[str, ...]:
        return self.spec.tags

    @property
    def dedupe_key(self) -> str | None:
        return self.spec.dedupe_key

    @property
    def unbounded(self) -> bool:
        return bool(self.spec.unbounded)

    @property
    def stall_timeout_sec(self) -> float | None:
        return self.spec.stall_timeout_sec

    @property
    def preflight_cmd(self) -> str | None:
        return self.spec.preflight_cmd

    @property
    def min_free_swap_mb(self) -> float:
        return float(self.spec.min_free_swap_mb)

    @property
    def cow_overlay(self) -> bool:
        return bool(self.spec.cow_overlay)

    @property
    def artifact_sync_mode(self) -> str:
        return self.spec.artifact_sync_mode

    @property
    def est_sec_auto(self) -> bool:
        return bool(self.spec.est_sec_auto)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "spec": self.spec.to_dict(),
            "state": str(self.state),
            "created_at": float(self.created_at),
            "enqueued_at": float(self.enqueued_at),
            "started_at": float(self.started_at) if self.started_at is not None else None,
            "finished_at": float(self.finished_at) if self.finished_at is not None else None,
            "not_before": float(self.not_before) if self.not_before is not None else None,
            "node_id": self.node_id,
            "fencing_token": int(self.fencing_token),
            "lease_expires_at": (
                float(self.lease_expires_at) if self.lease_expires_at is not None else None
            ),
            "cancel_requested": bool(self.cancel_requested),
            "attempts": int(self.attempts),
            "jumps_suffered": int(self.jumps_suffered),
            "exit_code": self.exit_code,
            "failure_reason": self.failure_reason,
            "receipt": dict(self.receipt) if self.receipt is not None else None,
            "artifact_ids": list(self.artifact_ids),
            "last_output_at": (
                float(self.last_output_at) if self.last_output_at is not None else None
            ),
            "last_log_line": self.last_log_line,
            "phase": self.phase,
            "paused_since": (
                float(self.paused_since) if self.paused_since is not None else None
            ),
            "paused_sec": float(self.paused_sec),
            "paused_count": int(self.paused_count),
            "last_probe_at": (
                float(self.last_probe_at) if self.last_probe_at is not None else None
            ),
            "contended_midrun": bool(self.contended_midrun),
            "prior_receipts": [dict(r) for r in self.prior_receipts],
            "preempt_requested": bool(self.preempt_requested),
            "preempted_by": self.preempted_by,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> JobRecord:
        if not isinstance(data, Mapping):
            _raise_validation("JobRecord payload must be a mapping")
        if "job_id" not in data:
            _raise_validation("JobRecord payload missing 'job_id'")
        spec_data = data.get("spec")
        if isinstance(spec_data, JobSpec):
            spec = spec_data
        elif isinstance(spec_data, Mapping):
            spec = JobSpec.from_dict(spec_data)
        else:
            # Support flattened payloads gracefully.
            spec = JobSpec.from_dict(data)

        raw_state = data.get("state", JobState.QUEUED)
        try:
            state = (
                raw_state
                if isinstance(raw_state, JobState)
                else JobState(str(raw_state))
            )
        except ValueError:
            _raise_validation(f"invalid job state {raw_state!r}")
            raise AssertionError("unreachable")  # pragma: no cover

        created_at = _parse_float(data.get("created_at", 0.0), "created_at")
        assert created_at is not None
        enqueued_at = _parse_float(
            data.get("enqueued_at", created_at), "enqueued_at"
        )
        assert enqueued_at is not None
        fencing_token = _parse_int(data.get("fencing_token", 0), "fencing_token")
        assert fencing_token is not None
        attempts = _parse_int(data.get("attempts", 0), "attempts")
        assert attempts is not None
        jumps_suffered = _parse_int(data.get("jumps_suffered", 0), "jumps_suffered")
        assert jumps_suffered is not None
        cancel_requested = _parse_strict_bool(
            data.get("cancel_requested", False), "cancel_requested"
        )
        raw_receipt = data.get("receipt")
        if raw_receipt is not None and not isinstance(raw_receipt, Mapping):
            _raise_validation("receipt must be a mapping or None")
        raw_artifacts = data.get("artifact_ids", [])
        artifact_ids = _parse_list(raw_artifacts, "artifact_ids")
        raw_log_line = data.get("last_log_line")
        if raw_log_line is not None and not isinstance(raw_log_line, str):
            _raise_validation("last_log_line must be a string or None")
        raw_phase = data.get("phase")
        if raw_phase is not None and not isinstance(raw_phase, str):
            _raise_validation("phase must be a string or None")
        paused_since = _parse_float(
            data.get("paused_since"), "paused_since", allow_none=True
        )
        paused_sec = _parse_float(data.get("paused_sec", 0.0), "paused_sec")
        assert paused_sec is not None
        paused_count = _parse_int(data.get("paused_count", 0), "paused_count")
        assert paused_count is not None
        contended_midrun = _parse_strict_bool(
            data.get("contended_midrun", False), "contended_midrun"
        )
        raw_prior = data.get("prior_receipts", [])
        prior_list = _parse_list(raw_prior, "prior_receipts")
        prior_receipts: list[dict[str, Any]] = []
        for idx, item in enumerate(prior_list):
            if not isinstance(item, Mapping):
                _raise_validation(f"prior_receipts[{idx}] must be a mapping")
            prior_receipts.append(dict(item))
        preempt_requested = _parse_strict_bool(
            data.get("preempt_requested", False), "preempt_requested"
        )
        raw_preempted_by = _parse_optional_str(data.get("preempted_by"), "preempted_by")

        return cls(
            job_id=str(data["job_id"]),
            spec=spec,
            state=state,
            created_at=created_at,
            enqueued_at=enqueued_at,
            started_at=_parse_float(
                data.get("started_at"), "started_at", allow_none=True
            ),
            finished_at=_parse_float(
                data.get("finished_at"), "finished_at", allow_none=True
            ),
            not_before=_parse_float(
                data.get("not_before"), "not_before", allow_none=True
            ),
            node_id=data.get("node_id"),
            fencing_token=fencing_token,
            lease_expires_at=_parse_float(
                data.get("lease_expires_at"), "lease_expires_at", allow_none=True
            ),
            cancel_requested=cancel_requested,
            attempts=attempts,
            jumps_suffered=jumps_suffered,
            exit_code=_parse_int(data.get("exit_code"), "exit_code", allow_none=True),
            failure_reason=data.get("failure_reason"),
            receipt=dict(raw_receipt) if raw_receipt is not None else None,
            artifact_ids=artifact_ids,
            last_output_at=_parse_float(
                data.get("last_output_at"), "last_output_at", allow_none=True
            ),
            last_log_line=sanitize_log_line(raw_log_line),
            phase=raw_phase.strip() if isinstance(raw_phase, str) and raw_phase.strip() else None,
            paused_since=paused_since,
            paused_sec=max(0.0, float(paused_sec)),
            paused_count=max(0, int(paused_count)),
            last_probe_at=_parse_float(
                data.get("last_probe_at"), "last_probe_at", allow_none=True
            ),
            contended_midrun=contended_midrun,
            prior_receipts=prior_receipts,
            preempt_requested=preempt_requested,
            preempted_by=raw_preempted_by,
        )


@dataclass
class QueueConfig:
    """Dynamic per-queue concurrency, aging, BoPF, and PhaseGate co-execution knobs."""

    name: str
    paused: bool = False
    max_concurrent: int = 1
    aging_half_life_sec: float = 600.0
    bopf_max_jumps: int = 4
    default_quiesce: QuiesceMode | str = QuiesceMode.NONE
    default_core_tier: CoreTier | str = CoreTier.AUTO
    coexec_cpu_during_gpu_decode: int = 0
    coexec_cpu_during_gpu_prefill: int = 2
    coexec_ane_light_during_gpu: int = 1
    default_rerun_on_contention: int = 0
    preempt_priority_margin: int = 5
    updated_at: float = 0.0

    def __post_init__(self) -> None:
        self.default_quiesce = _coerce_enum_soft(QuiesceMode, self.default_quiesce)
        self.default_core_tier = _coerce_enum_soft(CoreTier, self.default_core_tier)

    def validate(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            _raise_validation("queue name must be a non-empty string")
        if not isinstance(self.paused, bool):
            _raise_validation("paused must be a boolean")
        if not _is_real_int(self.max_concurrent) or self.max_concurrent < 1:
            _raise_validation("max_concurrent must be an integer >= 1")
        if not _is_real_number(self.aging_half_life_sec) or not math.isfinite(
            float(self.aging_half_life_sec)
        ) or float(self.aging_half_life_sec) <= 0.0:
            _raise_validation("aging_half_life_sec must be a finite number > 0")
        if not _is_real_int(self.bopf_max_jumps) or self.bopf_max_jumps < 0:
            _raise_validation("bopf_max_jumps must be an integer >= 0")
        if not isinstance(self.default_quiesce, QuiesceMode):
            _raise_validation(f"invalid default_quiesce {self.default_quiesce!r}")
        if not isinstance(self.default_core_tier, CoreTier):
            _raise_validation(f"invalid default_core_tier {self.default_core_tier!r}")
        if (
            not _is_real_int(self.coexec_cpu_during_gpu_decode)
            or self.coexec_cpu_during_gpu_decode < 0
        ):
            _raise_validation("coexec_cpu_during_gpu_decode must be an integer >= 0")
        if (
            not _is_real_int(self.coexec_cpu_during_gpu_prefill)
            or self.coexec_cpu_during_gpu_prefill < 0
        ):
            _raise_validation("coexec_cpu_during_gpu_prefill must be an integer >= 0")
        if (
            not _is_real_int(self.coexec_ane_light_during_gpu)
            or self.coexec_ane_light_during_gpu < 0
        ):
            _raise_validation("coexec_ane_light_during_gpu must be an integer >= 0")
        if (
            not _is_real_int(self.default_rerun_on_contention)
            or self.default_rerun_on_contention < 0
        ):
            _raise_validation("default_rerun_on_contention must be an integer >= 0")
        if (
            not _is_real_int(self.preempt_priority_margin)
            or self.preempt_priority_margin < 1
        ):
            _raise_validation("preempt_priority_margin must be an integer >= 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "paused": bool(self.paused),
            "max_concurrent": int(self.max_concurrent),
            "aging_half_life_sec": float(self.aging_half_life_sec),
            "bopf_max_jumps": int(self.bopf_max_jumps),
            "default_quiesce": str(self.default_quiesce),
            "default_core_tier": str(self.default_core_tier),
            "coexec_cpu_during_gpu_decode": int(self.coexec_cpu_during_gpu_decode),
            "coexec_cpu_during_gpu_prefill": int(self.coexec_cpu_during_gpu_prefill),
            "coexec_ane_light_during_gpu": int(self.coexec_ane_light_during_gpu),
            "default_rerun_on_contention": int(self.default_rerun_on_contention),
            "preempt_priority_margin": int(self.preempt_priority_margin),
            "updated_at": float(self.updated_at),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> QueueConfig:
        if not isinstance(data, Mapping) or "name" not in data:
            _raise_validation("QueueConfig payload must be a mapping containing 'name'")
        raw_name = data["name"]
        if not isinstance(raw_name, str) or not raw_name.strip():
            _raise_validation("queue name must be a non-empty string")
        paused = _parse_strict_bool(data.get("paused", False), "paused")
        max_concurrent = _parse_int(data.get("max_concurrent", 1), "max_concurrent")
        assert max_concurrent is not None
        aging_half_life_sec = _parse_float(
            data.get("aging_half_life_sec", 600.0), "aging_half_life_sec"
        )
        assert aging_half_life_sec is not None
        bopf_max_jumps = _parse_int(data.get("bopf_max_jumps", 4), "bopf_max_jumps")
        assert bopf_max_jumps is not None
        coexec_cpu_during_gpu_decode = _parse_int(
            data.get("coexec_cpu_during_gpu_decode", 0),
            "coexec_cpu_during_gpu_decode",
        )
        assert coexec_cpu_during_gpu_decode is not None
        coexec_cpu_during_gpu_prefill = _parse_int(
            data.get("coexec_cpu_during_gpu_prefill", 2),
            "coexec_cpu_during_gpu_prefill",
        )
        assert coexec_cpu_during_gpu_prefill is not None
        coexec_ane_light_during_gpu = _parse_int(
            data.get("coexec_ane_light_during_gpu", 1),
            "coexec_ane_light_during_gpu",
        )
        assert coexec_ane_light_during_gpu is not None
        default_rerun_on_contention = _parse_int(
            data.get("default_rerun_on_contention", 0),
            "default_rerun_on_contention",
        )
        assert default_rerun_on_contention is not None
        preempt_priority_margin = _parse_int(
            data.get("preempt_priority_margin", 5),
            "preempt_priority_margin",
        )
        assert preempt_priority_margin is not None
        updated_at = _parse_float(data.get("updated_at", 0.0), "updated_at")
        assert updated_at is not None
        return cls(
            name=raw_name,
            paused=paused,
            max_concurrent=max_concurrent,
            aging_half_life_sec=aging_half_life_sec,
            bopf_max_jumps=bopf_max_jumps,
            default_quiesce=data.get("default_quiesce", QuiesceMode.NONE),
            default_core_tier=data.get("default_core_tier", CoreTier.AUTO),
            coexec_cpu_during_gpu_decode=coexec_cpu_during_gpu_decode,
            coexec_cpu_during_gpu_prefill=coexec_cpu_during_gpu_prefill,
            coexec_ane_light_during_gpu=coexec_ane_light_during_gpu,
            default_rerun_on_contention=default_rerun_on_contention,
            preempt_priority_margin=preempt_priority_margin,
            updated_at=updated_at,
        )


@dataclass
class OwnerConfig:
    """Per-owner/session priority offset and fair-share weight (fs-yard)."""

    owner: str
    priority_offset: int = 0
    weight: float = 1.0
    updated_at: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.owner, str):
            self.owner = sanitize_owner(self.owner)

    def validate(self) -> None:
        if not isinstance(self.owner, str) or not self.owner.strip():
            _raise_validation("owner must be a non-empty sanitized identifier")
        if not _is_real_int(self.priority_offset):
            _raise_validation("priority_offset must be an integer")
        if (
            not _is_real_number(self.weight)
            or not math.isfinite(float(self.weight))
            or float(self.weight) <= 0.0
        ):
            _raise_validation("weight must be a finite number > 0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "owner": self.owner,
            "priority_offset": int(self.priority_offset),
            "weight": float(self.weight),
            "updated_at": float(self.updated_at),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OwnerConfig:
        if not isinstance(data, Mapping) or "owner" not in data:
            _raise_validation("OwnerConfig payload must be a mapping containing 'owner'")
        raw_owner = data["owner"]
        if not isinstance(raw_owner, str) or not sanitize_owner(raw_owner):
            _raise_validation("owner must be a non-empty sanitized identifier")
        priority_offset = _parse_int(data.get("priority_offset", 0), "priority_offset")
        assert priority_offset is not None
        weight = _parse_float(data.get("weight", 1.0), "weight")
        assert weight is not None
        updated_at = _parse_float(data.get("updated_at", 0.0), "updated_at")
        assert updated_at is not None
        cfg = cls(
            owner=raw_owner,
            priority_offset=priority_offset,
            weight=weight,
            updated_at=updated_at,
        )
        cfg.validate()
        return cfg


def compute_code_fingerprint(package_dir: Path | str | None = None) -> str:
    """Compute a deterministic startup fingerprint: ``<__version__>+<sha256[:12]>`` over ``fast_worker/*.py`` (fs-bj2o)."""
    from . import __version__

    root = Path(package_dir) if package_dir is not None else Path(__file__).resolve().parent
    h = hashlib.sha256()
    h.update(str(__version__).encode("utf-8"))
    h.update(b"\x00")
    try:
        py_files = sorted(p for p in root.glob("*.py") if p.is_file())
        for py_file in py_files:
            h.update(py_file.name.encode("utf-8"))
            h.update(b"\x00")
            h.update(py_file.read_bytes())
            h.update(b"\x00")
    except OSError:
        h.update(b"unreadable")
    return f"{__version__}+{h.hexdigest()[:12]}"


def infer_gpu_family(
    *,
    chip_family: str = "",
    has_nax: bool = False,
    os_name: str = "darwin",
    gpu_cores: int = 0,
) -> str:
    """Infer Apple Silicon GPU architecture family (e.g. Apple9 for M3/M4, Apple10 for M5)."""
    chip = (chip_family or "").strip().lower()
    if chip.startswith("m5") or has_nax:
        return "Apple10"
    if chip.startswith("m4") or chip.startswith("m3"):
        return "Apple9"
    if chip.startswith("m2"):
        return "Apple8"
    if chip.startswith("m1"):
        return "Apple7"
    if (os_name or "").strip().lower() == "darwin" and gpu_cores > 0 and chip.startswith("m"):
        return chip.upper()
    return ""


@dataclass
class NodeCapabilities:
    """Static hardware and locality capabilities probed by a worker node at boot."""

    os: str = "darwin"
    arch: str = "arm64"
    chip_family: str = ""
    gpu_family: str = ""
    hw_model: str = ""
    mem_gb: float = 16.0
    cpu_cores: int = 4
    perf_cores: int = 4
    eff_cores: int = 0
    has_eff_cores: bool | None = None
    gpu_cores: int = 0
    has_nax: bool = False
    ane_cores: int = 0
    sme2_units: int = 0
    tags: list[str] = field(default_factory=list)
    has_weights: list[str] = field(default_factory=list)
    code_fingerprint: str = ""

    def __post_init__(self) -> None:
        if self.has_eff_cores is None:
            self.has_eff_cores = self.eff_cores > 0
        if self.cpu_cores <= 0 and (self.perf_cores > 0 or self.eff_cores > 0):
            self.cpu_cores = self.perf_cores + self.eff_cores
        if not self.gpu_family:
            self.gpu_family = infer_gpu_family(
                chip_family=self.chip_family,
                has_nax=bool(self.has_nax),
                os_name=self.os,
                gpu_cores=int(self.gpu_cores),
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "os": self.os,
            "arch": self.arch,
            "chip_family": self.chip_family,
            "gpu_family": self.gpu_family,
            "hw_model": self.hw_model,
            "mem_gb": float(self.mem_gb),
            "cpu_cores": int(self.cpu_cores),
            "perf_cores": int(self.perf_cores),
            "eff_cores": int(self.eff_cores),
            "has_eff_cores": bool(self.has_eff_cores),
            "gpu_cores": int(self.gpu_cores),
            "has_nax": bool(self.has_nax),
            "ane_cores": int(self.ane_cores),
            "sme2_units": int(self.sme2_units),
            "tags": list(self.tags),
            "has_weights": list(self.has_weights),
            "code_fingerprint": str(self.code_fingerprint),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NodeCapabilities:
        if not isinstance(data, Mapping):
            _raise_validation("NodeCapabilities payload must be a mapping")
        mem_gb = _parse_float(data.get("mem_gb", 16.0), "mem_gb")
        assert mem_gb is not None
        cpu_cores = _parse_int(data.get("cpu_cores", 4), "cpu_cores")
        assert cpu_cores is not None
        perf_cores = _parse_int(data.get("perf_cores", 4), "perf_cores")
        assert perf_cores is not None
        eff_cores = _parse_int(data.get("eff_cores", 0), "eff_cores")
        assert eff_cores is not None
        raw_has_eff = data.get("has_eff_cores")
        has_eff_cores = (
            _parse_strict_bool(raw_has_eff, "has_eff_cores")
            if raw_has_eff is not None
            else None
        )
        gpu_cores = _parse_int(data.get("gpu_cores", 0), "gpu_cores")
        assert gpu_cores is not None
        has_nax = _parse_strict_bool(data.get("has_nax", False), "has_nax")
        ane_cores = _parse_int(data.get("ane_cores", 0), "ane_cores")
        assert ane_cores is not None
        sme2_units = _parse_int(data.get("sme2_units", 0), "sme2_units")
        assert sme2_units is not None
        tags = _parse_list(data.get("tags", []), "tags")
        has_weights = _parse_list(data.get("has_weights", []), "has_weights")
        return cls(
            os=str(data.get("os", "darwin")),
            arch=str(data.get("arch", "arm64")),
            chip_family=str(data.get("chip_family", "")),
            gpu_family=str(data.get("gpu_family", "")),
            hw_model=str(data.get("hw_model", "")),
            mem_gb=mem_gb,
            cpu_cores=cpu_cores,
            perf_cores=perf_cores,
            eff_cores=eff_cores,
            has_eff_cores=has_eff_cores,
            gpu_cores=gpu_cores,
            has_nax=has_nax,
            ane_cores=ane_cores,
            sme2_units=sme2_units,
            tags=tags,
            has_weights=has_weights,
            code_fingerprint=str(data.get("code_fingerprint") or ""),
        )


@dataclass
class NodeTelemetry:
    """Live hardware burden telemetry sampled by the node agent every ~2s."""

    burden_state: BurdenState | str = BurdenState.IDLE
    free_uma_gb: float | None = None
    swap_used_mib: float = 0.0
    swap_free_mib: float | None = None
    swap_total_mib: float | None = None
    swap_delta_10s_mib: float = 0.0
    vm_pressure: str = "normal"
    thermal_state: str = "nominal"
    agx_util_pct: float = 0.0
    gpu_cltm_frac: float = 0.0
    external_contenders: int = 0
    external_contender_summary: str | None = None
    external_flock_held: bool = False
    external_flock_holder: str | None = None
    external_flock_holder_first_seen_at: float | None = None
    external_flock_holder_age_sec: float | None = None
    external_flock_holder_cwd: str | None = None
    external_flock_holder_ownership: str | None = None
    active_jobs: int = 0
    active_mem_gb: float = 0.0
    active_cpu_cores: int = 0
    active_gpu_slots: int = 0
    active_ane_slots: int = 0
    sampled_at: float = 0.0
    idle_cpu_cores: float | None = None

    def __post_init__(self) -> None:
        self.burden_state = _coerce_enum_soft(BurdenState, self.burden_state)

    def to_dict(self) -> dict[str, Any]:
        return {
            "burden_state": str(self.burden_state),
            "idle_cpu_cores": self.idle_cpu_cores,
            "free_uma_gb": (
                float(self.free_uma_gb) if self.free_uma_gb is not None else None
            ),
            "swap_used_mib": float(self.swap_used_mib),
            "swap_free_mib": (
                float(self.swap_free_mib) if self.swap_free_mib is not None else None
            ),
            "swap_total_mib": (
                float(self.swap_total_mib) if self.swap_total_mib is not None else None
            ),
            "swap_delta_10s_mib": float(self.swap_delta_10s_mib),
            "vm_pressure": self.vm_pressure,
            "thermal_state": self.thermal_state,
            "agx_util_pct": float(self.agx_util_pct),
            "gpu_cltm_frac": float(self.gpu_cltm_frac),
            "external_contenders": int(self.external_contenders),
            "external_contender_summary": self.external_contender_summary,
            "external_flock_held": bool(self.external_flock_held),
            "external_flock_holder": self.external_flock_holder,
            "external_flock_holder_first_seen_at": (
                float(self.external_flock_holder_first_seen_at)
                if self.external_flock_holder_first_seen_at is not None
                else None
            ),
            "external_flock_holder_age_sec": (
                float(self.external_flock_holder_age_sec)
                if self.external_flock_holder_age_sec is not None
                else None
            ),
            "external_flock_holder_cwd": self.external_flock_holder_cwd,
            "external_flock_holder_ownership": self.external_flock_holder_ownership,
            "active_jobs": int(self.active_jobs),
            "active_mem_gb": float(self.active_mem_gb),
            "active_cpu_cores": int(self.active_cpu_cores),
            "active_gpu_slots": int(self.active_gpu_slots),
            "active_ane_slots": int(self.active_ane_slots),
            "sampled_at": float(self.sampled_at),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NodeTelemetry:
        if not isinstance(data, Mapping):
            _raise_validation("NodeTelemetry payload must be a mapping")

        raw_burden = data.get("burden_state")
        if raw_burden is None:
            burden_state: BurdenState = BurdenState.IDLE
        elif isinstance(raw_burden, BurdenState):
            burden_state = raw_burden
        elif isinstance(raw_burden, str):
            try:
                burden_state = BurdenState(raw_burden)
            except ValueError:
                _raise_validation(f"invalid burden_state {raw_burden!r}")
                raise AssertionError("unreachable")  # pragma: no cover
        else:
            _raise_validation(f"invalid burden_state {raw_burden!r}")
            raise AssertionError("unreachable")  # pragma: no cover

        raw_contenders = data.get("external_contenders", 0)
        if raw_contenders is None:
            contender_count = 0
        elif isinstance(raw_contenders, (list, tuple, set)):
            contender_count = len(raw_contenders)
        else:
            parsed_contenders = _parse_int(raw_contenders, "external_contenders")
            assert parsed_contenders is not None
            contender_count = parsed_contenders

        raw_flock = data.get("external_flock_held", False)
        external_flock_held = (
            False
            if raw_flock is None
            else _parse_strict_bool(raw_flock, "external_flock_held")
        )

        if "vm_pressure" in data:
            raw_vm = data["vm_pressure"]
            vm_pressure = "unknown" if raw_vm is None else str(raw_vm)
        else:
            vm_pressure = "normal"

        if "thermal_state" in data:
            raw_thermal = data["thermal_state"]
            thermal_state = "unknown" if raw_thermal is None else str(raw_thermal)
        else:
            thermal_state = "nominal"

        swap_used_mib = _parse_float(
            data.get("swap_used_mib", 0.0), "swap_used_mib", none_default=0.0
        )
        assert swap_used_mib is not None
        swap_delta_10s_mib = _parse_float(
            data.get("swap_delta_10s_mib", 0.0), "swap_delta_10s_mib", none_default=0.0
        )
        assert swap_delta_10s_mib is not None
        agx_util_pct = _parse_float(
            data.get("agx_util_pct", 0.0), "agx_util_pct", none_default=0.0
        )
        assert agx_util_pct is not None
        gpu_cltm_frac = _parse_float(
            data.get("gpu_cltm_frac", 0.0), "gpu_cltm_frac", none_default=0.0
        )
        assert gpu_cltm_frac is not None
        active_jobs = _parse_int(
            data.get("active_jobs", 0), "active_jobs", none_default=0
        )
        assert active_jobs is not None
        active_mem_gb = _parse_float(
            data.get("active_mem_gb", 0.0), "active_mem_gb", none_default=0.0
        )
        assert active_mem_gb is not None
        active_cpu_cores = _parse_int(
            data.get("active_cpu_cores", 0), "active_cpu_cores", none_default=0
        )
        assert active_cpu_cores is not None
        active_gpu_slots = _parse_int(
            data.get("active_gpu_slots", 0), "active_gpu_slots", none_default=0
        )
        assert active_gpu_slots is not None
        active_ane_slots = _parse_int(
            data.get("active_ane_slots", 0), "active_ane_slots", none_default=0
        )
        assert active_ane_slots is not None
        sampled_at = _parse_float(
            data.get("sampled_at", 0.0), "sampled_at", none_default=0.0
        )
        assert sampled_at is not None

        raw_holder = data.get("external_flock_holder")
        if raw_holder is not None and not isinstance(raw_holder, str):
            _raise_validation("external_flock_holder must be a string or None")

        raw_holder_first_seen = _parse_float(
            data.get("external_flock_holder_first_seen_at"),
            "external_flock_holder_first_seen_at",
            allow_none=True,
        )
        raw_holder_age = _parse_float(
            data.get("external_flock_holder_age_sec"),
            "external_flock_holder_age_sec",
            allow_none=True,
        )
        raw_holder_cwd = _parse_optional_str(
            data.get("external_flock_holder_cwd"),
            "external_flock_holder_cwd",
        )
        raw_holder_ownership = _parse_optional_str(
            data.get("external_flock_holder_ownership"),
            "external_flock_holder_ownership",
        )

        raw_contender_summary = _parse_optional_str(
            data.get("external_contender_summary"),
            "external_contender_summary",
        )

        return cls(
            burden_state=burden_state,
            idle_cpu_cores=_parse_float(data.get("idle_cpu_cores"), "idle_cpu_cores", allow_none=True),
            free_uma_gb=_parse_float(
                data.get("free_uma_gb"), "free_uma_gb", allow_none=True
            ),
            swap_used_mib=swap_used_mib,
            swap_free_mib=_parse_float(
                data.get("swap_free_mib"), "swap_free_mib", allow_none=True
            ),
            swap_total_mib=_parse_float(
                data.get("swap_total_mib"), "swap_total_mib", allow_none=True
            ),
            swap_delta_10s_mib=swap_delta_10s_mib,
            vm_pressure=vm_pressure,
            thermal_state=thermal_state,
            agx_util_pct=agx_util_pct,
            gpu_cltm_frac=gpu_cltm_frac,
            external_contenders=contender_count,
            external_contender_summary=raw_contender_summary,
            external_flock_held=external_flock_held,
            external_flock_holder=raw_holder,
            external_flock_holder_first_seen_at=raw_holder_first_seen,
            external_flock_holder_age_sec=raw_holder_age,
            external_flock_holder_cwd=raw_holder_cwd,
            external_flock_holder_ownership=raw_holder_ownership,
            active_jobs=active_jobs,
            active_mem_gb=active_mem_gb,
            active_cpu_cores=active_cpu_cores,
            active_gpu_slots=active_gpu_slots,
            active_ane_slots=active_ane_slots,
            sampled_at=sampled_at,
        )


@dataclass
class NodeConfig:
    """Operator-tunable per-node safety ceilings and integration hooks."""

    drain: bool = False
    max_uma_fraction: float = 0.78
    swap_delta_halt_mib: float = 64.0
    min_free_swap_mb: float = 1024.0
    thermal_backpressure_level: str = "serious"
    cltm_clamp_threshold: float = 0.15
    window_server_block_cpu_pct: float = 80.0
    browser_block_cpu_pct: float = 15.0
    ide_helper_block_cpu_pct: float = 60.0
    max_strict_wait_sec: float | None = None
    external_lock_warn_sec: float = 1800.0
    legacy_gpu_lock_path: str | None = None
    evict_server_urls: list[str] = field(default_factory=list)
    max_log_mib: int = 50
    tags: list[str] = field(default_factory=list)

    def validate(self) -> None:
        if not isinstance(self.drain, bool):
            _raise_validation("drain must be a boolean")
        if (
            not _is_real_number(self.max_uma_fraction)
            or not math.isfinite(float(self.max_uma_fraction))
            or float(self.max_uma_fraction) <= 0.0
            or float(self.max_uma_fraction) > 1.0
        ):
            _raise_validation("max_uma_fraction must be in (0.0, 1.0]")
        if (
            not _is_real_number(self.swap_delta_halt_mib)
            or not math.isfinite(float(self.swap_delta_halt_mib))
            or float(self.swap_delta_halt_mib) < 0.0
        ):
            _raise_validation("swap_delta_halt_mib must be a finite number >= 0")
        if (
            not _is_real_number(self.min_free_swap_mb)
            or not math.isfinite(float(self.min_free_swap_mb))
            or float(self.min_free_swap_mb) < 0.0
        ):
            _raise_validation("min_free_swap_mb must be a finite number >= 0")
        if self.thermal_backpressure_level not in VALID_THERMAL_STATES:
            valid = ", ".join(sorted(VALID_THERMAL_STATES))
            _raise_validation(
                f"invalid thermal_backpressure_level {self.thermal_backpressure_level!r}; "
                f"expected one of: {valid}"
            )
        if (
            not _is_real_number(self.cltm_clamp_threshold)
            or not math.isfinite(float(self.cltm_clamp_threshold))
            or float(self.cltm_clamp_threshold) < 0.0
            or float(self.cltm_clamp_threshold) > 1.0
        ):
            _raise_validation("cltm_clamp_threshold must be in [0.0, 1.0]")
        if (
            not _is_real_number(self.window_server_block_cpu_pct)
            or not math.isfinite(float(self.window_server_block_cpu_pct))
            or float(self.window_server_block_cpu_pct) < 0.0
        ):
            _raise_validation("window_server_block_cpu_pct must be a finite number >= 0")
        if (
            not _is_real_number(self.browser_block_cpu_pct)
            or not math.isfinite(float(self.browser_block_cpu_pct))
            or float(self.browser_block_cpu_pct) < 0.0
        ):
            _raise_validation("browser_block_cpu_pct must be a finite number >= 0")
        if (
            not _is_real_number(self.ide_helper_block_cpu_pct)
            or not math.isfinite(float(self.ide_helper_block_cpu_pct))
            or float(self.ide_helper_block_cpu_pct) < 0.0
        ):
            _raise_validation("ide_helper_block_cpu_pct must be a finite number >= 0")
        if self.max_strict_wait_sec is not None:
            if (
                not _is_real_number(self.max_strict_wait_sec)
                or not math.isfinite(float(self.max_strict_wait_sec))
                or float(self.max_strict_wait_sec) < 0.0
            ):
                _raise_validation("max_strict_wait_sec must be a finite number >= 0 or None")
        if (
            not _is_real_number(self.external_lock_warn_sec)
            or not math.isfinite(float(self.external_lock_warn_sec))
            or float(self.external_lock_warn_sec) < 0.0
        ):
            _raise_validation("external_lock_warn_sec must be a finite number >= 0")
        if self.legacy_gpu_lock_path is not None and not isinstance(
            self.legacy_gpu_lock_path, str
        ):
            _raise_validation("legacy_gpu_lock_path must be a string or None")
        if not isinstance(self.evict_server_urls, list) or not all(
            isinstance(u, str) and u.strip() for u in self.evict_server_urls
        ):
            _raise_validation("evict_server_urls must be a list of URL strings")
        if not _is_real_int(self.max_log_mib) or self.max_log_mib < 1:
            _raise_validation("max_log_mib must be an integer >= 1")
        if not isinstance(self.tags, list) or not all(
            isinstance(t, str) and t.strip() for t in self.tags
        ):
            _raise_validation("tags must be a list of non-empty strings")

    def to_dict(self) -> dict[str, Any]:
        return {
            "drain": bool(self.drain),
            "max_uma_fraction": float(self.max_uma_fraction),
            "swap_delta_halt_mib": float(self.swap_delta_halt_mib),
            "min_free_swap_mb": float(self.min_free_swap_mb),
            "thermal_backpressure_level": self.thermal_backpressure_level,
            "cltm_clamp_threshold": float(self.cltm_clamp_threshold),
            "window_server_block_cpu_pct": float(self.window_server_block_cpu_pct),
            "browser_block_cpu_pct": float(self.browser_block_cpu_pct),
            "ide_helper_block_cpu_pct": float(self.ide_helper_block_cpu_pct),
            "max_strict_wait_sec": (
                float(self.max_strict_wait_sec)
                if self.max_strict_wait_sec is not None
                else None
            ),
            "external_lock_warn_sec": float(self.external_lock_warn_sec),
            "legacy_gpu_lock_path": self.legacy_gpu_lock_path,
            "evict_server_urls": list(self.evict_server_urls),
            "max_log_mib": int(self.max_log_mib),
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NodeConfig:
        if not isinstance(data, Mapping):
            _raise_validation("NodeConfig payload must be a mapping")
        drain = _parse_strict_bool(data.get("drain", False), "drain")
        max_uma_fraction = _parse_float(
            data.get("max_uma_fraction", 0.78), "max_uma_fraction"
        )
        assert max_uma_fraction is not None
        swap_delta_halt_mib = _parse_float(
            data.get("swap_delta_halt_mib", 64.0), "swap_delta_halt_mib"
        )
        assert swap_delta_halt_mib is not None
        min_free_swap_mb = _parse_float(
            data.get("min_free_swap_mb", 1024.0), "min_free_swap_mb"
        )
        assert min_free_swap_mb is not None
        raw_thermal = data.get("thermal_backpressure_level", "serious")
        if not isinstance(raw_thermal, str):
            _raise_validation(f"invalid thermal_backpressure_level {raw_thermal!r}")
        cltm_clamp_threshold = _parse_float(
            data.get("cltm_clamp_threshold", 0.15), "cltm_clamp_threshold"
        )
        assert cltm_clamp_threshold is not None
        window_server_block_cpu_pct = _parse_float(
            data.get("window_server_block_cpu_pct", 80.0),
            "window_server_block_cpu_pct",
        )
        assert window_server_block_cpu_pct is not None
        browser_block_cpu_pct = _parse_float(
            data.get("browser_block_cpu_pct", 15.0),
            "browser_block_cpu_pct",
        )
        assert browser_block_cpu_pct is not None
        ide_helper_block_cpu_pct = _parse_float(
            data.get("ide_helper_block_cpu_pct", 60.0),
            "ide_helper_block_cpu_pct",
        )
        assert ide_helper_block_cpu_pct is not None
        max_strict_wait_sec = _parse_float(
            data.get("max_strict_wait_sec"),
            "max_strict_wait_sec",
            allow_none=True,
        )
        external_lock_warn_sec = _parse_float(
            data.get("external_lock_warn_sec", 1800.0),
            "external_lock_warn_sec",
            none_default=1800.0,
        )
        assert external_lock_warn_sec is not None
        evict_server_urls = _parse_list(
            data.get("evict_server_urls", []), "evict_server_urls"
        )
        max_log_mib = _parse_int(data.get("max_log_mib", 50), "max_log_mib")
        assert max_log_mib is not None
        tags = _parse_list(data.get("tags", []), "tags")
        return cls(
            drain=drain,
            max_uma_fraction=max_uma_fraction,
            swap_delta_halt_mib=swap_delta_halt_mib,
            min_free_swap_mb=min_free_swap_mb,
            thermal_backpressure_level=raw_thermal,
            cltm_clamp_threshold=cltm_clamp_threshold,
            window_server_block_cpu_pct=window_server_block_cpu_pct,
            browser_block_cpu_pct=browser_block_cpu_pct,
            ide_helper_block_cpu_pct=ide_helper_block_cpu_pct,
            max_strict_wait_sec=max_strict_wait_sec,
            external_lock_warn_sec=external_lock_warn_sec,
            legacy_gpu_lock_path=data.get("legacy_gpu_lock_path"),
            evict_server_urls=evict_server_urls,
            max_log_mib=max_log_mib,
            tags=tags,
        )


@dataclass
class NodeRecord:
    """Full coordinator record for a registered worker node."""

    node_id: str
    caps: NodeCapabilities
    telemetry: NodeTelemetry = field(default_factory=NodeTelemetry)
    config: NodeConfig = field(default_factory=NodeConfig)
    status: str = "online"
    registered_at: float = 0.0
    last_heartbeat_at: float = 0.0
    reserved_strict_job_id: str | None = None

    @property
    def all_tags(self) -> set[str]:
        """Union of boot-probed capability tags and live operator config tags."""
        return set(self.caps.tags) | set(self.config.tags)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "caps": self.caps.to_dict(),
            "telemetry": self.telemetry.to_dict(),
            "config": self.config.to_dict(),
            "status": self.status,
            "registered_at": float(self.registered_at),
            "last_heartbeat_at": float(self.last_heartbeat_at),
            "reserved_strict_job_id": self.reserved_strict_job_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NodeRecord:
        if not isinstance(data, Mapping) or "node_id" not in data:
            _raise_validation("NodeRecord payload must be a mapping containing 'node_id'")
        caps_raw = data.get("caps")
        caps = (
            caps_raw
            if isinstance(caps_raw, NodeCapabilities)
            else NodeCapabilities.from_dict({} if caps_raw is None else caps_raw)
        )
        tel_raw = data.get("telemetry")
        telemetry = (
            tel_raw
            if isinstance(tel_raw, NodeTelemetry)
            else NodeTelemetry.from_dict({} if tel_raw is None else tel_raw)
        )
        cfg_raw = data.get("config")
        config = (
            cfg_raw
            if isinstance(cfg_raw, NodeConfig)
            else NodeConfig.from_dict({} if cfg_raw is None else cfg_raw)
        )
        registered_at = _parse_float(data.get("registered_at", 0.0), "registered_at")
        assert registered_at is not None
        last_heartbeat_at = _parse_float(
            data.get("last_heartbeat_at", 0.0), "last_heartbeat_at"
        )
        assert last_heartbeat_at is not None
        return cls(
            node_id=str(data["node_id"]),
            caps=caps,
            telemetry=telemetry,
            config=config,
            status=str(data.get("status", "online")),
            registered_at=registered_at,
            last_heartbeat_at=last_heartbeat_at,
            reserved_strict_job_id=data.get("reserved_strict_job_id"),
        )


@dataclass
class JobReceipt:
    """Structured execution receipt emitted upon job completion."""

    schema_version: str = RECEIPT_SCHEMA_VERSION
    job_id: str = ""
    node_id: str = ""
    attempt: int = 1
    fencing_token: int = 0
    queue: str = ""
    workload_class: str = ""
    state: str = ""
    exit_code: int | None = None
    failure_reason: str | None = None
    started_at: float | None = None
    finished_at: float | None = None
    duration_sec: float | None = None
    exec_duration_sec: float | None = None
    paused_sec: float = 0.0
    paused_count: int = 0
    timed_out_while_paused: bool = False
    queue_wait_sec: float | None = None
    swap_start_mib: float | None = None
    swap_end_mib: float | None = None
    swap_delta_mib: float | None = None
    free_uma_start_gb: float | None = None
    free_uma_end_gb: float | None = None
    peak_rss_mib: float | None = None
    peak_phys_footprint_mib: float | None = None
    agx_util_start_pct: float | None = None
    agx_util_end_pct: float | None = None
    gpu_cltm_frac: float | None = None
    thermal_state_start: str | None = None
    thermal_state_end: str | None = None
    quiesce_mode: str = "none"
    quiescence_contenders_start: int = 0
    evicted_servers: list[str] = field(default_factory=list)
    placement_backend: str = ""
    core_tier_applied: str = ""
    pinned_cores: list[int] | None = None
    demotions_count: int = 0
    legacy_lock_path: str | None = None
    artifact_names: list[str] = field(default_factory=list)
    git_head: str | None = None
    git_dirty: bool | None = None
    valid_row61: bool | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "job_id": self.job_id,
            "node_id": self.node_id,
            "attempt": int(self.attempt),
            "fencing_token": int(self.fencing_token),
            "queue": self.queue,
            "workload_class": self.workload_class,
            "state": self.state,
            "exit_code": self.exit_code,
            "failure_reason": self.failure_reason,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_sec": self.duration_sec,
            "exec_duration_sec": self.exec_duration_sec,
            "paused_sec": float(self.paused_sec),
            "paused_count": int(self.paused_count),
            "timed_out_while_paused": bool(self.timed_out_while_paused),
            "queue_wait_sec": self.queue_wait_sec,
            "swap_start_mib": self.swap_start_mib,
            "swap_end_mib": self.swap_end_mib,
            "swap_delta_mib": self.swap_delta_mib,
            "free_uma_start_gb": self.free_uma_start_gb,
            "free_uma_end_gb": self.free_uma_end_gb,
            "peak_rss_mib": self.peak_rss_mib,
            "peak_phys_footprint_mib": self.peak_phys_footprint_mib,
            "agx_util_start_pct": self.agx_util_start_pct,
            "agx_util_end_pct": self.agx_util_end_pct,
            "gpu_cltm_frac": self.gpu_cltm_frac,
            "thermal_state_start": self.thermal_state_start,
            "thermal_state_end": self.thermal_state_end,
            "quiesce_mode": self.quiesce_mode,
            "quiescence_contenders_start": int(self.quiescence_contenders_start),
            "evicted_servers": list(self.evicted_servers),
            "placement_backend": self.placement_backend,
            "core_tier_applied": self.core_tier_applied,
            "pinned_cores": (
                list(self.pinned_cores) if self.pinned_cores is not None else None
            ),
            "demotions_count": int(self.demotions_count),
            "legacy_lock_path": self.legacy_lock_path,
            "artifact_names": list(self.artifact_names),
            "git_head": self.git_head,
            "git_dirty": self.git_dirty,
            "valid_row61": self.valid_row61,
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> JobReceipt:
        if not isinstance(data, Mapping):
            _raise_validation("JobReceipt payload must be a mapping")
        raw_pinned = data.get("pinned_cores")
        pinned_cores = (
            _parse_list(raw_pinned, "pinned_cores") if raw_pinned is not None else None
        )
        raw_extra = data.get("extra", {})
        if not isinstance(raw_extra, Mapping):
            _raise_validation("extra must be a mapping")
        attempt = _parse_int(data.get("attempt", 1), "attempt")
        assert attempt is not None
        fencing_token = _parse_int(data.get("fencing_token", 0), "fencing_token")
        assert fencing_token is not None
        quiescence_contenders_start = _parse_int(
            data.get("quiescence_contenders_start", 0),
            "quiescence_contenders_start",
        )
        assert quiescence_contenders_start is not None
        demotions_count = _parse_int(data.get("demotions_count", 0), "demotions_count")
        assert demotions_count is not None
        raw_paused_count = data.get("paused_count")
        if raw_paused_count is None and "paused_count" in raw_extra:
            raw_paused_count = raw_extra.get("paused_count")
        paused_count = _parse_int(
            0 if raw_paused_count is None else raw_paused_count, "paused_count"
        )
        assert paused_count is not None
        raw_paused_sec = data.get("paused_sec")
        if raw_paused_sec is None and "paused_sec" in raw_extra:
            raw_paused_sec = raw_extra.get("paused_sec")
        paused_sec = _parse_float(
            0.0 if raw_paused_sec is None else raw_paused_sec, "paused_sec"
        )
        assert paused_sec is not None
        raw_exec_dur = data.get("exec_duration_sec")
        if raw_exec_dur is None and "exec_duration_sec" in raw_extra:
            raw_exec_dur = raw_extra.get("exec_duration_sec")
        exec_duration_sec = _parse_float(
            raw_exec_dur, "exec_duration_sec", allow_none=True
        )
        raw_towp = data.get("timed_out_while_paused")
        if raw_towp is None and "timed_out_while_paused" in raw_extra:
            raw_towp = raw_extra.get("timed_out_while_paused")
        timed_out_while_paused = _parse_strict_bool(
            False if raw_towp is None else raw_towp, "timed_out_while_paused"
        )
        return cls(
            schema_version=str(data.get("schema_version", RECEIPT_SCHEMA_VERSION)),
            job_id=str(data.get("job_id", "")),
            node_id=str(data.get("node_id", "")),
            attempt=attempt,
            fencing_token=fencing_token,
            queue=str(data.get("queue", "")),
            workload_class=str(data.get("workload_class", "")),
            state=str(data.get("state", "")),
            exit_code=_parse_int(data.get("exit_code"), "exit_code", allow_none=True),
            failure_reason=data.get("failure_reason"),
            started_at=_parse_float(
                data.get("started_at"), "started_at", allow_none=True
            ),
            finished_at=_parse_float(
                data.get("finished_at"), "finished_at", allow_none=True
            ),
            duration_sec=_parse_float(
                data.get("duration_sec"), "duration_sec", allow_none=True
            ),
            exec_duration_sec=exec_duration_sec,
            paused_sec=max(0.0, float(paused_sec)),
            paused_count=max(0, int(paused_count)),
            timed_out_while_paused=timed_out_while_paused,
            queue_wait_sec=_parse_float(
                data.get("queue_wait_sec"), "queue_wait_sec", allow_none=True
            ),
            swap_start_mib=_parse_float(
                data.get("swap_start_mib"), "swap_start_mib", allow_none=True
            ),
            swap_end_mib=_parse_float(
                data.get("swap_end_mib"), "swap_end_mib", allow_none=True
            ),
            swap_delta_mib=_parse_float(
                data.get("swap_delta_mib"), "swap_delta_mib", allow_none=True
            ),
            free_uma_start_gb=_parse_float(
                data.get("free_uma_start_gb"), "free_uma_start_gb", allow_none=True
            ),
            free_uma_end_gb=_parse_float(
                data.get("free_uma_end_gb"), "free_uma_end_gb", allow_none=True
            ),
            peak_rss_mib=_parse_float(
                data.get("peak_rss_mib"), "peak_rss_mib", allow_none=True
            ),
            peak_phys_footprint_mib=_parse_float(
                data.get("peak_phys_footprint_mib"),
                "peak_phys_footprint_mib",
                allow_none=True,
            ),
            agx_util_start_pct=_parse_float(
                data.get("agx_util_start_pct"), "agx_util_start_pct", allow_none=True
            ),
            agx_util_end_pct=_parse_float(
                data.get("agx_util_end_pct"), "agx_util_end_pct", allow_none=True
            ),
            gpu_cltm_frac=_parse_float(
                data.get("gpu_cltm_frac"), "gpu_cltm_frac", allow_none=True
            ),
            thermal_state_start=data.get("thermal_state_start"),
            thermal_state_end=data.get("thermal_state_end"),
            quiesce_mode=str(data.get("quiesce_mode", "none")),
            quiescence_contenders_start=quiescence_contenders_start,
            evicted_servers=_parse_list(
                data.get("evicted_servers", []), "evicted_servers"
            ),
            placement_backend=str(data.get("placement_backend", "")),
            core_tier_applied=str(data.get("core_tier_applied", "")),
            pinned_cores=pinned_cores,
            demotions_count=demotions_count,
            legacy_lock_path=data.get("legacy_lock_path"),
            artifact_names=_parse_list(
                data.get("artifact_names", []), "artifact_names"
            ),
            git_head=_parse_optional_str(data.get("git_head"), "git_head"),
            git_dirty=(
                _parse_strict_bool(data["git_dirty"], "git_dirty")
                if data.get("git_dirty") is not None
                else None
            ),
            valid_row61=(
                _parse_strict_bool(data["valid_row61"], "valid_row61")
                if data.get("valid_row61") is not None
                else None
            ),
            extra=dict(raw_extra),
        )


def _parse_optional_str(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        _raise_validation(f"{field_name} must be a string or None")
    return value


def _extract_sample_categories(sample: Mapping[str, Any]) -> list[str]:
    """Extract sorted contention category tags from a single contender sample."""
    cats: set[str] = set()
    raw_cats = sample.get("categories")
    if isinstance(raw_cats, (list, tuple, set)):
        for c in raw_cats:
            if isinstance(c, str) and c.strip():
                cats.add(c.strip())
    if sample.get("external_agx") is True:
        cats.add("external_agx")
    raw_contenders = sample.get("contenders")
    if isinstance(raw_contenders, (list, tuple)):
        for item in raw_contenders:
            if not isinstance(item, str) or not item.strip():
                continue
            token = item.strip()
            # Formats like "os_indexing_or_backup:mediaanalysisd(300%)" or "high_cpu_process(foo)".
            for sep in (":", "("):
                if sep in token:
                    token = token.split(sep, 1)[0].strip()
            if token:
                cats.add(token)
    return sorted(cats)


def _is_blocking_during_sample(sample: Mapping[str, Any]) -> bool:
    """True iff a ``phase == 'during'`` contender sample represents external contention."""
    if not isinstance(sample, Mapping):
        return False
    if str(sample.get("phase", "")).strip().lower() != "during":
        return False
    raw_count = sample.get("contender_count")
    if _is_real_int(raw_count) and int(raw_count) > 0:
        return True
    if sample.get("external_agx") is True:
        return True
    raw_contenders = sample.get("contenders")
    if isinstance(raw_contenders, (list, tuple)) and any(
        isinstance(c, str) and c.strip() for c in raw_contenders
    ):
        return True
    return False


def evaluate_midrun_contention(
    receipt: JobReceipt | Mapping[str, Any],
    *,
    min_consec_samples: int = 2,
    max_duty_cycle: float = 0.05,
) -> tuple[bool, str | None]:
    """Evaluate mid-run external contender samples on a receipt (fs-k8ad).

    Returns ``(is_invalid, invalid_reason)`` where ``invalid_reason`` has the form
    ``"midrun_contention:<sorted_categories>"`` when external contenders during execution
    breach either:
    - ``>= min_consec_samples`` consecutive contended ticks (default 2), OR
    - ``>= max_duty_cycle`` fraction of run ticks (default 0.05) with at least
      ``min(2, max(1, min_consec_samples))`` contended ticks (so a single isolated blip on
      a very short run never false-positives).
    """
    data: Mapping[str, Any] = receipt.to_dict() if isinstance(receipt, JobReceipt) else receipt
    if not isinstance(data, Mapping):
        return False, None
    raw_extra = data.get("extra")
    extra: Mapping[str, Any] = raw_extra if isinstance(raw_extra, Mapping) else {}

    eff_min_consec = max(1, int(min_consec_samples))
    eff_max_duty = max(0.0, float(max_duty_cycle))

    raw_samples = extra.get("contender_samples")
    if not isinstance(raw_samples, list):
        raw_samples = data.get("contender_samples")
    during_samples: list[Mapping[str, Any]] = []
    if isinstance(raw_samples, list):
        for s in raw_samples:
            if isinstance(s, Mapping) and _is_blocking_during_sample(s):
                during_samples.append(s)

    categories: set[str] = set()
    for s in during_samples:
        categories.update(_extract_sample_categories(s))
    raw_extra_cats = extra.get("midrun_contender_categories")
    if isinstance(raw_extra_cats, (list, tuple, set)):
        for c in raw_extra_cats:
            if isinstance(c, str) and c.strip():
                categories.add(c.strip())

    raw_contended_ticks = extra.get("during_contended_ticks")
    contended_ticks = len(during_samples)
    if _is_real_int(raw_contended_ticks) and int(raw_contended_ticks) > contended_ticks:
        contended_ticks = int(raw_contended_ticks)

    if contended_ticks <= 0:
        return False, None

    # Compute maximum consecutive contended tick streak.
    raw_max_consec = extra.get("during_max_consec_contended")
    if _is_real_int(raw_max_consec) and int(raw_max_consec) >= 0:
        max_consec = int(raw_max_consec)
    elif during_samples:
        max_consec = 1
        cur_consec = 1
        sample_interval = float(extra.get("burden_interval_sec") or 2.0)
        if not math.isfinite(sample_interval) or sample_interval <= 0.0:
            sample_interval = 2.0
        max_consec_gap = max(2.5 * sample_interval, 5.0)
        for prev, curr in zip(during_samples, during_samples[1:]):
            p_idx = prev.get("tick_index")
            c_idx = curr.get("tick_index")
            if _is_real_int(p_idx) and _is_real_int(c_idx):
                is_adj = int(c_idx) <= int(p_idx) + 1
            else:
                p_t = prev.get("t_sec")
                c_t = curr.get("t_sec")
                if _is_real_number(p_t) and _is_real_number(c_t):
                    is_adj = (float(c_t) - float(p_t)) <= max_consec_gap
                else:
                    is_adj = True
            if is_adj:
                cur_consec += 1
                if cur_consec > max_consec:
                    max_consec = cur_consec
            else:
                cur_consec = 1
    else:
        max_consec = 1

    # Compute total ticks for duty-cycle evaluation.
    raw_total_ticks = extra.get("during_total_ticks")
    total_ticks: int | None = None
    if _is_real_int(raw_total_ticks) and int(raw_total_ticks) > 0:
        total_ticks = max(int(raw_total_ticks), contended_ticks)
    else:
        raw_dur = data.get("duration_sec")
        if _is_real_number(raw_dur) and math.isfinite(float(raw_dur)) and float(raw_dur) > 0.0:
            sample_interval = float(extra.get("burden_interval_sec") or 2.0)
            if not math.isfinite(sample_interval) or sample_interval <= 0.0:
                sample_interval = 2.0
            total_ticks = max(contended_ticks, int(round(float(raw_dur) / sample_interval)))

    consec_breach = max_consec >= eff_min_consec
    min_duty_samples = min(2, eff_min_consec)
    duty_breach = (
        total_ticks is not None
        and total_ticks > 0
        and contended_ticks >= min_duty_samples
        and (float(contended_ticks) / float(total_ticks)) >= eff_max_duty
    )

    if not consec_breach and not duty_breach:
        return False, None

    cat_str = ",".join(sorted(categories)) if categories else "external"
    return True, f"midrun_contention:{cat_str}"


def compute_valid_row61(
    receipt: JobReceipt | Mapping[str, Any],
    *,
    cltm_clamp_threshold: float = 0.15,
    max_agx_util_pre_pct: float = 5.0,
    min_midrun_consec_samples: int = 2,
    max_midrun_duty_cycle: float = 0.05,
) -> bool:
    """Evaluate Row-61 benchmark validity invariants on a JobReceipt or receipt dict.

    Returns True iff all recorded hygiene gates pass:
    - ``exit_code == 0`` (and non-empty ``state`` equals ``"succeeded"``),
    - ``quiescence_passed`` is not ``False``,
    - ``quiesce_degraded`` is not ``True``,
    - ``quiescence_contenders_start`` / ``external_contenders_pre`` is ``None`` or ``0``,
    - mid-run ``'during'`` external contender samples stay below duty-cycle / consecutive thresholds,
    - ``swap_delta_mib`` is ``None`` or ``<= 0.0``,
    - ``cltm_clamped`` is not ``True`` and ``gpu_cltm_frac`` is ``None`` or ``<= cltm_clamp_threshold``,
    - ``recovery_count_delta`` / ``agx_recovery_count_delta`` is ``None`` or ``0``,
    - ``agx_util_start_pct`` / ``agx_util_pre_pct`` is ``None`` or ``< max_agx_util_pre_pct``.
    """
    data: Mapping[str, Any] = receipt.to_dict() if isinstance(receipt, JobReceipt) else receipt
    if not isinstance(data, Mapping):
        return False

    if data.get("quiesce_mode") == QuiesceMode.HEADROOM:
        return False

    raw_extra = data.get("extra")
    extra: Mapping[str, Any] = raw_extra if isinstance(raw_extra, Mapping) else {}

    exit_code = data.get("exit_code")
    if not _is_real_int(exit_code) or exit_code != 0:
        return False

    state = data.get("state")
    if isinstance(state, str) and state.strip() and state != str(JobState.SUCCEEDED):
        return False

    for container in (data, extra):
        if container.get("quiescence_passed") is False:
            return False
        if container.get("quiesce_degraded") is True:
            return False

    midrun_invalid, midrun_reason = evaluate_midrun_contention(
        data,
        min_consec_samples=min_midrun_consec_samples,
        max_duty_cycle=max_midrun_duty_cycle,
    )
    if midrun_invalid:
        if isinstance(receipt, JobReceipt):
            receipt.extra["midrun_contended"] = True
            if midrun_reason and "invalid_reason" not in receipt.extra:
                receipt.extra["invalid_reason"] = midrun_reason
        return False

    for container in (data, extra):
        if container.get("midrun_contended") is True:
            return False

    for val in (
        data.get("quiescence_contenders_start"),
        data.get("external_contenders_pre"),
        extra.get("external_contenders_pre"),
    ):
        if val is not None:
            if not _is_real_int(val) or val != 0:
                return False

    swap_delta = data.get("swap_delta_mib")
    if swap_delta is not None:
        if (
            not _is_real_number(swap_delta)
            or not math.isfinite(float(swap_delta))
            or float(swap_delta) > 0.0
        ):
            return False

    for container in (data, extra):
        if container.get("cltm_clamped") is True:
            return False

    gpu_cltm = data.get("gpu_cltm_frac")
    if gpu_cltm is not None:
        if (
            not _is_real_number(gpu_cltm)
            or not math.isfinite(float(gpu_cltm))
            or float(gpu_cltm) > float(cltm_clamp_threshold)
        ):
            return False

    for val in (
        data.get("recovery_count_delta"),
        extra.get("recovery_count_delta"),
        extra.get("agx_recovery_count_delta"),
    ):
        if val is not None:
            if not _is_real_int(val) or val != 0:
                return False

    for val in (
        data.get("agx_util_start_pct"),
        data.get("agx_util_pre_pct"),
        extra.get("agx_util_pre_pct"),
    ):
        if val is not None:
            if (
                not _is_real_number(val)
                or not math.isfinite(float(val))
                or float(val) >= float(max_agx_util_pre_pct)
            ):
                return False

    return True

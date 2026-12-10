"""Command-line interface for fast-worker.

Pure Python 3.12+ standard library only (zero MLX, numpy, or fast_shared imports).
All heavy submodules (``models``, ``protocol``, ``sync``, ``client``, ``coordinator``,
``agent``) are lazily imported inside subcommand handlers so ``fast-worker --help``
starts in well under 60 ms.
"""

from __future__ import annotations

from collections.abc import Sequence
import os
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import argparse

_TOP_LEVEL_HELP = """\
usage: fast-worker [-h] [--url URL] [--token-file TOKEN_FILE]
                   [--state-dir STATE_DIR] [--json]
                   {up,serve,agent,submit,run,status,watch,nodes,node,queues,queue,tune,pause,resume,drain,cancel,logs,receipt,install-service} ...

Hardware-aware zero-dependency job queue for Apple Silicon and Linux.

positional arguments:
  {up,serve,agent,submit,run,status,watch,nodes,node,queues,queue,tune,pause,resume,drain,cancel,logs,receipt,install-service}
    up                  Run coordinator and embedded local worker agent in one process.
    serve               Run the coordinator HTTP daemon only.
    agent               Run a pull worker agent against an existing coordinator.
    submit              Submit a job to the coordinator and print its job ID.
    run                 Submit a job, stream live logs, propagate exit code, and cancel on Ctrl-C.
    status              Show read-only cluster status (never auto-starts or creates files).
    watch               Continuously poll and display read-only cluster status.
    nodes (node)        List or configure worker nodes.
    queues (queue)      List or configure scheduling queues.
    tune                Live-tune scheduling knobs on a queued or pending job.
    pause               Pause a queue.
    resume              Resume a paused queue.
    drain               Drain or undrain a worker node.
    cancel              Cancel a queued or running job.
    logs                Fetch or follow job logs.
    receipt             Display the structured execution receipt for a completed job.
    install-service     Render, install, or load a launchd or rootless systemd --user service unit.

options:
  -h, --help            show this help message and exit
  --url URL             Coordinator base URL (env: FAST_WORKER_URL).
  --token-file TOKEN_FILE
                        Path to bearer token file (env: FAST_WORKER_TOKEN_FILE or FAST_WORKER_TOKEN).
  --state-dir STATE_DIR
                        State directory (env: FAST_WORKER_STATE_DIR; default: $XDG_STATE_HOME/fast-worker or $HOME/.local/state/fast-worker).
  --json                Emit machine-readable JSON output.
"""

# ---------------------------------------------------------------------------
# Pre-Parse Security Guard & Passthrough Argv Splitting
# ---------------------------------------------------------------------------

_FORBIDDEN_TOKEN_MSG = (
    "Error: passing bearer tokens via --token on the command line is forbidden "
    "because process arguments are visible in process listings. "
    "Use --token-file <path>, FAST_WORKER_TOKEN_FILE, or FAST_WORKER_TOKEN instead."
)

_BOOL_SELECTOR_KEYS: frozenset[str] = frozenset({"has_nax", "has_eff_cores", "uses_sme2"})
_FLOAT_SELECTOR_KEYS: frozenset[str] = frozenset({"min_mem_gb"})
_INT_SELECTOR_KEYS: frozenset[str] = frozenset(
    {
        "min_p_cores",
        "min_perf_cores",
        "min_e_cores",
        "min_cpu_cores",
        "min_gpu_cores",
        "min_ane_cores",
    }
)
_LIST_SELECTOR_KEYS: frozenset[str] = frozenset({"tags", "has_weights"})

_RUN_MAX_TRANSIENT_ATTEMPTS: int = 5
_RUN_TRANSIENT_BACKOFF_BASE_SEC: float = 0.25
_RUN_TRANSIENT_BACKOFF_MAX_SEC: float = 2.0
_ZERO_WAIT_IDLE_SLEEP_SEC: float = 0.05


def _check_forbidden_token_arg(argv: Sequence[str]) -> str | None:
    """Reject ``--token`` / ``--token=...`` strictly before ``--``."""
    for arg in argv:
        if arg == "--":
            break
        if arg == "--token" or arg.startswith("--token="):
            return _FORBIDDEN_TOKEN_MSG
    return None


def _split_passthrough_argv(argv: Sequence[str]) -> tuple[list[str], list[str] | None]:
    """Split ``argv`` on the first ``--`` separator so child flags never collide with CLI flags."""
    for idx, arg in enumerate(argv):
        if arg == "--":
            return list(argv[:idx]), list(argv[idx + 1 :])
    return list(argv), None


# ---------------------------------------------------------------------------
# Lazy Module Seam Helpers (Bound to Frozen Wave 2 Section 0.2 / 0.3 / 0.4)
# ---------------------------------------------------------------------------


def _resolve_state_dir(state_dir: str | None = None) -> Any:
    """Resolve canonical state_dir path strictly without creating directories."""
    from pathlib import Path

    try:
        from .client import resolve_state_dir

        return resolve_state_dir(state_dir)
    except ModuleNotFoundError as exc:
        if exc.name != "fast_worker.client":
            raise
    raw = state_dir or os.environ.get("FAST_WORKER_STATE_DIR")
    if raw:
        candidate = Path(raw).expanduser()
    else:
        xdg = os.environ.get("XDG_STATE_HOME")
        if xdg:
            candidate = Path(xdg).expanduser() / "fast-worker"
        else:
            candidate = Path.home() / ".local" / "state" / "fast-worker"
    return Path(os.path.realpath(candidate))


def _load_token(token_file: str | None = None) -> tuple[str | None, Any]:
    from pathlib import Path

    try:
        from .client import load_token

        return load_token(token_file=token_file)
    except ModuleNotFoundError as exc:
        if exc.name != "fast_worker.client":
            raise
    from .protocol import ValidationError

    raw_file = token_file or os.environ.get("FAST_WORKER_TOKEN_FILE")
    if raw_file:
        path = Path(os.path.realpath(Path(raw_file).expanduser()))
        if not path.is_file():
            raise ValidationError(f"token file does not exist: {raw_file}")
        tok = path.read_text(encoding="utf-8").strip()
        if not tok:
            raise ValidationError(f"token file is empty: {raw_file}")
        return tok, path
    env_tok = os.environ.get("FAST_WORKER_TOKEN", "").strip()
    if env_tok:
        return env_tok, None
    return None, None


def _connect_client(
    args: argparse.Namespace,
    *,
    auto_start: bool,
    url_override: str | None = None,
) -> Any | None:
    """Lazily connect via ``fast_worker.client.connect_or_autostart``."""
    target_url = url_override if url_override is not None else getattr(args, "url", None)
    token_file = getattr(args, "token_file", None)
    state_dir = getattr(args, "state_dir", None)
    try:
        from .client import connect_or_autostart

        return connect_or_autostart(
            url=target_url,
            token_file=token_file,
            state_dir=state_dir,
            auto_start=auto_start,
        )
    except ModuleNotFoundError as exc:
        if exc.name != "fast_worker.client":
            raise
        if not auto_start and not (target_url or os.environ.get("FAST_WORKER_URL")):
            resolved = _resolve_state_dir(state_dir)
            if not (resolved / "daemon.json").is_file():
                return None
        from .protocol import FastWorkerError

        raise FastWorkerError(
            "fast_worker.client is not available in this installation"
        ) from exc


def _get_service_renderers() -> tuple[Any, Any, Any]:
    """Lazily import service-unit helpers from ``fast_worker.agent`` (with stdlib fallback)."""
    try:
        from .agent import (
            default_service_path,
            render_launchd_plist,
            render_systemd_unit,
        )

        return render_launchd_plist, render_systemd_unit, default_service_path
    except ModuleNotFoundError as exc:
        if exc.name != "fast_worker.agent":
            raise
        return (
            _fallback_render_launchd_plist,
            _fallback_render_systemd_unit,
            _fallback_default_service_path,
        )


def _fallback_default_service_path(*, role: str, platform_kind: str) -> Any:
    from pathlib import Path

    if platform_kind == "launchd":
        return Path.home() / "Library" / "LaunchAgents" / f"com.fast-silicon.fast-worker.{role}.plist"
    xdg_cfg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg_cfg).expanduser() if xdg_cfg else (Path.home() / ".config")
    return base / "systemd" / "user" / f"fast-worker-{role}.service"


def _fallback_render_launchd_plist(
    *,
    role: str,
    program_args: Sequence[str],
    state_dir: Any,
    label: str | None = None,
    env_path: str | None = None,
) -> str:
    import plistlib

    resolved_state = str(state_dir)
    payload: dict[str, Any] = {
        "Label": label or f"com.fast-silicon.fast-worker.{role}",
        "ProcessType": "Interactive",
        "ProgramArguments": [str(a) for a in program_args],
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ThrottleInterval": 5,
        "StandardOutPath": os.path.join(resolved_state, f"launchd-{role}.stdout.log"),
        "StandardErrorPath": os.path.join(resolved_state, f"launchd-{role}.stderr.log"),
        "EnvironmentVariables": {
            "PATH": env_path or os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        },
    }
    return plistlib.dumps(payload, fmt=plistlib.FMT_XML, sort_keys=True).decode("utf-8")


def _systemd_escape_arg(arg: str) -> str:
    if not arg or any(ch.isspace() or ch in "\"'\\$" for ch in arg):
        escaped = arg.replace("\\", "\\\\").replace('"', '\\"').replace("$", "$$")
        return f'"{escaped}"'
    return arg


def _fallback_render_systemd_unit(
    *,
    role: str,
    program_args: Sequence[str],
    state_dir: Any,
    description: str | None = None,
) -> str:
    del state_dir
    exec_start = " ".join(_systemd_escape_arg(str(a)) for a in program_args)
    desc = description or f"fast-worker ({role})"
    return (
        "[Unit]\n"
        f"Description={desc}\n"
        "After=network-online.target\n"
        "\n"
        "[Service]\n"
        "Type=simple\n"
        f"ExecStart={exec_start}\n"
        "Restart=on-failure\n"
        "RestartSec=5\n"
        "TimeoutStopSec=45\n"
        "KillMode=mixed\n"
        "\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


# ---------------------------------------------------------------------------
# Parsing & Formatting Helpers
# ---------------------------------------------------------------------------


def _emit_json(payload: Any, *, stream: Any = None) -> None:
    import json

    out = sys.stdout if stream is None else stream
    out.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    out.flush()


def _parse_bool_str(raw: str, key: str) -> bool:
    low = raw.strip().lower()
    if low in ("true", "1", "yes", "on"):
        return True
    if low in ("false", "0", "no", "off"):
        return False
    from .protocol import ValidationError

    raise ValidationError(f"selector {key!r} expects a boolean value, got {raw!r}")


def _parse_selectors(items: Sequence[str] | None) -> dict[str, Any]:
    """Parse repeatable ``K=V`` selector flags with typed coercion."""
    import math
    from .protocol import ValidationError

    result: dict[str, Any] = {}
    if not items:
        return result
    for entry in items:
        if "=" not in entry:
            raise ValidationError(f"selector must use KEY=VALUE syntax, got {entry!r}")
        raw_key, raw_val = entry.split("=", 1)
        key = raw_key.strip()
        val = raw_val.strip()
        if not key:
            raise ValidationError(f"selector key cannot be empty in {entry!r}")
        if key in _BOOL_SELECTOR_KEYS:
            result[key] = _parse_bool_str(val, key)
        elif key in _FLOAT_SELECTOR_KEYS:
            try:
                fval = float(val)
            except ValueError as exc:
                raise ValidationError(
                    f"selector {key!r} expects a finite float, got {val!r}"
                ) from exc
            if not math.isfinite(fval):
                raise ValidationError(f"selector {key!r} expects a finite float, got {val!r}")
            result[key] = fval
        elif key in _INT_SELECTOR_KEYS:
            try:
                result[key] = int(val)
            except ValueError as exc:
                raise ValidationError(
                    f"selector {key!r} expects an integer, got {val!r}"
                ) from exc
        elif key in _LIST_SELECTOR_KEYS:
            parsed = [part.strip() for part in val.split(",") if part.strip()]
            existing = list(result.get(key, []))
            for item in parsed:
                if item not in existing:
                    existing.append(item)
            result[key] = existing
        else:
            result[key] = val
    return result


def _parse_env_vars(items: Sequence[str] | None) -> dict[str, str]:
    from .protocol import ValidationError

    env_map: dict[str, str] = {}
    if not items:
        return env_map
    for item in items:
        if "=" not in item:
            raise ValidationError(f"--env must use KEY=VALUE syntax, got {item!r}")
        key, val = item.split("=", 1)
        if not key.strip():
            raise ValidationError(f"--env key cannot be empty in {item!r}")
        env_map[key] = val
    return env_map


def _parse_pin_cores(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    from .protocol import ValidationError

    cores: list[int] = []
    for token in raw.split(","):
        part = token.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-", 1)
            try:
                lo = int(bounds[0].strip())
                hi = int(bounds[1].strip())
            except ValueError as exc:
                raise ValidationError(f"invalid --pin-cores range: {part!r}") from exc
            if lo < 0 or hi < lo:
                raise ValidationError(f"invalid --pin-cores range: {part!r}")
            cores.extend(range(lo, hi + 1))
        else:
            try:
                cid = int(part)
            except ValueError as exc:
                raise ValidationError(f"invalid --pin-cores value: {part!r}") from exc
            if cid < 0:
                raise ValidationError(f"invalid --pin-cores value: {part!r}")
            cores.append(cid)
    if not cores:
        raise ValidationError("--pin-cores cannot be empty")
    return cores


def _parse_depends_on(items: Sequence[str] | None) -> list[str]:
    deps: list[str] = []
    if not items:
        return deps
    for item in items:
        for part in item.split(","):
            jid = part.strip()
            if jid and jid not in deps:
                deps.append(jid)
    return deps


def _infer_profile(args: argparse.Namespace) -> str:
    if args.profile is not None:
        return str(args.profile)
    if args.queue:
        q = str(args.queue).strip().lower()
        if q == "bench" or q.startswith("bench"):
            return "bench"
        if q == "cpu" or q.startswith("cpu"):
            return "cpu"
        if q == "ane" or q.startswith("ane"):
            return "ane"
        if q == "gpu" or q.startswith("gpu"):
            return "gpu"
    if args.workload_class:
        wc = str(args.workload_class)
        if wc == "exclusive_bench":
            return "bench"
        if wc in ("cpu_compute", "cpu_io"):
            return "cpu"
        if wc in ("ane_light", "ane_heavy"):
            return "ane"
    return "gpu"


def _build_job_spec(args: argparse.Namespace, cmd: list[str]) -> Any:
    """Resolve profile + explicit overrides into a locally validated ``JobSpec``."""
    from .models import JobSpec
    from .protocol import ValidationError

    if not cmd:
        raise ValidationError("a command is required (pass after '--', e.g. -- python script.py)")

    profile = _infer_profile(args)
    overrides: dict[str, Any] = {}

    simple_fields = (
        ("queue", args.queue),
        ("workload_class", args.workload_class),
        ("label", args.label),
        ("group", args.group),
        ("priority", args.priority),
        ("est_sec", args.est_sec),
        ("max_wait_sec", args.max_wait_sec),
        ("max_jumps", args.max_jumps),
        ("timeout_sec", args.timeout_sec),
        ("kill_grace_sec", args.kill_grace_sec),
        ("cpu_cores", args.cpu_cores),
        ("cpu_threads", args.cpu_threads),
        ("core_tier", args.core_tier),
        ("mem_gb", args.mem_gb),
        ("mem_limit_gb", args.mem_limit_gb),
        ("min_free_mem_gb", args.min_free_mem_gb),
        ("quiesce", args.quiesce),
        ("demotable", args.demotable),
        ("pausable", args.pausable),
        ("dvfs_prewarm_hint", args.dvfs_prewarm),
        ("on_dep_fail", args.on_dep_fail),
        ("retries", args.retries),
        ("retry_backoff_sec", args.retry_backoff_sec),
        ("retry_on_lease_loss", args.retry_on_lease_loss),
        ("sync_mode", args.sync_mode),
        ("python_mode", args.python_mode),
    )
    for field_name, value in simple_fields:
        if value is not None:
            overrides[field_name] = value

    if args.pin_cores is not None:
        overrides["pin_cores"] = _parse_pin_cores(args.pin_cores)
    if args.env is not None:
        overrides["env"] = _parse_env_vars(args.env)
    if args.require is not None:
        overrides["require"] = _parse_selectors(args.require)
    if args.prefer is not None:
        overrides["prefer"] = _parse_selectors(args.prefer)
    if args.depends_on is not None:
        overrides["depends_on"] = _parse_depends_on(args.depends_on)
    if args.artifact is not None:
        from .sync import _validate_artifact_pattern

        for pat in args.artifact:
            _validate_artifact_pattern(pat)
        overrides["artifacts"] = list(args.artifact)

    effective_sync = overrides.get("sync_mode", "none")
    if effective_sync == "none":
        raw_cwd = args.cwd if args.cwd is not None else os.getcwd()
        overrides["cwd"] = os.path.realpath(raw_cwd)
    elif args.cwd is not None:
        overrides["cwd"] = os.path.realpath(args.cwd)

    spec = JobSpec.from_profile(profile, cmd, **overrides)
    spec.validate()
    return spec


def _exit_code_for_job(job: Any) -> int:
    """Exact exit code mapping for ``fast-worker run`` (Wave 2 Section 3.4)."""
    from .models import JobState

    state = job.state if isinstance(job.state, JobState) else JobState(str(job.state))
    if state == JobState.SUCCEEDED:
        return 0
    if state == JobState.FAILED:
        if isinstance(job.exit_code, int) and not isinstance(job.exit_code, bool) and job.exit_code != 0:
            code = int(job.exit_code)
            if code < 0:
                return min(255, max(1, 128 + (-code)))
            if 1 <= code <= 255:
                return code
            masked = code & 0xFF
            return masked if masked != 0 else 1
        return 1
    if state == JobState.TIMED_OUT:
        return 124
    if state == JobState.CANCELLED:
        return 130
    if state == JobState.MEM_LIMIT_EXCEEDED:
        return 137
    if state == JobState.LEASE_LOST:
        return 75
    if state == JobState.DEP_FAILED:
        return 1
    return 1


def _rewrite_wildcard_loopback_url(url: str) -> str:
    """Rewrite wildcard bind hosts (``0.0.0.0`` / ``::``) to loopback for local embedded clients."""
    from urllib.parse import urlsplit, urlunsplit

    parsed = urlsplit(url)
    host = parsed.hostname
    if host == "0.0.0.0":
        new_host = "127.0.0.1"
    elif host in ("::", "0:0:0:0:0:0:0:0"):
        new_host = "[::1]"
    else:
        return url

    userinfo = ""
    if parsed.username is not None:
        userinfo = parsed.username
        if parsed.password is not None:
            userinfo += f":{parsed.password}"
        userinfo += "@"
    port_part = f":{parsed.port}" if parsed.port is not None else ""
    netloc = f"{userinfo}{new_host}{port_part}"
    return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))


def _is_transient_run_error(exc: BaseException) -> bool:
    """Return True iff ``exc`` is a transient transport/5xx error safe to retry in ``run``."""
    from .protocol import FastWorkerError

    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if any(cls.__name__ == "CoordinatorUnreachableError" for cls in type(exc).__mro__):
        return True
    try:
        from .client import CoordinatorUnreachableError

        if isinstance(exc, CoordinatorUnreachableError):
            return True
    except (ModuleNotFoundError, ImportError):
        pass
    if isinstance(exc, FastWorkerError):
        status = getattr(exc, "status_code", None)
        return isinstance(status, int) and status >= 500
    return False


def _require_client(args: argparse.Namespace, *, auto_start: bool, url_override: str | None = None) -> Any:
    client = _connect_client(args, auto_start=auto_start, url_override=url_override)
    if client is None:
        resolved = _resolve_state_dir(getattr(args, "state_dir", None))
        sys.stderr.write(
            f"Error: fast-worker coordinator is not running (state_dir={resolved}). "
            "Start it with 'fast-worker up' or specify --url / FAST_WORKER_URL.\n"
        )
        return None
    return client


def _format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            if i < len(widths):
                widths[i] = max(widths[i], len(cell))
    header_line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    sep_line = "  ".join("-" * widths[i] for i in range(len(headers)))
    lines = [header_line, sep_line]
    for row in rows:
        lines.append("  ".join(str(cell).ljust(widths[i]) for i, cell in enumerate(row)))
    return "\n".join(lines)


def _format_nodes_text(nodes: Sequence[Any]) -> str:
    if not nodes:
        return "(no registered nodes)"
    rows: list[list[str]] = []
    for n in nodes:
        tel = n.telemetry
        free_uma = f"{tel.free_uma_gb:.1f}G" if tel.free_uma_gb is not None else "-"
        drain_flag = "yes" if n.config.drain else "no"
        rows.append(
            [
                str(n.node_id),
                str(n.status),
                str(tel.burden_state),
                f"{n.caps.os}/{n.caps.arch}",
                n.caps.chip_family or n.caps.hw_model or "-",
                free_uma,
                str(tel.thermal_state),
                str(tel.active_jobs),
                drain_flag,
            ]
        )
    return _format_table(
        ["NODE", "STATUS", "BURDEN", "OS/ARCH", "CHIP", "FREE_UMA", "THERMAL", "ACTIVE", "DRAIN"],
        rows,
    )


def _format_queues_text(queues: Sequence[Any]) -> str:
    if not queues:
        return "(no queues)"
    rows: list[list[str]] = []
    for q in queues:
        rows.append(
            [
                str(q.name),
                "paused" if q.paused else "active",
                str(q.max_concurrent),
                f"{q.aging_half_life_sec:.0f}s",
                str(q.bopf_max_jumps),
                f"dec={q.coexec_cpu_during_gpu_decode},pre={q.coexec_cpu_during_gpu_prefill},ane={q.coexec_ane_light_during_gpu}",
            ]
        )
    return _format_table(
        ["QUEUE", "STATE", "MAX_CONC", "HALF_LIFE", "MAX_JUMPS", "COEXEC"],
        rows,
    )


def _format_jobs_text(jobs: Sequence[Any]) -> str:
    if not jobs:
        return "(no jobs)"
    rows: list[list[str]] = []
    for j in jobs:
        cmd_preview = " ".join(j.cmd)
        if len(cmd_preview) > 48:
            cmd_preview = cmd_preview[:45] + "..."
        label_or_cmd = j.label or cmd_preview
        rows.append(
            [
                str(j.job_id),
                str(j.state),
                str(j.queue),
                str(j.priority),
                str(j.workload_class),
                str(j.node_id or "-"),
                label_or_cmd,
            ]
        )
    return _format_table(
        ["JOB_ID", "STATE", "QUEUE", "PRIO", "CLASS", "NODE", "LABEL/CMD"],
        rows,
    )


def _format_status_text(st: Any, *, include_why: bool = False) -> str:
    sections: list[str] = [
        "Nodes:",
        _format_nodes_text(st.nodes),
        "",
        "Queues:",
        _format_queues_text(st.queues),
        "",
        "Jobs:",
        _format_jobs_text(st.jobs),
    ]
    if include_why and st.rankings:
        rank_rows: list[list[str]] = []
        for idx, entry in enumerate(st.rankings, start=1):
            rank_rows.append(
                [
                    str(idx),
                    str(entry.get("job_id", "")),
                    str(entry.get("queue", "")),
                    str(entry.get("summary", "")),
                ]
            )
        sections.extend(
            [
                "",
                "Scheduler Rankings (--why):",
                _format_table(["RANK", "JOB_ID", "QUEUE", "WHY"], rank_rows),
            ]
        )
    return "\n".join(sections)


def _format_receipt_text(receipt: dict[str, Any]) -> str:
    lines: list[str] = []
    preferred_order = (
        "schema_version",
        "job_id",
        "node_id",
        "attempt",
        "fencing_token",
        "queue",
        "workload_class",
        "state",
        "exit_code",
        "failure_reason",
        "duration_sec",
        "queue_wait_sec",
        "swap_start_mib",
        "swap_end_mib",
        "swap_delta_mib",
        "free_uma_start_gb",
        "free_uma_end_gb",
        "peak_rss_mib",
        "peak_phys_footprint_mib",
        "agx_util_start_pct",
        "agx_util_end_pct",
        "gpu_cltm_frac",
        "thermal_state_start",
        "thermal_state_end",
        "quiesce_mode",
        "quiescence_contenders_start",
        "evicted_servers",
        "placement_backend",
        "core_tier_applied",
        "pinned_cores",
        "demotions_count",
        "legacy_lock_path",
        "artifact_names",
    )
    seen: set[str] = set()
    for key in preferred_order:
        if key in receipt:
            seen.add(key)
            lines.append(f"{key}: {receipt[key]}")
    for key in sorted(receipt.keys()):
        if key not in seen:
            lines.append(f"{key}: {receipt[key]}")
    return "\n".join(lines)


def _install_stop_signals(stop_event: Any, received_sig: list[int]) -> list[tuple[int, Any]]:
    """Install lightweight signal handlers (main thread only) that ONLY set ``stop_event``."""
    import signal
    import threading

    if threading.current_thread() is not threading.main_thread():
        return []

    def _handler(signum: int, _frame: Any) -> None:
        if not received_sig:
            received_sig.append(signum)
        stop_event.set()

    previous: list[tuple[int, Any]] = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        old = signal.getsignal(sig)
        previous.append((sig, old))
        signal.signal(sig, _handler)
    return previous


def _restore_signals(previous: Sequence[tuple[int, Any]]) -> None:
    import signal

    for sig, old in previous:
        signal.signal(sig, old)


# ---------------------------------------------------------------------------
# Subcommand Handlers
# ---------------------------------------------------------------------------


def _cmd_up(args: argparse.Namespace) -> int:
    from pathlib import Path
    import threading

    from .agent import AgentConfig, WorkerAgent
    from .client import HttpCoordinatorClient
    from .coordinator import CoordinatorConfig, CoordinatorServer

    state_dir = _resolve_state_dir(args.state_dir)
    token, token_path = _load_token(args.token_file)

    coord_cfg = CoordinatorConfig(
        state_dir=state_dir,
        bind_host=args.bind,
        port=args.port,
        db_path=Path(os.path.realpath(args.db)) if args.db else None,
        token=token,
        token_path=token_path,
        write_daemon_json=not args.no_daemon_json,
        max_total_log_mib=args.max_total_log_mib,
        retention_days=args.retention_days,
    )
    server = CoordinatorServer(coord_cfg)
    server.start()

    agent: Any | None = None
    prev_signals: list[tuple[int, Any]] = []
    try:
        legacy_lock = None if args.no_legacy_lock else args.legacy_lock
        agent_cfg = AgentConfig(
            state_dir=state_dir,
            node_id=args.node_id,
            gpu_slots=args.gpu_slots,
            cpu_slots=args.cpu_slots,
            ane_slots=args.ane_slots,
            legacy_gpu_lock_path=legacy_lock,
            evict_server_urls=tuple(args.evict_server or ()),
            tags=tuple(args.tag or ()),
            has_weights=tuple(args.has_weights or ()),
            weights_dirs=tuple(args.weights_dir or ()),
            max_uma_fraction=args.max_uma_fraction,
            lease_ttl_sec=args.lease_ttl_sec,
            drain_grace_sec=args.drain_grace_sec,
        )

        agent_url = _rewrite_wildcard_loopback_url(server.url)
        client = HttpCoordinatorClient(agent_url, server.token)
        agent = WorkerAgent(client, agent_cfg)

        stop_event = threading.Event()
        received_sig: list[int] = []
        prev_signals = _install_stop_signals(stop_event, received_sig)
        agent.start()
        if args.json:
            _emit_json(
                {
                    "role": "up",
                    "url": server.url,
                    "port": server.port,
                    "node_id": agent.node_id,
                    "state_dir": str(state_dir),
                    "instance_id": server.instance_id,
                }
            )
        else:
            sys.stdout.write(
                f"fast-worker up: coordinator={server.url} node={agent.node_id} state_dir={state_dir}\n"
            )
            sys.stdout.flush()
        while not stop_event.wait(timeout=0.5):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        if prev_signals:
            _restore_signals(prev_signals)
        try:
            if agent is not None:
                agent.shutdown(grace_sec=args.drain_grace_sec)
        finally:
            server.shutdown()
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from pathlib import Path
    import threading

    from .coordinator import CoordinatorConfig, CoordinatorServer

    state_dir = _resolve_state_dir(args.state_dir)
    token, token_path = _load_token(args.token_file)

    coord_cfg = CoordinatorConfig(
        state_dir=state_dir,
        bind_host=args.bind,
        port=args.port,
        db_path=Path(os.path.realpath(args.db)) if args.db else None,
        token=token,
        token_path=token_path,
        write_daemon_json=not args.no_daemon_json,
        max_total_log_mib=args.max_total_log_mib,
        retention_days=args.retention_days,
    )
    server = CoordinatorServer(coord_cfg)
    server.start()

    prev_signals: list[tuple[int, Any]] = []
    try:
        stop_event = threading.Event()
        received_sig: list[int] = []
        prev_signals = _install_stop_signals(stop_event, received_sig)
        if args.json:
            _emit_json(
                {
                    "role": "serve",
                    "url": server.url,
                    "port": server.port,
                    "state_dir": str(state_dir),
                    "instance_id": server.instance_id,
                }
            )
        else:
            sys.stdout.write(
                f"fast-worker coordinator listening on {server.url} (state_dir={state_dir})\n"
            )
            sys.stdout.flush()
        while not stop_event.wait(timeout=0.5):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        if prev_signals:
            _restore_signals(prev_signals)
        server.shutdown()
    return 0


def _cmd_agent(args: argparse.Namespace) -> int:
    import threading

    from .agent import AgentConfig, WorkerAgent

    url_override = args.coordinator or args.url
    client = _require_client(args, auto_start=False, url_override=url_override)
    if client is None:
        return 1

    state_dir = _resolve_state_dir(args.state_dir)
    legacy_lock = None if args.no_legacy_lock else args.legacy_lock
    agent_cfg = AgentConfig(
        state_dir=state_dir,
        node_id=args.node_id,
        gpu_slots=args.gpu_slots,
        cpu_slots=args.cpu_slots,
        ane_slots=args.ane_slots,
        legacy_gpu_lock_path=legacy_lock,
        evict_server_urls=tuple(args.evict_server or ()),
        tags=tuple(args.tag or ()),
        has_weights=tuple(args.has_weights or ()),
        weights_dirs=tuple(args.weights_dir or ()),
        max_uma_fraction=args.max_uma_fraction,
        lease_ttl_sec=args.lease_ttl_sec,
        drain_grace_sec=args.drain_grace_sec,
    )
    agent = WorkerAgent(client, agent_cfg)

    stop_event = threading.Event()
    received_sig: list[int] = []
    prev_signals = _install_stop_signals(stop_event, received_sig)
    try:
        agent.start()
        if args.json:
            _emit_json(
                {
                    "role": "agent",
                    "node_id": agent.node_id,
                    "state_dir": str(state_dir),
                }
            )
        else:
            sys.stdout.write(f"fast-worker agent started: node={agent.node_id}\n")
            sys.stdout.flush()
        while not stop_event.wait(timeout=0.5):
            pass
    except KeyboardInterrupt:
        stop_event.set()
    finally:
        _restore_signals(prev_signals)
        agent.shutdown(grace_sec=args.drain_grace_sec)
    return 0


def _prepare_and_submit(args: argparse.Namespace, cmd: list[str]) -> tuple[Any, Any]:
    """Build & validate JobSpec locally FIRST, then connect, pack/upload bundle, and submit."""
    from pathlib import Path

    # Validate locally BEFORE hitting coordinator or packing any bundle!
    spec = _build_job_spec(args, cmd)

    client = _connect_client(args, auto_start=True)
    if client is None:
        from .protocol import FastWorkerError

        raise FastWorkerError("failed to connect to fast-worker coordinator")

    if spec.sync_mode == "bundle":
        from .sync import syncer_for_mode

        syncer = syncer_for_mode("bundle")
        source_dir = Path(os.path.realpath(args.cwd or os.getcwd()))
        bundle_id = syncer.prepare_submit(
            source_dir,
            client,
            include_globs=tuple(args.bundle_include or ()),
            exclude_globs=tuple(args.bundle_exclude or ()),
        )
        spec.bundle_id = bundle_id
        spec.validate()

    job = client.submit_job(spec)
    return client, job


def _cmd_submit(args: argparse.Namespace, cmd: list[str]) -> int:
    _client, job = _prepare_and_submit(args, cmd)
    if args.json:
        _emit_json(job.to_dict())
    else:
        sys.stdout.write(f"{job.job_id}\n")
        sys.stdout.flush()
    return 0


def _cmd_run(args: argparse.Namespace, cmd: list[str]) -> int:
    from pathlib import Path
    import signal
    import threading
    import time

    from .models import TERMINAL_JOB_STATES
    from .protocol import MAX_LOG_READ_LIMIT, FastWorkerError

    client, job = _prepare_and_submit(args, cmd)
    job_id = job.job_id

    interrupted_event = threading.Event()
    received_sig: list[int] = []
    prev_signals = _install_stop_signals(interrupted_event, received_sig)

    offset = 0
    log_wait_ms = max(0, int(args.log_wait_ms))
    consecutive_errors = 0
    final: Any | None = None

    def _on_transient_error(exc: Exception) -> None:
        nonlocal consecutive_errors
        consecutive_errors += 1
        if consecutive_errors >= _RUN_MAX_TRANSIENT_ATTEMPTS:
            raise FastWorkerError(
                f"lost connection to coordinator for job {job_id} after "
                f"{consecutive_errors} attempts ({exc}); "
                f"reattach with: fast-worker logs -f {job_id}",
                status_code=503,
                error_code="coordinator_unreachable",
            ) from exc
        delay = min(
            _RUN_TRANSIENT_BACKOFF_MAX_SEC,
            _RUN_TRANSIENT_BACKOFF_BASE_SEC * (2 ** (consecutive_errors - 1)),
        )
        interrupted_event.wait(timeout=delay)

    try:
        while not interrupted_event.is_set():
            try:
                if args.no_logs:
                    cur = client.get_job(job_id)
                    consecutive_errors = 0
                    if cur.state in TERMINAL_JOB_STATES:
                        final = cur
                        break
                    interrupted_event.wait(timeout=max(0.05, args.poll_interval))
                else:
                    chunk = client.read_job_logs(
                        job_id,
                        offset=offset,
                        limit=MAX_LOG_READ_LIMIT,
                        wait_ms=log_wait_ms,
                    )
                    consecutive_errors = 0
                    if chunk.data:
                        if not args.json:
                            sys.stdout.write(chunk.data)
                            sys.stdout.flush()
                    advanced = chunk.next_offset > offset
                    offset = chunk.next_offset
                    if chunk.eof:
                        break
                    if log_wait_ms == 0 and not chunk.data and not advanced:
                        interrupted_event.wait(timeout=_ZERO_WAIT_IDLE_SLEEP_SEC)
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                if not _is_transient_run_error(exc):
                    raise
                _on_transient_error(exc)

        while final is None and not interrupted_event.is_set():
            try:
                final = client.get_job(job_id)
                consecutive_errors = 0
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                if not _is_transient_run_error(exc):
                    raise
                _on_transient_error(exc)
    except KeyboardInterrupt:
        if not received_sig:
            received_sig.append(signal.SIGINT)
        interrupted_event.set()
    finally:
        _restore_signals(prev_signals)

    if interrupted_event.is_set():
        sig = received_sig[0] if received_sig else signal.SIGINT
        sig_exit = 143 if sig == signal.SIGTERM else 130
        sig_reason = "sigterm" if sig == signal.SIGTERM else "sigint"

        if args.detach_on_interrupt:
            if not args.quiet:
                sys.stderr.write(f"[fast-worker] Detached from job {job_id}\n")
                sys.stderr.flush()
            if args.json:
                _emit_json(
                    {
                        "job_id": job_id,
                        "detached": True,
                        "exit_code": sig_exit,
                    }
                )
            return sig_exit

        try:
            client.cancel_job(job_id, reason=sig_reason)
        except Exception as exc:
            if not args.quiet:
                sys.stderr.write(
                    f"[fast-worker] Warning: cancel request failed for {job_id}: {exc}\n"
                )
                sys.stderr.flush()

        # Drain trailing logs up to 2.0s so child shutdown output is visible.
        if not args.no_logs:
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                rem_ms = max(50, int((deadline - time.monotonic()) * 1000))
                t_call = time.monotonic()
                try:
                    chunk = client.read_job_logs(
                        job_id,
                        offset=offset,
                        limit=MAX_LOG_READ_LIMIT,
                        wait_ms=min(250, rem_ms),
                    )
                except Exception:
                    break
                if chunk.data and not args.json:
                    sys.stdout.write(chunk.data)
                    sys.stdout.flush()
                advanced = chunk.next_offset > offset
                offset = chunk.next_offset
                if chunk.eof:
                    break
                if not chunk.data and not advanced and (time.monotonic() - t_call) < 0.05:
                    break

        if args.json:
            _emit_json(
                {
                    "job_id": job_id,
                    "cancelled": True,
                    "reason": sig_reason,
                    "exit_code": sig_exit,
                }
            )
        return sig_exit

    assert final is not None

    downloaded: list[str] = []
    if final.artifact_ids and (args.artifact or args.artifact_out):
        from .sync import syncer_for_mode

        dest_dir = Path(os.path.realpath(args.artifact_out or "."))
        syncer = syncer_for_mode(final.sync_mode)
        paths = syncer.download_artifacts(final, dest_dir, client)
        downloaded = [str(p) for p in paths]

    rc = _exit_code_for_job(final)
    if args.json:
        payload: dict[str, Any] = {
            "job": final.to_dict(),
            "exit_code": rc,
        }
        if downloaded:
            payload["downloaded_artifacts"] = downloaded
        _emit_json(payload)
    return rc


def _render_status_once(args: argparse.Namespace) -> int:
    # STRICTLY READ-ONLY: auto_start=False, zero directory/file creation!
    client = _connect_client(args, auto_start=False)
    if client is None:
        resolved = _resolve_state_dir(args.state_dir)
        if args.json:
            _emit_json(
                {
                    "running": False,
                    "state_dir": str(resolved),
                    "nodes": [],
                    "queues": [],
                    "jobs": [],
                    "rankings": [],
                }
            )
        else:
            sys.stdout.write(f"fast-worker coordinator: not running (state_dir={resolved})\n")
            sys.stdout.flush()
        return 0

    st = client.status(
        include_why=args.why,
        include_terminal=args.include_terminal,
        queue=args.queue,
        limit=args.limit,
    )
    if args.json:
        payload = st.to_dict()
        payload["running"] = True
        _emit_json(payload)
    else:
        sys.stdout.write(_format_status_text(st, include_why=args.why) + "\n")
        sys.stdout.flush()
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    return _render_status_once(args)


def _cmd_watch(args: argparse.Namespace) -> int:
    import threading

    stop_event = threading.Event()
    received_sig: list[int] = []
    prev_signals = _install_stop_signals(stop_event, received_sig)
    interval = max(0.1, float(args.interval))
    try:
        while not stop_event.is_set():
            if sys.stdout.isatty() and not args.json and not args.once:
                sys.stdout.write("\033[2J\033[H")
            _render_status_once(args)
            if args.once:
                break
            stop_event.wait(timeout=interval)
    except KeyboardInterrupt:
        pass
    finally:
        _restore_signals(prev_signals)
    return 0


def _cmd_nodes(args: argparse.Namespace) -> int:
    from .protocol import ValidationError

    client = _require_client(args, auto_start=False)
    if client is None:
        return 1

    action = getattr(args, "nodes_action", None) or "list"
    if action == "list":
        nodes = client.list_nodes()
        if args.json:
            _emit_json({"nodes": [n.to_dict() for n in nodes]})
        else:
            sys.stdout.write(_format_nodes_text(nodes) + "\n")
            sys.stdout.flush()
        return 0

    if action == "drain":
        rec = client.update_node(args.node_id, {"drain": not args.undrain})
        if args.json:
            _emit_json(rec.to_dict())
        else:
            verb = "undrained" if args.undrain else "draining"
            sys.stdout.write(f"node {rec.node_id}: {verb}\n")
            sys.stdout.flush()
        return 0

    if action == "set":
        updates: dict[str, Any] = {}
        if args.drain is not None:
            updates["drain"] = args.drain
        if args.max_uma_fraction is not None:
            updates["max_uma_fraction"] = args.max_uma_fraction
        if args.swap_delta_halt_mib is not None:
            updates["swap_delta_halt_mib"] = args.swap_delta_halt_mib
        if args.thermal_backpressure_level is not None:
            updates["thermal_backpressure_level"] = args.thermal_backpressure_level
        if args.cltm_clamp_threshold is not None:
            updates["cltm_clamp_threshold"] = args.cltm_clamp_threshold
        if args.no_legacy_lock:
            updates["legacy_gpu_lock_path"] = None
        elif args.legacy_lock is not None:
            updates["legacy_gpu_lock_path"] = args.legacy_lock
        if args.clear_evict_servers:
            updates["evict_server_urls"] = []
        elif args.evict_server is not None:
            updates["evict_server_urls"] = list(args.evict_server)
        if args.max_log_mib is not None:
            updates["max_log_mib"] = args.max_log_mib
        if args.clear_tags:
            updates["tags"] = []
        elif args.tag is not None:
            updates["tags"] = list(args.tag)
        if args.status is not None:
            updates["status"] = args.status

        if not updates:
            raise ValidationError("nodes set requires at least one setting flag to update")

        rec = client.update_node(args.node_id, updates)
        if args.json:
            _emit_json(rec.to_dict())
        else:
            sys.stdout.write(f"updated node {rec.node_id}: {', '.join(sorted(updates))}\n")
            sys.stdout.flush()
        return 0

    raise ValidationError(f"unknown nodes action: {action!r}")


def _cmd_queues(args: argparse.Namespace) -> int:
    from .protocol import ValidationError

    client = _require_client(args, auto_start=False)
    if client is None:
        return 1

    action = getattr(args, "queues_action", None) or "list"
    if action == "list":
        queues = client.list_queues()
        if args.json:
            _emit_json({"queues": [q.to_dict() for q in queues]})
        else:
            sys.stdout.write(_format_queues_text(queues) + "\n")
            sys.stdout.flush()
        return 0

    if action == "set":
        updates: dict[str, Any] = {}
        mapping = (
            ("paused", args.paused),
            ("max_concurrent", args.max_concurrent),
            ("aging_half_life_sec", args.aging_half_life_sec),
            ("bopf_max_jumps", args.bopf_max_jumps),
            ("default_quiesce", args.default_quiesce),
            ("default_core_tier", args.default_core_tier),
            ("coexec_cpu_during_gpu_decode", args.coexec_cpu_during_gpu_decode),
            ("coexec_cpu_during_gpu_prefill", args.coexec_cpu_during_gpu_prefill),
            ("coexec_ane_light_during_gpu", args.coexec_ane_light_during_gpu),
        )
        for key, val in mapping:
            if val is not None:
                updates[key] = val
        if not updates:
            raise ValidationError("queues set requires at least one setting flag to update")

        cfg = client.update_queue(args.name, updates)
        if args.json:
            _emit_json(cfg.to_dict())
        else:
            sys.stdout.write(f"updated queue {cfg.name}: {', '.join(sorted(updates))}\n")
            sys.stdout.flush()
        return 0

    raise ValidationError(f"unknown queues action: {action!r}")


def _cmd_tune(args: argparse.Namespace) -> int:
    from .protocol import ValidationError

    updates: dict[str, Any] = {}
    mapping = (
        ("priority", args.priority),
        ("est_sec", args.est_sec),
        ("max_wait_sec", args.max_wait_sec),
        ("max_jumps", args.max_jumps),
        ("queue", args.queue),
        ("quiesce", args.quiesce),
        ("core_tier", args.core_tier),
        ("timeout_sec", args.timeout_sec),
    )
    for key, val in mapping:
        if val is not None:
            updates[key] = val
    if args.require is not None:
        updates["require"] = _parse_selectors(args.require)
    if args.prefer is not None:
        updates["prefer"] = _parse_selectors(args.prefer)

    if not updates:
        raise ValidationError("tune requires at least one field flag to update")

    client = _require_client(args, auto_start=False)
    if client is None:
        return 1

    rec = client.tune_job(args.job_id, updates)
    if args.json:
        _emit_json(rec.to_dict())
    else:
        sys.stdout.write(f"tuned job {rec.job_id}: {', '.join(sorted(updates))}\n")
        sys.stdout.flush()
    return 0


def _cmd_pause(args: argparse.Namespace) -> int:
    client = _require_client(args, auto_start=False)
    if client is None:
        return 1
    cfg = client.update_queue(args.queue_name, {"paused": True})
    if args.json:
        _emit_json(cfg.to_dict())
    else:
        sys.stdout.write(f"queue {cfg.name}: paused\n")
        sys.stdout.flush()
    return 0


def _cmd_resume(args: argparse.Namespace) -> int:
    client = _require_client(args, auto_start=False)
    if client is None:
        return 1
    cfg = client.update_queue(args.queue_name, {"paused": False})
    if args.json:
        _emit_json(cfg.to_dict())
    else:
        sys.stdout.write(f"queue {cfg.name}: resumed\n")
        sys.stdout.flush()
    return 0


def _cmd_drain(args: argparse.Namespace) -> int:
    client = _require_client(args, auto_start=False)
    if client is None:
        return 1
    rec = client.update_node(args.node_id, {"drain": not args.undrain})
    if args.json:
        _emit_json(rec.to_dict())
    else:
        verb = "undrained" if args.undrain else "draining"
        sys.stdout.write(f"node {rec.node_id}: {verb}\n")
        sys.stdout.flush()
    return 0


def _cmd_cancel(args: argparse.Namespace) -> int:
    client = _require_client(args, auto_start=False)
    if client is None:
        return 1
    rec = client.cancel_job(args.job_id, reason=args.reason)
    if args.json:
        _emit_json(rec.to_dict())
    else:
        sys.stdout.write(f"job {rec.job_id}: state={rec.state} cancel_requested={rec.cancel_requested}\n")
        sys.stdout.flush()
    return 0


def _cmd_logs(args: argparse.Namespace) -> int:
    import threading

    client = _require_client(args, auto_start=False)
    if client is None:
        return 1

    offset = max(0, int(args.offset))
    limit = max(1, int(args.limit))
    wait_ms = max(0, int(args.wait_ms)) if args.follow else 0

    stop_event = threading.Event()
    received_sig: list[int] = []
    prev_signals = _install_stop_signals(stop_event, received_sig) if args.follow else []
    chunks: list[str] = []
    last_eof = False
    last_truncated = False

    try:
        while not stop_event.is_set():
            chunk = client.read_job_logs(
                args.job_id,
                offset=offset,
                limit=limit,
                wait_ms=wait_ms,
            )
            last_eof = bool(chunk.eof)
            last_truncated = bool(chunk.truncated)
            if chunk.data:
                if args.json:
                    chunks.append(chunk.data)
                else:
                    sys.stdout.write(chunk.data)
                    sys.stdout.flush()
            advanced = chunk.next_offset > offset
            offset = chunk.next_offset
            if chunk.eof:
                break
            if not args.follow and not advanced:
                break
            if args.follow and wait_ms == 0 and not chunk.data and not advanced:
                stop_event.wait(timeout=_ZERO_WAIT_IDLE_SLEEP_SEC)
    except KeyboardInterrupt:
        pass
    finally:
        if prev_signals:
            _restore_signals(prev_signals)

    if args.json:
        _emit_json(
            {
                "job_id": args.job_id,
                "offset": int(args.offset),
                "next_offset": offset,
                "eof": last_eof,
                "truncated": last_truncated,
                "data": "".join(chunks),
            }
        )
    return 0


def _cmd_receipt(args: argparse.Namespace) -> int:
    client = _require_client(args, auto_start=False)
    if client is None:
        return 1

    job = client.get_job(args.job_id)
    if job.receipt is None:
        sys.stderr.write(
            f"No receipt available yet for job {job.job_id} (state={job.state})\n"
        )
        return 1

    if args.json:
        _emit_json(job.receipt)
    else:
        sys.stdout.write(_format_receipt_text(job.receipt) + "\n")
        sys.stdout.flush()
    return 0


def _cmd_install_service(args: argparse.Namespace) -> int:
    from pathlib import Path
    import subprocess

    render_launchd_plist, render_systemd_unit, default_service_path = _get_service_renderers()

    platform_kind = args.platform
    if platform_kind == "auto":
        platform_kind = "launchd" if sys.platform == "darwin" else "systemd"

    state_dir = _resolve_state_dir(args.state_dir)
    raw_py_arg = args.python or sys.executable
    raw_py = Path(raw_py_arg).expanduser()
    if (
        not raw_py.is_absolute()
        and os.sep not in raw_py_arg
        and (os.altsep is None or os.altsep not in raw_py_arg)
    ):
        import shutil

        resolved_which = shutil.which(raw_py_arg)
        if resolved_which:
            raw_py = Path(resolved_which)
    python_exe = str(Path(os.path.realpath(raw_py.parent)) / raw_py.name)

    program_args: list[str] = [
        python_exe,
        "-m",
        "fast_worker.cli",
        args.role,
        "--state-dir",
        str(state_dir),
    ]
    if args.token_file:
        program_args.extend(["--token-file", os.path.realpath(Path(args.token_file).expanduser())])
    if args.role in ("up", "serve"):
        if args.bind:
            program_args.extend(["--bind", args.bind])
        if args.port is not None:
            program_args.extend(["--port", str(args.port)])
        if args.max_total_log_mib is not None:
            program_args.extend(["--max-total-log-mib", str(args.max_total_log_mib)])
        if args.retention_days is not None:
            program_args.extend(["--retention-days", str(args.retention_days)])
    if args.role == "agent":
        coord_url = args.coordinator or args.url
        if coord_url:
            program_args.extend(["--coordinator", coord_url])
    if args.role in ("up", "agent"):
        if args.node_id:
            program_args.extend(["--node-id", args.node_id])
        if args.gpu_slots is not None:
            program_args.extend(["--gpu-slots", str(args.gpu_slots)])
        if args.cpu_slots is not None:
            program_args.extend(["--cpu-slots", str(args.cpu_slots)])
        if args.ane_slots is not None:
            program_args.extend(["--ane-slots", str(args.ane_slots)])
        if args.no_legacy_lock:
            program_args.append("--no-legacy-lock")
        elif args.legacy_lock:
            program_args.extend(["--legacy-lock", args.legacy_lock])
        for srv in args.evict_server or ():
            program_args.extend(["--evict-server", srv])
        for tag in args.tag or ():
            program_args.extend(["--tag", tag])
        for w in args.has_weights or ():
            program_args.extend(["--has-weights", w])
        if args.max_uma_fraction is not None:
            program_args.extend(["--max-uma-fraction", str(args.max_uma_fraction)])
        if args.drain_grace_sec is not None:
            program_args.extend(["--drain-grace-sec", str(args.drain_grace_sec)])

    if platform_kind == "launchd":
        content = render_launchd_plist(
            role=args.role,
            program_args=program_args,
            state_dir=state_dir,
            label=args.label,
        )
    else:
        content = render_systemd_unit(
            role=args.role,
            program_args=program_args,
            state_dir=state_dir,
            description=args.description,
        )

    default_path = default_service_path(role=args.role, platform_kind=platform_kind)
    write_target: Path | None = None
    if args.output:
        write_target = Path(os.path.realpath(Path(args.output).expanduser()))
    elif args.install or args.load:
        write_target = Path(default_path)

    if write_target is not None:
        write_target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = write_target.with_suffix(write_target.suffix + ".tmp")
        tmp_path.write_text(content, encoding="utf-8")
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, write_target)

    loaded = False
    if args.load and write_target is not None:
        if platform_kind == "launchd":
            uid = os.getuid()
            res = subprocess.run(
                ["launchctl", "bootstrap", f"gui/{uid}", str(write_target)],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                sys.stderr.write(
                    f"Error: launchctl bootstrap failed ({res.returncode}): {res.stderr.strip()}\n"
                )
                return 1
            loaded = True
        else:
            res1 = subprocess.run(
                ["systemctl", "--user", "daemon-reload"],
                capture_output=True,
                text=True,
                check=False,
            )
            if res1.returncode != 0:
                sys.stderr.write(
                    f"Error: systemctl daemon-reload failed ({res1.returncode}): {res1.stderr.strip()}\n"
                )
                return 1
            res2 = subprocess.run(
                ["systemctl", "--user", "enable", "--now", write_target.name],
                capture_output=True,
                text=True,
                check=False,
            )
            if res2.returncode != 0:
                sys.stderr.write(
                    f"Error: systemctl enable --now failed ({res2.returncode}): {res2.stderr.strip()}\n"
                )
                return 1
            loaded = True

    if args.json:
        _emit_json(
            {
                "role": args.role,
                "platform": platform_kind,
                "path": str(write_target or default_path),
                "written": write_target is not None,
                "loaded": loaded,
                "content": content,
            }
        )
    elif args.print_unit or write_target is None:
        sys.stdout.write(content)
        if not content.endswith("\n"):
            sys.stdout.write("\n")
        sys.stdout.flush()
    else:
        status_note = " (loaded)" if loaded else ""
        sys.stdout.write(f"Installed {platform_kind} service unit: {write_target}{status_note}\n")
        sys.stdout.flush()
    return 0


# ---------------------------------------------------------------------------
# Argument Parser Construction (Zero Heavy Imports)
# ---------------------------------------------------------------------------


def _add_shared_flags(parser: argparse.ArgumentParser, *, suppress_defaults: bool) -> None:
    import argparse

    str_default: Any = argparse.SUPPRESS if suppress_defaults else None
    bool_default: Any = argparse.SUPPRESS if suppress_defaults else False
    parser.add_argument(
        "--url",
        default=str_default,
        help="Coordinator base URL (env: FAST_WORKER_URL).",
    )
    parser.add_argument(
        "--token-file",
        default=str_default,
        help="Path to bearer token file (env: FAST_WORKER_TOKEN_FILE or FAST_WORKER_TOKEN).",
    )
    parser.add_argument(
        "--state-dir",
        default=str_default,
        help="State directory (env: FAST_WORKER_STATE_DIR; default: $XDG_STATE_HOME/fast-worker or $HOME/.local/state/fast-worker).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=bool_default,
        help="Emit machine-readable JSON output.",
    )


def _add_coordinator_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--bind", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=7842, help="Listen port (default: 7842).")
    parser.add_argument("--db", default=None, help="Explicit SQLite database path.")
    parser.add_argument(
        "--max-total-log-mib",
        type=float,
        default=1024.0,
        help="Global soldered-flash retention budget in MiB (default: 1024.0).",
    )
    parser.add_argument(
        "--retention-days",
        type=float,
        default=14.0,
        help="Completed job log/artifact retention days (default: 14.0).",
    )
    parser.add_argument(
        "--no-daemon-json",
        action="store_true",
        default=False,
        help="Do not write daemon.json discovery file.",
    )


def _add_agent_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--node-id", default=None, help="Override deterministic sanitized node ID.")
    parser.add_argument("--gpu-slots", type=int, default=None, help="Override GPU slot count.")
    parser.add_argument("--cpu-slots", type=int, default=None, help="Override CPU slot count.")
    parser.add_argument("--ane-slots", type=int, default=None, help="Override ANE slot count.")
    parser.add_argument(
        "--legacy-lock",
        default="auto",
        help="Path to legacy GPU flock file, or 'auto' (default: auto).",
    )
    parser.add_argument(
        "--no-legacy-lock",
        action="store_true",
        default=False,
        help="Disable legacy GPU flock interoperability.",
    )
    parser.add_argument(
        "--evict-server",
        action="append",
        default=[],
        help="Inference server base URL to evict before strict benchmark jobs (repeatable).",
    )
    parser.add_argument("--tag", action="append", default=[], help="Node tag (repeatable).")
    parser.add_argument(
        "--has-weights",
        action="append",
        default=[],
        help="Declare locally cached model weights identifier (repeatable).",
    )
    parser.add_argument(
        "--weights-dir",
        action="append",
        default=[],
        help="Directory to scan for locally cached model weights (repeatable).",
    )
    parser.add_argument(
        "--max-uma-fraction",
        type=float,
        default=0.78,
        help="Max fraction of unified memory allocatable to jobs (default: 0.78).",
    )
    parser.add_argument(
        "--lease-ttl-sec",
        type=float,
        default=30.0,
        help="Job lease TTL in seconds (default: 30.0).",
    )
    parser.add_argument(
        "--drain-grace-sec",
        type=float,
        default=30.0,
        help="Graceful drain wait on shutdown in seconds (default: 30.0).",
    )


def _add_job_spec_flags(parser: argparse.ArgumentParser) -> None:
    import argparse

    # Every per-knob flag MUST default to None so JobSpec.from_profile() preserves presets!
    parser.add_argument(
        "--profile",
        choices=("bench", "gpu", "cpu", "ane"),
        default=None,
        help="Preset hardware profile (bench, gpu, cpu, ane).",
    )
    parser.add_argument("-q", "--queue", default=None, help="Target queue name.")
    parser.add_argument(
        "--workload-class",
        "--class",
        dest="workload_class",
        choices=(
            "exclusive_bench",
            "gpu_decode",
            "gpu_prefill",
            "gpu_train",
            "ane_light",
            "ane_heavy",
            "cpu_compute",
            "cpu_io",
        ),
        default=None,
        help="Explicit workload classification.",
    )
    parser.add_argument("-l", "--label", default=None, help="Human-readable job label.")
    parser.add_argument("--group", default=None, help="Logical job group identifier.")
    parser.add_argument("-p", "--priority", type=int, default=None, help="Priority (lower runs first).")
    parser.add_argument(
        "--est-sec",
        "--est",
        dest="est_sec",
        type=float,
        default=None,
        help="Estimated runtime in seconds for Aged-SJF ranking.",
    )
    parser.add_argument("--max-wait-sec", type=float, default=None, help="Anti-starvation max wait seconds.")
    parser.add_argument("--max-jumps", type=int, default=None, help="BoPF max jumps before promotion.")
    parser.add_argument(
        "--timeout-sec",
        "--timeout",
        dest="timeout_sec",
        type=float,
        default=None,
        help="Hard job timeout in seconds.",
    )
    parser.add_argument("--kill-grace-sec", type=float, default=None, help="SIGTERM-to-SIGKILL grace seconds.")
    parser.add_argument(
        "--cpu-cores",
        "--cores",
        dest="cpu_cores",
        type=int,
        default=None,
        help="Requested CPU core budget.",
    )
    parser.add_argument(
        "--cpu-threads",
        "--threads",
        dest="cpu_threads",
        type=int,
        default=None,
        help="Thread cap exported to OpenMP/BLAS/Rayon env vars.",
    )
    parser.add_argument(
        "--core-tier",
        choices=("auto", "perf", "utility", "eff", "bg"),
        default=None,
        help="CPU QoS / core cluster tier.",
    )
    parser.add_argument("--pin-cores", default=None, help="Explicit CPU core IDs (e.g. '0,1,2' or '0-3').")
    parser.add_argument(
        "--mem-gb",
        "--mem",
        dest="mem_gb",
        type=float,
        default=None,
        help="Reserved memory footprint in GiB.",
    )
    parser.add_argument("--mem-limit-gb", type=float, default=None, help="Hard memory watchdog ceiling in GiB.")
    parser.add_argument("--min-free-mem-gb", type=float, default=None, help="Required free UMA headroom before launch.")
    parser.add_argument(
        "--quiesce",
        choices=("none", "soft", "strict"),
        default=None,
        help="Host quiescence mode.",
    )
    parser.add_argument(
        "--demotable",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Allow PGID-wide background demotion while GPU jobs run.",
    )
    parser.add_argument(
        "--pausable",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Allow SIGSTOP/SIGCONT pausing during strict bench drains (CPU workloads only).",
    )
    parser.add_argument(
        "--dvfs-prewarm",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Hint that workload benefits from DVFS prewarm.",
    )
    parser.add_argument(
        "--require",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="Hard node capability selector (repeatable, e.g. --require has_nax=true).",
    )
    parser.add_argument(
        "--prefer",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="Soft node placement preference (repeatable).",
    )
    parser.add_argument(
        "--depends-on",
        "--after",
        dest="depends_on",
        action="append",
        default=None,
        metavar="JOB_ID",
        help="Upstream job dependency ID (repeatable or comma-separated).",
    )
    parser.add_argument(
        "--on-dep-fail",
        choices=("cancel", "run", "continue"),
        default=None,
        help="Action when an upstream dependency fails.",
    )
    parser.add_argument("--retries", type=int, default=None, help="Automatic retry count on failure.")
    parser.add_argument("--retry-backoff-sec", type=float, default=None, help="Backoff seconds between retries.")
    parser.add_argument(
        "--retry-on-lease-loss",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Retry automatically if worker lease is lost.",
    )
    parser.add_argument("--cwd", default=None, help="Working directory (or bundle source directory).")
    parser.add_argument(
        "-e",
        "--env",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="Environment variable for child process (repeatable).",
    )
    parser.add_argument(
        "--sync",
        "--sync-mode",
        dest="sync_mode",
        choices=("none", "bundle"),
        default=None,
        help="Workspace sync mode: 'none' (local cwd) or 'bundle' (<= 20 MiB HTTP tar.gz).",
    )
    parser.add_argument(
        "--bundle-include",
        action="append",
        default=None,
        metavar="GLOB",
        help="Restrict bundle contents to matching globs (repeatable).",
    )
    parser.add_argument(
        "--bundle-exclude",
        action="append",
        default=None,
        metavar="GLOB",
        help="Additional exclude globs for workspace bundle (repeatable).",
    )
    parser.add_argument(
        "--artifact",
        action="append",
        default=None,
        metavar="GLOB",
        help="Output artifact glob relative to workdir (repeatable).",
    )
    parser.add_argument(
        "--python-mode",
        choices=("auto", "inherit", "venv", "system", "uv", "none"),
        default=None,
        help="Python runtime resolution hint.",
    )
    parser.add_argument(
        "cmd",
        nargs=argparse.REMAINDER,
        help="Command to execute (recommend separating with '--').",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the full fast-worker CLI parser without importing heavy modules."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="fast-worker",
        description="Hardware-aware zero-dependency job queue for Apple Silicon and Linux.",
    )
    _add_shared_flags(parser, suppress_defaults=False)

    sub_shared = argparse.ArgumentParser(add_help=False)
    _add_shared_flags(sub_shared, suppress_defaults=True)

    sub = parser.add_subparsers(dest="command", required=True)

    # up
    p_up = sub.add_parser(
        "up",
        parents=[sub_shared],
        help="Run coordinator and embedded local worker agent in one process.",
    )
    _add_coordinator_flags(p_up)
    _add_agent_flags(p_up)

    # serve
    p_serve = sub.add_parser(
        "serve",
        parents=[sub_shared],
        help="Run the coordinator HTTP daemon only.",
    )
    _add_coordinator_flags(p_serve)

    # agent
    p_agent = sub.add_parser(
        "agent",
        parents=[sub_shared],
        help="Run a pull worker agent against an existing coordinator.",
    )
    p_agent.add_argument(
        "--coordinator",
        default=None,
        help="Coordinator base URL (alias for --url).",
    )
    _add_agent_flags(p_agent)

    # submit
    p_submit = sub.add_parser(
        "submit",
        parents=[sub_shared],
        help="Submit a job to the coordinator and print its job ID.",
    )
    _add_job_spec_flags(p_submit)

    # run
    p_run = sub.add_parser(
        "run",
        parents=[sub_shared],
        help="Submit a job, stream live logs, propagate exit code, and cancel on Ctrl-C.",
    )
    p_run.add_argument(
        "--detach-on-interrupt",
        action="store_true",
        default=False,
        help="On SIGINT/SIGTERM, detach and leave the remote job running instead of cancelling.",
    )
    p_run.add_argument(
        "--quiet",
        action="store_true",
        default=False,
        help="Suppress fast-worker status notices on stderr.",
    )
    p_run.add_argument(
        "--no-logs",
        action="store_true",
        default=False,
        help="Wait for completion without streaming child logs.",
    )
    p_run.add_argument(
        "--artifact-out",
        default=None,
        help="Local directory into which job artifacts are downloaded on completion.",
    )
    p_run.add_argument(
        "--poll-interval",
        type=float,
        default=0.25,
        help="Status polling interval in seconds when --no-logs is set.",
    )
    p_run.add_argument(
        "--log-wait-ms",
        type=int,
        default=1000,
        help="Long-poll wait duration per log read in milliseconds (default: 1000).",
    )
    _add_job_spec_flags(p_run)

    # status (strictly read-only)
    p_status = sub.add_parser(
        "status",
        parents=[sub_shared],
        help="Show read-only cluster status (never auto-starts or creates files).",
    )
    p_status.add_argument("--queue", default=None, help="Filter jobs by queue name.")
    p_status.add_argument(
        "--all",
        "--include-terminal",
        dest="include_terminal",
        action="store_true",
        default=False,
        help="Include completed/terminal jobs.",
    )
    p_status.add_argument(
        "--why",
        action="store_true",
        default=False,
        help="Include scheduler ranking and node-eligibility explanations.",
    )
    p_status.add_argument("--limit", type=int, default=100, help="Maximum jobs to return.")

    # watch
    p_watch = sub.add_parser(
        "watch",
        parents=[sub_shared],
        help="Continuously poll and display read-only cluster status.",
    )
    p_watch.add_argument("--interval", type=float, default=1.0, help="Refresh interval in seconds.")
    p_watch.add_argument("--once", action="store_true", default=False, help="Render once and exit.")
    p_watch.add_argument("--queue", default=None, help="Filter jobs by queue name.")
    p_watch.add_argument(
        "--all",
        "--include-terminal",
        dest="include_terminal",
        action="store_true",
        default=False,
        help="Include completed/terminal jobs.",
    )
    p_watch.add_argument("--why", action="store_true", default=False, help="Include --why rankings.")
    p_watch.add_argument("--limit", type=int, default=100, help="Maximum jobs to return.")

    # nodes (alias node)
    p_nodes = sub.add_parser(
        "nodes",
        aliases=["node"],
        parents=[sub_shared],
        help="List or configure worker nodes.",
    )
    nodes_sub = p_nodes.add_subparsers(dest="nodes_action", required=False)
    nodes_sub.add_parser("list", parents=[sub_shared], help="List registered worker nodes.")

    p_nodes_set = nodes_sub.add_parser(
        "set",
        parents=[sub_shared],
        help="Update live configuration for a worker node.",
    )
    p_nodes_set.add_argument("node_id", help="Target node ID.")
    p_nodes_set.add_argument("--drain", action=argparse.BooleanOptionalAction, default=None)
    p_nodes_set.add_argument("--max-uma-fraction", type=float, default=None)
    p_nodes_set.add_argument("--swap-delta-halt-mib", type=float, default=None)
    p_nodes_set.add_argument(
        "--thermal-backpressure-level",
        choices=("nominal", "fair", "serious", "critical"),
        default=None,
    )
    p_nodes_set.add_argument("--cltm-clamp-threshold", type=float, default=None)
    p_nodes_set.add_argument("--legacy-lock", default=None)
    p_nodes_set.add_argument("--no-legacy-lock", action="store_true", default=False)
    p_nodes_set.add_argument("--evict-server", action="append", default=None)
    p_nodes_set.add_argument("--clear-evict-servers", action="store_true", default=False)
    p_nodes_set.add_argument("--max-log-mib", type=int, default=None)
    p_nodes_set.add_argument("--tag", action="append", default=None)
    p_nodes_set.add_argument("--clear-tags", action="store_true", default=False)
    p_nodes_set.add_argument(
        "--status",
        choices=("online", "stale", "offline"),
        default=None,
    )

    p_nodes_drain = nodes_sub.add_parser(
        "drain",
        parents=[sub_shared],
        help="Drain or undrain a worker node.",
    )
    p_nodes_drain.add_argument("node_id", help="Target node ID.")
    p_nodes_drain.add_argument("--undrain", action="store_true", default=False)

    # queues (alias queue)
    p_queues = sub.add_parser(
        "queues",
        aliases=["queue"],
        parents=[sub_shared],
        help="List or configure scheduling queues.",
    )
    queues_sub = p_queues.add_subparsers(dest="queues_action", required=False)
    queues_sub.add_parser("list", parents=[sub_shared], help="List queues.")

    p_queues_set = queues_sub.add_parser(
        "set",
        parents=[sub_shared],
        help="Update live configuration for a queue.",
    )
    p_queues_set.add_argument("name", help="Queue name.")
    p_queues_set.add_argument("--paused", action=argparse.BooleanOptionalAction, default=None)
    p_queues_set.add_argument("--max-concurrent", type=int, default=None)
    p_queues_set.add_argument("--aging-half-life-sec", type=float, default=None)
    p_queues_set.add_argument("--bopf-max-jumps", type=int, default=None)
    p_queues_set.add_argument(
        "--default-quiesce",
        choices=("none", "soft", "strict"),
        default=None,
    )
    p_queues_set.add_argument(
        "--default-core-tier",
        choices=("auto", "perf", "utility", "eff", "bg"),
        default=None,
    )
    p_queues_set.add_argument("--coexec-cpu-during-gpu-decode", type=int, default=None)
    p_queues_set.add_argument("--coexec-cpu-during-gpu-prefill", type=int, default=None)
    p_queues_set.add_argument("--coexec-ane-light-during-gpu", type=int, default=None)

    # tune (strictly aligned with store._TUNABLE_JOB_FIELDS)
    p_tune = sub.add_parser(
        "tune",
        parents=[sub_shared],
        help="Live-tune scheduling knobs on a queued or pending job.",
    )
    p_tune.add_argument("job_id", help="Target job ID.")
    p_tune.add_argument("-p", "--priority", type=int, default=None)
    p_tune.add_argument("--est-sec", "--est", dest="est_sec", type=float, default=None)
    p_tune.add_argument("--max-wait-sec", type=float, default=None)
    p_tune.add_argument("--max-jumps", type=int, default=None)
    p_tune.add_argument("-q", "--queue", default=None)
    p_tune.add_argument("--quiesce", choices=("none", "soft", "strict"), default=None)
    p_tune.add_argument(
        "--core-tier",
        choices=("auto", "perf", "utility", "eff", "bg"),
        default=None,
    )
    p_tune.add_argument("--require", action="append", default=None, metavar="KEY=VALUE")
    p_tune.add_argument("--prefer", action="append", default=None, metavar="KEY=VALUE")
    p_tune.add_argument("--timeout-sec", "--timeout", dest="timeout_sec", type=float, default=None)

    # pause
    p_pause = sub.add_parser("pause", parents=[sub_shared], help="Pause a queue.")
    p_pause.add_argument("queue_name", help="Queue name to pause.")

    # resume
    p_resume = sub.add_parser("resume", parents=[sub_shared], help="Resume a paused queue.")
    p_resume.add_argument("queue_name", help="Queue name to resume.")

    # drain
    p_drain = sub.add_parser("drain", parents=[sub_shared], help="Drain or undrain a worker node.")
    p_drain.add_argument("node_id", help="Node ID to drain.")
    p_drain.add_argument("--undrain", action="store_true", default=False, help="Clear drain flag.")

    # cancel
    p_cancel = sub.add_parser("cancel", parents=[sub_shared], help="Cancel a queued or running job.")
    p_cancel.add_argument("job_id", help="Job ID to cancel.")
    p_cancel.add_argument("--reason", default=None, help="Optional cancellation reason.")

    # logs
    p_logs = sub.add_parser("logs", parents=[sub_shared], help="Fetch or follow job logs.")
    p_logs.add_argument("job_id", help="Job ID.")
    p_logs.add_argument("-f", "--follow", action="store_true", default=False, help="Stream logs until EOF.")
    p_logs.add_argument("--offset", type=int, default=0, help="Starting byte offset (default: 0).")
    p_logs.add_argument("--limit", type=int, default=65536, help="Max bytes per chunk (default: 65536).")
    p_logs.add_argument("--wait-ms", type=int, default=1000, help="Long-poll wait in ms when following.")

    # receipt
    p_receipt = sub.add_parser(
        "receipt",
        parents=[sub_shared],
        help="Display the structured execution receipt for a completed job.",
    )
    p_receipt.add_argument("job_id", help="Job ID.")

    # install-service
    p_inst = sub.add_parser(
        "install-service",
        parents=[sub_shared],
        help="Render, install, or load a launchd or rootless systemd --user service unit.",
    )
    p_inst.add_argument(
        "--role",
        choices=("up", "serve", "agent"),
        default="up",
        help="Daemon role to supervise (default: up).",
    )
    p_inst.add_argument(
        "--platform",
        choices=("auto", "launchd", "systemd"),
        default="auto",
        help="Target service manager (default: auto).",
    )
    p_inst.add_argument(
        "--print",
        dest="print_unit",
        action="store_true",
        default=False,
        help="Print rendered service unit to stdout.",
    )
    p_inst.add_argument("--output", default=None, help="Write service unit to an explicit file path.")
    p_inst.add_argument(
        "--install",
        action="store_true",
        default=False,
        help="Write service unit to the platform default user service path.",
    )
    p_inst.add_argument(
        "--load",
        action="store_true",
        default=False,
        help="Install and load/enable the service unit with launchctl or systemctl --user.",
    )
    p_inst.add_argument("--label", default=None, help="Override launchd Label.")
    p_inst.add_argument("--description", default=None, help="Override systemd Description.")
    p_inst.add_argument("--python", default=None, help="Python executable path for ExecStart/ProgramArguments.")
    # Passthrough daemon flags
    p_inst.add_argument("--bind", default=None)
    p_inst.add_argument("--port", type=int, default=None)
    p_inst.add_argument("--coordinator", default=None)
    p_inst.add_argument("--node-id", default=None)
    p_inst.add_argument("--gpu-slots", type=int, default=None)
    p_inst.add_argument("--cpu-slots", type=int, default=None)
    p_inst.add_argument("--ane-slots", type=int, default=None)
    p_inst.add_argument("--legacy-lock", default=None)
    p_inst.add_argument("--no-legacy-lock", action="store_true", default=False)
    p_inst.add_argument("--evict-server", action="append", default=None)
    p_inst.add_argument("--tag", action="append", default=None)
    p_inst.add_argument("--has-weights", action="append", default=None)
    p_inst.add_argument("--max-uma-fraction", type=float, default=None)
    p_inst.add_argument("--max-total-log-mib", type=float, default=None)
    p_inst.add_argument("--retention-days", type=float, default=None)
    p_inst.add_argument("--drain-grace-sec", type=float, default=None)

    return parser


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning an integer process exit code."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    # Security pre-check strictly before '--' (never allow bearer tokens in argv).
    token_err = _check_forbidden_token_arg(raw_argv)
    if token_err is not None:
        sys.stderr.write(token_err + "\n")
        return 2

    # Ultra-fast top-level help path (avoids importing argparse/shutil/bz2/lzma on --help).
    if len(raw_argv) == 1 and raw_argv[0] in ("-h", "--help"):
        sys.stdout.write(_TOP_LEVEL_HELP)
        sys.stdout.flush()
        return 0

    cli_argv, passthrough = _split_passthrough_argv(raw_argv)
    parser = build_parser()
    try:
        args = parser.parse_args(cli_argv)
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        return int(code) if isinstance(code, int) else 1

    command = args.command
    if passthrough is not None and command not in ("submit", "run"):
        if passthrough:
            sys.stderr.write(
                f"Error: unexpected arguments after '--' for subcommand {command!r}\n"
            )
            return 2

    try:
        if command == "up":
            return _cmd_up(args)
        if command == "serve":
            return _cmd_serve(args)
        if command == "agent":
            return _cmd_agent(args)
        if command in ("submit", "run"):
            pre_cmd = list(getattr(args, "cmd", []) or [])
            if passthrough is not None:
                cmd = [*pre_cmd, "--", *passthrough] if pre_cmd else list(passthrough)
            else:
                cmd = pre_cmd
            if command == "submit":
                return _cmd_submit(args, cmd)
            return _cmd_run(args, cmd)
        if command == "status":
            return _cmd_status(args)
        if command == "watch":
            return _cmd_watch(args)
        if command in ("nodes", "node"):
            return _cmd_nodes(args)
        if command in ("queues", "queue"):
            return _cmd_queues(args)
        if command == "tune":
            return _cmd_tune(args)
        if command == "pause":
            return _cmd_pause(args)
        if command == "resume":
            return _cmd_resume(args)
        if command == "drain":
            return _cmd_drain(args)
        if command == "cancel":
            return _cmd_cancel(args)
        if command == "logs":
            return _cmd_logs(args)
        if command == "receipt":
            return _cmd_receipt(args)
        if command == "install-service":
            return _cmd_install_service(args)
        sys.stderr.write(f"Error: unknown subcommand {command!r}\n")
        return 2
    except Exception as exc:
        from .protocol import FastWorkerError, ValidationError

        if isinstance(exc, ValidationError):
            sys.stderr.write(f"Error: {exc}\n")
            return 2
        if type(exc).__name__ in ("ClientConfigError", "CoordinatorConfigError"):
            sys.stderr.write(f"Error: {exc}\n")
            return 2
        if isinstance(exc, FastWorkerError):
            sys.stderr.write(f"Error: {exc}\n")
            return 1
        if isinstance(exc, (TimeoutError, OSError)):
            sys.stderr.write(f"Error: {exc}\n")
            return 1
        raise


if __name__ == "__main__":
    raise SystemExit(main())

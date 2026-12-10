"""Sanitized Crowd-PR Hardware Receipt Validator & Bundle Generator (`fs-6wje`, Part B).

Validates a `fast-silicon.hw_bench.v1` JSON receipt, enforces fail-closed Row-61
hygiene gates (`swap_delta_mib <= 0`, `finalized == True`, `quiescent == True`,
`parity_pass == True`, `chain_ops >= 16`, positive `peak/end_phys_footprint_gb`),
reconstructs a strictly allowlisted community receipt, runs adversarial PII /
path / hostname / IP / MAC / serial / secret detection on BOTH raw input and
final serialized JSON + Markdown PR payloads, and emits a deterministic
`docs/benchmarks/community/<chip>_<ram>gb_<short_sha>.json` bundle.

Default mode is `--dry-run` (zero network access, zero git mutations).
Optional `--open-pr` invokes `gh pr create` only when explicitly requested.

Target promotion seam: `scripts/bench_submit.py`
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import socket
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence

from fast_shared.hw_bench_cli import (
    MIN_CHAIN_OPS,
    SCHEMA_VERSION,
    VALID_PROFILES,
    render_markdown_table_row,
)

COMMUNITY_RECEIPT_DIR: str = "docs/benchmarks/community"

_ALLOWED_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "generated_at_utc",
        "profile",
        "hardware",
        "roofline",
        "workloads",
        "outcomes",
        "hygiene",
    }
)

_ALLOWED_QUIESCENCE_CATEGORIES: frozenset[str] = frozenset(
    {
        "browser",
        "compute_worker",
        "os_indexing_or_backup",
        "window_server",
        "compiler_toolchain",
        "high_cpu_process",
    }
)

_ALLOWED_CAPABILITY_KEYS: frozenset[str] = frozenset(
    {
        "supports_apple9",
        "supports_apple10",
        "supports_apple10_nax",
        "supports_metal4",
        "supports_metal4_fp16",
        "supports_metal4_bf16",
        "supports_placement_sparse",
        "mlx_enable_tf32",
        "mlx_metal_no_nax",
        "ane_available",
        "coreai_export_ready",
        "coreai_runtime_ready",
        "arm_bf16",
        "arm_sme",
        "arm_sme2",
    }
)

_ALLOWED_HARDWARE_KEYS: frozenset[str] = frozenset(
    {
        "system",
        "machine",
        "brand",
        "chip_family",
        "hw_model",
        "mem_gb",
        "cpu_cores",
        "perf_cores",
        "eff_cores",
        "cpu_topology",
        "gpu_cores",
        "gpu_family",
        "ane_cores",
        "ane_arch",
        "thunderbolt",
        "macos_version",
        "macos_build",
        "xcode_sdk_version",
        "python_version",
        "mlx_version",
        "mlx_architecture",
        "capabilities",
    }
)

_ALLOWED_ROOFLINE_KEYS: frozenset[str] = frozenset(
    {
        "chip_profile",
        "chip_family",
        "gpu_family",
        "has_nax",
        "nominal_dram_gbs",
        "empirical_dram_gbs",
        "empirical_gpu_tf",
        "empirical_ridge_flop_per_byte",
        "profile_source",
    }
)

_ALLOWED_HYGIENE_KEYS: frozenset[str] = frozenset(
    {
        "peak_phys_footprint_gb",
        "end_phys_footprint_gb",
        "swap_start_mib",
        "swap_end_mib",
        "swap_delta_mib",
        "hold_s",
        "wait_s",
        "finalized",
        "quiescent",
        "quiescence_contender_count",
        "quiescence_categories",
        "chain_ops",
        "parity_pass",
        "parity_sha256",
        "submission_eligible",
    }
)

_ALLOWED_WORKLOAD_KEYS: frozenset[str] = frozenset(
    {
        "cpu_dram_stream",
        "cpu_retrieval",
        "gpu_dram_probe",
        "reference_decode_ceilings",
    }
)

_SAFE_RE_TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_SAFE_RE_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SAFE_RE_BRAND = re.compile(r"^[A-Za-z0-9 ()+_.-]{1,64}$")
_SAFE_RE_HW_MODEL = re.compile(r"^[A-Za-z0-9,._-]{1,32}$")
_SAFE_RE_VERSION = re.compile(r"^[0-9A-Za-z._-]{1,32}$")
_SAFE_RE_SHORT_LABEL = re.compile(r"^[A-Za-z0-9 _()./:+&,-]{1,80}$")
_SAFE_RE_OUTCOME_TEXT = re.compile(r"^[A-Za-z0-9 _().,:;%/+~=|><&-]{1,240}$")

# Adversarial PII / path / hostname / IP / MAC / serial / secret detection rules.
_UNIX_HOME_PREFIXES = "|".join(
    ("/" + "Users/", "/home/", "/root/", "/private/var/", "/var/folders/", "/Volumes/", "~" + "/")
)
_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("unix_home_path", re.compile(rf"(?i)(?:{_UNIX_HOME_PREFIXES})[A-Za-z0-9._/@~+-]*")),
    ("tmp_path", re.compile(r"(?i)(?:^|[\s'\"(=:])/(?:tmp|private/tmp)/[A-Za-z0-9._/+-]+")),
    ("windows_path", re.compile(r"(?i)[A-Z]:\\(?:Users|Windows|Program Files|Temp)\\[^\s'\"`]+")),
    ("unc_path", re.compile(r"\\\\[A-Za-z0-9._-]+\\[A-Za-z0-9.$_-]+")),
    ("local_hostname", re.compile(r"(?i)\b[A-Za-z0-9][A-Za-z0-9-]{0,62}\.(?:local|lan|home|localdomain|internal|corp|intranet)\b")),
    ("named_mac_hostname", re.compile(r"(?i)\b[A-Za-z0-9]+(?:'s|-s)?-(?:MacBook|iMac|Mac-?Studio|Mac-?Mini|Mac-?Pro)\b")),
    ("ipv4_address", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")),
    (
        "ipv6_address",
        re.compile(
            r"(?i)(?<![A-Za-z0-9:])(?:"
            r"(?:[0-9a-f]{1,4}:){7}[0-9a-f]{1,4}|"
            r"(?:[0-9a-f]{1,4}:){1,7}:|"
            r"(?:[0-9a-f]{1,4}:){1,6}:[0-9a-f]{1,4}|"
            r"(?:[0-9a-f]{1,4}:){1,5}(?::[0-9a-f]{1,4}){1,2}|"
            r"(?:[0-9a-f]{1,4}:){1,4}(?::[0-9a-f]{1,4}){1,3}|"
            r"(?:[0-9a-f]{1,4}:){1,3}(?::[0-9a-f]{1,4}){1,4}|"
            r"(?:[0-9a-f]{1,4}:){1,2}(?::[0-9a-f]{1,4}){1,5}|"
            r"[0-9a-f]{1,4}:(?::[0-9a-f]{1,4}){1,6}|"
            r":(?::[0-9a-f]{1,4}){1,7}"
            r")(?![A-Za-z0-9:])"
        ),
    ),
    ("mac_address", re.compile(r"\b(?:[0-9a-fA-F]{2}[:-]){5}[0-9a-fA-F]{2}\b")),
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("uuid", re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")),
    ("apple_serial", re.compile(r"\b(?:C02|FVF|FVH|G8W|H0W|DMQ|DLX)[A-Z0-9]{7,9}\b")),
    ("labeled_serial", re.compile(r"(?i)\b(?:serial(?:_number)?|udid|ecid|platform_uuid)\s*[:=#]\s*[A-Za-z0-9-]{6,}")),
    ("secret_env_assignment", re.compile(r"(?i)\b(?:[A-Z0-9_]*(?:API_KEY|SECRET|TOKEN|PASSWORD|PASSWD|PRIVATE_KEY|CREDENTIAL|AUTH_KEY|ACCESS_KEY))\s*[:=]\s*[^\s,;]+")),
    ("openai_or_sk_key", re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{8,}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{16,}\b")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("bearer_token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")),
    ("private_key_block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
)

_SENSITIVE_KEY_NAMES: frozenset[str] = frozenset(
    {
        "user",
        "username",
        "hostname",
        "host_name",
        "computer_name",
        "serial",
        "serial_number",
        "ioplatformserialnumber",
        "uuid",
        "udid",
        "ecid",
        "ip",
        "ip_address",
        "mac_address",
        "env",
        "environ",
        "environment",
        "cwd",
        "home",
        "home_dir",
        "lock_path",
        "raw_ps",
        "ps_aux",
        "api_key",
        "token",
        "secret",
        "password",
        "email",
    }
)

# Generic words that should never cause false positives if an OS username happens to match them.
_GENERIC_HW_WORDS: frozenset[str] = frozenset(
    {
        "mac",
        "pro",
        "max",
        "air",
        "mini",
        "apple",
        "darwin",
        "arm64",
        "cpu",
        "gpu",
        "ane",
        "mlx",
        "root",
        "user",
        "admin",
        "bench",
        "runner",
        "test",
    }
)


class SubmissionValidationError(ValueError):
    """Raised when receipt schema, Row-61 hygiene, or PII checks fail closed."""

    def __init__(self, errors: Sequence[str]) -> None:
        self.errors: list[str] = [str(e) for e in errors]
        super().__init__("Receipt rejected fail-closed: " + "; ".join(self.errors))


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON numeric constant disallowed: {token!r}")


def load_receipt_json(path: str | Path) -> dict[str, Any]:
    """Load a JSON receipt strictly rejecting NaN/Infinity and non-object roots."""
    p = Path(path)
    try:
        raw_text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise SubmissionValidationError([f"cannot read receipt file: {type(exc).__name__}"]) from exc
    try:
        data = json.loads(raw_text, parse_constant=_reject_json_constant)
    except Exception as exc:
        raise SubmissionValidationError([f"invalid JSON payload: {type(exc).__name__}"]) from exc
    if not isinstance(data, dict):
        raise SubmissionValidationError(["receipt root must be a JSON object"])
    return data


def _runtime_host_pii_tokens() -> list[tuple[str, str]]:
    """Collect current host's OS username, hostname, and home dir to verify zero accidental leaks."""
    tokens: list[tuple[str, str]] = []
    seen: set[str] = set()

    def _add(label: str, raw: str | None) -> None:
        if not raw:
            return
        val = raw.strip()
        low = val.lower()
        if len(val) < 3 or low in seen or low in _GENERIC_HW_WORDS:
            return
        seen.add(low)
        tokens.append((label, val))

    for env_key in ("USER", "LOGNAME", "USERNAME"):
        _add("runtime_username", os.environ.get(env_key))
    try:
        _add("runtime_username", getpass.getuser())
    except Exception:
        pass
    try:
        hn = socket.gethostname()
        _add("runtime_hostname", hn)
        if "." in hn:
            _add("runtime_hostname_short", hn.split(".", 1)[0])
    except Exception:
        pass
    try:
        _add("runtime_node", platform.node())
    except Exception:
        pass
    try:
        _add("runtime_home", str(Path.home()))
    except Exception:
        pass
    return tokens


def scan_text_for_pii(
    text: str,
    *,
    field_path: str = "$",
    include_runtime_tokens: bool = True,
) -> list[str]:
    """Scan a string for PII/path/hostname/IP/MAC/serial/secret leaks. Returns rule hit labels (never echoing secrets)."""
    hits: list[str] = []
    if not text:
        return hits

    for rule_name, pattern in _PII_PATTERNS:
        if pattern.search(text):
            hits.append(f"{field_path}: matched PII/secret pattern `{rule_name}`")

    if include_runtime_tokens:
        low = text.lower()
        for label, tok in _runtime_host_pii_tokens():
            tok_low = tok.lower()
            if tok_low in low:
                # Word-boundary guard for short usernames/hostnames so substrings inside hex digests don't false-hit.
                if re.search(rf"(?<![a-z0-9]){re.escape(tok_low)}(?![a-z0-9])", low):
                    hits.append(f"{field_path}: matched `{label}`")
    return hits


def scan_object_for_pii(
    obj: Any,
    *,
    path: str = "$",
    include_runtime_tokens: bool = True,
) -> list[str]:
    """Recursively scan any JSON-like structure for sensitive keys or PII/secret values."""
    hits: list[str] = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            k_str = str(k)
            child_path = f"{path}.{k_str}"
            if k_str.lower() in _SENSITIVE_KEY_NAMES:
                hits.append(f"{child_path}: disallowed sensitive key `{k_str}`")
            hits.extend(scan_text_for_pii(k_str, field_path=f"{child_path}(key)", include_runtime_tokens=include_runtime_tokens))
            hits.extend(scan_object_for_pii(v, path=child_path, include_runtime_tokens=include_runtime_tokens))
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            hits.extend(scan_object_for_pii(item, path=f"{path}[{idx}]", include_runtime_tokens=include_runtime_tokens))
    elif isinstance(obj, str):
        hits.extend(scan_text_for_pii(obj, field_path=path, include_runtime_tokens=include_runtime_tokens))
    return hits


def assert_zero_pii_leak(text: str, *, context: str = "output") -> None:
    """Final fail-closed barrier asserting zero PII/path/hostname/secret patterns in emitted text."""
    hits = scan_text_for_pii(text, field_path=context, include_runtime_tokens=True)
    if hits:
        raise SubmissionValidationError(hits)


def _req_finite_float(mapping: Mapping[str, Any], key: str, path: str, *, min_val: float | None = None, max_val: float | None = None) -> float:
    if key not in mapping:
        raise SubmissionValidationError([f"missing required numeric field `{path}.{key}`"])
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise SubmissionValidationError([f"`{path}.{key}` must be a finite number"])
    fval = float(val)
    if min_val is not None and fval < min_val:
        raise SubmissionValidationError([f"`{path}.{key}`={fval} < minimum {min_val}"])
    if max_val is not None and fval > max_val:
        raise SubmissionValidationError([f"`{path}.{key}`={fval} > maximum {max_val}"])
    return round(fval, 6)


def _req_int(mapping: Mapping[str, Any], key: str, path: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if key not in mapping:
        raise SubmissionValidationError([f"missing required integer field `{path}.{key}`"])
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise SubmissionValidationError([f"`{path}.{key}` must be an integer"])
    if min_val is not None and val < min_val:
        raise SubmissionValidationError([f"`{path}.{key}`={val} < minimum {min_val}"])
    if max_val is not None and val > max_val:
        raise SubmissionValidationError([f"`{path}.{key}`={val} > maximum {max_val}"])
    return int(val)


def _opt_int(mapping: Mapping[str, Any], key: str, path: str, *, min_val: int = 0) -> int | None:
    val = mapping.get(key)
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise SubmissionValidationError([f"`{path}.{key}` must be an integer >= {min_val} or null"])
    return int(val)


def _req_bool(mapping: Mapping[str, Any], key: str, path: str) -> bool:
    if key not in mapping or not isinstance(mapping[key], bool):
        raise SubmissionValidationError([f"`{path}.{key}` must be a boolean"])
    return bool(mapping[key])


def _req_safe_str(mapping: Mapping[str, Any], key: str, path: str, pattern: re.Pattern[str]) -> str:
    if key not in mapping or not isinstance(mapping[key], str):
        raise SubmissionValidationError([f"`{path}.{key}` must be a string"])
    val = mapping[key]
    pii_hits = scan_text_for_pii(val, field_path=f"{path}.{key}")
    if pii_hits:
        raise SubmissionValidationError(pii_hits)
    if not pattern.match(val):
        raise SubmissionValidationError([f"`{path}.{key}` failed strict allowlist format validation"])
    return val


def _opt_safe_str(mapping: Mapping[str, Any], key: str, path: str, pattern: re.Pattern[str]) -> str | None:
    val = mapping.get(key)
    if val is None:
        return None
    if not isinstance(val, str):
        raise SubmissionValidationError([f"`{path}.{key}` must be a string or null"])
    pii_hits = scan_text_for_pii(val, field_path=f"{path}.{key}")
    if pii_hits:
        raise SubmissionValidationError(pii_hits)
    if not pattern.match(val):
        raise SubmissionValidationError([f"`{path}.{key}` failed strict allowlist format validation"])
    return val


def _sanitize_utilization(raw: Any, path: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise SubmissionValidationError([f"`{path}` must be an object"])
    regime = _req_safe_str(raw, "regime", path, re.compile(r"^(?:MEM-BW|COMPUTE)$"))
    return {
        "measured_gbs": _req_finite_float(raw, "measured_gbs", path, min_val=0.0),
        "pct_of_empirical_dram_roofline": _req_finite_float(raw, "pct_of_empirical_dram_roofline", path, min_val=0.0),
        "pct_of_nominal_dram_roofline": _req_finite_float(raw, "pct_of_nominal_dram_roofline", path, min_val=0.0),
        "empirical_headroom_gbs": _req_finite_float(raw, "empirical_headroom_gbs", path, min_val=0.0),
        "regime": regime,
    }


def _sanitize_accel_breakdown(raw: Any, path: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise SubmissionValidationError([f"`{path}` must be an object"])
    return {
        "primary_engine": _req_safe_str(raw, "primary_engine", path, _SAFE_RE_SHORT_LABEL),
        "cpu_pct": _req_finite_float(raw, "cpu_pct", path, min_val=0.0, max_val=100.0),
        "gpu_metal_pct": _req_finite_float(raw, "gpu_metal_pct", path, min_val=0.0, max_val=100.0),
        "ane_pct": _req_finite_float(raw, "ane_pct", path, min_val=0.0, max_val=100.0),
    }


def _sanitize_workloads(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise SubmissionValidationError(["`workloads` must be an object"])
    out: dict[str, Any] = {}

    if "cpu_dram_stream" in raw:
        cs = raw["cpu_dram_stream"]
        if not isinstance(cs, Mapping):
            raise SubmissionValidationError(["`workloads.cpu_dram_stream` must be an object"])
        p = "workloads.cpu_dram_stream"
        out["cpu_dram_stream"] = {
            "buffer_mib": _req_int(cs, "buffer_mib", p, min_val=1),
            "workers": _req_int(cs, "workers", p, min_val=1, max_val=512),
            "chain_ops": _req_int(cs, "chain_ops", p, min_val=MIN_CHAIN_OPS),
            "rounds": _req_int(cs, "rounds", p, min_val=1),
            "measured_gbs": _req_finite_float(cs, "measured_gbs", p, min_val=0.0),
            "min_gbs": _req_finite_float(cs, "min_gbs", p, min_val=0.0),
            "max_gbs": _req_finite_float(cs, "max_gbs", p, min_val=0.0),
            "utilization": _sanitize_utilization(cs.get("utilization"), f"{p}.utilization"),
            "parity_pass": _req_bool(cs, "parity_pass", p),
            "parity_sha256": _req_safe_str(cs, "parity_sha256", p, _SAFE_RE_SHA256),
        }
        if out["cpu_dram_stream"]["parity_pass"] is not True:
            raise SubmissionValidationError([f"`{p}.parity_pass` must be true"])

    if "cpu_retrieval" in raw:
        cr = raw["cpu_retrieval"]
        if not isinstance(cr, Mapping):
            raise SubmissionValidationError(["`workloads.cpu_retrieval` must be an object"])
        p = "workloads.cpu_retrieval"
        out["cpu_retrieval"] = {
            "status": _req_safe_str(cr, "status", p, re.compile(r"^ok$")),
            "num_docs": _req_int(cr, "num_docs", p, min_val=1),
            "dim": _req_int(cr, "dim", p, min_val=1),
            "seed": _req_int(cr, "seed", p, min_val=0),
            "top_k": _req_int(cr, "top_k", p, min_val=1),
            "chain_ops": _req_int(cr, "chain_ops", p, min_val=MIN_CHAIN_OPS),
            "rounds": _req_int(cr, "rounds", p, min_val=1),
            "dense_mode": _req_safe_str(cr, "dense_mode", p, _SAFE_RE_VERSION),
            "dense_backend": _req_safe_str(cr, "dense_backend", p, _SAFE_RE_VERSION),
            "resolved_dense_backend": _req_safe_str(cr, "resolved_dense_backend", p, _SAFE_RE_VERSION),
            "resolved_bm25_backend": _req_safe_str(cr, "resolved_bm25_backend", p, _SAFE_RE_VERSION),
            "index_total_s": _req_finite_float(cr, "index_total_s", p, min_val=0.0),
            "dense_build_s": _req_finite_float(cr, "dense_build_s", p, min_val=0.0),
            "bm25_build_s": _req_finite_float(cr, "bm25_build_s", p, min_val=0.0),
            "est_100k_index_s": _req_finite_float(cr, "est_100k_index_s", p, min_val=0.0),
            "docs_per_sec_indexed": _req_finite_float(cr, "docs_per_sec_indexed", p, min_val=0.0),
            "index_ram_mb": _req_finite_float(cr, "index_ram_mb", p, min_val=0.0),
            "dense_index_ram_mb": _req_finite_float(cr, "dense_index_ram_mb", p, min_val=0.0),
            "bm25_index_ram_mb": _req_finite_float(cr, "bm25_index_ram_mb", p, min_val=0.0),
            "q1_numpy_fp32_ms": _req_finite_float(cr, "q1_numpy_fp32_ms", p, min_val=0.0),
            "q1_dense_ms": _req_finite_float(cr, "q1_dense_ms", p, min_val=0.0),
            "q1_bm25_ms": _req_finite_float(cr, "q1_bm25_ms", p, min_val=0.0),
            "q1_hybrid_ms": _req_finite_float(cr, "q1_hybrid_ms", p, min_val=0.0),
            "q16_hybrid_ms_per_query": _req_finite_float(cr, "q16_hybrid_ms_per_query", p, min_val=0.0),
            "q16_hybrid_batch_ms": _req_finite_float(cr, "q16_hybrid_batch_ms", p, min_val=0.0),
            "q16_dense_ms_per_query": _req_finite_float(cr, "q16_dense_ms_per_query", p, min_val=0.0),
            "q1_hybrid_qps": _req_finite_float(cr, "q1_hybrid_qps", p, min_val=0.0),
            "q16_hybrid_qps": _req_finite_float(cr, "q16_hybrid_qps", p, min_val=0.0),
            "dense_vs_numpy_speedup": _req_finite_float(cr, "dense_vs_numpy_speedup", p, min_val=0.0),
            "hybrid_vs_numpy_speedup": _req_finite_float(cr, "hybrid_vs_numpy_speedup", p, min_val=0.0),
            "q16_batch_speedup": _req_finite_float(cr, "q16_batch_speedup", p, min_val=0.0),
            "effective_dense_scan_bw": _sanitize_utilization(
                cr.get("effective_dense_scan_bw"), f"{p}.effective_dense_scan_bw"
            ),
            "accelerator_breakdown": _sanitize_accel_breakdown(
                cr.get("accelerator_breakdown"), f"{p}.accelerator_breakdown"
            ),
            "parity_pass": _req_bool(cr, "parity_pass", p),
            "parity_sha256": _req_safe_str(cr, "parity_sha256", p, _SAFE_RE_SHA256),
        }
        if out["cpu_retrieval"]["parity_pass"] is not True:
            raise SubmissionValidationError([f"`{p}.parity_pass` must be true"])

    if "gpu_dram_probe" in raw:
        gp = raw["gpu_dram_probe"]
        if not isinstance(gp, Mapping):
            raise SubmissionValidationError(["`workloads.gpu_dram_probe` must be an object"])
        p = "workloads.gpu_dram_probe"
        clean_rows: list[dict[str, Any]] = []
        raw_rows = gp.get("rows")
        if not isinstance(raw_rows, list) or not raw_rows:
            raise SubmissionValidationError([f"`{p}.rows` must be a non-empty list"])
        for idx, row in enumerate(raw_rows):
            if not isinstance(row, Mapping):
                raise SubmissionValidationError([f"`{p}.rows[{idx}]` must be an object"])
            rp = f"{p}.rows[{idx}]"
            clean_rows.append(
                {
                    "mb": _req_int(row, "mb", rp, min_val=1),
                    "mx_sum_gbs": _req_finite_float(row, "mx_sum_gbs", rp, min_val=0.0),
                    "metal_f4_read_gbs": _req_finite_float(row, "metal_f4_read_gbs", rp, min_val=0.0),
                    "metal_f4_copy_gbs": _req_finite_float(row, "metal_f4_copy_gbs", rp, min_val=0.0),
                }
            )
        out["gpu_dram_probe"] = {
            "peak_read_gbs": _req_finite_float(gp, "peak_read_gbs", p, min_val=0.0),
            "peak_copy_gbs": _req_finite_float(gp, "peak_copy_gbs", p, min_val=0.0),
            "rows": clean_rows,
            "read_utilization": _sanitize_utilization(gp.get("read_utilization"), f"{p}.read_utilization"),
            "copy_utilization": _sanitize_utilization(gp.get("copy_utilization"), f"{p}.copy_utilization"),
            "accelerator_breakdown": _sanitize_accel_breakdown(
                gp.get("accelerator_breakdown"), f"{p}.accelerator_breakdown"
            ),
            "parity_pass": _req_bool(gp, "parity_pass", p),
            "parity_sha256": _req_safe_str(gp, "parity_sha256", p, _SAFE_RE_SHA256),
        }
        if out["gpu_dram_probe"]["parity_pass"] is not True:
            raise SubmissionValidationError([f"`{p}.parity_pass` must be true"])

    if "reference_decode_ceilings" in raw:
        rdc = raw["reference_decode_ceilings"]
        if not isinstance(rdc, list):
            raise SubmissionValidationError(["`workloads.reference_decode_ceilings` must be a list"])
        clean_rdc: list[dict[str, Any]] = []
        for idx, item in enumerate(rdc):
            if not isinstance(item, Mapping):
                raise SubmissionValidationError([f"`workloads.reference_decode_ceilings[{idx}]` must be an object"])
            ip = f"workloads.reference_decode_ceilings[{idx}]"
            clean_rdc.append(
                {
                    "model": _req_safe_str(item, "model", ip, _SAFE_RE_SHORT_LABEL),
                    "b1_bw_ceiling_tok_s": _req_finite_float(item, "b1_bw_ceiling_tok_s", ip, min_val=0.0),
                    "b1_active_wt_gb": _req_finite_float(item, "b1_active_wt_gb", ip, min_val=0.0),
                    "b1_regime": _req_safe_str(item, "b1_regime", ip, re.compile(r"^(?:MEM-BW|COMPUTE)$")),
                    "prefill_512_floor_ms": _req_finite_float(item, "prefill_512_floor_ms", ip, min_val=0.0),
                    "prefill_512_ceiling_tok_s": _req_finite_float(item, "prefill_512_ceiling_tok_s", ip, min_val=0.0),
                }
            )
        out["reference_decode_ceilings"] = clean_rdc

    if not out:
        raise SubmissionValidationError(["`workloads` contains no recognized benchmark workloads"])
    return out


def _sanitize_outcomes(raw: Any) -> list[dict[str, str]]:
    if not isinstance(raw, list) or not raw:
        raise SubmissionValidationError(["`outcomes` must be a non-empty list"])
    cards: list[dict[str, str]] = []
    for idx, card in enumerate(raw):
        if not isinstance(card, Mapping):
            raise SubmissionValidationError([f"`outcomes[{idx}]` must be an object"])
        cp = f"outcomes[{idx}]"
        cards.append(
            {
                "id": _req_safe_str(card, "id", cp, _SAFE_RE_VERSION),
                "title": _req_safe_str(card, "title", cp, _SAFE_RE_SHORT_LABEL),
                "headline": _req_safe_str(card, "headline", cp, _SAFE_RE_OUTCOME_TEXT),
                "detail": _req_safe_str(card, "detail", cp, _SAFE_RE_OUTCOME_TEXT),
                "engine": _req_safe_str(card, "engine", cp, _SAFE_RE_SHORT_LABEL),
            }
        )
    return cards


def validate_and_sanitize_receipt(
    raw: Mapping[str, Any],
    *,
    fail_on_pii: bool = True,
    allow_drop_unknown_keys: bool = False,
) -> dict[str, Any]:
    """Validate Row-61/schema gates and rebuild a strictly allowlisted PII-free community receipt.

    - When `fail_on_pii=True` (default): any PII/secret pattern anywhere in `raw` blocks fail-closed.
    - When `allow_drop_unknown_keys=False` (default): unexpected keys outside the strict allowlist block fail-closed.
    - When `allow_drop_unknown_keys=True` and `fail_on_pii=False`: non-allowlisted keys are stripped while
      allowlisted fields are still strictly validated against format & PII rules (never allowing tainted values).
    """
    if not isinstance(raw, Mapping):
        raise SubmissionValidationError(["receipt must be a JSON object"])

    if fail_on_pii:
        pii_hits = scan_object_for_pii(raw, path="$", include_runtime_tokens=True)
        if pii_hits:
            raise SubmissionValidationError(pii_hits)

    if not allow_drop_unknown_keys:
        unknown_top = sorted(set(raw.keys()) - _ALLOWED_TOP_LEVEL_KEYS)
        if unknown_top:
            raise SubmissionValidationError([f"disallowed top-level keys: {unknown_top}"])

    schema_ver = _req_safe_str(raw, "schema_version", "$", _SAFE_RE_VERSION)
    if schema_ver != SCHEMA_VERSION:
        raise SubmissionValidationError([f"unsupported schema_version={schema_ver!r}; expected {SCHEMA_VERSION!r}"])

    generated_at = _req_safe_str(raw, "generated_at_utc", "$", _SAFE_RE_TIMESTAMP)
    profile = _req_safe_str(raw, "profile", "$", _SAFE_RE_VERSION)
    if profile not in VALID_PROFILES:
        raise SubmissionValidationError([f"unsupported profile={profile!r}"])

    # Hardware section (strict allowlist)
    hw_raw = raw.get("hardware")
    if not isinstance(hw_raw, Mapping):
        raise SubmissionValidationError(["missing or invalid `hardware` section"])
    if not allow_drop_unknown_keys:
        unk_hw = sorted(set(hw_raw.keys()) - _ALLOWED_HARDWARE_KEYS)
        if unk_hw:
            raise SubmissionValidationError([f"disallowed hardware keys: {unk_hw}"])

    caps_raw = hw_raw.get("capabilities")
    if not isinstance(caps_raw, Mapping):
        raise SubmissionValidationError(["missing or invalid `hardware.capabilities` section"])
    if not allow_drop_unknown_keys:
        unk_caps = sorted(set(caps_raw.keys()) - _ALLOWED_CAPABILITY_KEYS)
        if unk_caps:
            raise SubmissionValidationError([f"disallowed hardware.capabilities keys: {unk_caps}"])
    clean_caps: dict[str, bool | None] = {}
    for ck in sorted(_ALLOWED_CAPABILITY_KEYS):
        if ck in caps_raw:
            cv = caps_raw[ck]
            if cv is not None and not isinstance(cv, bool):
                raise SubmissionValidationError([f"`hardware.capabilities.{ck}` must be bool or null"])
            clean_caps[ck] = cv

    clean_hw: dict[str, Any] = {
        "system": _req_safe_str(hw_raw, "system", "hardware", _SAFE_RE_VERSION),
        "machine": _req_safe_str(hw_raw, "machine", "hardware", _SAFE_RE_VERSION),
        "brand": _req_safe_str(hw_raw, "brand", "hardware", _SAFE_RE_BRAND),
        "chip_family": _req_safe_str(hw_raw, "chip_family", "hardware", _SAFE_RE_BRAND),
        "hw_model": _req_safe_str(hw_raw, "hw_model", "hardware", _SAFE_RE_HW_MODEL),
        "mem_gb": _req_int(hw_raw, "mem_gb", "hardware", min_val=1, max_val=2048),
        "cpu_cores": _req_int(hw_raw, "cpu_cores", "hardware", min_val=1, max_val=512),
        "perf_cores": _opt_int(hw_raw, "perf_cores", "hardware", min_val=0),
        "eff_cores": _opt_int(hw_raw, "eff_cores", "hardware", min_val=0),
        "cpu_topology": _req_safe_str(hw_raw, "cpu_topology", "hardware", _SAFE_RE_BRAND),
        "gpu_cores": _opt_int(hw_raw, "gpu_cores", "hardware", min_val=0),
        "gpu_family": _req_safe_str(hw_raw, "gpu_family", "hardware", _SAFE_RE_BRAND),
        "ane_cores": _opt_int(hw_raw, "ane_cores", "hardware", min_val=0),
        "ane_arch": _opt_safe_str(hw_raw, "ane_arch", "hardware", _SAFE_RE_VERSION),
        "thunderbolt": _opt_safe_str(hw_raw, "thunderbolt", "hardware", _SAFE_RE_VERSION),
        "macos_version": _opt_safe_str(hw_raw, "macos_version", "hardware", _SAFE_RE_VERSION),
        "macos_build": _opt_safe_str(hw_raw, "macos_build", "hardware", _SAFE_RE_VERSION),
        "xcode_sdk_version": _opt_safe_str(hw_raw, "xcode_sdk_version", "hardware", _SAFE_RE_VERSION),
        "python_version": _req_safe_str(hw_raw, "python_version", "hardware", _SAFE_RE_VERSION),
        "mlx_version": _opt_safe_str(hw_raw, "mlx_version", "hardware", _SAFE_RE_VERSION),
        "mlx_architecture": _opt_safe_str(hw_raw, "mlx_architecture", "hardware", _SAFE_RE_VERSION),
        "capabilities": clean_caps,
    }

    # Roofline section (strict allowlist)
    rf_raw = raw.get("roofline")
    if not isinstance(rf_raw, Mapping):
        raise SubmissionValidationError(["missing or invalid `roofline` section"])
    if not allow_drop_unknown_keys:
        unk_rf = sorted(set(rf_raw.keys()) - _ALLOWED_ROOFLINE_KEYS)
        if unk_rf:
            raise SubmissionValidationError([f"disallowed roofline keys: {unk_rf}"])
    clean_rf: dict[str, Any] = {
        "chip_profile": _req_safe_str(rf_raw, "chip_profile", "roofline", _SAFE_RE_BRAND),
        "chip_family": _req_safe_str(rf_raw, "chip_family", "roofline", _SAFE_RE_BRAND),
        "gpu_family": _req_safe_str(rf_raw, "gpu_family", "roofline", _SAFE_RE_BRAND),
        "has_nax": _req_bool(rf_raw, "has_nax", "roofline"),
        "nominal_dram_gbs": _req_finite_float(rf_raw, "nominal_dram_gbs", "roofline", min_val=1.0),
        "empirical_dram_gbs": _req_finite_float(rf_raw, "empirical_dram_gbs", "roofline", min_val=1.0),
        "empirical_gpu_tf": _req_finite_float(rf_raw, "empirical_gpu_tf", "roofline", min_val=0.1),
        "empirical_ridge_flop_per_byte": _req_finite_float(rf_raw, "empirical_ridge_flop_per_byte", "roofline", min_val=0.1),
        "profile_source": _req_safe_str(rf_raw, "profile_source", "roofline", _SAFE_RE_VERSION),
    }

    # Hygiene section (unconditional fail-closed Row-61 enforcement!)
    hy_raw = raw.get("hygiene")
    if not isinstance(hy_raw, Mapping):
        raise SubmissionValidationError(["missing or invalid `hygiene` section"])
    if not allow_drop_unknown_keys:
        unk_hy = sorted(set(hy_raw.keys()) - _ALLOWED_HYGIENE_KEYS)
        if unk_hy:
            raise SubmissionValidationError([f"disallowed hygiene keys: {unk_hy}"])

    swap_delta = _req_finite_float(hy_raw, "swap_delta_mib", "hygiene")
    finalized = _req_bool(hy_raw, "finalized", "hygiene")
    quiescent = _req_bool(hy_raw, "quiescent", "hygiene")
    contender_cnt = _req_int(hy_raw, "quiescence_contender_count", "hygiene", min_val=0)
    chain_ops = _req_int(hy_raw, "chain_ops", "hygiene", min_val=0)
    parity_pass = _req_bool(hy_raw, "parity_pass", "hygiene")
    parity_sha = _req_safe_str(hy_raw, "parity_sha256", "hygiene", _SAFE_RE_SHA256)
    peak_gb = _req_finite_float(hy_raw, "peak_phys_footprint_gb", "hygiene")
    end_gb = _req_finite_float(hy_raw, "end_phys_footprint_gb", "hygiene")

    gate_errors: list[str] = []
    if swap_delta > 0.0:
        gate_errors.append(f"fail-closed swap gate: swap_delta_mib={swap_delta:.2f} > 0")
    if not finalized:
        gate_errors.append("fail-closed Row-61 gate: locked_swap_window finalized != true")
    if not quiescent or contender_cnt > 0:
        gate_errors.append(
            f"fail-closed quiescence gate: quiescent={quiescent}, contenders={contender_cnt}"
        )
    if not parity_pass:
        gate_errors.append("fail-closed parity gate: parity_pass != true")
    if peak_gb <= 0.0 or end_gb <= 0.0:
        gate_errors.append(f"fail-closed footprint gate: peak={peak_gb}, end={end_gb} must be > 0")
    if chain_ops < MIN_CHAIN_OPS:
        gate_errors.append(f"fail-closed anti-DCE gate: chain_ops={chain_ops} < {MIN_CHAIN_OPS}")
    if gate_errors:
        raise SubmissionValidationError(gate_errors)

    raw_cats = hy_raw.get("quiescence_categories", [])
    if not isinstance(raw_cats, list) or any(str(c) not in _ALLOWED_QUIESCENCE_CATEGORIES for c in raw_cats):
        raise SubmissionValidationError(["`hygiene.quiescence_categories` contains invalid category"])

    clean_hy: dict[str, Any] = {
        "peak_phys_footprint_gb": peak_gb,
        "end_phys_footprint_gb": end_gb,
        "swap_start_mib": _req_finite_float(hy_raw, "swap_start_mib", "hygiene", min_val=0.0),
        "swap_end_mib": _req_finite_float(hy_raw, "swap_end_mib", "hygiene", min_val=0.0),
        "swap_delta_mib": swap_delta,
        "hold_s": _req_finite_float(hy_raw, "hold_s", "hygiene", min_val=0.0),
        "wait_s": _req_finite_float(hy_raw, "wait_s", "hygiene", min_val=0.0),
        "finalized": True,
        "quiescent": True,
        "quiescence_contender_count": 0,
        "quiescence_categories": [],
        "chain_ops": chain_ops,
        "parity_pass": True,
        "parity_sha256": parity_sha,
        "submission_eligible": True,
    }

    # Workloads & outcomes (strict allowlist)
    wl_raw = raw.get("workloads")
    if isinstance(wl_raw, Mapping) and not allow_drop_unknown_keys:
        unk_wl = sorted(set(wl_raw.keys()) - _ALLOWED_WORKLOAD_KEYS)
        if unk_wl:
            raise SubmissionValidationError([f"disallowed workloads keys: {unk_wl}"])
    clean_workloads = _sanitize_workloads(wl_raw)
    clean_outcomes = _sanitize_outcomes(raw.get("outcomes"))

    sanitized: dict[str, Any] = {
        "schema_version": schema_ver,
        "generated_at_utc": generated_at,
        "profile": profile,
        "hardware": clean_hw,
        "roofline": clean_rf,
        "workloads": clean_workloads,
        "outcomes": clean_outcomes,
        "hygiene": clean_hy,
    }

    # Post-reconstruction output verification barrier
    serialized = json.dumps(sanitized, indent=2, sort_keys=False) + "\n"
    assert_zero_pii_leak(serialized, context="sanitized_community_json")
    return sanitized


def _chip_slug(brand: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", brand.strip().lower()).strip("_")
    return slug or "apple_silicon"


def build_community_pr_bundle(
    raw_receipt: Mapping[str, Any],
    *,
    fail_on_pii: bool = True,
    allow_drop_unknown_keys: bool = False,
) -> dict[str, Any]:
    """Validate, sanitize, and construct the full community PR bundle (filename, JSON, PR title & Markdown body)."""
    sanitized = validate_and_sanitize_receipt(
        raw_receipt,
        fail_on_pii=fail_on_pii,
        allow_drop_unknown_keys=allow_drop_unknown_keys,
    )
    canonical_bytes = json.dumps(sanitized, sort_keys=True, separators=(",", ":")).encode("utf-8")
    short_sha = hashlib.sha256(canonical_bytes).hexdigest()[:8]

    hw = sanitized["hardware"]
    rf = sanitized["roofline"]
    hy = sanitized["hygiene"]
    chip_s = _chip_slug(str(hw["brand"]))
    mem_gb = int(hw["mem_gb"])
    filename = f"{chip_s}_{mem_gb}gb_{short_sha}.json"
    target_rel_path = f"{COMMUNITY_RECEIPT_DIR}/{filename}"

    sanitized_json = json.dumps(sanitized, indent=2, sort_keys=False) + "\n"
    branch_name = f"bench/community-{chip_s}-{mem_gb}gb-{short_sha}"
    pr_title = f"bench(community): {hw['brand']} ({mem_gb}GB) - {sanitized['profile']} receipt [{short_sha}]"

    outcome_lines = [
        f"| **{str(c['title']).replace('|', '\\|')}** | `{str(c['headline']).replace('|', '\\|')}` | {str(c['engine']).replace('|', '\\|')} |"
        for c in sanitized["outcomes"]
    ]
    row_md = render_markdown_table_row(sanitized)

    pr_body_lines = [
        f"## Community Hardware Benchmark Receipt: {hw['brand']} ({mem_gb} GB UMA)",
        "",
        f"- **Target File:** `{target_rel_path}`",
        f"- **Chip & Silicon:** `{hw['brand']}` (`{hw['hw_model']}`, {hw['cpu_cores']} CPU [{hw['cpu_topology']}], "
        f"{hw.get('gpu_cores') or '?'} GPU [{hw['gpu_family']}], {hw.get('ane_cores') or '?'} ANE)",
        f"- **Software:** macOS `{hw.get('macos_version') or 'unknown'}` (`{hw.get('macos_build') or 'n/a'}`) | "
        f"MLX `{hw.get('mlx_version') or 'n/a'}` | Python `{hw['python_version']}`",
        f"- **Silicon Roofline:** `{rf['empirical_dram_gbs']:.1f} GB/s` empirical DRAM "
        f"(`{rf['nominal_dram_gbs']:.1f} GB/s` nominal) | `{rf['empirical_gpu_tf']:.2f} TFLOPS` GPU | "
        f"Ridge `{rf['empirical_ridge_flop_per_byte']:.1f} FLOP/B`",
        "",
        "### Human Wall-Clock Outcomes",
        "",
        "| Outcome | Measured Result | Engine |",
        "| --- | --- | --- |",
        *outcome_lines,
        "",
        "### Row-61 Benchmark Hygiene & Verification",
        "",
        f"- `peak_phys_footprint_gb`: `{hy['peak_phys_footprint_gb']:.4f} GB`",
        f"- `end_phys_footprint_gb`: `{hy['end_phys_footprint_gb']:.4f} GB`",
        f"- `swap_delta_mib`: `{hy['swap_delta_mib']:.2f} MiB` (`finalized={hy['finalized']}`)",
        f"- `quiescent`: `{hy['quiescent']}` (`contenders={hy['quiescence_contender_count']}`)",
        f"- `chain_ops`: `{hy['chain_ops']}` | `parity_pass`: `{hy['parity_pass']}` | `parity_sha256`: `{hy['parity_sha256']}`",
        f"- **PII Audit:** Verified zero usernames, home paths, hostnames, IP/MAC addresses, serials, or env secrets.",
        "",
        "### Leaderboard Table Row",
        "",
        "| Chip | RAM | Profile | DRAM BW (% Roofline) | 100K Index (s) | Hybrid Q=1 / Q=16 (ms/q) | Peak GB | Swap MiB | Parity SHA-256 |",
        "| --- | ---: | --- | --- | ---: | --- | ---: | ---: | --- |",
        row_md,
    ]
    pr_body = "\n".join(pr_body_lines) + "\n"

    # Final post-serialization zero-leak verification over EVERY emitted artifact
    assert_zero_pii_leak(target_rel_path, context="target_rel_path")
    assert_zero_pii_leak(branch_name, context="branch_name")
    assert_zero_pii_leak(pr_title, context="pr_title")
    assert_zero_pii_leak(sanitized_json, context="sanitized_json")
    assert_zero_pii_leak(pr_body, context="pr_body")

    gh_cmd = [
        "gh",
        "pr",
        "create",
        "--title",
        pr_title,
        "--body-file",
        "<pr_body.md>",
    ]

    return {
        "short_sha": short_sha,
        "filename": filename,
        "target_rel_path": target_rel_path,
        "branch_name": branch_name,
        "pr_title": pr_title,
        "pr_body": pr_body,
        "sanitized_receipt": sanitized,
        "sanitized_json": sanitized_json,
        "gh_pr_command_preview": gh_cmd,
    }


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            fp.write(text)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def open_community_pr(
    bundle: Mapping[str, Any],
    *,
    repo_root: Path,
    repo_slug: str | None = None,
    runner: Any = subprocess.run,
) -> dict[str, Any]:
    """Create a branch, write the sanitized community receipt, commit, push, and invoke `gh pr create`."""
    # Re-verify zero PII before touching disk or invoking gh.
    assert_zero_pii_leak(str(bundle["sanitized_json"]), context="open_pr_json")
    assert_zero_pii_leak(str(bundle["pr_body"]), context="open_pr_body")
    assert_zero_pii_leak(str(bundle["pr_title"]), context="open_pr_title")

    auth = runner(["gh", "auth", "status"], check=False, capture_output=True, text=True)
    if getattr(auth, "returncode", 1) != 0:
        raise RuntimeError("`gh auth status` failed; sign in via `gh auth login` before using --open-pr.")

    target_abs = repo_root / str(bundle["target_rel_path"])
    branch_name = str(bundle["branch_name"])
    _atomic_write_text(target_abs, str(bundle["sanitized_json"]))

    runner(["git", "checkout", "-b", branch_name], cwd=str(repo_root), check=True, capture_output=True, text=True)
    runner(
        ["git", "add", str(bundle["target_rel_path"])],
        cwd=str(repo_root),
        check=True,
        capture_output=True,
        text=True,
    )
    runner(
        ["git", "commit", "-m", str(bundle["pr_title"])],
        cwd=str(repo_root),
        check=True,
        capture_output=True,
        text=True,
    )
    runner(
        ["git", "push", "-u", "origin", branch_name],
        cwd=str(repo_root),
        check=True,
        capture_output=True,
        text=True,
    )

    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".md", delete=False) as tmp_body:
        tmp_body.write(str(bundle["pr_body"]))
        body_path = Path(tmp_body.name)
    try:
        cmd = ["gh", "pr", "create", "--title", str(bundle["pr_title"]), "--body-file", str(body_path)]
        if repo_slug:
            cmd.extend(["--repo", repo_slug])
        res = runner(cmd, cwd=str(repo_root), check=True, capture_output=True, text=True)
        return {
            "opened": True,
            "branch": branch_name,
            "target_rel_path": str(bundle["target_rel_path"]),
            "pr_url": str(getattr(res, "stdout", "")).strip(),
        }
    finally:
        body_path.unlink(missing_ok=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bench_submit",
        description="Validate, PII-scrub (strict allowlist), and package a community hardware benchmark PR.",
    )
    p.add_argument("--receipt", type=Path, required=True, help="Path to JSON receipt produced by fast-silicon-bench.")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Validate and preview PR payload locally without network or git mutations (default).",
    )
    mode.add_argument(
        "--open-pr",
        action="store_true",
        help="Explicitly create a git branch and open a GitHub PR via `gh pr create`.",
    )
    p.add_argument(
        "--allow-drop-unknown-keys",
        action="store_true",
        help="Strip non-allowlisted keys instead of failing on unknown keys (PII in allowlisted fields is STILL blocked).",
    )
    p.add_argument("--json-out", type=Path, default=None, help="Optional path to write the sanitized community JSON.")
    p.add_argument("--pr-body-out", type=Path, default=None, help="Optional path to write the sanitized PR Markdown body.")
    p.add_argument("--repo", type=str, default=None, help="Optional GitHub `owner/repo` target for --open-pr.")
    p.add_argument("--json", action="store_true", help="Print structured dry-run bundle summary as JSON.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        raw = load_receipt_json(args.receipt)
        bundle = build_community_pr_bundle(
            raw,
            fail_on_pii=True,
            allow_drop_unknown_keys=bool(args.allow_drop_unknown_keys),
        )
    except SubmissionValidationError as exc:
        print(f"[bench_submit] REJECTED (fail-closed): {exc}", file=sys.stderr)
        return 2

    if args.json_out is not None:
        _atomic_write_text(args.json_out, bundle["sanitized_json"])
    if args.pr_body_out is not None:
        _atomic_write_text(args.pr_body_out, bundle["pr_body"])

    if args.open_pr:
        try:
            pr_info = open_community_pr(bundle, repo_root=Path.cwd(), repo_slug=args.repo)
        except Exception as exc:
            print(f"[bench_submit] ERROR opening PR: {exc}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(pr_info, indent=2))
        else:
            print(f"[bench_submit] PR opened: {pr_info['pr_url']} ({pr_info['target_rel_path']})")
        return 0

    # Dry-run default (zero network, zero git mutations)
    if args.json:
        preview = {
            "mode": "dry_run",
            "short_sha": bundle["short_sha"],
            "target_rel_path": bundle["target_rel_path"],
            "branch_name": bundle["branch_name"],
            "pr_title": bundle["pr_title"],
            "pr_body": bundle["pr_body"],
            "gh_pr_command_preview": bundle["gh_pr_command_preview"],
            "sanitized_receipt": bundle["sanitized_receipt"],
        }
        print(json.dumps(preview, indent=2))
    else:
        print(f"[bench_submit] DRY-RUN OK (zero network, zero PII leaks)")
        print(f"  Target file : {bundle['target_rel_path']}")
        print(f"  Branch      : {bundle['branch_name']}")
        print(f"  PR Title    : {bundle['pr_title']}")
        print(f"  Short SHA   : {bundle['short_sha']}")
        print("--- PR BODY PREVIEW ---")
        print(bundle["pr_body"], end="")
    return 0


__all__ = [
    "COMMUNITY_RECEIPT_DIR",
    "SubmissionValidationError",
    "assert_zero_pii_leak",
    "build_arg_parser",
    "build_community_pr_bundle",
    "load_receipt_json",
    "main",
    "open_community_pr",
    "scan_object_for_pii",
    "scan_text_for_pii",
    "validate_and_sanitize_receipt",
]


if __name__ == "__main__":
    raise SystemExit(main())

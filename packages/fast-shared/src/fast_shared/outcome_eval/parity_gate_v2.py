"""Batch-invariance-aware Parity Gate v2 (pure Python + NumPy, zero MLX imports).

Replaces brittle exact-text greedy SHA-256 parity gates with four orthogonal checks:

1. **Check 1 (`evaluate_reuse_exactness`)**:
   Bit-exact prefix/state reuse when batch geometry is held fixed
   (0 token diffs, 0.0 max |dlogit|, 0.0 max |dKV|).
2. **Check 2 (`evaluate_teacher_forced_closeness`)**:
   Teacher-forced closeness on identical token histories: per-step
   ``max_abs_dlogit <= tau_logit`` (default 1.5), and any greedy argmax flip
   must occur at a near-tie (``ref_top1_top2_margin <= tau_margin``, default 0.75)
   with each side's chosen token inside the other's top-k (default k=2, rank <= 1).
3. **Check 3 (`evaluate_first_divergence_top_k`)**:
   vLLM ``check_logprobs_close``-style free-run check: find the first free-run
   token divergence (if any), verify each side's pick is within the other's
   top-k (default k=2) at that step, then stop comparing.
4. **Nonce Canary (`evaluate_nonce_canary`)**:
   Per-client unique nonce placed in the user turn (outside any shared prefix),
   verified across ALL runs and waves (own nonce echoed, zero cross-client leaks).

Run-to-run exact-string parity across all A x B pairs is preserved strictly as a
non-gating diagnostic report (`compute_diagnostic_exact_string_parity`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import math
from typing import Any

import numpy as np

DEFAULT_TAU_LOGIT: float = 1.5
DEFAULT_TAU_MARGIN: float = 0.75
DEFAULT_TOP_K: int = 2
DEFAULT_REUSE_LOGIT_TOL: float = 0.0
DEFAULT_REUSE_KV_TOL: float = 0.0


# ---------------------------------------------------------------------------
# Internal normalization & ranking primitives
# ---------------------------------------------------------------------------
def _to_json_scalar(val: Any) -> Any:
    if isinstance(val, (np.floating, float)):
        f = float(val)
        return None if not math.isfinite(f) else f
    if isinstance(val, (np.integer, int)) and not isinstance(val, bool):
        return int(val)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    return val


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    if isinstance(val, (int, float, np.integer, np.floating)):
        return math.isfinite(float(val))
    return False


def _normalize_token_mapping(
    tokens: Mapping[str, Sequence[int]] | Sequence[Sequence[int]] | Sequence[int] | np.ndarray,
    *,
    name: str,
) -> dict[str, list[int]]:
    if isinstance(tokens, Mapping):
        out: dict[str, list[int]] = {}
        for k, seq in tokens.items():
            if isinstance(seq, np.ndarray):
                arr = seq.reshape(-1).tolist()
            else:
                arr = list(seq)
            out[str(k)] = [int(x) for x in arr]
        return out
    if isinstance(tokens, np.ndarray):
        if tokens.ndim == 1:
            return {"seq_0": [int(x) for x in tokens.tolist()]}
        if tokens.ndim == 2:
            return {f"seq_{i}": [int(x) for x in tokens[i].tolist()] for i in range(tokens.shape[0])}
        raise ValueError(f"{name} ndarray must be 1D or 2D, got shape {tokens.shape}")
    items = list(tokens)
    if not items:
        return {}
    first = items[0]
    if isinstance(first, (int, np.integer)) and not isinstance(first, bool):
        return {"seq_0": [int(x) for x in items]}
    return {f"seq_{i}": [int(x) for x in seq] for i, seq in enumerate(items)}


def _coerce_step_logit_matrix(raw: Sequence[Any] | np.ndarray, *, name: str) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim != 2:
        raise ValueError(f"{name} must be 1D (V,) or 2D (T, V), got shape {arr.shape}")
    return arr


def _normalize_logit_mapping(
    logits: Mapping[str, Any] | Sequence[Any] | np.ndarray,
    *,
    name: str,
) -> dict[str, np.ndarray]:
    if isinstance(logits, Mapping):
        return {
            str(k): _coerce_step_logit_matrix(v, name=f"{name}[{k!r}]")
            for k, v in logits.items()
        }
    if isinstance(logits, np.ndarray):
        if logits.ndim in (1, 2):
            return {"seq_0": _coerce_step_logit_matrix(logits, name=name)}
        if logits.ndim == 3:
            return {
                f"seq_{i}": np.asarray(logits[i], dtype=np.float64)
                for i in range(logits.shape[0])
            }
        raise ValueError(f"{name} ndarray must be 1D, 2D, or 3D, got shape {logits.shape}")
    items = list(logits)
    if not items:
        return {}
    first = items[0]
    if isinstance(first, (int, float, np.number)) and not isinstance(first, bool):
        return {"seq_0": _coerce_step_logit_matrix(items, name=name)}
    first_arr = np.asarray(first)
    if first_arr.ndim == 1:
        # Sequence of step vectors for a single sequence: shape (T, V).
        return {"seq_0": _coerce_step_logit_matrix(items, name=name)}
    return {
        f"seq_{i}": _coerce_step_logit_matrix(seq, name=f"{name}[{i}]")
        for i, seq in enumerate(items)
    }


def _extract_kv_diff_max_abs(entry: Any) -> tuple[float, bool, str | None]:
    """Extract max_abs diff from a scalar float or probe_parity_margins.kv_diff layer list.

    Returns ``(max_abs_diff, is_finite, error_reason)``.
    """
    if _is_finite_number(entry):
        return float(entry), True, None
    if isinstance(entry, (float, np.floating)):
        return float("inf"), False, "non-finite scalar kv diff"
    if isinstance(entry, Sequence) and not isinstance(entry, (str, bytes)):
        if len(entry) == 0:
            return float("inf"), False, "empty kv diff layer list"
        worst = 0.0
        saw_tensor = False
        for idx, row in enumerate(entry):
            if not isinstance(row, Mapping):
                return float("inf"), False, f"unexpected kv diff entry type at layer {idx}"
            for key in ("k", "v"):
                sub = row.get(key)
                if sub is None:
                    continue
                saw_tensor = True
                if not isinstance(sub, Mapping):
                    return float("inf"), False, f"unexpected kv diff sub-entry at layer {idx}.{key}"
                if "shape_mismatch" in sub:
                    return float("inf"), False, f"layer {idx}.{key} shape_mismatch={sub['shape_mismatch']}"
                val = sub.get("max_abs")
                if not _is_finite_number(val):
                    return float("inf"), False, f"layer {idx}.{key} non-finite max_abs={val!r}"
                worst = max(worst, float(val))
        if not saw_tensor:
            return float("inf"), False, "kv diff layer list contained no k/v tensors"
        return worst, True, None
    return float("inf"), False, f"unsupported kv diff entry type: {type(entry).__name__}"


def _compare_nested_kv_arrays(ref_obj: Any, cand_obj: Any, *, path: str) -> tuple[float, list[str]]:
    """Recursively compute max_abs diff between two matching KV structures (arrays/dicts/lists)."""
    failures: list[str] = []
    if ref_obj is None and cand_obj is None:
        return 0.0, failures
    if (ref_obj is None) != (cand_obj is None):
        failures.append(f"{path}: None mismatch")
        return float("inf"), failures
    if isinstance(ref_obj, Mapping) and isinstance(cand_obj, Mapping):
        r_keys = set(ref_obj.keys())
        c_keys = set(cand_obj.keys())
        if r_keys != c_keys:
            failures.append(f"{path}: key mismatch ref={sorted(r_keys)} cand={sorted(c_keys)}")
            return float("inf"), failures
        worst = 0.0
        for k in sorted(r_keys):
            sub_max, sub_fail = _compare_nested_kv_arrays(ref_obj[k], cand_obj[k], path=f"{path}.{k}")
            worst = max(worst, sub_max)
            failures.extend(sub_fail)
        return worst, failures
    if (
        isinstance(ref_obj, Sequence)
        and isinstance(cand_obj, Sequence)
        and not isinstance(ref_obj, (str, bytes, np.ndarray))
        and not isinstance(cand_obj, (str, bytes, np.ndarray))
    ):
        # Distinguish list of tensors/dicts from raw numeric sequence.
        if ref_obj and isinstance(ref_obj[0], (Mapping, np.ndarray, list, tuple)):
            if len(ref_obj) != len(cand_obj):
                failures.append(f"{path}: length mismatch ref={len(ref_obj)} cand={len(cand_obj)}")
                return float("inf"), failures
            worst = 0.0
            for idx, (ra, ca) in enumerate(zip(ref_obj, cand_obj)):
                sub_max, sub_fail = _compare_nested_kv_arrays(ra, ca, path=f"{path}[{idx}]")
                worst = max(worst, sub_max)
                failures.extend(sub_fail)
            return worst, failures
    ra = np.asarray(ref_obj, dtype=np.float64)
    ca = np.asarray(cand_obj, dtype=np.float64)
    if ra.shape != ca.shape:
        failures.append(f"{path}: shape mismatch ref={list(ra.shape)} cand={list(ca.shape)}")
        return float("inf"), failures
    if ra.size == 0:
        return 0.0, failures
    if not (np.all(np.isfinite(ra)) and np.all(np.isfinite(ca))):
        failures.append(f"{path}: non-finite KV tensor values")
        return float("inf"), failures
    return float(np.max(np.abs(ra - ca))), failures


def top2_from_logits(logits_row: np.ndarray | Sequence[float]) -> tuple[int, float, int, float]:
    """Return ``(top1_id, top1_val, top2_id, top2_val)`` from a 1D logit vector.

    Exact top-1 ties follow NumPy ``argmax`` (lowest token index wins), and the
    top-1/top-2 margin ``top1_val - top2_val`` is ``0.0`` when tied.
    """
    arr = np.asarray(logits_row, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("logits_row must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("logits_row must contain only finite values")
    top1 = int(np.argmax(arr))
    v1 = float(arr[top1])
    if arr.size == 1:
        return top1, v1, top1, float("-inf")
    masked = arr.copy()
    masked[top1] = -np.inf
    top2 = int(np.argmax(masked))
    v2 = float(arr[top2])
    return top1, v1, top2, v2


def token_rank_in_logits(logits_row: np.ndarray | Sequence[float], token_id: int) -> int:
    """Return the 0-indexed rank of ``token_id`` in ``logits_row`` (0 = top-1, 1 = top-2, ...).

    Ties receive the best (lowest) rank, matching ``int(np.sum(row > row[token_id]))``.
    """
    arr = np.asarray(logits_row, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("logits_row must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("logits_row must contain only finite values")
    tid = int(token_id)
    if tid < 0 or tid >= arr.size:
        raise ValueError(f"token_id {tid} out of range for vocab size {arr.size}")
    return int(np.sum(arr > arr[tid]))


# ---------------------------------------------------------------------------
# Per-client nonce canary utilities
# ---------------------------------------------------------------------------
def make_client_nonces(
    client_ids: Sequence[str],
    *,
    prefix: str = "FS",
    salt: str = "gate-v2",
    hex_len: int = 6,
) -> dict[str, str]:
    """Generate deterministic, unique, easily-echoed session nonces for each client ID."""
    ids = [str(cid) for cid in client_ids]
    if not ids:
        raise ValueError("client_ids must be non-empty")
    if len(set(ids)) != len(ids):
        raise ValueError("client_ids must be unique")
    clean_prefix = str(prefix).strip()
    if not clean_prefix:
        raise ValueError("prefix must be non-empty")
    hlen = max(4, int(hex_len))

    nonces: dict[str, str] = {}
    used: set[str] = set()
    for cid in ids:
        attempt = 0
        while True:
            digest = hashlib.sha256(f"{salt}:{cid}:{attempt}".encode("utf-8")).hexdigest()[:hlen].upper()
            code = f"{clean_prefix}-{digest}"
            if code not in used:
                used.add(code)
                nonces[cid] = code
                break
            attempt += 1
    return nonces


def build_nonce_prompt(user_prompt: str, nonce: str) -> str:
    """Wrap a user turn (outside the shared system prefix) with a per-client nonce echo instruction."""
    code = str(nonce).strip()
    if not code:
        raise ValueError("nonce must be non-empty")
    return f"Session code {code}. Start your reply with {code}. {str(user_prompt)}"


def _extract_client_text_and_status(raw: Any) -> tuple[str, int | None]:
    if isinstance(raw, Mapping):
        text = str(raw.get("text", ""))
        raw_status = raw.get("status")
        status = int(raw_status) if raw_status is not None else None
        return text, status
    return str(raw), None


def _normalize_nonce_observations(
    observations: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    default_nonces: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Normalize run/wave observation structures into a list of canonical wave records."""
    if isinstance(observations, Mapping):
        if not observations:
            return []
        # Single-wave flat mapping {client_id: text_or_client_dict}?
        all_keys_are_clients = all(str(k) in default_nonces for k in observations.keys())
        values_look_like_clients = all(
            isinstance(v, str) or (isinstance(v, Mapping) and ("text" in v or "status" in v))
            for v in observations.values()
        )
        if all_keys_are_clients and values_look_like_clients:
            return [{"label": "wave_0", "clients": dict(observations), "nonces": dict(default_nonces)}]
        waves: list[dict[str, Any]] = []
        for label, entry in observations.items():
            if isinstance(entry, Mapping) and "clients" in entry and isinstance(entry["clients"], Mapping):
                waves.append(
                    {
                        "label": str(label),
                        "clients": dict(entry["clients"]),
                        "nonces": dict(entry.get("nonces") or default_nonces),
                    }
                )
            elif isinstance(entry, Mapping):
                waves.append({"label": str(label), "clients": dict(entry), "nonces": dict(default_nonces)})
            else:
                raise ValueError(f"Unsupported nonce observation entry for wave {label!r}")
        return waves

    waves = []
    for idx, rec in enumerate(observations):
        if not isinstance(rec, Mapping):
            raise ValueError(f"Observation at index {idx} must be a mapping")
        clients = rec.get("clients")
        if not isinstance(clients, Mapping):
            raise ValueError(f"Observation at index {idx} must contain a 'clients' mapping")
        run_id = rec.get("run_id")
        wave_name = rec.get("wave") or rec.get("label") or f"wave_{idx}"
        label = f"{run_id}/{wave_name}" if run_id is not None else str(wave_name)
        waves.append(
            {
                "label": label,
                "clients": dict(clients),
                "nonces": dict(rec.get("nonces") or default_nonces),
            }
        )
    return waves


def _validate_nonces(nonces: Mapping[str, str], *, case_sensitive: bool) -> dict[str, str]:
    if not nonces:
        raise ValueError("nonces must be non-empty")
    clean: dict[str, str] = {}
    for cid, code in nonces.items():
        c = str(code).strip()
        if not c:
            raise ValueError(f"nonce for client {cid!r} must be non-empty")
        clean[str(cid)] = c
    norm_items = [(cid, c if case_sensitive else c.lower()) for cid, c in clean.items()]
    seen_vals: dict[str, str] = {}
    for cid, nv in norm_items:
        if nv in seen_vals:
            raise ValueError(f"duplicate nonce between {seen_vals[nv]!r} and {cid!r}")
        seen_vals[nv] = cid
    for i, (cid_a, va) in enumerate(norm_items):
        for j, (cid_b, vb) in enumerate(norm_items):
            if i != j and va in vb:
                raise ValueError(f"nonce for {cid_a!r} ({clean[cid_a]!r}) is a substring of {cid_b!r} ({clean[cid_b]!r})")
    return clean


def evaluate_nonce_canary(
    observations: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    nonces: Mapping[str, str],
    *,
    case_sensitive: bool = True,
    require_all_clients: bool = True,
) -> dict[str, Any]:
    """Check per-client nonce echo and zero cross-client leaks across ALL runs and waves."""
    default_nonces = _validate_nonces(nonces, case_sensitive=case_sensitive)
    waves = _normalize_nonce_observations(observations, default_nonces)

    failures: list[str] = []
    per_wave: list[dict[str, Any]] = []
    total_checks = 0
    passed_checks = 0
    missing_own_count = 0
    cross_client_leak_count = 0
    missing_client_count = 0

    for wave in waves:
        label = str(wave["label"])
        wave_nonces = _validate_nonces(wave["nonces"], case_sensitive=case_sensitive)
        clients = wave["clients"]
        wave_failures: list[str] = []
        wave_client_details: dict[str, Any] = {}

        if require_all_clients:
            for expected_cid in sorted(wave_nonces.keys()):
                if expected_cid not in clients:
                    missing_client_count += 1
                    msg = f"{label}/{expected_cid}: missing client response"
                    wave_failures.append(msg)
                    failures.append(msg)

        for cid, raw_client in clients.items():
            cid_s = str(cid)
            if cid_s not in wave_nonces:
                msg = f"{label}/{cid_s}: unexpected client_id not in nonces"
                wave_failures.append(msg)
                failures.append(msg)
                continue
            total_checks += 1
            text, status = _extract_client_text_and_status(raw_client)
            haystack = text if case_sensitive else text.lower()
            own_code = wave_nonces[cid_s]
            own_needle = own_code if case_sensitive else own_code.lower()
            own_present = own_needle in haystack

            leaked_from: list[str] = []
            for other_cid, other_code in sorted(wave_nonces.items()):
                if other_cid == cid_s:
                    continue
                other_needle = other_code if case_sensitive else other_code.lower()
                if other_needle in haystack:
                    leaked_from.append(other_cid)

            status_ok = status is None or status == 200
            client_ok = bool(status_ok and own_present and not leaked_from)
            if client_ok:
                passed_checks += 1
            else:
                if not status_ok:
                    msg = f"{label}/{cid_s}: non-200 status={status}"
                    wave_failures.append(msg)
                    failures.append(msg)
                if not own_present:
                    missing_own_count += 1
                    msg = f"{label}/{cid_s}: own nonce {own_code!r} missing from reply"
                    wave_failures.append(msg)
                    failures.append(msg)
                if leaked_from:
                    cross_client_leak_count += len(leaked_from)
                    msg = f"{label}/{cid_s}: cross-client nonce leak from {leaked_from}"
                    wave_failures.append(msg)
                    failures.append(msg)

            wave_client_details[cid_s] = {
                "passed": client_ok,
                "own_nonce": own_code,
                "own_present": own_present,
                "leaked_from": leaked_from,
                "status": status,
            }

        per_wave.append(
            {
                "wave": label,
                "passed": len(wave_failures) == 0 and len(clients) > 0,
                "n_clients_checked": len(wave_client_details),
                "clients": wave_client_details,
                "failures": wave_failures,
            }
        )

    if total_checks == 0:
        failures.append("no nonce observations checked")

    passed = len(failures) == 0 and total_checks > 0
    return {
        "check": "nonce_canary",
        "passed": passed,
        "total_waves": len(waves),
        "total_checks": total_checks,
        "passed_checks": passed_checks,
        "missing_own_count": missing_own_count,
        "cross_client_leak_count": cross_client_leak_count,
        "missing_client_count": missing_client_count,
        "per_wave": per_wave,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Check 1: Same-geometry reuse exactness
# ---------------------------------------------------------------------------
def evaluate_reuse_exactness(
    *,
    ref_tokens: Mapping[str, Sequence[int]] | Sequence[Sequence[int]] | Sequence[int] | np.ndarray | None = None,
    cand_tokens: Mapping[str, Sequence[int]] | Sequence[Sequence[int]] | Sequence[int] | np.ndarray | None = None,
    ref_logits: Mapping[str, Any] | Sequence[Any] | np.ndarray | None = None,
    cand_logits: Mapping[str, Any] | Sequence[Any] | np.ndarray | None = None,
    max_abs_dlogit_by_client: Mapping[str, float] | Sequence[float] | None = None,
    ref_kv: Mapping[str, Any] | Sequence[Any] | np.ndarray | None = None,
    cand_kv: Mapping[str, Any] | Sequence[Any] | np.ndarray | None = None,
    max_abs_kv_diff_by_client: Mapping[str, Any] | Sequence[Any] | None = None,
    extra_exact_pairs: Sequence[tuple[str, Any, Any]] | None = None,
    logit_tol: float = DEFAULT_REUSE_LOGIT_TOL,
    kv_tol: float = DEFAULT_REUSE_KV_TOL,
) -> dict[str, Any]:
    """Check 1: verify bit-exact prefix/state reuse at identical batch geometry."""
    if not _is_finite_number(logit_tol) or float(logit_tol) < 0.0:
        raise ValueError(f"logit_tol must be finite and >= 0, got {logit_tol!r}")
    if not _is_finite_number(kv_tol) or float(kv_tol) < 0.0:
        raise ValueError(f"kv_tol must be finite and >= 0, got {kv_tol!r}")
    if (ref_tokens is None) != (cand_tokens is None):
        raise ValueError("ref_tokens and cand_tokens must both be provided or both omitted")
    if (ref_logits is None) != (cand_logits is None):
        raise ValueError("ref_logits and cand_logits must both be provided or both omitted")
    if (ref_kv is None) != (cand_kv is None):
        raise ValueError("ref_kv and cand_kv must both be provided or both omitted")

    ltol = float(logit_tol)
    ktol = float(kv_tol)
    checked_dimensions: list[str] = []
    failures: list[str] = []
    details: dict[str, Any] = {}

    token_diff_count = 0
    max_abs_dlogit: float | None = None
    max_abs_kv_diff: float | None = None

    # 1. Token exactness
    if ref_tokens is not None and cand_tokens is not None:
        checked_dimensions.append("tokens")
        rmap = _normalize_token_mapping(ref_tokens, name="ref_tokens")
        cmap = _normalize_token_mapping(cand_tokens, name="cand_tokens")
        tok_details: dict[str, Any] = {}
        if not rmap and not cmap:
            failures.append("tokens: empty token collections")
        else:
            all_keys = sorted(set(rmap.keys()) | set(cmap.keys()))
            for k in all_keys:
                if k not in rmap or k not in cmap:
                    token_diff_count += max(len(rmap.get(k, ())), len(cmap.get(k, ())), 1)
                    failures.append(f"tokens/{k}: missing in {'ref' if k not in rmap else 'cand'}")
                    tok_details[k] = {"exact": False, "diff_count": None}
                    continue
                ra, ca = rmap[k], cmap[k]
                common = min(len(ra), len(ca))
                diffs = sum(1 for i in range(common) if ra[i] != ca[i]) + abs(len(ra) - len(ca))
                first_diff = next((i for i in range(common) if ra[i] != ca[i]), None)
                if first_diff is None and len(ra) != len(ca):
                    first_diff = common
                token_diff_count += diffs
                tok_details[k] = {
                    "exact": diffs == 0,
                    "diff_count": diffs,
                    "first_diff_t": first_diff,
                    "ref_len": len(ra),
                    "cand_len": len(ca),
                }
                if diffs > 0:
                    failures.append(f"tokens/{k}: {diffs} token diff(s), first_diff_t={first_diff}")
        details["tokens"] = tok_details

    # 2. Logit exactness
    logit_details: dict[str, Any] = {}
    if ref_logits is not None and cand_logits is not None:
        checked_dimensions.append("logits")
        rlmap = _normalize_logit_mapping(ref_logits, name="ref_logits")
        clmap = _normalize_logit_mapping(cand_logits, name="cand_logits")
        if not rlmap and not clmap:
            failures.append("logits: empty logit collections")
        else:
            worst_l = 0.0
            for k in sorted(set(rlmap.keys()) | set(clmap.keys())):
                if k not in rlmap or k not in clmap:
                    failures.append(f"logits/{k}: missing in {'ref' if k not in rlmap else 'cand'}")
                    logit_details[k] = {"exact": False, "max_abs_dlogit": None}
                    continue
                ra, ca = rlmap[k], clmap[k]
                if ra.shape != ca.shape or ra.size == 0:
                    failures.append(f"logits/{k}: shape mismatch or empty ref={list(ra.shape)} cand={list(ca.shape)}")
                    logit_details[k] = {"exact": False, "max_abs_dlogit": None}
                    continue
                if not (np.all(np.isfinite(ra)) and np.all(np.isfinite(ca))):
                    failures.append(f"logits/{k}: non-finite values")
                    logit_details[k] = {"exact": False, "max_abs_dlogit": None}
                    continue
                diff = float(np.max(np.abs(ra - ca)))
                worst_l = max(worst_l, diff)
                ok = diff <= ltol
                logit_details[k] = {"exact": ok, "max_abs_dlogit": round(diff, 8)}
                if not ok:
                    failures.append(f"logits/{k}: max_abs_dlogit={diff:.6g} > tol={ltol:.6g}")
            max_abs_dlogit = worst_l if max_abs_dlogit is None else max(max_abs_dlogit, worst_l)

    if max_abs_dlogit_by_client is not None:
        if "logits" not in checked_dimensions:
            checked_dimensions.append("logits")
        items = (
            list(max_abs_dlogit_by_client.items())
            if isinstance(max_abs_dlogit_by_client, Mapping)
            else [(f"seq_{i}", v) for i, v in enumerate(max_abs_dlogit_by_client)]
        )
        if not items:
            failures.append("logits: empty max_abs_dlogit_by_client")
        else:
            worst_l = 0.0 if max_abs_dlogit is None else max_abs_dlogit
            for k, v in items:
                ks = str(k)
                if not _is_finite_number(v):
                    failures.append(f"logits/{ks}: non-finite max_abs_dlogit={v!r}")
                    logit_details[ks] = {"exact": False, "max_abs_dlogit": None}
                    continue
                fv = float(v)
                worst_l = max(worst_l, fv)
                ok = fv <= ltol
                logit_details[ks] = {"exact": ok, "max_abs_dlogit": round(fv, 8)}
                if not ok:
                    failures.append(f"logits/{ks}: max_abs_dlogit={fv:.6g} > tol={ltol:.6g}")
            max_abs_dlogit = worst_l
    if logit_details:
        details["logits"] = logit_details

    # 3. KV exactness
    kv_details: dict[str, Any] = {}
    if ref_kv is not None and cand_kv is not None:
        checked_dimensions.append("kv")
        if isinstance(ref_kv, Mapping) and isinstance(cand_kv, Mapping):
            if not ref_kv and not cand_kv:
                failures.append("kv: empty KV mappings")
            else:
                worst_kv = 0.0
                for k in sorted(set(ref_kv.keys()) | set(cand_kv.keys())):
                    if k not in ref_kv or k not in cand_kv:
                        failures.append(f"kv/{k}: missing in {'ref' if k not in ref_kv else 'cand'}")
                        kv_details[str(k)] = {"exact": False, "max_abs_kv_diff": None}
                        continue
                    diff, sub_fail = _compare_nested_kv_arrays(ref_kv[k], cand_kv[k], path=f"kv/{k}")
                    failures.extend(sub_fail)
                    ok = not sub_fail and math.isfinite(diff) and diff <= ktol
                    if math.isfinite(diff):
                        worst_kv = max(worst_kv, diff)
                    kv_details[str(k)] = {
                        "exact": ok,
                        "max_abs_kv_diff": round(diff, 8) if math.isfinite(diff) else None,
                    }
                    if not sub_fail and (not math.isfinite(diff) or diff > ktol):
                        failures.append(f"kv/{k}: max_abs_kv_diff={diff:.6g} > tol={ktol:.6g}")
                max_abs_kv_diff = worst_kv if max_abs_kv_diff is None else max(max_abs_kv_diff, worst_kv)
        else:
            diff, sub_fail = _compare_nested_kv_arrays(ref_kv, cand_kv, path="kv")
            failures.extend(sub_fail)
            ok = not sub_fail and math.isfinite(diff) and diff <= ktol
            kv_details["kv"] = {
                "exact": ok,
                "max_abs_kv_diff": round(diff, 8) if math.isfinite(diff) else None,
            }
            if not sub_fail and (not math.isfinite(diff) or diff > ktol):
                failures.append(f"kv: max_abs_kv_diff={diff:.6g} > tol={ktol:.6g}")
            if math.isfinite(diff):
                max_abs_kv_diff = diff if max_abs_kv_diff is None else max(max_abs_kv_diff, diff)

    if max_abs_kv_diff_by_client is not None:
        if "kv" not in checked_dimensions:
            checked_dimensions.append("kv")
        items = (
            list(max_abs_kv_diff_by_client.items())
            if isinstance(max_abs_kv_diff_by_client, Mapping)
            else [(f"seq_{i}", v) for i, v in enumerate(max_abs_kv_diff_by_client)]
        )
        if not items:
            failures.append("kv: empty max_abs_kv_diff_by_client")
        else:
            worst_kv = 0.0 if max_abs_kv_diff is None else max_abs_kv_diff
            for k, v in items:
                ks = str(k)
                diff, is_fin, err = _extract_kv_diff_max_abs(v)
                if not is_fin:
                    failures.append(f"kv/{ks}: {err or 'non-finite kv diff'}")
                    kv_details[ks] = {"exact": False, "max_abs_kv_diff": None}
                    continue
                worst_kv = max(worst_kv, diff)
                ok = diff <= ktol
                kv_details[ks] = {"exact": ok, "max_abs_kv_diff": round(diff, 8)}
                if not ok:
                    failures.append(f"kv/{ks}: max_abs_kv_diff={diff:.6g} > tol={ktol:.6g}")
            max_abs_kv_diff = worst_kv
    if kv_details:
        details["kv"] = kv_details

    # 4. Optional exact telemetry comparisons
    if extra_exact_pairs is not None:
        checked_dimensions.append("extra")
        extra_details: dict[str, bool] = {}
        if not extra_exact_pairs:
            failures.append("extra: empty extra_exact_pairs")
        for label, a_obj, b_obj in extra_exact_pairs:
            eq = bool(a_obj == b_obj)
            extra_details[str(label)] = eq
            if not eq:
                failures.append(f"extra/{label}: mismatch")
        details["extra"] = extra_details

    if not checked_dimensions:
        failures.append("no reuse exactness inputs provided")

    passed = len(failures) == 0 and len(checked_dimensions) > 0
    return {
        "check": "reuse_exactness",
        "passed": passed,
        "checked_dimensions": checked_dimensions,
        "token_diff_count": int(token_diff_count),
        "max_abs_dlogit": round(max_abs_dlogit, 8) if max_abs_dlogit is not None else None,
        "max_abs_kv_diff": round(max_abs_kv_diff, 8) if max_abs_kv_diff is not None else None,
        "logit_tol": ltol,
        "kv_tol": ktol,
        "details": details,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Check 2: Teacher-forced closeness
# ---------------------------------------------------------------------------
def evaluate_teacher_forced_closeness(
    *,
    ref_logits: Mapping[str, Any] | Sequence[Any] | np.ndarray | None = None,
    cand_logits: Mapping[str, Any] | Sequence[Any] | np.ndarray | None = None,
    ref_picked_tokens: Mapping[str, Sequence[int]] | Sequence[Sequence[int]] | Sequence[int] | np.ndarray | None = None,
    cand_picked_tokens: Mapping[str, Sequence[int]] | Sequence[Sequence[int]] | Sequence[int] | np.ndarray | None = None,
    step_summaries: Mapping[str, Mapping[str, Any]] | None = None,
    tau_logit: float = DEFAULT_TAU_LOGIT,
    tau_margin: float = DEFAULT_TAU_MARGIN,
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, Any]:
    """Check 2: teacher-forced logit closeness + near-tie top-k flip check."""
    if not _is_finite_number(tau_logit) or float(tau_logit) < 0.0:
        raise ValueError(f"tau_logit must be finite and >= 0, got {tau_logit!r}")
    if not _is_finite_number(tau_margin) or float(tau_margin) < 0.0:
        raise ValueError(f"tau_margin must be finite and >= 0, got {tau_margin!r}")
    if int(top_k) < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k!r}")
    if (ref_logits is None) != (cand_logits is None):
        raise ValueError("ref_logits and cand_logits must both be provided or both omitted")

    t_logit = float(tau_logit)
    t_margin = float(tau_margin)
    k_lim = int(top_k)

    failures: list[str] = []
    per_key: dict[str, Any] = {}
    flips: list[dict[str, Any]] = []
    worst_dlogit = 0.0
    worst_flip_margin: float | None = None
    n_steps_checked = 0
    n_failing_flips = 0

    if ref_logits is not None and cand_logits is not None:
        rlmap = _normalize_logit_mapping(ref_logits, name="ref_logits")
        clmap = _normalize_logit_mapping(cand_logits, name="cand_logits")
        rp_map = (
            _normalize_token_mapping(ref_picked_tokens, name="ref_picked_tokens")
            if ref_picked_tokens is not None
            else {}
        )
        cp_map = (
            _normalize_token_mapping(cand_picked_tokens, name="cand_picked_tokens")
            if cand_picked_tokens is not None
            else {}
        )
        if not rlmap and not clmap:
            failures.append("empty logit collections for teacher-forced closeness")
        for key in sorted(set(rlmap.keys()) | set(clmap.keys())):
            if key not in rlmap or key not in clmap:
                failures.append(f"{key}: missing in {'ref' if key not in rlmap else 'cand'}")
                per_key[key] = {"passed": False, "n_steps": 0}
                continue
            ra, ca = rlmap[key], clmap[key]
            if ra.shape != ca.shape or ra.shape[0] == 0 or ra.shape[1] == 0:
                failures.append(f"{key}: shape mismatch or empty ref={list(ra.shape)} cand={list(ca.shape)}")
                per_key[key] = {"passed": False, "n_steps": 0}
                continue
            n_t, vocab = ra.shape
            if key in rp_map and len(rp_map[key]) != n_t:
                failures.append(f"{key}: ref_picked_tokens len {len(rp_map[key])} != n_steps {n_t}")
                per_key[key] = {"passed": False, "n_steps": n_t}
                continue
            if key in cp_map and len(cp_map[key]) != n_t:
                failures.append(f"{key}: cand_picked_tokens len {len(cp_map[key])} != n_steps {n_t}")
                per_key[key] = {"passed": False, "n_steps": n_t}
                continue

            step_dlogits: list[float] = []
            key_flips: list[dict[str, Any]] = []
            key_ok = True
            for t in range(n_t):
                n_steps_checked += 1
                r_row = ra[t]
                c_row = ca[t]
                if not (np.all(np.isfinite(r_row)) and np.all(np.isfinite(c_row))):
                    key_ok = False
                    failures.append(f"{key} t={t}: non-finite logits")
                    continue
                dlogit = float(np.max(np.abs(c_row - r_row)))
                step_dlogits.append(dlogit)
                worst_dlogit = max(worst_dlogit, dlogit)
                if dlogit > t_logit:
                    key_ok = False
                    failures.append(f"{key} t={t}: max_abs_dlogit={dlogit:.5f} > tau_logit={t_logit:.5f}")

                r_top1, r_v1, _, r_v2 = top2_from_logits(r_row)
                c_top1, c_v1, _, c_v2 = top2_from_logits(c_row)
                r_pick = int(rp_map[key][t]) if key in rp_map else r_top1
                c_pick = int(cp_map[key][t]) if key in cp_map else c_top1
                if r_pick < 0 or r_pick >= vocab or c_pick < 0 or c_pick >= vocab:
                    key_ok = False
                    failures.append(f"{key} t={t}: token id out of range ref={r_pick} cand={c_pick} vocab={vocab}")
                    continue
                if c_pick != r_pick:
                    ref_margin = float(r_v1 - r_v2) if math.isfinite(r_v2) else float("inf")
                    cand_margin = float(c_v1 - c_v2) if math.isfinite(c_v2) else float("inf")
                    cand_rank_in_ref = token_rank_in_logits(r_row, c_pick)
                    ref_rank_in_cand = token_rank_in_logits(c_row, r_pick)
                    if math.isfinite(ref_margin):
                        worst_flip_margin = (
                            ref_margin if worst_flip_margin is None else max(worst_flip_margin, ref_margin)
                        )
                    flip_ok = bool(
                        math.isfinite(ref_margin)
                        and ref_margin <= t_margin
                        and cand_rank_in_ref < k_lim
                        and ref_rank_in_cand < k_lim
                    )
                    flip_rec = {
                        "key": key,
                        "t": int(t),
                        "ref_pick": r_pick,
                        "cand_pick": c_pick,
                        "ref_margin": round(ref_margin, 6) if math.isfinite(ref_margin) else None,
                        "cand_margin": round(cand_margin, 6) if math.isfinite(cand_margin) else None,
                        "max_abs_dlogit": round(dlogit, 6),
                        "cand_pick_rank_in_ref": int(cand_rank_in_ref),
                        "ref_pick_rank_in_cand": int(ref_rank_in_cand),
                        "passed": flip_ok,
                    }
                    flips.append(flip_rec)
                    key_flips.append(flip_rec)
                    if not flip_ok:
                        key_ok = False
                        n_failing_flips += 1
                        failures.append(
                            f"{key} t={t}: flip ref={r_pick} cand={c_pick} "
                            f"ref_margin={ref_margin:.5f} (tau={t_margin:.5f}) "
                            f"ranks=({cand_rank_in_ref},{ref_rank_in_cand}) (top_k={k_lim})"
                        )

            per_key[key] = {
                "passed": key_ok,
                "n_steps": int(n_t),
                "max_abs_dlogit_max": round(max(step_dlogits), 6) if step_dlogits else None,
                "max_abs_dlogit_median": round(float(np.median(step_dlogits)), 6) if step_dlogits else None,
                "n_flips": len(key_flips),
                "n_failing_flips": sum(1 for f in key_flips if not f["passed"]),
            }

    if step_summaries is not None:
        if not step_summaries:
            failures.append("empty step_summaries for teacher-forced closeness")
        for key, summary in step_summaries.items():
            ks = str(key)
            if not isinstance(summary, Mapping):
                failures.append(f"{ks}: invalid step summary entry")
                per_key[ks] = {"passed": False, "n_steps": 0}
                continue
            n_t = int(summary.get("n_steps", 0) or 0)
            n_steps_checked += max(n_t, 1)
            raw_d = summary.get("max_abs_dlogit_fp32_max", summary.get("max_abs_dlogit_max"))
            key_ok = True
            if not _is_finite_number(raw_d):
                key_ok = False
                failures.append(f"{ks}: missing or non-finite max_abs_dlogit_max={raw_d!r}")
                dmax: float | None = None
            else:
                dmax = float(raw_d)
                worst_dlogit = max(worst_dlogit, dmax)
                if dmax > t_logit:
                    key_ok = False
                    failures.append(f"{ks}: max_abs_dlogit={dmax:.5f} > tau_logit={t_logit:.5f}")

            raw_flips = summary.get("argmax_flip_steps_vs_ref", summary.get("flips", ()))
            key_flips = []
            for f in raw_flips or ():
                if not isinstance(f, Mapping):
                    key_ok = False
                    n_failing_flips += 1
                    failures.append(f"{ks}: invalid flip record")
                    continue
                t_val = f.get("t")
                raw_m = f.get("ref_margin_fp32", f.get("ref_margin"))
                raw_r1 = f.get("my_pick_rank_in_ref", f.get("cand_pick_rank_in_ref"))
                raw_r2 = f.get("ref_pick_rank_in_mine", f.get("ref_pick_rank_in_cand"))
                raw_fd = f.get("max_abs_dlogit_fp32", f.get("max_abs_dlogit"))
                valid_fields = (
                    _is_finite_number(raw_m)
                    and isinstance(raw_r1, (int, np.integer))
                    and not isinstance(raw_r1, bool)
                    and isinstance(raw_r2, (int, np.integer))
                    and not isinstance(raw_r2, bool)
                )
                if not valid_fields:
                    key_ok = False
                    n_failing_flips += 1
                    flip_rec = {
                        "key": ks,
                        "t": int(t_val) if t_val is not None else None,
                        "ref_margin": None,
                        "cand_pick_rank_in_ref": None,
                        "ref_pick_rank_in_cand": None,
                        "passed": False,
                    }
                    flips.append(flip_rec)
                    key_flips.append(flip_rec)
                    failures.append(f"{ks} t={t_val}: incomplete flip record {dict(f)}")
                    continue
                margin_f = float(raw_m)
                r1_i = int(raw_r1)
                r2_i = int(raw_r2)
                worst_flip_margin = margin_f if worst_flip_margin is None else max(worst_flip_margin, margin_f)
                flip_ok = bool(margin_f <= t_margin and r1_i < k_lim and r2_i < k_lim)
                flip_rec = {
                    "key": ks,
                    "t": int(t_val) if t_val is not None else None,
                    "ref_margin": round(margin_f, 6),
                    "max_abs_dlogit": round(float(raw_fd), 6) if _is_finite_number(raw_fd) else None,
                    "cand_pick_rank_in_ref": r1_i,
                    "ref_pick_rank_in_cand": r2_i,
                    "passed": flip_ok,
                }
                flips.append(flip_rec)
                key_flips.append(flip_rec)
                if not flip_ok:
                    key_ok = False
                    n_failing_flips += 1
                    failures.append(
                        f"{ks} t={t_val}: flip ref_margin={margin_f:.5f} (tau={t_margin:.5f}) "
                        f"ranks=({r1_i},{r2_i}) (top_k={k_lim})"
                    )

            per_key[ks] = {
                "passed": key_ok,
                "n_steps": n_t,
                "max_abs_dlogit_max": round(dmax, 6) if dmax is not None else None,
                "n_flips": len(key_flips),
                "n_failing_flips": sum(1 for f in key_flips if not f["passed"]),
            }

    if not per_key:
        failures.append("no sequences evaluated for teacher-forced closeness")

    passed = len(failures) == 0 and len(per_key) > 0 and n_steps_checked > 0
    return {
        "check": "teacher_forced_closeness",
        "passed": passed,
        "tau_logit": t_logit,
        "tau_margin": t_margin,
        "top_k": k_lim,
        "n_sequences": len(per_key),
        "n_steps_checked": int(n_steps_checked),
        "worst_max_abs_dlogit": round(worst_dlogit, 6),
        "n_flips": len(flips),
        "n_failing_flips": int(n_failing_flips),
        "worst_flip_ref_margin": round(worst_flip_margin, 6) if worst_flip_margin is not None else None,
        "per_key": per_key,
        "flips": flips,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Check 3: First free-run divergence top-k (vLLM check_logprobs_close style)
# ---------------------------------------------------------------------------
def evaluate_first_divergence_top_k(
    *,
    ref_tokens: Mapping[str, Sequence[int]] | Sequence[Sequence[int]] | Sequence[int] | np.ndarray | None = None,
    cand_tokens: Mapping[str, Sequence[int]] | Sequence[Sequence[int]] | Sequence[int] | np.ndarray | None = None,
    ref_logits: Mapping[str, Any] | Sequence[Any] | np.ndarray | None = None,
    cand_logits: Mapping[str, Any] | Sequence[Any] | np.ndarray | None = None,
    divergence_records: Mapping[str, Mapping[str, Any]] | None = None,
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, Any]:
    """Check 3: verify first free-run token divergence is mutually within top-k, then stop."""
    if int(top_k) < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k!r}")
    if (ref_tokens is None) != (cand_tokens is None):
        raise ValueError("ref_tokens and cand_tokens must both be provided or both omitted")
    if (ref_logits is None) != (cand_logits is None):
        raise ValueError("ref_logits and cand_logits must both be provided or both omitted")

    k_lim = int(top_k)
    failures: list[str] = []
    per_key: dict[str, Any] = {}
    n_identical = 0
    n_diverged = 0
    n_diverged_within_top_k = 0

    if ref_tokens is not None and cand_tokens is not None:
        rtmap = _normalize_token_mapping(ref_tokens, name="ref_tokens")
        ctmap = _normalize_token_mapping(cand_tokens, name="cand_tokens")
        rlmap = _normalize_logit_mapping(ref_logits, name="ref_logits") if ref_logits is not None else {}
        clmap = _normalize_logit_mapping(cand_logits, name="cand_logits") if cand_logits is not None else {}
        if not rtmap and not ctmap:
            failures.append("empty token collections for first-divergence check")
        for key in sorted(set(rtmap.keys()) | set(ctmap.keys())):
            if key not in rtmap or key not in ctmap:
                failures.append(f"{key}: missing tokens in {'ref' if key not in rtmap else 'cand'}")
                per_key[key] = {"passed": False, "identical": False, "first_diff_t": 0}
                continue
            ra, ca = rtmap[key], ctmap[key]
            common = min(len(ra), len(ca))
            first_diff = next((i for i in range(common) if ra[i] != ca[i]), None)
            if first_diff is None and len(ra) != len(ca):
                first_diff = common

            if first_diff is None:
                n_identical += 1
                per_key[key] = {
                    "passed": True,
                    "identical": True,
                    "first_diff_t": None,
                }
                continue

            n_diverged += 1
            if key not in rlmap or key not in clmap:
                failures.append(f"{key} t={first_diff}: token diverged but logits were not provided")
                per_key[key] = {"passed": False, "identical": False, "first_diff_t": int(first_diff)}
                continue
            r_mat, c_mat = rlmap[key], clmap[key]
            if first_diff >= r_mat.shape[0] or first_diff >= c_mat.shape[0] or r_mat.shape[1] != c_mat.shape[1]:
                failures.append(
                    f"{key} t={first_diff}: logits unavailable/shape mismatch at first divergence "
                    f"(ref={list(r_mat.shape)} cand={list(c_mat.shape)})"
                )
                per_key[key] = {"passed": False, "identical": False, "first_diff_t": int(first_diff)}
                continue

            r_row = r_mat[first_diff]
            c_row = c_mat[first_diff]
            if not (np.all(np.isfinite(r_row)) and np.all(np.isfinite(c_row))):
                failures.append(f"{key} t={first_diff}: non-finite logits at first divergence")
                per_key[key] = {"passed": False, "identical": False, "first_diff_t": int(first_diff)}
                continue

            vocab = r_row.size
            r_tok = int(ra[first_diff]) if first_diff < len(ra) else int(np.argmax(r_row))
            c_tok = int(ca[first_diff]) if first_diff < len(ca) else int(np.argmax(c_row))
            if r_tok < 0 or r_tok >= vocab or c_tok < 0 or c_tok >= vocab:
                failures.append(
                    f"{key} t={first_diff}: token id out of range ref={r_tok} cand={c_tok} vocab={vocab}"
                )
                per_key[key] = {"passed": False, "identical": False, "first_diff_t": int(first_diff)}
                continue

            cand_rank_in_ref = token_rank_in_logits(r_row, c_tok)
            ref_rank_in_cand = token_rank_in_logits(c_row, r_tok)
            _, r_v1, _, r_v2 = top2_from_logits(r_row)
            ref_margin = float(r_v1 - r_v2) if math.isfinite(r_v2) else float("inf")
            dlogit = float(np.max(np.abs(c_row - r_row)))
            ok = bool(cand_rank_in_ref < k_lim and ref_rank_in_cand < k_lim)
            if ok:
                n_diverged_within_top_k += 1
            else:
                failures.append(
                    f"{key} t={first_diff}: first divergence ref={r_tok} cand={c_tok} "
                    f"ranks=({cand_rank_in_ref},{ref_rank_in_cand}) >= top_k={k_lim}"
                )
            per_key[key] = {
                "passed": ok,
                "identical": False,
                "first_diff_t": int(first_diff),
                "ref_token": r_tok,
                "cand_token": c_tok,
                "cand_pick_rank_in_ref": int(cand_rank_in_ref),
                "ref_pick_rank_in_cand": int(ref_rank_in_cand),
                "ref_margin": round(ref_margin, 6) if math.isfinite(ref_margin) else None,
                "max_abs_dlogit": round(dlogit, 6),
            }

    if divergence_records is not None:
        if not divergence_records:
            failures.append("empty divergence_records for first-divergence check")
        for key, rec in divergence_records.items():
            ks = str(key)
            if not isinstance(rec, Mapping):
                failures.append(f"{ks}: invalid divergence record")
                per_key[ks] = {"passed": False, "identical": False}
                continue
            identical = bool(rec.get("identical", False))
            if identical:
                n_identical += 1
                per_key[ks] = {"passed": True, "identical": True, "first_diff_t": None}
                continue
            n_diverged += 1
            t_val = rec.get("first_diff_t")
            raw_r1 = rec.get("my_pick_rank_in_ref", rec.get("cand_pick_rank_in_ref"))
            raw_r2 = rec.get("ref_pick_rank_in_mine", rec.get("ref_pick_rank_in_cand"))
            valid_ranks = (
                isinstance(raw_r1, (int, np.integer))
                and not isinstance(raw_r1, bool)
                and isinstance(raw_r2, (int, np.integer))
                and not isinstance(raw_r2, bool)
            )
            if not valid_ranks:
                failures.append(f"{ks} t={t_val}: missing ranks in divergence record")
                per_key[ks] = {
                    "passed": False,
                    "identical": False,
                    "first_diff_t": int(t_val) if t_val is not None else None,
                    "cand_pick_rank_in_ref": None,
                    "ref_pick_rank_in_cand": None,
                }
                continue
            r1_i = int(raw_r1)
            r2_i = int(raw_r2)
            ok = bool(r1_i < k_lim and r2_i < k_lim)
            if ok:
                n_diverged_within_top_k += 1
            else:
                failures.append(
                    f"{ks} t={t_val}: first divergence ranks=({r1_i},{r2_i}) >= top_k={k_lim}"
                )
            per_key[ks] = {
                "passed": ok,
                "identical": False,
                "first_diff_t": int(t_val) if t_val is not None else None,
                "cand_pick_rank_in_ref": r1_i,
                "ref_pick_rank_in_cand": r2_i,
                "ref_margin": _to_json_scalar(rec.get("ref_margin_fp32_at_t", rec.get("ref_margin"))),
                "max_abs_dlogit": _to_json_scalar(rec.get("max_abs_dlogit_fp32_at_t", rec.get("max_abs_dlogit"))),
            }

    if not per_key:
        failures.append("no sequences evaluated for first-divergence check")

    passed = len(failures) == 0 and len(per_key) > 0
    return {
        "check": "first_divergence_top_k",
        "passed": passed,
        "top_k": k_lim,
        "n_sequences": len(per_key),
        "n_identical": int(n_identical),
        "n_diverged": int(n_diverged),
        "n_diverged_within_top_k": int(n_diverged_within_top_k),
        "per_key": per_key,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Diagnostic-only exact-string parity across ALL A x B run pairs
# ---------------------------------------------------------------------------
def _normalize_run_text_records(
    runs: Sequence[Mapping[str, Any]],
    *,
    prefix: str,
) -> list[tuple[str, dict[str, str]]]:
    out: list[tuple[str, dict[str, str]]] = []
    for idx, r in enumerate(runs):
        if not isinstance(r, Mapping):
            raise ValueError(f"{prefix}[{idx}] must be a mapping")
        if "clients" in r and isinstance(r["clients"], Mapping):
            run_id = str(r.get("run_id", f"{prefix}_{idx}"))
            clients = r["clients"]
        else:
            run_id = f"{prefix}_{idx}"
            clients = r
        texts: dict[str, str] = {}
        for cid, val in clients.items():
            txt, _ = _extract_client_text_and_status(val)
            texts[str(cid)] = txt
        out.append((run_id, texts))
    return out


def _compare_text_pair(
    id_a: str,
    texts_a: Mapping[str, str],
    id_b: str,
    texts_b: Mapping[str, str],
    client_ids: Sequence[str],
) -> dict[str, Any]:
    per_client: dict[str, Any] = {}
    matched = 0
    for cid in client_ids:
        ta = str(texts_a.get(cid, ""))
        tb = str(texts_b.get(cid, ""))
        eq = (ta == tb) and (ta.strip() != "")
        if eq:
            matched += 1
        per_client[cid] = {
            "exact_match": eq,
            "sha_a": hashlib.sha256(ta.encode("utf-8")).hexdigest()[:16],
            "sha_b": hashlib.sha256(tb.encode("utf-8")).hexdigest()[:16],
        }
    total = len(client_ids)
    return {
        "pair_id": f"{id_a}_vs_{id_b}",
        "run_a": id_a,
        "run_b": id_b,
        "matched_clients": int(matched),
        "total_clients": int(total),
        "match_rate": round(float(matched) / float(max(total, 1)), 6),
        "all_matched": bool(total > 0 and matched == total),
        "per_client": per_client,
    }


def compute_diagnostic_exact_string_parity(
    arm_a_runs: Sequence[Mapping[str, Any]],
    arm_b_runs: Sequence[Mapping[str, Any]],
    *,
    client_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute non-gating exact-string parity across ALL A x B, A x A, and B x B run pairs."""
    a_norm = _normalize_run_text_records(arm_a_runs, prefix="A")
    b_norm = _normalize_run_text_records(arm_b_runs, prefix="B")

    if client_ids is not None:
        cids = [str(c) for c in client_ids]
    else:
        cid_set: set[str] = set()
        for _, m in a_norm + b_norm:
            cid_set.update(m.keys())
        cids = sorted(cid_set)

    a_vs_b_pairs = [
        _compare_text_pair(aid, amap, bid, bmap, cids)
        for aid, amap in a_norm
        for bid, bmap in b_norm
    ]
    a_vs_a_pairs = [
        _compare_text_pair(a_norm[i][0], a_norm[i][1], a_norm[j][0], a_norm[j][1], cids)
        for i in range(len(a_norm))
        for j in range(i + 1, len(a_norm))
    ]
    b_vs_b_pairs = [
        _compare_text_pair(b_norm[i][0], b_norm[i][1], b_norm[j][0], b_norm[j][1], cids)
        for i in range(len(b_norm))
        for j in range(i + 1, len(b_norm))
    ]

    counts = [int(p["matched_clients"]) for p in a_vs_b_pairs]
    return {
        "gating": False,
        "total_clients": len(cids),
        "n_arm_a_runs": len(a_norm),
        "n_arm_b_runs": len(b_norm),
        "total_a_vs_b_pairs": len(a_vs_b_pairs),
        "min_matched_clients": min(counts) if counts else 0,
        "max_matched_clients": max(counts) if counts else 0,
        "all_a_vs_b_exact": bool(a_vs_b_pairs and all(p["all_matched"] for p in a_vs_b_pairs)),
        "all_a_vs_a_exact": bool(all(p["all_matched"] for p in a_vs_a_pairs)) if a_vs_a_pairs else None,
        "all_b_vs_b_exact": bool(all(p["all_matched"] for p in b_vs_b_pairs)) if b_vs_b_pairs else None,
        "a_vs_b_pairs": a_vs_b_pairs,
        "a_vs_a_reproducibility": a_vs_a_pairs,
        "b_vs_b_reproducibility": b_vs_b_pairs,
    }


# ---------------------------------------------------------------------------
# Combined Gate v2 + direct logit-array & probe-receipt entry points
# ---------------------------------------------------------------------------
def evaluate_parity_gate_v2(
    *,
    reuse_exactness: Mapping[str, Any] | None = None,
    teacher_forced: Mapping[str, Any] | None = None,
    first_divergence: Mapping[str, Any] | None = None,
    nonce_canary: Mapping[str, Any] | None = None,
    exact_string_parity: Mapping[str, Any] | None = None,
    arm_a_runs: Sequence[Mapping[str, Any]] | None = None,
    arm_b_runs: Sequence[Mapping[str, Any]] | None = None,
    client_ids: Sequence[str] | None = None,
    require_reuse_exactness: bool = True,
    require_teacher_forced: bool = True,
    require_first_divergence: bool = True,
    require_nonce_canary: bool = False,
) -> dict[str, Any]:
    """Combine Gate v2 sub-checks into a single JSON-serializable verdict.

    Every provided check gates ``passed``. Every required check that is missing
    fails the gate. ``exact_string_parity`` is strictly diagnostic (never gating).
    """
    if exact_string_parity is None and arm_a_runs is not None and arm_b_runs is not None:
        exact_string_parity = compute_diagnostic_exact_string_parity(
            arm_a_runs, arm_b_runs, client_ids=client_ids
        )
    elif exact_string_parity is not None:
        exact_string_parity = dict(exact_string_parity)
        exact_string_parity["gating"] = False

    failures: list[str] = []
    gates: dict[str, bool | None] = {}
    active_count = 0

    spec_list = (
        ("reuse_exactness", "reuse_bit_exact_same_geometry", reuse_exactness, require_reuse_exactness),
        ("teacher_forced", "forced_logits_close", teacher_forced, require_teacher_forced),
        ("first_divergence", "check_logprobs_close_top2", first_divergence, require_first_divergence),
        ("nonce_canary", "nonce_canary_all_runs", nonce_canary, require_nonce_canary),
    )

    for check_name, gate_key, result, required in spec_list:
        if result is None:
            if required:
                gates[gate_key] = False
                failures.append(f"{check_name}: missing required check")
                active_count += 1
            else:
                gates[gate_key] = None
            continue
        active_count += 1
        ok = bool(result.get("passed", False))
        gates[gate_key] = ok
        if not ok:
            sub_fails = result.get("failures") or []
            if sub_fails:
                for msg in sub_fails:
                    failures.append(f"{check_name}: {msg}")
            else:
                failures.append(f"{check_name}: failed")

    if active_count == 0:
        failures.append("no active Gate v2 checks provided")

    passed = len(failures) == 0 and active_count > 0
    return {
        "gate_version": "v2",
        "passed": passed,
        "verdict": "PASS" if passed else "FAIL",
        "gates": gates,
        "checks": {
            "reuse_exactness": dict(reuse_exactness) if reuse_exactness is not None else None,
            "teacher_forced": dict(teacher_forced) if teacher_forced is not None else None,
            "first_divergence": dict(first_divergence) if first_divergence is not None else None,
            "nonce_canary": dict(nonce_canary) if nonce_canary is not None else None,
        },
        "failures": failures,
        "exact_string_parity": dict(exact_string_parity) if exact_string_parity is not None else None,
    }


def evaluate_gate_v2_from_logit_arrays(
    ref_logits: Mapping[str, Any] | Sequence[Any] | np.ndarray,
    cand_logits: Mapping[str, Any] | Sequence[Any] | np.ndarray,
    ref_tokens: Mapping[str, Sequence[int]] | Sequence[Sequence[int]] | Sequence[int] | np.ndarray,
    cand_tokens: Mapping[str, Sequence[int]] | Sequence[Sequence[int]] | Sequence[int] | np.ndarray,
    *,
    free_ref_logits: Mapping[str, Any] | Sequence[Any] | np.ndarray | None = None,
    free_cand_logits: Mapping[str, Any] | Sequence[Any] | np.ndarray | None = None,
    forced_ref_tokens: Mapping[str, Sequence[int]] | Sequence[Sequence[int]] | Sequence[int] | np.ndarray | None = None,
    forced_cand_tokens: Mapping[str, Sequence[int]] | Sequence[Sequence[int]] | Sequence[int] | np.ndarray | None = None,
    reuse_ref_tokens: Mapping[str, Sequence[int]] | Sequence[Sequence[int]] | Sequence[int] | np.ndarray | None = None,
    reuse_cand_tokens: Mapping[str, Sequence[int]] | Sequence[Sequence[int]] | Sequence[int] | np.ndarray | None = None,
    reuse_ref_logits: Mapping[str, Any] | Sequence[Any] | np.ndarray | None = None,
    reuse_cand_logits: Mapping[str, Any] | Sequence[Any] | np.ndarray | None = None,
    reuse_ref_kv: Mapping[str, Any] | Sequence[Any] | np.ndarray | None = None,
    reuse_cand_kv: Mapping[str, Any] | Sequence[Any] | np.ndarray | None = None,
    nonce_observations: Sequence[Mapping[str, Any]] | Mapping[str, Any] | None = None,
    client_nonces: Mapping[str, str] | None = None,
    arm_a_runs: Sequence[Mapping[str, Any]] | None = None,
    arm_b_runs: Sequence[Mapping[str, Any]] | None = None,
    tau_logit: float = DEFAULT_TAU_LOGIT,
    tau_margin: float = DEFAULT_TAU_MARGIN,
    top_k: int = DEFAULT_TOP_K,
    logit_tol: float = DEFAULT_REUSE_LOGIT_TOL,
    kv_tol: float = DEFAULT_REUSE_KV_TOL,
    require_reuse_exactness: bool | None = None,
    require_nonce_canary: bool | None = None,
) -> dict[str, Any]:
    """Direct FP32 logit-array entry point for any engine (Gemma-4, Qwen3, Qwen4, GPT-OSS).

    - ``ref_logits`` / ``cand_logits``: Teacher-forced FP32 logits ``(T, V)`` (or
      ``{seq_id: (T, V)}``), evaluated by Check 2 (`evaluate_teacher_forced_closeness`).
    - ``ref_tokens`` / ``cand_tokens``: Free-run greedy token IDs, evaluated by
      Check 3 (`evaluate_first_divergence_top_k`). If ``free_ref_logits`` /
      ``free_cand_logits`` are omitted, ``ref_logits`` / ``cand_logits`` are reused
      for Check 3 because token prefixes match through the first divergence step.
    - Optional ``reuse_*`` inputs enable Check 1 (`evaluate_reuse_exactness`);
      optional ``nonce_observations`` + ``client_nonces`` enable the nonce canary.
    """
    teacher_forced = evaluate_teacher_forced_closeness(
        ref_logits=ref_logits,
        cand_logits=cand_logits,
        ref_picked_tokens=forced_ref_tokens,
        cand_picked_tokens=forced_cand_tokens,
        tau_logit=tau_logit,
        tau_margin=tau_margin,
        top_k=top_k,
    )

    first_divergence = evaluate_first_divergence_top_k(
        ref_tokens=ref_tokens,
        cand_tokens=cand_tokens,
        ref_logits=(free_ref_logits if free_ref_logits is not None else ref_logits),
        cand_logits=(free_cand_logits if free_cand_logits is not None else cand_logits),
        top_k=top_k,
    )

    has_reuse = any(
        x is not None
        for x in (
            reuse_ref_tokens,
            reuse_cand_tokens,
            reuse_ref_logits,
            reuse_cand_logits,
            reuse_ref_kv,
            reuse_cand_kv,
        )
    )
    reuse_res: dict[str, Any] | None = None
    if has_reuse:
        reuse_res = evaluate_reuse_exactness(
            ref_tokens=reuse_ref_tokens,
            cand_tokens=reuse_cand_tokens,
            ref_logits=reuse_ref_logits,
            cand_logits=reuse_cand_logits,
            ref_kv=reuse_ref_kv,
            cand_kv=reuse_cand_kv,
            logit_tol=logit_tol,
            kv_tol=kv_tol,
        )
    eff_require_reuse = has_reuse if require_reuse_exactness is None else bool(require_reuse_exactness)

    has_nonce = nonce_observations is not None or client_nonces is not None
    nonce_res: dict[str, Any] | None = None
    if has_nonce:
        if nonce_observations is None or client_nonces is None:
            raise ValueError("nonce_observations and client_nonces must both be provided")
        nonce_res = evaluate_nonce_canary(nonce_observations, client_nonces)
    eff_require_nonce = has_nonce if require_nonce_canary is None else bool(require_nonce_canary)

    # Diagnostic token-sequence exact parity when explicit text runs are not supplied.
    diag_parity: dict[str, Any] | None = None
    if arm_a_runs is None and arm_b_runs is None:
        rtmap = _normalize_token_mapping(ref_tokens, name="ref_tokens")
        ctmap = _normalize_token_mapping(cand_tokens, name="cand_tokens")
        cids = sorted(set(rtmap.keys()) | set(ctmap.keys()))
        a_run = {k: " ".join(str(t) for t in rtmap.get(k, ())) for k in cids}
        b_run = {k: " ".join(str(t) for t in ctmap.get(k, ())) for k in cids}
        diag_parity = compute_diagnostic_exact_string_parity([a_run], [b_run], client_ids=cids)

    return evaluate_parity_gate_v2(
        reuse_exactness=reuse_res,
        teacher_forced=teacher_forced,
        first_divergence=first_divergence,
        nonce_canary=nonce_res,
        exact_string_parity=diag_parity,
        arm_a_runs=arm_a_runs,
        arm_b_runs=arm_b_runs,
        require_reuse_exactness=eff_require_reuse,
        require_teacher_forced=True,
        require_first_divergence=True,
        require_nonce_canary=eff_require_nonce,
    )


def evaluate_parity_probe_receipt(
    receipt: Mapping[str, Any],
    *,
    mode: str = "base",
    tau_logit: float = DEFAULT_TAU_LOGIT,
    tau_margin: float = DEFAULT_TAU_MARGIN,
    top_k: int = DEFAULT_TOP_K,
    logit_tol: float = DEFAULT_REUSE_LOGIT_TOL,
    kv_tol: float = DEFAULT_REUSE_KV_TOL,
    nonce_canary: Mapping[str, Any] | None = None,
    require_nonce_canary: bool = False,
) -> dict[str, Any]:
    """Evaluate Gate v2 directly on a ``probe_parity_margins.py`` JSON receipt."""
    modes = receipt.get("modes")
    if not isinstance(modes, Mapping) or mode not in modes:
        raise ValueError(f"Mode {mode!r} not found in probe receipt")
    mode_entry = modes[mode]
    configs = mode_entry.get("configs")
    if not isinstance(configs, Mapping):
        raise ValueError(f"Mode {mode!r} has no 'configs' mapping")

    # Check 1: same-geometry reuse exactness (R_solo vs F_solo + B_r1/R_solo client_3 vs A_like)
    reuse_ref_tokens: dict[str, Sequence[int]] | None = None
    reuse_cand_tokens: dict[str, Sequence[int]] | None = None
    reuse_dlogits: dict[str, float] = {}
    reuse_kv_diffs: dict[str, Any] = {}
    extra_pairs: list[tuple[str, Any, Any]] = []

    fs = configs.get("F_solo")
    rs = configs.get("R_solo")
    if isinstance(fs, Mapping) and isinstance(rs, Mapping):
        fs_free = fs.get("free") or {}
        rs_free = rs.get("free") or {}
        fs_forced = fs.get("forced") or {}
        rs_forced = rs.get("forced") or {}
        reuse_ref_tokens = {}
        reuse_cand_tokens = {}
        for phase_name, f_ph, r_ph in (("free", fs_free, rs_free), ("forced", fs_forced, rs_forced)):
            f_toks = f_ph.get("tokens_turn2")
            r_toks = r_ph.get("tokens_turn2")
            if isinstance(f_toks, Mapping) and isinstance(r_toks, Mapping):
                for cid, seq in f_toks.items():
                    reuse_ref_tokens[f"solo_{phase_name}/{cid}"] = seq
                for cid, seq in r_toks.items():
                    reuse_cand_tokens[f"solo_{phase_name}/{cid}"] = seq
            if "steps" in f_ph and "steps" in r_ph:
                extra_pairs.append((f"R_solo_vs_F_solo.{phase_name}.steps", f_ph["steps"], r_ph["steps"]))

        # Direct R_solo vs F_solo KV diff if present (covers all clients).
        rs_vs_fs_kv = rs_forced.get("kv_diff_vs_F_solo") or rs_free.get("kv_diff_vs_F_solo")
        if isinstance(rs_vs_fs_kv, Mapping):
            for cid, rows in rs_vs_fs_kv.items():
                reuse_kv_diffs[f"R_solo_vs_F_solo/{cid}"] = rows
        # Fallback: client_3 is solo in both A_like and R_solo.
        rs_vs_a_kv = rs_forced.get("kv_diff_vs_A_like")
        if isinstance(rs_vs_a_kv, Mapping) and "client_3" in rs_vs_a_kv:
            reuse_kv_diffs["R_solo_vs_A_like/client_3"] = rs_vs_a_kv["client_3"]

    b1 = configs.get("B_r1")
    if isinstance(b1, Mapping):
        b1_forced = b1.get("forced") or {}
        b1_steps = b1_forced.get("steps") or {}
        if isinstance(b1_steps, Mapping) and isinstance(b1_steps.get("client_3"), Mapping):
            c3_dlogit = b1_steps["client_3"].get("max_abs_dlogit_fp32_max")
            if c3_dlogit is not None:
                reuse_dlogits["B_r1_vs_A_like/client_3"] = c3_dlogit
        b1_kv = b1_forced.get("kv_diff_vs_A_like")
        if isinstance(b1_kv, Mapping) and "client_3" in b1_kv:
            reuse_kv_diffs["B_r1_vs_A_like/client_3"] = b1_kv["client_3"]

    reuse_res = evaluate_reuse_exactness(
        ref_tokens=reuse_ref_tokens,
        cand_tokens=reuse_cand_tokens,
        max_abs_dlogit_by_client=(reuse_dlogits if reuse_dlogits else None),
        max_abs_kv_diff_by_client=(reuse_kv_diffs if reuse_kv_diffs else None),
        extra_exact_pairs=(extra_pairs if extra_pairs else None),
        logit_tol=logit_tol,
        kv_tol=kv_tol,
    )

    # Check 2: teacher-forced closeness across all configs with forced runs
    forced_summaries: dict[str, Mapping[str, Any]] = {}
    for cfg_name, cfg in configs.items():
        if not isinstance(cfg, Mapping) or "forced" not in cfg:
            continue
        steps = (cfg.get("forced") or {}).get("steps") or {}
        if isinstance(steps, Mapping):
            for tag, s in steps.items():
                forced_summaries[f"{cfg_name}/{tag}"] = s

    teacher_forced = evaluate_teacher_forced_closeness(
        step_summaries=forced_summaries,
        tau_logit=tau_logit,
        tau_margin=tau_margin,
        top_k=top_k,
    )

    # Check 3: first free-run divergence across all non-reference configs
    div_records: dict[str, Mapping[str, Any]] = {}
    for cfg_name, cfg in configs.items():
        if cfg_name == "A_like" or not isinstance(cfg, Mapping):
            continue
        free_div = (cfg.get("free") or {}).get("free_divergence_vs_A_like") or {}
        if isinstance(free_div, Mapping):
            for tag, rec in free_div.items():
                div_records[f"{cfg_name}/{tag}"] = rec

    first_div = evaluate_first_divergence_top_k(
        divergence_records=div_records,
        top_k=top_k,
    )

    # Optional nonce canary from argument or receipt
    eff_nonce = nonce_canary if nonce_canary is not None else mode_entry.get("nonce_canary")

    # Diagnostic exact-string parity vs A_like
    diag_parity: dict[str, Any] | None = None
    a_cfg = configs.get("A_like")
    if isinstance(a_cfg, Mapping):
        a_texts = (a_cfg.get("free") or {}).get("texts_turn2")
        if isinstance(a_texts, Mapping):
            b_runs: list[dict[str, Any]] = []
            for cfg_name, cfg in configs.items():
                if cfg_name == "A_like" or not isinstance(cfg, Mapping):
                    continue
                t2 = (cfg.get("free") or {}).get("texts_turn2")
                if isinstance(t2, Mapping):
                    b_runs.append({"run_id": str(cfg_name), "clients": dict(t2)})
            if b_runs:
                diag_parity = compute_diagnostic_exact_string_parity(
                    [{"run_id": "A_like", "clients": dict(a_texts)}],
                    b_runs,
                )

    return evaluate_parity_gate_v2(
        reuse_exactness=reuse_res,
        teacher_forced=teacher_forced,
        first_divergence=first_div,
        nonce_canary=eff_nonce,
        exact_string_parity=diag_parity,
        require_reuse_exactness=True,
        require_teacher_forced=True,
        require_first_divergence=True,
        require_nonce_canary=require_nonce_canary or (eff_nonce is not None),
    )


__all__ = [
    "DEFAULT_REUSE_KV_TOL",
    "DEFAULT_REUSE_LOGIT_TOL",
    "DEFAULT_TAU_LOGIT",
    "DEFAULT_TAU_MARGIN",
    "DEFAULT_TOP_K",
    "build_nonce_prompt",
    "compute_diagnostic_exact_string_parity",
    "evaluate_first_divergence_top_k",
    "evaluate_gate_v2_from_logit_arrays",
    "evaluate_nonce_canary",
    "evaluate_parity_gate_v2",
    "evaluate_parity_probe_receipt",
    "evaluate_reuse_exactness",
    "evaluate_teacher_forced_closeness",
    "make_client_nonces",
    "token_rank_in_logits",
    "top2_from_logits",
]

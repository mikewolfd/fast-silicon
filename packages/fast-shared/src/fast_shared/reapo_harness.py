"""Lightweight pure-CPU ReAPO prompt-optimization evaluation harness.

Exposes the 5 ReAPO tool primitives (arXiv:2611.36061 Section 3.2) with zero
DSPy, GEPA, or MLX dependencies:
  1. Inspect prompt signatures, editable fields, and immutable version history.
  2. Apply and rollback candidate prompt snapshots strictly on the dev split.
  3. Run deterministic dev vs held-out test evaluations with strict split
     isolation (Appendix H).
  4. Extract per-datapoint failure breakdowns and execution traces for the
     Nw=15 worst-scoring dev cases (configurable, guarding Nw <= 5 overfitting
     per Section 4 ablations).
  5. Track rollout budgets (dev vs test and eval rounds) and compute multi-run
     paired bootstrap 95% confidence intervals across >= 3 independent seeds.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time
from types import MappingProxyType
from typing import Any, Literal
import warnings

import numpy as np

from .outcome_eval.hub_loader import sha256_sort_key
from .outcome_eval.metrics import (
    DEFAULT_AGRAPA_ALPHA,
    DEFAULT_AGRAPA_BET_CAP,
    DEFAULT_AGRAPA_PRIOR_VARIANCE,
    DEFAULT_LOSSLESS_TOLERANCE,
    MIN_SEQUENTIAL_POOL_SIZE,
    PairedBettingEProcess,
    PairedBettingGateResult,
    SequentialVerdict,
    compute_effective_item_scores,
    compute_paired_se,
    compute_unpaired_se,
)

SplitName = Literal["dev", "test"]
BootstrapMode = Literal["hierarchical", "item_paired"]

DEFAULT_NW = 15
MIN_RECOMMENDED_NW = 6
DEFAULT_MIN_RUNS = 3
DEFAULT_BOOTSTRAP_REPS = 2000
DEFAULT_BOOTSTRAP_SEED = 20261202
STATE_SCHEMA_VERSION = 1


class SplitIsolationError(RuntimeError):
    """Raised when an operation violates dev/test split isolation."""


class RolloutBudgetExceededError(RuntimeError):
    """Raised when an evaluation would exceed rollout or eval-round limits."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _canonical_sha256(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_split_name(split: str) -> SplitName:
    norm = str(split).strip().lower()
    if norm not in ("dev", "test"):
        raise ValueError(f"Unsupported split={split!r}; expected 'dev' or 'test'")
    return norm  # type: ignore[return-value]


@dataclass(frozen=True)
class PromptField:
    """One named prompt field in a PromptSignature."""

    name: str
    description: str
    editable: bool = True
    max_chars: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("PromptField.name must be a non-empty string")
        if not isinstance(self.description, str):
            raise ValueError("PromptField.description must be a string")
        if self.max_chars is not None and int(self.max_chars) <= 0:
            raise ValueError(f"PromptField.max_chars must be positive, got {self.max_chars!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "editable": bool(self.editable),
            "max_chars": int(self.max_chars) if self.max_chars is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PromptField:
        return cls(
            name=str(data["name"]),
            description=str(data.get("description", "")),
            editable=bool(data.get("editable", True)),
            max_chars=int(data["max_chars"]) if data.get("max_chars") is not None else None,
        )


@dataclass(frozen=True)
class PromptSignature:
    """Schema of prompt fields exposed to a ReAPO optimization loop."""

    signature_id: str
    description: str
    fields: tuple[PromptField, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.signature_id, str) or not self.signature_id.strip():
            raise ValueError("PromptSignature.signature_id must be a non-empty string")
        if not self.fields:
            raise ValueError("PromptSignature.fields must contain at least one PromptField")
        names = [f.name for f in self.fields]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate PromptField names in signature {self.signature_id!r}")

    def field_map(self) -> dict[str, PromptField]:
        return {f.name: f for f in self.fields}

    def editable_field_names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.fields if f.editable)

    def immutable_field_names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.fields if not f.editable)

    def validate_full_values(self, values: Mapping[str, str]) -> dict[str, str]:
        fmap = self.field_map()
        missing = [name for name in fmap if name not in values]
        extra = [name for name in values if name not in fmap]
        if missing or extra:
            raise ValueError(f"Prompt values mismatch signature {self.signature_id!r}: missing={missing}, extra={extra}")
        out: dict[str, str] = {}
        for name, spec in fmap.items():
            val = values[name]
            if not isinstance(val, str):
                raise ValueError(f"Prompt field {name!r} must be a string, got {type(val).__name__}")
            if spec.max_chars is not None and len(val) > spec.max_chars:
                raise ValueError(
                    f"Prompt field {name!r} length {len(val)} exceeds max_chars={spec.max_chars}"
                )
            out[name] = val
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "signature_id": self.signature_id,
            "description": self.description,
            "fields": [f.to_dict() for f in self.fields],
            "editable_fields": list(self.editable_field_names()),
            "immutable_fields": list(self.immutable_field_names()),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PromptSignature:
        return cls(
            signature_id=str(data["signature_id"]),
            description=str(data.get("description", "")),
            fields=tuple(PromptField.from_dict(f) for f in data["fields"]),
        )


@dataclass(frozen=True)
class PromptSnapshot:
    """Immutable versioned snapshot of prompt field values."""

    version: int
    snapshot_id: str
    signature_id: str
    values: Mapping[str, str]
    parent_version: int | None
    rationale: str
    created_at_utc: str
    is_rollback: bool = False
    rollback_target_version: int | None = None

    def __post_init__(self) -> None:
        frozen_values = MappingProxyType({str(k): str(v) for k, v in self.values.items()})
        object.__setattr__(self, "values", frozen_values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": int(self.version),
            "snapshot_id": self.snapshot_id,
            "signature_id": self.signature_id,
            "values": {k: self.values[k] for k in sorted(self.values)},
            "parent_version": int(self.parent_version) if self.parent_version is not None else None,
            "rationale": self.rationale,
            "created_at_utc": self.created_at_utc,
            "is_rollback": bool(self.is_rollback),
            "rollback_target_version": (
                int(self.rollback_target_version) if self.rollback_target_version is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PromptSnapshot:
        return cls(
            version=int(data["version"]),
            snapshot_id=str(data["snapshot_id"]),
            signature_id=str(data["signature_id"]),
            values=dict(data["values"]),
            parent_version=int(data["parent_version"]) if data.get("parent_version") is not None else None,
            rationale=str(data.get("rationale", "")),
            created_at_utc=str(data.get("created_at_utc", "")),
            is_rollback=bool(data.get("is_rollback", False)),
            rollback_target_version=(
                int(data["rollback_target_version"]) if data.get("rollback_target_version") is not None else None
            ),
        )


def _build_snapshot(
    *,
    signature_id: str,
    version: int,
    values: Mapping[str, str],
    parent_version: int | None,
    rationale: str,
    created_at_utc: str | None = None,
    is_rollback: bool = False,
    rollback_target_version: int | None = None,
) -> PromptSnapshot:
    ordered_values = {k: str(values[k]) for k in sorted(values)}
    digest = _canonical_sha256(
        {
            "signature_id": signature_id,
            "version": int(version),
            "parent_version": parent_version,
            "values": ordered_values,
            "is_rollback": bool(is_rollback),
            "rollback_target_version": rollback_target_version,
        }
    )[:16]
    return PromptSnapshot(
        version=int(version),
        snapshot_id=digest,
        signature_id=signature_id,
        values=ordered_values,
        parent_version=parent_version,
        rationale=str(rationale),
        created_at_utc=created_at_utc or _utc_now_iso(),
        is_rollback=bool(is_rollback),
        rollback_target_version=rollback_target_version,
    )


@dataclass(frozen=True)
class EvalItem:
    """One evaluation datapoint bound to either 'dev' or 'test'."""

    item_id: str
    split: SplitName
    payload: dict[str, Any]
    reference: Any = None
    stratum: str | None = None
    source_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.item_id, str) or not self.item_id.strip():
            raise ValueError("EvalItem.item_id must be a non-empty string")
        _validate_split_name(self.split)
        if not isinstance(self.payload, Mapping):
            raise ValueError("EvalItem.payload must be a mapping")
        object.__setattr__(self, "payload", dict(self.payload))

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "split": self.split,
            "payload": dict(self.payload),
            "reference": self.reference,
            "stratum": self.stratum,
            "source_id": self.source_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvalItem:
        return cls(
            item_id=str(data["item_id"]),
            split=_validate_split_name(str(data["split"])),
            payload=dict(data.get("payload") or {}),
            reference=data.get("reference"),
            stratum=str(data["stratum"]) if data.get("stratum") is not None else None,
            source_id=str(data["source_id"]) if data.get("source_id") is not None else None,
        )


class SplitDataset:
    """Strictly disjoint dev/test dataset with item-ID and group-ID leak guards."""

    def __init__(
        self,
        dev_items: Sequence[EvalItem],
        test_items: Sequence[EvalItem],
        *,
        allow_empty_test: bool = False,
    ) -> None:
        dev = tuple(dev_items)
        test = tuple(test_items)
        if not dev:
            raise ValueError("SplitDataset requires at least 1 dev item")
        if not test and not allow_empty_test:
            raise ValueError("SplitDataset requires at least 1 test item (set allow_empty_test=True to override)")

        dev_ids: list[str] = []
        dev_id_set: set[str] = set()
        dev_sources: set[str] = set()
        for item in dev:
            if item.split != "dev":
                raise SplitIsolationError(f"Non-dev item {item.item_id!r} (split={item.split!r}) placed in dev split")
            if item.item_id in dev_id_set:
                raise ValueError(f"Duplicate item_id={item.item_id!r} in dev split")
            dev_id_set.add(item.item_id)
            dev_ids.append(item.item_id)
            if item.source_id:
                dev_sources.add(item.source_id)

        test_ids: list[str] = []
        test_id_set: set[str] = set()
        test_sources: set[str] = set()
        for item in test:
            if item.split != "test":
                raise SplitIsolationError(
                    f"Non-test item {item.item_id!r} (split={item.split!r}) placed in test split"
                )
            if item.item_id in test_id_set:
                raise ValueError(f"Duplicate item_id={item.item_id!r} in test split")
            test_id_set.add(item.item_id)
            test_ids.append(item.item_id)
            if item.source_id:
                test_sources.add(item.source_id)

        overlap_ids = sorted(dev_id_set & test_id_set)
        if overlap_ids:
            raise SplitIsolationError(
                f"Dev/test item_id overlap detected ({len(overlap_ids)} shared IDs, sample={overlap_ids[:5]})"
            )
        overlap_sources = sorted(dev_sources & test_sources)
        if overlap_sources:
            raise SplitIsolationError(
                f"Dev/test source_id group leakage detected ({len(overlap_sources)} shared groups, "
                f"sample={overlap_sources[:5]})"
            )

        self._dev = dev
        self._test = test
        self.dev_ids_sha256 = _canonical_sha256(dev_ids)
        self.test_ids_sha256 = _canonical_sha256(test_ids)

    @property
    def dev(self) -> tuple[EvalItem, ...]:
        return self._dev

    @property
    def test(self) -> tuple[EvalItem, ...]:
        return self._test

    def items_for(self, split: SplitName) -> tuple[EvalItem, ...]:
        norm = _validate_split_name(split)
        return self._dev if norm == "dev" else self._test

    def ids_sha256(self, split: SplitName) -> str:
        norm = _validate_split_name(split)
        return self.dev_ids_sha256 if norm == "dev" else self.test_ids_sha256

    def summary(self) -> dict[str, Any]:
        return {
            "dev_n": len(self._dev),
            "test_n": len(self._test),
            "dev_ids_sha256": self.dev_ids_sha256,
            "test_ids_sha256": self.test_ids_sha256,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "dev": [item.to_dict() for item in self._dev],
            "test": [item.to_dict() for item in self._test],
            "dev_ids_sha256": self.dev_ids_sha256,
            "test_ids_sha256": self.test_ids_sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, allow_empty_test: bool = False) -> SplitDataset:
        dev = [EvalItem.from_dict(x) for x in data["dev"]]
        test = [EvalItem.from_dict(x) for x in data.get("test", [])]
        return cls(dev, test, allow_empty_test=allow_empty_test)


def build_deterministic_split(
    records: Sequence[Mapping[str, Any]],
    *,
    dataset_key: str,
    dev_fraction: float = 0.5,
    id_key: str = "item_id",
    reference_key: str = "reference",
    stratum_key: str | None = "stratum",
    source_key: str | None = "source_id",
) -> SplitDataset:
    """Deterministically split raw records into disjoint dev and test splits via SHA-256 keys.

    If records contain non-empty ``source_key`` values, entire source groups are
    assigned together to prevent document-level leakage. Otherwise, if
    ``stratum_key`` values are present, items are split deterministically within
    each stratum.
    """
    frac = float(dev_fraction)
    if not math.isfinite(frac) or frac <= 0.0 or frac >= 1.0:
        raise ValueError(f"dev_fraction must be strictly in (0, 1), got {dev_fraction!r}")
    if len(records) < 2:
        raise ValueError(f"At least 2 records are required for a dev/test split, got {len(records)}")

    parsed: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, raw in enumerate(records):
        item_id = str(raw.get(id_key, raw.get("id", ""))).strip()
        if not item_id:
            raise ValueError(f"Record at index {idx} is missing non-empty {id_key!r}")
        if item_id in seen_ids:
            raise ValueError(f"Duplicate item_id={item_id!r} in input records")
        seen_ids.add(item_id)

        payload = raw.get("payload")
        if isinstance(payload, Mapping):
            payload_dict = dict(payload)
        else:
            reserved = {id_key, "id", reference_key, "split"}
            if stratum_key:
                reserved.add(stratum_key)
            if source_key:
                reserved.add(source_key)
            payload_dict = {k: v for k, v in raw.items() if k not in reserved}

        stratum = str(raw[stratum_key]) if stratum_key and raw.get(stratum_key) is not None else None
        source_id = str(raw[source_key]) if source_key and raw.get(source_key) is not None else None
        parsed.append(
            {
                "item_id": item_id,
                "payload": payload_dict,
                "reference": raw.get(reference_key),
                "stratum": stratum,
                "source_id": source_id,
            }
        )

    has_sources = any(r["source_id"] is not None for r in parsed)
    dev_items: list[EvalItem] = []
    test_items: list[EvalItem] = []

    if has_sources:
        if not all(r["source_id"] is not None for r in parsed):
            raise ValueError("Either all records or no records may specify source_id for group splitting")
        groups: dict[str, list[dict[str, Any]]] = {}
        for rec in parsed:
            groups.setdefault(str(rec["source_id"]), []).append(rec)
        ordered_groups = sorted(groups.keys(), key=lambda g: (sha256_sort_key(dataset_key, g), g))
        if len(ordered_groups) < 2:
            raise ValueError("At least 2 distinct source_id groups are required for a group-isolated split")
        n_dev_groups = max(1, min(len(ordered_groups) - 1, int(round(len(ordered_groups) * frac))))
        dev_group_set = set(ordered_groups[:n_dev_groups])
        for rec in sorted(parsed, key=lambda r: (sha256_sort_key(dataset_key, r["item_id"]), r["item_id"])):
            target: SplitName = "dev" if str(rec["source_id"]) in dev_group_set else "test"
            item = EvalItem(
                item_id=rec["item_id"],
                split=target,
                payload=rec["payload"],
                reference=rec["reference"],
                stratum=rec["stratum"],
                source_id=rec["source_id"],
            )
            (dev_items if target == "dev" else test_items).append(item)
    else:
        strata: dict[str, list[dict[str, Any]]] = {}
        for rec in parsed:
            strata.setdefault(rec["stratum"] or "__default__", []).append(rec)
        for skey in sorted(strata):
            bucket = sorted(
                strata[skey],
                key=lambda r: (sha256_sort_key(dataset_key, r["item_id"]), r["item_id"]),
            )
            if len(bucket) == 1:
                target = "dev" if len(dev_items) <= len(test_items) else "test"
                rec = bucket[0]
                item = EvalItem(
                    item_id=rec["item_id"],
                    split=target,
                    payload=rec["payload"],
                    reference=rec["reference"],
                    stratum=rec["stratum"],
                    source_id=rec["source_id"],
                )
                (dev_items if target == "dev" else test_items).append(item)
                continue
            n_dev = max(1, min(len(bucket) - 1, int(round(len(bucket) * frac))))
            for idx, rec in enumerate(bucket):
                target = "dev" if idx < n_dev else "test"
                item = EvalItem(
                    item_id=rec["item_id"],
                    split=target,
                    payload=rec["payload"],
                    reference=rec["reference"],
                    stratum=rec["stratum"],
                    source_id=rec["source_id"],
                )
                (dev_items if target == "dev" else test_items).append(item)

    return SplitDataset(dev_items, test_items)


@dataclass(frozen=True)
class ItemEvaluation:
    """Evaluation outcome for a single item under one PromptSnapshot and seed."""

    item_id: str
    split: SplitName
    score: float
    valid: bool = True
    output: Any = None
    error_category: str = ""
    trace: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        _validate_split_name(self.split)
        score_f = float(self.score)
        if not math.isfinite(score_f):
            raise ValueError(f"ItemEvaluation.score must be finite for item_id={self.item_id!r}, got {self.score!r}")
        object.__setattr__(self, "score", score_f)
        object.__setattr__(self, "valid", bool(self.valid))
        object.__setattr__(self, "trace", dict(self.trace))
        object.__setattr__(self, "latency_ms", max(0.0, float(self.latency_ms)))
        object.__setattr__(self, "seed", int(self.seed))

    @property
    def effective_score(self) -> float:
        return float(compute_effective_item_scores([self.valid], [self.score])[0])

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "split": self.split,
            "score": round(float(self.score), 6),
            "effective_score": round(self.effective_score, 6),
            "valid": bool(self.valid),
            "output": self.output,
            "error_category": self.error_category,
            "trace": dict(self.trace),
            "latency_ms": round(float(self.latency_ms), 4),
            "seed": int(self.seed),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ItemEvaluation:
        return cls(
            item_id=str(data["item_id"]),
            split=_validate_split_name(str(data["split"])),
            score=float(data["score"]),
            valid=bool(data.get("valid", True)),
            output=data.get("output"),
            error_category=str(data.get("error_category", "")),
            trace=dict(data.get("trace") or {}),
            latency_ms=float(data.get("latency_ms", 0.0)),
            seed=int(data.get("seed", 0)),
        )


@dataclass(frozen=True)
class EvalRunSummary:
    """Aggregate summary for one deterministic evaluation run on dev or test."""

    run_id: str
    split: SplitName
    snapshot_version: int
    snapshot_id: str
    seed: int
    n_items: int
    n_valid: int
    valid_rate: float
    mean_raw_score: float
    effective_mean_score: float
    se_unpaired: float
    items_sha256: str
    rollouts_consumed: int
    wall_sec: float
    traces_sealed: bool
    error_category_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "split": self.split,
            "snapshot_version": int(self.snapshot_version),
            "snapshot_id": self.snapshot_id,
            "seed": int(self.seed),
            "n_items": int(self.n_items),
            "n_valid": int(self.n_valid),
            "valid_rate": round(float(self.valid_rate), 6),
            "mean_raw_score": round(float(self.mean_raw_score), 6),
            "effective_mean_score": round(float(self.effective_mean_score), 6),
            "se_unpaired": round(float(self.se_unpaired), 6),
            "items_sha256": self.items_sha256,
            "rollouts_consumed": int(self.rollouts_consumed),
            "wall_sec": round(float(self.wall_sec), 6),
            "traces_sealed": bool(self.traces_sealed),
            "error_category_counts": dict(sorted(self.error_category_counts.items())),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvalRunSummary:
        return cls(
            run_id=str(data["run_id"]),
            split=_validate_split_name(str(data["split"])),
            snapshot_version=int(data["snapshot_version"]),
            snapshot_id=str(data["snapshot_id"]),
            seed=int(data["seed"]),
            n_items=int(data["n_items"]),
            n_valid=int(data["n_valid"]),
            valid_rate=float(data["valid_rate"]),
            mean_raw_score=float(data["mean_raw_score"]),
            effective_mean_score=float(data["effective_mean_score"]),
            se_unpaired=float(data["se_unpaired"]),
            items_sha256=str(data["items_sha256"]),
            rollouts_consumed=int(data["rollouts_consumed"]),
            wall_sec=float(data["wall_sec"]),
            traces_sealed=bool(data["traces_sealed"]),
            error_category_counts={str(k): int(v) for k, v in (data.get("error_category_counts") or {}).items()},
        )


@dataclass(frozen=True)
class WorstTraceCase:
    """Single worst-scoring dev datapoint with execution trace for failure attribution."""

    rank: int
    item_id: str
    score: float
    effective_score: float
    valid: bool
    error_category: str
    output: Any
    reference: Any
    trace: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": int(self.rank),
            "item_id": self.item_id,
            "score": round(float(self.score), 6),
            "effective_score": round(float(self.effective_score), 6),
            "valid": bool(self.valid),
            "error_category": self.error_category,
            "output": self.output,
            "reference": self.reference,
            "trace": dict(self.trace),
        }


@dataclass(frozen=True)
class WorstTraceReport:
    """Per-datapoint failure breakdown and worst-Nw trace bundle for a dev run."""

    run_id: str
    split: Literal["dev"]
    snapshot_version: int
    snapshot_id: str
    nw_requested: int
    nw_returned: int
    total_items: int
    overfit_warning: str | None
    error_category_counts: dict[str, int]
    cases: tuple[WorstTraceCase, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "split": self.split,
            "snapshot_version": int(self.snapshot_version),
            "snapshot_id": self.snapshot_id,
            "nw_requested": int(self.nw_requested),
            "nw_returned": int(self.nw_returned),
            "total_items": int(self.total_items),
            "overfit_warning": self.overfit_warning,
            "error_category_counts": dict(sorted(self.error_category_counts.items())),
            "cases": [c.to_dict() for c in self.cases],
        }


@dataclass
class RolloutBudget:
    """Rollout and evaluation-round budget ledger separating dev vs test usage."""

    max_rollouts: int | None = None
    max_eval_rounds: int | None = None
    rollouts_used: int = 0
    dev_rollouts: int = 0
    test_rollouts: int = 0
    eval_rounds_used: int = 0
    dev_eval_rounds: int = 0
    test_eval_rounds: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.max_rollouts is not None and int(self.max_rollouts) < 0:
            raise ValueError(f"max_rollouts must be >= 0, got {self.max_rollouts!r}")
        if self.max_eval_rounds is not None and int(self.max_eval_rounds) < 0:
            raise ValueError(f"max_eval_rounds must be >= 0, got {self.max_eval_rounds!r}")

    def remaining_rollouts(self) -> int | None:
        if self.max_rollouts is None:
            return None
        return max(0, int(self.max_rollouts) - int(self.rollouts_used))

    def remaining_eval_rounds(self) -> int | None:
        if self.max_eval_rounds is None:
            return None
        return max(0, int(self.max_eval_rounds) - int(self.eval_rounds_used))

    def check_available(self, *, rollouts: int, eval_rounds: int = 1) -> None:
        req_rollouts = int(rollouts)
        req_rounds = int(eval_rounds)
        if req_rollouts < 0 or req_rounds < 0:
            raise ValueError(f"Requested budget must be non-negative, got rollouts={req_rollouts}, rounds={req_rounds}")
        if self.max_rollouts is not None and (self.rollouts_used + req_rollouts) > self.max_rollouts:
            raise RolloutBudgetExceededError(
                f"Rollout budget exceeded: requested={req_rollouts}, used={self.rollouts_used}, "
                f"max_rollouts={self.max_rollouts} (remaining={self.remaining_rollouts()})"
            )
        if self.max_eval_rounds is not None and (self.eval_rounds_used + req_rounds) > self.max_eval_rounds:
            raise RolloutBudgetExceededError(
                f"Eval-round budget exceeded: requested={req_rounds}, used={self.eval_rounds_used}, "
                f"max_eval_rounds={self.max_eval_rounds} (remaining={self.remaining_eval_rounds()})"
            )

    def consume(
        self,
        *,
        split: SplitName,
        rollouts: int,
        eval_rounds: int = 1,
        run_id: str = "",
        snapshot_version: int = 0,
        seed: int = 0,
    ) -> None:
        norm = _validate_split_name(split)
        req_rollouts = int(rollouts)
        req_rounds = int(eval_rounds)
        self.check_available(rollouts=req_rollouts, eval_rounds=req_rounds)
        self.rollouts_used += req_rollouts
        self.eval_rounds_used += req_rounds
        if norm == "dev":
            self.dev_rollouts += req_rollouts
            self.dev_eval_rounds += req_rounds
        else:
            self.test_rollouts += req_rollouts
            self.test_eval_rounds += req_rounds
        self.history.append(
            {
                "run_id": run_id,
                "split": norm,
                "snapshot_version": int(snapshot_version),
                "seed": int(seed),
                "rollouts": req_rollouts,
                "eval_rounds": req_rounds,
                "cumulative_rollouts": self.rollouts_used,
                "cumulative_eval_rounds": self.eval_rounds_used,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_rollouts": int(self.max_rollouts) if self.max_rollouts is not None else None,
            "max_eval_rounds": int(self.max_eval_rounds) if self.max_eval_rounds is not None else None,
            "rollouts_used": int(self.rollouts_used),
            "dev_rollouts": int(self.dev_rollouts),
            "test_rollouts": int(self.test_rollouts),
            "eval_rounds_used": int(self.eval_rounds_used),
            "dev_eval_rounds": int(self.dev_eval_rounds),
            "test_eval_rounds": int(self.test_eval_rounds),
            "remaining_rollouts": self.remaining_rollouts(),
            "remaining_eval_rounds": self.remaining_eval_rounds(),
            "history": list(self.history),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RolloutBudget:
        return cls(
            max_rollouts=int(data["max_rollouts"]) if data.get("max_rollouts") is not None else None,
            max_eval_rounds=int(data["max_eval_rounds"]) if data.get("max_eval_rounds") is not None else None,
            rollouts_used=int(data.get("rollouts_used", 0)),
            dev_rollouts=int(data.get("dev_rollouts", 0)),
            test_rollouts=int(data.get("test_rollouts", 0)),
            eval_rounds_used=int(data.get("eval_rounds_used", 0)),
            dev_eval_rounds=int(data.get("dev_eval_rounds", 0)),
            test_eval_rounds=int(data.get("test_eval_rounds", 0)),
            history=list(data.get("history") or []),
        )


@dataclass(frozen=True)
class MultiRunPairedCI:
    """Multi-run paired bootstrap 95% CI comparing candidate vs baseline across independent seeds."""

    baseline_snapshot_version: int
    candidate_snapshot_version: int
    split: str
    seeds: tuple[int, ...]
    n_runs: int
    n_items: int
    baseline_mean: float
    candidate_mean: float
    delta_mean: float
    run_deltas: tuple[float, ...]
    bootstrap_reps: int
    bootstrap_mode: BootstrapMode
    alpha: float
    ci95_low: float
    ci95_high: float
    paired_se_normal: dict[str, float | int]
    strictly_positive: bool
    per_seed_summary: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_snapshot_version": int(self.baseline_snapshot_version),
            "candidate_snapshot_version": int(self.candidate_snapshot_version),
            "split": self.split,
            "seeds": [int(s) for s in self.seeds],
            "n_runs": int(self.n_runs),
            "n_items": int(self.n_items),
            "baseline_mean": round(float(self.baseline_mean), 6),
            "candidate_mean": round(float(self.candidate_mean), 6),
            "delta_mean": round(float(self.delta_mean), 6),
            "run_deltas": [round(float(d), 6) for d in self.run_deltas],
            "bootstrap_reps": int(self.bootstrap_reps),
            "bootstrap_mode": self.bootstrap_mode,
            "alpha": float(self.alpha),
            "ci95_low": round(float(self.ci95_low), 6),
            "ci95_high": round(float(self.ci95_high), 6),
            "paired_se_normal": {
                "n_paired": int(self.paired_se_normal["n_paired"]),
                "delta_mean": round(float(self.paired_se_normal["delta_mean"]), 6),
                "se_paired": round(float(self.paired_se_normal["se_paired"]), 6),
                "ci95_low": round(float(self.paired_se_normal["ci95_low"]), 6),
                "ci95_high": round(float(self.paired_se_normal["ci95_high"]), 6),
            },
            "strictly_positive": bool(self.strictly_positive),
            "per_seed_summary": list(self.per_seed_summary),
        }


def compute_multi_run_paired_bootstrap_ci(
    baseline_runs: Sequence[Sequence[float]] | np.ndarray,
    candidate_runs: Sequence[Sequence[float]] | np.ndarray,
    *,
    seeds: Sequence[int] | None = None,
    alpha: float = 0.05,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_REPS,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    min_runs: int = DEFAULT_MIN_RUNS,
    bootstrap_mode: BootstrapMode = "hierarchical",
    baseline_snapshot_version: int = 0,
    candidate_snapshot_version: int = 0,
    split: str = "test",
) -> MultiRunPairedCI:
    """Compute paired bootstrap confidence interval over >= min_runs independent seeds.

    ``baseline_runs`` and ``candidate_runs`` must have matching shape ``(R, N)``
    where ``R >= min_runs`` (default 3) is the number of independent paired
    seeds and ``N >= 1`` is the number of paired items.

    - ``bootstrap_mode="hierarchical"`` (default): resamples both seeds (with
      replacement) and items (with replacement) per bootstrap replicate so both
      item-level and seed-to-seed variance are reflected in the CI.
    - ``bootstrap_mode="item_paired"``: averages paired differences across seeds
      per item, then resamples items with replacement.
    """
    base_arr = np.asarray(baseline_runs, dtype=np.float64)
    cand_arr = np.asarray(candidate_runs, dtype=np.float64)
    if base_arr.ndim != 2 or cand_arr.ndim != 2 or base_arr.shape != cand_arr.shape:
        raise ValueError(
            f"Expected matching 2D (n_runs, n_items) arrays, got {base_arr.shape} vs {cand_arr.shape}"
        )
    r_count, n_items = int(base_arr.shape[0]), int(base_arr.shape[1])
    if min_runs < 1:
        raise ValueError(f"min_runs must be >= 1, got {min_runs!r}")
    if r_count < min_runs:
        raise ValueError(f"At least {min_runs} independent runs are required for multi-run CI, got {r_count}")
    if n_items < 1:
        raise ValueError("At least 1 paired item is required")
    if not (np.all(np.isfinite(base_arr)) and np.all(np.isfinite(cand_arr))):
        raise ValueError("All baseline_runs and candidate_runs scores must be finite")

    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or alpha_f <= 0.0 or alpha_f >= 1.0:
        raise ValueError(f"alpha must be strictly in (0, 1), got {alpha!r}")
    reps = int(n_bootstrap)
    if reps < 100:
        raise ValueError(f"n_bootstrap must be >= 100, got {n_bootstrap!r}")
    if bootstrap_mode not in ("hierarchical", "item_paired"):
        raise ValueError(
            f"Unsupported bootstrap_mode={bootstrap_mode!r}; expected 'hierarchical' or 'item_paired'"
        )

    if seeds is None:
        seed_tuple = tuple(range(r_count))
    else:
        seed_tuple = tuple(int(s) for s in seeds)
        if len(seed_tuple) != r_count:
            raise ValueError(f"seeds length ({len(seed_tuple)}) must match n_runs ({r_count})")
        if len(set(seed_tuple)) != r_count:
            raise ValueError(f"seeds must be unique across runs, got {seed_tuple!r}")

    diff = cand_arr - base_arr
    base_mean = float(np.mean(base_arr))
    cand_mean = float(np.mean(cand_arr))
    delta_mean = float(np.mean(diff))
    run_base_means = np.mean(base_arr, axis=1)
    run_cand_means = np.mean(cand_arr, axis=1)
    run_deltas = tuple(float(x) for x in np.mean(diff, axis=1))

    # Parametric cross-check via existing shared paired-SE utility over per-item means.
    paired_se_normal = compute_paired_se(np.mean(base_arr, axis=0), np.mean(cand_arr, axis=0))

    # Guard exact zero-variance inputs (e.g. identical baseline/candidate) against float noise / NaN.
    if float(np.ptp(diff)) == 0.0:
        ci_low = delta_mean
        ci_high = delta_mean
    else:
        rng = np.random.default_rng(int(bootstrap_seed))
        boot_means = np.empty(reps, dtype=np.float64)
        if bootstrap_mode == "hierarchical":
            chunk_size = max(1, min(reps, 2_000_000 // max(1, r_count * n_items)))
            offset = 0
            while offset < reps:
                cur = min(chunk_size, reps - offset)
                r_idx = rng.integers(0, r_count, size=(cur, r_count))
                i_idx = rng.integers(0, n_items, size=(cur, n_items))
                boot_means[offset : offset + cur] = diff[r_idx[:, :, None], i_idx[:, None, :]].mean(axis=(1, 2))
                offset += cur
        else:
            item_diffs = np.mean(diff, axis=0)
            chunk_size = max(1, min(reps, 2_000_000 // max(1, n_items)))
            offset = 0
            while offset < reps:
                cur = min(chunk_size, reps - offset)
                i_idx = rng.integers(0, n_items, size=(cur, n_items))
                boot_means[offset : offset + cur] = item_diffs[i_idx].mean(axis=1)
                offset += cur
        q_lo, q_hi = np.quantile(boot_means, [alpha_f / 2.0, 1.0 - alpha_f / 2.0])
        ci_low = float(q_lo)
        ci_high = float(q_hi)

    per_seed_summary = tuple(
        {
            "seed": int(seed_tuple[r]),
            "baseline_mean": round(float(run_base_means[r]), 6),
            "candidate_mean": round(float(run_cand_means[r]), 6),
            "delta_mean": round(float(run_deltas[r]), 6),
        }
        for r in range(r_count)
    )
    strictly_positive = bool(math.isfinite(ci_low) and ci_low > 0.0)

    return MultiRunPairedCI(
        baseline_snapshot_version=int(baseline_snapshot_version),
        candidate_snapshot_version=int(candidate_snapshot_version),
        split=str(split),
        seeds=seed_tuple,
        n_runs=r_count,
        n_items=n_items,
        baseline_mean=base_mean,
        candidate_mean=cand_mean,
        delta_mean=delta_mean,
        run_deltas=run_deltas,
        bootstrap_reps=reps,
        bootstrap_mode=bootstrap_mode,
        alpha=alpha_f,
        ci95_low=ci_low,
        ci95_high=ci_high,
        paired_se_normal=paired_se_normal,
        strictly_positive=strictly_positive,
        per_seed_summary=per_seed_summary,
    )


ItemEvalFn = Callable[[PromptSnapshot, EvalItem, int], ItemEvaluation | Mapping[str, Any]]


@dataclass(frozen=True)
class SequentialEvalConfig:
    """Opt-in anytime-valid aGRAPA configuration for paired sequential early-KILL / early-PASS."""

    alpha: float = DEFAULT_AGRAPA_ALPHA
    tol: float = DEFAULT_LOSSLESS_TOLERANCE
    pass_floor: float | None = None
    kill_floor: float | None = None
    allow_early_pass: bool = True
    allow_early_kill: bool = True
    alpha_pass: float | None = None
    alpha_kill: float | None = None
    min_items: int = 1
    bet_cap: float = DEFAULT_AGRAPA_BET_CAP
    prior_variance: float = DEFAULT_AGRAPA_PRIOR_VARIANCE
    shuffle_key: str = "reapo-agrapa-v1"

    def __post_init__(self) -> None:
        if not isinstance(self.shuffle_key, str) or not self.shuffle_key.strip():
            raise ValueError("SequentialEvalConfig.shuffle_key must be a non-empty string")
        # Validate all statistical hyperparameters eagerly before any rollout occurs.
        PairedBettingEProcess(
            tol=self.tol,
            alpha=self.alpha,
            pass_floor=self.pass_floor,
            kill_floor=self.kill_floor,
            allow_early_pass=self.allow_early_pass,
            allow_early_kill=self.allow_early_kill,
            alpha_pass=self.alpha_pass,
            alpha_kill=self.alpha_kill,
            min_items=self.min_items,
            bet_cap=self.bet_cap,
            prior_variance=self.prior_variance,
        )

    def build_process(self, *, pool_size: int) -> PairedBettingEProcess:
        return PairedBettingEProcess(
            tol=self.tol,
            alpha=self.alpha,
            pass_floor=self.pass_floor,
            kill_floor=self.kill_floor,
            allow_early_pass=self.allow_early_pass,
            allow_early_kill=self.allow_early_kill,
            alpha_pass=self.alpha_pass,
            alpha_kill=self.alpha_kill,
            min_items=self.min_items,
            pool_size=pool_size,
            bet_cap=self.bet_cap,
            prior_variance=self.prior_variance,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": float(self.alpha),
            "tol": float(self.tol),
            "pass_floor": float(self.pass_floor) if self.pass_floor is not None else None,
            "kill_floor": float(self.kill_floor) if self.kill_floor is not None else None,
            "allow_early_pass": bool(self.allow_early_pass),
            "allow_early_kill": bool(self.allow_early_kill),
            "alpha_pass": float(self.alpha_pass) if self.alpha_pass is not None else None,
            "alpha_kill": float(self.alpha_kill) if self.alpha_kill is not None else None,
            "min_items": int(self.min_items),
            "bet_cap": float(self.bet_cap),
            "prior_variance": float(self.prior_variance),
            "shuffle_key": self.shuffle_key,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SequentialEvalConfig:
        return cls(
            alpha=float(data.get("alpha", DEFAULT_AGRAPA_ALPHA)),
            tol=float(data.get("tol", DEFAULT_LOSSLESS_TOLERANCE)),
            pass_floor=float(data["pass_floor"]) if data.get("pass_floor") is not None else None,
            kill_floor=float(data["kill_floor"]) if data.get("kill_floor") is not None else None,
            allow_early_pass=bool(data.get("allow_early_pass", True)),
            allow_early_kill=bool(data.get("allow_early_kill", True)),
            alpha_pass=float(data["alpha_pass"]) if data.get("alpha_pass") is not None else None,
            alpha_kill=float(data["alpha_kill"]) if data.get("alpha_kill") is not None else None,
            min_items=int(data.get("min_items", 1)),
            bet_cap=float(data.get("bet_cap", DEFAULT_AGRAPA_BET_CAP)),
            prior_variance=float(data.get("prior_variance", DEFAULT_AGRAPA_PRIOR_VARIANCE)),
            shuffle_key=str(data.get("shuffle_key", "reapo-agrapa-v1")),
        )


@dataclass(frozen=True)
class SequentialPairedEvalResult:
    """Result of an opt-in anytime-valid paired sequential evaluation on dev or test."""

    baseline_snapshot_version: int
    candidate_snapshot_version: int
    split: SplitName
    seeds: tuple[int, ...]
    verdict: SequentialVerdict
    stopped_early: bool
    n_evaluated: int
    n_total: int
    sample_savings_ratio: float
    rollouts_consumed: int
    rollouts_saved: int
    baseline_mean: float
    candidate_mean: float
    delta_mean: float
    se_paired: float
    wall_sec: float
    gate: PairedBettingGateResult
    reused_baseline: bool
    baseline_run_ids: tuple[str, ...]
    candidate_run_ids: tuple[str, ...]
    item_order_sha256: str
    traces_sealed: bool
    evaluated_item_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_snapshot_version": int(self.baseline_snapshot_version),
            "candidate_snapshot_version": int(self.candidate_snapshot_version),
            "split": self.split,
            "seeds": [int(s) for s in self.seeds],
            "verdict": self.verdict,
            "stopped_early": bool(self.stopped_early),
            "n_evaluated": int(self.n_evaluated),
            "n_total": int(self.n_total),
            "sample_savings_ratio": round(float(self.sample_savings_ratio), 4),
            "rollouts_consumed": int(self.rollouts_consumed),
            "rollouts_saved": int(self.rollouts_saved),
            "baseline_mean": round(float(self.baseline_mean), 6),
            "candidate_mean": round(float(self.candidate_mean), 6),
            "delta_mean": round(float(self.delta_mean), 6),
            "se_paired": round(float(self.se_paired), 6),
            "wall_sec": round(float(self.wall_sec), 6),
            "gate": self.gate.to_dict(),
            "reused_baseline": bool(self.reused_baseline),
            "baseline_run_ids": list(self.baseline_run_ids),
            "candidate_run_ids": list(self.candidate_run_ids),
            "item_order_sha256": self.item_order_sha256,
            "traces_sealed": bool(self.traces_sealed),
            "evaluated_item_ids": list(self.evaluated_item_ids),
        }


class ReAPOHarness:
    """Stateful pure-CPU ReAPO prompt-optimization harness exposing 5 Section 3.2 primitives."""

    def __init__(
        self,
        signature: PromptSignature,
        initial_values: Mapping[str, str],
        dataset: SplitDataset,
        *,
        budget: RolloutBudget | None = None,
        initial_rationale: str = "initial baseline prompt",
    ) -> None:
        self.signature = signature
        self.dataset = dataset
        self.budget = budget if budget is not None else RolloutBudget()

        validated = self.signature.validate_full_values(initial_values)
        v0 = _build_snapshot(
            signature_id=self.signature.signature_id,
            version=0,
            values=validated,
            parent_version=None,
            rationale=initial_rationale,
        )
        self._history: list[PromptSnapshot] = [v0]
        self._runs: dict[str, EvalRunSummary] = {}
        self._run_order: list[str] = []
        # Dev runs store full per-item traces for Primitive 4 inspection.
        self._dev_item_evals: dict[str, tuple[ItemEvaluation, ...]] = {}
        # Sealed numeric effective scores keyed by run_id (aligned to split item order) for paired CI.
        self._sealed_effective_scores: dict[str, tuple[float, ...]] = {}

    @property
    def active_snapshot(self) -> PromptSnapshot:
        return self._history[-1]

    @property
    def snapshots(self) -> tuple[PromptSnapshot, ...]:
        return tuple(self._history)

    @property
    def runs(self) -> tuple[EvalRunSummary, ...]:
        return tuple(self._runs[rid] for rid in self._run_order)

    # ------------------------------------------------------------------
    # Primitive 1: Inspect prompt signatures, editable fields & history
    # ------------------------------------------------------------------
    def get_snapshot(self, version: int) -> PromptSnapshot:
        ver = int(version)
        if ver < 0 or ver >= len(self._history):
            raise IndexError(f"Prompt snapshot version {ver} not found (available: 0..{len(self._history) - 1})")
        return self._history[ver]

    def diff_snapshots(self, version_a: int, version_b: int) -> dict[str, dict[str, str]]:
        snap_a = self.get_snapshot(version_a)
        snap_b = self.get_snapshot(version_b)
        changes: dict[str, dict[str, str]] = {}
        for f in self.signature.fields:
            va = snap_a.values[f.name]
            vb = snap_b.values[f.name]
            if va != vb:
                changes[f.name] = {"from": va, "to": vb}
        return changes

    def inspect_prompts(self) -> dict[str, Any]:
        """Primitive 1: inspect prompt signature, editable fields, active snapshot, and version log."""
        return {
            "signature": self.signature.to_dict(),
            "active_version": self.active_snapshot.version,
            "active_snapshot": self.active_snapshot.to_dict(),
            "version_history": [s.to_dict() for s in self._history],
            "dataset": self.dataset.summary(),
            "budget": self.budget.to_dict(),
        }

    # ------------------------------------------------------------------
    # Primitive 2: Apply & rollback candidate prompt snapshots (dev only)
    # ------------------------------------------------------------------
    def apply_prompt(
        self,
        updates: Mapping[str, str],
        *,
        rationale: str = "",
        target_split: str = "dev",
    ) -> PromptSnapshot:
        """Primitive 2a: apply editable prompt updates on dev and append an immutable snapshot."""
        norm_split = _validate_split_name(target_split)
        if norm_split != "dev":
            raise SplitIsolationError(
                f"Prompt mutation is strictly forbidden on split={norm_split!r}; apply_prompt is dev-only"
            )
        if not updates:
            raise ValueError("apply_prompt requires at least one field update")

        fmap = self.signature.field_map()
        merged = dict(self.active_snapshot.values)
        for key, new_val in updates.items():
            if key not in fmap:
                raise ValueError(f"Unknown prompt field {key!r} for signature {self.signature.signature_id!r}")
            spec = fmap[key]
            if not spec.editable:
                raise ValueError(f"Prompt field {key!r} is locked (editable=False) and cannot be modified")
            if not isinstance(new_val, str):
                raise ValueError(f"Prompt field {key!r} value must be str, got {type(new_val).__name__}")
            if spec.max_chars is not None and len(new_val) > spec.max_chars:
                raise ValueError(
                    f"Prompt field {key!r} length {len(new_val)} exceeds max_chars={spec.max_chars}"
                )
            merged[key] = new_val

        next_version = len(self._history)
        snap = _build_snapshot(
            signature_id=self.signature.signature_id,
            version=next_version,
            values=merged,
            parent_version=self.active_snapshot.version,
            rationale=rationale or f"update fields {sorted(updates.keys())}",
        )
        self._history.append(snap)
        return snap

    def rollback_prompt(
        self,
        target_version: int,
        *,
        rationale: str = "",
        target_split: str = "dev",
    ) -> PromptSnapshot:
        """Primitive 2b: deterministically restore an earlier snapshot by appending a rollback entry."""
        norm_split = _validate_split_name(target_split)
        if norm_split != "dev":
            raise SplitIsolationError(
                f"Prompt rollback is strictly forbidden on split={norm_split!r}; rollback_prompt is dev-only"
            )
        target = self.get_snapshot(target_version)
        next_version = len(self._history)
        snap = _build_snapshot(
            signature_id=self.signature.signature_id,
            version=next_version,
            values=dict(target.values),
            parent_version=self.active_snapshot.version,
            rationale=rationale or f"rollback to version {target.version} ({target.snapshot_id})",
            is_rollback=True,
            rollback_target_version=target.version,
        )
        self._history.append(snap)
        return snap

    # ------------------------------------------------------------------
    # Primitive 3: Deterministic dev vs held-out test evaluation
    # ------------------------------------------------------------------
    def _coerce_item_eval(
        self,
        raw: ItemEvaluation | Mapping[str, Any],
        item: EvalItem,
        seed: int,
    ) -> ItemEvaluation:
        if isinstance(raw, ItemEvaluation):
            if raw.item_id != item.item_id:
                raise ValueError(f"Evaluator returned item_id={raw.item_id!r}, expected {item.item_id!r}")
            if raw.split != item.split:
                raise SplitIsolationError(f"Evaluator returned split={raw.split!r}, expected {item.split!r}")
            return raw
        if isinstance(raw, Mapping):
            return ItemEvaluation(
                item_id=str(raw.get("item_id", item.item_id)),
                split=item.split,
                score=float(raw["score"]),
                valid=bool(raw.get("valid", True)),
                output=raw.get("output"),
                error_category=str(raw.get("error_category", "")),
                trace=dict(raw.get("trace") or {}),
                latency_ms=float(raw.get("latency_ms", 0.0)),
                seed=int(raw.get("seed", seed)),
            )
        raise TypeError(f"Evaluator must return ItemEvaluation or Mapping, got {type(raw).__name__}")

    def evaluate_split(
        self,
        split: SplitName,
        eval_fn: ItemEvalFn,
        *,
        seed: int = 0,
        snapshot_version: int | None = None,
        allow_test_eval: bool = False,
    ) -> EvalRunSummary:
        """Primitive 3: deterministically evaluate a snapshot on dev or held-out test.

        Held-out test evaluation requires explicit ``allow_test_eval=True`` and
        seals all per-item outputs/traces (retaining only aggregate statistics
        and sealed per-item numeric effective scores for paired CI).
        """
        norm_split = _validate_split_name(split)
        if norm_split == "test" and not allow_test_eval:
            raise SplitIsolationError(
                "Held-out 'test' evaluation is blocked by default to protect split isolation; "
                "pass allow_test_eval=True or use evaluate_heldout_with_ci() for final held-out measurement"
            )
        items = self.dataset.items_for(norm_split)
        if not items:
            raise ValueError(f"Split {norm_split!r} contains 0 items")

        snap = self.active_snapshot if snapshot_version is None else self.get_snapshot(snapshot_version)
        self.budget.check_available(rollouts=len(items), eval_rounds=1)

        t0 = time.perf_counter()
        evals: list[ItemEvaluation] = []
        for item in items:
            raw_res = eval_fn(snap, item, int(seed))
            evals.append(self._coerce_item_eval(raw_res, item, int(seed)))
        wall_sec = max(1e-9, time.perf_counter() - t0)

        valid_flags = [e.valid for e in evals]
        raw_scores = [e.score for e in evals]
        eff_arr = compute_effective_item_scores(valid_flags, raw_scores)
        n_items = len(evals)
        n_valid = sum(1 for v in valid_flags if v)
        valid_rate = float(n_valid) / float(n_items)
        mean_raw = float(np.mean(np.asarray(raw_scores, dtype=np.float64)))
        eff_mean = float(np.mean(eff_arr))
        se_unp = compute_unpaired_se(eff_arr)

        run_index = len(self._run_order) + 1
        run_id = f"{norm_split}-v{snap.version}-s{int(seed)}-r{run_index:04d}"
        self.budget.consume(
            split=norm_split,
            rollouts=n_items,
            eval_rounds=1,
            run_id=run_id,
            snapshot_version=snap.version,
            seed=int(seed),
        )

        # Keep held-out test failure categories and per-item traces strictly sealed.
        traces_sealed = norm_split == "test"
        err_counts: dict[str, int] = {}
        if not traces_sealed:
            counts = Counter(
                e.error_category or ("invalid_output" if not e.valid else "low_score")
                for e in evals
                if (not e.valid) or e.effective_score < 1.0 or bool(e.error_category)
            )
            err_counts = dict(sorted(counts.items()))
            self._dev_item_evals[run_id] = tuple(evals)

        self._sealed_effective_scores[run_id] = tuple(float(x) for x in eff_arr)

        summary = EvalRunSummary(
            run_id=run_id,
            split=norm_split,
            snapshot_version=snap.version,
            snapshot_id=snap.snapshot_id,
            seed=int(seed),
            n_items=n_items,
            n_valid=n_valid,
            valid_rate=valid_rate,
            mean_raw_score=mean_raw,
            effective_mean_score=eff_mean,
            se_unpaired=se_unp,
            items_sha256=self.dataset.ids_sha256(norm_split),
            rollouts_consumed=n_items,
            wall_sec=wall_sec,
            traces_sealed=traces_sealed,
            error_category_counts=err_counts,
        )
        self._runs[run_id] = summary
        self._run_order.append(run_id)
        return summary

    def get_run(self, run_id: str) -> EvalRunSummary:
        if run_id not in self._runs:
            raise KeyError(f"Unknown run_id={run_id!r}")
        return self._runs[run_id]

    def get_sealed_scores(self, run_id: str) -> tuple[float, ...]:
        if run_id not in self._sealed_effective_scores:
            raise KeyError(f"No sealed scores recorded for run_id={run_id!r}")
        return self._sealed_effective_scores[run_id]

    # ------------------------------------------------------------------
    # Primitive 4: Nw=15 worst-scoring dev trace inspector
    # ------------------------------------------------------------------
    def inspect_worst_traces(
        self,
        run_id: str | None = None,
        *,
        nw: int = DEFAULT_NW,
        min_recommended_nw: int = MIN_RECOMMENDED_NW,
        strict_nw_guard: bool = False,
        include_perfect: bool = False,
        split: SplitName | None = None,
    ) -> WorstTraceReport:
        """Primitive 4: extract Nw worst-scoring dev failure traces and error breakdown.

        Unconditionally refuses held-out ``test`` data with ``SplitIsolationError``.
        Guards against ``nw <= 5`` overfitting per arXiv:2611.36061 Section 4
        ablations via warning (or ``ValueError`` when ``strict_nw_guard=True``).
        """
        if split is not None:
            norm_req_split = _validate_split_name(split)
            if norm_req_split == "test":
                raise SplitIsolationError(
                    "inspect_worst_traces is strictly forbidden on held-out 'test' split (Appendix H isolation)"
                )

        nw_int = int(nw)
        if nw_int < 1:
            raise ValueError(f"nw must be >= 1, got {nw!r}")
        min_nw = int(min_recommended_nw)
        if min_nw < 1:
            raise ValueError(f"min_recommended_nw must be >= 1, got {min_recommended_nw!r}")

        if run_id is None:
            dev_run_ids = [rid for rid in self._run_order if self._runs[rid].split == "dev"]
            if not dev_run_ids:
                raise ValueError("No dev evaluation runs recorded yet; run evaluate_split('dev', ...) first")
            target_run_id = dev_run_ids[-1]
        else:
            target_run_id = str(run_id)
            if target_run_id not in self._runs:
                raise KeyError(f"Unknown run_id={target_run_id!r}")

        run_summary = self._runs[target_run_id]
        if run_summary.split != "dev" or run_summary.traces_sealed:
            raise SplitIsolationError(
                f"Refusing worst-trace inspection on held-out test run {target_run_id!r} (Appendix H isolation)"
            )

        overfit_warning: str | None = None
        if nw_int < min_nw:
            overfit_warning = (
                f"nw={nw_int} is below recommended floor {min_nw} (Nw <= 5 risks dev overfitting "
                f"per ReAPO Section 4 ablations; prefer nw={DEFAULT_NW})"
            )
            if strict_nw_guard:
                raise ValueError(overfit_warning)
            warnings.warn(overfit_warning, UserWarning, stacklevel=2)

        evals = self._dev_item_evals[target_run_id]
        ref_by_id = {item.item_id: item.reference for item in self.dataset.dev}
        if include_perfect:
            eligible = list(evals)
        else:
            eligible = [e for e in evals if (not e.valid) or e.effective_score < 1.0 or bool(e.error_category)]

        # Deterministic worst-first ordering: lowest effective score, lowest raw score, invalid first, item_id tie-break.
        eligible.sort(key=lambda e: (e.effective_score, e.score, int(e.valid), e.item_id))
        selected = eligible[:nw_int]

        cases = tuple(
            WorstTraceCase(
                rank=idx,
                item_id=e.item_id,
                score=e.score,
                effective_score=e.effective_score,
                valid=e.valid,
                error_category=e.error_category or ("invalid_output" if not e.valid else ("ok" if e.effective_score >= 1.0 else "low_score")),
                output=e.output,
                reference=ref_by_id.get(e.item_id),
                trace=dict(e.trace),
            )
            for idx, e in enumerate(selected, start=1)
        )
        return WorstTraceReport(
            run_id=target_run_id,
            split="dev",
            snapshot_version=run_summary.snapshot_version,
            snapshot_id=run_summary.snapshot_id,
            nw_requested=nw_int,
            nw_returned=len(cases),
            total_items=len(evals),
            overfit_warning=overfit_warning,
            error_category_counts=dict(run_summary.error_category_counts),
            cases=cases,
        )

    # ------------------------------------------------------------------
    # Primitive 5: Multi-run held-out evaluation + paired bootstrap 95% CI
    # ------------------------------------------------------------------
    def compute_paired_ci_from_runs(
        self,
        baseline_run_ids: Sequence[str],
        candidate_run_ids: Sequence[str],
        *,
        alpha: float = 0.05,
        n_bootstrap: int = DEFAULT_BOOTSTRAP_REPS,
        bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
        min_runs: int = DEFAULT_MIN_RUNS,
        bootstrap_mode: BootstrapMode = "hierarchical",
    ) -> MultiRunPairedCI:
        """Compute multi-run paired bootstrap 95% CI from already recorded run IDs."""
        if len(baseline_run_ids) != len(candidate_run_ids):
            raise ValueError(
                f"Mismatched run counts: baseline={len(baseline_run_ids)} vs candidate={len(candidate_run_ids)}"
            )
        if len(baseline_run_ids) < min_runs:
            raise ValueError(f"At least {min_runs} paired runs are required, got {len(baseline_run_ids)}")

        base_runs = [self.get_run(rid) for rid in baseline_run_ids]
        cand_runs = [self.get_run(rid) for rid in candidate_run_ids]
        splits = {r.split for r in base_runs + cand_runs}
        if len(splits) != 1:
            raise SplitIsolationError(f"Cannot pair runs across different splits: {sorted(splits)}")
        split = next(iter(splits))

        hashes = {r.items_sha256 for r in base_runs + cand_runs}
        if len(hashes) != 1:
            raise ValueError("All paired runs must share an identical items_sha256")

        base_versions = {r.snapshot_version for r in base_runs}
        cand_versions = {r.snapshot_version for r in cand_runs}
        if len(base_versions) != 1 or len(cand_versions) != 1:
            raise ValueError("Each arm in paired CI must reference a single snapshot_version")

        seeds: list[int] = []
        for b_run, c_run in zip(base_runs, cand_runs, strict=True):
            if b_run.seed != c_run.seed:
                raise ValueError(f"Paired runs must share seed, got baseline={b_run.seed} vs candidate={c_run.seed}")
            seeds.append(b_run.seed)

        base_matrix = [self.get_sealed_scores(rid) for rid in baseline_run_ids]
        cand_matrix = [self.get_sealed_scores(rid) for rid in candidate_run_ids]
        return compute_multi_run_paired_bootstrap_ci(
            base_matrix,
            cand_matrix,
            seeds=seeds,
            alpha=alpha,
            n_bootstrap=n_bootstrap,
            bootstrap_seed=bootstrap_seed,
            min_runs=min_runs,
            bootstrap_mode=bootstrap_mode,
            baseline_snapshot_version=next(iter(base_versions)),
            candidate_snapshot_version=next(iter(cand_versions)),
            split=split,
        )

    def evaluate_heldout_with_ci(
        self,
        baseline_version: int,
        candidate_version: int,
        eval_fn: ItemEvalFn,
        *,
        seeds: Sequence[int] = (0, 1, 2),
        split: SplitName = "test",
        alpha: float = 0.05,
        n_bootstrap: int = DEFAULT_BOOTSTRAP_REPS,
        bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
        min_runs: int = DEFAULT_MIN_RUNS,
        bootstrap_mode: BootstrapMode = "hierarchical",
    ) -> MultiRunPairedCI:
        """Primitive 5: run paired multi-seed evaluation and compute paired bootstrap 95% CI.

        Pre-checks total rollout budget (``2 * len(seeds) * len(split_items)``)
        and total eval-round budget (``2 * len(seeds)``) atomically before
        running any seed so partial runs never leak budget.
        """
        norm_split = _validate_split_name(split)
        seed_tuple = tuple(int(s) for s in seeds)
        if len(seed_tuple) < min_runs:
            raise ValueError(f"At least {min_runs} independent seeds are required, got {len(seed_tuple)}")
        if len(set(seed_tuple)) != len(seed_tuple):
            raise ValueError(f"seeds must be unique, got {seed_tuple!r}")

        # Validate both snapshots exist before checking/consuming budget.
        base_snap = self.get_snapshot(baseline_version)
        cand_snap = self.get_snapshot(candidate_version)
        items = self.dataset.items_for(norm_split)
        if not items:
            raise ValueError(f"Split {norm_split!r} contains 0 items")

        total_rounds = 2 * len(seed_tuple)
        total_rollouts = total_rounds * len(items)
        self.budget.check_available(rollouts=total_rollouts, eval_rounds=total_rounds)

        base_run_ids: list[str] = []
        cand_run_ids: list[str] = []
        for seed in seed_tuple:
            b_sum = self.evaluate_split(
                norm_split,
                eval_fn,
                seed=seed,
                snapshot_version=base_snap.version,
                allow_test_eval=(norm_split == "test"),
            )
            c_sum = self.evaluate_split(
                norm_split,
                eval_fn,
                seed=seed,
                snapshot_version=cand_snap.version,
                allow_test_eval=(norm_split == "test"),
            )
            base_run_ids.append(b_sum.run_id)
            cand_run_ids.append(c_sum.run_id)

        return self.compute_paired_ci_from_runs(
            base_run_ids,
            cand_run_ids,
            alpha=alpha,
            n_bootstrap=n_bootstrap,
            bootstrap_seed=bootstrap_seed,
            min_runs=min_runs,
            bootstrap_mode=bootstrap_mode,
        )

    def _record_full_run(
        self,
        *,
        norm_split: SplitName,
        snap: PromptSnapshot,
        seed: int,
        evals: Sequence[ItemEvaluation],
        wall_sec: float,
    ) -> EvalRunSummary:
        valid_flags = [e.valid for e in evals]
        raw_scores = [e.score for e in evals]
        eff_arr = compute_effective_item_scores(valid_flags, raw_scores)
        n_items = len(evals)
        n_valid = sum(1 for v in valid_flags if v)
        valid_rate = float(n_valid) / float(n_items)
        mean_raw = float(np.mean(np.asarray(raw_scores, dtype=np.float64)))
        eff_mean = float(np.mean(eff_arr))
        se_unp = compute_unpaired_se(eff_arr)

        run_index = len(self._run_order) + 1
        run_id = f"{norm_split}-v{snap.version}-s{int(seed)}-r{run_index:04d}"
        self.budget.consume(
            split=norm_split,
            rollouts=n_items,
            eval_rounds=1,
            run_id=run_id,
            snapshot_version=snap.version,
            seed=int(seed),
        )

        # Keep held-out test failure categories and per-item traces strictly sealed.
        traces_sealed = norm_split == "test"
        err_counts: dict[str, int] = {}
        if not traces_sealed:
            counts = Counter(
                e.error_category or ("invalid_output" if not e.valid else "low_score")
                for e in evals
                if (not e.valid) or e.effective_score < 1.0 or bool(e.error_category)
            )
            err_counts = dict(sorted(counts.items()))
            self._dev_item_evals[run_id] = tuple(evals)

        self._sealed_effective_scores[run_id] = tuple(float(x) for x in eff_arr)

        summary = EvalRunSummary(
            run_id=run_id,
            split=norm_split,
            snapshot_version=snap.version,
            snapshot_id=snap.snapshot_id,
            seed=int(seed),
            n_items=n_items,
            n_valid=n_valid,
            valid_rate=valid_rate,
            mean_raw_score=mean_raw,
            effective_mean_score=eff_mean,
            se_unpaired=se_unp,
            items_sha256=self.dataset.ids_sha256(norm_split),
            rollouts_consumed=n_items,
            wall_sec=wall_sec,
            traces_sealed=traces_sealed,
            error_category_counts=err_counts,
        )
        self._runs[run_id] = summary
        self._run_order.append(run_id)
        return summary

    def evaluate_paired_sequential(
        self,
        baseline_version: int,
        candidate_version: int,
        eval_fn: ItemEvalFn,
        *,
        split: SplitName = "dev",
        seed: int = 0,
        seeds: Sequence[int] | None = None,
        config: SequentialEvalConfig | None = None,
        baseline_run_id: str | None = None,
        baseline_run_ids: Sequence[str] | None = None,
        allow_test_eval: bool = False,
    ) -> SequentialPairedEvalResult:
        """Opt-in anytime-valid aGRAPA sequential early-KILL / early-PASS paired runner.

        Preserves default full-N ``evaluate_split`` / ``evaluate_heldout_with_ci`` behavior
        untouched. Streams items in a deterministic SHA-256 permuted order (eliminating
        stratum-block bias) across independent items with ``N >= 64`` and stops as soon as
        the predictable aGRAPA e-process crosses the Early-PASS or Early-KILL Ville boundary.

        If ``baseline_run_id`` / ``baseline_run_ids`` are supplied, reuses sealed baseline
        scores and evaluates only the candidate arm. If all ``N`` items complete without an
        early stop (``verdict == "UNRESOLVED"``), canonical full-N run records are stored so
        callers can run ``compute_paired_ci_from_runs()`` without re-evaluating items.
        """
        norm_split = _validate_split_name(split)
        if norm_split == "test" and not allow_test_eval:
            raise SplitIsolationError(
                "Held-out 'test' sequential evaluation is blocked by default to protect split isolation; "
                "pass allow_test_eval=True to opt in"
            )
        items = self.dataset.items_for(norm_split)
        n_total = len(items)
        if n_total < MIN_SEQUENTIAL_POOL_SIZE:
            raise ValueError(
                f"Sequential aGRAPA evaluation requires at least {MIN_SEQUENTIAL_POOL_SIZE} independent items "
                f"in split {norm_split!r}, got {n_total}; use full-N evaluate_split() / evaluate_heldout_with_ci()"
            )

        base_snap = self.get_snapshot(baseline_version)
        cand_snap = self.get_snapshot(candidate_version)
        cfg = config if config is not None else SequentialEvalConfig()

        if seeds is None:
            seed_tuple = (int(seed),)
        else:
            seed_tuple = tuple(int(s) for s in seeds)
            if not seed_tuple:
                raise ValueError("seeds must contain at least one seed")
            if len(set(seed_tuple)) != len(seed_tuple):
                raise ValueError(f"seeds must be unique, got {seed_tuple!r}")

        if baseline_run_id is not None and baseline_run_ids is not None:
            raise ValueError("Specify at most one of baseline_run_id or baseline_run_ids")
        if baseline_run_id is not None:
            req_base_ids: tuple[str, ...] = (str(baseline_run_id),)
        elif baseline_run_ids is not None:
            req_base_ids = tuple(str(rid) for rid in baseline_run_ids)
        else:
            req_base_ids = ()

        r_count = len(seed_tuple)
        reused_baseline = len(req_base_ids) > 0
        cached_base_scores: list[tuple[float, ...]] = []
        if reused_baseline:
            if len(req_base_ids) != r_count:
                raise ValueError(
                    f"baseline_run_ids length ({len(req_base_ids)}) must match seeds length ({r_count})"
                )
            expected_sha = self.dataset.ids_sha256(norm_split)
            for rid, s in zip(req_base_ids, seed_tuple, strict=True):
                b_run = self.get_run(rid)
                if b_run.split != norm_split:
                    raise SplitIsolationError(
                        f"Baseline run {rid!r} belongs to split={b_run.split!r}, expected {norm_split!r}"
                    )
                if b_run.snapshot_version != base_snap.version:
                    raise ValueError(
                        f"Baseline run {rid!r} has snapshot_version={b_run.snapshot_version}, "
                        f"expected {base_snap.version}"
                    )
                if b_run.seed != s:
                    raise ValueError(f"Baseline run {rid!r} has seed={b_run.seed}, expected {s}")
                if b_run.items_sha256 != expected_sha:
                    raise ValueError(f"Baseline run {rid!r} items_sha256 does not match split {norm_split!r}")
                scores = self.get_sealed_scores(rid)
                if len(scores) != n_total:
                    raise ValueError(f"Baseline run {rid!r} has {len(scores)} scores, expected {n_total}")
                cached_base_scores.append(scores)

        proc = cfg.build_process(pool_size=n_total)
        arms_per_item = r_count if reused_baseline else (2 * r_count)
        eval_rounds_needed = r_count if reused_baseline else (2 * r_count)
        self.budget.check_available(rollouts=arms_per_item * cfg.min_items, eval_rounds=eval_rounds_needed)

        # Deterministic SHA-256 permutation guarantees exchangeability across strata/sub-benchmarks.
        stream_key = f"{cfg.shuffle_key}:{norm_split}:{self.dataset.ids_sha256(norm_split)}"
        ordered_indices = sorted(
            range(n_total),
            key=lambda idx: (sha256_sort_key(stream_key, items[idx].item_id), items[idx].item_id),
        )
        item_order_sha256 = _canonical_sha256([items[idx].item_id for idx in ordered_indices])

        t0 = time.perf_counter()
        base_item_means: list[float] = []
        cand_item_means: list[float] = []
        evaluated_indices: list[int] = []
        base_evals_by_seed: list[list[ItemEvaluation | None]] = (
            [] if reused_baseline else [[None] * n_total for _ in range(r_count)]
        )
        cand_evals_by_seed: list[list[ItemEvaluation | None]] = [[None] * n_total for _ in range(r_count)]

        for step_idx, pos in enumerate(ordered_indices):
            if (
                self.budget.max_rollouts is not None
                and (self.budget.rollouts_used + (step_idx + 1) * arms_per_item) > self.budget.max_rollouts
            ):
                if step_idx > 0:
                    for s in seed_tuple:
                        if not reused_baseline:
                            self.budget.consume(
                                split=norm_split,
                                rollouts=step_idx,
                                eval_rounds=1,
                                run_id=f"{norm_split}-seq-abort-v{base_snap.version}-s{s}-n{step_idx}",
                                snapshot_version=base_snap.version,
                                seed=s,
                            )
                        self.budget.consume(
                            split=norm_split,
                            rollouts=step_idx,
                            eval_rounds=1,
                            run_id=f"{norm_split}-seq-abort-v{cand_snap.version}-s{s}-n{step_idx}",
                            snapshot_version=cand_snap.version,
                            seed=s,
                        )
                self.budget.check_available(rollouts=arms_per_item, eval_rounds=0)

            item = items[pos]
            b_eff_sum = 0.0
            c_eff_sum = 0.0
            for r_idx, s in enumerate(seed_tuple):
                if reused_baseline:
                    b_eff_sum += cached_base_scores[r_idx][pos]
                else:
                    b_ev = self._coerce_item_eval(eval_fn(base_snap, item, s), item, s)
                    base_evals_by_seed[r_idx][pos] = b_ev
                    b_eff_sum += b_ev.effective_score
                c_ev = self._coerce_item_eval(eval_fn(cand_snap, item, s), item, s)
                cand_evals_by_seed[r_idx][pos] = c_ev
                c_eff_sum += c_ev.effective_score

            b_bar = b_eff_sum / float(r_count)
            c_bar = c_eff_sum / float(r_count)
            base_item_means.append(b_bar)
            cand_item_means.append(c_bar)
            evaluated_indices.append(pos)

            if proc.update_pair(b_bar, c_bar) != "UNRESOLVED":
                break

        wall_sec = max(1e-9, time.perf_counter() - t0)
        n_eval = proc.n_evaluated
        gate = proc.result(n_total=n_total)
        rollouts_consumed = n_eval * arms_per_item
        rollouts_saved = (n_total * arms_per_item) - rollouts_consumed

        recorded_base_ids: list[str] = list(req_base_ids)
        recorded_cand_ids: list[str] = []
        if n_eval == n_total:
            # Full split evaluated: record canonical full-N summaries for downstream CI / trace inspection.
            per_round_wall = wall_sec / float(eval_rounds_needed)
            for r_idx, s in enumerate(seed_tuple):
                if not reused_baseline:
                    b_full = [ev for ev in base_evals_by_seed[r_idx] if ev is not None]
                    b_sum = self._record_full_run(
                        norm_split=norm_split,
                        snap=base_snap,
                        seed=s,
                        evals=b_full,
                        wall_sec=per_round_wall,
                    )
                    recorded_base_ids.append(b_sum.run_id)
                c_full = [ev for ev in cand_evals_by_seed[r_idx] if ev is not None]
                c_sum = self._record_full_run(
                    norm_split=norm_split,
                    snap=cand_snap,
                    seed=s,
                    evals=c_full,
                    wall_sec=per_round_wall,
                )
                recorded_cand_ids.append(c_sum.run_id)
        else:
            # Early stop: account for exact consumed rollouts without storing partial-length runs.
            seq_tag = len(self._run_order) + len(self.budget.history) + 1
            for s in seed_tuple:
                if not reused_baseline:
                    self.budget.consume(
                        split=norm_split,
                        rollouts=n_eval,
                        eval_rounds=1,
                        run_id=f"{norm_split}-seq-v{base_snap.version}-s{s}-n{n_eval}-e{seq_tag:04d}",
                        snapshot_version=base_snap.version,
                        seed=s,
                    )
                self.budget.consume(
                    split=norm_split,
                    rollouts=n_eval,
                    eval_rounds=1,
                    run_id=f"{norm_split}-seq-v{cand_snap.version}-s{s}-n{n_eval}-e{seq_tag:04d}",
                    snapshot_version=cand_snap.version,
                    seed=s,
                )

        traces_sealed = norm_split == "test"
        eval_ids = () if traces_sealed else tuple(items[pos].item_id for pos in evaluated_indices)
        return SequentialPairedEvalResult(
            baseline_snapshot_version=base_snap.version,
            candidate_snapshot_version=cand_snap.version,
            split=norm_split,
            seeds=seed_tuple,
            verdict=gate.verdict,
            stopped_early=gate.stopped_early,
            n_evaluated=n_eval,
            n_total=n_total,
            sample_savings_ratio=gate.sample_savings_ratio,
            rollouts_consumed=rollouts_consumed,
            rollouts_saved=rollouts_saved,
            baseline_mean=float(np.mean(base_item_means)) if base_item_means else 0.0,
            candidate_mean=float(np.mean(cand_item_means)) if cand_item_means else 0.0,
            delta_mean=gate.delta_mean,
            se_paired=gate.se_paired,
            wall_sec=wall_sec,
            gate=gate,
            reused_baseline=reused_baseline,
            baseline_run_ids=tuple(recorded_base_ids),
            candidate_run_ids=tuple(recorded_cand_ids),
            item_order_sha256=item_order_sha256,
            traces_sealed=traces_sealed,
            evaluated_item_ids=eval_ids,
        )

    # ------------------------------------------------------------------
    # State serialization (for thin CLI & cross-turn ReAct tool calls)
    # ------------------------------------------------------------------
    def to_state_dict(self) -> dict[str, Any]:
        """Serialize harness state; never persists held-out test traces/outputs."""
        return {
            "schema_version": STATE_SCHEMA_VERSION,
            "signature": self.signature.to_dict(),
            "dataset": self.dataset.to_dict(),
            "budget": self.budget.to_dict(),
            "history": [s.to_dict() for s in self._history],
            "runs": [self._runs[rid].to_dict() for rid in self._run_order],
            "dev_item_evals": {
                rid: [e.to_dict() for e in evals]
                for rid, evals in self._dev_item_evals.items()
            },
            "sealed_effective_scores": {
                rid: [round(float(x), 6) for x in scores]
                for rid, scores in self._sealed_effective_scores.items()
            },
        }

    @classmethod
    def from_state_dict(cls, data: Mapping[str, Any]) -> ReAPOHarness:
        schema_ver = int(data.get("schema_version", 0))
        if schema_ver != STATE_SCHEMA_VERSION:
            raise ValueError(f"Unsupported state schema_version={schema_ver}; expected {STATE_SCHEMA_VERSION}")
        signature = PromptSignature.from_dict(data["signature"])
        dataset = SplitDataset.from_dict(data["dataset"])
        budget = RolloutBudget.from_dict(data["budget"])
        history_raw = list(data["history"])
        if not history_raw:
            raise ValueError("Harness state history cannot be empty")
        snapshots = [PromptSnapshot.from_dict(s) for s in history_raw]

        obj = cls.__new__(cls)
        obj.signature = signature
        obj.dataset = dataset
        obj.budget = budget
        obj._history = snapshots
        obj._runs = {}
        obj._run_order = []
        obj._dev_item_evals = {}
        obj._sealed_effective_scores = {}

        for raw_run in data.get("runs") or []:
            summary = EvalRunSummary.from_dict(raw_run)
            obj._runs[summary.run_id] = summary
            obj._run_order.append(summary.run_id)

        for rid, raw_evals in (data.get("dev_item_evals") or {}).items():
            if rid in obj._runs and obj._runs[rid].split != "dev":
                raise SplitIsolationError(f"Corrupt state: dev_item_evals contains non-dev run {rid!r}")
            obj._dev_item_evals[str(rid)] = tuple(ItemEvaluation.from_dict(e) for e in raw_evals)

        for rid, scores in (data.get("sealed_effective_scores") or {}).items():
            obj._sealed_effective_scores[str(rid)] = tuple(float(x) for x in scores)

        return obj

    def save_state(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_state_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load_state(cls, path: str | Path) -> ReAPOHarness:
        src = Path(path)
        raw = json.loads(src.read_text(encoding="utf-8"))
        return cls.from_state_dict(raw)


__all__ = [
    "BootstrapMode",
    "DEFAULT_BOOTSTRAP_REPS",
    "DEFAULT_BOOTSTRAP_SEED",
    "DEFAULT_MIN_RUNS",
    "DEFAULT_NW",
    "EvalItem",
    "EvalRunSummary",
    "ItemEvalFn",
    "ItemEvaluation",
    "MIN_RECOMMENDED_NW",
    "MultiRunPairedCI",
    "PromptField",
    "PromptSignature",
    "PromptSnapshot",
    "ReAPOHarness",
    "RolloutBudget",
    "RolloutBudgetExceededError",
    "STATE_SCHEMA_VERSION",
    "SequentialEvalConfig",
    "SequentialPairedEvalResult",
    "SplitDataset",
    "SplitIsolationError",
    "SplitName",
    "WorstTraceCase",
    "WorstTraceReport",
    "build_deterministic_split",
    "compute_multi_run_paired_bootstrap_ci",
]

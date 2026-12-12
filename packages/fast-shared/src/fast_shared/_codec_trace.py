"""Opt-in expert dispatch counts. No provider import or device reads."""

from collections import Counter
from contextvars import ContextVar
import hashlib
import json
from typing import Any


def request_digest(encoded_prompts, schemas, *, max_tokens, temperature, thinking, whitespace_flexible):
    """Bind the actual token sequences and ordered schema fields without storing prompt text."""
    values = [encoded_prompts, schemas, int(max_tokens), float(temperature), thinking, whitespace_flexible]
    return hashlib.sha256(json.dumps(values, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class CodecTrace:
    """Bind executed projections to installed layers without retaining device arrays."""

    def __init__(self, engine: Any, wired_limit_bytes: int | None):
        self.engine = engine
        self.result = {
            "wired_limit_bytes": wired_limit_bytes,
            "cold_expert_offload_ratio": getattr(engine.model, "_cold_expert_offload_ratio", None),
            "admissions": [],
            "dispatch": [],
            "indexer_selections": [],
            "errors": [],
            "fallbacks": [],
        }
        if not wired_limit_bytes:
            self.error("wired_limit_unavailable")
        self.requested_slots = None
        self.phase = None
        self._counts = Counter()
        self._sources = {}
        self._seen = {}
        self._forward_started = False
        self._indexers = {}
        self._selection_counts = Counter()
        self._expected = ["native"] * len(engine.model.layers)
        for codec in ("e8", "l5", "xort"):
            stats = getattr(engine.model, f"_{codec}_load_stats", None) or {}
            layers = (
                getattr(engine, "_xort_installed_layers", ())
                if codec == "xort"
                else stats.get(f"loaded_{codec}_layers", ())
            )
            if getattr(engine, f"_{codec}_dir", None) is not None and not layers:
                self.error("missing_overlay_layers")
            for index in layers:
                if (
                    not isinstance(index, int) or isinstance(index, bool)
                    or not 0 <= index < len(self._expected)
                    or self._expected[index] != "native"
                ):
                    self.error("invalid_overlay_layers")
                else:
                    self._expected[index] = codec
        for i, layer in enumerate(engine.model.layers):
            indexer = getattr(getattr(layer, "self_attn", None), "indexer", None)
            if indexer is not None:
                self._indexers[id(indexer)] = i
            switch = layer.mlp.switch_mlp
            self._sources[id(switch)] = (i, "switch")
            for name in ("gate_up_proj", "down_proj"):
                proj = getattr(switch, name, None)
                if proj is None:
                    continue
                # Native gathers use the module. Codec gathers see the original packed tensor.
                for key in (None, "codes", "cl1152_weights", "fused", "packed"):
                    obj = proj if key is None else getattr(proj, key, None)
                    if obj is not None:
                        if id(obj) in self._sources:
                            self.error("ambiguous_expert_layer")
                        self._sources[id(obj)] = (i, name)

    def error(self, reason: str) -> None:
        if reason not in self.result["errors"]:
            self.result["errors"].append(reason)

    def fallback(self, reason: str) -> None:
        if reason not in self.result["fallbacks"]:
            self.result["fallbacks"].append(reason)

    def admit(self, cache, *, requested, configured, admitted, capacity, gdn, stage):
        if self.result["admissions"]:
            self._check_coverage()
        self.phase = None
        qsa = [entry for entry in cache.layers if hasattr(entry, "kv_mode")]
        row = {
            "requested_slots": requested,
            "configured_slots": configured,
            "post_governor_slots": admitted,
            "active_slots": 0,
            "capacity": capacity,
            "stage": stage,
            "gdn_state_mode": gdn,
            "gdn_layers": {
                str(i): entry.state_mode
                for i, entry in enumerate(cache.layers)
                if hasattr(entry, "state_mode")
            },
            "indexer_transient_bf16_prefill": any(
                getattr(entry, "_transient_bf16_prefill_init", False) for entry in qsa
            ),
        }
        for key in ("kv_mode", "indexer_mode"):
            modes = {getattr(entry, key, None) for entry in qsa}
            actual = modes.pop() if len(modes) == 1 else None
            row[key] = actual
            if not actual or actual == "auto":
                self.error(f"unresolved_{key}")
            elif getattr(self.engine, key) not in ("auto", actual):
                self.fallback(f"{key}_changed")
        if row["indexer_mode"] != "bf16" and any(
            not getattr(e, "_drop_pooled_bf16", False) for e in qsa
        ):
            self.fallback("indexer_bf16_retained")
        self.result["admissions"].append(row)

    def wave(self, phase: str, slots: int):
        """Start one target-model forward, including a second call in the same phase."""
        if self._forward_started:
            self._check_coverage()
        self._forward_started = True
        self.phase = phase
        if not self.result["admissions"]:
            self.error("missing_admission")
            return
        row = self.result["admissions"][-1]
        row["active_slots"] = max(row["active_slots"], slots)
        counts = row.setdefault("forwards", {})
        counts[phase] = counts.get(phase, 0) + 1

    def selection(self, indexer, cache, packed: bool):
        layer = self._indexers.get(id(indexer))
        if layer is None:  # Ignore draft-model attention.
            return
        actual = cache._indexer_32b.mode if packed else "bf16"
        transient = bool(
            not packed
            and self.phase == "prefill"
            and getattr(cache, "_transient_bf16_prefill", False)
            and cache.pooled_keys.shape[1] > 0
        )
        if not self.result["admissions"]:
            self.error("missing_admission")
        elif actual != self.result["admissions"][-1]["indexer_mode"] and not transient:
            self.fallback("indexer_selection_changed")
        self._selection_counts[(self.phase, layer, actual, transient)] += 1

    def record(self, source, codec, backend, path):
        location = self._sources.get(id(source))
        if location is None:  # e.g. a separate MTP draft model
            return
        if self.phase is None:
            self.error("unknown_phase")
        if backend == "cpu":
            self.fallback("cpu_dispatch")
        elif backend not in {"mlx", "metal", "nax", "simdgroup"}:
            self.error("unknown_backend")
        self._counts[(self.phase, *location, codec, backend, path)] += 1
        layer, projection = location
        if codec != self._expected[layer]:
            self.error("expert_codec_mismatch")
        self._seen.setdefault(layer, set()).add(projection)

    def _check_coverage(self):
        if not self._seen:
            self.error("missing_dispatch")
        for i in range(len(self._expected)):
            projections = self._seen.get(i, set())
            if projections not in ({"switch"}, {"gate_up_proj", "down_proj"}):
                self.error("incomplete_dispatch")
        self._seen.clear()
        self._forward_started = False

    def finish(self):
        self._check_coverage()
        for (phase, layer, mode, transient), count in self._selection_counts.items():
            self.result["indexer_selections"].append(
                {
                    "phase": phase,
                    "layer": layer,
                    "mode": mode,
                    "transient": transient,
                    "calls": count,
                }
            )
        for (phase, layer, projection, codec, backend, path), count in self._counts.items():
            self.result["dispatch"].append(
                {
                    "phase": phase,
                    "layer": layer,
                    "projection": projection,
                    "codec": codec,
                    "backend": backend,
                    "path": path,
                    "calls": count,
                }
            )


current_trace: ContextVar[CodecTrace | None] = ContextVar("expert_dispatch", default=None)


def trace_dispatch(source, codec: str, backend: str, path: str):
    if (trace := current_trace.get()) is not None:
        trace.record(source, codec, backend, path)


def engine_trace(engine) -> CodecTrace | None:
    trace = current_trace.get()
    return trace if trace is not None and trace.engine is engine else None


def trace_forward(model, slots: int):
    trace = current_trace.get()
    if trace is not None and trace.engine.model is model:
        trace.wave(trace.phase, slots)


def trace_selection(indexer, cache, *, packed: bool):
    if (trace := current_trace.get()) is not None:
        trace.selection(indexer, cache, packed)

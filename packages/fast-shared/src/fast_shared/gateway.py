"""Unified single-port multi-model gateway daemon & `full-silicon` CLI.

Serves all installed Full Silicon chat/VLM/MoE and embedding models on a single port across:
  - OpenAI API (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`)
  - OpenAI Responses API (`/v1/responses`, `/v1/responses/{id}`)
  - Anthropic Messages API (`/v1/messages`, `/v1/messages/count_tokens`)
  - Native Batch APIs (OpenAI `/v1/files` + `/v1/batches`, Anthropic `/v1/messages/batches`)
  - Ollama REST API (`/`, `/api/version`, `/api/tags`, `/api/ps`, `/api/show`, `/api/chat`,
    `/api/generate`, `/api/embed`, `/api/embeddings`)

Parent process stays pure-Python / zero-MLX (~45 MiB idle): every model runs inside its own
killable `SubprocessIdleEngineManager` worker coordinated by `UmaBudgetCoordinator` (LRU eviction
within macOS safe wired-memory bounds) + `FastWorkerQuiescenceGuard` (prevents mid-benchmark
respawns) + optional `FastWorkerBatchExecutor` (routes async batch chunks through `fast-worker`).
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import importlib.util
import json
import math
import os
from pathlib import Path
import plistlib
import re
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Literal
import urllib.error
import urllib.request

from fast_shared.hw_check import host_phys_memory_bytes
from fast_shared.idle_evict import CapacityExhaustedError, SubprocessIdleEngineManager
from fast_shared.paths import resolve_home_dir
from fast_shared.rolling_server import RollingOpenAIChatAdapter
from fast_shared.runtime_lessons import recommended_safe_wired_limit_bytes
from fast_shared.server import DEFAULT_MAX_BODY_BYTES, UnifiedOpenAIServer
from fast_shared.worker_bridge import (
    BatchChunkTarget,
    BatchExecutorMode,
    FastWorkerBatchExecutor,
    FastWorkerQuiescenceGuard,
)

ModelKind = Literal["chat", "embedding"]
OLLAMA_DEFAULT_PORT = 11434
DEFAULT_GATEWAY_PORT = 8080
DEFAULT_IDLE_UNLOAD_SEC = 300.0


@dataclass(frozen=True)
class ModelSpec:
    """Declarative specification for one model hosted by `UnifiedModelGateway`."""

    model_id: str
    kind: ModelKind
    package: str
    factory: str
    factory_kwargs: dict[str, Any] = field(default_factory=dict)
    aliases: tuple[str, ...] = ()
    approx_ram_gb: float = 4.0
    uses_gpu: bool = True
    family: str = "full-silicon"
    parameter_size: str = "unknown"
    quantization_level: str = "MLX"
    context_length: int = 32768
    embedding_length: int = 0
    capabilities: tuple[str, ...] = ()
    owned_by: str = "local"
    extra_key: str = "fast_chat"
    default_whitespace_flexible: bool | None = None
    package_dir_name: str = ""
    home_env_var: str = ""
    local_weight_relpaths: tuple[str, ...] = ()
    hf_repos: tuple[str, ...] = ()
    batch_profile: str = "gpu"
    batch_require: dict[str, Any] | None = None
    setup_hint: str = ""

    def all_aliases(self) -> tuple[str, ...]:
        out: list[str] = [self.model_id]
        if ":" not in self.model_id:
            out.append(f"{self.model_id}:latest")
        for a in self.aliases:
            if a and a not in out:
                out.append(a)
        return tuple(out)

    def to_ollama_metadata(self) -> dict[str, Any]:
        caps = list(self.capabilities) if self.capabilities else (
            ["embedding"] if self.kind == "embedding" else ["completion", "tools"]
        )
        return {
            "ollama_name": self.model_id if ":" in self.model_id else f"{self.model_id}:latest",
            "family": self.family,
            "families": [self.family],
            "parameter_size": self.parameter_size,
            "quantization_level": self.quantization_level,
            "approx_ram_gb": float(self.approx_ram_gb),
            "size_bytes": int(float(self.approx_ram_gb) * (1024**3)),
            "context_length": int(self.context_length),
            "embedding_length": int(self.embedding_length),
            "capabilities": caps,
        }


BUILTIN_MODEL_CATALOG: tuple[ModelSpec, ...] = (
    ModelSpec(
        model_id="bge-small",
        kind="embedding",
        package="fast_bge_small",
        factory="fast_bge_small.engine:FastBgeSmall",
        factory_kwargs={"default_mode": "hetero", "warmup": False, "auto_prebuilt": True, "local_files_only": True},
        aliases=(
            "fast-bge-small",
            "BAAI/bge-small-en-v1.5",
            "mlx-community/bge-small-en-v1.5-bf16",
        ),
        approx_ram_gb=0.45,
        uses_gpu=True,
        family="bert",
        parameter_size="33M",
        quantization_level="F16",
        context_length=512,
        embedding_length=384,
        capabilities=("embedding",),
        owned_by="BAAI",
        package_dir_name="fast-bge-small",
        home_env_var="FAST_BGE_SMALL_HOME",
        local_weight_relpaths=("artifacts/weights/bge_small_f16.npz",),
        hf_repos=("mikewolfd/bge-small-en-v1.5-coreml-ane",),
        setup_hint="bge-small setup-weights",
    ),
    ModelSpec(
        model_id="embeddinggemma-2",
        kind="embedding",
        package="fast_embeddinggemma_2",
        factory="fast_embeddinggemma_2.engine:FastEmbeddingGemma2",
        factory_kwargs={"default_mode": "hetero", "warmup": False, "auto_prebuilt": True, "local_files_only": True},
        aliases=(
            "emb2",
            "fast-embeddinggemma-2",
            "google/embeddinggemma-2",
            "mlx-community/embeddinggemma-2-bf16",
        ),
        approx_ram_gb=1.20,
        uses_gpu=True,
        family="gemma",
        parameter_size="300M",
        quantization_level="W8A16",
        context_length=2048,
        embedding_length=768,
        capabilities=("embedding",),
        owned_by="google",
        package_dir_name="fast-embeddinggemma-2",
        home_env_var="FAST_EMBEDDINGGEMMA2_HOME",
        local_weight_relpaths=("artifacts/weights/embeddinggemma_2_f16.npz", "artifacts/weights/model_f16.npz"),
        hf_repos=("mikewolfd/embeddinggemma-2-coreml-ane",),
        setup_hint="embeddinggemma-2 setup-weights",
    ),
    ModelSpec(
        model_id="pplx",
        kind="embedding",
        package="fast_pplx",
        factory="fast_pplx.engine:FastPplx",
        factory_kwargs={"mode": "auto", "auto_prebuilt": True, "local_files_only": True},
        aliases=(
            "fast-pplx",
            "pplx-embed",
            "pplx-embed-v2-context-0.6b",
            "perplexity-ai/pplx-embed-v2-context-0.6b",
        ),
        approx_ram_gb=2.40,
        uses_gpu=True,
        family="pplx",
        parameter_size="0.6B",
        quantization_level="F16",
        context_length=32768,
        embedding_length=1024,
        capabilities=("embedding",),
        owned_by="perplexity-ai",
        package_dir_name="fast-pplx",
        home_env_var="FAST_PPLX_HOME",
        local_weight_relpaths=(
            "artifacts/weights/pplx_0_6b_f16.npz",
            "artifacts/weights/model/config.json",
        ),
        hf_repos=("mikewolfd/pplx-embed-v2-context-0.6b-coreml-ane",),
        setup_hint="fast-pplx setup-weights",
    ),
    ModelSpec(
        model_id="gemma4",
        kind="chat",
        package="fast_gemma4",
        factory="fast_gemma4.engine:FastGemma4Engine",
        factory_kwargs={"local_files_only": True, "warmup": False},
        aliases=(
            "fast-gemma4",
            "gemma-4-e2b",
            "gemma4-e2b",
            "google/gemma-4-E2B-it",
            "lmstudio-community/gemma-4-E2B-it-MLX-4bit",
        ),
        approx_ram_gb=4.50,
        uses_gpu=True,
        family="gemma4",
        parameter_size="2B",
        quantization_level="Q4_0",
        context_length=32768,
        capabilities=("completion", "tools", "vision", "thinking"),
        owned_by="google",
        extra_key="fast_gemma4",
        default_whitespace_flexible=None,
        package_dir_name="fast-gemma4",
        home_env_var="FAST_GEMMA4_HOME",
        local_weight_relpaths=("artifacts/hf_model/config.json",),
        hf_repos=("lmstudio-community/gemma-4-E2B-it-MLX-4bit",),
        setup_hint="gemma4 setup-weights",
    ),
    ModelSpec(
        model_id="qwen3",
        kind="chat",
        package="fast_qwen3",
        factory="fast_qwen3.engine:FastQwen3Engine",
        # Materialize lazy MLX weights on their owning thread before request threads use them.
        factory_kwargs={"local_files_only": True, "warmup": True},
        aliases=(
            "fast-qwen3",
            "qwen3.5",
            "qwen3.5-4b",
            "mlx-community/Qwen3.5-4B-OptiQ-4bit",
        ),
        approx_ram_gb=3.50,
        uses_gpu=True,
        family="qwen3",
        parameter_size="4B",
        quantization_level="Q4_0",
        context_length=32768,
        capabilities=("completion", "tools", "vision", "thinking", "insert"),
        owned_by="qwen",
        extra_key="fast_qwen3",
        default_whitespace_flexible=None,
        package_dir_name="fast-qwen3",
        home_env_var="FAST_QWEN3_HOME",
        local_weight_relpaths=("artifacts/hf_model/config.json",),
        hf_repos=("mlx-community/Qwen3.5-4B-OptiQ-4bit",),
        setup_hint="fast-qwen3 setup-weights",
    ),
    ModelSpec(
        model_id="qwen4",
        kind="chat",
        package="fast_qwen4",
        factory="fast_qwen4.engine:FastQwen4Engine",
        factory_kwargs={"local_files_only": True},
        aliases=(
            "fast-qwen4",
            "qwen4-35b",
            "qwen4-35b-a3b",
            "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
        ),
        approx_ram_gb=22.0,
        uses_gpu=True,
        family="qwen4",
        parameter_size="35B",
        quantization_level="Q4_0",
        context_length=32768,
        capabilities=("completion", "tools", "thinking"),
        owned_by="qwen",
        extra_key="fast_qwen4",
        default_whitespace_flexible=None,
        package_dir_name="fast-qwen4",
        home_env_var="FAST_QWEN4_HOME",
        local_weight_relpaths=("artifacts/hf_model/config.json",),
        hf_repos=("mlx-community/Qwen4-35B-A3B-oQ4e-mtp",),
        setup_hint="python scripts/setup_all.py --only qwen4",
    ),
    ModelSpec(
        model_id="gpt-oss",
        kind="chat",
        package="fast_gpt_oss",
        factory="fast_gpt_oss.engine:FastGptOssEngine",
        factory_kwargs={"local_files_only": True, "warmup": False},
        aliases=(
            "fast-gpt-oss",
            "gpt-oss-20b",
            "openai/gpt-oss-20b",
            "mlx-community/gpt-oss-20b-MXFP4-Q8",
            "mlx-community/gpt-oss-20b-MXFP4-Q4",
        ),
        approx_ram_gb=13.0,
        uses_gpu=True,
        family="gpt-oss",
        parameter_size="20B",
        quantization_level="MXFP4",
        context_length=32768,
        capabilities=("completion", "tools", "thinking"),
        owned_by="openai",
        extra_key="fast_gpt_oss",
        default_whitespace_flexible=True,
        package_dir_name="fast-gpt-oss",
        home_env_var="FAST_GPT_OSS_HOME",
        local_weight_relpaths=("artifacts/hf_model/config.json",),
        hf_repos=("mlx-community/gpt-oss-20b-MXFP4-Q8", "mlx-community/gpt-oss-20b-MXFP4-Q4"),
        setup_hint="gpt-oss setup-weights",
    ),
)


@dataclass(frozen=True)
class ModelProbeStatus:
    spec: ModelSpec
    package_installed: bool
    weights_ready: bool
    reason: str

    @property
    def available(self) -> bool:
        return self.package_installed and self.weights_ready


def _hf_hub_cache_roots() -> list[Path]:
    roots: list[Path] = []
    for env_key, suffix in (
        ("HF_HUB_CACHE", ()),
        ("HUGGINGFACE_HUB_CACHE", ()),
        ("HF_HOME", ("hub",)),
    ):
        raw = (os.environ.get(env_key) or "").strip()
        if raw:
            p = Path(raw).expanduser()
            for part in suffix:
                p = p / part
            if p not in roots:
                roots.append(p)
    default_hub = Path.home() / ".cache" / "huggingface" / "hub"
    if default_hub not in roots:
        roots.append(default_hub)
    return roots


def _has_hf_snapshot(repo_id: str) -> bool:
    slug = "models--" + repo_id.replace("/", "--")
    for hub in _hf_hub_cache_roots():
        snaps_dir = hub / slug / "snapshots"
        if not snaps_dir.is_dir():
            continue
        try:
            for snap in snaps_dir.iterdir():
                if not snap.is_dir():
                    continue
                if any((snap / marker).exists() for marker in ("config.json", "weights", "ane_models")):
                    return True
                # Some prebuilt repos contain weights/ or *.npz directly
                for child in snap.iterdir():
                    if child.suffix in (".safetensors", ".npz") or child.name.endswith(".mlmodelc"):
                        return True
        except OSError:
            continue
    return False


def _package_origin_dir(package_name: str) -> Path | None:
    try:
        spec = importlib.util.find_spec(package_name)
    except Exception:
        return None
    if spec is None:
        return None
    locs = getattr(spec, "submodule_search_locations", None)
    if locs:
        return Path(next(iter(locs))).resolve()
    if spec.origin:
        return Path(spec.origin).resolve().parent
    return None


def probe_model_spec(spec: ModelSpec) -> ModelProbeStatus:
    """Check whether `spec`'s package and local weight artifacts exist WITHOUT importing MLX."""
    pkg_dir = _package_origin_dir(spec.package)
    if pkg_dir is None:
        return ModelProbeStatus(
            spec=spec,
            package_installed=False,
            weights_ready=False,
            reason=f"package `{spec.package}` not installed",
        )

    # Custom explicit model_dir in factory_kwargs
    explicit_model_dir = spec.factory_kwargs.get("model_dir")
    if explicit_model_dir:
        p = Path(str(explicit_model_dir)).expanduser()
        if p.exists():
            return ModelProbeStatus(spec=spec, package_installed=True, weights_ready=True, reason="custom model_dir ready")
        return ModelProbeStatus(
            spec=spec,
            package_installed=True,
            weights_ready=False,
            reason="configured model_dir does not exist",
        )

    # Check package artifacts home (worktree-aware, pure stdlib)
    if spec.package_dir_name:
        try:
            home = resolve_home_dir(
                pkg_dir / "__init__.py",
                env_var=(spec.home_env_var or f"FAST_{spec.model_id.upper().replace('-', '_')}_HOME"),
                cache_name=spec.package_dir_name,
                depth_up=3,
                marker_dirs=("artifacts",),
            )
            for rel in spec.local_weight_relpaths:
                if (home / rel).exists():
                    return ModelProbeStatus(
                        spec=spec,
                        package_installed=True,
                        weights_ready=True,
                        reason="local artifacts ready",
                    )
            # Also check artifacts/weights/*.npz or *.safetensors generically
            wdir = home / "artifacts" / "weights"
            if wdir.is_dir():
                for child in wdir.iterdir():
                    if child.suffix in (".npz", ".safetensors"):
                        return ModelProbeStatus(
                            spec=spec,
                            package_installed=True,
                            weights_ready=True,
                            reason="local artifacts/weights ready",
                        )
        except Exception:
            pass

    for repo_id in spec.hf_repos:
        if _has_hf_snapshot(repo_id):
            return ModelProbeStatus(
                spec=spec,
                package_installed=True,
                weights_ready=True,
                reason="HF hub cache ready",
            )

    return ModelProbeStatus(
        spec=spec,
        package_installed=True,
        weights_ready=False,
        reason=f"weights not staged locally (run `{spec.setup_hint or 'scripts/setup_all.py'}`)",
    )


def load_custom_model_specs(config_path: str | Path) -> list[ModelSpec]:
    """Load additional `ModelSpec` entries from a JSON config file (`{\"models\": [...]}` or list)."""
    raw = json.loads(Path(config_path).expanduser().read_text(encoding="utf-8"))
    entries = raw.get("models") if isinstance(raw, Mapping) else raw
    if not isinstance(entries, list):
        raise ValueError("Custom model config must be a JSON list or object with a `models` list")
    specs: list[ModelSpec] = []
    for idx, row in enumerate(entries):
        if not isinstance(row, Mapping):
            raise ValueError(f"Model config entry #{idx} must be an object")
        mid = str(row.get("model_id") or row.get("id") or "").strip()
        kind = str(row.get("kind") or "chat").strip().lower()
        factory = str(row.get("factory") or "").strip()
        if not mid or kind not in ("chat", "embedding") or ":" not in factory:
            raise ValueError(
                f"Model config entry #{idx} requires `model_id`, `kind` (chat|embedding), and `factory` (module:qualname)"
            )
        pkg = str(row.get("package") or factory.split(":", 1)[0].split(".", 1)[0])
        specs.append(
            ModelSpec(
                model_id=mid,
                kind=kind,  # type: ignore[arg-type]
                package=pkg,
                factory=factory,
                factory_kwargs=dict(row.get("factory_kwargs") or {}),
                aliases=tuple(str(a) for a in (row.get("aliases") or ())),
                approx_ram_gb=float(row.get("approx_ram_gb", 4.0)),
                uses_gpu=bool(row.get("uses_gpu", True)),
                family=str(row.get("family") or "full-silicon"),
                parameter_size=str(row.get("parameter_size") or "unknown"),
                quantization_level=str(row.get("quantization_level") or "MLX"),
                context_length=int(row.get("context_length", 32768 if kind == "chat" else 512)),
                embedding_length=int(row.get("embedding_length", 0)),
                capabilities=tuple(str(c) for c in (row.get("capabilities") or ())),
                owned_by=str(row.get("owned_by") or "local"),
                extra_key=str(row.get("extra_key") or "fast_chat"),
                batch_profile=str(row.get("batch_profile") or "gpu"),
                batch_require=(dict(row["batch_require"]) if isinstance(row.get("batch_require"), Mapping) else None),
            )
        )
    return specs


def discover_catalog(
    *,
    specs: Sequence[ModelSpec] = BUILTIN_MODEL_CATALOG,
    selected_models: Sequence[str] | None = None,
    include_unavailable: bool = False,
) -> list[ModelProbeStatus]:
    """Probe `specs` and optionally filter by requested model IDs/aliases and availability."""
    probed = [probe_model_spec(s) for s in specs]
    if selected_models:
        wanted = {m.strip().lower() for m in selected_models if m.strip()}
        filtered: list[ModelProbeStatus] = []
        for st in probed:
            names = {a.lower() for a in st.spec.all_aliases()}
            if names & wanted:
                filtered.append(st)
        probed = filtered
    if not include_unavailable:
        probed = [st for st in probed if st.available]
    return probed


class UmaBudgetCoordinator:
    """Coordinates multiple lazy `SubprocessIdleEngineManager` workers inside a safe UMA ceiling.

    Lock ordering invariant (deadlock-free):
      `UmaBudgetCoordinator._budget_lock` -> `SubprocessIdleEngineManager._cv` (only via non-blocking
      `status()` and `evict_now(wait_if_busy=False)`). Managers release `_cv` before invoking
      `before_spawn_hook`.
    """

    def __init__(
        self,
        *,
        max_uma_bytes: int | None = None,
        max_loaded_models: int | None = None,
        quiescence_guard: FastWorkerQuiescenceGuard | None = None,
    ) -> None:
        if max_uma_bytes is not None:
            self.max_uma_bytes: int = max(256 * 1024 * 1024, int(max_uma_bytes))
        else:
            host_bytes = host_phys_memory_bytes()
            if host_bytes and host_bytes > 0:
                rec = recommended_safe_wired_limit_bytes(host_bytes, host_bytes)
                self.max_uma_bytes = int(rec) if rec > 0 else int(host_bytes * 0.72)
            else:
                self.max_uma_bytes = int(16 * (1024**3))
        self.max_loaded_models: int | None = (
            max(1, int(max_loaded_models)) if max_loaded_models is not None else None
        )
        self.quiescence_guard = quiescence_guard
        self._budget_lock = threading.Lock()
        self._specs: dict[str, ModelSpec] = {}
        self._managers: dict[str, Any] = {}
        self._admitted_spawns: set[str] = set()
        self.lru_evictions_total: int = 0

    def register(self, spec: ModelSpec, manager: Any) -> None:
        with self._budget_lock:
            self._specs[spec.model_id] = spec
            self._managers[spec.model_id] = manager

    @staticmethod
    def _estimate_loaded_bytes(spec: ModelSpec, status: Mapping[str, Any]) -> int:
        wmem = status.get("worker_mem")
        if isinstance(wmem, Mapping):
            pf_mb = wmem.get("phys_footprint_mb") or wmem.get("rss_mb")
            if isinstance(pf_mb, (int, float)) and pf_mb > 0:
                return int(float(pf_mb) * 1024 * 1024)
        return int(max(0.1, float(spec.approx_ram_gb)) * (1024**3))

    def make_before_spawn_hook(self, model_id: str) -> Callable[[Any], None]:
        def _hook(_mgr: Any) -> None:
            self.prepare_for_spawn(model_id)

        return _hook

    def make_after_spawn_hook(self, model_id: str) -> Callable[[Any, bool], None]:
        def _hook(_mgr: Any, _succeeded: bool) -> None:
            self.release_spawn(model_id)

        return _hook

    def release_spawn(self, target_model_id: str) -> None:
        with self._budget_lock:
            self._admitted_spawns.discard(target_model_id)

    def ensure_headroom_for_external_gb(self, needed_gb: float, *, exclude_model_id: str | None = None) -> None:
        """Evict LRU idle resident models before submitting a local GPU `fast-worker` batch job."""
        needed_bytes = int(max(0.1, float(needed_gb)) * (1024**3))
        with self._budget_lock:
            while True:
                loaded_bytes = 0
                idle_victims: list[tuple[float, str, Any]] = []
                for mid, mgr in self._managers.items():
                    if exclude_model_id and mid == exclude_model_id:
                        pass
                    st = mgr.status()
                    state = str(st.get("state") or "UNLOADED").upper()
                    if state != "READY" and mid not in self._admitted_spawns:
                        continue
                    est = self._estimate_loaded_bytes(self._specs[mid], st)
                    loaded_bytes += est
                    if state == "READY" and int(st.get("active_requests", 0) or 0) == 0:
                        last_act = float(st.get("last_activity_epoch", 0.0) or 0.0)
                        idle_victims.append((last_act, mid, mgr))
                if (loaded_bytes + needed_bytes) <= self.max_uma_bytes or not idle_victims:
                    return
                idle_victims.sort(key=lambda t: t[0])
                _, _, victim_mgr = idle_victims[0]
                if victim_mgr.evict_now(wait_if_busy=False):
                    self.lru_evictions_total += 1
                else:
                    return

    def prepare_for_spawn(self, target_model_id: str) -> None:
        """Check `fast-worker` quiescence guard and evict LRU idle models until UMA budget fits."""
        spec = self._specs.get(target_model_id)
        if spec is None:
            return
        if self.quiescence_guard is not None:
            self.quiescence_guard.assert_spawn_allowed(target_model_id, uses_gpu=spec.uses_gpu)

        needed_bytes = int(max(0.1, float(spec.approx_ram_gb)) * (1024**3))

        with self._budget_lock:
            while True:
                loaded_bytes = 0
                loaded_count = 0
                idle_victims: list[tuple[float, str, Any]] = []

                for mid, mgr in self._managers.items():
                    if mid == target_model_id:
                        continue
                    st = mgr.status()
                    state = str(st.get("state") or "UNLOADED").upper()
                    is_admitted = mid in self._admitted_spawns
                    if state != "READY" and not is_admitted:
                        continue
                    other_spec = self._specs[mid]
                    est = self._estimate_loaded_bytes(other_spec, st)
                    loaded_bytes += est
                    loaded_count += 1
                    if state == "READY" and int(st.get("active_requests", 0) or 0) == 0:
                        last_act = float(st.get("last_activity_epoch", 0.0) or 0.0)
                        idle_victims.append((last_act, mid, mgr))

                over_uma = (loaded_count > 0) and ((loaded_bytes + needed_bytes) > self.max_uma_bytes)
                over_slots = (self.max_loaded_models is not None) and ((loaded_count + 1) > self.max_loaded_models)
                if not over_uma and not over_slots:
                    self._admitted_spawns.add(target_model_id)
                    return

                if not idle_victims:
                    used_gb = round(loaded_bytes / (1024**3), 2)
                    need_gb = round(needed_bytes / (1024**3), 2)
                    cap_gb = round(self.max_uma_bytes / (1024**3), 2)
                    raise CapacityExhaustedError(
                        f"Cannot load `{target_model_id}` (~{need_gb} GiB): "
                        f"{loaded_count} active model(s) currently hold ~{used_gb} GiB / {cap_gb} GiB budget "
                        "with no idle model available to evict.",
                        retry_after_sec=5,
                        status_code=429,
                    )

                idle_victims.sort(key=lambda t: t[0])
                _, victim_id, victim_mgr = idle_victims[0]
                evicted = bool(victim_mgr.evict_now(wait_if_busy=False))
                if evicted:
                    self.lru_evictions_total += 1
                else:
                    # Victim became busy concurrently; retry loop to pick next idle victim or fail closed
                    if len(idle_victims) == 1:
                        raise CapacityExhaustedError(
                            f"Cannot load `{target_model_id}`: idle eviction of `{victim_id}` contended with active request.",
                            retry_after_sec=3,
                            status_code=429,
                        )


class UnifiedModelGateway:
    """Single-port multi-model lazy daemon unifying OpenAI, Anthropic, Responses, Batches, and Ollama."""

    def __init__(
        self,
        specs: Sequence[ModelSpec],
        *,
        host: str = "127.0.0.1",
        port: int = DEFAULT_GATEWAY_PORT,
        idle_unload_sec: float | None = DEFAULT_IDLE_UNLOAD_SEC,
        max_uma_bytes: int | None = None,
        max_loaded_models: int | None = None,
        preload_models: Sequence[str] = (),
        allow_downloads: bool = False,
        prefix_disk_dir: str | Path | None = None,
        prefix_disk_budget_mb: int = 2048,
        batch_storage_dir: str | Path | None = None,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
        enable_anthropic: bool = True,
        enable_responses: bool = True,
        enable_batches: bool = True,
        enable_ollama: bool = True,
        batch_executor: BatchExecutorMode = "auto",
        fast_worker_url: str | None = None,
        fast_worker_token_file: str | Path | None = None,
        fast_worker_state_dir: str | Path | None = None,
        respect_fast_worker_quiescence: bool = True,
        block_on_any_gpu_job: bool = False,
        quiescence_guard: FastWorkerQuiescenceGuard | None = None,
        fast_worker_executor: FastWorkerBatchExecutor | None = None,
        include_agx_telemetry: bool = True,
        python_executable: str | None = None,
        default_chat_model: str | None = None,
        default_embedding_model: str | None = None,
        cors_allowed_origins: Sequence[str] | None = None,
    ) -> None:
        if not specs:
            raise ValueError("UnifiedModelGateway requires at least one ModelSpec")

        self.specs: list[ModelSpec] = list(specs)
        self.quiescence_guard = (
            quiescence_guard
            if quiescence_guard is not None
            else FastWorkerQuiescenceGuard(
                enabled=respect_fast_worker_quiescence,
                coordinator_url=fast_worker_url,
                token_file=fast_worker_token_file,
                state_dir=fast_worker_state_dir,
                block_on_any_gpu_job=block_on_any_gpu_job,
            )
        )
        self.coordinator = UmaBudgetCoordinator(
            max_uma_bytes=max_uma_bytes,
            max_loaded_models=max_loaded_models,
            quiescence_guard=self.quiescence_guard,
        )
        self.fast_worker_executor = (
            fast_worker_executor
            if fast_worker_executor is not None
            else FastWorkerBatchExecutor(
                mode=batch_executor,
                coordinator_url=fast_worker_url,
                token_file=fast_worker_token_file,
                state_dir=fast_worker_state_dir,
                python_executable=python_executable,
                before_local_submit_hook=lambda mid, gb: self.coordinator.ensure_headroom_for_external_gb(gb, exclude_model_id=mid),
            )
        )

        self.managers: dict[str, SubprocessIdleEngineManager] = {}
        self.chat_adapters: dict[str, RollingOpenAIChatAdapter] = {}
        self.embedding_engines: dict[str, SubprocessIdleEngineManager] = {}
        self.model_aliases: dict[str, str] = {}
        self.model_metadata: dict[str, dict[str, Any]] = {}
        self.model_batch_targets: dict[str, BatchChunkTarget] = {}

        preload_set = {m.strip().lower() for m in preload_models if m.strip()}
        eff_idle = (float(idle_unload_sec) if (idle_unload_sec is not None and float(idle_unload_sec) > 0.0) else None)

        for spec in self.specs:
            fkw = dict(spec.factory_kwargs)
            if allow_downloads:
                if "local_files_only" in fkw:
                    fkw["local_files_only"] = False
                if "auto_prebuilt" in fkw:
                    fkw["auto_prebuilt"] = True

            sub_disk_dir: str | None = None
            if prefix_disk_dir is not None and spec.kind == "chat":
                root_disk = Path(prefix_disk_dir).expanduser().resolve()
                safe_sub = re.sub(r"[^A-Za-z0-9._-]", "_", spec.model_id).strip("._") or "model"
                cand_disk = (root_disk / safe_sub).resolve()
                if not cand_disk.is_relative_to(root_disk):
                    raise ValueError(f"Unsafe prefix_disk_dir subdir for model_id={spec.model_id!r}")
                sub_disk_dir = str(cand_disk)
                if spec.factory == "fast_qwen4.engine:FastQwen4Engine":
                    # Qwen4 creates its rolling prefix trees lazily, after worker startup.
                    fkw.update(prefix_disk_dir=sub_disk_dir, prefix_disk_budget_mb=prefix_disk_budget_mb)

            mgr = SubprocessIdleEngineManager(
                spec.factory,
                factory_kwargs=fkw,
                idle_unload_sec=eff_idle,
                model_name=spec.model_id,
                dim=(spec.embedding_length if spec.embedding_length > 0 else None),
                max_dim=(spec.embedding_length if spec.embedding_length > 0 else None),
                max_seq_len=spec.context_length,
                preload=False,
                python_executable=python_executable,
                use_rolling_in_worker=(spec.kind == "chat"),
                prefix_disk_dir=sub_disk_dir,
                prefix_disk_budget_mb=prefix_disk_budget_mb,
                before_spawn_hook=self.coordinator.make_before_spawn_hook(spec.model_id),
                after_spawn_hook=self.coordinator.make_after_spawn_hook(spec.model_id),
                supports_multimodal=("vision" in spec.capabilities),
            )
            mgr.supports_infill = "insert" in spec.capabilities
            self.coordinator.register(spec, mgr)
            self.managers[spec.model_id] = mgr
            self.model_metadata[spec.model_id] = spec.to_ollama_metadata()
            self.model_batch_targets[spec.model_id] = BatchChunkTarget(
                factory=spec.factory,
                factory_kwargs=fkw,
                approx_ram_gb=spec.approx_ram_gb,
                profile=spec.batch_profile,
                require=spec.batch_require,
            )
            for alias in spec.all_aliases():
                self.model_aliases[alias] = spec.model_id
                self.model_aliases[alias.lower()] = spec.model_id

            if spec.kind == "chat":
                self.chat_adapters[spec.model_id] = RollingOpenAIChatAdapter(
                    mgr,
                    model_name=spec.model_id,
                    owned_by=spec.owned_by,
                    extra_key=spec.extra_key,
                    default_whitespace_flexible=spec.default_whitespace_flexible,
                    include_agx_telemetry=include_agx_telemetry,
                )
            else:
                self.embedding_engines[spec.model_id] = mgr

        self.server = UnifiedOpenAIServer(
            embedding_engines=self.embedding_engines,
            chat_engines=self.chat_adapters,
            default_embedding_model=default_embedding_model,
            default_chat_model=default_chat_model,
            host=host,
            port=port,
            max_body_bytes=max_body_bytes,
            # Zero MLX in parent daemon: wired/cache limits live strictly inside child workers.
            mlx_cache_limit_mb=None,
            use_wired_limit=False,
            include_agx_telemetry=include_agx_telemetry,
            enable_anthropic=enable_anthropic,
            enable_responses=enable_responses,
            enable_batches=enable_batches,
            enable_ollama=enable_ollama,
            model_aliases=self.model_aliases,
            model_metadata=self.model_metadata,
            batch_storage_dir=batch_storage_dir,
            fast_worker_executor=self.fast_worker_executor,
            model_batch_targets=self.model_batch_targets,
            cors_allowed_origins=cors_allowed_origins,
        )

        # Optional eager preloads (run through UMA coordinator cleanly)
        for spec in self.specs:
            if {a.lower() for a in spec.all_aliases()} & preload_set:
                self.managers[spec.model_id].ensure_loaded()

    @property
    def host(self) -> str:
        return self.server.host

    @property
    def port(self) -> int:
        return self.server.port

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> UnifiedModelGateway:
        self.server.start()
        return self

    def serve_forever(self) -> None:
        self.server.serve_forever()

    def close(self) -> None:
        try:
            self.server.close()
        finally:
            for adapter in self.chat_adapters.values():
                try:
                    adapter.close()
                except Exception:
                    pass
            for mgr in self.managers.values():
                try:
                    mgr.close()
                except Exception:
                    pass

    def __enter__(self) -> UnifiedModelGateway:
        return self.start()

    def __exit__(self, *_: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# CLI (`full-silicon serve|models|ps|evict` and `full-silicon-serve`)
# ---------------------------------------------------------------------------


def _http_client_json(
    url: str,
    *,
    method: str = "GET",
    body: Mapping[str, Any] | None = None,
    timeout_sec: float = 10.0,
) -> tuple[int, dict[str, Any]]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    headers = {"Accept": "application/json", "User-Agent": "full-silicon-cli/0.1"}
    if raw is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=raw, headers=headers, method=method)
    try:
        with opener.open(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return int(resp.status), (dict(data) if isinstance(data, Mapping) else {})
    except urllib.error.HTTPError as exc:
        try:
            data = json.loads(exc.read().decode("utf-8"))
        except Exception:
            data = {"error": str(exc)}
        return int(exc.code), (dict(data) if isinstance(data, Mapping) else {"error": str(data)})


def _cmd_models(args: argparse.Namespace) -> int:
    specs: list[ModelSpec] = list(BUILTIN_MODEL_CATALOG)
    if getattr(args, "config", None):
        specs.extend(load_custom_model_specs(args.config))
    statuses = discover_catalog(specs=specs, include_unavailable=True)
    if args.json:
        rows = [
            {
                "model_id": st.spec.model_id,
                "kind": st.spec.kind,
                "available": st.available,
                "package_installed": st.package_installed,
                "weights_ready": st.weights_ready,
                "approx_ram_gb": st.spec.approx_ram_gb,
                "aliases": list(st.spec.all_aliases()),
                "reason": st.reason,
                "setup_hint": st.spec.setup_hint,
            }
            for st in statuses
        ]
        print(json.dumps({"models": rows}, indent=2))
        return 0

    print(f"{'MODEL':<18} {'KIND':<10} {'STATUS':<12} {'RAM':<8} DETAILS")
    for st in statuses:
        badge = "ready" if st.available else ("missing" if st.package_installed else "uninstalled")
        ram = f"~{st.spec.approx_ram_gb:.1f}GB"
        print(f"{st.spec.model_id:<18} {st.spec.kind:<10} {badge:<12} {ram:<8} {st.reason}")
    return 0


def _cmd_ps(args: argparse.Namespace) -> int:
    port = OLLAMA_DEFAULT_PORT if args.ollama_port else int(args.port)
    base = (args.url or f"http://{args.host}:{port}").rstrip("/")
    try:
        st_code, payload = _http_client_json(f"{base}/api/ps", method="GET")
    except Exception as exc:
        print(f"Error connecting to {base}: {exc}", file=sys.stderr)
        return 1
    if st_code != 200:
        print(json.dumps(payload, indent=2), file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    models = payload.get("models") or []
    if not models:
        print(f"No models currently loaded on {base}.")
        return 0
    print(f"{'NAME':<24} {'VRAM':<10} {'CTX':<8} EXPIRES")
    for m in models:
        vram_gb = float(m.get("size_vram", 0) or 0) / (1024**3)
        print(f"{str(m.get('name', '')):<24} {vram_gb:>6.2f} GB  {int(m.get('context_length', 0)):<8} {m.get('expires_at', '')}")
    return 0


def _cmd_evict(args: argparse.Namespace) -> int:
    port = OLLAMA_DEFAULT_PORT if args.ollama_port else int(args.port)
    base = (args.url or f"http://{args.host}:{port}").rstrip("/")
    body: dict[str, Any] = {"model": args.model} if args.model else {}
    try:
        st_code, payload = _http_client_json(f"{base}/v1/lifecycle/evict", method="POST", body=body)
    except Exception as exc:
        print(f"Error connecting to {base}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(payload, indent=2))
    return 0 if st_code == 200 else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    specs: list[ModelSpec] = list(BUILTIN_MODEL_CATALOG)
    if getattr(args, "config", None):
        specs.extend(load_custom_model_specs(args.config))
    selected = [m.strip() for m in args.models.split(",") if m.strip()] if getattr(args, "models", None) else None
    statuses = discover_catalog(
        specs=specs,
        selected_models=selected,
        include_unavailable=bool(getattr(args, "allow_downloads", False)),
    )
    if not statuses:
        print(
            "No locally staged Full Silicon models found. Run `full-silicon models` to see status "
            "or `scripts/setup_all.py` to stage weights (or pass `--allow-downloads`).",
            file=sys.stderr,
        )
        return 2

    port = OLLAMA_DEFAULT_PORT if getattr(args, "ollama_port", False) else int(args.port)
    max_uma_bytes = (
        int(float(args.max_loaded_gb) * (1024**3))
        if getattr(args, "max_loaded_gb", None) is not None
        else None
    )
    preload = [m.strip() for m in args.preload.split(",") if m.strip()] if getattr(args, "preload", None) else []

    cors_origins: tuple[str, ...] | None
    if getattr(args, "no_cors", False):
        cors_origins = ()
    elif getattr(args, "cors_origin", None):
        cors_origins = tuple(str(x) for x in args.cors_origin)
    else:
        cors_origins = None

    gw = UnifiedModelGateway(
        [st.spec for st in statuses],
        host=args.host,
        port=port,
        idle_unload_sec=args.idle_unload_sec,
        max_uma_bytes=max_uma_bytes,
        max_loaded_models=args.max_loaded_models,
        preload_models=preload,
        allow_downloads=bool(args.allow_downloads),
        prefix_disk_dir=args.prefix_disk_dir,
        prefix_disk_budget_mb=args.prefix_disk_budget_mb,
        batch_storage_dir=args.batch_storage_dir,
        enable_anthropic=(not args.no_anthropic),
        enable_responses=(not args.no_responses),
        enable_batches=(not args.no_batches),
        enable_ollama=(not args.no_ollama),
        batch_executor=args.batch_executor,
        fast_worker_url=args.fast_worker_url,
        fast_worker_token_file=args.fast_worker_token_file,
        fast_worker_state_dir=args.fast_worker_state_dir,
        respect_fast_worker_quiescence=(not args.no_fast_worker_guard),
        block_on_any_gpu_job=bool(args.block_on_any_gpu_job),
        cors_allowed_origins=cors_origins,
    )

    chat_ids = list(gw.chat_adapters.keys())
    emb_ids = list(gw.embedding_engines.keys())
    budget_gb = gw.coordinator.max_uma_bytes / (1024**3)
    protocols = [
        p
        for p, on in (
            ("openai", True),
            ("responses", not args.no_responses),
            ("anthropic", not args.no_anthropic),
            ("batches", not args.no_batches),
            ("ollama", not args.no_ollama),
        )
        if on
    ]
    print(
        f"Full Silicon unified server listening on {gw.url}\n"
        f"  protocols:      {', '.join(protocols)}\n"
        f"  chat models:    {', '.join(chat_ids) or '(none)'}\n"
        f"  embed models:   {', '.join(emb_ids) or '(none)'}\n"
        f"  uma budget:     {budget_gb:.1f} GiB (idle_unload_sec={args.idle_unload_sec:g})\n"
        f"  fast-worker:    batch_executor={args.batch_executor}, quiescence_guard={not args.no_fast_worker_guard}",
        flush=True,
    )

    prev_sigterm: Any = None
    installed_sigterm = False
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
        def _on_sigterm(_signum: int, _frame: Any) -> None:
            raise KeyboardInterrupt

        prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
        installed_sigterm = True

    try:
        gw.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if installed_sigterm:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except Exception:
                pass
        gw.close()
    return 0


def _add_serve_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=DEFAULT_GATEWAY_PORT, help="Bind port (default: 8080)")
    p.add_argument("--ollama-port", action="store_true", help="Bind standard Ollama port 11434")
    p.add_argument("--models", default=None, help="Comma-separated model IDs/aliases to serve (default: all ready)")
    p.add_argument("--config", default=None, help="Optional JSON file defining extra ModelSpec entries")
    p.add_argument("--preload", default=None, help="Comma-separated model IDs to warm eagerly at startup")
    p.add_argument(
        "--idle-unload-sec",
        type=float,
        default=DEFAULT_IDLE_UNLOAD_SEC,
        help="Auto-evict idle model subprocesses after N seconds (default: 300; 0 disables)",
    )
    p.add_argument("--max-loaded-gb", type=float, default=None, help="Override cross-model UMA ceiling in GiB")
    p.add_argument("--max-loaded-models", type=int, default=None, help="Optional max simultaneously loaded models")
    p.add_argument("--allow-downloads", action="store_true", help="Allow lazy workers to fetch missing HF weights")
    p.add_argument("--prefix-disk-dir", default=None, help="Optional L2 PrefixDiskStore root directory")
    p.add_argument("--prefix-disk-budget-mb", type=int, default=2048, help="Per-model PrefixDiskStore budget in MiB")
    p.add_argument("--batch-storage-dir", default=None, help="Optional persistent directory for /v1/files & batches")
    p.add_argument(
        "--batch-executor",
        choices=("auto", "fast-worker", "local"),
        default="auto",
        help="Async batch execution backend: auto (use running fast-worker if available), fast-worker, or local",
    )
    p.add_argument("--fast-worker-url", default=None, help="Optional fast-worker coordinator URL")
    p.add_argument("--fast-worker-token-file", default=None, help="Optional fast-worker bearer token file")
    p.add_argument("--fast-worker-state-dir", default=None, help="Optional fast-worker state directory")
    p.add_argument(
        "--no-fast-worker-guard",
        action="store_true",
        help="Disable read-only guard blocking GPU spawns during strict fast-worker benchmarks",
    )
    p.add_argument(
        "--block-on-any-gpu-job",
        action="store_true",
        help="Also block GPU model spawns while any non-strict fast-worker GPU job is active",
    )
    p.add_argument("--no-ollama", action="store_true", help="Disable Ollama /api/* endpoints")
    p.add_argument("--no-anthropic", action="store_true", help="Disable Anthropic /v1/messages endpoints")
    p.add_argument("--no-responses", action="store_true", help="Disable OpenAI /v1/responses endpoints")
    p.add_argument("--no-batches", action="store_true", help="Disable OpenAI /v1/batches & Anthropic batch endpoints")
    p.add_argument(
        "--cors-origin",
        action="append",
        default=None,
        help="Explicit CORS allowed origin (repeatable; '*' allows any origin; default allows loopback + local apps)",
    )
    p.add_argument("--no-cors", action="store_true", help="Disable CORS headers completely")


DEFAULT_LAUNCHD_LABEL = "com.full-silicon.gateway"
_SAFE_LAUNCHD_LABEL_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def _validate_launchd_label(label: str) -> str:
    clean = str(label or "").strip()
    if not clean or clean in (".", "..") or ".." in clean or not _SAFE_LAUNCHD_LABEL_RE.match(clean):
        raise ValueError(f"Invalid launchd label: {label!r}")
    return clean


def default_gateway_state_dir() -> Path:
    xdg = (os.environ.get("XDG_STATE_HOME") or "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".local" / "state")
    return base / "full-silicon"


def default_launchd_plist_path(label: str = DEFAULT_LAUNCHD_LABEL) -> Path:
    safe_label = _validate_launchd_label(label)
    return Path.home() / "Library" / "LaunchAgents" / f"{safe_label}.plist"


def render_gateway_launchd_plist(
    *,
    program_args: Sequence[str],
    state_dir: Path,
    label: str = DEFAULT_LAUNCHD_LABEL,
    working_dir: Path | None = None,
) -> bytes:
    """Render a valid macOS LaunchAgent XML plist for `full-silicon serve`."""
    log_path = str(state_dir / "gateway.log")
    env_vars: dict[str, str] = {
        "TMPDIR": "/private/tmp",
        "NO_PROXY": "127.0.0.1,localhost",
        "PYTHONUNBUFFERED": "1",
    }
    cur_path = os.environ.get("PATH")
    if cur_path:
        env_vars["PATH"] = cur_path
    plist_obj: dict[str, Any] = {
        "Label": str(label),
        "ProgramArguments": [str(a) for a in program_args],
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "StandardOutPath": log_path,
        "StandardErrorPath": log_path,
        "EnvironmentVariables": env_vars,
    }
    if working_dir is not None:
        plist_obj["WorkingDirectory"] = str(working_dir)
    return plistlib.dumps(plist_obj, fmt=plistlib.FMT_XML, sort_keys=True)


def _cmd_install_service(args: argparse.Namespace) -> int:
    label = _validate_launchd_label(str(args.label or DEFAULT_LAUNCHD_LABEL))
    state_dir = (
        Path(args.state_dir).expanduser().resolve()
        if getattr(args, "state_dir", None)
        else default_gateway_state_dir()
    )
    plist_target = (
        Path(args.output).expanduser().resolve()
        if getattr(args, "output", None)
        else default_launchd_plist_path(label)
    )

    if getattr(args, "uninstall", False):
        if sys.platform == "darwin":
            uid = os.getuid()
            subprocess.run(
                ["launchctl", "bootout", f"gui/{uid}/{label}"],
                capture_output=True,
                text=True,
                check=False,
            )
        if plist_target.exists():
            plist_target.unlink()
            print(f"Removed LaunchAgent plist: {plist_target}")
        else:
            print(f"No plist found at {plist_target}")
        return 0

    # Keep symlinked `.venv/bin/python` intact — NEVER call realpath(), which strips pyvenv.cfg!
    python_exe = os.path.abspath(sys.executable)
    prog_args: list[str] = [python_exe, "-m", "fast_shared.gateway", "serve", "--host", str(args.host)]
    if getattr(args, "ollama_port", False):
        prog_args.append("--ollama-port")
    else:
        prog_args.extend(["--port", str(args.port)])
    if getattr(args, "models", None):
        prog_args.extend(["--models", str(args.models)])
    if getattr(args, "config", None):
        prog_args.extend(["--config", str(Path(args.config).expanduser().resolve())])
    if getattr(args, "preload", None):
        prog_args.extend(["--preload", str(args.preload)])
    prog_args.extend(["--idle-unload-sec", str(args.idle_unload_sec)])
    if getattr(args, "max_loaded_gb", None) is not None:
        prog_args.extend(["--max-loaded-gb", str(args.max_loaded_gb)])
    if getattr(args, "max_loaded_models", None) is not None:
        prog_args.extend(["--max-loaded-models", str(args.max_loaded_models)])
    if getattr(args, "allow_downloads", False):
        prog_args.append("--allow-downloads")
    if getattr(args, "prefix_disk_dir", None):
        prog_args.extend(["--prefix-disk-dir", str(Path(args.prefix_disk_dir).expanduser().resolve())])
        prog_args.extend(["--prefix-disk-budget-mb", str(args.prefix_disk_budget_mb)])
    if getattr(args, "batch_storage_dir", None):
        prog_args.extend(["--batch-storage-dir", str(Path(args.batch_storage_dir).expanduser().resolve())])
    prog_args.extend(["--batch-executor", str(args.batch_executor)])
    if getattr(args, "fast_worker_url", None):
        prog_args.extend(["--fast-worker-url", str(args.fast_worker_url)])
    if getattr(args, "fast_worker_token_file", None):
        prog_args.extend(["--fast-worker-token-file", str(Path(args.fast_worker_token_file).expanduser().resolve())])
    if getattr(args, "fast_worker_state_dir", None):
        prog_args.extend(["--fast-worker-state-dir", str(Path(args.fast_worker_state_dir).expanduser().resolve())])
    if getattr(args, "no_fast_worker_guard", False):
        prog_args.append("--no-fast-worker-guard")
    if getattr(args, "block_on_any_gpu_job", False):
        prog_args.append("--block-on-any-gpu-job")
    if getattr(args, "no_ollama", False):
        prog_args.append("--no-ollama")
    if getattr(args, "no_anthropic", False):
        prog_args.append("--no-anthropic")
    if getattr(args, "no_responses", False):
        prog_args.append("--no-responses")
    if getattr(args, "no_batches", False):
        prog_args.append("--no-batches")
    if getattr(args, "no_cors", False):
        prog_args.append("--no-cors")
    else:
        for orig in getattr(args, "cors_origin", None) or ():
            prog_args.extend(["--cors-origin", str(orig)])

    plist_bytes = render_gateway_launchd_plist(
        program_args=prog_args,
        state_dir=state_dir,
        label=label,
        working_dir=Path.cwd(),
    )

    should_write = bool(args.output or args.install or args.load)
    if not should_write:
        sys.stdout.write(plist_bytes.decode("utf-8"))
        return 0

    state_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
    plist_target.parent.mkdir(parents=True, exist_ok=True)
    tmp = plist_target.with_suffix(plist_target.suffix + ".tmp")
    tmp.write_bytes(plist_bytes)
    os.chmod(tmp, 0o644)
    os.replace(tmp, plist_target)
    print(f"Wrote LaunchAgent plist: {plist_target}")

    if getattr(args, "load", False):
        if sys.platform != "darwin":
            print("Error: --load is only supported on macOS launchd", file=sys.stderr)
            return 1
        uid = os.getuid()
        subprocess.run(["launchctl", "bootout", f"gui/{uid}/{label}"], capture_output=True, text=True, check=False)
        res = subprocess.run(
            ["launchctl", "bootstrap", f"gui/{uid}", str(plist_target)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            print(f"Error: launchctl bootstrap failed ({res.returncode}): {res.stderr.strip()}", file=sys.stderr)
            return 1
        print(f"Loaded LaunchAgent: gui/{uid}/{label}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="full-silicon",
        description="Full Silicon unified multi-model server (OpenAI, Responses, Anthropic, Batches, Ollama)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_srv = sub.add_parser("serve", help="Start the unified multi-model HTTP server")
    _add_serve_args(p_srv)
    p_srv.set_defaults(func=_cmd_serve)

    p_models = sub.add_parser("models", aliases=["list"], help="List discovered local models and readiness")
    p_models.add_argument("--config", default=None, help="Optional JSON file defining extra ModelSpec entries")
    p_models.add_argument("--json", action="store_true", help="Output JSON")
    p_models.set_defaults(func=_cmd_models)

    p_ps = sub.add_parser("ps", help="Show currently loaded models on a running gateway")
    p_ps.add_argument("--url", default=None)
    p_ps.add_argument("--host", default="127.0.0.1")
    p_ps.add_argument("--port", type=int, default=DEFAULT_GATEWAY_PORT)
    p_ps.add_argument("--ollama-port", action="store_true")
    p_ps.add_argument("--json", action="store_true")
    p_ps.set_defaults(func=_cmd_ps)

    p_evict = sub.add_parser("evict", help="Evict loaded model subprocess(es) to reclaim UMA immediately")
    p_evict.add_argument("--model", default=None, help="Optional model ID/alias (default: evict all)")
    p_evict.add_argument("--url", default=None)
    p_evict.add_argument("--host", default="127.0.0.1")
    p_evict.add_argument("--port", type=int, default=DEFAULT_GATEWAY_PORT)
    p_evict.add_argument("--ollama-port", action="store_true")
    p_evict.set_defaults(func=_cmd_evict)

    p_inst = sub.add_parser("install-service", help="Generate or install a macOS launchd LaunchAgent for full-silicon serve")
    _add_serve_args(p_inst)
    p_inst.add_argument("--label", default=DEFAULT_LAUNCHD_LABEL, help=f"launchd label (default: {DEFAULT_LAUNCHD_LABEL})")
    p_inst.add_argument("--state-dir", default=None, help="Directory for gateway.log (default: $HOME/.local/state/full-silicon)")
    p_inst.add_argument("--output", default=None, help="Write plist to explicit path (instead of stdout)")
    p_inst.add_argument("--install", action="store_true", help="Write plist into $HOME/Library/LaunchAgents")
    p_inst.add_argument("--load", action="store_true", help="Write plist and load via launchctl bootstrap")
    p_inst.add_argument("--uninstall", action="store_true", help="Unload and delete installed LaunchAgent plist")
    p_inst.set_defaults(func=_cmd_install_service)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


def main_serve(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="full-silicon-serve",
        description="Start the Full Silicon unified multi-model HTTP server",
    )
    _add_serve_args(parser)
    args = parser.parse_args(argv)
    return int(_cmd_serve(args))


__all__ = [
    "BUILTIN_MODEL_CATALOG",
    "DEFAULT_GATEWAY_PORT",
    "DEFAULT_IDLE_UNLOAD_SEC",
    "DEFAULT_LAUNCHD_LABEL",
    "ModelKind",
    "ModelProbeStatus",
    "ModelSpec",
    "OLLAMA_DEFAULT_PORT",
    "UmaBudgetCoordinator",
    "UnifiedModelGateway",
    "build_parser",
    "default_gateway_state_dir",
    "default_launchd_plist_path",
    "discover_catalog",
    "load_custom_model_specs",
    "main",
    "main_serve",
    "probe_model_spec",
    "render_gateway_launchd_plist",
]


if __name__ == "__main__":
    raise SystemExit(main())

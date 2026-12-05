"""Local and Hugging Face checkpoint paths, without importing a model runtime."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re

from fast_shared.hf import resolve_hf_model_dir
from fast_shared.paths import resolve_home_dir

DEFAULT_HF_REPO = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
MODEL_PRESETS = {
    preset: f"mlx-community/Qwen4-35B-A3B-{preset}-mtp"
    for preset in ("oQ4e", "oQ3e", "oQ6e", "oQ8e")
}
_PRESET_ALIASES = {preset.lower(): repo for preset, repo in MODEL_PRESETS.items()}
_HF_REPO = re.compile(r"[\w.-]+/[\w.-]+")
_SPLIT_SHARD = re.compile(r".+-\d+-of-\d+\.safetensors")


def resolve_preset_repo(model_or_preset: str | None) -> str:
    key = (model_or_preset or "").strip()
    return _PRESET_ALIASES.get(key.lower(), key or DEFAULT_HF_REPO)


def is_complete_snapshot(path: str | Path) -> bool:
    """Check that the tokenizer assets and all indexed weight shards are present."""
    path = Path(path)
    if not all(
        (path / name).is_file()
        for name in ("config.json", "tiktoken.model", "tokenizer_config.json")
    ):
        return False
    indices = list(path.glob("*.safetensors.index.json"))
    if not indices:
        return any(
            shard.is_file() and not _SPLIT_SHARD.fullmatch(shard.name)
            for shard in path.glob("*.safetensors")
        )
    for index in indices:
        try:
            weights = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            if not isinstance(weights, dict) or not weights:
                return False
            shards = set(weights.values())
        except (OSError, ValueError, KeyError, TypeError):
            return False
        for shard in shards:
            if not isinstance(shard, str):
                return False
            rel = Path(shard)
            if (
                rel.is_absolute()
                or ".." in rel.parts
                or rel.suffix != ".safetensors"
                or not (path / rel).is_file()
            ):
                return False
    return True


def resolve_ple_path(ple_path: str | Path | None = None) -> Path | None:
    """Resolve an optional row-packed file, upstream shard, or shard directory.

    Leave layout and dtype checks to the PLE weight loader.
    """
    raw = ple_path if ple_path is not None else os.environ.get("FAST_QWEN4_PLE_PATH")
    if raw is None or raw == "":
        return None
    path = Path(raw).expanduser().resolve()
    if not (path.is_file() or path.is_dir()):
        raise FileNotFoundError(f"PLE override does not exist: {path}")
    return path


@dataclass(frozen=True)
class Qwen4Paths:
    home: Path

    @property
    def artifacts_dir(self) -> Path:
        return self.home / "artifacts"

    @property
    def vocab_dir(self) -> Path:
        return self.artifacts_dir / "vocab"

    is_complete_snapshot = staticmethod(is_complete_snapshot)
    resolve_ple_path = staticmethod(resolve_ple_path)

    def resolve_model_dir(
        self,
        model_dir: str | Path | None = None,
        *,
        repo_id: str | None = None,
        local_files_only: bool = True,
    ) -> Path:
        """Resolve a local directory, a preset, or a Hugging Face repo."""
        raw = (
            model_dir
            if model_dir is not None
            else os.environ.get("FAST_QWEN4_MODEL_DIR")
        )
        repo = resolve_preset_repo(repo_id)
        if isinstance(raw, str):
            raw = raw.strip()
        if raw:
            candidate = Path(raw).expanduser()
            if (
                isinstance(raw, Path)
                or candidate.exists()
                or (raw.lower() not in _PRESET_ALIASES and not _HF_REPO.fullmatch(raw))
            ):
                path = candidate.resolve()
                source = "local model directory"
            else:
                repo = resolve_preset_repo(raw)
                path = resolve_hf_model_dir(
                    None, repo, local_files_only=local_files_only
                )
                source = repo
        else:
            local = self.artifacts_dir / "hf_model"
            if repo == DEFAULT_HF_REPO and is_complete_snapshot(local):
                return local.resolve()
            path = resolve_hf_model_dir(None, repo, local_files_only=local_files_only)
            source = repo
        if not is_complete_snapshot(path):
            raise FileNotFoundError(
                f"Incomplete Qwen4 snapshot for {source} at {path}; "
                "expected config.json, tiktoken.model, tokenizer_config.json, and weights"
            )
        return path.resolve()


def resolve_paths(home: str | Path | None = None) -> Qwen4Paths:
    return Qwen4Paths(
        resolve_home_dir(
            __file__,
            env_var="FAST_QWEN4_HOME",
            cache_name="fast-qwen4",
            home=home,
            marker_dirs=("artifacts",),
        )
    )

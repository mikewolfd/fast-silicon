"""Pinned, pointwise Skywork preference scoring for Apple Silicon."""
from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence

from ._common import runtime_fingerprint, softmax_vec
from ._determinism_cases import REWARD_DIGEST
from .calibration import CalibrationProfile
from .genrm import GenRMBestOfKResult

MODEL_ID = "Skywork/Skywork-Reward-V2-Qwen3-1.7B"
_REVISION = "e51ea3e08fb81326c3b812a7ff0cb9cee83e59cc"
_CACHE_KEY = f"skywork-reward-1.7b-{_REVISION}"
_MAX_TOKENS = 4096
_FILES = {
    "model.safetensors": (3441189792, "117da8e3a6c3e9c9b9b66e74d69373b8f186e7fe27be2d64e0bb18510c9a07d9"),
    "tokenizer.json": (11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
    "vocab.json": (2776833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
    "merges.txt": (1671853, "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"),
    "tokenizer_config.json": (5405, "d3e08cbc53421cc90a07d40da21fbac9a912f5ffa3f08263afd04f06105b0e6f"),
    "chat_template.jinja": (4168, "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"),
    "config.json": (846, "106d39725452746837071561f56464fd3f1d9a5a1e0ae926de02e6a0a4fa9b11"),
    "added_tokens.json": (707, "c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680"),
    "special_tokens_map.json": (500, "45dfef44807b97f5a7f20148bc9d55e593fbf6890393b1f8b7367fb36a2b853d"),
}


def resolve_reward_model(*, cache_dir: str | Path | None = None, local_files_only: bool = False) -> Path:
    """Stage only the files from the pinned, public Apache-2.0 snapshot."""
    from fast_shared.outcome_eval.hub_loader import download_pinned_file, resolve_cache_dir

    cache = resolve_cache_dir(cache_dir)
    root = cache / _CACHE_KEY
    if not local_files_only:
        cache.mkdir(parents=True, exist_ok=True)
        missing = sum(size for name, (size, _) in _FILES.items() if not (root / name).is_file())
        if missing > shutil.disk_usage(cache).free:
            raise OSError(f"Need at least {missing:,} bytes free to stage the Apache-2.0 Skywork checkpoint")
    info = {
        "repo_id": MODEL_ID, "revision": _REVISION, "license": "Apache-2.0",
        "pinned_files": {name: {"sha256": digest} for name, (_, digest) in _FILES.items()},
    }
    for name in _FILES:
        download_pinned_file(
            _CACHE_KEY, name, lock={"datasets": {_CACHE_KEY: info}}, cache_dir=cache,
            local_files_only=local_files_only, repo_type="model",
        )
    return root


def load_reward_profile(path: str | Path | None = None) -> CalibrationProfile:
    """Load the supplied profile or the fitted base-M5 preference rule."""
    if path is not None:
        return CalibrationProfile.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
    fingerprint = {
        "model_id": MODEL_ID, "model_revision": _REVISION, "backend": "mlx-lm",
        "batch_size": 1, "head_dtype": "float32", "max_tokens": _MAX_TOKENS,
        "template_digest": _FILES["chat_template.jinja"][1], "mlx_lm_version": "0.32.2",
        "transformers_version": "5.24.1", "macos_build": "26B131",
        "mlx_version": "0.32.5", "chip_family": "M5",
        "mlx_enable_tf32": True, "mlx_metal_no_nax": False,
    }
    return CalibrationProfile(
        MODEL_ID, "rewardbench2", "temperature",
        lead_noise_band=1.9073486328125e-06, confidence_margin=1.7237801551818845,
        behaviour_digest=REWARD_DIGEST,
        fingerprint=fingerprint,
        verified_on=tuple({"mlx_version": v, "chip_family": "M5"} for v in ("0.32.5", "0.32.4")),
        fit_record={
            "dataset": "RewardBench-2", "split": "RewardBench-2 tier-1", "n": 250,
            "ids_sha256": "e8de7b31c9971d46d0c39fa11701662cfcdabf3ff496d1d0dd940d0aa5715599",
            "date": "2026-11-30", "coverage": 142 / 250, "accuracy_on_answered": 128 / 142, "flips": 0,
        },
    )


@dataclass(frozen=True)
class RewardModelResult(GenRMBestOfKResult):
    """Best-of-k compatibility fields, plus raw scores and the emitted verdict."""

    scores: tuple[float, ...] = ()
    verdict: str | int = "uncertain"
    token_counts: tuple[int, ...] = ()
    fingerprint: Mapping[str, object] | None = None
    setup_action: str | None = None


def _load_pointwise(model_dir: Path):
    try:
        import mlx.core as mx
        from mlx_lm.utils import load_model
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError("Install the fast-decision-models[reward] extra to score with Skywork.") from exc

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    model, _ = load_model(model_dir, lazy=False, strict=False)
    head = mx.load(str(model_dir / "model.safetensors"))["score.weight"].astype(mx.float32)
    mx.eval(head)

    def score_one(prompt: str, candidate: str) -> tuple[float, int]:
        messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": candidate}]
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
        if isinstance(ids, Mapping) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        ids = ids[:_MAX_TOKENS]
        hidden = model.model(mx.array([ids], dtype=mx.int32))
        score = mx.matmul(hidden[:, -1, :].astype(mx.float32), head.T)
        return float(score.item()), len(ids)

    return score_one, tokenizer.chat_template, str(head.dtype).removeprefix("mlx.core.")


class RewardModelScorer:
    """Score each candidate alone, then apply a fitted lead band and confidence margin."""

    def __init__(
        self, *, model_dir: str | Path | None = None, local_files_only: bool = False,
        profile: CalibrationProfile | None = None, cache_dir: str | Path | None = None,
    ) -> None:
        self.model_dir = Path(model_dir).expanduser() if model_dir is not None else None
        self.cache_dir = cache_dir
        self.local_files_only = local_files_only
        self.profile = load_reward_profile() if profile is None else profile
        self._score_one = None
        self._fingerprint: dict[str, object] | None = None

    def _load(self) -> Path:
        from fast_shared.outcome_eval.hub_loader import compute_file_sha256

        if find_spec("mlx_lm") is None:
            raise ImportError("Install the fast-decision-models[reward] extra to score with Skywork.")
        model_dir = self.model_dir
        if model_dir is None:
            model_dir = resolve_reward_model(cache_dir=self.cache_dir, local_files_only=self.local_files_only)
            pinned = True
        else:
            pinned = all((model_dir / name).is_file() and compute_file_sha256(model_dir / name) == digest
                         for name, (_, digest) in _FILES.items())
        score_one, template, head_dtype = _load_pointwise(model_dir)
        self._fingerprint = runtime_fingerprint(
            model_id=MODEL_ID if pinned else "local-reward-model",
            model_revision=_REVISION if pinned else "unverified",
            backend="mlx-lm", batch_size=1, template=template, head_dtype=head_dtype, max_tokens=_MAX_TOKENS,
            mlx_lm_version=version("mlx-lm"), transformers_version=version("transformers"),
        )
        self._score_one = score_one
        return model_dir

    def score_best_of_k(
        self, items: Sequence[Mapping[str, Any] | tuple[str, Sequence[str]]], *, behaviour_digest: str | None = None,
    ) -> list[RewardModelResult]:
        if not items:
            return []
        cases = []
        for item in items:
            prompt, candidates = (item["prompt"], item["candidates"]) if isinstance(item, Mapping) else item
            if isinstance(candidates, str) or not 2 <= len(candidates) <= 8:
                raise ValueError("Each preference decision requires 2 to 8 candidates.")
            cases.append((prompt, candidates))

        if self._score_one is None:
            self._load()
        assert self._score_one is not None
        results = []
        for prompt, candidates in cases:
            scores, lengths = zip(*(self._score_one(prompt, candidate) for candidate in candidates), strict=True)
            observed = dict(self._fingerprint or {})
            decision = self.profile.decide_pick(scores, fingerprint=observed, behaviour_digest=behaviour_digest)
            first, second, *_ = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
            probs = tuple(softmax_vec(scores, 1.0))
            action = decision.refit_command
            if (decision.reason not in (None, "noise_band", "confidence_margin", "tie") and not action
                    and self.profile._setup_evidence(observed, behaviour_digest)[0] is not None):
                action = "Restore the recorded Skywork setup or supply a profile verified for this setup."
            results.append(RewardModelResult(
                best_idx=first, probs=probs, margin_top1_top2=probs[first] - probs[second],
                decision_margin=scores[first] - scores[second], abstain=decision.verdict == "uncertain",
                abstain_reason=decision.reason, scores=scores, verdict=decision.verdict,
                token_counts=lengths, fingerprint=observed, setup_action=action,
            ))
        return results

    def close(self) -> None:
        self._score_one = None
        self._fingerprint = None

    def __enter__(self) -> RewardModelScorer:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

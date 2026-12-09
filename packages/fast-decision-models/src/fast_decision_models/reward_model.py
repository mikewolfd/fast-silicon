"""Pinned, pointwise Skywork preference scoring for Apple Silicon."""
from __future__ import annotations

from contextlib import nullcontext
import copy
from dataclasses import dataclass
from importlib.metadata import version
from importlib.util import find_spec
import json
import logging
from pathlib import Path
import shutil
import struct
import sys
from typing import Any, Mapping, Sequence

import numpy as np

from ._common import acquire_hw_lock, runtime_fingerprint, softmax_vec
from ._determinism_cases import REWARD_DIGEST
from .calibration import CalibrationProfile
from .genrm import GenRMBestOfKResult, truncate_balanced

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
        refit_command="decision-models refit --backend reward-model --fit-file FIT.jsonl --output PROFILE.json",
        fit_record={
            "dataset": "RewardBench-2", "split": "RewardBench-2 tier-1", "n": 250,
            "ids_sha256": "e8de7b31c9971d46d0c39fa11701662cfcdabf3ff496d1d0dd940d0aa5715599",
            "date": "2026-11-30", "coverage": 142 / 250, "accuracy_on_answered": 128 / 142, "flips": 0,
            "reference_fp32_max_score_diff": 0.26233, "reference_fp32_max_lead_diff": 0.149,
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


def _read_safetensors_tensor(path: Path, key: str) -> np.ndarray:
    """Read a single tensor from a `.safetensors` archive via header seek without mapping all weights."""
    with path.open("rb") as stream:
        hdr_len_bytes = stream.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        header = json.loads(stream.read(hdr_len).decode("utf-8"))
        if key not in header:
            raise KeyError(f"Tensor {key!r} not found in {path}")
        meta = header[key]
        dtype_name = str(meta["dtype"])
        shape = tuple(int(dim) for dim in meta["shape"])
        start, end = (int(offset) for offset in meta["data_offsets"])
        stream.seek(8 + hdr_len + start)
        raw = stream.read(end - start)
        if len(raw) != end - start:
            raise ValueError(f"Truncated tensor payload for {key!r} in {path}")
    if dtype_name == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).astype(np.float32)
    if dtype_name == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
    if dtype_name == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
        return (u16.astype(np.uint32) << 16).view("<f4").astype(np.float32)
    if dtype_name == "F64":
        return np.frombuffer(raw, dtype="<f8").reshape(shape).astype(np.float32)
    raise ValueError(f"Unsupported safetensors dtype {dtype_name!r} for {key!r}")


def _extract_token_ids(encoded: Any) -> list[int]:
    if isinstance(encoded, Mapping) or hasattr(encoded, "input_ids"):
        encoded = encoded["input_ids"]
    return [int(tok) for tok in encoded]


def _balanced_slice_tokens(tokens: Sequence[int], budget: int) -> list[int]:
    seq = list(tokens)
    if budget <= 0 or len(seq) <= budget:
        return seq[: max(0, budget)]
    if budget == 1:
        return seq[-1:]
    head_n = int(budget * 0.65)
    tail_n = budget - head_n
    if tail_n <= 0:
        return seq[:budget]
    return seq[:head_n] + seq[-tail_n:]


def _truncate_conversation_ids(
    tokenizer: Any, prompt: str, candidate: str, *, max_tokens: int = _MAX_TOKENS,
) -> list[int]:
    """Keep full token parity below ``max_tokens`` and preserve candidate responses first when trimming."""
    messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": candidate}]
    ids = _extract_token_ids(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False))
    if len(ids) <= max_tokens:
        return ids

    encode_fn = getattr(tokenizer, "encode", None)
    decode_fn = getattr(tokenizer, "decode", None)
    if callable(encode_fn) and callable(decode_fn):
        p_ids = _extract_token_ids(encode_fn(prompt, add_special_tokens=False))
        c_ids = _extract_token_ids(encode_fn(candidate, add_special_tokens=False))
        overhead = max(8, len(ids) - (len(p_ids) + len(c_ids)))
        content_budget = max(2, max_tokens - overhead)
        min_prompt = min(len(p_ids), max(1, min(content_budget // 2, max(32, content_budget // 4))))
        cand_budget = max(1, content_budget - min_prompt)
        if len(c_ids) > cand_budget:
            c_kept = _balanced_slice_tokens(c_ids, cand_budget)
            trimmed_cand = decode_fn(c_kept, skip_special_tokens=False)
        else:
            c_kept = c_ids
            trimmed_cand = candidate
        prompt_budget = max(1, content_budget - len(c_kept))
        if len(p_ids) > prompt_budget:
            p_kept = _balanced_slice_tokens(p_ids, prompt_budget)
            trimmed_prompt = decode_fn(p_kept, skip_special_tokens=False)
        else:
            trimmed_prompt = prompt
        rebuilt = _extract_token_ids(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": trimmed_prompt}, {"role": "assistant", "content": trimmed_cand}],
                tokenize=True,
                add_generation_prompt=False,
            )
        )
        return rebuilt if len(rebuilt) <= max_tokens else _balanced_slice_tokens(rebuilt, max_tokens)

    # Mock tokenizer fallback preserving candidate characters first.
    trimmed_cand = truncate_balanced(candidate, max_tokens * 3)
    trimmed_prompt = truncate_balanced(prompt, max(64, max_tokens - len(trimmed_cand) // 3))
    rebuilt = _extract_token_ids(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": trimmed_prompt}, {"role": "assistant", "content": trimmed_cand}],
            tokenize=True,
            add_generation_prompt=False,
        )
    )
    return rebuilt if len(rebuilt) <= max_tokens else _balanced_slice_tokens(rebuilt, max_tokens)


def _clone_prompt_cache(prompt_cache: Sequence[Any], mx_mod: Any) -> list[Any]:
    cloned: list[Any] = []
    for layer_cache in prompt_cache:
        dup = copy.copy(layer_cache)
        if hasattr(layer_cache, "state"):
            dup.state = [mx_mod.array(arr) if hasattr(arr, "dtype") else arr for arr in layer_cache.state]
        cloned.append(dup)
    return cloned


def _longest_common_prefix_len(seqs: Sequence[Sequence[int]]) -> int:
    if len(seqs) < 2:
        return 0
    limit = min(len(seq) for seq in seqs) - 1  # Keep at least 1 suffix token per candidate.
    if limit <= 0:
        return 0
    first = seqs[0]
    prefix = 0
    while prefix < limit and all(seq[prefix] == first[prefix] for seq in seqs[1:]):
        prefix += 1
    return prefix


def _score_candidates_with_prefix_cache(
    seqs: Sequence[Sequence[int]],
    score_ids_fn: Any,
    make_cache_fn: Any,
    model_backbone: Any,
    head: Any,
    mx_mod: Any,
) -> list[tuple[float, int]]:
    lcp = _longest_common_prefix_len(seqs)
    if lcp < 16 or not callable(make_cache_fn):
        return [score_ids_fn(seq) for seq in seqs]
    prompt_cache = make_cache_fn(model_backbone)
    model_backbone(mx_mod.array([list(seqs[0][:lcp])], dtype=mx_mod.int32), cache=prompt_cache)
    state_arrays = [arr for c in prompt_cache for arr in getattr(c, "state", ()) if hasattr(arr, "dtype")]
    if state_arrays:
        mx_mod.eval(*state_arrays)
    out: list[tuple[float, int]] = []
    for seq in seqs:
        cand_cache = _clone_prompt_cache(prompt_cache, mx_mod)
        suffix = list(seq[lcp:])
        hidden = model_backbone(mx_mod.array([suffix], dtype=mx_mod.int32), cache=cand_cache)
        score = mx_mod.matmul(hidden[:, -1, :].astype(mx_mod.float32), head.T)
        out.append((float(score.item()), len(seq)))
    return out


def _load_pointwise(model_dir: Path, *, backbone_dtype: str = "auto", reuse_prompt_cache: bool = False):
    try:
        import mlx.core as mx
        from mlx.utils import tree_map
        from mlx_lm.utils import load_model
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError("Install the fast-decision-models[reward] extra to score with Skywork.") from exc

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    model, _ = load_model(model_dir, lazy=False, strict=False)
    if backbone_dtype == "float32":
        if hasattr(model, "set_dtype"):
            model.set_dtype(mx.float32)
        else:
            model.update(tree_map(lambda x: x.astype(mx.float32) if mx.issubdtype(x.dtype, mx.floating) else x, model.parameters()))
    head = mx.array(_read_safetensors_tensor(model_dir / "model.safetensors", "score.weight"), dtype=mx.float32)
    mx.eval(head)

    def score_ids(ids: Sequence[int]) -> tuple[float, int]:
        hidden = model.model(mx.array([list(ids)], dtype=mx.int32))
        score = mx.matmul(hidden[:, -1, :].astype(mx.float32), head.T)
        return float(score.item()), len(ids)

    def score_one(prompt: str, candidate: str) -> tuple[float, int]:
        ids = _truncate_conversation_ids(tokenizer, prompt, candidate, max_tokens=_MAX_TOKENS)
        return score_ids(ids)

    if reuse_prompt_cache:
        from mlx_lm.models.cache import make_prompt_cache

        def score_candidates(prompt: str, candidates: Sequence[str]) -> list[tuple[float, int]]:
            seqs = [_truncate_conversation_ids(tokenizer, prompt, cand, max_tokens=_MAX_TOKENS) for cand in candidates]
            return _score_candidates_with_prefix_cache(seqs, score_ids, make_prompt_cache, model.model, head, mx)

        score_one.score_candidates = score_candidates  # type: ignore[attr-defined]

    return score_one, tokenizer.chat_template, str(head.dtype).removeprefix("mlx.core.")


class RewardModelScorer:
    """Score each candidate alone, then apply a fitted lead band and confidence margin."""

    def __init__(
        self, *, model_dir: str | Path | None = None, local_files_only: bool = False,
        profile: CalibrationProfile | None = None, cache_dir: str | Path | None = None,
        backbone_dtype: str = "auto", reuse_prompt_cache: bool = False,
    ) -> None:
        if backbone_dtype not in ("auto", "float32"):
            raise ValueError(f"Unsupported backbone_dtype={backbone_dtype!r}; expected 'auto' or 'float32'.")
        self.model_dir = Path(model_dir).expanduser() if model_dir is not None else None
        self.cache_dir = cache_dir
        self.local_files_only = local_files_only
        self.profile = load_reward_profile() if profile is None else profile
        self.backbone_dtype = backbone_dtype
        self.reuse_prompt_cache = bool(reuse_prompt_cache)
        self._score_one = None
        self._fingerprint: dict[str, object] | None = None
        self._owns_hw = False
        if self.profile.lead_noise_band is not None:
            lead_width = self.profile.lead_noise_band + (self.profile.confidence_margin or 0.0)
            if lead_width < 0.15:
                logging.getLogger(__name__).warning(
                    "Effective Skywork lead width (%.6f) is below the 0.15 BF16-vs-FP32 lead-error envelope "
                    "recorded in decision-reward-c1-20261130.md.",
                    lead_width,
                )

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
        if self.backbone_dtype == "auto" and not self.reuse_prompt_cache:
            score_one, template, head_dtype = _load_pointwise(model_dir)
        else:
            score_one, template, head_dtype = _load_pointwise(
                model_dir, backbone_dtype=self.backbone_dtype, reuse_prompt_cache=self.reuse_prompt_cache,
            )
        extra_fp: dict[str, object] = {}
        if self.backbone_dtype != "auto":
            extra_fp["backbone_dtype"] = self.backbone_dtype
        if self.reuse_prompt_cache:
            extra_fp["reuse_prompt_cache"] = True
        self._fingerprint = runtime_fingerprint(
            model_id=MODEL_ID if pinned else "local-reward-model",
            model_revision=_REVISION if pinned else "unverified",
            backend="mlx-lm", batch_size=1, template=template, head_dtype=head_dtype, max_tokens=_MAX_TOKENS,
            mlx_lm_version=version("mlx-lm"), transformers_version=version("transformers"),
            **extra_fp,
        )
        self._score_one = score_one
        self._owns_hw = True
        return model_dir

    def score_best_of_k(
        self,
        items: Sequence[Mapping[str, Any] | tuple[str, Sequence[str]]],
        *,
        behaviour_digest: str | None = None,
        verify_constraints: bool = True,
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
        score_candidates = getattr(self._score_one, "score_candidates", None) if self.reuse_prompt_cache else None
        results = []
        lock_ctx = acquire_hw_lock("reward_model_score") if self._owns_hw else nullcontext()
        with lock_ctx:
            for prompt, candidates in cases:
                if callable(score_candidates):
                    scored_pairs = score_candidates(prompt, candidates)
                else:
                    scored_pairs = [self._score_one(prompt, candidate) for candidate in candidates]
                scores, lengths = zip(*scored_pairs, strict=True)
                raw_scores = tuple(float(s) for s in scores)
                passing_indices: tuple[int, ...] | None = None
                if verify_constraints:
                    from .constraints import filter_or_rank_candidates

                    c_rank = filter_or_rank_candidates(prompt, candidates, base_scores=raw_scores)
                    if not c_rank["passthrough"] and c_rank["passing_indices"]:
                        passing_indices = tuple(int(i) for i in c_rank["passing_indices"])
                observed = dict(self._fingerprint or {})
                if passing_indices is not None:
                    sub_scores = tuple(raw_scores[i] for i in passing_indices)
                    decision = self.profile.decide_pick(
                        sub_scores, fingerprint=observed, behaviour_digest=behaviour_digest
                    )
                    verdict = (
                        passing_indices[decision.verdict]
                        if isinstance(decision.verdict, int)
                        else decision.verdict
                    )
                    ranked_pass = sorted(passing_indices, key=raw_scores.__getitem__, reverse=True)
                    first = ranked_pass[0]
                    if len(ranked_pass) == 1:
                        probs = tuple(1.0 if i == first else 0.0 for i in range(len(raw_scores)))
                        margin_top1_top2 = 1.0
                        best_other = max(raw_scores[j] for j in range(len(raw_scores)) if j != first)
                        decision_margin = max(0.0, raw_scores[first] - best_other)
                    else:
                        second = ranked_pass[1]
                        sub_probs = softmax_vec(sub_scores, 1.0)
                        probs_list = [0.0] * len(raw_scores)
                        for orig_i, p_val in zip(passing_indices, sub_probs, strict=True):
                            probs_list[orig_i] = float(p_val)
                        probs = tuple(probs_list)
                        margin_top1_top2 = probs[first] - probs[second]
                        decision_margin = raw_scores[first] - raw_scores[second]
                else:
                    decision = self.profile.decide_pick(
                        raw_scores, fingerprint=observed, behaviour_digest=behaviour_digest
                    )
                    verdict = decision.verdict
                    first, second, *_ = sorted(range(len(raw_scores)), key=raw_scores.__getitem__, reverse=True)
                    probs = tuple(softmax_vec(raw_scores, 1.0))
                    margin_top1_top2 = probs[first] - probs[second]
                    decision_margin = raw_scores[first] - raw_scores[second]
                action = decision.refit_command
                if (decision.reason not in (None, "noise_band", "confidence_margin", "tie") and not action
                        and self.profile._setup_evidence(observed, behaviour_digest)[0] is not None):
                    action = "Restore the recorded Skywork setup or supply a profile verified for this setup."
                results.append(RewardModelResult(
                    best_idx=first, probs=probs, margin_top1_top2=margin_top1_top2,
                    decision_margin=decision_margin, abstain=decision.verdict == "uncertain",
                    abstain_reason=decision.reason, scores=raw_scores, verdict=verdict,
                    token_counts=lengths, fingerprint=observed, setup_action=action,
                ))
        return results

    def close(self) -> None:
        self._score_one = None
        self._fingerprint = None
        self._owns_hw = False
        mx_mod = sys.modules.get("mlx.core")
        clear_fn = getattr(mx_mod, "clear_cache", None) if mx_mod is not None else None
        if callable(clear_fn):
            clear_fn()

    def __enter__(self) -> RewardModelScorer:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

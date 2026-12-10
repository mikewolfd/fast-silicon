"""Pure-NumPy logit, prefix-reuse, and embedding parity utilities (zero MLX/torch/scipy imports)."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import numpy as np


def compute_shared_prefix_hit_rate(
    token_seqs: Sequence[Sequence[int]],
    prompt_lens: Sequence[int],
) -> dict[str, float]:
    """Compute exact LCP token count and fraction of shared-prompt tokens reused across a batch."""
    if len(token_seqs) < 2:
        return {"lcp_tokens": 0.0, "mean_prompt_tokens": 0.0, "prefix_hit_rate": 0.0}
    ref = token_seqs[0]
    lim = min(len(s) for s in token_seqs)
    lcp = 0
    while lcp < lim and all(s[lcp] == ref[lcp] for s in token_seqs[1:]):
        lcp += 1
    if not prompt_lens:
        return {"lcp_tokens": float(lcp), "mean_prompt_tokens": 0.0, "prefix_hit_rate": 0.0}
    mean_p = float(np.mean(np.asarray(prompt_lens, dtype=np.float64)))
    hit_rate = float(min(lcp, mean_p) / max(1.0, mean_p))
    return {
        "lcp_tokens": float(lcp),
        "mean_prompt_tokens": round(mean_p, 2),
        "prefix_hit_rate": round(hit_rate, 6),
    }


def _coerce_logit_rows(logits: Sequence[Any] | np.ndarray, *, name: str) -> list[np.ndarray]:
    if isinstance(logits, np.ndarray):
        if logits.ndim == 2:
            return [logits[i] for i in range(logits.shape[0])]
        if logits.ndim == 1:
            return [logits]
        raise ValueError(f"{name} ndarray must be 1D or 2D, got shape {logits.shape}")
    rows = list(logits)
    if rows and isinstance(rows[0], (int, float, np.number)) and not isinstance(rows[0], bool):
        return [np.asarray(rows, dtype=np.float64)]
    return rows


def compute_per_file_kl(
    logits_ref: Sequence[np.ndarray] | np.ndarray,
    logits_cand: Sequence[np.ndarray] | np.ndarray,
) -> dict[str, Any]:
    """Compute per-file KL(P_ref || P_cand), p95/max KL, top-1 agreement/flip rate, and max_abs_diff."""
    ref_rows = _coerce_logit_rows(logits_ref, name="logits_ref")
    cand_rows = _coerce_logit_rows(logits_cand, name="logits_cand")
    if len(ref_rows) != len(cand_rows) or not ref_rows:
        raise ValueError("logits_ref and logits_cand must be non-empty and equal length")

    per_file_kl: list[float] = []
    greedy_matches = 0
    max_abs_diff = 0.0

    for la, lb in zip(ref_rows, cand_rows):
        a = np.asarray(la, dtype=np.float64).reshape(-1)
        b = np.asarray(lb, dtype=np.float64).reshape(-1)
        if a.size == 0 or a.shape != b.shape:
            raise ValueError(f"Logit shape mismatch or empty vector: {a.shape} vs {b.shape}")
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            raise ValueError("logits_ref and logits_cand must contain only finite values")

        a_shift = a - float(np.max(a))
        b_shift = b - float(np.max(b))
        log_pa = a_shift - math.log(float(np.sum(np.exp(a_shift))))
        log_pb = b_shift - math.log(float(np.sum(np.exp(b_shift))))
        pa = np.exp(log_pa)
        kl = float(max(0.0, float(np.sum(pa * (log_pa - log_pb)))))
        per_file_kl.append(kl)

        diff = float(np.max(np.abs(a - b)))
        if diff > max_abs_diff:
            max_abs_diff = diff
        if int(np.argmax(a)) == int(np.argmax(b)):
            greedy_matches += 1

    n_files = len(per_file_kl)
    kl_arr = np.asarray(per_file_kl, dtype=np.float64)
    agreement = float(greedy_matches) / float(n_files)
    flip_rate = float(n_files - greedy_matches) / float(n_files)
    return {
        "n_files": n_files,
        "per_file_kl": [round(float(x), 8) for x in per_file_kl],
        "mean_kl": round(float(np.mean(kl_arr)), 8),
        "p95_kl": round(float(np.percentile(kl_arr, 95)), 8),
        "max_kl": round(float(np.max(kl_arr)), 8),
        "greedy_invariance": round(agreement, 6),
        "greedy_matches": greedy_matches,
        "top1_agreement": round(agreement, 6),
        "top1_flip_rate": round(flip_rate, 6),
        "max_abs_diff": round(float(max_abs_diff), 8),
    }


def compute_embedding_parity(
    ref_vecs: Sequence[Sequence[float]] | np.ndarray,
    cand_vecs: Sequence[Sequence[float]] | np.ndarray,
) -> dict[str, Any]:
    """Compute row-wise cosine similarity and max absolute difference between reference and candidate embeddings."""
    ref = np.asarray(ref_vecs, dtype=np.float64)
    cand = np.asarray(cand_vecs, dtype=np.float64)
    if ref.shape != cand.shape:
        raise ValueError(f"Embedding shape mismatch: {ref.shape} vs {cand.shape}")
    if ref.ndim == 1:
        ref = ref[None, :]
        cand = cand[None, :]
    elif ref.ndim != 2:
        raise ValueError(f"Expected 1D or 2D embedding arrays, got shape {ref.shape}")
    if ref.shape[0] == 0 or ref.shape[1] == 0:
        raise ValueError(f"Expected non-empty embedding arrays, got shape {ref.shape}")
    if not (np.all(np.isfinite(ref)) and np.all(np.isfinite(cand))):
        raise ValueError("ref_vecs and cand_vecs must contain only finite values")

    ref_norms = np.linalg.norm(ref, axis=1)
    cand_norms = np.linalg.norm(cand, axis=1)
    denoms = np.maximum(ref_norms * cand_norms, 1e-12)
    cos_vals = np.sum(ref * cand, axis=1) / denoms
    max_abs_diff = float(np.max(np.abs(ref - cand)))
    return {
        "mean_cos": round(float(np.mean(cos_vals)), 8),
        "min_cos": round(float(np.min(cos_vals)), 8),
        "max_abs_diff": round(max_abs_diff, 8),
        "n_items": int(ref.shape[0]),
    }


__all__ = [
    "compute_embedding_parity",
    "compute_per_file_kl",
    "compute_shared_prefix_hit_rate",
]

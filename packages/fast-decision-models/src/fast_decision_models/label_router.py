"""Zero-shot large-taxonomy choice by label retrieval.

Embed every label once, retrieve the top-k labels per input by cosine similarity, then let a typed-choice scorer
(the Laya backends, or any object with `encode_item` + `score_choice_batch`) decide among those k labels plus an
explicit "none of these" option in one pass. Replaces hand-built coarse-domain hierarchies, whose routing errors are
final. Inputs whose best label similarity is below `min_similarity` are answered with the none label.

The encoders are injected callables (`texts -> [N, D]` vectors), so this module does not depend on a specific
embedding package; the benchmark wires `fast_embeddinggemma_2.FastEmbeddingGemma2`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

EncodeFn = Callable[[Sequence[str]], Any]


@dataclass(frozen=True)
class RetrievedChoice:
    label: str
    probs: tuple[float, ...]
    candidates: tuple[str, ...]
    max_similarity: float


class LabelRetrievalChoice:
    def __init__(
        self,
        labels: Sequence[str],
        encode_queries: EncodeFn,
        encode_labels: EncodeFn | None = None,
        *,
        label_texts: Sequence[str] | None = None,
        k: int = 8,
        none_label: str = "oos",
        none_text: str = "out of scope",
        instructions: str = "Select the exact intent of the user utterance, or out of scope.",
        min_similarity: float | None = None,
    ) -> None:
        if not labels:
            raise ValueError("labels must be non-empty")
        self.labels = [str(x) for x in labels]
        self.label_texts = [str(x) for x in (label_texts or [lbl.replace("_", " ") for lbl in self.labels])]
        if len(self.label_texts) != len(self.labels):
            raise ValueError("label_texts must match labels")
        self.k = max(1, min(int(k), len(self.labels)))
        self.none_label = none_label
        self.none_text = none_text
        self.instructions = instructions
        self.min_similarity = min_similarity
        self._encode_queries = encode_queries
        enc_l = encode_labels or encode_queries
        mat = np.asarray(enc_l(self.label_texts), dtype=np.float32)
        self._label_vecs = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)

    def retrieve(self, texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        q = np.asarray(self._encode_queries(list(texts)), dtype=np.float32)
        q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        sims = q @ self._label_vecs.T
        top = np.argsort(-sims, axis=1, kind="stable")[:, : self.k]
        return top, sims.max(axis=1)

    def qdef_for(self, cand_idx: Sequence[int]) -> dict[str, Any]:
        return {
            "id": "label_retrieval_choice",
            "type": "choice",
            "instructions": self.instructions,
            "criteria": [self.label_texts[int(j)] for j in cand_idx] + [self.none_text],
        }

    def score(self, scorer: Any, texts: Sequence[str], *, batch_docs: int | None = None) -> list[RetrievedChoice]:
        """Retrieve candidates and decide with `scorer`: a Laya-style backend (`encode_item` + `score_choice_batch`)
        or a Kev-style backend (`score_multi_states`)."""
        top, maxsim = self.retrieve(texts)
        qdefs = [self.qdef_for(row) for row in top]
        if callable(getattr(scorer, "score_choice_batch", None)):
            encs = [scorer.encode_item(t, q, on_truncate="ignore") for t, q in zip(texts, qdefs)]
            probs = scorer.score_choice_batch(encs)
        else:
            kw = {"batch_docs": int(batch_docs)} if batch_docs is not None else {}
            raw = scorer.score_multi_states([(t, [q]) for t, q in zip(texts, qdefs)], **kw)
            probs = [r[0][0] for r in raw]
        out: list[RetrievedChoice] = []
        for row, p, ms in zip(top, probs, maxsim):
            cands = tuple(self.labels[int(j)] for j in row) + (self.none_label,)
            j = int(np.argmax(np.asarray(p, dtype=np.float64)))
            lbl = cands[j]
            if self.min_similarity is not None and float(ms) < float(self.min_similarity):
                lbl = self.none_label
            out.append(RetrievedChoice(lbl, tuple(float(x) for x in p), cands, float(ms)))
        return out

    @staticmethod
    def as_two_stage(
        routed: Sequence[RetrievedChoice],
        stage1_domains: Sequence[str],
        domain_intents: Mapping[str, Sequence[str]],
        *,
        oos_domain: str = "out_of_scope",
        none_label: str = "oos",
        eps: float = 1e-3,
    ) -> tuple[list[list[float]], list[tuple[str, list[float]] | None]]:
        """Express flat predictions in the two-stage `(stage1_probs, stage2_preds)` shape used by existing evaluators.

        The argmax of each returned distribution is the routed answer, so end-to-end accuracy is identical; the
        probabilities are near-one-hot and carry no calibration information.
        """
        intent_dom = {nm: d for d, names in domain_intents.items() for nm in names}
        doms = list(stage1_domains)
        s1: list[list[float]] = []
        s2: list[tuple[str, list[float]] | None] = []
        for r in routed:
            dom = oos_domain if r.label == none_label else intent_dom.get(r.label, oos_domain)
            k = len(doms)
            p1 = [eps / (k - 1)] * k
            p1[doms.index(dom)] = 1.0 - eps
            s1.append(p1)
            if dom == oos_domain:
                s2.append(None)
                continue
            names = list(domain_intents[dom])
            p2 = [eps / max(1, len(names) - 1)] * len(names)
            p2[names.index(r.label)] = 1.0 - eps
            s2.append((dom, p2))
        return s1, s2


def fit_min_similarity(
    max_similarity: Sequence[float],
    raw_labels: Sequence[str],
    gold: Sequence[str],
    *,
    none_label: str = "oos",
) -> tuple[float, float]:
    """Fit the out-of-scope floor on a labelled dev split; returns `(min_similarity, end_to_end_accuracy)`.

    `raw_labels` must come from a router built with `min_similarity=None`, so they are the scorer's own answers.
    An input is answered `none_label` when its best label similarity is below the floor. One sort, O(n log n).
    """
    ms = np.asarray(max_similarity, dtype=np.float64)
    n = len(ms)
    if n == 0 or len(raw_labels) != n or len(gold) != n:
        raise ValueError("max_similarity, raw_labels and gold must be non-empty and the same length")
    order = np.argsort(ms, kind="stable")
    srt = ms[order]
    is_none = np.asarray([gold[i] == none_label for i in order], dtype=np.int64)
    raw_ok = np.asarray([raw_labels[i] == gold[i] for i in order], dtype=np.int64)
    # A floor between srt[i-1] and srt[i] answers the first i inputs with none_label and keeps the rest.
    acc = (np.concatenate([[0], np.cumsum(is_none)]) + np.concatenate([np.cumsum(raw_ok[::-1])[::-1], [0]])) / n
    valid = np.ones(n + 1, dtype=bool)
    valid[1:n] = srt[1:] != srt[:-1]  # a floor cannot split tied similarities
    i = int(np.argmax(np.where(valid, acc, -1.0)))
    floor = float(srt[0] - 1e-6) if i == 0 else float(srt[-1] + 1e-6) if i == n else float(0.5 * (srt[i - 1] + srt[i]))
    return floor, float(acc[i])


# Measured CLINC150 profile (lab 2026-11-27, base M5). Every field is part of the router's behaviour.
# - Label text = intent name, EmbeddingGemma-2 search-query / document prefixes, k=8: dev-A/dev-B in-scope Recall@8
#   0.938/0.949.
# - `min_similarity` is the out-of-scope decision, not a tweak: Laya's own "out of scope" option catches few OOS
#   inputs. Tier-1 (550 items, 100 OOS): OOS recall 0.21 and end-to-end accuracy 0.689 without the floor, 0.80 and
#   0.758 with it; the floor costs in-scope accuracy (0.796 -> 0.749). Fit by end-to-end accuracy on a 600-item dev
#   split (147 OOS, 24.5%) disjoint from Tier-1; accuracy is flat for floors 0.70-0.72. The floor only pays when OOS
#   inputs are common: at Tier-1 rates it wins above about 7% OOS and loses below it (0.749 vs 0.796 with none).
# - Recalibrate the floor whenever the label set, label texts, embedder, embedder mode, deciding scorer or expected
#   OOS share changes: build the router with `min_similarity=None`, run it on a labelled dev split that contains
#   real out-of-scope inputs at the expected share, and pass its outputs to `fit_min_similarity`. Never fit on the
#   items you report. Kev-0.8B as the decider shares this floor: a refit on Kev's own dev-A decisions (0.7245) scored
#   tier-1 0.647 against 0.655 for the shared floor (McNemar 8 vs 12, p = 0.50), so one floor serves both deciders.
# - `embedder_mode` is the EmbeddingGemma-2 execution mode ("gpu", "ane", "hetero"); "ane" loads no GPU weights.
#   The profile default stays "gpu"; the benchmark's `laya-ane` backend asks for "ane" (owner decision 2026-11-28,
#   accepting a throughput miss the lossless gate would reject). Repo ABBA, gpu vs ane: S_obj 0.6271 vs 0.6279,
#   EOT 0.996x (setup 2.34 vs 2.78 s), peak 3.39 -> 2.10 GB counting ANE memory, no MLX memory. Dev-A refit floors
#   are 0.7074 (gpu) and 0.7085 (ane): one floor serves both modes.
CLINC150_RETRIEVE8_PROFILE: dict[str, Any] = {
    "embedder": "fast-embeddinggemma-2",
    "embedder_mode": "gpu",
    "query_prefix": "search",
    "label_text": "name",
    "k": 8,
    "min_similarity": 0.7133975,
}


def load_clinc_retrieval_router(
    profile_path: str | Path | None = None,
    *,
    embedder_mode: str | None = None,
    fallback_to_gpu: bool = False,
    local_files_only: bool = False,
) -> "LabelRetrievalChoice":
    """Build the CLINC150 retrieve-then-decide router with `fast_embeddinggemma_2` (imported lazily).

    `embedder_mode` overrides the profile's mode; any change of mode is a recalibration trigger (see the profile).
    With `fallback_to_gpu`, an "ane" embedder that cannot start (native runner not built, Core ML bundles missing)
    falls back to "gpu" with one warning naming the fix; otherwise that failure is raised. The router records the
    mode it used in `embedder_mode` and any fallback reason in `embedder_fallback`.
    """
    import json

    from fast_shared.outcome_eval.hub_loader import CLINC150_DOMAINS

    prof = dict(CLINC150_RETRIEVE8_PROFILE)
    if profile_path is not None:
        prof.update(json.loads(Path(profile_path).read_text(encoding="utf-8")))
    if prof.get("embedder") != "fast-embeddinggemma-2":
        raise ValueError(f"Unsupported embedder {prof.get('embedder')!r}")
    mode = str(embedder_mode or prof.get("embedder_mode") or "gpu")
    from fast_embeddinggemma_2 import FastEmbeddingGemma2

    fallback: str | None = None
    try:
        emb = FastEmbeddingGemma2(default_mode=mode, warmup=True, local_files_only=local_files_only)
    except (RuntimeError, FileNotFoundError, OSError) as exc:
        if not (fallback_to_gpu and mode == "ane"):
            raise
        fallback = f"{type(exc).__name__}: {exc}"
        logging.getLogger(__name__).warning(
            "EmbeddingGemma-2 Neural Engine mode unavailable (%s); using the GPU embedder. "
            "Build the runner with `make -C packages/fast-embeddinggemma-2 native`.",
            fallback,
        )
        mode = "gpu"
        emb = FastEmbeddingGemma2(default_mode=mode, warmup=True, local_files_only=local_files_only)
    intents = [nm for d in CLINC150_DOMAINS for nm in CLINC150_DOMAINS[d]]
    router = LabelRetrievalChoice(
        intents,
        lambda t: emb.encode_texts(list(t), is_query=True, add_query_prefix=True, mode=mode),
        lambda t: emb.encode_texts(list(t), add_document_prefix=True, mode=mode),
        k=int(prof["k"]),
        min_similarity=prof.get("min_similarity"),
    )
    router.embedder_mode = mode
    router.embedder_fallback = fallback
    return router

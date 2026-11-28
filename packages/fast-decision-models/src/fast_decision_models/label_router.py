"""Zero-shot large-taxonomy choice by label retrieval.

Embed every label once, retrieve the top-k labels per input by cosine similarity, then let a typed-choice scorer
(the Laya backends, or any object with `encode_item` + `score_choice_batch`) decide among those k labels plus an
explicit "none of these" option in one pass. Replaces hand-built coarse-domain hierarchies, whose routing errors are
final. Inputs whose best label similarity is below `min_similarity` are answered with the none label.

The encoders are injected callables (`texts -> [N, D]` vectors), so this module does not depend on a specific
embedding package; the benchmark wires `fast_embeddinggemma_2.FastEmbeddingGemma2`.
"""

from __future__ import annotations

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

    def score(self, scorer: Any, texts: Sequence[str]) -> list[RetrievedChoice]:
        top, maxsim = self.retrieve(texts)
        encs = [scorer.encode_item(t, self.qdef_for(row), on_truncate="ignore") for t, row in zip(texts, top)]
        probs = scorer.score_choice_batch(encs)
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


# Measured CLINC150 profile (lab 2026-11-27, base M5): label text = intent name, EmbeddingGemma-2 search-query /
# document prefixes, k=8, min_similarity fit on a 600-item dev split of the pinned CLINC plus/test file that is
# disjoint from the Tier-1 items. Dev-A/dev-B in-scope Recall@8 0.938/0.949.
CLINC150_RETRIEVE8_PROFILE: dict[str, Any] = {
    "embedder": "fast-embeddinggemma-2",
    "query_prefix": "search",
    "label_text": "name",
    "k": 8,
    "min_similarity": 0.7133975,
}


def load_clinc_retrieval_router(
    profile_path: str | Path | None = None,
    *,
    local_files_only: bool = False,
) -> "LabelRetrievalChoice":
    """Build the CLINC150 retrieve-then-decide router with `fast_embeddinggemma_2` (imported lazily)."""
    import json

    from fast_shared.outcome_eval.hub_loader import CLINC150_DOMAINS

    prof = dict(CLINC150_RETRIEVE8_PROFILE)
    if profile_path is not None:
        prof.update(json.loads(Path(profile_path).read_text(encoding="utf-8")))
    if prof.get("embedder") != "fast-embeddinggemma-2":
        raise ValueError(f"Unsupported embedder {prof.get('embedder')!r}")
    from fast_embeddinggemma_2 import FastEmbeddingGemma2

    emb = FastEmbeddingGemma2(default_mode="gpu", warmup=True, local_files_only=local_files_only)
    intents = [nm for d in CLINC150_DOMAINS for nm in CLINC150_DOMAINS[d]]
    return LabelRetrievalChoice(
        intents,
        lambda t: emb.encode_texts(list(t), is_query=True, add_query_prefix=True, mode="gpu"),
        lambda t: emb.encode_texts(list(t), add_document_prefix=True, mode="gpu"),
        k=int(prof["k"]),
        min_similarity=prof.get("min_similarity"),
    )

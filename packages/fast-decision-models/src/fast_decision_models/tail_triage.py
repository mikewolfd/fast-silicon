"""Deterministic non-chaining tail triage with structural + body c-TF-IDF explanations."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
import re
from typing import Any, Literal

import numpy as np

__all__ = [
    "ClusterKeyword",
    "SnippetPointer",
    "TailClusterGroup",
    "TailClusterItem",
    "TailClusterSummary",
    "TailTriageReport",
    "cluster_tail_items",
    "explain_tail_clusters",
    "item_content_sha256",
    "triage_tail_items",
]

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'_-]*")
_PURE_PUNCT_RE = re.compile(r"^[\W_]+$")
_WS_RE = re.compile(r"\s+")
_NUM_NORM_RE = re.compile(r"\b\d+(?:[.,:/-]\d+)*\b")
_HEX_NORM_RE = re.compile(r"\b[0-9a-fA-F]{12,64}\b")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "his",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "not",
        "of",
        "on",
        "or",
        "our",
        "she",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "will",
        "with",
        "you",
        "your",
    }
)


@dataclass(frozen=True, slots=True)
class TailClusterItem:
    """Single unmapped/tail document or trace record entering triage."""

    item_id: str
    body_text: str = ""
    structural_text: str = ""
    headers: tuple[str, ...] = ()
    section: str = ""
    source: str = ""
    embedding: tuple[float, ...] | Sequence[float] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.item_id, str) or not self.item_id.strip():
            raise ValueError("TailClusterItem.item_id must be a non-empty string.")
        if self.embedding is not None:
            vec = tuple(float(v) for v in self.embedding)
            if not vec or not all(math.isfinite(v) for v in vec):
                raise ValueError(f"TailClusterItem {self.item_id!r} has empty or non-finite embedding.")
            object.__setattr__(self, "embedding", vec)
        if not isinstance(self.headers, tuple):
            object.__setattr__(self, "headers", tuple(str(h) for h in self.headers))

    def content_sha256(self) -> str:
        return item_content_sha256(self)


def item_content_sha256(item: TailClusterItem) -> str:
    """Compute canonical SHA-256 digest of a ``TailClusterItem``."""
    payload = {
        "item_id": item.item_id,
        "body_text": item.body_text,
        "structural_text": item.structural_text,
        "headers": list(item.headers),
        "section": item.section,
        "source": item.source,
        "embedding": list(item.embedding) if item.embedding is not None else None,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class SnippetPointer:
    """Source-linked verbatim substring pointer into an original item field."""

    item_id: str
    field: str
    start: int
    end: int
    snippet: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "field": self.field,
            "start": self.start,
            "end": self.end,
            "snippet": self.snippet,
        }


@dataclass(frozen=True, slots=True)
class ClusterKeyword:
    """Single c-TF-IDF distinguishing term with source item IDs and verbatim snippets."""

    term: str
    view: Literal["structural", "body"]
    score: float
    cluster_tf: int
    cluster_doc_freq: int
    corpus_cluster_freq: int
    item_ids: tuple[str, ...]
    snippets: tuple[SnippetPointer, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "term": self.term,
            "view": self.view,
            "score": round(float(self.score), 6),
            "cluster_tf": self.cluster_tf,
            "cluster_doc_freq": self.cluster_doc_freq,
            "corpus_cluster_freq": self.corpus_cluster_freq,
            "item_ids": list(self.item_ids),
            "snippets": [s.to_dict() for s in self.snippets],
        }


@dataclass(frozen=True, slots=True)
class TailClusterGroup:
    """Deterministic cluster with a fixed medoid and canonically ordered members."""

    cluster_id: str
    medoid: TailClusterItem
    medoid_sha256: str
    members: tuple[TailClusterItem, ...]

    @property
    def medoid_item_id(self) -> str:
        return self.medoid.item_id

    @property
    def item_ids(self) -> tuple[str, ...]:
        return tuple(m.item_id for m in self.members)

    def __len__(self) -> int:
        return len(self.members)

    def __iter__(self):
        return iter(self.members)


@dataclass(frozen=True, slots=True)
class TailClusterSummary:
    """Human-review-only cluster explanation with separate structural and body c-TF-IDF cues."""

    cluster_id: str
    medoid_item_id: str
    medoid_sha256: str
    item_ids: tuple[str, ...]
    item_count: int
    structural_keywords: tuple[ClusterKeyword, ...]
    body_keywords: tuple[ClusterKeyword, ...]
    exemplar_snippets: tuple[SnippetPointer, ...]
    auto_promote: bool = False
    review_only: bool = True

    def __post_init__(self) -> None:
        if self.auto_promote is not False:
            raise ValueError("TailClusterSummary.auto_promote must remain False; human review is required.")
        if self.review_only is not True:
            raise ValueError("TailClusterSummary.review_only must remain True; schema auto-promotion is forbidden.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "medoid_item_id": self.medoid_item_id,
            "medoid_sha256": self.medoid_sha256,
            "item_ids": list(self.item_ids),
            "item_count": self.item_count,
            "structural_keywords": [k.to_dict() for k in self.structural_keywords],
            "body_keywords": [k.to_dict() for k in self.body_keywords],
            "exemplar_snippets": [s.to_dict() for s in self.exemplar_snippets],
            "auto_promote": self.auto_promote,
            "review_only": self.review_only,
        }


@dataclass(frozen=True, slots=True)
class TailTriageReport:
    """Deterministic, digest-verified review report for unmapped tail clusters."""

    total_items: int
    cluster_count: int
    similarity_threshold: float
    clusters: tuple[TailClusterSummary, ...]
    item_to_cluster: dict[str, str] = field(default_factory=dict)
    report_digest: str = ""
    auto_promote: bool = False
    review_only: bool = True

    def __post_init__(self) -> None:
        if self.auto_promote is not False:
            raise ValueError("TailTriageReport.auto_promote must remain False; human review is required.")
        if self.review_only is not True:
            raise ValueError("TailTriageReport.review_only must remain True; schema auto-promotion is forbidden.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_items": self.total_items,
            "cluster_count": self.cluster_count,
            "similarity_threshold": round(float(self.similarity_threshold), 6),
            "clusters": [c.to_dict() for c in self.clusters],
            "item_to_cluster": dict(self.item_to_cluster),
            "report_digest": self.report_digest,
            "auto_promote": self.auto_promote,
            "review_only": self.review_only,
        }


def _structural_segments(item: TailClusterItem) -> list[tuple[str, str]]:
    segments: list[tuple[str, str]] = []
    if item.source:
        segments.append(("source", item.source))
    if item.section:
        segments.append(("section", item.section))
    for idx, hdr in enumerate(item.headers):
        if hdr:
            segments.append((f"headers[{idx}]", hdr))
    if item.structural_text:
        segments.append(("structural_text", item.structural_text))
    return segments


def _body_segments(item: TailClusterItem) -> list[tuple[str, str]]:
    if item.body_text:
        return [("body_text", item.body_text)]
    return []


def _default_item_shingles(item: TailClusterItem) -> frozenset[str]:
    feats: set[str] = set()
    if item.source:
        feats.add(f"src:{item.source.strip().lower()}")
    if item.section:
        feats.add(f"sec:{item.section.strip().lower()}")
    for hdr in item.headers:
        norm = _WS_RE.sub(" ", _NUM_NORM_RE.sub("<N>", _HEX_NORM_RE.sub("<H>", hdr.strip().lower())))
        if norm:
            feats.add(f"hdr:{norm}")
    for _, raw in _structural_segments(item):
        for m in _TOKEN_RE.finditer(raw.lower()):
            tok = m.group(0).strip("'-_")
            if len(tok) >= 2 and tok not in _STOPWORDS:
                feats.add(f"st:{tok}")
        for ln in raw.splitlines()[:16]:
            s = _WS_RE.sub(" ", _NUM_NORM_RE.sub("<N>", _HEX_NORM_RE.sub("<H>", ln.strip().lower())))
            if s:
                feats.add(f"sl:{s}")
    if item.body_text:
        toks = [
            m.group(0).strip("'-_")
            for m in _TOKEN_RE.finditer(item.body_text[:4000].lower())
        ]
        toks = [t for t in toks if len(t) >= 2 and t not in _STOPWORDS]
        for t in toks:
            feats.add(f"bd:{t}")
        for i in range(len(toks) - 1):
            feats.add(f"bd2:{toks[i]}_{toks[i + 1]}")
    return frozenset(feats)


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a) + len(b) - inter)


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    if va.shape != vb.shape:
        raise ValueError(f"Embedding dimension mismatch: {va.shape} vs {vb.shape}")
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    val = float(np.dot(va, vb) / (na * nb))
    if val > 1.0:
        return 1.0
    if val < -1.0:
        return -1.0
    return val


def _canonical_sort_items(items: Sequence[TailClusterItem]) -> list[tuple[TailClusterItem, str]]:
    pair_list = [(item, item_content_sha256(item)) for item in items]
    pair_list.sort(key=lambda pair: (pair[0].item_id, pair[1]))
    return pair_list


def cluster_tail_items(
    items: Sequence[TailClusterItem],
    *,
    similarity_threshold: float = 0.80,
    similarity_fn: Callable[[TailClusterItem, TailClusterItem], float] | None = None,
) -> tuple[TailClusterGroup, ...]:
    """Group tail items via non-chaining fixed leader-medoid assignment.

    Items are canonically sorted by ``(item_id, sha256)`` before clustering so
    arbitrary input permutations produce identical clusters. Each item joins an
    existing cluster only if its similarity to that cluster's FIXED medoid
    meets ``similarity_threshold`` (picking highest medoid similarity, broken
    deterministically by ``(medoid_item_id, medoid_sha256, cluster_id)``).
    Cluster medoids never drift and transitive chaining A->B->C is impossible
    when ``sim(A, C) < similarity_threshold``.
    """
    thresh = float(similarity_threshold)
    if not math.isfinite(thresh) or not (0.0 < thresh <= 1.0):
        raise ValueError(f"similarity_threshold must be in (0, 1], got {similarity_threshold!r}")
    if not items:
        return ()

    sorted_pairs = _canonical_sort_items(items)

    use_embeddings = False
    feature_cache: dict[str, frozenset[str]] = {}
    if similarity_fn is None:
        has_emb = [item.embedding is not None for item, _ in sorted_pairs]
        if any(has_emb) and not all(has_emb):
            raise ValueError("Cannot mix items with and without embeddings unless similarity_fn is provided.")
        use_embeddings = all(has_emb)
        if use_embeddings:
            dim = len(sorted_pairs[0][0].embedding)  # type: ignore[arg-type]
            for item, _ in sorted_pairs:
                if len(item.embedding) != dim:  # type: ignore[arg-type]
                    raise ValueError(f"Embedding dimension mismatch on {item.item_id!r}.")
        else:
            for item, digest in sorted_pairs:
                feature_cache[digest] = _default_item_shingles(item)

    def _sim(item_a: TailClusterItem, sha_a: str, item_b: TailClusterItem, sha_b: str) -> float:
        if similarity_fn is not None:
            val = float(similarity_fn(item_a, item_b))
            if not math.isfinite(val):
                raise ValueError(f"similarity_fn returned non-finite value {val!r}")
            return val
        if use_embeddings:
            assert item_a.embedding is not None and item_b.embedding is not None
            return _cosine_similarity(item_a.embedding, item_b.embedding)
        return _jaccard(feature_cache[sha_a], feature_cache[sha_b])

    # Each leader entry keeps a fixed (medoid_item, medoid_sha256, cluster_id) and member list.
    leaders: list[tuple[TailClusterItem, str, str, list[tuple[TailClusterItem, str]]]] = []
    used_cluster_ids: set[str] = set()

    for item, item_sha in sorted_pairs:
        best_slot = -1
        best_sim = -1.0
        best_tie: tuple[str, str, str] = ("", "", "")

        for slot_idx, (medoid_item, medoid_sha, cluster_id, _) in enumerate(leaders):
            sim = _sim(item, item_sha, medoid_item, medoid_sha)
            if sim < thresh:
                continue
            tie_key = (medoid_item.item_id, medoid_sha, cluster_id)
            if best_slot < 0 or sim > best_sim or (sim == best_sim and tie_key < best_tie):
                best_sim = sim
                best_slot = slot_idx
                best_tie = tie_key

        if best_slot >= 0:
            leaders[best_slot][3].append((item, item_sha))
        else:
            base_cid = f"cluster-{item_sha[:12]}"
            cid = base_cid
            suffix = 2
            while cid in used_cluster_ids:
                cid = f"{base_cid}-{suffix}"
                suffix += 1
            used_cluster_ids.add(cid)
            leaders.append((item, item_sha, cid, [(item, item_sha)]))

    groups: list[TailClusterGroup] = []
    for medoid_item, medoid_sha, cid, member_pairs in leaders:
        member_pairs.sort(key=lambda pair: (pair[0].item_id, pair[1]))
        groups.append(
            TailClusterGroup(
                cluster_id=cid,
                medoid=medoid_item,
                medoid_sha256=medoid_sha,
                members=tuple(pair[0] for pair in member_pairs),
            )
        )

    groups.sort(key=lambda g: (-len(g.members), g.medoid.item_id, g.medoid_sha256, g.cluster_id))
    return tuple(groups)


def _extract_ngrams_with_spans(
    text: str,
    *,
    ngram_range: tuple[int, int],
) -> list[tuple[str, int, int]]:
    """Extract normalized word n-grams along with exact character spans in ``text``."""
    raw_tokens: list[tuple[str, int, int]] = []
    for m in _TOKEN_RE.finditer(text):
        tok = m.group(0).lower().strip("'-_")
        if len(tok) < 2 or _PURE_PUNCT_RE.match(tok):
            continue
        raw_tokens.append((tok, m.start(), m.end()))

    if not raw_tokens:
        return []

    lo, hi = int(ngram_range[0]), int(ngram_range[1])
    out: list[tuple[str, int, int]] = []
    n_tok = len(raw_tokens)
    for k in range(max(1, lo), max(1, hi) + 1):
        if k > n_tok:
            continue
        if k == 1:
            for tok, start, end in raw_tokens:
                if tok in _STOPWORDS:
                    continue
                out.append((tok, start, end))
        else:
            for i in range(n_tok - k + 1):
                if raw_tokens[i][0] in _STOPWORDS or raw_tokens[i + k - 1][0] in _STOPWORDS:
                    continue
                phrase = " ".join(raw_tokens[j][0] for j in range(i, i + k))
                out.append((phrase, raw_tokens[i][1], raw_tokens[i + k - 1][2]))
    return out


def _make_verbatim_snippet(
    item_id: str,
    field_name: str,
    raw_text: str,
    match_start: int,
    match_end: int,
    *,
    left_ctx: int = 36,
    right_ctx: int = 60,
) -> SnippetPointer:
    s0 = max(0, match_start - left_ctx)
    s1 = min(len(raw_text), match_end + right_ctx)
    # Snap outward/inward only within raw_text without changing verbatim slice invariant.
    if s0 > 0:
        while s0 < match_start and not raw_text[s0 - 1].isspace():
            s0 += 1
        if s0 >= match_start:
            s0 = max(0, match_start - left_ctx)
    if s1 < len(raw_text):
        while s1 > match_end and not raw_text[s1].isspace():
            s1 -= 1
        if s1 <= match_end:
            s1 = min(len(raw_text), match_end + right_ctx)
    return SnippetPointer(
        item_id=item_id,
        field=field_name,
        start=s0,
        end=s1,
        snippet=raw_text[s0:s1],
    )


def _compute_view_ctfidf(
    groups: Sequence[TailClusterGroup],
    *,
    view: Literal["structural", "body"],
    top_k: int,
    max_snippets_per_keyword: int,
    ngram_range: tuple[int, int],
    min_df: int,
) -> dict[int, tuple[ClusterKeyword, ...]]:
    """Compute class-based TF-IDF (c-TF-IDF) independently for one text view."""
    n_clusters = len(groups)
    if n_clusters == 0 or top_k <= 0:
        return {}

    cluster_tf: list[Counter[str]] = []
    cluster_df: list[Counter[str]] = []
    # Map (cluster_idx, term) -> ordered list of (item_id, SnippetPointer)
    cluster_term_items: list[dict[str, list[str]]] = []
    cluster_term_snips: list[dict[str, list[SnippetPointer]]] = []
    global_df: Counter[str] = Counter()

    for grp in groups:
        tf_c: Counter[str] = Counter()
        df_c: Counter[str] = Counter()
        term_items: dict[str, list[str]] = defaultdict(list)
        term_snips: dict[str, list[SnippetPointer]] = defaultdict(list)

        for item in grp.members:
            segs = _structural_segments(item) if view == "structural" else _body_segments(item)
            seen_in_item: set[str] = set()
            for field_name, raw_text in segs:
                for term, m_start, m_end in _extract_ngrams_with_spans(raw_text, ngram_range=ngram_range):
                    tf_c[term] += 1
                    if term not in seen_in_item:
                        seen_in_item.add(term)
                        df_c[term] += 1
                        term_items[term].append(item.item_id)
                        if len(term_snips[term]) < max_snippets_per_keyword:
                            term_snips[term].append(
                                _make_verbatim_snippet(item.item_id, field_name, raw_text, m_start, m_end)
                            )
        cluster_tf.append(tf_c)
        cluster_df.append(df_c)
        cluster_term_items.append(term_items)
        cluster_term_snips.append(term_snips)
        global_df.update(df_c)

    vocab = sorted(term for term, cnt in global_df.items() if cnt >= max(1, min_df))
    if not vocab:
        return {i: () for i in range(n_clusters)}

    term_to_idx = {term: idx for idx, term in enumerate(vocab)}
    v_len = len(vocab)
    mat_tf = np.zeros((n_clusters, v_len), dtype=np.float64)
    mat_df = np.zeros((n_clusters, v_len), dtype=np.int64)

    for c_idx in range(n_clusters):
        for term, cnt in cluster_tf[c_idx].items():
            col = term_to_idx.get(term)
            if col is not None:
                mat_tf[c_idx, col] = float(cnt)
                mat_df[c_idx, col] = int(cluster_df[c_idx][term])

    tokens_per_cluster = mat_tf.sum(axis=1)
    active_clusters = [float(x) for x in tokens_per_cluster if x > 0.0]
    if not active_clusters:
        return {i: () for i in range(n_clusters)}

    avg_tokens = max(sum(active_clusters) / float(len(active_clusters)), 1.0)
    total_term_freq = mat_tf.sum(axis=0)
    idf_bertopic = np.log1p(avg_tokens / np.maximum(total_term_freq, 1.0))

    df_clusters = (mat_df > 0).sum(axis=0).astype(np.float64)
    if n_clusters >= 2:
        # Penalize boilerplate shared across multiple clusters while keeping scores positive.
        idf_exclusive = np.log((1.0 + float(n_clusters)) / (0.5 + df_clusters))
    else:
        idf_exclusive = np.ones(v_len, dtype=np.float64)

    out: dict[int, tuple[ClusterKeyword, ...]] = {}
    for c_idx in range(n_clusters):
        n_tok_c = float(tokens_per_cluster[c_idx])
        if n_tok_c <= 0.0:
            out[c_idx] = ()
            continue
        tf_norm = mat_tf[c_idx] / n_tok_c
        scores = tf_norm * idf_bertopic * idf_exclusive

        cand_cols = [j for j in range(v_len) if mat_tf[c_idx, j] > 0.0]
        cand_cols.sort(
            key=lambda j: (
                -round(float(scores[j]), 12),
                -int(mat_df[c_idx, j]),
                -int(mat_tf[c_idx, j]),
                vocab[j],
            )
        )
        kws: list[ClusterKeyword] = []
        for j in cand_cols[:top_k]:
            term = vocab[j]
            kws.append(
                ClusterKeyword(
                    term=term,
                    view=view,
                    score=float(scores[j]),
                    cluster_tf=int(mat_tf[c_idx, j]),
                    cluster_doc_freq=int(mat_df[c_idx, j]),
                    corpus_cluster_freq=int(df_clusters[j]),
                    item_ids=tuple(cluster_term_items[c_idx][term]),
                    snippets=tuple(cluster_term_snips[c_idx][term]),
                )
            )
        out[c_idx] = tuple(kws)
    return out


def _collect_exemplar_snippets(
    grp: TailClusterGroup,
    *,
    max_exemplars: int,
) -> tuple[SnippetPointer, ...]:
    """Attach verbatim exemplar snippet pointers anchored at medoid + canonical members."""
    ordered: list[TailClusterItem] = [grp.medoid]
    medoid_sha = grp.medoid_sha256
    others = [m for m in grp.members if not (m.item_id == grp.medoid.item_id and item_content_sha256(m) == medoid_sha)]
    ordered.extend(others)

    out: list[SnippetPointer] = []
    for item in ordered[: max(1, max_exemplars)]:
        segs = _structural_segments(item) + _body_segments(item)
        if not segs:
            continue
        # Prefer structural_text or body_text when available for richest snippet.
        preferred = sorted(
            segs,
            key=lambda pair: (
                0 if pair[0] == "structural_text" else (1 if pair[0] == "body_text" else 2),
                pair[0],
            ),
        )
        field_name, raw = preferred[0]
        s1 = min(len(raw), 120)
        out.append(
            SnippetPointer(
                item_id=item.item_id,
                field=field_name,
                start=0,
                end=s1,
                snippet=raw[:s1],
            )
        )
    return tuple(out)


def _normalize_to_groups(
    clusters_or_items: Sequence[TailClusterGroup | Sequence[TailClusterItem] | TailClusterItem],
    *,
    similarity_threshold: float,
    similarity_fn: Callable[[TailClusterItem, TailClusterItem], float] | None,
) -> tuple[TailClusterGroup, ...]:
    if not clusters_or_items:
        return ()
    first = clusters_or_items[0]
    if isinstance(first, TailClusterItem):
        items = [x for x in clusters_or_items if isinstance(x, TailClusterItem)]
        if len(items) != len(clusters_or_items):
            raise TypeError("Cannot mix TailClusterItem and group objects in clusters_or_items.")
        return cluster_tail_items(
            items,
            similarity_threshold=similarity_threshold,
            similarity_fn=similarity_fn,
        )

    groups: list[TailClusterGroup] = []
    used_ids: set[str] = set()
    for elem in clusters_or_items:
        if isinstance(elem, TailClusterGroup):
            pairs = _canonical_sort_items(elem.members)
            if not pairs:
                continue
            medoid_item = elem.medoid
            medoid_sha = elem.medoid_sha256 or item_content_sha256(medoid_item)
            cid = elem.cluster_id
        elif isinstance(elem, Sequence) and not isinstance(elem, (str, bytes)):
            pairs = _canonical_sort_items(elem)
            if not pairs:
                continue
            medoid_item, medoid_sha = pairs[0]
            cid = f"cluster-{medoid_sha[:12]}"
        else:
            raise TypeError(f"Unsupported element type in clusters_or_items: {type(elem).__name__}")

        base_cid = cid
        suffix = 2
        while cid in used_ids:
            cid = f"{base_cid}-{suffix}"
            suffix += 1
        used_ids.add(cid)
        groups.append(
            TailClusterGroup(
                cluster_id=cid,
                medoid=medoid_item,
                medoid_sha256=medoid_sha,
                members=tuple(p[0] for p in pairs),
            )
        )

    groups.sort(key=lambda g: (-len(g.members), g.medoid.item_id, g.medoid_sha256, g.cluster_id))
    return tuple(groups)


def explain_tail_clusters(
    clusters_or_items: Sequence[TailClusterGroup | Sequence[TailClusterItem] | TailClusterItem],
    *,
    top_k: int = 8,
    max_snippets_per_keyword: int = 3,
    max_exemplar_snippets: int = 3,
    ngram_range: tuple[int, int] = (1, 1),
    min_df: int = 1,
    similarity_threshold: float = 0.80,
    similarity_fn: Callable[[TailClusterItem, TailClusterItem], float] | None = None,
) -> TailTriageReport:
    """Explain tail clusters via separate structural and body c-TF-IDF keyword views.

    Produces source-linked verbatim snippet pointers, a deterministic SHA-256
    ``report_digest`` invariant to input ordering, and hardcoded review-only
    guards (``auto_promote=False``, ``review_only=True``).
    """
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if min_df < 1:
        raise ValueError(f"min_df must be >= 1, got {min_df}")
    if len(ngram_range) != 2 or not (1 <= int(ngram_range[0]) <= int(ngram_range[1]) <= 3):
        raise ValueError(f"ngram_range must satisfy 1 <= lo <= hi <= 3, got {ngram_range!r}")

    groups = _normalize_to_groups(
        clusters_or_items,
        similarity_threshold=similarity_threshold,
        similarity_fn=similarity_fn,
    )
    if not groups:
        empty_payload = {
            "total_items": 0,
            "cluster_count": 0,
            "similarity_threshold": round(float(similarity_threshold), 6),
            "clusters": [],
            "item_to_cluster": {},
            "auto_promote": False,
            "review_only": True,
        }
        empty_digest = sha256(
            json.dumps(empty_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        return TailTriageReport(
            total_items=0,
            cluster_count=0,
            similarity_threshold=float(similarity_threshold),
            clusters=(),
            item_to_cluster={},
            report_digest=empty_digest,
            auto_promote=False,
            review_only=True,
        )

    struct_kw_map = _compute_view_ctfidf(
        groups,
        view="structural",
        top_k=top_k,
        max_snippets_per_keyword=max_snippets_per_keyword,
        ngram_range=ngram_range,
        min_df=min_df,
    )
    body_kw_map = _compute_view_ctfidf(
        groups,
        view="body",
        top_k=top_k,
        max_snippets_per_keyword=max_snippets_per_keyword,
        ngram_range=ngram_range,
        min_df=min_df,
    )

    summaries: list[TailClusterSummary] = []
    item_to_cluster: dict[str, str] = {}
    total_items = 0

    for c_idx, grp in enumerate(groups):
        total_items += len(grp.members)
        for item in grp.members:
            item_to_cluster[item.item_id] = grp.cluster_id
        summaries.append(
            TailClusterSummary(
                cluster_id=grp.cluster_id,
                medoid_item_id=grp.medoid_item_id,
                medoid_sha256=grp.medoid_sha256,
                item_ids=grp.item_ids,
                item_count=len(grp.members),
                structural_keywords=struct_kw_map.get(c_idx, ()),
                body_keywords=body_kw_map.get(c_idx, ()),
                exemplar_snippets=_collect_exemplar_snippets(grp, max_exemplars=max_exemplar_snippets),
                auto_promote=False,
                review_only=True,
            )
        )

    ordered_mapping = dict(sorted(item_to_cluster.items(), key=lambda kv: kv[0]))
    digest_payload = {
        "total_items": total_items,
        "cluster_count": len(summaries),
        "similarity_threshold": round(float(similarity_threshold), 6),
        "clusters": [s.to_dict() for s in summaries],
        "item_to_cluster": ordered_mapping,
        "auto_promote": False,
        "review_only": True,
    }
    report_digest = sha256(
        json.dumps(digest_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    return TailTriageReport(
        total_items=total_items,
        cluster_count=len(summaries),
        similarity_threshold=float(similarity_threshold),
        clusters=tuple(summaries),
        item_to_cluster=ordered_mapping,
        report_digest=report_digest,
        auto_promote=False,
        review_only=True,
    )


def triage_tail_items(
    items: Sequence[TailClusterItem],
    *,
    similarity_threshold: float = 0.80,
    similarity_fn: Callable[[TailClusterItem, TailClusterItem], float] | None = None,
    top_k: int = 8,
    max_snippets_per_keyword: int = 3,
    max_exemplar_snippets: int = 3,
    ngram_range: tuple[int, int] = (1, 1),
    min_df: int = 1,
) -> TailTriageReport:
    """Cluster unmapped tail items with fixed leader-medoids and return review-only c-TF-IDF triage report."""
    groups = cluster_tail_items(
        items,
        similarity_threshold=similarity_threshold,
        similarity_fn=similarity_fn,
    )
    return explain_tail_clusters(
        groups,
        top_k=top_k,
        max_snippets_per_keyword=max_snippets_per_keyword,
        max_exemplar_snippets=max_exemplar_snippets,
        ngram_range=ngram_range,
        min_df=min_df,
        similarity_threshold=similarity_threshold,
    )

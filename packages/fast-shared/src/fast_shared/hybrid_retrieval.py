"""Pure-NumPy BM25 lexical index, Reciprocal Rank Fusion (RRF), and hybrid retrieval + Laya reranking."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import heapq
import inspect
import math
import re
import threading
from typing import Any, Literal, TypeVar

import numpy as np

from .cpu_kernels import CpuBackendMode, get_cpu_bm25_lib, resolve_cpu_backend
from .embeddings import truncate_and_normalize
from .potas import (
    VALID_DEDUP_POLICIES,
    DedupPolicy,
    MultiMergedTopKResult,
    PoTASCalibrator,
    PoTASConfig,
)
from .refspec_bridge import LayaRerankFusion
from .retrieval_index import (
    VALID_WINDOW_AGGS,
    CompactRetrievalIndex,
    IndexMode,
    WindowAgg,
    _exact_topk_row,
    _fn_accepts_kwarg,
    _normalize_doc_id_map,
    _resolve_allow_filter,
    _resolve_partition_calibrators,
    _validate_potas_int_arg,
    build_engine_index,
    score_document_windows,
    validate_vector_space,
    validate_vector_space_match,
)

RetrievalMode = Literal[
    "auto",
    "dense",
    "bm25",
    "hybrid",
    "dense_rerank",
    "hybrid_rerank",
    "maxsim",
    "margin_maxsim",
    "maxsim_rerank",
    "margin_maxsim_rerank",
]
VALID_RETRIEVAL_MODES: frozenset[str] = frozenset(
    {
        "auto",
        "dense",
        "bm25",
        "hybrid",
        "dense_rerank",
        "hybrid_rerank",
        "maxsim",
        "margin_maxsim",
        "maxsim_rerank",
        "margin_maxsim_rerank",
    }
)
FusionMode = Literal["rrf", "tmm_cc"]
VALID_FUSION_MODES: frozenset[str] = frozenset({"rrf", "tmm_cc"})
GenRMMode = Literal["pointwise", "choice"]
VALID_GENRM_MODES: frozenset[str] = frozenset({"pointwise", "choice"})

# High-frequency function words only; deliberately retains negation and modal terms
# ("no", "not", "without", "unless", "shall", "must") that govern legal/argument polarity.
ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "hers",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "ours",
        "she",
        "so",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "too",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "you",
        "your",
        "yours",
    }
)

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_DocKey = TypeVar("_DocKey")


def tokenize_lexical(
    text: str,
    *,
    lowercase: bool = True,
    stopwords: frozenset[str] | None = None,
    min_token_len: int = 1,
) -> list[str]:
    """Tokenize text into alphanumeric terms for BM25 lexical matching."""
    raw = str(text or "")
    if not raw:
        return []
    prepared = raw.lower() if lowercase else raw
    tokens = _TOKEN_RE.findall(prepared)
    if stopwords is None and min_token_len <= 1:
        return tokens
    eff_min = max(1, int(min_token_len))
    if stopwords is None:
        return [tok for tok in tokens if len(tok) >= eff_min]
    return [tok for tok in tokens if len(tok) >= eff_min and tok not in stopwords]


def _validate_finite_nonneg(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return val


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _normalize_doc_key(raw: Any) -> Any:
    if isinstance(raw, np.integer) and not isinstance(raw, (bool, np.bool_)):
        return int(raw)
    if isinstance(raw, np.str_):
        return str(raw)
    return raw


_BM25_AGG_MODE_TO_ID: dict[str, int] = {
    "maxsim": 0,
    "hybrid": 1,
    "top2_mean": 2,
    "mean": 3,
}


class BM25Index:
    """Fast CSR-packed Okapi/Lucene BM25 lexical index with C++ sparse/Block-Max WAND and multi-window kernels."""

    def __init__(
        self,
        documents: Sequence[str],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        agg: WindowAgg = "maxsim",
        hybrid_alpha: float = 0.7,
        tokenizer: Callable[[str], Sequence[str]] | None = None,
        lowercase: bool = True,
        stopwords: Iterable[str] | None = None,
        min_token_len: int = 1,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
    ) -> None:
        eff_k1 = _validate_finite_nonneg(k1, "k1")
        eff_b = _validate_finite_nonneg(b, "b")
        if eff_b > 1.0:
            raise ValueError(f"b must be in [0.0, 1.0], got {b!r}")
        if agg not in VALID_WINDOW_AGGS:
            raise ValueError(f"agg must be one of {sorted(VALID_WINDOW_AGGS)}, got {agg!r}")
        eff_alpha = float(hybrid_alpha)
        if not math.isfinite(eff_alpha):
            raise ValueError(f"hybrid_alpha must be finite, got {hybrid_alpha!r}")
        eff_min_len = _validate_positive_int(min_token_len, "min_token_len")

        self.k1: float = eff_k1
        self.b: float = eff_b
        self.default_agg: WindowAgg = agg
        self.default_hybrid_alpha: float = eff_alpha
        self.lowercase: bool = bool(lowercase)
        self.min_token_len: int = eff_min_len
        self.stopwords: frozenset[str] | None = (
            frozenset((str(w).lower() if self.lowercase else str(w)) for w in stopwords)
            if stopwords is not None
            else None
        )
        self._custom_tokenizer = tokenizer
        self.cpu_backend: CpuBackendMode = cpu_backend
        self.max_threads: int = int(max_threads)
        self.resolved_cpu_backend: str = resolve_cpu_backend(cpu_backend)
        self._block_size: int = 128
        self._window_to_doc: np.ndarray | None = None
        self._term_blk_offsets: np.ndarray | None = None
        self._blk_max_doc: np.ndarray | None = None
        self._blk_max_score: np.ndarray | None = None
        self._term_max_score: np.ndarray | None = None

        n_windows = len(documents)
        self.num_windows: int = n_windows

        if doc_offsets is not None:
            off_arr = np.ascontiguousarray(doc_offsets, dtype=np.int32)
            if (
                off_arr.ndim != 1
                or off_arr.size < 1
                or int(off_arr[0]) != 0
                or int(off_arr[-1]) != n_windows
                or bool(np.any(np.diff(off_arr) < 0))
            ):
                raise ValueError(
                    f"doc_offsets must be 1D, non-decreasing, start at 0, and end at num_windows={n_windows}"
                )
            self.doc_offsets: np.ndarray | None = off_arr
            self._window_to_doc = np.ascontiguousarray(
                np.repeat(np.arange(off_arr.size - 1, dtype=np.int32), np.diff(off_arr)),
                dtype=np.int32,
            )
            self.num_docs: int = int(off_arr.size) - 1
        else:
            self.doc_offsets = None
            self.num_docs = n_windows

        doc_lengths = np.zeros((n_windows,), dtype=np.int32)
        term_to_id: dict[str, int] = {}
        postings_doc: list[list[int]] = []
        postings_tf: list[list[int]] = []

        for win_idx, text in enumerate(documents):
            tokens = self.tokenize(text)
            doc_lengths[win_idx] = len(tokens)
            if not tokens:
                continue
            tf_counts = Counter(tokens)
            for term, tf in tf_counts.items():
                tid = term_to_id.get(term)
                if tid is None:
                    tid = len(term_to_id)
                    term_to_id[term] = tid
                    postings_doc.append([win_idx])
                    postings_tf.append([tf])
                else:
                    postings_doc[tid].append(win_idx)
                    postings_tf[tid].append(tf)

        self.doc_lengths: np.ndarray = doc_lengths
        self.avgdl: float = float(doc_lengths.mean()) if n_windows > 0 else 0.0
        self.vocab_size: int = len(term_to_id)
        self._term_to_id: dict[str, int] = term_to_id

        if self.vocab_size == 0 or n_windows == 0:
            self._term_offsets = np.zeros((self.vocab_size + 1,), dtype=np.int64)
            self._posting_doc_ids = np.empty((0,), dtype=np.int32)
            self._posting_scores = np.empty((0,), dtype=np.float32)
            self.idf = np.empty((0,), dtype=np.float32)
            return

        dfs = np.empty((self.vocab_size,), dtype=np.int32)
        term_offsets = np.zeros((self.vocab_size + 1,), dtype=np.int64)
        for tid in range(self.vocab_size):
            df = len(postings_doc[tid])
            dfs[tid] = df
            term_offsets[tid + 1] = term_offsets[tid] + df

        nnz = int(term_offsets[-1])
        flat_docs = np.empty((nnz,), dtype=np.int32)
        flat_tfs = np.empty((nnz,), dtype=np.float32)
        for tid in range(self.vocab_size):
            s0 = int(term_offsets[tid])
            s1 = int(term_offsets[tid + 1])
            flat_docs[s0:s1] = postings_doc[tid]
            flat_tfs[s0:s1] = postings_tf[tid]

        # Lucene BM25 non-negative IDF: log(1 + (N - df + 0.5) / (df + 0.5)).
        dfs_f64 = dfs.astype(np.float64)
        idf = np.log1p((float(n_windows) - dfs_f64 + 0.5) / (dfs_f64 + 0.5)).astype(np.float32)

        if self.avgdl > 0.0:
            dl_norm = (
                np.float32(1.0 - eff_b)
                + np.float32(eff_b) * (doc_lengths.astype(np.float32) / np.float32(self.avgdl))
            ).astype(np.float32)
        else:
            dl_norm = np.ones((n_windows,), dtype=np.float32)

        denom = flat_tfs + np.float32(eff_k1) * dl_norm[flat_docs]
        tf_norm = np.where(
            denom > np.float32(0.0),
            (flat_tfs * np.float32(eff_k1 + 1.0)) / denom,
            np.float32(0.0),
        ).astype(np.float32)
        term_ids_per_posting = np.repeat(np.arange(self.vocab_size, dtype=np.int32), dfs)

        self._term_offsets = np.ascontiguousarray(term_offsets, dtype=np.int64)
        self._posting_doc_ids = np.ascontiguousarray(flat_docs, dtype=np.int32)
        self._posting_scores = np.ascontiguousarray(
            (idf[term_ids_per_posting] * tf_norm).astype(np.float32),
            dtype=np.float32,
        )
        self.idf = idf

        if self.doc_offsets is None and self.vocab_size > 0 and n_windows > 0:
            eff_be, lib = get_cpu_bm25_lib(cpu_backend=self.cpu_backend)
            self.resolved_cpu_backend = eff_be
            if lib is not None:
                n_blocks = int(np.sum((dfs.astype(np.int64) + self._block_size - 1) // self._block_size))
                term_blk_offsets = np.empty((self.vocab_size + 1,), dtype=np.int64)
                blk_max_doc = np.empty((max(1, n_blocks),), dtype=np.int32)
                blk_max_score = np.empty((max(1, n_blocks),), dtype=np.float32)
                term_max_score = np.empty((self.vocab_size,), dtype=np.float32)
                lib.fast_cpu_bm25_build_blocks(
                    self._term_offsets.ctypes.data,
                    self._posting_doc_ids.ctypes.data,
                    self._posting_scores.ctypes.data,
                    int(self.vocab_size),
                    int(self._block_size),
                    term_blk_offsets.ctypes.data,
                    blk_max_doc.ctypes.data,
                    blk_max_score.ctypes.data,
                    term_max_score.ctypes.data,
                )
                self._term_blk_offsets = term_blk_offsets
                self._blk_max_doc = blk_max_doc
                self._blk_max_score = blk_max_score
                self._term_max_score = term_max_score

    def tokenize(self, text: str) -> list[str]:
        """Tokenize a single string using the configured tokenizer and filters."""
        if self._custom_tokenizer is None:
            return tokenize_lexical(
                text,
                lowercase=self.lowercase,
                stopwords=self.stopwords,
                min_token_len=self.min_token_len,
            )
        raw_tokens = [str(tok) for tok in self._custom_tokenizer(str(text or ""))]
        if not raw_tokens:
            return []
        if self.lowercase:
            raw_tokens = [tok.lower() for tok in raw_tokens]
        if self.stopwords is None and self.min_token_len <= 1:
            return raw_tokens
        if self.stopwords is None:
            return [tok for tok in raw_tokens if len(tok) >= self.min_token_len]
        return [
            tok
            for tok in raw_tokens
            if len(tok) >= self.min_token_len and tok not in self.stopwords
        ]

    def get_idf(self, term: str) -> float:
        """Return the BM25 IDF weight for ``term`` (0.0 if absent from vocabulary)."""
        key = str(term)
        tid = self._term_to_id.get(key)
        if tid is None and self.lowercase:
            tid = self._term_to_id.get(key.lower())
        if tid is None:
            return 0.0
        return float(self.idf[tid])

    def _score_windows_single(self, query: str) -> np.ndarray:
        scores = np.zeros((self.num_windows,), dtype=np.float32)
        if self.num_windows == 0 or self.vocab_size == 0:
            return scores
        q_tokens = self.tokenize(query)
        if not q_tokens:
            return scores
        q_counts = Counter(q_tokens)
        for term, q_tf in q_counts.items():
            tid = self._term_to_id.get(term)
            if tid is None:
                continue
            s0 = int(self._term_offsets[tid])
            s1 = int(self._term_offsets[tid + 1])
            docs = self._posting_doc_ids[s0:s1]
            vals = self._posting_scores[s0:s1]
            if q_tf == 1:
                scores[docs] += vals
            else:
                scores[docs] += np.float32(q_tf) * vals
        return scores

    def score_all(
        self,
        queries: str | Sequence[str],
        *,
        agg: WindowAgg | None = None,
        hybrid_alpha: float | None = None,
    ) -> np.ndarray:
        """Compute exact BM25 scores `[Q, N_docs]` (`[N_docs]` when ``queries`` is a single string)."""
        was_single = isinstance(queries, str)
        q_list = [queries] if was_single else list(queries)
        q_n = len(q_list)
        if q_n == 0 or self.num_docs == 0:
            empty = np.zeros((q_n, self.num_docs), dtype=np.float32)
            return empty[0] if was_single else empty

        win_scores = np.empty((q_n, self.num_windows), dtype=np.float32)
        for qi, q_str in enumerate(q_list):
            win_scores[qi] = self._score_windows_single(q_str)

        if self.doc_offsets is not None:
            doc_scores = score_document_windows(
                win_scores,
                self.doc_offsets,
                agg=agg or self.default_agg,
                hybrid_alpha=self.default_hybrid_alpha if hybrid_alpha is None else float(hybrid_alpha),
            )
        else:
            doc_scores = win_scores
        return doc_scores[0] if was_single else doc_scores

    def search(
        self,
        queries: str | Sequence[str],
        k: int = 10,
        *,
        positive_only: bool = False,
        agg: WindowAgg | None = None,
        hybrid_alpha: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(top_indices, top_scores)`` of shape ``[Q, k]`` (``[k]`` for single string)."""
        eff_k_req = _validate_positive_int(k, "k")
        eff_agg = agg or self.default_agg
        if eff_agg not in _BM25_AGG_MODE_TO_ID:
            raise ValueError(f"agg must be one of {sorted(VALID_WINDOW_AGGS)}, got {eff_agg!r}")
        eff_alpha = self.default_hybrid_alpha if hybrid_alpha is None else float(hybrid_alpha)
        if not math.isfinite(eff_alpha):
            raise ValueError(f"hybrid_alpha must be finite, got {eff_alpha!r}")

        was_single = isinstance(queries, str)
        q_list = [queries] if was_single else list(queries)
        q_n = len(q_list)

        if q_n == 0 or self.num_docs == 0:
            empty_i = np.full((q_n, eff_k_req), -1, dtype=np.int32)
            empty_s = np.full((q_n, eff_k_req), -1e30, dtype=np.float32)
            return (empty_i[0], empty_s[0]) if was_single else (empty_i, empty_s)

        if self.vocab_size > 0 and self.num_windows > 0:
            eff_be, lib = get_cpu_bm25_lib(cpu_backend=self.cpu_backend)
            self.resolved_cpu_backend = eff_be
            if lib is not None:
                q_offsets = np.zeros((q_n + 1,), dtype=np.int64)
                tids_list: list[int] = []
                tfs_list: list[float] = []
                term_to_id = self._term_to_id
                for qi, q_str in enumerate(q_list):
                    tokens = self.tokenize(q_str)
                    if tokens:
                        counts = Counter(tokens)
                        for term, tf in counts.items():
                            tid = term_to_id.get(term)
                            if tid is not None:
                                tids_list.append(tid)
                                tfs_list.append(float(tf))
                    q_offsets[qi + 1] = len(tids_list)

                q_tids = (
                    np.asarray(tids_list, dtype=np.int32)
                    if tids_list
                    else np.empty((0,), dtype=np.int32)
                )
                q_tfs = (
                    np.asarray(tfs_list, dtype=np.float32)
                    if tfs_list
                    else np.empty((0,), dtype=np.float32)
                )
                out_idx = np.empty((q_n, eff_k_req), dtype=np.int32)
                out_sc = np.empty((q_n, eff_k_req), dtype=np.float32)
                has_blocks = (
                    self.doc_offsets is None
                    and self._term_blk_offsets is not None
                    and self._blk_max_doc is not None
                    and self._blk_max_score is not None
                    and self._term_max_score is not None
                )
                lib.fast_cpu_bm25_topk(
                    self._term_offsets.ctypes.data,
                    self._posting_doc_ids.ctypes.data,
                    self._posting_scores.ctypes.data,
                    self._term_blk_offsets.ctypes.data if has_blocks else 0,
                    self._blk_max_doc.ctypes.data if has_blocks else 0,
                    self._blk_max_score.ctypes.data if has_blocks else 0,
                    self._term_max_score.ctypes.data if has_blocks else 0,
                    self.doc_offsets.ctypes.data if self.doc_offsets is not None else 0,
                    self._window_to_doc.ctypes.data if self._window_to_doc is not None else 0,
                    int(self.num_windows),
                    int(self.num_docs),
                    int(self._block_size),
                    int(_BM25_AGG_MODE_TO_ID[eff_agg]),
                    float(eff_alpha),
                    1 if positive_only else 0,
                    int(q_n),
                    q_offsets.ctypes.data,
                    q_tids.ctypes.data if q_tids.size else 0,
                    q_tfs.ctypes.data if q_tfs.size else 0,
                    int(eff_k_req),
                    int(self.max_threads),
                    out_idx.ctypes.data,
                    out_sc.ctypes.data,
                )
                return (out_idx[0], out_sc[0]) if was_single else (out_idx, out_sc)

        scores = self.score_all(q_list, agg=agg, hybrid_alpha=hybrid_alpha)
        out_idx = np.full((q_n, eff_k_req), -1, dtype=np.int32)
        out_sc = np.full((q_n, eff_k_req), -1e30, dtype=np.float32)
        doc_ids = np.arange(self.num_docs, dtype=np.int32)
        eff_k = min(eff_k_req, self.num_docs)

        for qi in range(q_n):
            row = scores[qi]
            if positive_only:
                pos_mask = row > np.float32(0.0)
                pos_ids = doc_ids[pos_mask]
                if pos_ids.size == 0:
                    continue
                pos_sc = row[pos_mask]
                take = min(eff_k, int(pos_ids.size))
                if take < int(pos_ids.size):
                    part = np.argpartition(-pos_sc, take - 1)[:take]
                    sub_sc = pos_sc[part]
                    sub_id = pos_ids[part]
                    order = np.lexsort((sub_id, -sub_sc))
                else:
                    sub_sc = pos_sc
                    sub_id = pos_ids
                    order = np.lexsort((sub_id, -sub_sc))
                out_idx[qi, :take] = sub_id[order]
                out_sc[qi, :take] = sub_sc[order]
                continue

            if eff_k < self.num_docs:
                part = np.argpartition(-row, eff_k - 1)[:eff_k]
                sub_sc = row[part]
                sub_id = doc_ids[part]
                order = np.lexsort((sub_id, -sub_sc))
                out_idx[qi, :eff_k] = sub_id[order]
                out_sc[qi, :eff_k] = sub_sc[order]
            else:
                order = np.lexsort((doc_ids, -row))[:eff_k]
                out_idx[qi, :eff_k] = doc_ids[order]
                out_sc[qi, :eff_k] = row[order]

        return (out_idx[0], out_sc[0]) if was_single else (out_idx, out_sc)


def rrf_fuse(
    rankings: Sequence[Sequence[_DocKey] | np.ndarray],
    *,
    rrf_k: float = 60.0,
    weights: Sequence[float] | None = None,
    top_k: int | None = None,
) -> list[tuple[_DocKey, float]]:
    """Fuse multiple ranked candidate lists via weighted Reciprocal Rank Fusion.

    Each unique document in list ``r`` at 1-based position ``rank`` receives
    ``weights[r] / (rrf_k + rank)``. Negative integer sentinels (such as ``-1`` padding
    from ``CompactRetrievalIndex.search``) are ignored, duplicate entries inside a single
    ranking keep their first (best) rank, and ties break deterministically by
    ``(-fused_score, best_rank, doc_id)``.
    """
    eff_rrf_k = float(rrf_k)
    if not math.isfinite(eff_rrf_k) or eff_rrf_k <= 0.0:
        raise ValueError(f"rrf_k must be finite and > 0, got {rrf_k!r}")
    if top_k is not None:
        if isinstance(top_k, (bool, np.bool_)) or not isinstance(top_k, (int, np.integer)) or int(top_k) < 0:
            raise ValueError(f"top_k must be a non-negative integer, got {top_k!r}")
        if int(top_k) == 0:
            return []
    if not rankings:
        return []

    if weights is not None:
        if len(weights) != len(rankings):
            raise ValueError(
                f"weights length ({len(weights)}) must match rankings length ({len(rankings)})"
            )
        eff_weights = [_validate_finite_nonneg(w, f"weights[{i}]") for i, w in enumerate(weights)]
    else:
        eff_weights = [1.0] * len(rankings)

    scores: dict[Any, float] = {}
    best_ranks: dict[Any, int] = {}
    first_seen: dict[Any, int] = {}

    for ranking, weight in zip(rankings, eff_weights, strict=True):
        seq = ranking.tolist() if isinstance(ranking, np.ndarray) else ranking
        seen_in_list: set[Any] = set()
        rank = 0
        for raw_id in seq:
            doc_id = _normalize_doc_key(raw_id)
            if isinstance(doc_id, int) and not isinstance(doc_id, bool) and doc_id < 0:
                continue
            if doc_id in seen_in_list:
                continue
            seen_in_list.add(doc_id)
            rank += 1
            contrib = weight / (eff_rrf_k + float(rank)) if weight > 0.0 else 0.0
            if doc_id not in scores:
                scores[doc_id] = contrib
                best_ranks[doc_id] = rank
                first_seen[doc_id] = len(first_seen)
            else:
                scores[doc_id] += contrib
                if rank < best_ranks[doc_id]:
                    best_ranks[doc_id] = rank

    if not scores:
        return []

    keys = list(scores.keys())
    all_ints = all(isinstance(k, int) and not isinstance(k, bool) for k in keys)
    all_strs = all(isinstance(k, str) for k in keys)
    if all_ints or all_strs:
        ordered = sorted(
            keys,
            key=lambda doc_id: (-scores[doc_id], best_ranks[doc_id], doc_id),
        )
    else:
        ordered = sorted(
            keys,
            key=lambda doc_id: (-scores[doc_id], best_ranks[doc_id], first_seen[doc_id]),
        )

    limit = len(ordered) if top_k is None else min(int(top_k), len(ordered))
    return [(doc_id, float(scores[doc_id])) for doc_id in ordered[:limit]]


def rrf_fuse_batch(
    rankings_per_retriever: Sequence[Sequence[Sequence[_DocKey] | np.ndarray] | np.ndarray],
    *,
    rrf_k: float = 60.0,
    weights: Sequence[float] | None = None,
    top_k: int | None = None,
) -> list[list[tuple[_DocKey, float]]]:
    """Batch wrapper over :func:`rrf_fuse` across ``Q`` queries."""
    if not rankings_per_retriever:
        return []
    n_queries = len(rankings_per_retriever[0])
    for idx, batch in enumerate(rankings_per_retriever):
        if len(batch) != n_queries:
            raise ValueError(
                f"Retriever {idx} has {len(batch)} queries, expected {n_queries}"
            )
    return [
        rrf_fuse(
            [batch[qi] for batch in rankings_per_retriever],
            rrf_k=rrf_k,
            weights=weights,
            top_k=top_k,
        )
        for qi in range(n_queries)
    ]


def _validate_tmm_cc_params(
    n_rankings: int,
    *,
    weights: Sequence[float] | None,
    top_k: int | None,
    theoretical_mins: Sequence[float | None] | None,
    eps: float,
) -> tuple[list[float], tuple[float | None, ...], int | None, float]:
    eff_eps = _validate_finite_nonneg(eps, "eps")
    eff_top_k: int | None = None
    if top_k is not None:
        if isinstance(top_k, (bool, np.bool_)) or not isinstance(top_k, (int, np.integer)) or int(top_k) < 0:
            raise ValueError(f"top_k must be a non-negative integer, got {top_k!r}")
        eff_top_k = int(top_k)

    if weights is not None:
        if len(weights) != n_rankings:
            raise ValueError(
                f"weights length ({len(weights)}) must match rankings length ({n_rankings})"
            )
        raw_weights = [_validate_finite_nonneg(w, f"weights[{i}]") for i, w in enumerate(weights)]
        if n_rankings > 0:
            w_sum = math.fsum(raw_weights)
            if not math.isfinite(w_sum) or w_sum <= 0.0:
                raise ValueError("weights must contain at least one positive finite value")
            norm_weights = [w / w_sum for w in raw_weights]
        else:
            norm_weights = []
    else:
        norm_weights = [1.0 / float(n_rankings)] * n_rankings if n_rankings > 0 else []

    if theoretical_mins is not None:
        if len(theoretical_mins) != n_rankings:
            raise ValueError(
                f"theoretical_mins length ({len(theoretical_mins)}) must match rankings length ({n_rankings})"
            )
        parsed_tmins: list[float | None] = []
        for i, tm in enumerate(theoretical_mins):
            if tm is None:
                parsed_tmins.append(None)
            elif isinstance(tm, (bool, np.bool_)) or not isinstance(
                tm, (int, float, np.integer, np.floating)
            ):
                raise ValueError(
                    f"theoretical_mins[{i}] must be a finite number or None, got {tm!r}"
                )
            else:
                tm_f = float(tm)
                if not math.isfinite(tm_f):
                    raise ValueError(
                        f"theoretical_mins[{i}] must be finite or None, got {tm!r}"
                    )
                parsed_tmins.append(tm_f)
        eff_tmins = tuple(parsed_tmins)
    elif n_rankings == 2:
        # Hybrid dense + lexical default (Bruch et al., arXiv:2210.11934v2; verified in Probe 2A):
        # empirical min-max for dense cosine/IP top-k (ranking 0) + theoretical 0.0 floor for BM25 (ranking 1).
        eff_tmins = (None, 0.0)
    else:
        eff_tmins = tuple(None for _ in range(n_rankings))

    return norm_weights, eff_tmins, eff_top_k, eff_eps


def _tmm_cc_fuse_validated(
    rankings_with_scores: Sequence[
        tuple[Sequence[_DocKey] | np.ndarray, Sequence[float] | np.ndarray]
    ],
    *,
    norm_weights: Sequence[float],
    eff_tmins: Sequence[float | None],
    eff_top_k: int | None,
    eff_eps: float,
) -> list[tuple[_DocKey, float]]:
    if not rankings_with_scores or eff_top_k == 0:
        return []

    fused_scores: dict[Any, float] = {}
    all_ints = True
    all_strs = True
    isfinite = math.isfinite

    for r_idx, (entry, weight, tmin_r) in enumerate(
        zip(rankings_with_scores, norm_weights, eff_tmins, strict=True)
    ):
        if isinstance(entry, (str, bytes)) or not isinstance(entry, Sequence) or len(entry) != 2:
            raise ValueError(
                f"rankings_with_scores[{r_idx}] must be a (doc_ids, scores) 2-tuple"
            )
        raw_ids, raw_scs = entry
        if (
            isinstance(raw_ids, (str, bytes))
            or isinstance(raw_scs, (str, bytes))
            or not isinstance(raw_ids, (Sequence, np.ndarray))
            or not isinstance(raw_scs, (Sequence, np.ndarray))
        ):
            raise ValueError(
                f"rankings_with_scores[{r_idx}] doc_ids and scores must be sequences or 1D arrays, not str/bytes"
            )
        if isinstance(raw_ids, np.ndarray) and raw_ids.ndim != 1:
            raise ValueError(
                f"rankings_with_scores[{r_idx}] doc_ids array must be 1D, got shape {raw_ids.shape}"
            )
        if isinstance(raw_scs, np.ndarray) and raw_scs.ndim != 1:
            raise ValueError(
                f"rankings_with_scores[{r_idx}] scores array must be 1D, got shape {raw_scs.shape}"
            )
        if len(raw_ids) != len(raw_scs):
            raise ValueError(
                f"rankings_with_scores[{r_idx}] doc_ids length ({len(raw_ids)}) != scores length ({len(raw_scs)})"
            )
        if len(raw_ids) == 0:
            continue

        dedup: dict[Any, float] = {}
        if (
            isinstance(raw_ids, np.ndarray)
            and isinstance(raw_scs, np.ndarray)
            and raw_ids.dtype.kind in ("i", "u")
            and raw_scs.dtype.kind in ("i", "u", "f")
        ):
            all_strs = False
            for doc_id, sc in zip(raw_ids.tolist(), raw_scs.tolist(), strict=True):
                if doc_id < 0:
                    continue
                if not isfinite(sc):
                    raise ValueError(f"rankings_with_scores[{r_idx}] contains non-finite scores")
                prev = dedup.get(doc_id)
                if prev is None or sc > prev:
                    dedup[doc_id] = float(sc)
        else:
            id_seq = raw_ids.tolist() if isinstance(raw_ids, np.ndarray) else raw_ids
            sc_seq = raw_scs.tolist() if isinstance(raw_scs, np.ndarray) else raw_scs
            for raw_id, raw_sc in zip(id_seq, sc_seq, strict=True):
                doc_id = _normalize_doc_key(raw_id)
                is_int = isinstance(doc_id, int) and not isinstance(doc_id, bool)
                if is_int and doc_id < 0:
                    continue
                if not is_int:
                    all_ints = False
                if not isinstance(doc_id, str):
                    all_strs = False
                if isinstance(raw_sc, (bool, np.bool_)) or not isinstance(
                    raw_sc, (int, float, np.integer, np.floating)
                ):
                    raise ValueError(
                        f"rankings_with_scores[{r_idx}] score must be a finite number, got {raw_sc!r}"
                    )
                sc = float(raw_sc)
                if not isfinite(sc):
                    raise ValueError(
                        f"rankings_with_scores[{r_idx}] contains non-finite score {raw_sc!r}"
                    )
                prev = dedup.get(doc_id)
                if prev is None or sc > prev:
                    dedup[doc_id] = sc

        if not dedup:
            continue

        vals = dedup.values()
        s_min = min(vals)
        s_max = max(vals)
        m_r = s_min if tmin_r is None else (tmin_r if tmin_r < s_min else s_min)
        span = s_max - m_r

        if span <= eff_eps or weight == 0.0:
            if weight == 0.0:
                contrib = 0.0
            else:
                const_norm = (
                    (1.0 if s_max > 0.0 else 0.0)
                    if tmin_r is None
                    else (1.0 if s_max > m_r else 0.0)
                )
                contrib = weight * const_norm
            if not fused_scores:
                fused_scores = {doc_id: contrib for doc_id in dedup}
            else:
                for doc_id in dedup:
                    fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + contrib
        else:
            scale = weight / span
            if not fused_scores:
                fused_scores = {
                    doc_id: (
                        0.0
                        if (val := (sc - m_r) * scale) < 0.0
                        else (weight if val > weight else val)
                    )
                    for doc_id, sc in dedup.items()
                }
            else:
                for doc_id, sc in dedup.items():
                    val = (sc - m_r) * scale
                    if val < 0.0:
                        val = 0.0
                    elif val > weight:
                        val = weight
                    fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + val

    if not fused_scores:
        return []

    limit = len(fused_scores) if eff_top_k is None else min(eff_top_k, len(fused_scores))
    if all_ints or all_strs:
        if limit < len(fused_scores):
            return heapq.nsmallest(limit, fused_scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return sorted(fused_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return sorted(fused_scores.items(), key=lambda kv: -kv[1])[:limit]


def tmm_cc_fuse(
    rankings_with_scores: Sequence[
        tuple[Sequence[_DocKey] | np.ndarray, Sequence[float] | np.ndarray]
    ],
    *,
    weights: Sequence[float] | None = None,
    top_k: int | None = None,
    theoretical_mins: Sequence[float | None] | None = None,
    eps: float = 1e-12,
) -> list[tuple[_DocKey, float]]:
    """Fuse multiple scored rankings via Theoretical-Min-Max Convex Combination (TMM+CC).

    Implements score-aware convex combination (Bruch et al., ``arXiv:2210.11934v2``):
    each ranking ``r`` is normalized to ``[0, 1]`` using effective floor
    ``m_r = min(tmin_r, min(s))`` (or empirical ``min(s)`` when ``tmin_r is None``)
    and empirical ceiling ``M_r = max(s)``, then combined with normalized convex
    weights ``w_r = weights[r] / sum(weights)`` over the union of non-sentinel doc IDs
    (absent docs contribute ``0.0``).

    When ``theoretical_mins is None``:
    - For 2 rankings (standard dense + lexical hybrid), defaults to ``(None, 0.0)``
      (empirical min-max on dense cosine/IP top-k and theoretical ``0.0`` floor on BM25).
    - For ``M != 2`` rankings, defaults to per-ranking empirical min-max ``(None, ...)``.

    Negative integer sentinels (such as ``-1`` padding) are ignored, duplicate doc IDs
    within a single ranking retain their maximum score, and ties break deterministically
    by ``(-fused_score, doc_id)``.
    """
    norm_weights, eff_tmins, eff_top_k, eff_eps = _validate_tmm_cc_params(
        len(rankings_with_scores),
        weights=weights,
        top_k=top_k,
        theoretical_mins=theoretical_mins,
        eps=eps,
    )
    return _tmm_cc_fuse_validated(
        rankings_with_scores,
        norm_weights=norm_weights,
        eff_tmins=eff_tmins,
        eff_top_k=eff_top_k,
        eff_eps=eff_eps,
    )


def tmm_cc_fuse_batch(
    rankings_with_scores_per_retriever: Sequence[
        tuple[
            Sequence[Sequence[_DocKey] | np.ndarray] | np.ndarray,
            Sequence[Sequence[float] | np.ndarray] | np.ndarray,
        ]
    ],
    *,
    weights: Sequence[float] | None = None,
    top_k: int | None = None,
    theoretical_mins: Sequence[float | None] | None = None,
    eps: float = 1e-12,
) -> list[list[tuple[_DocKey, float]]]:
    """Batch wrapper over :func:`tmm_cc_fuse` across ``Q`` queries."""
    norm_weights, eff_tmins, eff_top_k, eff_eps = _validate_tmm_cc_params(
        len(rankings_with_scores_per_retriever),
        weights=weights,
        top_k=top_k,
        theoretical_mins=theoretical_mins,
        eps=eps,
    )
    if not rankings_with_scores_per_retriever:
        return []

    validated_batches: list[tuple[Any, Any]] = []
    n_queries: int | None = None
    for idx, entry in enumerate(rankings_with_scores_per_retriever):
        if isinstance(entry, (str, bytes)) or not isinstance(entry, Sequence) or len(entry) != 2:
            raise ValueError(
                f"Retriever {idx} entry must be a (doc_ids_batch, scores_batch) 2-tuple"
            )
        ids_batch, sc_batch = entry
        if (
            isinstance(ids_batch, (str, bytes))
            or isinstance(sc_batch, (str, bytes))
            or not isinstance(ids_batch, (Sequence, np.ndarray))
            or not isinstance(sc_batch, (Sequence, np.ndarray))
        ):
            raise ValueError(
                f"Retriever {idx} batch doc_ids and scores must be sequences or 2D arrays"
            )
        if isinstance(ids_batch, np.ndarray) and ids_batch.ndim != 2:
            raise ValueError(
                f"Retriever {idx} doc_ids ndarray batch must be 2D [Q, K], got shape {ids_batch.shape}"
            )
        if isinstance(sc_batch, np.ndarray) and sc_batch.ndim != 2:
            raise ValueError(
                f"Retriever {idx} scores ndarray batch must be 2D [Q, K], got shape {sc_batch.shape}"
            )
        if len(ids_batch) != len(sc_batch):
            raise ValueError(
                f"Retriever {idx} doc_ids batch length ({len(ids_batch)}) != scores batch length ({len(sc_batch)})"
            )
        if n_queries is None:
            n_queries = len(ids_batch)
        elif len(ids_batch) != n_queries:
            raise ValueError(
                f"Retriever {idx} has {len(ids_batch)} queries, expected {n_queries}"
            )
        validated_batches.append((ids_batch, sc_batch))

    assert n_queries is not None
    return [
        _tmm_cc_fuse_validated(
            [(ids_b[qi], sc_b[qi]) for ids_b, sc_b in validated_batches],
            norm_weights=norm_weights,
            eff_tmins=eff_tmins,
            eff_top_k=eff_top_k,
            eff_eps=eff_eps,
        )
        for qi in range(n_queries)
    ]


def _compute_rrf_score_from_ranks(
    doc_idx: int,
    d_rank_map: Mapping[int, tuple[int, float]],
    b_rank_map: Mapping[int, tuple[int, float]],
    *,
    rrf_k: float,
    dense_weight: float,
    bm25_weight: float,
) -> float:
    total = 0.0
    d_info = d_rank_map.get(doc_idx)
    if d_info is not None and dense_weight > 0.0:
        total += dense_weight / (rrf_k + float(d_info[0]))
    b_info = b_rank_map.get(doc_idx)
    if b_info is not None and bm25_weight > 0.0:
        total += bm25_weight / (rrf_k + float(b_info[0]))
    return float(total)


@dataclass(frozen=True)
class HybridSearchHit:
    """Detailed per-hit provenance from :meth:`HybridRetrievalPipeline.search_detailed`."""

    doc_idx: int
    doc_id: str
    score: float
    rrf_score: float
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    laya_score: float | None = None
    rerank_decision: str | None = None
    fusion_mode: str | None = None


def _is_laya_reranker_instance(obj: Any) -> bool:
    return isinstance(obj, (LayaRerankFusion, GenRMRerankFusion)) or (
        callable(getattr(obj, "rerank", None))
        and not callable(getattr(obj, "score_noul_batch", None))
        and not callable(getattr(obj, "score_choice_batch", None))
    )


def split_subchunk_spans(
    doc_texts: Sequence[str],
    *,
    sub_chunk_chars: int = 256,
) -> tuple[list[str], np.ndarray]:
    """Split each document/chunk into whitespace-snapped sub-chunks and cumulative ``doc_offsets``."""
    width = max(32, int(sub_chunk_chars))
    sub_texts: list[str] = []
    offsets: list[int] = [0]
    for raw_text in doc_texts:
        txt = str(raw_text or "")
        n = len(txt)
        if n == 0:
            sub_texts.append("")
            offsets.append(len(sub_texts))
            continue
        pos = 0
        count_before = len(sub_texts)
        while pos < n:
            end = min(n, pos + width)
            if end < n:
                floor_snap = pos + int(width * 0.85)
                ws = txt.rfind(" ", floor_snap, end)
                nl = txt.rfind("\n", floor_snap, end)
                snap = max(ws, nl)
                if snap > pos:
                    end = snap + 1
            piece = txt[pos:end]
            if piece.strip():
                sub_texts.append(piece)
            if end >= n:
                break
            pos = end
        if len(sub_texts) == count_before:
            sub_texts.append(txt)
        offsets.append(len(sub_texts))
    return sub_texts, np.asarray(offsets, dtype=np.int32)


def _group_doc_indices_for_contextual(
    n_docs: int,
    doc_titles: Sequence[str] | None,
    doc_ids: Sequence[str] | None,
) -> list[list[int]]:
    """Group parent chunks belonging to the same source document in contiguous order."""
    if n_docs == 0:
        return []
    groups: list[list[int]] = []
    cur_key: str | None = None
    for idx in range(n_docs):
        if doc_titles is not None:
            key = str(doc_titles[idx])
        elif doc_ids is not None:
            raw_id = str(doc_ids[idx])
            key = raw_id.split("#", 1)[0] if "#" in raw_id else raw_id
        else:
            key = str(idx)
        if not groups or key != cur_key:
            groups.append([idx])
            cur_key = key
        else:
            groups[-1].append(idx)
    return groups


def encode_contextual_subchunks(
    encoder: Any,
    doc_texts: Sequence[str],
    *,
    doc_ids: Sequence[str] | None = None,
    doc_titles: Sequence[str | None] | None = None,
    sub_chunk_chars: int = 256,
    context_tokens: int = 4096,
    repeat_header_tokens: int = 128,
    dimensions: int | None = None,
    encode_mode: str | None = None,
    batch_size: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode sub-chunks (`sub_chunk_chars=256`) returning `(vecs [W, D], parent_offsets [N+1])` (`fs-pr2h`)."""
    n_docs = len(doc_texts)
    sub_texts, parent_offsets = split_subchunk_spans(doc_texts, sub_chunk_chars=sub_chunk_chars)
    if n_docs == 0:
        dim = int(dimensions if dimensions is not None else getattr(encoder, "dim", getattr(encoder, "max_dim", 1)))
        return np.empty((0, dim), dtype=np.float32), parent_offsets

    tok = getattr(encoder, "tokenizer", None)
    has_contextual = (
        tok is not None
        and callable(getattr(tok, "_pack_context_windows", None))
        and callable(getattr(encoder, "encode_contextual_chunks", None))
    )
    if has_contextual:
        str_titles = ["" if t is None else str(t) for t in doc_titles] if doc_titles is not None else None
        groups = _group_doc_indices_for_contextual(n_docs, str_titles, doc_ids)
        win_chunks: list[list[str]] = []
        win_meta: list[tuple[int, int]] = []
        for grp in groups:
            grp_subs: list[str] = []
            for p_idx in grp:
                s0 = int(parent_offsets[p_idx])
                s1 = int(parent_offsets[p_idx + 1])
                grp_subs.extend(sub_texts[s0:s1])
            rep_arg: int | list[int] = int(repeat_header_tokens)
            raw_tok = getattr(tok, "_tokenizer", None)
            if raw_tok is not None and int(repeat_header_tokens) > 0 and doc_texts[grp[0]]:
                rep_arg = list(
                    raw_tok.encode(str(doc_texts[grp[0]]), add_special_tokens=False).ids[
                        : int(repeat_header_tokens)
                    ]
                )
            packed = tok._pack_context_windows(
                grp_subs,
                context_tokens=int(context_tokens),
                repeat_header_tokens=rep_arg,
            )
            for w in packed:
                win_chunks.append(list(w.chunks))
                win_meta.append((int(w.emit_start), len(w.spans)))

        ctx_kw: dict[str, Any] = {
            "batch_size": max(1, int(batch_size)),
            "max_length": int(context_tokens),
            "output_dtype": "float32",
            "normalize": True,
        }
        if dimensions is not None:
            ctx_kw["dimensions"] = int(dimensions)
        if encode_mode is not None:
            ctx_kw["mode"] = encode_mode
        mats = encoder.encode_contextual_chunks(win_chunks, **ctx_kw)
        parts: list[np.ndarray] = []
        for mat, (emit_start, n_body) in zip(mats, win_meta, strict=True):
            arr = np.asarray(mat, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            parts.append(arr[emit_start : emit_start + n_body])
        vecs = np.vstack(parts)
    else:
        kw: dict[str, Any] = {}
        if encode_mode is not None:
            kw["mode"] = encode_mode
        if dimensions is not None and getattr(encoder, "is_mrl_trained", False):
            kw["dimensions"] = int(dimensions)
        if callable(getattr(encoder, "encode_documents", None)):
            vecs = encoder.encode_documents(sub_texts, **kw)
        elif callable(getattr(encoder, "encode_corpus", None)):
            vecs = encoder.encode_corpus(sub_texts, **kw)
        elif callable(getattr(encoder, "encode_texts", None)):
            vecs = encoder.encode_texts(sub_texts, **kw)
        else:
            raise TypeError(
                f"Encoder {type(encoder).__name__!r} must implement encode_documents, encode_corpus, or encode_texts"
            )
        if dimensions is not None and vecs.shape[1] != int(dimensions):
            vecs = truncate_and_normalize(vecs.astype(np.float32, copy=False), int(dimensions))
    return np.ascontiguousarray(vecs, dtype=np.float32), parent_offsets


def build_contextual_subchunk_index(
    encoder: Any,
    doc_texts: Sequence[str],
    *,
    doc_ids: Sequence[str] | None = None,
    doc_titles: Sequence[str | None] | None = None,
    sub_chunk_chars: int = 256,
    context_tokens: int = 4096,
    repeat_header_tokens: int = 128,
    index_mode: IndexMode = "int8",
    mrl_dim: int | None = None,
    binary_bits: int | None = None,
    agg: WindowAgg = "maxsim",
    hybrid_alpha: float = 0.7,
    use_neon: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
    encode_mode: str | None = None,
    batch_size: int = 4,
    include_rerank_fp16: bool = False,
) -> CompactRetrievalIndex:
    """Encode sub-chunks (`sub_chunk_chars=256`) into a multi-vector ``CompactRetrievalIndex``."""
    vecs, parent_offsets = encode_contextual_subchunks(
        encoder,
        doc_texts,
        doc_ids=doc_ids,
        doc_titles=doc_titles,
        sub_chunk_chars=sub_chunk_chars,
        context_tokens=context_tokens,
        repeat_header_tokens=repeat_header_tokens,
        dimensions=None,
        encode_mode=encode_mode,
        batch_size=batch_size,
    )

    return CompactRetrievalIndex(
        vecs,
        doc_offsets=parent_offsets,
        mode=index_mode,
        is_mrl_trained=bool(getattr(encoder, "is_mrl_trained", False)),
        mrl_dim=mrl_dim,
        binary_bits=binary_bits,
        agg=agg,
        hybrid_alpha=hybrid_alpha,
        use_neon=use_neon,
        cpu_backend=cpu_backend,
        max_threads=max_threads,
        include_rerank_fp16=include_rerank_fp16,
    )


def compute_margin_escalation_mask(
    scores: np.ndarray,
    *,
    margin_threshold: float = 0.04,
    margin_gap_rank: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(escalate_mask, margins)`` where ``margin = top1 - top(1 + margin_gap_rank)``."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    q_n = int(arr.shape[0])
    if q_n == 0 or int(arr.shape[1]) <= 1:
        zeros = np.zeros((q_n,), dtype=np.float64)
        return np.zeros((q_n,), dtype=bool), zeros

    thr = float(margin_threshold)
    gap = max(1, int(margin_gap_rank))
    valid_mask = np.isfinite(arr) & (arr > -1e20)
    if np.all(valid_mask):
        eff_gap = min(gap, int(arr.shape[1]) - 1)
        desc = np.sort(arr, axis=1)[:, ::-1]
        margins = desc[:, 0] - desc[:, eff_gap]
        return margins <= thr, margins

    margins = np.zeros((q_n,), dtype=np.float64)
    mask = np.zeros((q_n,), dtype=bool)
    for qi in range(q_n):
        row = arr[qi]
        if np.isnan(row).any():
            margins[qi] = 0.0
            mask[qi] = True
            continue
        valid = row[valid_mask[qi]]
        if valid.size < 2:
            margins[qi] = 0.0
            mask[qi] = True
            continue
        desc_row = np.sort(valid)[::-1]
        eff_r = min(gap, int(valid.size) - 1)
        m_val = float(desc_row[0] - desc_row[eff_r])
        margins[qi] = m_val
        mask[qi] = m_val <= thr
    return mask, margins


DEFAULT_GENRM_RERANK_SYSTEM = (
    "You are a precision legal and scientific evidence verifier. "
    "Determine whether the TARGET PASSAGE (interpreted using its document header and surrounding context) "
    "contains direct evidence, facts, rules, or clauses that answer, support, refute, or directly address the query."
)

DEFAULT_GENRM_CHOICE_RERANK_SYSTEM = (
    "You are a precision multi-document reranker. "
    "Given a user query and labeled candidate passages (preserving each candidate's document header and surrounding context), "
    "select the single uppercase option letter that best answers or provides direct evidence for the query."
)

DEFAULT_GENRM_CHOICE_MAX_CAND_CHARS: int = 1200


def _inspect_choice_fn_kwargs(fn: Any) -> tuple[frozenset[str] | None, bool]:
    """Inspect keyword-bindable parameter names and ``**kwargs`` support without caching bound methods.

    Calling ``inspect.signature`` directly avoids pinning bound ``GenRMScorer`` instances (and their
    multi-GB MLX engines) inside a global ``lru_cache``. Returns ``(None, False)`` if signature
    introspection is unavailable (e.g. C extensions), otherwise ``(explicit_kw_names, has_varkw)``
    strictly filtered to ``POSITIONAL_OR_KEYWORD`` / ``KEYWORD_ONLY`` parameters.
    """
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None, False
    explicit_kw: set[str] = set()
    has_varkw = False
    for name, param in sig.parameters.items():
        if param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            explicit_kw.add(name)
        elif param.kind is inspect.Parameter.VAR_KEYWORD:
            has_varkw = True
    return frozenset(explicit_kw), has_varkw


class GenRMRerankFusion:
    """Context-preserving Generative Reward Model candidate reranker via 1-pass calibrated logprobs.

    Accepts a ``GenRMScorer`` (or compatible scorer implementing ``score_yes_no_logprob`` /
    ``rerank_passages_choice``), a ``FastQwen3Engine`` (wrapped automatically in ``GenRMScorer``),
    a lazy ``scorer_factory``, or a simple callable ``scorer(query, candidates) -> Sequence[float]``.

    Supports two scoring modes via ``genrm_mode``:
      - ``"pointwise"`` (default): scores each candidate independently via ``score_yes_no_logprob``
        preserving document header anchor plus preceding/following context around ``[TARGET PASSAGE]``.
        Recommended when strict ``>= 90%`` No-Gold abstention AUROC (via ``-max P(Yes)``) is primary.
      - ``"choice"`` (opt-in): scores up to ``K = 2..8`` candidates in a single listwise uppercase
        ``A..H`` (+ optional null-anchor ``None``) pass via ``rerank_passages_choice``, with optional
        two-order swap averaging (``two_order=True``) and full ``B > 8`` batching via ``rerank_batch``.
    """

    def __init__(
        self,
        scorer: Any | None = None,
        *,
        scorer_factory: Callable[[], Any] | None = None,
        max_rerank: int = 12,
        prior_weight: float | None = None,
        choice_prior_weight: float = 0.10,
        deduplicate_labels: bool = False,
        attach_score: bool = True,
        attach_confidence: bool = True,
        max_passage_chars: int = 1600,
        max_header_chars: int = 450,
        max_neighbor_chars: int = 300,
        high_confidence_threshold: float = 0.70,
        low_confidence_threshold: float = 0.35,
        system_prompt: str | None = None,
        verdict_suffix: str | None = None,
        fallback_on_error: bool = False,
        genrm_mode: GenRMMode = "pointwise",
        include_none: bool = True,
        two_order: bool = False,
        batch_size: int | None = None,
        max_choice_cand_chars: int | None = None,
        choice_max_cand_chars: int | None = None,
        choice_dedup_headers: bool = True,
        choice_passage_budget: int | None = None,
        abstain_none_tau: float | None = None,
        rubric: str | None = None,
    ) -> None:
        if scorer is not None and scorer_factory is not None:
            raise ValueError("Provide at most one of `scorer` or `scorer_factory`")
        if scorer_factory is not None and not callable(scorer_factory):
            raise TypeError("`scorer_factory` must be callable")
        if genrm_mode not in VALID_GENRM_MODES:
            raise ValueError(
                f"genrm_mode must be one of {sorted(VALID_GENRM_MODES)}, got {genrm_mode!r}"
            )
        if batch_size is not None:
            _validate_positive_int(batch_size, "batch_size")
        if max_choice_cand_chars is not None and (
            isinstance(max_choice_cand_chars, (bool, np.bool_))
            or not isinstance(max_choice_cand_chars, (int, np.integer))
            or int(max_choice_cand_chars) < 0
        ):
            raise ValueError(
                f"max_choice_cand_chars must be a non-negative integer, got {max_choice_cand_chars!r}"
            )
        if choice_max_cand_chars is not None and (
            isinstance(choice_max_cand_chars, (bool, np.bool_))
            or not isinstance(choice_max_cand_chars, (int, np.integer))
            or int(choice_max_cand_chars) < 0
        ):
            raise ValueError(
                f"choice_max_cand_chars must be a non-negative integer, got {choice_max_cand_chars!r}"
            )
        if (
            max_choice_cand_chars is not None
            and choice_max_cand_chars is not None
            and int(max_choice_cand_chars) != int(choice_max_cand_chars)
        ):
            raise ValueError(
                f"Conflicting max_choice_cand_chars ({max_choice_cand_chars!r}) and "
                f"choice_max_cand_chars ({choice_max_cand_chars!r})"
            )
        eff_choice_max_cand_chars: int | None = (
            int(choice_max_cand_chars)
            if choice_max_cand_chars is not None
            else (int(max_choice_cand_chars) if max_choice_cand_chars is not None else None)
        )
        eff_choice_passage_budget: int | None = (
            _validate_positive_int(choice_passage_budget, "choice_passage_budget")
            if choice_passage_budget is not None
            else None
        )
        eff_abstain_none_tau: float | None = None
        if abstain_none_tau is not None:
            if isinstance(abstain_none_tau, (bool, np.bool_)):
                raise ValueError(
                    f"abstain_none_tau must be a finite probability in [0.0, 1.0], got {abstain_none_tau!r}"
                )
            try:
                tau_f = float(abstain_none_tau)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"abstain_none_tau must be a finite probability in [0.0, 1.0], got {abstain_none_tau!r}"
                ) from exc
            if not math.isfinite(tau_f) or tau_f < 0.0 or tau_f > 1.0:
                raise ValueError(
                    f"abstain_none_tau must be finite and in [0.0, 1.0], got {abstain_none_tau!r}"
                )
            if not include_none:
                raise ValueError("abstain_none_tau requires include_none=True")
            eff_abstain_none_tau = tau_f
        choice_prior_w = _validate_finite_nonneg(choice_prior_weight, "choice_prior_weight")
        if choice_prior_w > 1.0:
            raise ValueError(f"choice_prior_weight must be in [0.0, 1.0], got {choice_prior_weight!r}")
        raw_prior_w = (
            choice_prior_w
            if (prior_weight is None and genrm_mode == "choice")
            else (0.35 if prior_weight is None else prior_weight)
        )
        prior_w = _validate_finite_nonneg(raw_prior_w, "prior_weight")
        if prior_w > 1.0:
            raise ValueError(f"prior_weight must be in [0.0, 1.0], got {prior_weight!r}")
        hi_thr = _validate_finite_nonneg(high_confidence_threshold, "high_confidence_threshold")
        lo_thr = _validate_finite_nonneg(low_confidence_threshold, "low_confidence_threshold")
        if lo_thr > hi_thr or hi_thr > 1.0:
            raise ValueError(
                f"thresholds must satisfy 0.0 <= low <= high <= 1.0, got ({lo_thr!r}, {hi_thr!r})"
            )

        self._scorer: Any | None = scorer
        self._scorer_factory: Callable[[], Any] | None = scorer_factory
        self._owns_scorer: bool = False
        self._lock = threading.Lock()

        self.genrm_mode: GenRMMode = genrm_mode
        self.include_none: bool = bool(include_none)
        self.two_order: bool = bool(two_order)
        self.batch_size: int | None = int(batch_size) if batch_size is not None else None
        self.choice_max_cand_chars: int | None = eff_choice_max_cand_chars
        self.choice_dedup_headers: bool = bool(choice_dedup_headers)
        self.choice_passage_budget: int | None = eff_choice_passage_budget
        self.abstain_none_tau: float | None = eff_abstain_none_tau
        self.rubric: str | None = str(rubric) if rubric is not None else None
        self.last_choice_telemetry: list[dict[str, Any]] = []

        self.max_rerank: int = _validate_positive_int(max_rerank, "max_rerank")
        self.prior_weight: float = prior_w
        self.choice_prior_weight: float = choice_prior_w
        self.deduplicate_labels: bool = bool(deduplicate_labels)
        self.attach_score: bool = bool(attach_score)
        self.attach_confidence: bool = bool(attach_confidence)
        self.max_passage_chars: int = max(0, int(max_passage_chars))
        self.max_header_chars: int = max(0, int(max_header_chars))
        self.max_neighbor_chars: int = max(0, int(max_neighbor_chars))
        self.high_confidence_threshold: float = hi_thr
        self.low_confidence_threshold: float = lo_thr
        if system_prompt is None:
            self.system_prompt: str = (
                DEFAULT_GENRM_CHOICE_RERANK_SYSTEM
                if genrm_mode == "choice"
                else DEFAULT_GENRM_RERANK_SYSTEM
            )
        else:
            self.system_prompt = str(system_prompt)
        if verdict_suffix is None:
            self.verdict_suffix: str = "Answer:" if genrm_mode == "choice" else "Relevant (Yes or No):"
        else:
            self.verdict_suffix = str(verdict_suffix)
        self.fallback_on_error: bool = bool(fallback_on_error)

    @property
    def max_choice_cand_chars(self) -> int | None:
        return self.choice_max_cand_chars

    @max_choice_cand_chars.setter
    def max_choice_cand_chars(self, value: int | None) -> None:
        if value is not None and (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or int(value) < 0
        ):
            raise ValueError(
                f"max_choice_cand_chars must be a non-negative integer, got {value!r}"
            )
        self.choice_max_cand_chars = int(value) if value is not None else None

    @property
    def is_initialized(self) -> bool:
        return self._scorer is not None

    def _get_scorer(self) -> Any:
        sc = self._scorer
        if sc is not None:
            return sc
        with self._lock:
            sc = self._scorer
            if sc is not None:
                return sc
            if self._scorer_factory is not None:
                created = self._scorer_factory()
                sc = self._wrap_if_engine(created, batch_size=self.batch_size)
                self._scorer = sc
                self._owns_scorer = True
                return sc
            from fast_decision_models.genrm import GenRMScorer

            sc = GenRMScorer(batch_size=8 if self.batch_size is None else self.batch_size)
            self._scorer = sc
            self._owns_scorer = True
            return sc

    @staticmethod
    def _wrap_if_engine(obj: Any, *, batch_size: int | None = None) -> Any:
        if (
            callable(getattr(obj, "score_yes_no_logprob", None))
            or callable(getattr(obj, "rerank_passages_choice", None))
            or (callable(obj) and not hasattr(obj, "encode_chat"))
        ):
            return obj
        tok = getattr(obj, "tokenizer", None)
        if tok is not None and hasattr(obj, "model") and callable(getattr(tok, "encode_chat", None)):
            if "channel_open_id" in getattr(tok, "__dict__", {}) or type(tok).__name__.startswith("FastGemma4"):
                raise TypeError(
                    f"GenRMScorer requires a chat/logprob Qwen-compatible engine, got {type(obj).__name__!r}"
                )
            from fast_decision_models.genrm import GenRMScorer

            return GenRMScorer(engine=obj, batch_size=8 if batch_size is None else batch_size)
        if tok is not None and hasattr(obj, "model"):
            raise TypeError(
                f"GenRMRerankFusion engine wrapper requires tokenizer.encode_chat, got {type(obj).__name__!r}"
            )
        return obj

    def _classify_decision(
        self, score: float
    ) -> Literal["high_confidence", "disambiguate", "low_confidence"]:
        if score >= self.high_confidence_threshold:
            return "high_confidence"
        if score < self.low_confidence_threshold:
            return "low_confidence"
        return "disambiguate"

    def _dedup_head_labels(self, head: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        if not self.deduplicate_labels or len(head) <= 1:
            return list(head)
        counts: dict[str, int] = {}
        for c in head:
            lbl = str(c.get("label") or c.get("id") or "document")
            counts[lbl] = counts.get(lbl, 0) + 1
        if not any(cnt > 1 for cnt in counts.values()):
            return list(head)
        prompt_head: list[dict[str, Any]] = []
        for pos, c in enumerate(head):
            lbl = str(c.get("label") or c.get("id") or "document")
            if counts[lbl] > 1:
                c_copy = dict(c)
                suffix = c.get("doc_idx", c.get("id", pos))
                c_copy["label"] = f"{lbl} [#{suffix}]"
                prompt_head.append(c_copy)
            else:
                prompt_head.append(c)
        return prompt_head

    def format_candidate_prompt(self, query: str, cand: Mapping[str, Any]) -> str:
        """Build a context-preserving verification prompt with document header and neighbors."""
        doc_label = str(cand.get("label") or cand.get("id") or "document")
        header = str(cand.get("header") or "").strip() or str(cand.get("doc_header") or "").strip()
        if self.max_header_chars > 0 and len(header) > self.max_header_chars:
            header = header[: self.max_header_chars].strip()
        prev_ctx = str(cand.get("prev_text") or "").strip()
        if self.max_neighbor_chars > 0 and len(prev_ctx) > self.max_neighbor_chars:
            prev_ctx = prev_ctx[-self.max_neighbor_chars :].strip()
        next_ctx = str(cand.get("next_text") or "").strip()
        if self.max_neighbor_chars > 0 and len(next_ctx) > self.max_neighbor_chars:
            next_ctx = next_ctx[: self.max_neighbor_chars].strip()
        passage = str(cand.get("definition") or "").strip() or str(cand.get("text") or "").strip()
        if self.max_passage_chars > 0 and len(passage) > self.max_passage_chars:
            passage = passage[: self.max_passage_chars].strip()

        parts = [f"Query: {str(query or '').strip()}", f"Document: {doc_label}"]
        if header and header != passage[: len(header)]:
            parts.append(f"Document Header Anchor:\n{header}")
        if prev_ctx:
            parts.append(f"Context Immediately Before Target:\n{prev_ctx}")
        parts.append(f"[TARGET PASSAGE]\n{passage}\n[/TARGET PASSAGE]")
        if next_ctx:
            parts.append(f"Context Immediately After Target:\n{next_ctx}")
        parts.append(
            "Question: Does [TARGET PASSAGE] directly answer, support, refute, or provide key evidence for the Query?"
        )
        return "\n\n".join(parts)

    def format_choice_candidate(self, cand: Mapping[str, Any]) -> str:
        """Build a compact context-preserving candidate block for 1-pass choice reranking."""
        doc_label = str(cand.get("label") or cand.get("id") or "document")
        if self.choice_passage_budget is not None:
            if self.choice_max_cand_chars is None:
                eff_budget = self.choice_passage_budget
            elif self.choice_max_cand_chars == 0:
                eff_budget = 0
            else:
                eff_budget = max(self.choice_max_cand_chars, self.choice_passage_budget)
        elif self.choice_max_cand_chars is not None:
            eff_budget = self.choice_max_cand_chars
        else:
            eff_budget = min(self.max_passage_chars, 800) if self.max_passage_chars > 0 else 800
        header = str(cand.get("header") or "").strip() or str(cand.get("doc_header") or "").strip()
        hdr_cap = (
            min(self.max_header_chars, max(120, eff_budget // 4))
            if self.max_header_chars > 0 and eff_budget > 0
            else self.max_header_chars
        )
        if hdr_cap > 0 and len(header) > hdr_cap:
            header = header[:hdr_cap].strip()
        nbr_cap = (
            min(self.max_neighbor_chars, max(80, eff_budget // 6))
            if self.max_neighbor_chars > 0 and eff_budget > 0
            else self.max_neighbor_chars
        )
        prev_ctx = str(cand.get("prev_text") or "").strip()
        if nbr_cap > 0 and len(prev_ctx) > nbr_cap:
            prev_ctx = prev_ctx[-nbr_cap:].strip()
        next_ctx = str(cand.get("next_text") or "").strip()
        if nbr_cap > 0 and len(next_ctx) > nbr_cap:
            next_ctx = next_ctx[:nbr_cap].strip()
        passage = str(cand.get("definition") or "").strip() or str(cand.get("text") or "").strip()
        if eff_budget > 0 and len(passage) > eff_budget:
            head_n = int(eff_budget * 0.65)
            tail_n = eff_budget - head_n - 15
            if tail_n > 0:
                passage = f"{passage[:head_n]}\n[...truncated...]\n{passage[-tail_n:]}"
            else:
                passage = passage[:eff_budget].strip()

        parts = [f"Document: {doc_label}"]
        if header and header != passage[: len(header)]:
            parts.append(f"Header: {header}")
        if prev_ctx:
            parts.append(f"Before: {prev_ctx}")
        parts.append(passage if passage else "(empty candidate)")
        if next_ctx:
            parts.append(f"After: {next_ctx}")
        return "\n".join(parts)

    @staticmethod
    def _normalize_choice_candidate(cand: Mapping[str, Any]) -> dict[str, Any]:
        """Normalize a candidate mapping into raw dict fields for ``fs-e6tn`` choice rerankers.

        Starts from a shallow non-mutating copy to preserve caller metadata (e.g. ``citation``,
        ``title``, ``section``), preserves full untruncated passage text, maps ``doc_header`` ->
        ``header`` and ``definition`` -> ``text``, and drops ``definition`` so a whitespace-only
        ``definition`` cannot shadow ``text`` in ``fast_decision_models.genrm``.
        """
        out: dict[str, Any] = dict(cand)
        raw_header = cand.get("header")
        if raw_header is None or not str(raw_header).strip():
            raw_header = cand.get("doc_header")
        if raw_header is not None and str(raw_header).strip():
            out["header"] = str(raw_header)
        else:
            out.pop("header", None)

        raw_def = cand.get("definition")
        raw_txt = cand.get("text")
        if raw_def is not None and str(raw_def).strip():
            out["text"] = str(raw_def)
        elif raw_txt is not None:
            out["text"] = str(raw_txt)
        else:
            out["text"] = ""
        out.pop("definition", None)

        for key in ("label", "doc_id", "id", "prev_text", "next_text"):
            val = out.get(key)
            if val is None or not str(val).strip():
                out.pop(key, None)
            else:
                out[key] = str(val)
        return out

    @staticmethod
    def _choice_effective_confidence(
        prob: float, *, n_candidates: int, none_prob: float | None
    ) -> float:
        """Map a (K+1)-way simplex choice probability onto pointwise-equivalent [0, 1] confidence.

        Computes the 2-way odds-equivalent probability against the mean alternative on the
        M-way simplex (exact identity at M=2, exact 0.50 at uniform 1/M) and caps by
        ``prob / (prob + none_prob)`` when a None anchor is present.
        """
        p = float(min(1.0, max(0.0, prob)))
        m_opts = max(2, int(n_candidates) + (1 if none_prob is not None else 0))
        denom = 1.0 + float(m_opts - 2) * p
        p_simplex = (float(m_opts - 1) * p) / denom if denom > 1e-12 else 0.0
        if none_prob is not None:
            np_val = float(min(1.0, max(0.0, none_prob)))
            pair_sum = p + np_val
            p_vs_none = (p / pair_sum) if pair_sum > 1e-12 else 0.0
            return float(min(p_simplex, p_vs_none))
        return float(p_simplex)

    def _finalize_scored_query(
        self,
        head: Sequence[dict[str, Any]],
        tail: Sequence[dict[str, Any]],
        probs: Sequence[float],
        *,
        eff_limit: int,
        none_prob: float | None = None,
        fwd_rev_agree: bool | None = None,
        is_choice_simplex: bool | None = None,
        abstain: bool | None = None,
        abstain_reason: str | None = None,
        calibrated_none_prob: float | None = None,
        none_log_odds: float | None = None,
    ) -> list[dict[str, Any]]:
        rerank_n = len(head)
        use_choice_simplex = (
            (self.genrm_mode == "choice" and rerank_n >= 2)
            if is_choice_simplex is None
            else bool(is_choice_simplex)
        )
        w_g = 1.0 - self.prior_weight
        choice_scale = 1.0
        if use_choice_simplex:
            max_prob = max((float(p) for p in probs), default=0.0)
            choice_scale = max(max_prob, float(none_prob) if none_prob is not None else 0.0)

        scored_head: list[tuple[float, float, int, dict[str, Any]]] = []
        for pos, (card, prob) in enumerate(zip(head, probs, strict=True)):
            prior = 1.0 - (float(pos) / float(max(1, rerank_n)))
            score_for_blend = (
                (prob / choice_scale if choice_scale > 1e-12 else 0.0)
                if use_choice_simplex
                else prob
            )
            blended = w_g * score_for_blend + self.prior_weight * prior
            if self.attach_score:
                card["layaScore"] = prob
                card["genrmScore"] = prob
            if self.attach_confidence:
                conf = (
                    self._choice_effective_confidence(
                        prob, n_candidates=rerank_n, none_prob=none_prob
                    )
                    if use_choice_simplex
                    else prob
                )
                card["rerankConfidence"] = conf
                card["rerankDecision"] = (
                    "abstain" if abstain is True else self._classify_decision(conf)
                )
                if none_prob is not None:
                    card["genrmNoneProb"] = float(none_prob)
                if fwd_rev_agree is not None:
                    card["genrmFwdRevAgree"] = bool(fwd_rev_agree)
            elif abstain is True:
                card["rerankDecision"] = "abstain"
            if abstain is not None:
                card["genrmAbstain"] = bool(abstain)
                card["genrmAbstainReason"] = (
                    str(abstain_reason) if abstain_reason is not None else None
                )
            if calibrated_none_prob is not None and math.isfinite(float(calibrated_none_prob)):
                card["genrmCalibratedNoneProb"] = float(calibrated_none_prob)
            if none_log_odds is not None and math.isfinite(float(none_log_odds)):
                card["genrmNoneLogOdds"] = float(none_log_odds)
            scored_head.append((blended, prob, -pos, card))

        scored_head.sort(key=lambda tup: (-tup[0], -tup[1], -tup[2]))
        ordered = [tup[3] for tup in scored_head] + list(tail)
        return ordered[:eff_limit]

    def _score_yes_no_compat(
        self,
        scorer: Any,
        prompts: Sequence[str],
        *,
        system_prompt: str,
        verdict_suffix: str,
    ) -> list[float]:
        extra: dict[str, Any] = {}
        if self.batch_size is not None:
            extra["batch_size"] = self.batch_size
        raw_scores = scorer.score_yes_no_logprob(
            prompts,
            system_prompt=system_prompt,
            verdict_suffix=verdict_suffix,
            **extra,
        )
        return [
            float(min(1.0, max(0.0, s))) if math.isfinite(float(s)) else 0.5
            for s in raw_scores
        ]

    def rerank_batch(
        self,
        *,
        queries: Sequence[str],
        candidate_lists: Sequence[Sequence[Mapping[str, Any]]],
        limit: int | None = None,
    ) -> list[list[dict[str, Any]]]:
        """Batch-rerank multiple queries together (enabling ``B > 8`` waves in choice & pointwise modes)."""
        if len(queries) != len(candidate_lists):
            raise ValueError(
                f"queries length ({len(queries)}) != candidate_lists length ({len(candidate_lists)})"
            )
        if not queries:
            if self.genrm_mode == "choice":
                self.last_choice_telemetry = []
            return []
        if self.genrm_mode == "pointwise" and len(queries) == 1:
            return [self.rerank(query=queries[0], candidates=candidate_lists[0], limit=limit)]

        q_n = len(queries)
        prepared: list[tuple[list[dict[str, Any]], list[dict[str, Any]], int, list[dict[str, Any]]]] = []
        max_k = min(self.max_rerank, 8) if self.genrm_mode == "choice" else self.max_rerank
        for raw_cands in candidate_lists:
            cand_list = [dict(c) for c in raw_cands]
            eff_limit = len(cand_list) if limit is None else max(0, min(int(limit), len(cand_list)))
            if not cand_list or eff_limit == 0:
                prepared.append(([], [], 0, []))
                continue
            rerank_n = min(max_k, len(cand_list))
            head = cand_list[:rerank_n]
            tail = cand_list[rerank_n:]
            prepared.append((head, tail, eff_limit, cand_list))

        active_indices = [qi for qi, (head, _tail, eff_limit, _full) in enumerate(prepared) if head and eff_limit > 0]
        outputs: list[list[dict[str, Any]]] = [[] for _ in range(q_n)]
        choice_telemetry: list[dict[str, Any]] = [
            {
                "abstain": False,
                "abstain_reason": None,
                "none_prob": None,
                "calibrated_none_prob": None,
                "none_log_odds": None,
                "fwd_rev_top1_agree": None,
                "used_dict_candidates": False,
            }
            for _ in range(q_n)
        ]
        if not active_indices:
            if self.genrm_mode == "choice":
                self.last_choice_telemetry = choice_telemetry
            return outputs

        try:
            scorer = self._wrap_if_engine(self._get_scorer(), batch_size=self.batch_size)
            if self.genrm_mode == "choice":
                rerank_choice_fn = getattr(scorer, "rerank_passages_choice", None)
                if callable(rerank_choice_fn):
                    explicit_kw, has_varkw = _inspect_choice_fn_kwargs(rerank_choice_fn)
                    use_e6tn_dicts = explicit_kw is not None and "dedup_headers" in explicit_kw
                    choice_q_indices: list[int] = []
                    choice_queries: list[str] = []
                    choice_cand_blocks: list[list[Any]] = []
                    singleton_indices: list[int] = []
                    singleton_prompts: list[str] = []

                    for qi in active_indices:
                        head = prepared[qi][0]
                        prompt_head = self._dedup_head_labels(head)
                        if len(head) == 1 and callable(getattr(scorer, "score_yes_no_logprob", None)):
                            singleton_indices.append(qi)
                            singleton_prompts.append(self.format_candidate_prompt(queries[qi], prompt_head[0]))
                        else:
                            choice_q_indices.append(qi)
                            choice_queries.append(str(queries[qi]))
                            if use_e6tn_dicts:
                                choice_cand_blocks.append(
                                    [self._normalize_choice_candidate(c) for c in prompt_head]
                                )
                            else:
                                choice_cand_blocks.append(
                                    [self.format_choice_candidate(c) for c in prompt_head]
                                )

                    if choice_q_indices:
                        forwarded_abstain_tau = False
                        if use_e6tn_dicts:
                            assert explicit_kw is not None
                            eff_max_cand_chars = (
                                DEFAULT_GENRM_CHOICE_MAX_CAND_CHARS
                                if self.choice_max_cand_chars is None
                                else self.choice_max_cand_chars
                            )
                            choice_kwargs: dict[str, Any] = {
                                "dedup_headers": self.choice_dedup_headers,
                            }
                            optional_choice_kwargs: list[tuple[str, Any]] = [
                                ("include_none", self.include_none),
                                ("two_order", self.two_order),
                                ("batch_size", self.batch_size),
                                ("max_cand_chars", eff_max_cand_chars),
                                ("system_prompt", self.system_prompt),
                                ("verdict_suffix", self.verdict_suffix),
                                ("rubric", self.rubric),
                            ]
                            if self.choice_passage_budget is not None:
                                optional_choice_kwargs.append(
                                    ("passage_budget", self.choice_passage_budget)
                                )
                            if self.abstain_none_tau is not None:
                                optional_choice_kwargs.append(
                                    ("abstain_none_tau", self.abstain_none_tau)
                                )
                            for kw_name, kw_val in optional_choice_kwargs:
                                if has_varkw or kw_name in explicit_kw:
                                    choice_kwargs[kw_name] = kw_val
                                    if kw_name == "abstain_none_tau":
                                        forwarded_abstain_tau = True
                            choice_results = rerank_choice_fn(
                                choice_queries,
                                choice_cand_blocks,
                                **choice_kwargs,
                            )
                        else:
                            legacy_choice_kwargs: list[tuple[str, Any]] = [
                                ("include_none", self.include_none),
                                ("two_order", self.two_order),
                                ("batch_size", self.batch_size),
                                ("max_cand_chars", 0),
                                ("system_prompt", self.system_prompt),
                                ("verdict_suffix", self.verdict_suffix),
                                ("rubric", self.rubric),
                            ]
                            if explicit_kw is None or has_varkw:
                                legacy_kw = dict(legacy_choice_kwargs)
                            else:
                                legacy_kw = {
                                    kw_name: kw_val
                                    for kw_name, kw_val in legacy_choice_kwargs
                                    if kw_name in explicit_kw
                                }
                            choice_results = rerank_choice_fn(
                                choice_queries,
                                choice_cand_blocks,
                                **legacy_kw,
                            )
                        if len(choice_results) != len(choice_q_indices):
                            raise ValueError(
                                f"GenRM choice reranker returned {len(choice_results)} results for {len(choice_q_indices)} queries"
                            )
                        for qi, res in zip(choice_q_indices, choice_results, strict=True):
                            head, tail, eff_limit, _full = prepared[qi]
                            if len(res.scores) != len(head):
                                raise ValueError(
                                    f"GenRM returned {len(res.scores)} scores for {len(head)} candidates"
                                )
                            probs = [
                                float(min(1.0, max(0.0, s))) if math.isfinite(float(s)) else 0.5
                                for s in res.scores
                            ]
                            raw_abstain = getattr(res, "abstain", None)
                            eff_abstain: bool | None = (
                                bool(raw_abstain) if raw_abstain is not None else None
                            )
                            raw_reason = getattr(res, "abstain_reason", None)
                            eff_reason: str | None = (
                                str(raw_reason) if raw_reason is not None else None
                            )
                            raw_cal_none = getattr(res, "calibrated_none_prob", None)
                            eff_cal_none: float | None = (
                                float(raw_cal_none)
                                if raw_cal_none is not None and math.isfinite(float(raw_cal_none))
                                else None
                            )
                            raw_log_odds = getattr(res, "none_log_odds", None)
                            eff_log_odds: float | None = (
                                float(raw_log_odds)
                                if raw_log_odds is not None and math.isfinite(float(raw_log_odds))
                                else None
                            )
                            raw_none_prob = getattr(res, "none_prob", None)
                            eff_none_prob: float | None = (
                                float(raw_none_prob)
                                if raw_none_prob is not None and math.isfinite(float(raw_none_prob))
                                else None
                            )
                            raw_agree = getattr(res, "fwd_rev_top1_agree", None)
                            eff_agree: bool | None = (
                                bool(raw_agree) if raw_agree is not None else None
                            )
                            if self.abstain_none_tau is not None and (
                                eff_abstain is None or not forwarded_abstain_tau
                            ):
                                eff_cal_val = (
                                    eff_cal_none if eff_cal_none is not None else eff_none_prob
                                )
                                if eff_cal_val is not None:
                                    eff_cal_none = float(eff_cal_val)
                                    eff_abstain = bool(eff_cal_none >= self.abstain_none_tau)
                                    eff_reason = "high_none_prob" if eff_abstain else None
                            choice_telemetry[qi] = {
                                "abstain": bool(eff_abstain) if eff_abstain is not None else False,
                                "abstain_reason": eff_reason,
                                "none_prob": eff_none_prob,
                                "calibrated_none_prob": eff_cal_none,
                                "none_log_odds": eff_log_odds,
                                "fwd_rev_top1_agree": eff_agree,
                                "used_dict_candidates": use_e6tn_dicts,
                            }
                            outputs[qi] = self._finalize_scored_query(
                                head,
                                tail,
                                probs,
                                eff_limit=eff_limit,
                                none_prob=eff_none_prob,
                                fwd_rev_agree=eff_agree,
                                is_choice_simplex=True,
                                abstain=eff_abstain,
                                abstain_reason=eff_reason,
                                calibrated_none_prob=eff_cal_none,
                                none_log_odds=eff_log_odds,
                            )

                    if singleton_indices:
                        s_probs = self._score_yes_no_compat(
                            scorer,
                            singleton_prompts,
                            system_prompt=DEFAULT_GENRM_RERANK_SYSTEM,
                            verdict_suffix="Relevant (Yes or No):",
                        )
                        for qi, prob in zip(singleton_indices, s_probs, strict=True):
                            head, tail, eff_limit, _full = prepared[qi]
                            s_none_prob: float | None = None
                            s_cal_none: float | None = None
                            s_log_odds: float | None = None
                            s_abstain: bool | None = None
                            s_reason: str | None = None
                            if self.abstain_none_tau is not None:
                                s_none_prob = float(min(1.0, max(0.0, 1.0 - float(prob))))
                                s_cal_none = s_none_prob
                                p_clamped = min(1.0 - 1e-12, max(1e-12, s_none_prob))
                                s_log_odds = math.log(p_clamped / (1.0 - p_clamped))
                                s_abstain = bool(s_none_prob >= self.abstain_none_tau)
                                s_reason = "high_none_prob" if s_abstain else None
                            choice_telemetry[qi] = {
                                "abstain": bool(s_abstain) if s_abstain is not None else False,
                                "abstain_reason": s_reason,
                                "none_prob": s_none_prob,
                                "calibrated_none_prob": s_cal_none,
                                "none_log_odds": s_log_odds,
                                "fwd_rev_top1_agree": None,
                                "used_dict_candidates": False,
                            }
                            outputs[qi] = self._finalize_scored_query(
                                head,
                                tail,
                                [prob],
                                eff_limit=eff_limit,
                                none_prob=s_none_prob,
                                is_choice_simplex=False,
                                abstain=s_abstain,
                                abstain_reason=s_reason,
                                calibrated_none_prob=s_cal_none,
                                none_log_odds=s_log_odds,
                            )
                    self.last_choice_telemetry = choice_telemetry
                elif callable(scorer):
                    for qi in active_indices:
                        head, tail, eff_limit, _full = prepared[qi]
                        prompt_head = self._dedup_head_labels(head)
                        raw_scores = scorer(queries[qi], prompt_head)
                        if len(raw_scores) != len(head):
                            raise ValueError(
                                f"GenRM returned {len(raw_scores)} scores for {len(head)} candidates"
                            )
                        probs = [
                            float(min(1.0, max(0.0, s))) if math.isfinite(float(s)) else 0.5
                            for s in raw_scores
                        ]
                        outputs[qi] = self._finalize_scored_query(head, tail, probs, eff_limit=eff_limit)
                    self.last_choice_telemetry = choice_telemetry
                else:
                    raise TypeError(
                        f"GenRMScorer (rerank_passages_choice) / callable expected for genrm_mode='choice', "
                        f"got {type(scorer).__name__!r}"
                    )
            else:
                if callable(getattr(scorer, "score_yes_no_logprob", None)):
                    flat_prompts: list[str] = []
                    spans: list[tuple[int, int, int]] = []
                    for qi in active_indices:
                        head = prepared[qi][0]
                        prompt_head = self._dedup_head_labels(head)
                        p0 = len(flat_prompts)
                        flat_prompts.extend(
                            self.format_candidate_prompt(queries[qi], c) for c in prompt_head
                        )
                        spans.append((qi, p0, len(flat_prompts)))
                    flat_probs = self._score_yes_no_compat(
                        scorer,
                        flat_prompts,
                        system_prompt=self.system_prompt,
                        verdict_suffix=self.verdict_suffix,
                    )
                    if len(flat_probs) != len(flat_prompts):
                        raise ValueError(
                            f"GenRM returned {len(flat_probs)} scores for {len(flat_prompts)} prompts"
                        )
                    for qi, p0, p1 in spans:
                        head, tail, eff_limit, _full = prepared[qi]
                        outputs[qi] = self._finalize_scored_query(
                            head, tail, flat_probs[p0:p1], eff_limit=eff_limit
                        )
                elif callable(scorer):
                    for qi in active_indices:
                        head, tail, eff_limit, _full = prepared[qi]
                        prompt_head = self._dedup_head_labels(head)
                        raw_scores = scorer(queries[qi], prompt_head)
                        if len(raw_scores) != len(head):
                            raise ValueError(
                                f"GenRM returned {len(raw_scores)} scores for {len(head)} candidates"
                            )
                        probs = [
                            float(min(1.0, max(0.0, s))) if math.isfinite(float(s)) else 0.5
                            for s in raw_scores
                        ]
                        outputs[qi] = self._finalize_scored_query(head, tail, probs, eff_limit=eff_limit)
                else:
                    raise TypeError(
                        f"GenRMScorer / callable expected for GenRMRerankFusion, got {type(scorer).__name__!r}"
                    )
        except Exception:
            if self.genrm_mode == "choice":
                self.last_choice_telemetry = []
            if not self.fallback_on_error:
                raise
            for qi in active_indices:
                _head, _tail, eff_limit, full = prepared[qi]
                outputs[qi] = full[:eff_limit]
            return outputs

        return outputs

    def rerank(
        self,
        *,
        query: str,
        candidates: Sequence[Mapping[str, Any]],
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Score up to ``max_rerank`` candidates with GenRM and return cards sorted descending."""
        if self.genrm_mode == "choice":
            return self.rerank_batch(queries=[query], candidate_lists=[candidates], limit=limit)[0]

        cand_list = [dict(c) for c in candidates]
        if not cand_list:
            return []
        eff_limit = len(cand_list) if limit is None else max(0, min(int(limit), len(cand_list)))
        if eff_limit == 0:
            return []

        rerank_n = min(self.max_rerank, len(cand_list))
        head = cand_list[:rerank_n]
        tail = cand_list[rerank_n:]

        try:
            scorer = self._wrap_if_engine(self._get_scorer(), batch_size=self.batch_size)
            prompt_head = self._dedup_head_labels(head)
            if callable(getattr(scorer, "score_yes_no_logprob", None)):
                prompts = [self.format_candidate_prompt(query, c) for c in prompt_head]
                probs = self._score_yes_no_compat(
                    scorer,
                    prompts,
                    system_prompt=self.system_prompt,
                    verdict_suffix=self.verdict_suffix,
                )
            elif callable(scorer):
                raw_scores = scorer(query, prompt_head)
                probs = [
                    float(min(1.0, max(0.0, s))) if math.isfinite(float(s)) else 0.5
                    for s in raw_scores
                ]
            else:
                raise TypeError(
                    f"GenRMScorer / callable expected for GenRMRerankFusion, got {type(scorer).__name__!r}"
                )
            if len(probs) != len(head):
                raise ValueError(f"GenRM returned {len(probs)} scores for {len(head)} candidates")
        except Exception:
            if not self.fallback_on_error:
                raise
            return cand_list[:eff_limit]

        return self._finalize_scored_query(head, tail, probs, eff_limit=eff_limit)

    def close(self) -> None:
        sc = self._scorer
        owns = self._owns_scorer
        self._scorer = None
        self._owns_scorer = False
        if owns and sc is not None:
            close_fn = getattr(sc, "close", None)
            if callable(close_fn):
                close_fn()

    def __enter__(self) -> GenRMRerankFusion:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


@dataclass(frozen=True)
class _VectorIndexDispatch:
    """Cached keyword-dispatch metadata for a dense/MaxSim vector index search entrypoint."""

    kind: Literal["search_dense", "ivf_search", "k_search"]
    fn_key: Any
    has_rerank_top_r: bool
    has_rerank_k: bool
    has_nprobe: bool
    has_cpu_backend: bool
    has_query_vector_space: bool
    has_use_metal: bool
    has_agg: bool
    has_hybrid_alpha: bool
    has_q_neg: bool = False
    has_allow_mask: bool = False
    has_allow_ids: bool = False


class HybridRetrievalPipeline:
    """Multi-stage retrieval pipeline: Dense + BM25 + TMM+CC/RRF + contextual MaxSim + Laya/GenRM rerank."""

    def __init__(
        self,
        *,
        dense_index: CompactRetrievalIndex | None = None,
        bm25_index: BM25Index,
        maxsim_index: CompactRetrievalIndex | None = None,
        dense_partitions: Sequence[Any] | None = None,
        dense_partition_doc_ids: Sequence[np.ndarray | Sequence[int] | None] | None = None,
        potas_config: PoTASConfig | None = None,
        potas_calibrator: (
            PoTASCalibrator
            | Sequence[PoTASCalibrator | None]
            | Mapping[int, PoTASCalibrator | None]
            | None
        ) = None,
        potas_target_partition: int = -1,
        potas_dedup_policy: DedupPolicy = "prefer_target",
        potas_candidate_k: int | None = None,
        potas_update_state: bool = True,
        dense_partition_query_vector_spaces: Sequence[str | None] | None = None,
        doc_texts: Sequence[str] | None = None,
        doc_ids: Sequence[str] | None = None,
        doc_titles: Sequence[str] | None = None,
        doc_headers: Sequence[str] | None = None,
        reranker: Any | None = None,
        reranker_factory: Callable[[], Any] | None = None,
        rrf_k: float = 60.0,
        dense_weight: float = 1.0,
        bm25_weight: float = 0.25,
        dense_top_k: int = 100,
        bm25_top_k: int = 100,
        rerank_top_k: int = 20,
        dense_rerank_top_r: int = 256,
        rerank_prior_weight: float = 0.25,
        max_passage_chars: int = 600,
        rerank_fallback_on_error: bool = False,
        agg: WindowAgg | None = None,
        hybrid_alpha: float | None = None,
        margin_threshold: float = 0.04,
        margin_gap_rank: int = 4,
        rerank_margin_threshold: float | None = None,
        allow_hybrid_r1_agree_bypass: bool = True,
        neighbor_context_chars: int = 300,
        fusion_mode: FusionMode = "tmm_cc",
        genrm_mode: GenRMMode = "pointwise",
        genrm_include_none: bool = True,
        genrm_two_order: bool = False,
        genrm_batch_size: int | None = None,
        query_vector_space: str | None = None,
        dense_use_metal: bool | None = None,
        dense_rerank_k: int | None = None,
        dense_nprobe: int | None = None,
    ) -> None:
        if potas_dedup_policy not in VALID_DEDUP_POLICIES:
            raise ValueError(
                f"Unsupported potas_dedup_policy={potas_dedup_policy!r}; expected one of {sorted(VALID_DEDUP_POLICIES)}"
            )
        if potas_config is not None and not isinstance(potas_config, PoTASConfig):
            raise TypeError(
                f"potas_config must be PoTASConfig or None, got {type(potas_config).__name__}"
            )
        eff_potas_cand_k = (
            _validate_potas_int_arg(potas_candidate_k, "potas_candidate_k", min_value=1)
            if potas_candidate_k is not None
            else None
        )

        if dense_partitions is not None and dense_index is not None:
            raise ValueError("Provide either `dense_index` or `dense_partitions`, not both")
        if dense_partitions is None and dense_index is None:
            raise ValueError("Provide either `dense_index` or `dense_partitions`")

        if (
            maxsim_index is not None
            and not hasattr(maxsim_index, "num_docs")
            and hasattr(maxsim_index, "index")
            and hasattr(maxsim_index.index, "num_docs")
        ):
            maxsim_index = maxsim_index.index

        self._dense_partitions: tuple[Any, ...] | None = None
        self._dense_partition_dispatches: tuple[_VectorIndexDispatch | None, ...] = ()
        self._dense_partition_doc_ids: tuple[np.ndarray | None, ...] | None = None
        self.dense_partition_query_vector_spaces: tuple[str | None, ...] | None = None
        self.potas_config: PoTASConfig | None = potas_config
        self.potas_calibrator: Any = potas_calibrator
        self.potas_target_partition: int = -1
        self.potas_dedup_policy: DedupPolicy = potas_dedup_policy
        self.potas_candidate_k: int | None = eff_potas_cand_k
        self.potas_update_state: bool = bool(potas_update_state)
        self.potas_enabled: bool = False
        self._potas_lock = threading.Lock()
        self._last_potas_results: list[MultiMergedTopKResult] = []

        if dense_partitions is None:
            if dense_partition_doc_ids is not None:
                raise ValueError("dense_partition_doc_ids requires `dense_partitions`")
            if dense_partition_query_vector_spaces is not None:
                raise ValueError("dense_partition_query_vector_spaces requires `dense_partitions`")
            if potas_calibrator is not None:
                raise ValueError("potas_calibrator requires `dense_partitions`")
            if potas_config is not None:
                raise ValueError("potas_config requires `dense_partitions`")
            if potas_candidate_k is not None:
                raise ValueError("potas_candidate_k requires `dense_partitions`")
            if _validate_potas_int_arg(potas_target_partition, "potas_target_partition") != -1:
                raise ValueError("potas_target_partition requires `dense_partitions`")
            if potas_dedup_policy != "prefer_target":
                raise ValueError("potas_dedup_policy requires `dense_partitions`")
            if not isinstance(potas_update_state, bool) or potas_update_state is not True:
                raise ValueError("potas_update_state requires `dense_partitions`")
            assert dense_index is not None
            if (
                not hasattr(dense_index, "num_docs")
                and hasattr(dense_index, "index")
                and hasattr(dense_index.index, "num_docs")
            ):
                dense_index = dense_index.index
            if bm25_index.num_docs != dense_index.num_docs:
                raise ValueError(
                    f"bm25_index.num_docs ({bm25_index.num_docs}) != dense_index.num_docs ({dense_index.num_docs})"
                )
            n_docs = dense_index.num_docs
            resolved_dense_index: Any = dense_index
        else:
            if isinstance(dense_partitions, (str, bytes, bytearray)) or not isinstance(
                dense_partitions, Sequence
            ):
                raise TypeError("dense_partitions must be a non-empty sequence of vector indexes")
            n_parts = len(dense_partitions)
            if n_parts == 0:
                raise ValueError("dense_partitions must contain at least one index")
            unwrapped_parts: list[Any] = []
            for pid, raw_p in enumerate(dense_partitions):
                p_obj = raw_p
                if (
                    not hasattr(p_obj, "num_docs")
                    and hasattr(p_obj, "index")
                    and hasattr(p_obj.index, "num_docs")
                ):
                    p_obj = p_obj.index
                if not hasattr(p_obj, "num_docs") or (
                    not callable(getattr(p_obj, "search", None))
                    and not callable(getattr(p_obj, "search_dense", None))
                    and not callable(getattr(p_obj, "search_maxsim", None))
                ):
                    raise TypeError(
                        f"dense_partitions[{pid}] of type {type(raw_p).__name__!r} must expose .num_docs and .search()/.search_dense()/.search_maxsim()"
                    )
                unwrapped_parts.append(p_obj)

            raw_tgt = _validate_potas_int_arg(potas_target_partition, "potas_target_partition")
            eff_tgt = raw_tgt if raw_tgt >= 0 else n_parts + raw_tgt
            if not (0 <= eff_tgt < n_parts):
                raise ValueError(
                    f"potas_target_partition={potas_target_partition} out of range for {n_parts} partitions"
                )
            _resolve_partition_calibrators(potas_calibrator, n_parts, eff_tgt, potas_config)

            n_docs = int(bm25_index.num_docs)
            norm_maps: list[np.ndarray | None] = []
            if dense_partition_doc_ids is not None:
                if isinstance(dense_partition_doc_ids, (str, bytes, bytearray)) or not isinstance(
                    dense_partition_doc_ids, Sequence
                ):
                    raise TypeError("dense_partition_doc_ids must be a sequence matching dense_partitions length")
                if len(dense_partition_doc_ids) != n_parts:
                    raise ValueError(
                        f"dense_partition_doc_ids length ({len(dense_partition_doc_ids)}) != dense_partitions length ({n_parts})"
                    )
                for pid, (part_obj, raw_map) in enumerate(
                    zip(unwrapped_parts, dense_partition_doc_ids, strict=True)
                ):
                    if raw_map is None:
                        if int(part_obj.num_docs) != n_docs:
                            raise ValueError(
                                f"dense_partition_doc_ids[{pid}] is None but dense_partitions[{pid}].num_docs "
                                f"({part_obj.num_docs}) != bm25_index.num_docs ({n_docs})"
                            )
                        norm_maps.append(None)
                    else:
                        norm_maps.append(
                            _normalize_doc_id_map(
                                raw_map,
                                expected_len=int(part_obj.num_docs),
                                max_global_id=n_docs,
                                name=f"dense_partition_doc_ids[{pid}]",
                            )
                        )
            else:
                for pid, part_obj in enumerate(unwrapped_parts):
                    if int(part_obj.num_docs) != n_docs:
                        raise ValueError(
                            f"dense_partition_doc_ids is required when dense_partitions[{pid}].num_docs "
                            f"({part_obj.num_docs}) != bm25_index.num_docs ({n_docs})"
                        )
                    norm_maps.append(None)

            if dense_partition_query_vector_spaces is not None:
                if query_vector_space is not None:
                    raise ValueError(
                        "Specify at most one of `query_vector_space` or `dense_partition_query_vector_spaces`, not both"
                    )
                if isinstance(dense_partition_query_vector_spaces, (str, bytes, bytearray)) or not isinstance(
                    dense_partition_query_vector_spaces, Sequence
                ):
                    raise TypeError(
                        "dense_partition_query_vector_spaces must be a sequence matching dense_partitions length"
                    )
                if len(dense_partition_query_vector_spaces) != n_parts:
                    raise ValueError(
                        f"dense_partition_query_vector_spaces length ({len(dense_partition_query_vector_spaces)}) != dense_partitions length ({n_parts})"
                    )
                validated_qvs: list[str | None] = []
                for pid, (part_obj, qvs_p) in enumerate(
                    zip(unwrapped_parts, dense_partition_query_vector_spaces, strict=True)
                ):
                    norm_vs = validate_vector_space(qvs_p)
                    validate_vector_space_match(
                        getattr(part_obj, "vector_space", None),
                        norm_vs,
                        context=f"dense_partitions[{pid}]",
                    )
                    validated_qvs.append(norm_vs)
                self.dense_partition_query_vector_spaces = tuple(validated_qvs)
            elif query_vector_space is not None:
                validate_vector_space(query_vector_space)

            self._dense_partitions = tuple(unwrapped_parts)
            self._dense_partition_dispatches = tuple(
                self._try_build_vector_index_dispatch(p) for p in unwrapped_parts
            )
            self._dense_partition_doc_ids = tuple(norm_maps)
            self.potas_target_partition = eff_tgt
            self.potas_enabled = True
            resolved_dense_index = unwrapped_parts[eff_tgt]

        if maxsim_index is not None and maxsim_index.num_docs != n_docs:
            raise ValueError(
                f"maxsim_index.num_docs ({maxsim_index.num_docs}) != num_docs ({n_docs})"
            )
        if reranker is not None and reranker_factory is not None:
            raise ValueError("Provide at most one of `reranker` or `reranker_factory`")
        if reranker_factory is not None and not callable(reranker_factory):
            raise TypeError("`reranker_factory` must be callable")

        if doc_texts is not None and len(doc_texts) != n_docs:
            raise ValueError(f"doc_texts length ({len(doc_texts)}) != num_docs ({n_docs})")
        if doc_ids is not None and len(doc_ids) != n_docs:
            raise ValueError(f"doc_ids length ({len(doc_ids)}) != num_docs ({n_docs})")
        if doc_titles is not None and len(doc_titles) != n_docs:
            raise ValueError(f"doc_titles length ({len(doc_titles)}) != num_docs ({n_docs})")
        if doc_headers is not None and len(doc_headers) != n_docs:
            raise ValueError(f"doc_headers length ({len(doc_headers)}) != num_docs ({n_docs})")

        eff_rrf_k = float(rrf_k)
        if not math.isfinite(eff_rrf_k) or eff_rrf_k <= 0.0:
            raise ValueError(f"rrf_k must be finite and > 0, got {rrf_k!r}")
        eff_dw = _validate_finite_nonneg(dense_weight, "dense_weight")
        eff_bw = _validate_finite_nonneg(bm25_weight, "bm25_weight")
        eff_prior = _validate_finite_nonneg(rerank_prior_weight, "rerank_prior_weight")
        if eff_prior > 1.0:
            raise ValueError(f"rerank_prior_weight must be in [0.0, 1.0], got {rerank_prior_weight!r}")
        if agg is not None and agg not in VALID_WINDOW_AGGS:
            raise ValueError(f"agg must be one of {sorted(VALID_WINDOW_AGGS)}, got {agg!r}")

        self.dense_index: CompactRetrievalIndex = resolved_dense_index
        self.maxsim_index: CompactRetrievalIndex | None = maxsim_index
        self._dense_dispatch: _VectorIndexDispatch | None = (
            self._dense_partition_dispatches[self.potas_target_partition]
            if self._dense_partitions is not None
            else self._try_build_vector_index_dispatch(resolved_dense_index)
        )
        self._maxsim_dispatch: _VectorIndexDispatch | None = (
            self._try_build_vector_index_dispatch(maxsim_index) if maxsim_index is not None else None
        )
        self.bm25_index: BM25Index = bm25_index
        self._num_docs: int = n_docs
        self.doc_texts: tuple[str, ...] | None = (
            tuple(str(t) for t in doc_texts) if doc_texts is not None else None
        )
        self.doc_ids: tuple[str, ...] = (
            tuple(str(d) for d in doc_ids)
            if doc_ids is not None
            else tuple(str(i) for i in range(n_docs))
        )
        self.doc_titles: tuple[str, ...] | None = (
            tuple(str(t) for t in doc_titles) if doc_titles is not None else None
        )
        self.doc_headers: tuple[str, ...] | None = (
            tuple(str(h) for h in doc_headers) if doc_headers is not None else None
        )

        self.rrf_k: float = eff_rrf_k
        self.dense_weight: float = eff_dw
        self.bm25_weight: float = eff_bw
        self.dense_top_k: int = _validate_positive_int(dense_top_k, "dense_top_k")
        self.bm25_top_k: int = _validate_positive_int(bm25_top_k, "bm25_top_k")
        self.rerank_top_k: int = _validate_positive_int(rerank_top_k, "rerank_top_k")
        self.dense_rerank_top_r: int = _validate_positive_int(dense_rerank_top_r, "dense_rerank_top_r")
        self.rerank_prior_weight: float = eff_prior
        self.max_passage_chars: int = max(0, int(max_passage_chars))
        self.rerank_fallback_on_error: bool = bool(rerank_fallback_on_error)
        self.default_agg: WindowAgg | None = agg
        self.default_hybrid_alpha: float | None = (
            float(hybrid_alpha) if hybrid_alpha is not None else None
        )
        self.margin_threshold: float = float(margin_threshold)
        self.margin_gap_rank: int = _validate_positive_int(margin_gap_rank, "margin_gap_rank")
        self.rerank_margin_threshold: float | None = (
            float(rerank_margin_threshold) if rerank_margin_threshold is not None else None
        )
        self.allow_hybrid_r1_agree_bypass: bool = bool(allow_hybrid_r1_agree_bypass)
        self.query_vector_space: str | None = query_vector_space
        self.dense_use_metal: bool | None = dense_use_metal
        if dense_rerank_k is not None:
            if (
                isinstance(dense_rerank_k, (bool, np.bool_))
                or not isinstance(dense_rerank_k, (int, np.integer))
                or int(dense_rerank_k) < 0
            ):
                raise ValueError(
                    f"dense_rerank_k must be a non-negative integer, got {dense_rerank_k!r}"
                )
            self.dense_rerank_k: int | None = int(dense_rerank_k)
        else:
            self.dense_rerank_k = None
        self.dense_nprobe: int | None = (
            _validate_positive_int(dense_nprobe, "dense_nprobe") if dense_nprobe is not None else None
        )
        self.neighbor_context_chars: int = max(0, int(neighbor_context_chars))
        if genrm_mode not in VALID_GENRM_MODES:
            raise ValueError(
                f"genrm_mode must be one of {sorted(VALID_GENRM_MODES)}, got {genrm_mode!r}"
            )
        if genrm_batch_size is not None:
            _validate_positive_int(genrm_batch_size, "genrm_batch_size")
        self.genrm_mode: GenRMMode = genrm_mode
        self.genrm_include_none: bool = bool(genrm_include_none)
        self.genrm_two_order: bool = bool(genrm_two_order)
        self.genrm_batch_size: int | None = (
            int(genrm_batch_size) if genrm_batch_size is not None else None
        )

        self._reranker: Any | None = None
        self._reranker_factory: Callable[[], Any] | None = reranker_factory
        self._owns_reranker: bool = False
        if reranker is not None:
            self._reranker = self._wrap_reranker(reranker)

        if fusion_mode not in VALID_FUSION_MODES:
            raise ValueError(
                f"fusion_mode must be one of {sorted(VALID_FUSION_MODES)}, got {fusion_mode!r}"
            )
        if fusion_mode == "tmm_cc" and (eff_dw + eff_bw) <= 0.0:
            raise ValueError("dense_weight + bm25_weight must be > 0 for fusion_mode='tmm_cc'")
        self.fusion_mode: FusionMode = fusion_mode

    def _wrap_reranker(self, obj: Any, *, owns_backend: bool = False) -> Any:
        if _is_laya_reranker_instance(obj):
            return obj
        if (
            (
                callable(getattr(obj, "rerank_passages_choice", None))
                or callable(getattr(obj, "score_yes_no_logprob", None))
            )
            and not callable(getattr(obj, "score_noul_batch", None))
            and not callable(getattr(obj, "score_choice_batch", None))
        ):
            genrm_kwargs: dict[str, Any] = {
                "max_rerank": min(self.rerank_top_k, 8) if self.genrm_mode == "choice" else self.rerank_top_k,
                "prior_weight": (
                    min(self.rerank_prior_weight, 0.10)
                    if self.genrm_mode == "choice"
                    else self.rerank_prior_weight
                ),
                "deduplicate_labels": False,
                "attach_score": True,
                "attach_confidence": True,
                "fallback_on_error": self.rerank_fallback_on_error,
                "genrm_mode": self.genrm_mode,
                "include_none": self.genrm_include_none,
                "two_order": self.genrm_two_order,
                "batch_size": self.genrm_batch_size,
            }
            if owns_backend:
                return GenRMRerankFusion(scorer_factory=lambda: obj, **genrm_kwargs)
            return GenRMRerankFusion(obj, **genrm_kwargs)
        kwargs: dict[str, Any] = {
            "max_rerank": self.rerank_top_k,
            "prior_weight": self.rerank_prior_weight,
            "deduplicate_labels": False,
            "attach_score": True,
            "max_definition_chars": self.max_passage_chars,
            "max_broader": 0,
            "max_label_chars": 80,
            "fallback_on_error": self.rerank_fallback_on_error,
            "attach_confidence": True,
        }
        if owns_backend:
            return LayaRerankFusion(backend_factory=lambda: obj, **kwargs)
        return LayaRerankFusion(obj, **kwargs)

    def _get_reranker(self) -> Any | None:
        if self._reranker is not None:
            return self._reranker
        if self._reranker_factory is None:
            return None
        created = self._reranker_factory()
        wrapped = self._wrap_reranker(created, owns_backend=True)
        self._reranker = wrapped
        self._owns_reranker = True
        return wrapped

    @property
    def num_docs(self) -> int:
        return self._num_docs

    @property
    def dense_partitions(self) -> tuple[Any, ...] | None:
        return self._dense_partitions

    @property
    def dense_partition_doc_ids(self) -> tuple[np.ndarray | None, ...] | None:
        return self._dense_partition_doc_ids

    @property
    def last_potas_results(self) -> list[MultiMergedTopKResult]:
        with self._potas_lock:
            return list(self._last_potas_results)

    def _set_last_potas_results(self, results: list[MultiMergedTopKResult]) -> None:
        with self._potas_lock:
            self._last_potas_results = results

    @staticmethod
    def merge_partition_results(
        partitions: Sequence[tuple[np.ndarray | Sequence[int], np.ndarray | Sequence[float], int]],
        *,
        k: int = 10,
        target_partition: int = -1,
        config: PoTASConfig | None = None,
        calibrator: (
            PoTASCalibrator
            | Sequence[PoTASCalibrator | None]
            | Mapping[int, PoTASCalibrator | None]
            | None
        ) = None,
        dedup_policy: DedupPolicy = "prefer_target",
        assume_sorted: bool = True,
        update_state: bool = True,
        doc_id_maps: Sequence[np.ndarray | Sequence[int] | None] | None = None,
        return_details: bool = False,
    ) -> (
        tuple[np.ndarray, np.ndarray]
        | tuple[np.ndarray, np.ndarray, MultiMergedTopKResult | list[MultiMergedTopKResult]]
    ):
        """Merge mixed-generation partition search results via PoTAS Tail-Matched Calibration (`fs-p1ec`)."""
        return CompactRetrievalIndex.merge_partition_results(
            partitions,
            k=k,
            target_partition=target_partition,
            config=config,
            calibrator=calibrator,
            dedup_policy=dedup_policy,
            assume_sorted=assume_sorted,
            update_state=update_state,
            doc_id_maps=doc_id_maps,
            return_details=return_details,
        )

    @property
    def has_reranker(self) -> bool:
        return self._reranker is not None or self._reranker_factory is not None

    @classmethod
    def from_corpus(
        cls,
        doc_texts: Sequence[str],
        *,
        vectors: np.ndarray | CompactRetrievalIndex | None = None,
        encoder: Any | None = None,
        maxsim_index: CompactRetrievalIndex | None = None,
        dense_partitions: Sequence[Any] | None = None,
        dense_partition_doc_ids: Sequence[np.ndarray | Sequence[int] | None] | None = None,
        potas_config: PoTASConfig | None = None,
        potas_calibrator: (
            PoTASCalibrator
            | Sequence[PoTASCalibrator | None]
            | Mapping[int, PoTASCalibrator | None]
            | None
        ) = None,
        potas_target_partition: int = -1,
        potas_dedup_policy: DedupPolicy = "prefer_target",
        potas_candidate_k: int | None = None,
        potas_update_state: bool = True,
        dense_partition_query_vector_spaces: Sequence[str | None] | None = None,
        sub_chunk_chars: int | None = None,
        context_tokens: int = 4096,
        repeat_header_tokens: int = 128,
        doc_ids: Sequence[str] | None = None,
        doc_titles: Sequence[str] | None = None,
        doc_headers: Sequence[str] | None = None,
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        window_texts: Sequence[str] | None = None,
        index_mode: IndexMode = "auto",
        mrl_dim: int | None = None,
        binary_bits: int | None = None,
        agg: WindowAgg = "maxsim",
        hybrid_alpha: float = 0.7,
        use_neon: bool = True,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: Callable[[str], Sequence[str]] | None = None,
        stopwords: Iterable[str] | None = None,
        reranker: Any | None = None,
        reranker_factory: Callable[[], Any] | None = None,
        rrf_k: float = 60.0,
        dense_weight: float = 1.0,
        bm25_weight: float = 0.25,
        dense_top_k: int = 100,
        bm25_top_k: int = 100,
        rerank_top_k: int = 20,
        dense_rerank_top_r: int = 256,
        rerank_prior_weight: float = 0.25,
        max_passage_chars: int = 600,
        rerank_fallback_on_error: bool = False,
        margin_threshold: float = 0.04,
        margin_gap_rank: int = 4,
        rerank_margin_threshold: float | None = None,
        allow_hybrid_r1_agree_bypass: bool = True,
        neighbor_context_chars: int = 300,
        fusion_mode: FusionMode = "tmm_cc",
        genrm_mode: GenRMMode = "pointwise",
        genrm_include_none: bool = True,
        genrm_two_order: bool = False,
        genrm_batch_size: int | None = None,
        query_vector_space: str | None = None,
        dense_use_metal: bool | None = None,
        include_rerank_fp16: bool = False,
        dense_rerank_k: int | None = None,
        dense_nprobe: int | None = None,
    ) -> HybridRetrievalPipeline:
        """Build dense ``CompactRetrievalIndex`` (or opt-in PoTAS ``dense_partitions``) + ``BM25Index``."""
        dense_idx: CompactRetrievalIndex | None = None
        if dense_partitions is not None:
            if vectors is not None or encoder is not None:
                raise ValueError(
                    "Provide either `dense_partitions` or `vectors`/`encoder` to HybridRetrievalPipeline.from_corpus, not both"
                )
        elif isinstance(vectors, CompactRetrievalIndex):
            dense_idx = vectors
        elif vectors is not None:
            dense_idx = CompactRetrievalIndex(
                vectors,
                doc_offsets=doc_offsets,
                mode=index_mode,
                is_mrl_trained=bool(getattr(encoder, "is_mrl_trained", False)) if encoder is not None else False,
                mrl_dim=mrl_dim,
                binary_bits=binary_bits,
                agg=agg,
                hybrid_alpha=hybrid_alpha,
                use_neon=use_neon,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
                include_rerank_fp16=include_rerank_fp16,
            )
        elif encoder is not None:
            src_texts = window_texts if window_texts is not None else doc_texts
            dense_idx = build_engine_index(
                encoder,
                list(src_texts),
                doc_offsets=doc_offsets,
                mode=index_mode,
                mrl_dim=mrl_dim,
                binary_bits=binary_bits,
                agg=agg,
                hybrid_alpha=hybrid_alpha,
                use_neon=use_neon,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
                include_rerank_fp16=include_rerank_fp16,
            )
        else:
            raise ValueError(
                "Provide `vectors`, `encoder`, or `dense_partitions` to HybridRetrievalPipeline.from_corpus"
            )

        eff_maxsim_idx = maxsim_index
        if eff_maxsim_idx is None and sub_chunk_chars is not None and encoder is not None:
            eff_maxsim_idx = build_contextual_subchunk_index(
                encoder,
                doc_texts,
                doc_ids=doc_ids,
                doc_titles=doc_titles,
                sub_chunk_chars=int(sub_chunk_chars),
                context_tokens=int(context_tokens),
                repeat_header_tokens=int(repeat_header_tokens),
                index_mode="int8" if index_mode == "auto" else index_mode,
                agg=agg,
                hybrid_alpha=hybrid_alpha,
                use_neon=use_neon,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
                include_rerank_fp16=include_rerank_fp16,
            )

        bm25_texts = window_texts if (window_texts is not None and doc_offsets is not None) else doc_texts
        bm25_offsets = doc_offsets if (window_texts is not None and doc_offsets is not None) else None
        bm25_cpu_backend: CpuBackendMode = "numpy" if (not use_neon and cpu_backend == "auto") else cpu_backend
        bm25_idx = BM25Index(
            bm25_texts,
            k1=k1,
            b=b,
            doc_offsets=bm25_offsets,
            agg=agg,
            hybrid_alpha=hybrid_alpha,
            tokenizer=tokenizer,
            stopwords=stopwords,
            cpu_backend=bm25_cpu_backend,
            max_threads=max_threads,
        )
        return cls(
            dense_index=dense_idx,
            bm25_index=bm25_idx,
            maxsim_index=eff_maxsim_idx,
            dense_partitions=dense_partitions,
            dense_partition_doc_ids=dense_partition_doc_ids,
            potas_config=potas_config,
            potas_calibrator=potas_calibrator,
            potas_target_partition=potas_target_partition,
            potas_dedup_policy=potas_dedup_policy,
            potas_candidate_k=potas_candidate_k,
            potas_update_state=potas_update_state,
            dense_partition_query_vector_spaces=dense_partition_query_vector_spaces,
            doc_texts=doc_texts,
            doc_ids=doc_ids,
            doc_titles=doc_titles,
            doc_headers=doc_headers,
            reranker=reranker,
            reranker_factory=reranker_factory,
            rrf_k=rrf_k,
            dense_weight=dense_weight,
            bm25_weight=bm25_weight,
            dense_top_k=dense_top_k,
            bm25_top_k=bm25_top_k,
            rerank_top_k=rerank_top_k,
            dense_rerank_top_r=dense_rerank_top_r,
            rerank_prior_weight=rerank_prior_weight,
            max_passage_chars=max_passage_chars,
            rerank_fallback_on_error=rerank_fallback_on_error,
            agg=agg,
            hybrid_alpha=hybrid_alpha,
            margin_threshold=margin_threshold,
            margin_gap_rank=margin_gap_rank,
            rerank_margin_threshold=rerank_margin_threshold,
            allow_hybrid_r1_agree_bypass=allow_hybrid_r1_agree_bypass,
            neighbor_context_chars=neighbor_context_chars,
            fusion_mode=fusion_mode,
            genrm_mode=genrm_mode,
            genrm_include_none=genrm_include_none,
            genrm_two_order=genrm_two_order,
            genrm_batch_size=genrm_batch_size,
            query_vector_space=query_vector_space,
            dense_use_metal=dense_use_metal,
            dense_rerank_k=dense_rerank_k,
            dense_nprobe=dense_nprobe,
        )

    def _effective_maxsim_index(self) -> Any:
        return self.maxsim_index if self.maxsim_index is not None else self.dense_index

    def _effective_maxsim_dispatch(self) -> _VectorIndexDispatch | None:
        return self._maxsim_dispatch if self.maxsim_index is not None else self._dense_dispatch

    @staticmethod
    def _build_vector_index_dispatch(idx_obj: Any) -> _VectorIndexDispatch:
        search_fn = getattr(idx_obj, "search", None)
        if not callable(search_fn):
            inner = getattr(idx_obj, "index", None)
            target_obj = (
                inner
                if (inner is not None and callable(getattr(inner, "search_dense", None)))
                else idx_obj
            )
            search_dense_fn = getattr(target_obj, "search_dense", None)
            if not callable(search_dense_fn):
                raise TypeError(
                    f"Vector index of type {type(target_obj).__name__!r} has neither .search() nor .search_dense()"
                )
            fn_key = getattr(search_dense_fn, "__func__", search_dense_fn)
            return _VectorIndexDispatch(
                kind="search_dense",
                fn_key=fn_key,
                has_rerank_top_r=_fn_accepts_kwarg(search_dense_fn, "rerank_top_r"),
                has_rerank_k=False,
                has_nprobe=False,
                has_cpu_backend=False,
                has_query_vector_space=_fn_accepts_kwarg(search_dense_fn, "query_vector_space"),
                has_use_metal=_fn_accepts_kwarg(search_dense_fn, "use_metal"),
                has_agg=False,
                has_hybrid_alpha=False,
                has_allow_mask=_fn_accepts_kwarg(search_dense_fn, "allow_mask"),
                has_allow_ids=_fn_accepts_kwarg(search_dense_fn, "allow_ids"),
            )

        fn_key = getattr(search_fn, "__func__", search_fn)
        has_k = _fn_accepts_kwarg(search_fn, "k")
        is_ivf_search = _fn_accepts_kwarg(search_fn, "top_k") and not has_k
        if is_ivf_search:
            return _VectorIndexDispatch(
                kind="ivf_search",
                fn_key=fn_key,
                has_rerank_top_r=False,
                has_rerank_k=_fn_accepts_kwarg(search_fn, "rerank_k"),
                has_nprobe=_fn_accepts_kwarg(search_fn, "nprobe"),
                has_cpu_backend=_fn_accepts_kwarg(search_fn, "cpu_backend"),
                has_query_vector_space=_fn_accepts_kwarg(search_fn, "query_vector_space"),
                has_use_metal=False,
                has_agg=False,
                has_hybrid_alpha=False,
                has_allow_mask=_fn_accepts_kwarg(search_fn, "allow_mask"),
                has_allow_ids=_fn_accepts_kwarg(search_fn, "allow_ids"),
            )

        sig_fn = search_fn if has_k else getattr(type(idx_obj), "search", search_fn)
        return _VectorIndexDispatch(
            kind="k_search",
            fn_key=fn_key,
            has_rerank_top_r=_fn_accepts_kwarg(sig_fn, "rerank_top_r"),
            has_rerank_k=_fn_accepts_kwarg(sig_fn, "rerank_k"),
            has_nprobe=_fn_accepts_kwarg(sig_fn, "nprobe"),
            has_cpu_backend=False,
            has_query_vector_space=_fn_accepts_kwarg(sig_fn, "query_vector_space"),
            has_use_metal=False,
            has_agg=_fn_accepts_kwarg(sig_fn, "agg"),
            has_hybrid_alpha=_fn_accepts_kwarg(sig_fn, "hybrid_alpha"),
            has_q_neg=_fn_accepts_kwarg(sig_fn, "q_neg"),
            has_allow_mask=_fn_accepts_kwarg(sig_fn, "allow_mask"),
            has_allow_ids=_fn_accepts_kwarg(sig_fn, "allow_ids"),
        )

    @classmethod
    def _try_build_vector_index_dispatch(cls, idx_obj: Any) -> _VectorIndexDispatch | None:
        try:
            return cls._build_vector_index_dispatch(idx_obj)
        except TypeError:
            return None

    @staticmethod
    def _search_vector_index(
        idx_obj: Any,
        q_arr: np.ndarray,
        *,
        k: int,
        rerank_top_r: int,
        agg: WindowAgg | None,
        hybrid_alpha: float | None,
        query_vector_space: str | None = None,
        use_metal: bool | None = None,
        dense_rerank_k: int | None = None,
        dense_nprobe: int | None = None,
        dispatch: _VectorIndexDispatch | None = None,
        q_neg: np.ndarray | None = None,
        neg_weight: float = 1.0,
        neg_agg: str = "sum",
        query_bits: int | None = None,
        prune_mode: str = "none",
        siftmax_t_sigma: float | None = None,
        allow_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Dispatch search across CompactRetrievalIndex, CompressedVPackIndex, and IVFPQ4DIndex/IVFMaxSimIndex."""
        search_fn = getattr(idx_obj, "search", None)
        if not callable(search_fn):
            inner = getattr(idx_obj, "index", None)
            if inner is not None and (
                callable(getattr(inner, "search_dense", None))
                or callable(getattr(inner, "search_maxsim", None))
            ):
                idx_obj = inner
            is_mv_compressed = bool(getattr(idx_obj, "is_multi_vector", False)) and callable(
                getattr(idx_obj, "search_maxsim", None)
            )
            if is_mv_compressed:
                search_maxsim_fn = idx_obj.search_maxsim
                q_ms = q_arr[:, None, :] if q_arr.ndim == 2 else q_arr
                kw_ms: dict[str, Any] = {"k": k}
                if _fn_accepts_kwarg(search_maxsim_fn, "rerank_top_r"):
                    kw_ms["rerank_top_r"] = rerank_top_r
                if query_vector_space is not None and _fn_accepts_kwarg(
                    search_maxsim_fn, "query_vector_space"
                ):
                    kw_ms["query_vector_space"] = query_vector_space
                if use_metal is not None and _fn_accepts_kwarg(search_maxsim_fn, "use_metal"):
                    kw_ms["use_metal"] = use_metal
                if query_bits is not None and _fn_accepts_kwarg(search_maxsim_fn, "query_bits"):
                    kw_ms["query_bits"] = query_bits
                if prune_mode != "none" and _fn_accepts_kwarg(search_maxsim_fn, "prune_mode"):
                    kw_ms["prune_mode"] = prune_mode
                if siftmax_t_sigma is not None and _fn_accepts_kwarg(
                    search_maxsim_fn, "siftmax_t_sigma"
                ):
                    kw_ms["siftmax_t_sigma"] = siftmax_t_sigma
                if q_neg is not None:
                    qn_ms = q_neg[:, None, :] if q_neg.ndim == 2 else q_neg
                    kw_ms["q_neg"] = qn_ms
                    kw_ms["neg_weight"] = neg_weight
                    kw_ms["neg_agg"] = neg_agg
                if allow_mask is not None:
                    if _fn_accepts_kwarg(search_maxsim_fn, "allow_mask"):
                        kw_ms["allow_mask"] = allow_mask
                    elif _fn_accepts_kwarg(search_maxsim_fn, "allow_ids"):
                        kw_ms["allow_ids"] = np.flatnonzero(allow_mask).astype(np.int32)
                    else:
                        raise TypeError(
                            f"Vector index of type {type(idx_obj).__name__!r} does not support allow_ids/allow_mask filtering"
                        )
                ids_i32, scores_f32 = search_maxsim_fn(q_ms, **kw_ms)
                if np.ndim(ids_i32) == 1:
                    ids_i32 = np.asarray(ids_i32, dtype=np.int32)[None, :]
                    scores_f32 = np.asarray(scores_f32, dtype=np.float32)[None, :]
                else:
                    ids_i32 = np.asarray(ids_i32, dtype=np.int32)
                    scores_f32 = np.asarray(scores_f32, dtype=np.float32)
                return ids_i32, scores_f32

            if q_neg is not None:
                raise ValueError(
                    "DC-MaxSim `q_neg` requires a multi-vector index with doc_offsets"
                )
            if q_arr.ndim == 3:
                raise ValueError(
                    f"3D multi-token query_vecs shape {q_arr.shape} requires a multi-vector index"
                )
            search_dense_fn = getattr(idx_obj, "search_dense", None)
            if not callable(search_dense_fn):
                raise TypeError(
                    f"Vector index of type {type(idx_obj).__name__!r} has neither .search() nor .search_dense()"
                )
            cur_key = getattr(search_dense_fn, "__func__", search_dense_fn)
            if dispatch is None or dispatch.kind != "search_dense" or dispatch.fn_key is not cur_key:
                dispatch = HybridRetrievalPipeline._build_vector_index_dispatch(idx_obj)
            kw_dense: dict[str, Any] = {"k": k}
            if dispatch.has_rerank_top_r:
                kw_dense["rerank_top_r"] = rerank_top_r
            if query_vector_space is not None and dispatch.has_query_vector_space:
                kw_dense["query_vector_space"] = query_vector_space
            if use_metal is not None and dispatch.has_use_metal:
                kw_dense["use_metal"] = use_metal
            if query_bits is not None and _fn_accepts_kwarg(search_dense_fn, "query_bits"):
                kw_dense["query_bits"] = query_bits
            if allow_mask is not None:
                if dispatch.has_allow_mask:
                    kw_dense["allow_mask"] = allow_mask
                elif dispatch.has_allow_ids:
                    kw_dense["allow_ids"] = np.flatnonzero(allow_mask).astype(np.int32)
                else:
                    raise TypeError(
                        f"Vector index of type {type(idx_obj).__name__!r} does not support allow_ids/allow_mask filtering"
                    )
            ids_i32, scores_f32 = search_dense_fn(q_arr, **kw_dense)
            if np.ndim(ids_i32) == 1:
                ids_i32 = np.asarray(ids_i32, dtype=np.int32)[None, :]
                scores_f32 = np.asarray(scores_f32, dtype=np.float32)[None, :]
            else:
                ids_i32 = np.asarray(ids_i32, dtype=np.int32)
                scores_f32 = np.asarray(scores_f32, dtype=np.float32)
            return ids_i32, scores_f32

        cur_key = getattr(search_fn, "__func__", search_fn)
        if dispatch is None or dispatch.kind == "search_dense" or dispatch.fn_key is not cur_key:
            dispatch = HybridRetrievalPipeline._build_vector_index_dispatch(idx_obj)

        if dispatch.kind == "ivf_search":
            if q_neg is not None:
                raise ValueError(
                    "DC-MaxSim `q_neg` is not supported on IVF indexes; use a multi-vector `.vpack v3` or `CompactRetrievalIndex`"
                )
            if q_arr.ndim == 3:
                raise ValueError(
                    f"3D multi-token query_vecs shape {q_arr.shape} is not supported on this IVF search path"
                )
            # Pure-CPU IVFPQ4DIndex / IVFMaxSimIndex (`vpack_ivf.py`) returns FAISS-order (scores_f32, ids_i64).
            # Bound IVF FP16 rerank_k to max(120, k) by default instead of inheriting binary_int8's 256 shortlist.
            kw_ivf: dict[str, Any] = {"top_k": k}
            if dispatch.has_rerank_k:
                if dense_rerank_k is not None:
                    kw_ivf["rerank_k"] = int(dense_rerank_k)
                else:
                    kw_ivf["rerank_k"] = min(max(int(k), int(rerank_top_r)), max(120, int(k)))
            if dense_nprobe is not None and dispatch.has_nprobe:
                kw_ivf["nprobe"] = int(dense_nprobe)
            if dispatch.has_cpu_backend:
                idx_cpu_be = getattr(idx_obj, "cpu_backend", None)
                if isinstance(idx_cpu_be, str) and idx_cpu_be and idx_cpu_be != "auto":
                    kw_ivf["cpu_backend"] = idx_cpu_be
            if query_vector_space is not None and dispatch.has_query_vector_space:
                kw_ivf["query_vector_space"] = query_vector_space
            if allow_mask is not None:
                if dispatch.has_allow_mask:
                    kw_ivf["allow_mask"] = allow_mask
                elif dispatch.has_allow_ids:
                    kw_ivf["allow_ids"] = np.flatnonzero(allow_mask).astype(np.int32)
                else:
                    raise TypeError(
                        f"Vector index of type {type(idx_obj).__name__!r} does not support allow_ids/allow_mask filtering"
                    )
            scores_f32, ids_i64 = search_fn(q_arr, **kw_ivf)
            if np.ndim(ids_i64) == 1:
                ids_i64 = np.asarray(ids_i64, dtype=np.int32)[None, :]
                scores_f32 = np.asarray(scores_f32, dtype=np.float32)[None, :]
            else:
                ids_i64 = np.asarray(ids_i64, dtype=np.int32)
                scores_f32 = np.asarray(scores_f32, dtype=np.float32)
            return ids_i64, scores_f32

        if q_neg is not None or q_arr.ndim == 3:
            if dispatch.has_q_neg:
                kw_dc: dict[str, Any] = {"k": k, "q_neg": q_neg, "neg_weight": neg_weight, "neg_agg": neg_agg}
                if dispatch.has_rerank_top_r:
                    kw_dc["rerank_top_r"] = rerank_top_r
                if dispatch.has_agg:
                    kw_dc["agg"] = agg
                if dispatch.has_hybrid_alpha:
                    kw_dc["hybrid_alpha"] = hybrid_alpha
                if query_vector_space is not None and dispatch.has_query_vector_space:
                    kw_dc["query_vector_space"] = query_vector_space
                if allow_mask is not None:
                    if dispatch.has_allow_mask:
                        kw_dc["allow_mask"] = allow_mask
                    elif dispatch.has_allow_ids:
                        kw_dc["allow_ids"] = np.flatnonzero(allow_mask).astype(np.int32)
                    else:
                        raise TypeError(
                            f"Vector index of type {type(idx_obj).__name__!r} does not support allow_ids/allow_mask filtering"
                        )
                return search_fn(q_arr, **kw_dc)
            if isinstance(idx_obj, CompactRetrievalIndex):
                if idx_obj.doc_offsets is None:
                    raise ValueError(
                        "DC-MaxSim `q_neg` requires a multi-vector CompactRetrievalIndex with doc_offsets"
                    )
                from .retrieval_index import validate_vector_space_match  # noqa: PLC0415
                from .vpack_compressed import (  # noqa: PLC0415
                    _combine_dc_scores,
                    _validate_neg_weight,
                    validate_dc_neg_agg,
                )

                alpha = _validate_neg_weight(neg_weight)
                eff_neg_agg = validate_dc_neg_agg(neg_agg)
                idx_vs = getattr(idx_obj, "vector_space", None)
                validate_vector_space_match(
                    idx_vs,
                    query_vector_space,
                    context="CompactRetrievalIndex",
                )

                def _validate_trailing_dim(arr_dim: int, name: str) -> None:
                    if idx_vs is not None:
                        if arr_dim != idx_obj.dim:
                            raise ValueError(
                                f"{name} dim {arr_dim} != index dim {idx_obj.dim} for "
                                f"vector_space={idx_vs!r} (MRL prefix truncation is disallowed)"
                            )
                    elif arr_dim < idx_obj.dim:
                        raise ValueError(f"{name} dim {arr_dim} < index dim {idx_obj.dim}")

                qp3 = q_arr[:, None, :] if q_arr.ndim == 2 else q_arr
                _validate_trailing_dim(int(qp3.shape[2]), "query_vecs")
                if not bool(np.all(np.isfinite(qp3))):
                    raise ValueError("query_vecs contains non-finite values")
                qn3: np.ndarray | None = None
                if q_neg is not None:
                    qn_raw_arr = np.asarray(q_neg)
                    if qn_raw_arr.dtype == np.bool_ or not (
                        np.issubdtype(qn_raw_arr.dtype, np.floating)
                        or np.issubdtype(qn_raw_arr.dtype, np.integer)
                    ):
                        raise ValueError(f"q_neg must have numeric dtype, got {qn_raw_arr.dtype}")
                    qn_arr = np.asarray(qn_raw_arr, dtype=np.float32)
                    if not bool(np.all(np.isfinite(qn_arr))):
                        raise ValueError("q_neg contains non-finite values")
                    qn3 = qn_arr[:, None, :] if qn_arr.ndim == 2 else qn_arr
                    _validate_trailing_dim(int(qn3.shape[2]), "q_neg")

                q_n = int(qp3.shape[0])
                q_pos_toks = int(qp3.shape[1])
                n_docs = int(idx_obj.num_docs)
                eff_k = min(int(k), n_docs)
                out_idx = np.full((q_n, k), -1, dtype=np.int32)
                out_sc = np.full((q_n, k), np.float32(-1e30), dtype=np.float32)
                if q_n == 0 or n_docs == 0:
                    return out_idx, out_sc
                valid_mask = np.diff(idx_obj.doc_offsets) > 0
                if q_pos_toks == 0:
                    s_pos = np.where(
                        valid_mask[None, :], np.float32(0.0), np.float32(-1e30)
                    ).astype(np.float32)
                    s_pos = np.broadcast_to(s_pos, (q_n, n_docs)).copy()
                else:
                    qp_flat = np.ascontiguousarray(qp3.reshape(q_n * q_pos_toks, qp3.shape[2]), dtype=np.float32)
                    pos_per_tok = idx_obj.score_all(
                        qp_flat, agg="maxsim", query_vector_space=query_vector_space
                    ).reshape(q_n, q_pos_toks, n_docs)
                    s_pos = np.full((q_n, n_docs), np.float32(-1e30), dtype=np.float32)
                    if bool(np.any(valid_mask)):
                        s_pos[:, valid_mask] = np.sum(pos_per_tok[:, :, valid_mask], axis=1, dtype=np.float32)

                if qn3 is not None:
                    q_neg_toks = int(qn3.shape[1])
                    if alpha > 0.0 and q_neg_toks > 0:
                        qn_flat = np.ascontiguousarray(
                            qn3.reshape(q_n * q_neg_toks, qn3.shape[2]), dtype=np.float32
                        )
                        neg_per_tok = idx_obj.score_all(
                            qn_flat, agg="maxsim", query_vector_space=query_vector_space
                        ).reshape(q_n, q_neg_toks, n_docs)
                        s_neg = np.full((q_n, n_docs), np.float32(-1e30), dtype=np.float32)
                        if bool(np.any(valid_mask)):
                            nv = neg_per_tok[:, :, valid_mask]
                            if eff_neg_agg == "sum":
                                s_neg[:, valid_mask] = np.sum(nv, axis=1, dtype=np.float32)
                            elif eff_neg_agg == "mean":
                                s_neg[:, valid_mask] = (
                                    np.sum(nv, axis=1, dtype=np.float32) / np.float32(q_neg_toks)
                                )
                            else:
                                s_neg[:, valid_mask] = np.max(nv, axis=1)
                        doc_scores = _combine_dc_scores(s_pos, s_neg, alpha, valid_mask=valid_mask)
                    else:
                        doc_scores = s_pos
                else:
                    doc_scores = s_pos

                if allow_mask is not None:
                    allowed_ids = np.flatnonzero(allow_mask).astype(np.int32)
                    n_allowed = int(allowed_ids.size)
                    eff_ak = min(int(k), n_allowed)
                    if eff_ak > 0:
                        for qi in range(q_n):
                            top_ids, top_vals = _exact_topk_row(doc_scores[qi, allowed_ids], allowed_ids, eff_ak)
                            n_fill = int(top_ids.size)
                            if n_fill > 0:
                                out_idx[qi, :n_fill] = top_ids
                                out_sc[qi, :n_fill] = top_vals
                    return out_idx, out_sc

                all_docs = np.arange(n_docs, dtype=np.int32)
                for qi in range(q_n):
                    row = doc_scores[qi]
                    if eff_k < n_docs:
                        part = np.argpartition(-row, eff_k - 1)[:eff_k].astype(np.int32)
                        sub_sc = row[part]
                        order = np.lexsort((part, -sub_sc))
                        out_idx[qi, :eff_k] = part[order]
                        out_sc[qi, :eff_k] = sub_sc[order]
                    else:
                        order = np.lexsort((all_docs, -row))
                        out_idx[qi, :eff_k] = all_docs[order]
                        out_sc[qi, :eff_k] = row[order]
                return out_idx, out_sc
            raise ValueError(
                f"Vector index of type {type(idx_obj).__name__!r} does not support DC-MaxSim `q_neg` / 3D multi-token queries"
            )
        kw: dict[str, Any] = {"k": k}
        if dispatch.has_rerank_top_r:
            kw["rerank_top_r"] = rerank_top_r
        if dispatch.has_rerank_k:
            if dense_rerank_k is not None:
                kw["rerank_k"] = int(dense_rerank_k)
            else:
                kw["rerank_k"] = min(max(int(k), int(rerank_top_r)), max(120, int(k)))
        if dense_nprobe is not None and dispatch.has_nprobe:
            kw["nprobe"] = int(dense_nprobe)
        if dispatch.has_agg:
            kw["agg"] = agg
        if dispatch.has_hybrid_alpha:
            kw["hybrid_alpha"] = hybrid_alpha
        if query_vector_space is not None and dispatch.has_query_vector_space:
            kw["query_vector_space"] = query_vector_space
        if allow_mask is not None:
            if dispatch.has_allow_mask:
                kw["allow_mask"] = allow_mask
            elif dispatch.has_allow_ids:
                kw["allow_ids"] = np.flatnonzero(allow_mask).astype(np.int32)
            else:
                raise TypeError(
                    f"Vector index of type {type(idx_obj).__name__!r} does not support allow_ids/allow_mask filtering"
                )
        return search_fn(q_arr, **kw)

    def _resolve_dense_partition_queries(
        self,
        q_n: int,
        eff_mode: str,
        query_vecs: Any,
        partition_query_vecs: Sequence[np.ndarray] | None,
    ) -> list[np.ndarray]:
        assert self._dense_partitions is not None
        n_parts = len(self._dense_partitions)
        if partition_query_vecs is not None:
            if query_vecs is not None:
                raise ValueError("Specify at most one of `query_vecs` or `partition_query_vecs`, not both")
            if isinstance(partition_query_vecs, (str, bytes, bytearray)) or not isinstance(
                partition_query_vecs, Sequence
            ):
                raise TypeError("partition_query_vecs must be a sequence matching dense_partitions length")
            if len(partition_query_vecs) != n_parts:
                raise ValueError(
                    f"partition_query_vecs length ({len(partition_query_vecs)}) != dense_partitions length ({n_parts})"
                )
            out_qs: list[np.ndarray] = []
            for pid, raw_q in enumerate(partition_query_vecs):
                q_p = np.asarray(raw_q)
                if q_p.ndim == 1:
                    q_p = q_p[None, :]
                if q_p.ndim not in (2, 3) or int(q_p.shape[0]) != q_n:
                    raise ValueError(
                        f"partition_query_vecs[{pid}] batch size ({q_p.shape[0] if q_p.ndim >= 1 else None}) != queries len ({q_n})"
                    )
                out_qs.append(q_p)
            return out_qs

        if query_vecs is None:
            raise ValueError(f"mode={eff_mode!r} requires `query_vecs` or `partition_query_vecs`")

        if (
            isinstance(query_vecs, (list, tuple))
            and len(query_vecs) == n_parts
            and all(isinstance(x, np.ndarray) for x in query_vecs)
        ):
            if q_n == 1 and all(x.ndim == 1 for x in query_vecs):
                return [x[None, :] for x in query_vecs]
            if all(x.ndim in (2, 3) and int(x.shape[0]) == q_n for x in query_vecs):
                return list(query_vecs)

        q_arr = np.asarray(query_vecs)
        if q_arr.ndim == 1:
            q_arr = q_arr[None, :]
        if q_arr.ndim not in (2, 3) or int(q_arr.shape[0]) != q_n:
            raise ValueError(
                f"query_vecs batch size ({q_arr.shape[0] if q_arr.ndim >= 1 else None}) != queries len ({q_n})"
            )
        return [q_arr] * n_parts

    def _validate_dense_partitions_call(
        self,
        part_queries: Sequence[np.ndarray],
        *,
        query_vector_space: str | None,
        global_bool_mask: np.ndarray | None,
    ) -> None:
        assert self._dense_partitions is not None
        for pid, (part_obj, disp, q_p) in enumerate(
            zip(
                self._dense_partitions,
                self._dense_partition_dispatches,
                part_queries,
                strict=True,
            )
        ):
            qvs_p = (
                self.dense_partition_query_vector_spaces[pid]
                if self.dense_partition_query_vector_spaces is not None
                else query_vector_space
            )
            validate_vector_space_match(
                getattr(part_obj, "vector_space", None),
                qvs_p,
                context=f"dense_partitions[{pid}]",
            )
            if isinstance(part_obj, CompactRetrievalIndex) and q_p.ndim == 2:
                part_obj._prepare_queries(q_p, query_vector_space=qvs_p)
            if global_bool_mask is not None and not isinstance(part_obj, CompactRetrievalIndex):
                eff_disp = disp if disp is not None else self._try_build_vector_index_dispatch(part_obj)
                if eff_disp is not None and not (eff_disp.has_allow_mask or eff_disp.has_allow_ids):
                    raise TypeError(
                        f"dense_partitions[{pid}] of type {type(part_obj).__name__!r} does not support allow_ids/allow_mask filtering"
                    )

    def _search_dense_partitions(
        self,
        part_queries: Sequence[np.ndarray],
        *,
        k: int,
        rerank_top_r: int,
        agg: WindowAgg | None,
        hybrid_alpha: float | None,
        query_vector_space: str | None,
        q_neg: np.ndarray | None,
        neg_weight: float,
        neg_agg: str,
        query_bits: int | None,
        prune_mode: str,
        siftmax_t_sigma: float | None,
        global_bool_mask: np.ndarray | None,
        potas_config: PoTASConfig | None,
        potas_calibrator: Any,
        potas_target_partition: int,
        potas_dedup_policy: DedupPolicy,
        potas_candidate_k: int | None,
        potas_update_state: bool,
    ) -> tuple[np.ndarray, np.ndarray, list[MultiMergedTopKResult]]:
        assert self._dense_partitions is not None
        assert self._dense_partition_doc_ids is not None
        self._validate_dense_partitions_call(
            part_queries,
            query_vector_space=query_vector_space,
            global_bool_mask=global_bool_mask,
        )
        q_n = int(part_queries[0].shape[0])
        eff_cand_k = (
            max(int(k), int(potas_candidate_k))
            if potas_candidate_k is not None
            else max(int(k), self.dense_top_k, 200)
        )
        part_results: list[tuple[np.ndarray, np.ndarray, int]] = []
        for pid, (part_obj, disp, dmap, q_p) in enumerate(
            zip(
                self._dense_partitions,
                self._dense_partition_dispatches,
                self._dense_partition_doc_ids,
                part_queries,
                strict=True,
            )
        ):
            qvs_p = (
                self.dense_partition_query_vector_spaces[pid]
                if self.dense_partition_query_vector_spaces is not None
                else query_vector_space
            )
            if global_bool_mask is not None:
                lmask_p: np.ndarray | None = (
                    np.ascontiguousarray(global_bool_mask[dmap], dtype=np.bool_)
                    if dmap is not None
                    else global_bool_mask
                )
                n_eff_p = int(np.count_nonzero(lmask_p))
            else:
                lmask_p = None
                n_eff_p = int(part_obj.num_docs)

            if n_eff_p == 0:
                part_results.append(
                    (
                        np.empty((q_n, 0), dtype=np.int32),
                        np.empty((q_n, 0), dtype=np.float32),
                        0,
                    )
                )
                continue

            k_p = min(eff_cand_k, n_eff_p)
            eff_lmask = None if (lmask_p is not None and n_eff_p == int(part_obj.num_docs)) else lmask_p
            p_idx, p_sc = self._search_vector_index(
                part_obj,
                q_p,
                k=k_p,
                rerank_top_r=max(int(rerank_top_r), k_p),
                agg=agg,
                hybrid_alpha=hybrid_alpha,
                query_vector_space=qvs_p,
                use_metal=self.dense_use_metal,
                dense_rerank_k=self.dense_rerank_k,
                dense_nprobe=self.dense_nprobe,
                dispatch=disp,
                q_neg=q_neg,
                neg_weight=neg_weight,
                neg_agg=neg_agg,
                query_bits=query_bits,
                prune_mode=prune_mode,
                siftmax_t_sigma=siftmax_t_sigma,
                allow_mask=eff_lmask,
            )
            part_results.append((p_idx, p_sc, n_eff_p))

        merged_idx, merged_sc, details_list = CompactRetrievalIndex.merge_partition_results(
            part_results,
            k=k,
            target_partition=potas_target_partition,
            config=potas_config,
            calibrator=potas_calibrator,
            dedup_policy=potas_dedup_policy,
            assume_sorted=True,
            update_state=potas_update_state,
            doc_id_maps=self._dense_partition_doc_ids,
            return_details=True,
        )
        return (
            np.asarray(merged_idx, dtype=np.int32),
            np.asarray(merged_sc, dtype=np.float32),
            list(details_list),  # type: ignore[arg-type]
        )

    def _search_bm25_stage(
        self,
        q_list: list[str],
        *,
        k: int,
        positive_only: bool,
        agg: WindowAgg | None,
        hybrid_alpha: float | None,
        allowed_docs: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if allowed_docs is None or int(allowed_docs.size) == self.num_docs:
            return self.bm25_index.search(
                q_list,
                k=k,
                positive_only=positive_only,
                agg=agg,
                hybrid_alpha=hybrid_alpha,
            )
        q_n = len(q_list)
        out_idx = np.full((q_n, k), -1, dtype=np.int32)
        out_sc = np.full((q_n, k), np.float32(-1e30), dtype=np.float32)
        if q_n == 0 or int(allowed_docs.size) == 0:
            return out_idx, out_sc
        scores = self.bm25_index.score_all(q_list, agg=agg, hybrid_alpha=hybrid_alpha)
        for qi in range(q_n):
            sub_sc = scores[qi, allowed_docs]
            if positive_only:
                pos = sub_sc > np.float32(0.0)
                cand_ids = allowed_docs[pos]
                cand_sc = sub_sc[pos]
            else:
                cand_ids = allowed_docs
                cand_sc = sub_sc
            take = min(int(k), int(cand_ids.size))
            if take > 0:
                top_ids, top_vals = _exact_topk_row(cand_sc, cand_ids, take)
                n_fill = int(top_ids.size)
                if n_fill > 0:
                    out_idx[qi, :n_fill] = top_ids
                    out_sc[qi, :n_fill] = top_vals
        return out_idx, out_sc

    def _resolve_mode(
        self, mode: RetrievalMode
    ) -> Literal[
        "dense",
        "bm25",
        "hybrid",
        "dense_rerank",
        "hybrid_rerank",
        "maxsim",
        "margin_maxsim",
        "maxsim_rerank",
        "margin_maxsim_rerank",
    ]:
        if mode not in VALID_RETRIEVAL_MODES:
            raise ValueError(f"mode must be one of {sorted(VALID_RETRIEVAL_MODES)}, got {mode!r}")
        if mode == "auto":
            if self.has_reranker and self.doc_texts is not None:
                return "hybrid_rerank"
            return "hybrid"
        if mode in ("hybrid_rerank", "dense_rerank", "maxsim_rerank", "margin_maxsim_rerank"):
            if not self.has_reranker:
                raise ValueError(f"mode={mode!r} requires `reranker` or `reranker_factory`")
            if self.doc_texts is None:
                raise ValueError(f"mode={mode!r} requires `doc_texts` to format candidates")
        return mode

    def _resolve_fusion_mode(self, fusion_mode: FusionMode | None) -> FusionMode:
        eff = self.fusion_mode if fusion_mode is None else fusion_mode
        if eff not in VALID_FUSION_MODES:
            raise ValueError(
                f"fusion_mode must be one of {sorted(VALID_FUSION_MODES)}, got {eff!r}"
            )
        return eff

    def _build_laya_candidates(
        self,
        doc_indices: Sequence[int],
        *,
        deduplicate_labels: bool,
    ) -> list[dict[str, Any]]:
        assert self.doc_texts is not None
        n_docs = len(self.doc_texts)
        candidates: list[dict[str, Any]] = []
        for doc_idx in doc_indices:
            doc_id = self.doc_ids[doc_idx]
            title = self.doc_titles[doc_idx] if self.doc_titles is not None else doc_id
            if deduplicate_labels:
                label = f"{title} [#{doc_idx}]"
            else:
                label = title
            card: dict[str, Any] = {
                "id": doc_id,
                "doc_idx": int(doc_idx),
                "label": label,
                "definition": self.doc_texts[doc_idx],
            }
            if self.doc_headers is not None:
                card["header"] = self.doc_headers[doc_idx]
            if self.neighbor_context_chars > 0:
                if doc_idx > 0:
                    prev_same = (
                        self.doc_titles[doc_idx - 1] == self.doc_titles[doc_idx]
                        if self.doc_titles is not None
                        else (self.doc_ids[doc_idx - 1].split("#", 1)[0] == doc_id.split("#", 1)[0])
                    )
                    if prev_same:
                        card["prev_text"] = self.doc_texts[doc_idx - 1][-self.neighbor_context_chars :]
                if doc_idx + 1 < n_docs:
                    next_same = (
                        self.doc_titles[doc_idx + 1] == self.doc_titles[doc_idx]
                        if self.doc_titles is not None
                        else (self.doc_ids[doc_idx + 1].split("#", 1)[0] == doc_id.split("#", 1)[0])
                    )
                    if next_same:
                        card["next_text"] = self.doc_texts[doc_idx + 1][: self.neighbor_context_chars]
            candidates.append(card)
        return candidates

    def _finalize_reranked_cards(
        self,
        *,
        reranked_cards: Sequence[Mapping[str, Any]],
        pool_scores: Sequence[tuple[int, float]],
        eff_k: int,
        eff_rr_k: int,
        reranker: Any,
        w_laya: float,
        w_prior: float,
        d_rank_map: Mapping[int, tuple[int, float]],
        b_rank_map: Mapping[int, tuple[int, float]],
        collect_details: bool,
    ) -> tuple[list[int], list[float], list[HybridSearchHit]]:
        rerank_pool = [int(di) for di, _ in pool_scores[:eff_rr_k]]
        tail_pool = [int(di) for di, _ in pool_scores[eff_rr_k:]]
        base_score_map = {int(di): float(sc) for di, sc in pool_scores}
        pos_by_doc = {di: pos for pos, di in enumerate(rerank_pool)}
        m = len(rerank_pool)

        seen_docs: set[int] = set()
        reranked_head: list[tuple[int, float | None, str | None, float]] = []
        max_tail_sc = max((base_score_map[di] for di in tail_pool), default=0.0)
        head_offset = max_tail_sc + 1.0
        is_genrm = isinstance(reranker, GenRMRerankFusion)
        is_genrm_choice = is_genrm and getattr(reranker, "genrm_mode", "pointwise") == "choice"
        has_any_scored = any(card.get("layaScore") is not None for card in reranked_cards)
        choice_scale = 1.0
        if is_genrm_choice:
            max_choice_p = max(
                (float(card["layaScore"]) for card in reranked_cards if card.get("layaScore") is not None),
                default=0.0,
            )
            max_none_p = max(
                (float(card["genrmNoneProb"]) for card in reranked_cards if card.get("genrmNoneProb") is not None),
                default=0.0,
            )
            choice_scale = max(max_choice_p, max_none_p)
        s1_vals = [float(sc) for _, sc in pool_scores[:eff_rr_k]]
        s1_min = min(s1_vals, default=0.0)
        s1_span = max(1e-6, max(s1_vals, default=0.0) - s1_min)

        for card in reranked_cards:
            di = int(card["doc_idx"])
            if di in seen_docs:
                continue
            seen_docs.add(di)
            laya_sc_raw = card.get("layaScore")
            laya_sc = float(laya_sc_raw) if laya_sc_raw is not None else None
            decision = card.get("rerankDecision")
            if decision == "exact":
                mono_sc = head_offset + 2.0
            elif laya_sc is not None:
                orig_pos = pos_by_doc.get(di, m)
                if is_genrm:
                    prior = (base_score_map[di] - s1_min) / s1_span
                else:
                    prior = 1.0 - (float(orig_pos) / float(max(1, m)))
                score_term = (
                    (laya_sc / choice_scale if choice_scale > 1e-12 else 0.0)
                    if is_genrm_choice
                    else laya_sc
                )
                blended = w_laya * score_term + w_prior * prior
                mono_sc = head_offset + blended
            elif is_genrm and has_any_scored:
                mono_sc = base_score_map[di]
            else:
                mono_sc = head_offset + (1.0 / float(1 + len(reranked_head)))
            reranked_head.append((di, laya_sc, str(decision) if decision is not None else None, mono_sc))
        if is_genrm:
            reranked_head.sort(key=lambda tup: (-tup[3], -(tup[1] if tup[1] is not None else -1.0)))

        for di in rerank_pool:
            if di not in seen_docs:
                seen_docs.add(di)
                reranked_head.append((di, None, None, base_score_map[di]))

        combined: list[tuple[int, float | None, str | None, float]] = list(reranked_head)
        for di in tail_pool:
            if di not in seen_docs:
                seen_docs.add(di)
                combined.append((di, None, None, base_score_map[di]))

        take = min(eff_k, len(combined))
        out_ids: list[int] = []
        out_scs: list[float] = []
        hits: list[HybridSearchHit] = []
        prev_sc = float("inf")
        for pos in range(take):
            di, laya_sc, decision, mono_sc = combined[pos]
            safe_sc = min(prev_sc, mono_sc)
            prev_sc = safe_sc
            out_ids.append(di)
            out_scs.append(safe_sc)
            if collect_details:
                d_info = d_rank_map.get(di)
                b_info = b_rank_map.get(di)
                hits.append(
                    HybridSearchHit(
                        doc_idx=di,
                        doc_id=self.doc_ids[di],
                        score=float(safe_sc),
                        rrf_score=base_score_map[di],
                        dense_score=d_info[1] if d_info is not None else None,
                        dense_rank=d_info[0] if d_info is not None else None,
                        bm25_score=b_info[1] if b_info is not None else None,
                        bm25_rank=b_info[0] if b_info is not None else None,
                        laya_score=laya_sc,
                        rerank_decision=decision,
                    )
                )
        return out_ids, out_scs, hits

    def _rerank_candidates(
        self,
        *,
        query_text: str,
        pool_scores: Sequence[tuple[int, float]],
        eff_k: int,
        eff_rr_k: int,
        reranker: Any,
        dedup_labels: bool,
        w_laya: float,
        w_prior: float,
        d_rank_map: Mapping[int, tuple[int, float]],
        b_rank_map: Mapping[int, tuple[int, float]],
        collect_details: bool,
    ) -> tuple[list[int], list[float], list[HybridSearchHit]]:
        rerank_pool = [int(di) for di, _ in pool_scores[:eff_rr_k]]
        cands = self._build_laya_candidates(rerank_pool, deduplicate_labels=dedup_labels)
        reranked_cards = reranker.rerank(
            query=query_text,
            candidates=cands,
            limit=len(rerank_pool),
        )
        return self._finalize_reranked_cards(
            reranked_cards=reranked_cards,
            pool_scores=pool_scores,
            eff_k=eff_k,
            eff_rr_k=eff_rr_k,
            reranker=reranker,
            w_laya=w_laya,
            w_prior=w_prior,
            d_rank_map=d_rank_map,
            b_rank_map=b_rank_map,
            collect_details=collect_details,
        )

    def _run_batch(
        self,
        q_list: list[str],
        query_vecs: np.ndarray | Sequence[np.ndarray] | None,
        eff_k: int,
        eff_mode: Literal[
            "dense",
            "bm25",
            "hybrid",
            "dense_rerank",
            "hybrid_rerank",
            "maxsim",
            "margin_maxsim",
            "maxsim_rerank",
            "margin_maxsim_rerank",
        ],
        *,
        dense_top_k: int | None,
        bm25_top_k: int | None,
        rerank_top_k: int | None,
        agg: WindowAgg | None,
        hybrid_alpha: float | None,
        collect_details: bool,
        fusion_mode: FusionMode | None = None,
        query_vector_space: str | None = None,
        q_neg: np.ndarray | None = None,
        neg_weight: float = 1.0,
        neg_agg: str = "sum",
        query_bits: int | None = None,
        prune_mode: str = "none",
        siftmax_t_sigma: float | None = None,
        partition_query_vecs: Sequence[np.ndarray] | None = None,
        potas_config: PoTASConfig | None = None,
        potas_calibrator: (
            PoTASCalibrator
            | Sequence[PoTASCalibrator | None]
            | Mapping[int, PoTASCalibrator | None]
            | None
        ) = None,
        potas_target_partition: int | None = None,
        potas_dedup_policy: DedupPolicy | None = None,
        potas_candidate_k: int | None = None,
        potas_update_state: bool | None = None,
        allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
        allow_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[list[HybridSearchHit]]]:
        if self._dense_partitions is None:
            out_idx, out_sc, details, _ = self._run_batch_impl(
                q_list,
                query_vecs,
                eff_k,
                eff_mode,
                dense_top_k=dense_top_k,
                bm25_top_k=bm25_top_k,
                rerank_top_k=rerank_top_k,
                agg=agg,
                hybrid_alpha=hybrid_alpha,
                collect_details=collect_details,
                fusion_mode=fusion_mode,
                query_vector_space=query_vector_space,
                q_neg=q_neg,
                neg_weight=neg_weight,
                neg_agg=neg_agg,
                query_bits=query_bits,
                prune_mode=prune_mode,
                siftmax_t_sigma=siftmax_t_sigma,
                partition_query_vecs=partition_query_vecs,
                potas_config=potas_config,
                potas_calibrator=potas_calibrator,
                potas_target_partition=potas_target_partition,
                potas_dedup_policy=potas_dedup_policy,
                potas_candidate_k=potas_candidate_k,
                potas_update_state=potas_update_state,
                allow_ids=allow_ids,
                allow_mask=allow_mask,
            )
            return out_idx, out_sc, details
        try:
            out_idx, out_sc, details, potas_results = self._run_batch_impl(
                q_list,
                query_vecs,
                eff_k,
                eff_mode,
                dense_top_k=dense_top_k,
                bm25_top_k=bm25_top_k,
                rerank_top_k=rerank_top_k,
                agg=agg,
                hybrid_alpha=hybrid_alpha,
                collect_details=collect_details,
                fusion_mode=fusion_mode,
                query_vector_space=query_vector_space,
                q_neg=q_neg,
                neg_weight=neg_weight,
                neg_agg=neg_agg,
                query_bits=query_bits,
                prune_mode=prune_mode,
                siftmax_t_sigma=siftmax_t_sigma,
                partition_query_vecs=partition_query_vecs,
                potas_config=potas_config,
                potas_calibrator=potas_calibrator,
                potas_target_partition=potas_target_partition,
                potas_dedup_policy=potas_dedup_policy,
                potas_candidate_k=potas_candidate_k,
                potas_update_state=potas_update_state,
                allow_ids=allow_ids,
                allow_mask=allow_mask,
            )
        except BaseException:
            self._set_last_potas_results([])
            raise
        self._set_last_potas_results(potas_results)
        return out_idx, out_sc, details

    def _run_batch_impl(
        self,
        q_list: list[str],
        query_vecs: np.ndarray | Sequence[np.ndarray] | None,
        eff_k: int,
        eff_mode: Literal[
            "dense",
            "bm25",
            "hybrid",
            "dense_rerank",
            "hybrid_rerank",
            "maxsim",
            "margin_maxsim",
            "maxsim_rerank",
            "margin_maxsim_rerank",
        ],
        *,
        dense_top_k: int | None,
        bm25_top_k: int | None,
        rerank_top_k: int | None,
        agg: WindowAgg | None,
        hybrid_alpha: float | None,
        collect_details: bool,
        fusion_mode: FusionMode | None = None,
        query_vector_space: str | None = None,
        q_neg: np.ndarray | None = None,
        neg_weight: float = 1.0,
        neg_agg: str = "sum",
        query_bits: int | None = None,
        prune_mode: str = "none",
        siftmax_t_sigma: float | None = None,
        partition_query_vecs: Sequence[np.ndarray] | None = None,
        potas_config: PoTASConfig | None = None,
        potas_calibrator: (
            PoTASCalibrator
            | Sequence[PoTASCalibrator | None]
            | Mapping[int, PoTASCalibrator | None]
            | None
        ) = None,
        potas_target_partition: int | None = None,
        potas_dedup_policy: DedupPolicy | None = None,
        potas_candidate_k: int | None = None,
        potas_update_state: bool | None = None,
        allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
        allow_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[list[HybridSearchHit]], list[MultiMergedTopKResult]]:
        eff_fusion_mode = self._resolve_fusion_mode(fusion_mode)
        if self.dense_partition_query_vector_spaces is not None and query_vector_space is not None:
            raise ValueError(
                "Cannot pass per-call `query_vector_space` when pipeline is configured with `dense_partition_query_vector_spaces`"
            )
        eff_q_vs = self.query_vector_space if query_vector_space is None else query_vector_space
        from .vpack_compressed import _resolve_siftmax_t_sigma, validate_prune_mode  # noqa: PLC0415

        prune_mode = validate_prune_mode(prune_mode)
        if siftmax_t_sigma is not None:
            _resolve_siftmax_t_sigma(1, siftmax_t_sigma)
        q_n = len(q_list)
        out_idx = np.full((q_n, eff_k), -1, dtype=np.int32)
        out_sc = np.full((q_n, eff_k), -1e30, dtype=np.float32)
        details: list[list[HybridSearchHit]] = [[] for _ in range(q_n)]
        potas_results: list[MultiMergedTopKResult] = []

        has_dc_args = (
            q_neg is not None
            or type(neg_weight) not in (int, float)
            or neg_weight != 1.0
            or type(neg_agg) is not str
            or neg_agg != "sum"
        )
        if has_dc_args:
            from .vpack_compressed import _validate_neg_weight, validate_dc_neg_agg  # noqa: PLC0415

            _validate_neg_weight(neg_weight)
            validate_dc_neg_agg(neg_agg)

        eff_potas_tgt = self.potas_target_partition
        eff_potas_dedup: DedupPolicy = self.potas_dedup_policy
        eff_potas_cand_k: int | None = self.potas_candidate_k
        eff_potas_update: bool = self.potas_update_state
        eff_potas_cal: Any = self.potas_calibrator
        eff_potas_cfg: PoTASConfig | None = self.potas_config
        if self._dense_partitions is None:
            if (
                partition_query_vecs is not None
                or potas_config is not None
                or potas_calibrator is not None
                or potas_target_partition is not None
                or potas_dedup_policy is not None
                or potas_candidate_k is not None
                or potas_update_state is not None
            ):
                raise ValueError(
                    "partition_query_vecs and potas_* overrides require a pipeline configured with `dense_partitions`"
                )
        else:
            n_parts = len(self._dense_partitions)
            if potas_target_partition is not None:
                raw_t = _validate_potas_int_arg(potas_target_partition, "potas_target_partition")
                eff_potas_tgt = raw_t if raw_t >= 0 else n_parts + raw_t
                if not (0 <= eff_potas_tgt < n_parts):
                    raise ValueError(
                        f"potas_target_partition={potas_target_partition} out of range for {n_parts} partitions"
                    )
            if potas_dedup_policy is not None:
                if potas_dedup_policy not in VALID_DEDUP_POLICIES:
                    raise ValueError(
                        f"Unsupported potas_dedup_policy={potas_dedup_policy!r}; expected one of {sorted(VALID_DEDUP_POLICIES)}"
                    )
                eff_potas_dedup = potas_dedup_policy
            if potas_candidate_k is not None:
                eff_potas_cand_k = _validate_potas_int_arg(
                    potas_candidate_k, "potas_candidate_k", min_value=1
                )
            if potas_update_state is not None:
                eff_potas_update = bool(potas_update_state)
            if potas_calibrator is not None:
                eff_potas_cal = potas_calibrator
                eff_potas_cfg = potas_config
            elif potas_config is not None:
                eff_potas_cfg = potas_config
            _resolve_partition_calibrators(eff_potas_cal, n_parts, eff_potas_tgt, eff_potas_cfg)

        eff_ms_q_vs = (
            self.dense_partition_query_vector_spaces[eff_potas_tgt]
            if self.dense_partition_query_vector_spaces is not None
            else eff_q_vs
        )

        global_bool_mask: np.ndarray | None = None
        allowed_docs: np.ndarray | None = None
        if allow_ids is not None or allow_mask is not None:
            _, allowed_docs = _resolve_allow_filter(allow_ids, allow_mask, self.num_docs)
            assert allowed_docs is not None
            if isinstance(allow_mask, np.ndarray) and allow_mask.dtype == np.bool_:
                global_bool_mask = np.ascontiguousarray(allow_mask, dtype=np.bool_)
            else:
                global_bool_mask = np.zeros((self.num_docs,), dtype=np.bool_)
                if allowed_docs.size > 0:
                    global_bool_mask[allowed_docs] = True

        if q_n == 0 or self.num_docs == 0:
            if eff_mode != "bm25":
                if self._dense_partitions is not None and (
                    eff_mode in ("dense", "hybrid", "dense_rerank", "hybrid_rerank", "margin_maxsim")
                    or self.maxsim_index is None
                ):
                    for pid, part_obj in enumerate(self._dense_partitions):
                        qvs_p = (
                            self.dense_partition_query_vector_spaces[pid]
                            if self.dense_partition_query_vector_spaces is not None
                            else eff_q_vs
                        )
                        validate_vector_space_match(
                            getattr(part_obj, "vector_space", None),
                            qvs_p,
                            context=f"dense_partitions[{pid}]",
                        )
                if self.maxsim_index is not None and eff_mode in (
                    "maxsim",
                    "maxsim_rerank",
                    "margin_maxsim_rerank",
                    "margin_maxsim",
                ):
                    validate_vector_space_match(
                        getattr(self.maxsim_index, "vector_space", None),
                        eff_ms_q_vs,
                        context="maxsim_index",
                    )
            return out_idx, out_sc, details, potas_results

        eff_agg = agg if agg is not None else self.default_agg
        eff_alpha = self.default_hybrid_alpha if hybrid_alpha is None else float(hybrid_alpha)

        q_neg_arr: np.ndarray | None = None
        part_qs: list[np.ndarray] | None = None
        if eff_mode in (
            "dense",
            "hybrid",
            "dense_rerank",
            "hybrid_rerank",
            "maxsim",
            "margin_maxsim",
            "maxsim_rerank",
            "margin_maxsim_rerank",
        ):
            if self._dense_partitions is not None:
                part_qs = self._resolve_dense_partition_queries(
                    q_n, eff_mode, query_vecs, partition_query_vecs
                )
                q_arr: np.ndarray | None = part_qs[eff_potas_tgt]
            else:
                if query_vecs is None:
                    raise ValueError(f"mode={eff_mode!r} requires `query_vecs`")
                q_arr = np.asarray(query_vecs)
                if q_arr.ndim == 1:
                    q_arr = q_arr[None, :]
                if q_arr.ndim not in (2, 3) or int(q_arr.shape[0]) != q_n:
                    raise ValueError(
                        f"query_vecs batch size ({q_arr.shape[0] if q_arr.ndim >= 1 else None}) != queries len ({q_n})"
                    )
            if q_neg is not None:
                q_neg_raw = np.asarray(q_neg)
                if q_neg_raw.dtype == np.bool_ or not (
                    np.issubdtype(q_neg_raw.dtype, np.floating)
                    or np.issubdtype(q_neg_raw.dtype, np.integer)
                ):
                    raise ValueError(f"q_neg must have numeric dtype, got {q_neg_raw.dtype}")
                q_neg_arr = np.asarray(q_neg_raw, dtype=np.float32)
                if q_neg_arr.ndim == 1:
                    if q_n == 1:
                        q_neg_arr = q_neg_arr[None, :]
                    else:
                        q_neg_arr = np.ascontiguousarray(
                            np.broadcast_to(q_neg_arr[None, :], (q_n, int(q_neg_arr.shape[0]))).copy(),
                            dtype=np.float32,
                        )
                elif q_neg_arr.ndim == 2:
                    if int(q_neg_arr.shape[0]) == 0:
                        q_neg_arr = np.empty((q_n, 0, int(q_neg_arr.shape[1])), dtype=np.float32)
                    elif int(q_neg_arr.shape[0]) == q_n:
                        pass
                    elif q_n == 1:
                        q_neg_arr = q_neg_arr[None, :, :]
                    else:
                        raise ValueError(
                            f"q_neg batch size ({q_neg_arr.shape[0]}) != queries len ({q_n})"
                        )
                elif q_neg_arr.ndim == 3:
                    if int(q_neg_arr.shape[0]) != q_n:
                        raise ValueError(
                            f"q_neg batch size ({q_neg_arr.shape[0]}) != queries len ({q_n})"
                        )
                else:
                    raise ValueError(f"q_neg must be 1D, 2D, or 3D, got shape {q_neg_arr.shape}")
                assert q_arr is not None
                if q_arr.ndim == 2 and q_neg_arr.ndim == 3:
                    q_arr = q_arr[:, None, :]
                    if part_qs is not None:
                        part_qs = [qp[:, None, :] if qp.ndim == 2 else qp for qp in part_qs]
                elif q_arr.ndim == 3 and q_neg_arr.ndim == 2:
                    q_neg_arr = q_neg_arr[:, None, :]
        else:
            if q_neg is not None:
                raise ValueError("q_neg (DC-MaxSim) is not supported in mode='bm25'")
            q_arr = None

        if allowed_docs is not None and int(allowed_docs.size) == 0:
            uses_dense_parts = (
                self._dense_partitions is not None
                and part_qs is not None
                and (
                    eff_mode in ("dense", "hybrid", "dense_rerank", "hybrid_rerank", "margin_maxsim")
                    or self.maxsim_index is None
                )
            )
            if uses_dense_parts:
                assert part_qs is not None
                self._validate_dense_partitions_call(
                    part_qs,
                    query_vector_space=eff_q_vs,
                    global_bool_mask=global_bool_mask,
                )
            if self.maxsim_index is not None and eff_mode in (
                "maxsim",
                "maxsim_rerank",
                "margin_maxsim_rerank",
                "margin_maxsim",
            ):
                validate_vector_space_match(
                    getattr(self.maxsim_index, "vector_space", None),
                    eff_ms_q_vs,
                    context="maxsim_index",
                )
            return out_idx, out_sc, details, potas_results

        if eff_mode == "dense":
            assert q_arr is not None
            if self._dense_partitions is not None:
                assert part_qs is not None
                d_idx, d_sc, potas_results = self._search_dense_partitions(
                    part_qs,
                    k=eff_k,
                    rerank_top_r=self.dense_rerank_top_r,
                    agg=eff_agg,
                    hybrid_alpha=eff_alpha,
                    query_vector_space=eff_q_vs,
                    q_neg=q_neg_arr,
                    neg_weight=neg_weight,
                    neg_agg=neg_agg,
                    query_bits=query_bits,
                    prune_mode=prune_mode,
                    siftmax_t_sigma=siftmax_t_sigma,
                    global_bool_mask=global_bool_mask,
                    potas_config=eff_potas_cfg,
                    potas_calibrator=eff_potas_cal,
                    potas_target_partition=eff_potas_tgt,
                    potas_dedup_policy=eff_potas_dedup,
                    potas_candidate_k=eff_potas_cand_k,
                    potas_update_state=eff_potas_update,
                )
            else:
                d_idx, d_sc = self._search_vector_index(
                    self.dense_index,
                    q_arr,
                    k=eff_k,
                    rerank_top_r=self.dense_rerank_top_r,
                    agg=eff_agg,
                    hybrid_alpha=eff_alpha,
                    query_vector_space=eff_q_vs,
                    use_metal=self.dense_use_metal,
                    dense_rerank_k=self.dense_rerank_k,
                    dense_nprobe=self.dense_nprobe,
                    dispatch=self._dense_dispatch,
                    q_neg=q_neg_arr,
                    neg_weight=neg_weight,
                    neg_agg=neg_agg,
                    query_bits=query_bits,
                    prune_mode=prune_mode,
                    siftmax_t_sigma=siftmax_t_sigma,
                    allow_mask=global_bool_mask,
                )
            if collect_details:
                for qi in range(q_n):
                    for r_pos in range(eff_k):
                        di = int(d_idx[qi, r_pos])
                        if di < 0:
                            continue
                        sc_v = float(d_sc[qi, r_pos])
                        details[qi].append(
                            HybridSearchHit(
                                doc_idx=di,
                                doc_id=self.doc_ids[di],
                                score=sc_v,
                                rrf_score=0.0,
                                dense_score=sc_v,
                                dense_rank=r_pos + 1,
                            )
                        )
            return d_idx, d_sc, details, potas_results

        if eff_mode in ("maxsim", "margin_maxsim"):
            assert q_arr is not None
            ms_idx_obj = self._effective_maxsim_index()
            ms_dispatch = self._effective_maxsim_dispatch()
            ms_agg: WindowAgg = agg if agg is not None else "maxsim"
            use_part_for_ms = self._dense_partitions is not None and self.maxsim_index is None
            if eff_mode == "maxsim" or q_neg_arr is not None:
                if use_part_for_ms:
                    assert part_qs is not None
                    m_idx, m_sc, potas_results = self._search_dense_partitions(
                        part_qs,
                        k=eff_k,
                        rerank_top_r=self.dense_rerank_top_r,
                        agg=ms_agg,
                        hybrid_alpha=eff_alpha,
                        query_vector_space=eff_q_vs,
                        q_neg=q_neg_arr,
                        neg_weight=neg_weight,
                        neg_agg=neg_agg,
                        query_bits=query_bits,
                        prune_mode=prune_mode,
                        siftmax_t_sigma=siftmax_t_sigma,
                        global_bool_mask=global_bool_mask,
                        potas_config=eff_potas_cfg,
                        potas_calibrator=eff_potas_cal,
                        potas_target_partition=eff_potas_tgt,
                        potas_dedup_policy=eff_potas_dedup,
                        potas_candidate_k=eff_potas_cand_k,
                        potas_update_state=eff_potas_update,
                    )
                else:
                    m_idx, m_sc = self._search_vector_index(
                        ms_idx_obj,
                        q_arr,
                        k=eff_k,
                        rerank_top_r=self.dense_rerank_top_r,
                        agg=ms_agg,
                        hybrid_alpha=eff_alpha,
                        query_vector_space=eff_ms_q_vs,
                        use_metal=self.dense_use_metal,
                        dense_rerank_k=self.dense_rerank_k,
                        dense_nprobe=self.dense_nprobe,
                        dispatch=ms_dispatch,
                        q_neg=q_neg_arr,
                        neg_weight=neg_weight,
                        neg_agg=neg_agg,
                        query_bits=query_bits,
                        prune_mode=prune_mode,
                        siftmax_t_sigma=siftmax_t_sigma,
                        allow_mask=global_bool_mask,
                    )
            else:
                if self.maxsim_index is not None:
                    validate_vector_space_match(
                        getattr(self.maxsim_index, "vector_space", None),
                        eff_ms_q_vs,
                        context="maxsim_index",
                    )
                probe_k = min(self.num_docs, max(eff_k, self.margin_gap_rank + 1))
                if self._dense_partitions is not None:
                    assert part_qs is not None
                    d_idx, d_sc, potas_results = self._search_dense_partitions(
                        part_qs,
                        k=probe_k,
                        rerank_top_r=self.dense_rerank_top_r,
                        agg=eff_agg,
                        hybrid_alpha=eff_alpha,
                        query_vector_space=eff_q_vs,
                        q_neg=None,
                        neg_weight=neg_weight,
                        neg_agg=neg_agg,
                        query_bits=None,
                        prune_mode="none",
                        siftmax_t_sigma=None,
                        global_bool_mask=global_bool_mask,
                        potas_config=eff_potas_cfg,
                        potas_calibrator=eff_potas_cal,
                        potas_target_partition=eff_potas_tgt,
                        potas_dedup_policy=eff_potas_dedup,
                        potas_candidate_k=eff_potas_cand_k,
                        potas_update_state=eff_potas_update,
                    )
                else:
                    d_idx, d_sc = self._search_vector_index(
                        self.dense_index,
                        q_arr,
                        k=probe_k,
                        rerank_top_r=self.dense_rerank_top_r,
                        agg=eff_agg,
                        hybrid_alpha=eff_alpha,
                        query_vector_space=eff_q_vs,
                        use_metal=self.dense_use_metal,
                        dense_rerank_k=self.dense_rerank_k,
                        dense_nprobe=self.dense_nprobe,
                        dispatch=self._dense_dispatch,
                        allow_mask=global_bool_mask,
                    )
                esc_mask, _ = compute_margin_escalation_mask(
                    d_sc, margin_threshold=self.margin_threshold, margin_gap_rank=self.margin_gap_rank
                )
                m_idx = np.full((q_n, eff_k), -1, dtype=np.int32)
                m_sc = np.full((q_n, eff_k), -1e30, dtype=np.float32)
                take_d = min(eff_k, probe_k)
                for qi in range(q_n):
                    if not bool(esc_mask[qi]):
                        m_idx[qi, :take_d] = d_idx[qi, :take_d]
                        m_sc[qi, :take_d] = d_sc[qi, :take_d]
                esc_rows = np.flatnonzero(esc_mask)
                if esc_rows.size > 0:
                    if use_part_for_ms:
                        assert part_qs is not None
                        probe_potas = list(potas_results)
                        em_i, em_s, esc_potas = self._search_dense_partitions(
                            [qp[esc_rows] for qp in part_qs],
                            k=eff_k,
                            rerank_top_r=self.dense_rerank_top_r,
                            agg=ms_agg,
                            hybrid_alpha=eff_alpha,
                            query_vector_space=eff_q_vs,
                            q_neg=None,
                            neg_weight=neg_weight,
                            neg_agg=neg_agg,
                            query_bits=query_bits,
                            prune_mode=prune_mode,
                            siftmax_t_sigma=siftmax_t_sigma,
                            global_bool_mask=global_bool_mask,
                            potas_config=eff_potas_cfg,
                            potas_calibrator=eff_potas_cal,
                            potas_target_partition=eff_potas_tgt,
                            potas_dedup_policy=eff_potas_dedup,
                            potas_candidate_k=eff_potas_cand_k,
                            potas_update_state=False,
                        )
                        if len(probe_potas) == q_n and len(esc_potas) == int(esc_rows.size):
                            for pos_e, qi_e in enumerate(esc_rows.tolist()):
                                probe_potas[qi_e] = esc_potas[pos_e]
                            potas_results = probe_potas
                    else:
                        em_i, em_s = self._search_vector_index(
                            ms_idx_obj,
                            q_arr[esc_rows],
                            k=eff_k,
                            rerank_top_r=self.dense_rerank_top_r,
                            agg=ms_agg,
                            hybrid_alpha=eff_alpha,
                            query_vector_space=eff_ms_q_vs,
                            use_metal=self.dense_use_metal,
                            dense_rerank_k=self.dense_rerank_k,
                            dense_nprobe=self.dense_nprobe,
                            dispatch=ms_dispatch,
                            query_bits=query_bits,
                            prune_mode=prune_mode,
                            siftmax_t_sigma=siftmax_t_sigma,
                            allow_mask=global_bool_mask,
                        )
                    m_idx[esc_rows] = em_i
                    m_sc[esc_rows] = em_s

            if collect_details:
                for qi in range(q_n):
                    for r_pos in range(eff_k):
                        di = int(m_idx[qi, r_pos])
                        if di < 0:
                            continue
                        sc_v = float(m_sc[qi, r_pos])
                        details[qi].append(
                            HybridSearchHit(
                                doc_idx=di,
                                doc_id=self.doc_ids[di],
                                score=sc_v,
                                rrf_score=0.0,
                                dense_score=sc_v,
                                dense_rank=r_pos + 1,
                            )
                        )
            return m_idx, m_sc, details, potas_results

        if eff_mode == "bm25":
            b_idx, b_sc = self._search_bm25_stage(
                q_list,
                k=eff_k,
                positive_only=False,
                agg=eff_agg,
                hybrid_alpha=eff_alpha,
                allowed_docs=allowed_docs,
            )
            if collect_details:
                for qi in range(q_n):
                    for r_pos in range(eff_k):
                        di = int(b_idx[qi, r_pos])
                        if di < 0:
                            continue
                        sc_v = float(b_sc[qi, r_pos])
                        details[qi].append(
                            HybridSearchHit(
                                doc_idx=di,
                                doc_id=self.doc_ids[di],
                                score=sc_v,
                                rrf_score=0.0,
                                bm25_score=sc_v,
                                bm25_rank=r_pos + 1,
                            )
                        )
            return b_idx, b_sc, details, potas_results

        assert q_arr is not None
        eff_rr_k = _validate_positive_int(
            self.rerank_top_k if rerank_top_k is None else rerank_top_k, "rerank_top_k"
        )
        uses_rerank = eff_mode in ("hybrid_rerank", "dense_rerank", "maxsim_rerank", "margin_maxsim_rerank")
        base_pool = max(eff_k, eff_rr_k if uses_rerank else eff_k)

        reranker = self._get_reranker() if uses_rerank else None
        dedup_labels = bool(getattr(reranker, "deduplicate_labels", False)) if reranker is not None else False
        w_prior = float(getattr(reranker, "prior_weight", self.rerank_prior_weight)) if reranker is not None else 0.0
        w_laya = 1.0 - w_prior

        if eff_mode in ("dense_rerank", "maxsim_rerank", "margin_maxsim_rerank"):
            assert reranker is not None
            need_margin = (eff_mode == "margin_maxsim_rerank") or (
                eff_mode in ("dense_rerank", "maxsim_rerank") and self.rerank_margin_threshold is not None
            )
            eff_d_k = min(
                self.num_docs,
                max(base_pool, self.margin_gap_rank + 1) if need_margin else base_pool,
            )
            if eff_mode == "dense_rerank":
                if self._dense_partitions is not None:
                    assert part_qs is not None
                    d_idx, d_sc, potas_results = self._search_dense_partitions(
                        part_qs,
                        k=eff_d_k,
                        rerank_top_r=max(self.dense_rerank_top_r, eff_d_k),
                        agg=eff_agg,
                        hybrid_alpha=eff_alpha,
                        query_vector_space=eff_q_vs,
                        q_neg=q_neg_arr,
                        neg_weight=neg_weight,
                        neg_agg=neg_agg,
                        query_bits=query_bits,
                        prune_mode=prune_mode,
                        siftmax_t_sigma=siftmax_t_sigma,
                        global_bool_mask=global_bool_mask,
                        potas_config=eff_potas_cfg,
                        potas_calibrator=eff_potas_cal,
                        potas_target_partition=eff_potas_tgt,
                        potas_dedup_policy=eff_potas_dedup,
                        potas_candidate_k=eff_potas_cand_k,
                        potas_update_state=eff_potas_update,
                    )
                else:
                    d_idx, d_sc = self._search_vector_index(
                        self.dense_index,
                        q_arr,
                        k=eff_d_k,
                        rerank_top_r=max(self.dense_rerank_top_r, eff_d_k),
                        agg=eff_agg,
                        hybrid_alpha=eff_alpha,
                        query_vector_space=eff_q_vs,
                        use_metal=self.dense_use_metal,
                        dense_rerank_k=self.dense_rerank_k,
                        dense_nprobe=self.dense_nprobe,
                        dispatch=self._dense_dispatch,
                        q_neg=q_neg_arr,
                        neg_weight=neg_weight,
                        neg_agg=neg_agg,
                        query_bits=query_bits,
                        prune_mode=prune_mode,
                        siftmax_t_sigma=siftmax_t_sigma,
                        allow_mask=global_bool_mask,
                    )
                if self.rerank_margin_threshold is None:
                    esc_mask = np.ones((q_n,), dtype=bool)
                else:
                    esc_mask, _ = compute_margin_escalation_mask(
                        d_sc,
                        margin_threshold=float(self.rerank_margin_threshold),
                        margin_gap_rank=self.margin_gap_rank,
                    )
                    for qi in range(q_n):
                        valid_cnt = int(
                            np.sum((d_idx[qi] >= 0) & np.isfinite(d_sc[qi]) & (d_sc[qi] > -1e20))
                        )
                        if valid_cnt <= 1:
                            esc_mask[qi] = True
            else:
                ms_idx_obj = self._effective_maxsim_index()
                ms_dispatch = self._effective_maxsim_dispatch()
                ms_agg: WindowAgg = agg if agg is not None else "maxsim"
                if self._dense_partitions is not None and self.maxsim_index is None:
                    assert part_qs is not None
                    d_idx, d_sc, potas_results = self._search_dense_partitions(
                        part_qs,
                        k=eff_d_k,
                        rerank_top_r=max(self.dense_rerank_top_r, eff_d_k),
                        agg=ms_agg,
                        hybrid_alpha=eff_alpha,
                        query_vector_space=eff_q_vs,
                        q_neg=q_neg_arr,
                        neg_weight=neg_weight,
                        neg_agg=neg_agg,
                        query_bits=query_bits,
                        prune_mode=prune_mode,
                        siftmax_t_sigma=siftmax_t_sigma,
                        global_bool_mask=global_bool_mask,
                        potas_config=eff_potas_cfg,
                        potas_calibrator=eff_potas_cal,
                        potas_target_partition=eff_potas_tgt,
                        potas_dedup_policy=eff_potas_dedup,
                        potas_candidate_k=eff_potas_cand_k,
                        potas_update_state=eff_potas_update,
                    )
                else:
                    d_idx, d_sc = self._search_vector_index(
                        ms_idx_obj,
                        q_arr,
                        k=eff_d_k,
                        rerank_top_r=max(self.dense_rerank_top_r, eff_d_k),
                        agg=ms_agg,
                        hybrid_alpha=eff_alpha,
                        query_vector_space=eff_ms_q_vs,
                        use_metal=self.dense_use_metal,
                        dense_rerank_k=self.dense_rerank_k,
                        dense_nprobe=self.dense_nprobe,
                        dispatch=ms_dispatch,
                        q_neg=q_neg_arr,
                        neg_weight=neg_weight,
                        neg_agg=neg_agg,
                        query_bits=query_bits,
                        prune_mode=prune_mode,
                        siftmax_t_sigma=siftmax_t_sigma,
                        allow_mask=global_bool_mask,
                    )
                if eff_mode == "maxsim_rerank" and self.rerank_margin_threshold is None:
                    esc_mask = np.ones((q_n,), dtype=bool)
                else:
                    rr_tau = (
                        0.065 if self.rerank_margin_threshold is None else float(self.rerank_margin_threshold)
                    )
                    esc_mask, _ = compute_margin_escalation_mask(
                        d_sc, margin_threshold=rr_tau, margin_gap_rank=self.margin_gap_rank
                    )
                    for qi in range(q_n):
                        valid_cnt = int(
                            np.sum((d_idx[qi] >= 0) & np.isfinite(d_sc[qi]) & (d_sc[qi] > -1e20))
                        )
                        if valid_cnt <= 1:
                            esc_mask[qi] = True

            batch_choice_jobs: list[tuple[int, list[tuple[int, float]], dict[int, tuple[int, float]], list[dict[str, Any]]]] = []
            use_batch_genrm = isinstance(reranker, GenRMRerankFusion) and q_n > 1
            for qi in range(q_n):
                pool_scores: list[tuple[int, float]] = []
                d_rank_map: dict[int, tuple[int, float]] = {}
                for r_pos, (di_raw, sc_raw) in enumerate(zip(d_idx[qi].tolist(), d_sc[qi].tolist(), strict=True), start=1):
                    if di_raw >= 0:
                        di_int = int(di_raw)
                        sc_f = float(sc_raw)
                        d_rank_map[di_int] = (r_pos, sc_f)
                        pool_scores.append((di_int, sc_f))
                if not pool_scores:
                    continue
                if not bool(esc_mask[qi]):
                    take = min(eff_k, len(pool_scores))
                    out_idx[qi, :take] = [di for di, _ in pool_scores[:take]]
                    out_sc[qi, :take] = np.asarray([sc for _, sc in pool_scores[:take]], dtype=np.float32)
                    if collect_details:
                        details[qi] = [
                            HybridSearchHit(
                                doc_idx=di,
                                doc_id=self.doc_ids[di],
                                score=float(sc),
                                rrf_score=0.0,
                                dense_score=float(sc),
                                dense_rank=pos + 1,
                                rerank_decision="margin_bypass",
                            )
                            for pos, (di, sc) in enumerate(pool_scores[:take])
                        ]
                    continue
                if use_batch_genrm:
                    rerank_pool = [int(di) for di, _ in pool_scores[:eff_rr_k]]
                    cands = self._build_laya_candidates(rerank_pool, deduplicate_labels=dedup_labels)
                    batch_choice_jobs.append((qi, pool_scores, d_rank_map, cands))
                    continue
                r_ids, r_scs, r_hits = self._rerank_candidates(
                    query_text=q_list[qi],
                    pool_scores=pool_scores,
                    eff_k=eff_k,
                    eff_rr_k=eff_rr_k,
                    reranker=reranker,
                    dedup_labels=dedup_labels,
                    w_laya=w_laya,
                    w_prior=w_prior,
                    d_rank_map=d_rank_map,
                    b_rank_map={},
                    collect_details=collect_details,
                )
                take = len(r_ids)
                out_idx[qi, :take] = r_ids
                out_sc[qi, :take] = np.asarray(r_scs, dtype=np.float32)
                if collect_details:
                    details[qi] = r_hits
            if batch_choice_jobs:
                batched_cards = reranker.rerank_batch(
                    queries=[q_list[qi] for qi, _, _, _ in batch_choice_jobs],
                    candidate_lists=[cands for _, _, _, cands in batch_choice_jobs],
                    limit=eff_rr_k,
                )
                for (qi, pool_scores, d_rank_map, _cands), reranked_cards in zip(
                    batch_choice_jobs, batched_cards, strict=True
                ):
                    r_ids, r_scs, r_hits = self._finalize_reranked_cards(
                        reranked_cards=reranked_cards,
                        pool_scores=pool_scores,
                        eff_k=eff_k,
                        eff_rr_k=eff_rr_k,
                        reranker=reranker,
                        w_laya=w_laya,
                        w_prior=w_prior,
                        d_rank_map=d_rank_map,
                        b_rank_map={},
                        collect_details=collect_details,
                    )
                    take = len(r_ids)
                    out_idx[qi, :take] = r_ids
                    out_sc[qi, :take] = np.asarray(r_scs, dtype=np.float32)
                    if collect_details:
                        details[qi] = r_hits
            return out_idx, out_sc, details, potas_results

        need_hybrid_margin = (
            reranker is not None
            and self.rerank_margin_threshold is not None
            and self.allow_hybrid_r1_agree_bypass
        )
        req_d_k = max(
            base_pool,
            _validate_positive_int(self.dense_top_k if dense_top_k is None else dense_top_k, "dense_top_k"),
        )
        if need_hybrid_margin:
            req_d_k = max(req_d_k, self.margin_gap_rank + 1)
        eff_d_k = min(self.num_docs, req_d_k)
        eff_b_k = min(
            self.num_docs,
            max(base_pool, _validate_positive_int(self.bm25_top_k if bm25_top_k is None else bm25_top_k, "bm25_top_k")),
        )

        if self._dense_partitions is not None:
            assert part_qs is not None
            d_idx, d_sc, potas_results = self._search_dense_partitions(
                part_qs,
                k=eff_d_k,
                rerank_top_r=max(self.dense_rerank_top_r, eff_d_k),
                agg=eff_agg,
                hybrid_alpha=eff_alpha,
                query_vector_space=eff_q_vs,
                q_neg=q_neg_arr,
                neg_weight=neg_weight,
                neg_agg=neg_agg,
                query_bits=query_bits,
                prune_mode=prune_mode,
                siftmax_t_sigma=siftmax_t_sigma,
                global_bool_mask=global_bool_mask,
                potas_config=eff_potas_cfg,
                potas_calibrator=eff_potas_cal,
                potas_target_partition=eff_potas_tgt,
                potas_dedup_policy=eff_potas_dedup,
                potas_candidate_k=eff_potas_cand_k,
                potas_update_state=eff_potas_update,
            )
        else:
            d_idx, d_sc = self._search_vector_index(
                self.dense_index,
                q_arr,
                k=eff_d_k,
                rerank_top_r=max(self.dense_rerank_top_r, eff_d_k),
                agg=eff_agg,
                hybrid_alpha=eff_alpha,
                query_vector_space=eff_q_vs,
                use_metal=self.dense_use_metal,
                dense_rerank_k=self.dense_rerank_k,
                dense_nprobe=self.dense_nprobe,
                dispatch=self._dense_dispatch,
                q_neg=q_neg_arr,
                neg_weight=neg_weight,
                neg_agg=neg_agg,
                query_bits=query_bits,
                prune_mode=prune_mode,
                siftmax_t_sigma=siftmax_t_sigma,
                allow_mask=global_bool_mask,
            )
        b_idx, b_sc = self._search_bm25_stage(
            q_list,
            k=eff_b_k,
            positive_only=True,
            agg=eff_agg,
            hybrid_alpha=eff_alpha,
            allowed_docs=allowed_docs,
        )

        # Pareto margin + Dense/BM25 rank-1 consensus rerank bypass (fs-83k9):
        # Strictly no-op when self.rerank_margin_threshold is None or opt-out is disabled.
        hybrid_esc_mask: np.ndarray | None = None
        if need_hybrid_margin:
            assert self.rerank_margin_threshold is not None
            hybrid_esc_mask, _ = compute_margin_escalation_mask(
                d_sc,
                margin_threshold=float(self.rerank_margin_threshold),
                margin_gap_rank=self.margin_gap_rank,
            )

        use_batch_hybrid_genrm = isinstance(reranker, GenRMRerankFusion) and q_n > 1
        hybrid_batch_jobs: list[
            tuple[
                int,
                list[tuple[int, float]],
                dict[int, tuple[int, float]],
                dict[int, tuple[int, float]],
                list[dict[str, Any]],
            ]
        ] = []

        for qi in range(q_n):
            d_row_ids = d_idx[qi]
            d_row_sc = d_sc[qi]
            b_row_ids = b_idx[qi]
            b_row_sc = b_sc[qi]

            if eff_fusion_mode == "rrf":
                fused = rrf_fuse(
                    [d_row_ids, b_row_ids],
                    rrf_k=self.rrf_k,
                    weights=[self.dense_weight, self.bm25_weight],
                    top_k=base_pool,
                )
            else:
                fused = tmm_cc_fuse(
                    [(d_row_ids, d_row_sc), (b_row_ids, b_row_sc)],
                    weights=[self.dense_weight, self.bm25_weight],
                    top_k=base_pool,
                    theoretical_mins=(None, 0.0),
                )
            if not fused:
                continue

            d_rank_map = {}
            for r_pos, (di_raw, sc_raw) in enumerate(zip(d_row_ids.tolist(), d_row_sc.tolist(), strict=True), start=1):
                if di_raw >= 0:
                    d_rank_map[int(di_raw)] = (r_pos, float(sc_raw))

            b_rank_map: dict[int, tuple[int, float]] = {}
            for r_pos, (di_raw, sc_raw) in enumerate(zip(b_row_ids.tolist(), b_row_sc.tolist(), strict=True), start=1):
                if di_raw >= 0:
                    b_rank_map[int(di_raw)] = (r_pos, float(sc_raw))

            if reranker is None:
                take = min(eff_k, len(fused))
                for pos, (di, fused_sc) in enumerate(fused[:take]):
                    di_int = int(di)
                    out_idx[qi, pos] = di_int
                    out_sc[qi, pos] = np.float32(fused_sc)
                    if collect_details:
                        d_info = d_rank_map.get(di_int)
                        b_info = b_rank_map.get(di_int)
                        if eff_fusion_mode == "rrf":
                            hit_rrf_sc = float(fused_sc)
                            hit_fusion_mode: str | None = None
                        else:
                            hit_rrf_sc = _compute_rrf_score_from_ranks(
                                di_int,
                                d_rank_map,
                                b_rank_map,
                                rrf_k=self.rrf_k,
                                dense_weight=self.dense_weight,
                                bm25_weight=self.bm25_weight,
                            )
                            hit_fusion_mode = eff_fusion_mode
                        details[qi].append(
                            HybridSearchHit(
                                doc_idx=di_int,
                                doc_id=self.doc_ids[di_int],
                                score=float(fused_sc),
                                rrf_score=hit_rrf_sc,
                                dense_score=d_info[1] if d_info is not None else None,
                                dense_rank=d_info[0] if d_info is not None else None,
                                bm25_score=b_info[1] if b_info is not None else None,
                                bm25_rank=b_info[0] if b_info is not None else None,
                                fusion_mode=hit_fusion_mode,
                            )
                        )
                continue

            if self.allow_hybrid_r1_agree_bypass and hybrid_esc_mask is not None and not bool(hybrid_esc_mask[qi]):
                valid_d_cnt = int(
                    np.sum((d_row_ids >= 0) & np.isfinite(d_row_sc) & (d_row_sc > -1e20))
                )
                d_top1 = int(d_row_ids[0]) if d_row_ids.size > 0 else -1
                b_top1 = int(b_row_ids[0]) if b_row_ids.size > 0 else -1
                fused_top1 = int(fused[0][0])
                if valid_d_cnt >= 2 and d_top1 >= 0 and b_top1 >= 0 and d_top1 == b_top1 == fused_top1:
                    take = min(eff_k, len(fused))
                    for pos, (di, fused_sc) in enumerate(fused[:take]):
                        di_int = int(di)
                        out_idx[qi, pos] = di_int
                        out_sc[qi, pos] = np.float32(fused_sc)
                        if collect_details:
                            d_info = d_rank_map.get(di_int)
                            b_info = b_rank_map.get(di_int)
                            if eff_fusion_mode == "rrf":
                                hit_rrf_sc = float(fused_sc)
                                hit_fusion_mode = None
                            else:
                                hit_rrf_sc = _compute_rrf_score_from_ranks(
                                    di_int,
                                    d_rank_map,
                                    b_rank_map,
                                    rrf_k=self.rrf_k,
                                    dense_weight=self.dense_weight,
                                    bm25_weight=self.bm25_weight,
                                )
                                hit_fusion_mode = eff_fusion_mode
                            details[qi].append(
                                HybridSearchHit(
                                    doc_idx=di_int,
                                    doc_id=self.doc_ids[di_int],
                                    score=float(fused_sc),
                                    rrf_score=hit_rrf_sc,
                                    dense_score=d_info[1] if d_info is not None else None,
                                    dense_rank=d_info[0] if d_info is not None else None,
                                    bm25_score=b_info[1] if b_info is not None else None,
                                    bm25_rank=b_info[0] if b_info is not None else None,
                                    rerank_decision="margin_bypass",
                                    fusion_mode=hit_fusion_mode,
                                )
                            )
                    continue

            if use_batch_hybrid_genrm:
                rerank_pool = [int(di) for di, _ in fused[:eff_rr_k]]
                cands = self._build_laya_candidates(rerank_pool, deduplicate_labels=dedup_labels)
                hybrid_batch_jobs.append((qi, fused, d_rank_map, b_rank_map, cands))
                continue

            r_ids, r_scs, r_hits = self._rerank_candidates(
                query_text=q_list[qi],
                pool_scores=fused,
                eff_k=eff_k,
                eff_rr_k=eff_rr_k,
                reranker=reranker,
                dedup_labels=dedup_labels,
                w_laya=w_laya,
                w_prior=w_prior,
                d_rank_map=d_rank_map,
                b_rank_map=b_rank_map,
                collect_details=collect_details,
            )
            take = len(r_ids)
            out_idx[qi, :take] = r_ids
            out_sc[qi, :take] = np.asarray(r_scs, dtype=np.float32)
            if collect_details:
                if eff_fusion_mode == "rrf":
                    details[qi] = r_hits
                else:
                    details[qi] = [
                        HybridSearchHit(
                            doc_idx=h.doc_idx,
                            doc_id=h.doc_id,
                            score=h.score,
                            rrf_score=_compute_rrf_score_from_ranks(
                                h.doc_idx,
                                d_rank_map,
                                b_rank_map,
                                rrf_k=self.rrf_k,
                                dense_weight=self.dense_weight,
                                bm25_weight=self.bm25_weight,
                            ),
                            dense_score=h.dense_score,
                            dense_rank=h.dense_rank,
                            bm25_score=h.bm25_score,
                            bm25_rank=h.bm25_rank,
                            laya_score=h.laya_score,
                            rerank_decision=h.rerank_decision,
                            fusion_mode=eff_fusion_mode,
                        )
                        for h in r_hits
                    ]

        if hybrid_batch_jobs and reranker is not None:
            batched_cards = reranker.rerank_batch(
                queries=[q_list[qi] for qi, _, _, _, _ in hybrid_batch_jobs],
                candidate_lists=[cands for _, _, _, _, cands in hybrid_batch_jobs],
                limit=eff_rr_k,
            )
            for (qi, fused, d_rank_map, b_rank_map, _cands), reranked_cards in zip(
                hybrid_batch_jobs, batched_cards, strict=True
            ):
                r_ids, r_scs, r_hits = self._finalize_reranked_cards(
                    reranked_cards=reranked_cards,
                    pool_scores=fused,
                    eff_k=eff_k,
                    eff_rr_k=eff_rr_k,
                    reranker=reranker,
                    w_laya=w_laya,
                    w_prior=w_prior,
                    d_rank_map=d_rank_map,
                    b_rank_map=b_rank_map,
                    collect_details=collect_details,
                )
                take = len(r_ids)
                out_idx[qi, :take] = r_ids
                out_sc[qi, :take] = np.asarray(r_scs, dtype=np.float32)
                if collect_details:
                    if eff_fusion_mode == "rrf":
                        details[qi] = r_hits
                    else:
                        details[qi] = [
                            HybridSearchHit(
                                doc_idx=h.doc_idx,
                                doc_id=h.doc_id,
                                score=h.score,
                                rrf_score=_compute_rrf_score_from_ranks(
                                    h.doc_idx,
                                    d_rank_map,
                                    b_rank_map,
                                    rrf_k=self.rrf_k,
                                    dense_weight=self.dense_weight,
                                    bm25_weight=self.bm25_weight,
                                ),
                                dense_score=h.dense_score,
                                dense_rank=h.dense_rank,
                                bm25_score=h.bm25_score,
                                bm25_rank=h.bm25_rank,
                                laya_score=h.laya_score,
                                rerank_decision=h.rerank_decision,
                                fusion_mode=eff_fusion_mode,
                            )
                            for h in r_hits
                        ]

        return out_idx, out_sc, details, potas_results

    def search(
        self,
        queries: str | Sequence[str],
        query_vecs: np.ndarray | Sequence[np.ndarray] | None = None,
        k: int = 10,
        *,
        mode: RetrievalMode = "auto",
        dense_top_k: int | None = None,
        bm25_top_k: int | None = None,
        rerank_top_k: int | None = None,
        agg: WindowAgg | None = None,
        hybrid_alpha: float | None = None,
        fusion_mode: FusionMode | None = None,
        query_vector_space: str | None = None,
        q_neg: np.ndarray | None = None,
        neg_weight: float = 1.0,
        neg_agg: str = "sum",
        query_bits: int | None = None,
        prune_mode: str = "none",
        siftmax_t_sigma: float | None = None,
        partition_query_vecs: Sequence[np.ndarray] | None = None,
        potas_config: PoTASConfig | None = None,
        potas_calibrator: (
            PoTASCalibrator
            | Sequence[PoTASCalibrator | None]
            | Mapping[int, PoTASCalibrator | None]
            | None
        ) = None,
        potas_target_partition: int | None = None,
        potas_dedup_policy: DedupPolicy | None = None,
        potas_candidate_k: int | None = None,
        potas_update_state: bool | None = None,
        allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
        allow_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search and return ``(top_indices, top_scores)`` of shape ``[Q, k]`` (``[k]`` for single string)."""
        try:
            eff_k = _validate_positive_int(k, "k")
            eff_mode = self._resolve_mode(mode)
            eff_fusion_mode = self._resolve_fusion_mode(fusion_mode)
            was_single = isinstance(queries, str)
            q_list = [queries] if was_single else list(queries)
        except BaseException:
            if self._dense_partitions is not None:
                self._set_last_potas_results([])
            raise
        out_idx, out_sc, _ = self._run_batch(
            q_list,
            query_vecs,
            eff_k,
            eff_mode,
            dense_top_k=dense_top_k,
            bm25_top_k=bm25_top_k,
            rerank_top_k=rerank_top_k,
            agg=agg,
            hybrid_alpha=hybrid_alpha,
            collect_details=False,
            fusion_mode=eff_fusion_mode,
            query_vector_space=query_vector_space,
            q_neg=q_neg,
            neg_weight=neg_weight,
            neg_agg=neg_agg,
            query_bits=query_bits,
            prune_mode=prune_mode,
            siftmax_t_sigma=siftmax_t_sigma,
            partition_query_vecs=partition_query_vecs,
            potas_config=potas_config,
            potas_calibrator=potas_calibrator,
            potas_target_partition=potas_target_partition,
            potas_dedup_policy=potas_dedup_policy,
            potas_candidate_k=potas_candidate_k,
            potas_update_state=potas_update_state,
            allow_ids=allow_ids,
            allow_mask=allow_mask,
        )
        return (out_idx[0], out_sc[0]) if was_single else (out_idx, out_sc)

    def search_detailed(
        self,
        queries: str | Sequence[str],
        query_vecs: np.ndarray | Sequence[np.ndarray] | None = None,
        k: int = 10,
        *,
        mode: RetrievalMode = "auto",
        dense_top_k: int | None = None,
        bm25_top_k: int | None = None,
        rerank_top_k: int | None = None,
        agg: WindowAgg | None = None,
        hybrid_alpha: float | None = None,
        fusion_mode: FusionMode | None = None,
        query_vector_space: str | None = None,
        q_neg: np.ndarray | None = None,
        neg_weight: float = 1.0,
        neg_agg: str = "sum",
        query_bits: int | None = None,
        prune_mode: str = "none",
        siftmax_t_sigma: float | None = None,
        partition_query_vecs: Sequence[np.ndarray] | None = None,
        potas_config: PoTASConfig | None = None,
        potas_calibrator: (
            PoTASCalibrator
            | Sequence[PoTASCalibrator | None]
            | Mapping[int, PoTASCalibrator | None]
            | None
        ) = None,
        potas_target_partition: int | None = None,
        potas_dedup_policy: DedupPolicy | None = None,
        potas_candidate_k: int | None = None,
        potas_update_state: bool | None = None,
        allow_ids: Sequence[int] | set[int] | frozenset[int] | np.ndarray | None = None,
        allow_mask: np.ndarray | None = None,
    ) -> list[HybridSearchHit] | list[list[HybridSearchHit]]:
        """Search and return rich :class:`HybridSearchHit` provenance records."""
        try:
            eff_k = _validate_positive_int(k, "k")
            eff_mode = self._resolve_mode(mode)
            eff_fusion_mode = self._resolve_fusion_mode(fusion_mode)
            was_single = isinstance(queries, str)
            q_list = [queries] if was_single else list(queries)
        except BaseException:
            if self._dense_partitions is not None:
                self._set_last_potas_results([])
            raise
        _, _, details = self._run_batch(
            q_list,
            query_vecs,
            eff_k,
            eff_mode,
            dense_top_k=dense_top_k,
            bm25_top_k=bm25_top_k,
            rerank_top_k=rerank_top_k,
            agg=agg,
            hybrid_alpha=hybrid_alpha,
            collect_details=True,
            fusion_mode=eff_fusion_mode,
            query_vector_space=query_vector_space,
            q_neg=q_neg,
            neg_weight=neg_weight,
            neg_agg=neg_agg,
            query_bits=query_bits,
            prune_mode=prune_mode,
            siftmax_t_sigma=siftmax_t_sigma,
            partition_query_vecs=partition_query_vecs,
            potas_config=potas_config,
            potas_calibrator=potas_calibrator,
            potas_target_partition=potas_target_partition,
            potas_dedup_policy=potas_dedup_policy,
            potas_candidate_k=potas_candidate_k,
            potas_update_state=potas_update_state,
            allow_ids=allow_ids,
            allow_mask=allow_mask,
        )
        return details[0] if was_single else details

    def close(self) -> None:
        """Close any lazily instantiated reranker owned by this pipeline."""
        reranker = self._reranker
        owns = self._owns_reranker
        self._reranker = None
        self._owns_reranker = False
        if owns and reranker is not None:
            close_fn = getattr(reranker, "close", None)
            if callable(close_fn):
                close_fn()

    def __enter__(self) -> HybridRetrievalPipeline:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


__all__ = [
    "BM25Index",
    "DEFAULT_GENRM_CHOICE_MAX_CAND_CHARS",
    "DEFAULT_GENRM_CHOICE_RERANK_SYSTEM",
    "DEFAULT_GENRM_RERANK_SYSTEM",
    "ENGLISH_STOPWORDS",
    "FusionMode",
    "GenRMMode",
    "GenRMRerankFusion",
    "HybridRetrievalPipeline",
    "HybridSearchHit",
    "RetrievalMode",
    "VALID_FUSION_MODES",
    "VALID_GENRM_MODES",
    "VALID_RETRIEVAL_MODES",
    "build_contextual_subchunk_index",
    "compute_margin_escalation_mask",
    "rrf_fuse",
    "rrf_fuse_batch",
    "split_subchunk_spans",
    "tmm_cc_fuse",
    "tmm_cc_fuse_batch",
    "tokenize_lexical",
]

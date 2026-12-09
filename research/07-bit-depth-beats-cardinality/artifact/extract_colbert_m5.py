#!/usr/bin/env python3
"""Standalone PyTorch + Transformers Multi-Vector Token Extractor for ColBERTv2 & GTE-ModernColBERT-v1.

Designed to run offline on Apple Silicon MPS (HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1)
inside `fast_shared.bench.locked_swap_window` with one encoder per fresh subprocess.

Modes:
  --mode sanity : Wave 2A-0 Sanity Gate on NanoSciFact (5-doc fp32/fp16 & sdpa/eager parity check
                  + exact MaxSim nDCG@10 band assertion >= 0.60 for both models).
  --mode full   : Wave 2A full extraction for ONE encoder (--encoder colbertv2 | moderncolbert)
                  across all 13 NanoBEIR-en subsets + LegalBench-RAG 4K + LongEmbed 2WikiMQA.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import string
import sys
import time
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoModel, AutoTokenizer

from fast_shared.bench import get_unified_memory_footprint, locked_swap_window
from fast_shared.outcome_eval.hub_loader import (
    load_legalbench_rag,
    load_longembed_subset,
    load_nanobeir_subset,
)
from fast_shared.outcome_eval.retrieval import chunk_document_char_spans, dcg_at_k

NANOBEIR_13: tuple[str, ...] = (
    "NanoArguAna",
    "NanoClimateFEVER",
    "NanoDBPedia",
    "NanoFEVER",
    "NanoFiQA2018",
    "NanoHotpotQA",
    "NanoMSMARCO",
    "NanoNFCorpus",
    "NanoNQ",
    "NanoQuoraRetrieval",
    "NanoSCIDOCS",
    "NanoSciFact",
    "NanoTouche2020",
)


def _sha256_rank(key: str, item_id: str) -> str:
    return hashlib.sha256(f"{key}:{item_id}".encode("utf-8")).hexdigest()


def _get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _mps_sync_clear() -> None:
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()


# ---------------------------------------------------------------------------
# Exact Multi-Token MaxSim & BEIR nDCG@10 (for Wave 2A-0 Sanity Gate)
# ---------------------------------------------------------------------------


def exact_multitok_maxsim_scores(
    q_vecs: np.ndarray,
    q_offsets: np.ndarray,
    d_vecs: np.ndarray,
    d_offsets: np.ndarray,
) -> np.ndarray:
    """Exact FP32 multi-token MaxSim [N_q, N_docs] from ragged (q_vecs, q_offsets) & (d_vecs, d_offsets)."""
    Q = np.asarray(q_vecs, dtype=np.float32)
    D = np.asarray(d_vecs, dtype=np.float32)
    qo = np.asarray(q_offsets, dtype=np.int64)
    do = np.asarray(d_offsets, dtype=np.int64)
    n_q = len(qo) - 1
    n_docs = len(do) - 1
    d_starts = do[:-1]
    out = np.empty((n_q, n_docs), dtype=np.float32)
    for qi in range(n_q):
        q0, q1 = int(qo[qi]), int(qo[qi + 1])
        sims = Q[q0:q1] @ D.T  # [n_qtok, N_dtok]
        tok_max = np.maximum.reduceat(sims, d_starts, axis=1)  # [n_qtok, N_docs]
        out[qi] = np.sum(tok_max, axis=0, dtype=np.float32)
    return out


def compute_beir_ndcg10(
    scores: np.ndarray,
    qids: list[str],
    dids: list[str],
    qrels: dict[str, dict[str, float]],
) -> tuple[float, float]:
    ndcgs: list[float] = []
    recs: list[float] = []
    eff_k = min(10, scores.shape[1])
    for qi, qid in enumerate(qids):
        rel_map = {d: float(v) for d, v in qrels.get(qid, {}).items() if float(v) > 0.0}
        if not rel_map:
            continue
        order = np.argsort(-scores[qi], kind="mergesort")[:eff_k]
        rels = [rel_map.get(dids[int(di)], 0.0) for di in order]
        idcg = dcg_at_k(sorted(rel_map.values(), reverse=True), 10)
        ndcgs.append((dcg_at_k(rels, 10) / idcg) if idcg > 0.0 else 0.0)
        recs.append(float(sum(1 for r in rels if r > 0.0)) / float(len(rel_map)))
    return float(np.mean(ndcgs)), float(np.mean(recs))


# ---------------------------------------------------------------------------
# Model Wrappers: ColBERTv2 (BERT) & GTE-ModernColBERT-v1 (ModernBERT)
# ---------------------------------------------------------------------------


class ColBERTv2Wrapper:
    repo_id = "colbert-ir/colbertv2.0"

    def __init__(self, device: torch.device, dtype: torch.dtype = torch.float16) -> None:
        self.device = device
        self.dtype = dtype
        snap = Path(snapshot_download(self.repo_id, local_files_only=True))
        self.tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
        self.model = AutoModel.from_pretrained(snap, local_files_only=True, dtype=dtype)
        self.model.eval().to(device)
        with safe_open(snap / "model.safetensors", framework="pt") as sf:
            w = sf.get_tensor("linear.weight")
        assert tuple(w.shape) == (128, 768), f"Unexpected linear.weight shape: {w.shape}"
        self.linear_w = w.to(device=device, dtype=dtype)

        # Skiplist: PAD=0 + all 32 ASCII punctuation token IDs
        skip: set[int] = {0}
        for ch in string.punctuation:
            ids = self.tok.encode(ch, add_special_tokens=False)
            if len(ids) == 1:
                skip.add(int(ids[0]))
        self.skiplist = skip

    @torch.inference_mode()
    def encode_queries(self, texts: list[str], *, query_maxlen: int = 32, batch_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
        cls_id = 101
        q_marker = 1  # [unused0]
        sep_id = 102
        mask_id = 103
        all_vecs: list[np.ndarray] = []
        offsets = [0]

        for st in range(0, len(texts), batch_size):
            batch = texts[st : st + batch_size]
            ids_list: list[list[int]] = []
            mask_list: list[list[int]] = []
            for txt in batch:
                body = self.tok.encode(txt, add_special_tokens=False, truncation=True, max_length=query_maxlen - 3)
                seq = [cls_id, q_marker] + body + [sep_id]
                real_len = len(seq)
                pad_n = query_maxlen - real_len
                ids_list.append(seq + [mask_id] * pad_n)
                # Exact artifact.metadata spec: attend_to_mask_tokens = false -> attention_mask = 0 on [MASK] slots
                mask_list.append([1] * real_len + [0] * pad_n)

            input_ids = torch.tensor(ids_list, dtype=torch.long, device=self.device)
            attn_mask = torch.tensor(mask_list, dtype=torch.long, device=self.device)
            out = self.model(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
            proj = F.linear(out.to(self.dtype), self.linear_w).float()
            proj = F.normalize(proj, p=2, dim=-1)
            arr = proj.cpu().numpy().astype(np.float16)  # [B, 32, 128]
            for bi in range(arr.shape[0]):
                all_vecs.append(arr[bi])
                offsets.append(offsets[-1] + query_maxlen)

        return np.vstack(all_vecs), np.asarray(offsets, dtype=np.int32)

    @torch.inference_mode()
    def encode_documents(
        self, texts: list[str], *, doc_maxlen: int = 300, batch_size: int = 64
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        cls_id = 101
        d_marker = 2  # [unused1]
        sep_id = 102
        pad_id = 0

        # Pre-tokenize and length-sort for minimal padding waste on MPS!
        encoded_bodies: list[list[int]] = []
        n_truncated = 0
        max_body = doc_maxlen - 3
        for txt in texts:
            full_ids = self.tok.encode(txt, add_special_tokens=False, truncation=False)
            if len(full_ids) > max_body:
                n_truncated += 1
                full_ids = full_ids[:max_body]
            encoded_bodies.append([cls_id, d_marker] + full_ids + [sep_id])

        order = sorted(range(len(texts)), key=lambda i: len(encoded_bodies[i]))
        per_doc_vecs: list[np.ndarray | None] = [None] * len(texts)

        for st in range(0, len(order), batch_size):
            idxs = order[st : st + batch_size]
            max_len = max(len(encoded_bodies[i]) for i in idxs)
            ids_list = []
            mask_list = []
            for i in idxs:
                seq = encoded_bodies[i]
                pad_n = max_len - len(seq)
                ids_list.append(seq + [pad_id] * pad_n)
                mask_list.append([1] * len(seq) + [0] * pad_n)

            input_ids = torch.tensor(ids_list, dtype=torch.long, device=self.device)
            attn_mask = torch.tensor(mask_list, dtype=torch.long, device=self.device)
            out = self.model(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
            proj = F.linear(out.to(self.dtype), self.linear_w).float()
            proj = F.normalize(proj, p=2, dim=-1)
            arr = proj.cpu().numpy().astype(np.float16)

            for bi, orig_i in enumerate(idxs):
                seq = encoded_bodies[orig_i]
                keep = [pos for pos, tid in enumerate(seq) if tid not in self.skiplist]
                if not keep:
                    keep = [0]
                per_doc_vecs[orig_i] = np.ascontiguousarray(arr[bi, keep], dtype=np.float16)

        offsets = [0]
        chunks: list[np.ndarray] = []
        for v in per_doc_vecs:
            assert v is not None
            chunks.append(v)
            offsets.append(offsets[-1] + int(v.shape[0]))
        flat = np.vstack(chunks)
        stats = {
            "doc_maxlen": int(doc_maxlen),
            "n_docs": len(texts),
            "n_docs_truncated": int(n_truncated),
            "truncation_rate": round(n_truncated / max(1, len(texts)), 6),
            "total_kept_tokens": int(flat.shape[0]),
            "mean_kept_tokens": round(float(flat.shape[0]) / max(1, len(texts)), 3),
        }
        return flat, np.asarray(offsets, dtype=np.int32), stats


class ModernColBERTWrapper:
    repo_id = "lightonai/GTE-ModernColBERT-v1"

    def __init__(
        self,
        device: torch.device,
        dtype: torch.dtype = torch.float16,
        attn_implementation: str = "sdpa",
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.attn_implementation = attn_implementation
        snap = Path(snapshot_download(self.repo_id, local_files_only=True))
        self.tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
        self.model = AutoModel.from_pretrained(
            snap,
            local_files_only=True,
            dtype=dtype,
            attn_implementation=attn_implementation,
        )
        self.model.eval().to(device)
        with safe_open(snap / "1_Dense" / "model.safetensors", framework="pt") as sf:
            w = sf.get_tensor("linear.weight")
        assert tuple(w.shape) == (128, 768), f"Unexpected 1_Dense linear.weight shape: {w.shape}"
        self.linear_w = w.to(device=device, dtype=dtype)

        # Verified special token IDs from config_sentence_transformers.json + added_vocab
        self.cls_id = int(self.tok.cls_token_id)  # 50281
        self.sep_id = int(self.tok.sep_token_id)  # 50282
        self.pad_id = int(self.tok.pad_token_id)  # 50284 ([MASK] used as pad)
        self.q_prefix_id = int(self.tok.convert_tokens_to_ids("[Q] "))  # 50368
        self.d_prefix_id = int(self.tok.convert_tokens_to_ids("[D] "))  # 50369
        assert self.q_prefix_id == 50368 and self.d_prefix_id == 50369

        # Skiplist: pad/mask IDs (50283, 50284) + single-token ASCII punctuation IDs
        skip: set[int] = {50283, 50284, self.pad_id}
        for ch in string.punctuation:
            ids = self.tok.encode(ch, add_special_tokens=False)
            if len(ids) == 1:
                skip.add(int(ids[0]))
        self.skiplist = skip

    @torch.inference_mode()
    def encode_queries(self, texts: list[str], *, query_maxlen: int = 48, batch_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
        """do_query_expansion=False: prepend '[Q] ', truncate to 48, keep only real attention_mask==1 tokens."""
        prefixed = ["[Q] " + t for t in texts]
        all_vecs: list[np.ndarray] = []
        offsets = [0]

        for st in range(0, len(prefixed), batch_size):
            batch = prefixed[st : st + batch_size]
            enc = self.tok(
                batch,
                padding=True,
                truncation=True,
                max_length=query_maxlen,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(self.device)
            attn_mask = enc["attention_mask"].to(self.device)
            out = self.model(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
            proj = F.linear(out.to(self.dtype), self.linear_w).float()
            proj = F.normalize(proj, p=2, dim=-1)
            arr = proj.cpu().numpy().astype(np.float16)
            masks_np = enc["attention_mask"].numpy()
            for bi in range(arr.shape[0]):
                keep = np.flatnonzero(masks_np[bi] == 1)
                if keep.size == 0:
                    keep = np.array([0], dtype=np.int64)
                v = np.ascontiguousarray(arr[bi, keep], dtype=np.float16)
                all_vecs.append(v)
                offsets.append(offsets[-1] + int(v.shape[0]))

        return np.vstack(all_vecs), np.asarray(offsets, dtype=np.int32)

    @torch.inference_mode()
    def encode_documents(
        self, texts: list[str], *, doc_maxlen: int = 300, batch_size: int = 32
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        prefixed = ["[D] " + t for t in texts]
        encoded_seqs: list[list[int]] = []
        n_truncated = 0
        for pt in prefixed:
            full_ids = self.tok.encode(pt, add_special_tokens=True, truncation=False)
            if len(full_ids) > doc_maxlen:
                n_truncated += 1
                full_ids = full_ids[: doc_maxlen - 1] + [self.sep_id]
            encoded_seqs.append(full_ids)

        order = sorted(range(len(texts)), key=lambda i: len(encoded_seqs[i]))
        per_doc_vecs: list[np.ndarray | None] = [None] * len(texts)

        for st in range(0, len(order), batch_size):
            idxs = order[st : st + batch_size]
            max_len = max(len(encoded_seqs[i]) for i in idxs)
            ids_list = []
            mask_list = []
            for i in idxs:
                seq = encoded_seqs[i]
                pad_n = max_len - len(seq)
                ids_list.append(seq + [self.pad_id] * pad_n)
                mask_list.append([1] * len(seq) + [0] * pad_n)

            input_ids = torch.tensor(ids_list, dtype=torch.long, device=self.device)
            attn_mask = torch.tensor(mask_list, dtype=torch.long, device=self.device)
            out = self.model(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
            proj = F.linear(out.to(self.dtype), self.linear_w).float()
            proj = F.normalize(proj, p=2, dim=-1)
            arr = proj.cpu().numpy().astype(np.float16)

            for bi, orig_i in enumerate(idxs):
                seq = encoded_seqs[orig_i]
                keep = [pos for pos, tid in enumerate(seq) if tid not in self.skiplist]
                if not keep:
                    keep = [0]
                per_doc_vecs[orig_i] = np.ascontiguousarray(arr[bi, keep], dtype=np.float16)

        offsets = [0]
        chunks: list[np.ndarray] = []
        for v in per_doc_vecs:
            assert v is not None
            chunks.append(v)
            offsets.append(offsets[-1] + int(v.shape[0]))
        flat = np.vstack(chunks)
        stats = {
            "doc_maxlen": int(doc_maxlen),
            "n_docs": len(texts),
            "n_docs_truncated": int(n_truncated),
            "truncation_rate": round(n_truncated / max(1, len(texts)), 6),
            "total_kept_tokens": int(flat.shape[0]),
            "mean_kept_tokens": round(float(flat.shape[0]) / max(1, len(texts)), 3),
        }
        return flat, np.asarray(offsets, dtype=np.int32), stats


# ---------------------------------------------------------------------------
# Dataset Preparation (100% Offline, Exact Alignment with E2 & Lockfile)
# ---------------------------------------------------------------------------


def load_all_wave2a_texts() -> dict[str, dict[str, Any]]:
    datasets: dict[str, dict[str, Any]] = {}
    for subset in NANOBEIR_13:
        nb = load_nanobeir_subset(subset, local_files_only=True)
        qids = sorted(q for q, rels in nb["qrels"].items() if any(float(v) > 0 for v in rels.values()))
        dids = sorted(nb["corpus"].keys())
        datasets[subset] = {
            "eval_type": "beir",
            "qids": qids,
            "q_texts": [nb["queries"][q] for q in qids],
            "dids": dids,
            "d_texts": [nb["corpus"][d] for d in dids],
            "qrels": {q: nb["qrels"][q] for q in qids},
        }

    # LegalBench-RAG tier1 4K chunks (exact match to E2: 210 chunks, 175 queries)
    lb = load_legalbench_rag(tier="tier1", local_files_only=True)
    lb_doc_ids = sorted(lb["corpus_texts"].keys())
    lb_chunks = [
        ch
        for did in lb_doc_ids
        for ch in chunk_document_char_spans(did, lb["corpus_texts"][did], chunk_chars=4096, overlap_chars=0)
    ]
    datasets["legalbench_rag_4k"] = {
        "eval_type": "legalbench",
        "q_texts": [q["query"] for q in lb["queries"]],
        "d_texts": [ch.text for ch in lb_chunks],
        "n_docs": len(lb_chunks),
        "n_queries": len(lb["queries"]),
    }

    # LongEmbed 2WikiMQA (exact deterministic 150 docs + 150 queries matching E2)
    le2w = load_longembed_subset("2wikimqa", local_files_only=True)
    qids_all = sorted(
        [q for q, rels in le2w["qrels"].items() if any(float(v) > 0 for v in rels.values())],
        key=lambda q: _sha256_rank("fs_abhs_2wikimqa_150", q),
    )
    sel_qids = sorted(qids_all[:150])
    sel_dids_set: set[str] = set()
    for q in sel_qids:
        for d, sc in le2w["qrels"][q].items():
            if float(sc) > 0 and d in le2w["corpus"]:
                sel_dids_set.add(d)
    if len(sel_dids_set) < 150:
        rem = sorted(
            [d for d in le2w["corpus"] if d not in sel_dids_set],
            key=lambda d: _sha256_rank("fs_abhs_2wikimqa_extra", d),
        )
        for d in rem[: 150 - len(sel_dids_set)]:
            sel_dids_set.add(d)
    sel_dids = sorted(sel_dids_set)
    datasets["longembed_2wikimqa"] = {
        "eval_type": "beir",
        "qids": sel_qids,
        "q_texts": [le2w["queries"][q] for q in sel_qids],
        "dids": sel_dids,
        "d_texts": [le2w["corpus"][d] for d in sel_dids],
        "qrels": {q: le2w["qrels"][q] for q in sel_qids},
    }
    return datasets


# ---------------------------------------------------------------------------
# Mode 1: Wave 2A-0 Sanity Gate (NanoSciFact Parity + nDCG@10 Band Assertion)
# ---------------------------------------------------------------------------


def run_sanity_gate(args: argparse.Namespace) -> dict[str, Any]:
    nb = load_nanobeir_subset("NanoSciFact", local_files_only=True)
    qids = sorted(q for q, rels in nb["qrels"].items() if any(float(v) > 0 for v in rels.values()))
    dids = sorted(nb["corpus"].keys())
    q_texts = [nb["queries"][q] for q in qids]
    d_texts = [nb["corpus"][d] for d in dids]
    qrels = {q: nb["qrels"][q] for q in qids}
    device = _get_device()
    report: dict[str, Any] = {"mode": "wave2a0_sanity_gate", "device": str(device)}

    if args.encoder == "colbertv2":
        with locked_swap_window(args.lock_path, label="p7_w2a0_colbertv2", min_free_mem_gib=args.min_free_mem_gib) as sw:
            t0 = time.perf_counter()
            # 5-doc fp32 vs fp16 parity check
            w32 = ColBERTv2Wrapper(device, dtype=torch.float32)
            v32, o32, _ = w32.encode_documents(d_texts[:5], doc_maxlen=300, batch_size=5)
            del w32
            gc.collect()
            _mps_sync_clear()

            w16 = ColBERTv2Wrapper(device, dtype=torch.float16)
            v16, o16, _ = w16.encode_documents(d_texts[:5], doc_maxlen=300, batch_size=5)
            assert np.array_equal(o32, o16)
            cos_p = np.sum(v32.astype(np.float32) * v16.astype(np.float32), axis=-1)
            report["fp32_vs_fp16_5doc_min_cos"] = round(float(np.min(cos_p)), 6)
            report["fp32_vs_fp16_5doc_mean_cos"] = round(float(np.mean(cos_p)), 6)
            assert float(np.min(cos_p)) > 0.999, f"ColBERTv2 fp16 drift too high: {np.min(cos_p)}"

            # Full NanoSciFact at doc_maxlen=180 and 300
            qv, qo = w16.encode_queries(q_texts, query_maxlen=32, batch_size=64)
            for dml in (180, 300):
                t1 = time.perf_counter()
                dv, do, st = w16.encode_documents(d_texts, doc_maxlen=dml, batch_size=64)
                sc = exact_multitok_maxsim_scores(qv, qo, dv, do)
                ndcg, rec = compute_beir_ndcg10(sc, qids, dids, qrels)
                report[f"nanoscifact_doc{dml}"] = {
                    "ndcg@10": round(ndcg, 6),
                    "recall@10": round(rec, 6),
                    "encode_s": round(time.perf_counter() - t1, 2),
                    "doc_stats": st,
                }
                print(
                    f"[sanity colbertv2 doc_maxlen={dml}] nDCG@10={ndcg:.4f} R@10={rec:.4f} "
                    f"mean_tok={st['mean_kept_tokens']:.1f} trunc={st['n_docs_truncated']} ({time.perf_counter()-t1:.1f}s)",
                    flush=True,
                )
            mem = get_unified_memory_footprint()
            del w16
            gc.collect()
            _mps_sync_clear()
            report["elapsed_s"] = round(time.perf_counter() - t0, 2)
            report["peak_footprint_gb"] = round(float(mem["peak_footprint_gb"]), 4)
        sw_rec = sw.finalize()
        report["swap_window"] = sw_rec
        assert float(sw_rec["swap_delta_mib"]) <= 0.0, f"Swap grew: {sw_rec}"
        assert report["nanoscifact_doc300"]["ndcg@10"] >= 0.60, f"FAIL-CLOSED: ColBERTv2 nDCG@10 < 0.60!"
        return report

    # GTE-ModernColBERT-v1
    with locked_swap_window(args.lock_path, label="p7_w2a0_moderncolbert", min_free_mem_gib=args.min_free_mem_gib) as sw:
        t0 = time.perf_counter()
        # 5-doc parity check: fp32-eager vs fp32-sdpa vs fp16-sdpa
        m_f32_eager = ModernColBERTWrapper(device, dtype=torch.float32, attn_implementation="eager")
        v_e32, o_e32, _ = m_f32_eager.encode_documents(d_texts[:5], doc_maxlen=300, batch_size=5)
        del m_f32_eager
        gc.collect()
        _mps_sync_clear()

        m_f32_sdpa = ModernColBERTWrapper(device, dtype=torch.float32, attn_implementation="sdpa")
        v_s32, o_s32, _ = m_f32_sdpa.encode_documents(d_texts[:5], doc_maxlen=300, batch_size=5)
        del m_f32_sdpa
        gc.collect()
        _mps_sync_clear()

        m_f16_sdpa = ModernColBERTWrapper(device, dtype=torch.float16, attn_implementation="sdpa")
        v_s16, o_s16, _ = m_f16_sdpa.encode_documents(d_texts[:5], doc_maxlen=300, batch_size=5)

        assert np.array_equal(o_e32, o_s32) and np.array_equal(o_e32, o_s16)
        cos_es = np.sum(v_e32.astype(np.float32) * v_s32.astype(np.float32), axis=-1)
        cos_f16 = np.sum(v_s32.astype(np.float32) * v_s16.astype(np.float32), axis=-1)
        report["parity_5doc_eager32_vs_sdpa32_min_cos"] = round(float(np.min(cos_es)), 6)
        report["parity_5doc_sdpa32_vs_sdpa16_min_cos"] = round(float(np.min(cos_f16)), 6)
        report["parity_5doc_sdpa32_vs_sdpa16_mean_cos"] = round(float(np.mean(cos_f16)), 6)
        print(
            f"[sanity moderncolbert 5-doc parity] eager32-vs-sdpa32 min_cos={np.min(cos_es):.6f} | "
            f"sdpa32-vs-sdpa16 min_cos={np.min(cos_f16):.6f} mean_cos={np.mean(cos_f16):.6f}",
            flush=True,
        )

        # Choose fp16 if min_cos >= 0.995 else fall back to fp32 (protect against ModernBERT fp16 overflow on MPS!)
        if float(np.min(cos_f16)) >= 0.995 and bool(np.all(np.isfinite(v_s16))):
            chosen_dtype = "float16"
            enc_model = m_f16_sdpa
        else:
            chosen_dtype = "float32"
            del m_f16_sdpa
            gc.collect()
            _mps_sync_clear()
            enc_model = ModernColBERTWrapper(device, dtype=torch.float32, attn_implementation="sdpa")
        report["chosen_mps_dtype"] = chosen_dtype

        t1 = time.perf_counter()
        qv, qo = enc_model.encode_queries(q_texts, query_maxlen=48, batch_size=64)
        dv, do, st = enc_model.encode_documents(d_texts, doc_maxlen=300, batch_size=32)
        sc = exact_multitok_maxsim_scores(qv, qo, dv, do)
        ndcg, rec = compute_beir_ndcg10(sc, qids, dids, qrels)
        report["nanoscifact_doc300"] = {
            "ndcg@10": round(ndcg, 6),
            "recall@10": round(rec, 6),
            "q_mean_tokens": round(float(qv.shape[0]) / len(q_texts), 2),
            "encode_s": round(time.perf_counter() - t1, 2),
            "doc_stats": st,
        }
        print(
            f"[sanity moderncolbert dtype={chosen_dtype}] nDCG@10={ndcg:.4f} R@10={rec:.4f} "
            f"q_tok={qv.shape[0]/len(q_texts):.1f} d_tok={st['mean_kept_tokens']:.1f} ({time.perf_counter()-t1:.1f}s)",
            flush=True,
        )
        mem = get_unified_memory_footprint()
        del enc_model
        gc.collect()
        _mps_sync_clear()
        report["elapsed_s"] = round(time.perf_counter() - t0, 2)
        report["peak_footprint_gb"] = round(float(mem["peak_footprint_gb"]), 4)
    sw_rec = sw.finalize()
    report["swap_window"] = sw_rec
    assert float(sw_rec["swap_delta_mib"]) <= 0.0, f"Swap grew: {sw_rec}"
    assert report["nanoscifact_doc300"]["ndcg@10"] >= 0.60, f"FAIL-CLOSED: GTE-ModernColBERT nDCG@10 < 0.60!"
    return report


# ---------------------------------------------------------------------------
# Mode 2: Wave 2A Full Extraction (13 NanoBEIR-en + LB-4K + LongEmbed 2WikiMQA)
# ---------------------------------------------------------------------------


def run_full_extract(args: argparse.Namespace) -> dict[str, Any]:
    datasets = load_all_wave2a_texts()
    device = _get_device()
    dtype = torch.float16 if args.mps_dtype == "float16" else torch.float32
    arrays: dict[str, np.ndarray] = {}
    suite_stats: dict[str, Any] = {}

    with locked_swap_window(
        args.lock_path, label=f"p7_w2a_{args.encoder}", min_free_mem_gib=args.min_free_mem_gib
    ) as sw:
        t0 = time.perf_counter()
        if args.encoder == "colbertv2":
            model: Any = ColBERTv2Wrapper(device, dtype=dtype)
            q_maxlen = 32
            bsize_doc = 64
        else:
            model = ModernColBERTWrapper(device, dtype=dtype, attn_implementation="sdpa")
            q_maxlen = 48
            bsize_doc = 32

        for sname, ds in datasets.items():
            ts = time.perf_counter()
            if sname == "longembed_2wikimqa":
                doc_maxlen = 512 if args.encoder == "moderncolbert" else 300
            elif sname == "legalbench_rag_4k":
                doc_maxlen = 512 if args.encoder == "moderncolbert" else 300
            else:
                doc_maxlen = 300
            qv, qo = model.encode_queries(ds["q_texts"], query_maxlen=q_maxlen, batch_size=64)
            dv, do, d_st = model.encode_documents(ds["d_texts"], doc_maxlen=doc_maxlen, batch_size=bsize_doc)
            assert bool(np.all(np.isfinite(qv))) and bool(np.all(np.isfinite(dv)))
            arrays[f"{sname}__q_vecs"] = qv
            arrays[f"{sname}__q_offsets"] = qo
            arrays[f"{sname}__d_vecs"] = dv
            arrays[f"{sname}__d_offsets"] = do

            dt_s = round(time.perf_counter() - ts, 2)
            st_entry: dict[str, Any] = {
                "n_queries": len(ds["q_texts"]),
                "q_total_tokens": int(qv.shape[0]),
                "q_mean_tokens": round(float(qv.shape[0]) / max(1, len(ds["q_texts"])), 2),
                "doc_stats": d_st,
                "encode_s": dt_s,
            }
            if sname == "NanoSciFact":
                sc = exact_multitok_maxsim_scores(qv, qo, dv, do)
                ndcg, rec = compute_beir_ndcg10(sc, ds["qids"], ds["dids"], ds["qrels"])
                st_entry["sanity_ndcg10"] = round(ndcg, 6)
                st_entry["sanity_recall10"] = round(rec, 6)
            suite_stats[sname] = st_entry
            print(
                f"[{args.encoder}] {sname:20s} | q_tok={qv.shape[0]:5d} d_tok={dv.shape[0]:7d} "
                f"(mean={d_st['mean_kept_tokens']:5.1f}, trunc={d_st['n_docs_truncated']:4d}) | {dt_s:5.1f}s",
                flush=True,
            )
            _mps_sync_clear()

        mem = get_unified_memory_footprint()
        del model
        gc.collect()
        _mps_sync_clear()
        total_gpu_s = round(time.perf_counter() - t0, 2)

    sw_rec = sw.finalize()
    assert float(sw_rec["swap_delta_mib"]) <= 0.0, f"Swap grew during {args.encoder}: {sw_rec}"

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out_npz, **arrays)
    sha = hashlib.sha256(args.out_npz.read_bytes()).hexdigest()
    receipt = {
        "encoder": args.encoder,
        "repo_id": ColBERTv2Wrapper.repo_id if args.encoder == "colbertv2" else ModernColBERTWrapper.repo_id,
        "dim": 128,
        "mps_dtype": args.mps_dtype,
        "npz_filename": args.out_npz.name,
        "npz_size_mb": round(args.out_npz.stat().st_size / (1024 * 1024), 2),
        "npz_sha256": f"sha256:{sha}",
        "total_gpu_s": total_gpu_s,
        "peak_footprint_gb": round(float(mem["peak_footprint_gb"]), 4),
        "swap_window": {
            "label": sw_rec.get("label"),
            "wait_s": sw_rec.get("wait_s"),
            "hold_s": sw_rec.get("hold_s"),
            "swap_delta_mib": sw_rec.get("swap_delta_mib"),
            "free_mem_gib_start": sw_rec.get("free_mem_gib_start"),
            "finalized": sw_rec.get("finalized"),
        },
        "suites": suite_stats,
    }
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract ColBERTv2 / GTE-ModernColBERT-v1 embeddings on MPS.")
    ap.add_argument("--mode", choices=("sanity", "full"), required=True)
    ap.add_argument("--encoder", choices=("colbertv2", "moderncolbert"), required=True)
    ap.add_argument("--mps-dtype", choices=("float16", "float32"), default="float16")
    ap.add_argument("--out-npz", type=Path, default=Path("colbert_out.npz"))
    ap.add_argument("--receipt-json", type=Path, required=True)
    ap.add_argument("--lock-path", type=str, default="/tmp/m5_gpu_validation.lock")
    ap.add_argument("--min-free-mem-gib", type=float, default=8.0)
    args = ap.parse_args()

    rec = run_sanity_gate(args) if args.mode == "sanity" else run_full_extract(args)
    args.receipt_json.parent.mkdir(parents=True, exist_ok=True)
    args.receipt_json.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

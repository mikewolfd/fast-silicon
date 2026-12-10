#!/usr/bin/env python3
"""
Task 3: Clean Uncontended C++ NEON v3 Exact Cap + Compiled C++ Probabilistic RaBitQ/SiftMax Frontier.

Features:
  1. Compiles `artifact/maxsim_cap_neon_v3.cpp` cleanly into a temporary `.dylib`.
  2. Runs fail-closed unit & edge-case tests: empty-doc guards (all 12 sites), large top_k=100 / T=8
     dynamic std::vector (no fixed stack buffers), strict `is_one_cap` check, updated auto-gate
     (`<= 16.0 deg || <= 0.85 * med_budget`), and 100.00% bit-identical top-10 parity on real corpora.
  3. Sweeps compiled C++ NEON Probabilistic RaBitQ / SiftMax error-bounded pruner across
     t in {0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, inf} on Q_toks=1 (FastPplx LB2_2K, LB2_4K,
     NanoSciFact) AND multi-token Q_toks=32/ragged (ColBERTv2 & GTE-ModernColBERT-v1 NanoSciFact),
     reporting compiled latency & speedup at >=0.90, >=0.95, >=0.99, and 1.00 Recall@10.
  4. Executes fresh-process paired A -> B -> B -> A ABBA (3 blocks x 4 arms = 12 subprocesses/cell)
     under strict pre-flight uncontended host check (loadavg[0] < 2.5) and swap_delta_mib <= 0.0.

Emits artifact/receipts/wave2a_neon_v3_and_siftmax_abba.json with zero absolute paths.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

from fast_shared.bench import get_unified_memory_footprint, read_host_swap_used_mib
from fast_shared.cpu_kernels import get_cpu_retrieval_lib
from fast_shared.retrieval_index import dequantize_int8_symmetric, quantize_int8_symmetric
from fast_shared.vpack_compressed import fwht128x2

BASE = Path(__file__).resolve().parent
RECEIPTS = BASE / "receipts"
CPP_SRC = BASE / "maxsim_cap_neon_v3.cpp"


# ---------------------------------------------------------------------------
# 1. C++ Library Compiler & ctypes Bindings
# ---------------------------------------------------------------------------


def compile_v3_dylib(out_dylib: Path) -> Path:
    out_dylib.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "clang++",
        "-O3",
        "-std=c++17",
        "-mcpu=native",
        "-shared",
        "-fPIC",
        str(CPP_SRC),
        "-o",
        str(out_dylib),
    ]
    subprocess.run(cmd, check=True)
    return out_dylib


def load_v3_lib(dylib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(dylib_path))
    p = ctypes.c_void_p
    ci = ctypes.c_int
    cf = ctypes.c_float

    lib.e1v3_should_use_cap_pruning.argtypes = [ci, cf, cf, cf]
    lib.e1v3_should_use_cap_pruning.restype = ci

    lib.e1v3_baseline_int8_doc_topk.argtypes = [p, p, p, p, p, ci, ci, ci, ci, ci, p, p]
    lib.e1v3_baseline_int8_doc_topk.restype = None

    lib.e1v3_baseline_fp16_doc_topk.argtypes = [p, p, p, ci, ci, ci, ci, ci, p, p]
    lib.e1v3_baseline_fp16_doc_topk.restype = None

    lib.e1v3_baseline_fp16_multitok_doc_topk.argtypes = [p, p, p, p, ci, ci, ci, ci, ci, p, p]
    lib.e1v3_baseline_fp16_multitok_doc_topk.restype = None

    lib.e1v3_pruned_i8cap_int8_doc_topk.argtypes = [
        p, p, p, p, p, p, p, p, p, p, p, p, cf, ci, ci, ci, ci, ci, ci, p, p, p,
    ]
    lib.e1v3_pruned_i8cap_int8_doc_topk.restype = None

    lib.e1v3_pruned_i8cap_fp16_doc_topk.argtypes = [
        p, p, p, p, p, p, p, p, p, p, p, p, cf, ci, ci, ci, ci, ci, ci, p, p, p,
    ]
    lib.e1v3_pruned_i8cap_fp16_doc_topk.restype = None

    lib.e1v3_rabitq_siftmax_doc_topk.argtypes = [
        p, p, p, p, p, p, p, p, p,
        p, p, p, p, p, p, p, p, p, p,
        cf, ci, ci, ci, ci, ci, p, p, p,
    ]
    lib.e1v3_rabitq_siftmax_doc_topk.restype = None
    return lib


# ---------------------------------------------------------------------------
# 2. Geometry & Index Builders (Exact MESC Spherical Cap + RaBitQ 4-Bit Bitplanes)
# ---------------------------------------------------------------------------


def _l2_norm(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(arr, axis=-1, keepdims=True)
    return np.where(n > 1e-12, arr / np.maximum(n, 1e-12), 0.0)


def _fp16_ceil(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    f16 = arr.astype(np.float16)
    need_up = f16.astype(np.float64) < arr
    return np.where(need_up, np.nextafter(f16, np.float16(np.inf)), f16).astype(np.float16)


def compute_mesc_unit_center(X_in: np.ndarray, *, max_iters: int = 100, tol: float = 1e-9) -> tuple[np.ndarray, float]:
    X = np.asarray(X_in, dtype=np.float64)
    m = X.shape[0]
    if m == 1:
        c = X[0] / max(float(np.linalg.norm(X[0])), 1e-15)
        return c, float(np.dot(c, X[0]))
    w = np.full(m, 1.0 / m, dtype=np.float64)
    z = w @ X
    for _ in range(max_iters):
        g = X @ z
        j_fw = int(np.argmin(g))
        d_fw = X[j_fw] - z
        gap_fw = float(np.dot(z, z) - g[j_fw])
        active = w > 1e-15
        if np.any(active):
            g_act = np.where(active, g, -np.inf)
            j_aw = int(np.argmax(g_act))
            d_aw = z - X[j_aw]
            gap_aw = float(g[j_aw] - np.dot(z, z))
        else:
            j_aw, d_aw, gap_aw = -1, np.zeros_like(z), -1.0
        if gap_fw <= tol:
            break
        if gap_fw >= gap_aw or j_aw < 0:
            d, step_max, is_fw = d_fw, 1.0, True
        else:
            d, step_max, is_fw = d_aw, float(w[j_aw] / max(1.0 - w[j_aw], 1e-15)), False
        denom = float(np.dot(d, d))
        if denom <= 1e-24:
            break
        eta = min(step_max, max(0.0, -float(np.dot(z, d)) / denom))
        if eta <= 0.0:
            break
        if is_fw:
            w *= 1.0 - eta
            w[j_fw] += eta
        else:
            w *= 1.0 + eta
            w[j_aw] = max(0.0, w[j_aw] - eta)
            sw = float(w.sum())
            if sw > 0.0:
                w /= sw
        z = w @ X
    zn = float(np.linalg.norm(z))
    if zn <= 1e-12:
        mv = X.mean(axis=0)
        mn = float(np.linalg.norm(mv))
        c = mv / mn if mn > 1e-12 else X[0]
    else:
        c = z / zn
    c = c / max(float(np.linalg.norm(c)), 1e-15)
    return c, max(-1.0, min(1.0, float(np.min(X @ c))))


def _spherical_kmeans_doc(X: np.ndarray, k: int, iters: int = 12) -> np.ndarray:
    m = X.shape[0]
    if m <= k:
        return np.arange(m, dtype=np.int32)
    mv = X.mean(axis=0)
    mn = float(np.linalg.norm(mv))
    mu = mv / mn if mn > 1e-12 else X[0]
    chosen = [int(np.argmin(X @ mu))]
    min_sim = X @ X[chosen[0]]
    for _ in range(1, k):
        nxt = int(np.argmin(min_sim))
        chosen.append(nxt)
        min_sim = np.maximum(min_sim, X @ X[nxt])
    C = X[chosen].copy()
    labels = np.zeros(m, dtype=np.int32)
    for _ in range(iters):
        new_labels = np.argmax(X @ C.T, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            mask = labels == ci
            if np.any(mask):
                v = X[mask].mean(axis=0)
                vn = float(np.linalg.norm(v))
                if vn > 1e-12:
                    C[ci] = v / vn
    return labels


def group_offsets(chunk4k_offsets: np.ndarray, contract_offsets: np.ndarray, target_subvecs: int) -> np.ndarray:
    """Group consecutive 4K chunks within each contract to produce ~2K passages (exact match to E1 LB2_2K)."""
    c4 = np.asarray(chunk4k_offsets, dtype=np.int64)
    ct = np.asarray(contract_offsets, dtype=np.int64)
    out = [0]
    for ci in range(len(ct) - 1):
        a_sub, b_sub = int(ct[ci]), int(ct[ci + 1])
        pos = a_sub
        while pos < b_sub:
            nxt = min(b_sub, pos + target_subvecs)
            out.append(nxt)
            pos = nxt
    assert out[-1] == int(c4[-1])
    return np.asarray(out, dtype=np.int64)


def build_exact_cap_index(
    D_f32: np.ndarray,
    doc_offsets: np.ndarray,
    *,
    alpha_thresh_deg: float = 999.0,
    max_k: int = 1,
    min_sub_for_split: int = 4,
) -> dict[str, Any]:
    D_unit = _l2_norm(D_f32)
    offs = np.asarray(doc_offsets, dtype=np.int64)
    n_docs = len(offs) - 1
    dim = D_unit.shape[1]

    d_i8_raw, d_sc_f16_raw = quantize_int8_symmetric(D_unit.astype(np.float32))
    d_deq_i8_raw = dequantize_int8_symmetric(d_i8_raw, d_sc_f16_raw).astype(np.float64)
    d_deq_i8_norms = np.linalg.norm(d_deq_i8_raw, axis=1)
    d_deq_i8_unit = d_deq_i8_raw / np.maximum(d_deq_i8_norms[:, None], 1e-12)

    d_f16_raw = np.ascontiguousarray(D_unit.astype(np.float16))
    d_deq_f16_raw = d_f16_raw.astype(np.float64)
    d_deq_f16_norms = np.linalg.norm(d_deq_f16_raw, axis=1)
    d_deq_f16_unit = d_deq_f16_raw / np.maximum(d_deq_f16_norms[:, None], 1e-12)

    reordered_idx = np.empty(D_unit.shape[0], dtype=np.int64)
    cap_centers_f64 = []
    doc_cap_offs = [0]
    cap_sub_offs = [0]
    doc_alpha1_deg = []
    write_pos = 0

    for di in range(n_docs):
        a, b = int(offs[di]), int(offs[di + 1])
        X = D_unit[a:b]
        m = X.shape[0]
        if m == 0:
            doc_cap_offs.append(len(cap_centers_f64))
            continue
        c1, _ = compute_mesc_unit_center(X)
        r1 = float(np.max(np.linalg.norm(X - c1[None, :], axis=1)))
        a1_deg = math.degrees(2.0 * math.asin(min(1.0, r1 / 2.0)))
        doc_alpha1_deg.append(a1_deg)

        chosen_labels = np.zeros(m, dtype=np.int32)
        chosen_k = 1
        if a1_deg > alpha_thresh_deg and m >= min_sub_for_split and max_k >= 2:
            for kc in (2, 4):
                if kc > max_k or m < kc * 2:
                    break
                labels = _spherical_kmeans_doc(X, kc)
                max_a = 0.0
                for ci in range(kc):
                    sub = X[labels == ci]
                    if sub.shape[0] <= 1:
                        continue
                    c, _ = compute_mesc_unit_center(sub, max_iters=80)
                    r = float(np.max(np.linalg.norm(sub - c[None, :], axis=1)))
                    max_a = max(max_a, math.degrees(2.0 * math.asin(min(1.0, r / 2.0))))
                chosen_labels, chosen_k = labels, kc
                if max_a <= alpha_thresh_deg:
                    break

        for ci in range(chosen_k):
            loc_idx = np.where(chosen_labels == ci)[0]
            if loc_idx.size == 0:
                continue
            sub = X[loc_idx]
            c = sub[0] if sub.shape[0] == 1 else compute_mesc_unit_center(sub)[0]
            cap_centers_f64.append(c)
            for li in loc_idx:
                reordered_idx[write_pos] = a + int(li)
                write_pos += 1
            cap_sub_offs.append(write_pos)
        doc_cap_offs.append(len(cap_centers_f64))

    assert write_pos == D_unit.shape[0]
    d_i8 = np.ascontiguousarray(d_i8_raw[reordered_idx], dtype=np.int8)
    d_sc_f16 = np.ascontiguousarray(d_sc_f16_raw[reordered_idx], dtype=np.float16)
    d_sc_f32 = np.ascontiguousarray(d_sc_f16.astype(np.float32))
    d_i8_unit = d_deq_i8_unit[reordered_idx]
    d_f16 = np.ascontiguousarray(d_f16_raw[reordered_idx], dtype=np.float16)
    d_f16_unit = d_deq_f16_unit[reordered_idx]

    C_f64 = np.vstack(cap_centers_f64) if cap_centers_f64 else np.zeros((0, dim), dtype=np.float64)
    n_caps = C_f64.shape[0]
    if n_caps > 0:
        cap_i8, cap_sc_f16 = quantize_int8_symmetric(C_f64.astype(np.float32))
        cap_deq = dequantize_int8_symmetric(cap_i8, cap_sc_f16).astype(np.float64)
        cap_norms = np.linalg.norm(cap_deq, axis=1)
        cap_unit = cap_deq / np.maximum(cap_norms[:, None], 1e-12)
        cap_sc_unit = np.ascontiguousarray((cap_sc_f16.astype(np.float64) / np.maximum(cap_norms, 1e-12)).astype(np.float32))
    else:
        cap_i8 = np.zeros((0, dim), dtype=np.int8)
        cap_unit = np.zeros((0, dim), dtype=np.float64)
        cap_sc_unit = np.zeros((0,), dtype=np.float32)

    r_i8_exact = np.empty(n_caps, dtype=np.float64)
    r_f16_exact = np.empty(n_caps, dtype=np.float64)
    for ci in range(n_caps):
        s0, s1 = cap_sub_offs[ci], cap_sub_offs[ci + 1]
        c_u = cap_unit[ci : ci + 1]
        r_i8_exact[ci] = float(np.max(np.linalg.norm(d_i8_unit[s0:s1] - c_u, axis=1)))
        r_f16_exact[ci] = float(np.max(np.linalg.norm(d_f16_unit[s0:s1] - c_u, axis=1)))

    def _r_to_cs2(r_h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rf = r_h.astype(np.float64)
        ca = np.clip(1.0 - 0.5 * rf * rf, -1.0, 1.0).astype(np.float32)
        sa2 = np.maximum(0.0, rf * rf * (1.0 - 0.25 * rf * rf)).astype(np.float32)
        return np.ascontiguousarray(ca), np.ascontiguousarray(sa2)

    cap_cos_i8, cap_sin2_i8 = _r_to_cs2(_fp16_ceil(r_i8_exact + 1e-6))
    cap_cos_f16, cap_sin2_f16 = _r_to_cs2(_fp16_ceil(r_f16_exact + 1e-6))

    return {
        "n_docs": n_docs,
        "n_caps": n_caps,
        "dim": dim,
        "med_alpha_mesc_deg": round(float(np.median(doc_alpha1_deg)) if doc_alpha1_deg else 0.0, 3),
        "doc_offsets": np.ascontiguousarray(offs, dtype=np.int32),
        "doc_cap_offsets": np.ascontiguousarray(doc_cap_offs, dtype=np.int32),
        "cap_sub_offsets": np.ascontiguousarray(cap_sub_offs, dtype=np.int32),
        "d_i8": d_i8,
        "d_sc_f16": d_sc_f16,
        "d_sc_f32": d_sc_f32,
        "d_f16": d_f16,
        "ell_max_i8": float(np.max(d_deq_i8_norms)) if d_deq_i8_norms.size else 1.0,
        "ell_max_f16": float(np.max(d_deq_f16_norms)) if d_deq_f16_norms.size else 1.0,
        "cap_i8": np.ascontiguousarray(cap_i8, dtype=np.int8),
        "cap_sc_unit": cap_sc_unit,
        "cap_cos_i8": cap_cos_i8,
        "cap_sin2_i8": cap_sin2_i8,
        "cap_cos_f16": cap_cos_f16,
        "cap_sin2_f16": cap_sin2_f16,
    }


def prepare_cap_queries(Q_f32: np.ndarray) -> dict[str, np.ndarray]:
    qf = np.ascontiguousarray(_l2_norm(Q_f32).astype(np.float32))
    q_i8, q_sc_f16 = quantize_int8_symmetric(qf)
    q_sc_f32 = np.ascontiguousarray(q_sc_f16.astype(np.float32))
    q_deq = dequantize_int8_symmetric(q_i8, q_sc_f16).astype(np.float64)
    q_i8_norm = np.linalg.norm(q_deq, axis=1)
    q_i8_unit = q_deq / np.maximum(q_i8_norm[:, None], 1e-12)
    q_f32_norm = np.linalg.norm(qf.astype(np.float64), axis=1)
    q_f32_unit = qf.astype(np.float64) / np.maximum(q_f32_norm[:, None], 1e-12)
    return {
        "q_f32": qf,
        "q_i8": np.ascontiguousarray(q_i8, dtype=np.int8),
        "q_sc_f16": np.ascontiguousarray(q_sc_f16, dtype=np.float16),
        "q_sc_f32": q_sc_f32,
        "q_i8_norm": np.ascontiguousarray(q_i8_norm.astype(np.float32)),
        "q_f32_norm": np.ascontiguousarray(q_f32_norm.astype(np.float32)),
        "q_sc_unit": np.ascontiguousarray((q_sc_f16.astype(np.float64) / np.maximum(q_i8_norm, 1e-12)).astype(np.float32)),
        "q_quant_err": np.ascontiguousarray(np.linalg.norm(q_f32_unit - q_i8_unit, axis=1).astype(np.float32)),
    }


def build_rabitq_siftmax_bundle(
    Q_f32: np.ndarray,
    q_offsets: np.ndarray,
    D_f32: np.ndarray,
    doc_offsets: np.ndarray,
    *,
    fwht_seed: int = 2026,
) -> dict[str, Any]:
    """Build Sabin-Gray centered + FWHT-rotated 1-bit RaBitQ index & 4-bit query bitplanes for C++ NEON SiftMax."""
    Q_u = np.ascontiguousarray(_l2_norm(Q_f32).astype(np.float32))
    D_u = np.ascontiguousarray(_l2_norm(D_f32).astype(np.float32))
    d_f16 = np.ascontiguousarray(D_u.astype(np.float16))
    # Compute RaBitQ parameters strictly against ACTUAL stored FP16 unit vectors for exact t=inf parity!
    D_f16_f32 = d_f16.astype(np.float32)
    n_vecs, dim = D_f16_f32.shape
    n_bytes = dim // 8

    mu = np.mean(D_f16_f32, axis=0, dtype=np.float64).astype(np.float32)
    Xc = D_f16_f32 - mu[None, :]
    Xrot = fwht128x2(Xc, seed=fwht_seed)  # [N, D] float32

    x_norm = np.linalg.norm(Xrot.astype(np.float64), axis=1)
    safe_n = np.maximum(x_norm, 1e-12)
    Xhat = Xrot.astype(np.float64) / safe_n[:, None]
    gamma = np.clip(np.sum(np.abs(Xhat), axis=1) / math.sqrt(float(dim)), 1e-6, 1.0)
    sin_phi = np.sqrt(np.maximum(0.0, 1.0 - gamma * gamma))

    # Pack 1-bit signs into uint8 [N, D/8] (bit c = 1 iff Xrot[c] >= 0)
    bits_01 = (Xrot >= 0.0).astype(np.uint8)
    d_bits = np.ascontiguousarray(np.packbits(bits_01, axis=1, bitorder="little"), dtype=np.uint8)
    d_pop = np.sum(bits_01, axis=1, dtype=np.int32)
    d_pop_sign = np.ascontiguousarray((2.0 * d_pop - float(dim)).astype(np.float32))

    # Exact FP16-norm-corrected Sabin-Gray bias: 0.5*(||d_f16||^2 - ||x||^2) - 0.5 -> exact <q, d_f16> = q_const + d_bias + <q_c, x_c>!
    d_orig_n2 = np.sum(D_f16_f32.astype(np.float64) ** 2, axis=1)
    d_bias = np.ascontiguousarray((0.5 * (d_orig_n2 - 1.0) - 0.5 * (x_norm * x_norm)).astype(np.float32))
    d_scale = np.ascontiguousarray((x_norm / (gamma * math.sqrt(float(dim)))).astype(np.float32))
    d_sigma = np.ascontiguousarray((x_norm * sin_phi / (gamma * math.sqrt(float(dim - 1)))).astype(np.float32))
    d_det_scale = np.ascontiguousarray((gamma * x_norm / math.sqrt(float(dim))).astype(np.float32))
    d_det_eta = np.ascontiguousarray((x_norm * sin_phi).astype(np.float32))
    d_norm = np.ascontiguousarray(x_norm.astype(np.float32))

    # Prepare 4-bit asymmetric query bitplanes over Qrot = fwht128x2(Q - mu)
    Qc = Q_u - mu[None, :]
    Qrot = fwht128x2(Qc, seed=fwht_seed)  # [N_qtok, D]
    q_orig_n2 = np.sum(Q_u.astype(np.float64) ** 2, axis=1)
    q_n2 = np.sum(Qrot.astype(np.float64) ** 2, axis=1)
    q_norm = np.ascontiguousarray(np.sqrt(np.maximum(0.0, q_n2)).astype(np.float32))
    q_const = np.ascontiguousarray((0.5 * (q_orig_n2 + 1.0) - 0.5 * q_n2).astype(np.float32))

    q_min = np.min(Qrot, axis=1).astype(np.float32)
    q_max = np.max(Qrot, axis=1).astype(np.float32)
    q_delta = np.maximum(np.float32(1e-12), (q_max - q_min) / np.float32(15.0)).astype(np.float32)
    u4 = np.clip(np.rint((Qrot - q_min[:, None]) / q_delta[:, None]), 0.0, 15.0).astype(np.uint8)
    q_hat_4b = q_min[:, None] + q_delta[:, None] * u4.astype(np.float32)
    q_4b_err = np.ascontiguousarray(np.linalg.norm((Qrot - q_hat_4b).astype(np.float64), axis=1).astype(np.float32))
    q_sum_u = np.ascontiguousarray(np.sum(u4, axis=1, dtype=np.float32))

    # Pack 4 bitplanes [N_qtok, 4, D/8]
    q_planes = np.empty((Q_u.shape[0], 4, n_bytes), dtype=np.uint8)
    for b in range(4):
        plane_b = ((u4 >> b) & 1).astype(np.uint8)
        q_planes[:, b, :] = np.packbits(plane_b, axis=1, bitorder="little")
    q_planes = np.ascontiguousarray(q_planes, dtype=np.uint8)

    return {
        "dim": dim,
        "n_docs": len(doc_offsets) - 1,
        "n_q": len(q_offsets) - 1,
        "q_f32": Q_u,
        "q_offsets": np.ascontiguousarray(q_offsets, dtype=np.int32),
        "q_planes": q_planes,
        "q_min": np.ascontiguousarray(q_min, dtype=np.float32),
        "q_delta": np.ascontiguousarray(q_delta, dtype=np.float32),
        "q_sum_u": q_sum_u,
        "q_norm": q_norm,
        "q_const": q_const,
        "q_4b_err": q_4b_err,
        "d_f16": d_f16,
        "doc_offsets": np.ascontiguousarray(doc_offsets, dtype=np.int32),
        "d_bits": d_bits,
        "d_pop_sign": d_pop_sign,
        "d_bias": d_bias,
        "d_scale": d_scale,
        "d_sigma": d_sigma,
        "d_det_scale": d_det_scale,
        "d_det_eta": d_det_eta,
        "d_norm": d_norm,
    }


# ---------------------------------------------------------------------------
# 3. Fail-Closed Unit & Edge-Case Tests for NEON v3 + SiftMax
# ---------------------------------------------------------------------------


def run_cpp_self_tests(lib: ctypes.CDLL) -> dict[str, Any]:
    rng = np.random.default_rng(77)

    # 1. Auto-gate checks
    assert lib.e1v3_should_use_cap_pruning(1, 7.86, 15.20, 14.0) == 1  # LB2_2K PASSES updated <=16 deg gate!
    assert lib.e1v3_should_use_cap_pruning(1, 16.0, 18.0, 22.0) == 1   # <= 0.85 * 22 = 18.7 PASSES!
    assert lib.e1v3_should_use_cap_pruning(1, 16.0, 22.0, 20.0) == 0   # Rejects wide cap
    assert lib.e1v3_should_use_cap_pruning(32, 200.0, 10.0, 30.0) == 0  # Rejects multi-token Q_toks>1
    assert lib.e1v3_should_use_cap_pruning(1, 3.0, 10.0, 30.0) == 0    # Rejects mean_subvecs < 4

    # 2. Empty-doc + strict is_one_cap + large top_k=100, T=8 stress test!
    dim = 128
    n_docs = 140
    top_k = 100  # Exceeds v2's old seed_exact[64] and with T=8 exceeds all_seeds[256] & merged[512]!
    vecs_list = []
    offs = [0]
    for d in range(n_docs):
        if d in (0, 50, n_docs - 1):  # Deliberate empty docs at start, middle, end!
            offs.append(offs[-1])
            continue
        base = _l2_norm(rng.standard_normal(dim))
        m = 6 if d != 1 else 10
        X = _l2_norm(base[None, :] + 0.08 * rng.standard_normal((m, dim)))
        vecs_list.append(X)
        offs.append(offs[-1] + m)
    D = np.vstack(vecs_list).astype(np.float32)
    offs_arr = np.asarray(offs, dtype=np.int64)
    Q = _l2_norm(rng.standard_normal((9, dim))).astype(np.float32)

    cap_idx = build_exact_cap_index(D, offs_arr, alpha_thresh_deg=5.0, max_k=2)
    q_cap = prepare_cap_queries(Q)

    for nt in (1, 8):
        for n_q_test in (1, 9):
            ref_i = np.empty((n_q_test, top_k), dtype=np.int32)
            ref_s = np.empty((n_q_test, top_k), dtype=np.float32)
            pr_i = np.empty((n_q_test, top_k), dtype=np.int32)
            pr_s = np.empty((n_q_test, top_k), dtype=np.float32)
            st = np.zeros(2, dtype=np.int64)

            lib.e1v3_baseline_int8_doc_topk(
                q_cap["q_i8"].ctypes.data, q_cap["q_sc_f32"].ctypes.data,
                cap_idx["d_i8"].ctypes.data, cap_idx["d_sc_f32"].ctypes.data,
                cap_idx["doc_offsets"].ctypes.data,
                n_q_test, n_docs, dim, top_k, nt, ref_i.ctypes.data, ref_s.ctypes.data,
            )
            lib.e1v3_pruned_i8cap_int8_doc_topk(
                q_cap["q_i8"].ctypes.data, q_cap["q_sc_f32"].ctypes.data, q_cap["q_sc_unit"].ctypes.data, q_cap["q_i8_norm"].ctypes.data,
                cap_idx["cap_i8"].ctypes.data, cap_idx["cap_sc_unit"].ctypes.data, cap_idx["cap_cos_i8"].ctypes.data, cap_idx["cap_sin2_i8"].ctypes.data,
                cap_idx["doc_cap_offsets"].ctypes.data, cap_idx["cap_sub_offsets"].ctypes.data,
                cap_idx["d_i8"].ctypes.data, cap_idx["d_sc_f32"].ctypes.data, cap_idx["ell_max_i8"],
                n_q_test, n_docs, cap_idx["n_caps"], dim, top_k, nt, pr_i.ctypes.data, pr_s.ctypes.data, st.ctypes.data,
            )
            assert np.array_equal(ref_i, pr_i), f"INT8 parity failed (nt={nt}, Q={n_q_test})"
            assert float(np.max(np.abs(ref_s - pr_s))) == 0.0

            lib.e1v3_baseline_fp16_doc_topk(
                q_cap["q_f32"].ctypes.data, cap_idx["d_f16"].view(np.uint16).ctypes.data, cap_idx["doc_offsets"].ctypes.data,
                n_q_test, n_docs, dim, top_k, nt, ref_i.ctypes.data, ref_s.ctypes.data,
            )
            lib.e1v3_pruned_i8cap_fp16_doc_topk(
                q_cap["q_f32"].ctypes.data, q_cap["q_i8"].ctypes.data, q_cap["q_sc_unit"].ctypes.data,
                q_cap["q_quant_err"].ctypes.data, q_cap["q_f32_norm"].ctypes.data,
                cap_idx["cap_i8"].ctypes.data, cap_idx["cap_sc_unit"].ctypes.data, cap_idx["cap_cos_f16"].ctypes.data, cap_idx["cap_sin2_f16"].ctypes.data,
                cap_idx["doc_cap_offsets"].ctypes.data, cap_idx["cap_sub_offsets"].ctypes.data,
                cap_idx["d_f16"].view(np.uint16).ctypes.data, cap_idx["ell_max_f16"],
                n_q_test, n_docs, cap_idx["n_caps"], dim, top_k, nt, pr_i.ctypes.data, pr_s.ctypes.data, st.ctypes.data,
            )
            assert np.array_equal(ref_i, pr_i), f"FP16 parity failed (nt={nt}, Q={n_q_test})"
            assert float(np.max(np.abs(ref_s - pr_s))) == 0.0

    # 3. SiftMax exact t=+inf deterministic parity check (both Q_toks=1 and Q_toks=4 ragged!)
    q_mt = _l2_norm(rng.standard_normal((12, dim))).astype(np.float32)
    q_offs = np.array([0, 4, 8, 12], dtype=np.int32)
    sb = build_rabitq_siftmax_bundle(q_mt, q_offs, D, offs_arr)
    ref_i = np.empty((3, 10), dtype=np.int32)
    ref_s = np.empty((3, 10), dtype=np.float32)
    sm_i = np.empty((3, 10), dtype=np.int32)
    sm_s = np.empty((3, 10), dtype=np.float32)
    st = np.zeros(2, dtype=np.int64)
    lib.e1v3_baseline_fp16_multitok_doc_topk(
        sb["q_f32"].ctypes.data, sb["q_offsets"].ctypes.data,
        sb["d_f16"].view(np.uint16).ctypes.data, sb["doc_offsets"].ctypes.data,
        3, n_docs, dim, 10, 4, ref_i.ctypes.data, ref_s.ctypes.data,
    )
    lib.e1v3_rabitq_siftmax_doc_topk(
        sb["q_f32"].ctypes.data, sb["q_planes"].ctypes.data, sb["q_min"].ctypes.data, sb["q_delta"].ctypes.data,
        sb["q_sum_u"].ctypes.data, sb["q_norm"].ctypes.data, sb["q_const"].ctypes.data, sb["q_4b_err"].ctypes.data,
        sb["q_offsets"].ctypes.data,
        sb["d_bits"].ctypes.data, sb["d_pop_sign"].ctypes.data, sb["d_bias"].ctypes.data, sb["d_scale"].ctypes.data,
        sb["d_sigma"].ctypes.data, sb["d_det_scale"].ctypes.data, sb["d_det_eta"].ctypes.data, sb["d_norm"].ctypes.data,
        sb["d_f16"].view(np.uint16).ctypes.data, sb["doc_offsets"].ctypes.data,
        float("inf"), 3, n_docs, dim, 10, 4, sm_i.ctypes.data, sm_s.ctypes.data, st.ctypes.data,
    )
    assert np.array_equal(ref_i, sm_i), "SiftMax t=inf exact multi-token parity failed!"
    assert float(np.max(np.abs(ref_s - sm_s))) == 0.0

    # 4. P1-3 edge-case guards: Q == 0 with n_threads = 4, num_docs == 0, AND zero-norm query (q_norm == 0)
    empty_i = np.full((2, 5), 99, dtype=np.int32)
    empty_s = np.full((2, 5), 99.0, dtype=np.float32)
    st_z = np.array([123, 456], dtype=np.int64)
    # Q == 0 across all 6 kernels with n_threads = 4 (must not crash or divide by zero in run_parallel!)
    lib.e1v3_baseline_int8_doc_topk(q_cap["q_i8"].ctypes.data, q_cap["q_sc_f32"].ctypes.data, cap_idx["d_i8"].ctypes.data, cap_idx["d_sc_f32"].ctypes.data, cap_idx["doc_offsets"].ctypes.data, 0, n_docs, dim, 5, 4, empty_i.ctypes.data, empty_s.ctypes.data)
    lib.e1v3_baseline_fp16_doc_topk(q_cap["q_f32"].ctypes.data, cap_idx["d_f16"].view(np.uint16).ctypes.data, cap_idx["doc_offsets"].ctypes.data, 0, n_docs, dim, 5, 4, empty_i.ctypes.data, empty_s.ctypes.data)
    lib.e1v3_baseline_fp16_multitok_doc_topk(sb["q_f32"].ctypes.data, sb["q_offsets"].ctypes.data, sb["d_f16"].view(np.uint16).ctypes.data, sb["doc_offsets"].ctypes.data, 0, n_docs, dim, 5, 4, empty_i.ctypes.data, empty_s.ctypes.data)
    lib.e1v3_pruned_i8cap_int8_doc_topk(q_cap["q_i8"].ctypes.data, q_cap["q_sc_f32"].ctypes.data, q_cap["q_sc_unit"].ctypes.data, q_cap["q_i8_norm"].ctypes.data, cap_idx["cap_i8"].ctypes.data, cap_idx["cap_sc_unit"].ctypes.data, cap_idx["cap_cos_i8"].ctypes.data, cap_idx["cap_sin2_i8"].ctypes.data, cap_idx["doc_cap_offsets"].ctypes.data, cap_idx["cap_sub_offsets"].ctypes.data, cap_idx["d_i8"].ctypes.data, cap_idx["d_sc_f32"].ctypes.data, cap_idx["ell_max_i8"], 0, n_docs, cap_idx["n_caps"], dim, 5, 4, empty_i.ctypes.data, empty_s.ctypes.data, st_z.ctypes.data)
    assert int(st_z[0]) == 0 and int(st_z[1]) == 0
    lib.e1v3_pruned_i8cap_fp16_doc_topk(q_cap["q_f32"].ctypes.data, q_cap["q_i8"].ctypes.data, q_cap["q_sc_unit"].ctypes.data, q_cap["q_quant_err"].ctypes.data, q_cap["q_f32_norm"].ctypes.data, cap_idx["cap_i8"].ctypes.data, cap_idx["cap_sc_unit"].ctypes.data, cap_idx["cap_cos_f16"].ctypes.data, cap_idx["cap_sin2_f16"].ctypes.data, cap_idx["doc_cap_offsets"].ctypes.data, cap_idx["cap_sub_offsets"].ctypes.data, cap_idx["d_f16"].view(np.uint16).ctypes.data, cap_idx["ell_max_f16"], 0, n_docs, cap_idx["n_caps"], dim, 5, 4, empty_i.ctypes.data, empty_s.ctypes.data, st_z.ctypes.data)
    lib.e1v3_rabitq_siftmax_doc_topk(sb["q_f32"].ctypes.data, sb["q_planes"].ctypes.data, sb["q_min"].ctypes.data, sb["q_delta"].ctypes.data, sb["q_sum_u"].ctypes.data, sb["q_norm"].ctypes.data, sb["q_const"].ctypes.data, sb["q_4b_err"].ctypes.data, sb["q_offsets"].ctypes.data, sb["d_bits"].ctypes.data, sb["d_pop_sign"].ctypes.data, sb["d_bias"].ctypes.data, sb["d_scale"].ctypes.data, sb["d_sigma"].ctypes.data, sb["d_det_scale"].ctypes.data, sb["d_det_eta"].ctypes.data, sb["d_norm"].ctypes.data, sb["d_f16"].view(np.uint16).ctypes.data, sb["doc_offsets"].ctypes.data, float("inf"), 0, n_docs, dim, 5, 4, empty_i.ctypes.data, empty_s.ctypes.data, st_z.ctypes.data)

    # num_docs == 0 across all 6 kernels -> fills -1 / -1e30f
    lib.e1v3_baseline_int8_doc_topk(q_cap["q_i8"].ctypes.data, q_cap["q_sc_f32"].ctypes.data, cap_idx["d_i8"].ctypes.data, cap_idx["d_sc_f32"].ctypes.data, cap_idx["doc_offsets"].ctypes.data, 2, 0, dim, 5, 4, empty_i.ctypes.data, empty_s.ctypes.data)
    assert np.all(empty_i == -1) and np.all(empty_s <= -1e29)
    empty_i.fill(99); empty_s.fill(99.0)
    lib.e1v3_pruned_i8cap_fp16_doc_topk(q_cap["q_f32"].ctypes.data, q_cap["q_i8"].ctypes.data, q_cap["q_sc_unit"].ctypes.data, q_cap["q_quant_err"].ctypes.data, q_cap["q_f32_norm"].ctypes.data, cap_idx["cap_i8"].ctypes.data, cap_idx["cap_sc_unit"].ctypes.data, cap_idx["cap_cos_f16"].ctypes.data, cap_idx["cap_sin2_f16"].ctypes.data, cap_idx["doc_cap_offsets"].ctypes.data, cap_idx["cap_sub_offsets"].ctypes.data, cap_idx["d_f16"].view(np.uint16).ctypes.data, cap_idx["ell_max_f16"], 2, 0, 0, dim, 5, 4, empty_i.ctypes.data, empty_s.ctypes.data, st_z.ctypes.data)
    assert np.all(empty_i == -1) and np.all(empty_s <= -1e29)

    # Zero-norm query (q_norm == 0) in BOTH Q=1 and Q=5 (tests 4-wide + tail + Q=1 parallel inv_qell guards!)
    Q_zero = Q[:5].copy()
    Q_zero[0] = 0.0
    Q_zero[4] = 0.0
    qz_cap = prepare_cap_queries(Q_zero)
    for nqz in (1, 5):
        for ntz in (1, 4):
            ri = np.empty((nqz, 10), dtype=np.int32)
            rs = np.empty((nqz, 10), dtype=np.float32)
            pi = np.empty((nqz, 10), dtype=np.int32)
            ps = np.empty((nqz, 10), dtype=np.float32)
            lib.e1v3_baseline_int8_doc_topk(qz_cap["q_i8"].ctypes.data, qz_cap["q_sc_f32"].ctypes.data, cap_idx["d_i8"].ctypes.data, cap_idx["d_sc_f32"].ctypes.data, cap_idx["doc_offsets"].ctypes.data, nqz, n_docs, dim, 10, ntz, ri.ctypes.data, rs.ctypes.data)
            lib.e1v3_pruned_i8cap_int8_doc_topk(qz_cap["q_i8"].ctypes.data, qz_cap["q_sc_f32"].ctypes.data, qz_cap["q_sc_unit"].ctypes.data, qz_cap["q_i8_norm"].ctypes.data, cap_idx["cap_i8"].ctypes.data, cap_idx["cap_sc_unit"].ctypes.data, cap_idx["cap_cos_i8"].ctypes.data, cap_idx["cap_sin2_i8"].ctypes.data, cap_idx["doc_cap_offsets"].ctypes.data, cap_idx["cap_sub_offsets"].ctypes.data, cap_idx["d_i8"].ctypes.data, cap_idx["d_sc_f32"].ctypes.data, cap_idx["ell_max_i8"], nqz, n_docs, cap_idx["n_caps"], dim, 10, ntz, pi.ctypes.data, ps.ctypes.data, st_z.ctypes.data)
            assert np.array_equal(ri, pi) and float(np.max(np.abs(rs - ps))) == 0.0
            lib.e1v3_baseline_fp16_doc_topk(qz_cap["q_f32"].ctypes.data, cap_idx["d_f16"].view(np.uint16).ctypes.data, cap_idx["doc_offsets"].ctypes.data, nqz, n_docs, dim, 10, ntz, ri.ctypes.data, rs.ctypes.data)
            lib.e1v3_pruned_i8cap_fp16_doc_topk(qz_cap["q_f32"].ctypes.data, qz_cap["q_i8"].ctypes.data, qz_cap["q_sc_unit"].ctypes.data, qz_cap["q_quant_err"].ctypes.data, qz_cap["q_f32_norm"].ctypes.data, cap_idx["cap_i8"].ctypes.data, cap_idx["cap_sc_unit"].ctypes.data, cap_idx["cap_cos_f16"].ctypes.data, cap_idx["cap_sin2_f16"].ctypes.data, cap_idx["doc_cap_offsets"].ctypes.data, cap_idx["cap_sub_offsets"].ctypes.data, cap_idx["d_f16"].view(np.uint16).ctypes.data, cap_idx["ell_max_f16"], nqz, n_docs, cap_idx["n_caps"], dim, 10, ntz, pi.ctypes.data, ps.ctypes.data, st_z.ctypes.data)
            assert np.array_equal(ri, pi) and float(np.max(np.abs(rs - ps))) == 0.0

    return {
        "passed": True,
        "auto_gate_verified": True,
        "empty_doc_guards_verified": True,
        "dynamic_topk100_t8_verified": True,
        "siftmax_t_inf_multitok_exact_parity": True,
        "q0_and_zero_norm_query_guards_verified": True,
    }


# ---------------------------------------------------------------------------
# 4. SiftMax Recall@10 vs Latency Frontier Sweep
# ---------------------------------------------------------------------------


def _call_siftmax(lib: ctypes.CDLL, b: dict[str, Any], t_sigma: float, top_k: int, n_threads: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_q = int(b["n_q"])
    out_i = np.empty((n_q, top_k), dtype=np.int32)
    out_s = np.empty((n_q, top_k), dtype=np.float32)
    st = np.zeros(2, dtype=np.int64)
    lib.e1v3_rabitq_siftmax_doc_topk(
        b["q_f32"].ctypes.data, b["q_planes"].ctypes.data, b["q_min"].ctypes.data, b["q_delta"].ctypes.data,
        b["q_sum_u"].ctypes.data, b["q_norm"].ctypes.data, b["q_const"].ctypes.data, b["q_4b_err"].ctypes.data,
        b["q_offsets"].ctypes.data,
        b["d_bits"].ctypes.data, b["d_pop_sign"].ctypes.data, b["d_bias"].ctypes.data, b["d_scale"].ctypes.data,
        b["d_sigma"].ctypes.data, b["d_det_scale"].ctypes.data, b["d_det_eta"].ctypes.data, b["d_norm"].ctypes.data,
        b["d_f16"].view(np.uint16).ctypes.data, b["doc_offsets"].ctypes.data,
        float(t_sigma), n_q, int(b["n_docs"]), int(b["dim"]), top_k, n_threads,
        out_i.ctypes.data, out_s.ctypes.data, st.ctypes.data,
    )
    return out_i, out_s, st


def run_siftmax_sweep(lib: ctypes.CDLL, b: dict[str, Any], *, n_threads: int = 1, reps: int = 3) -> dict[str, Any]:
    n_q = int(b["n_q"])
    n_docs = int(b["n_docs"])
    dim = int(b["dim"])
    top_k = 10
    total_pairs = n_q * n_docs
    total_q_d_pairs = int(np.sum(np.diff(b["q_offsets"])) * int(b["doc_offsets"][-1]))

    # Exact FP16 multi-token reference
    ref_i = np.empty((n_q, top_k), dtype=np.int32)
    ref_s = np.empty((n_q, top_k), dtype=np.float32)
    lib.e1v3_baseline_fp16_multitok_doc_topk(
        b["q_f32"].ctypes.data, b["q_offsets"].ctypes.data,
        b["d_f16"].view(np.uint16).ctypes.data, b["doc_offsets"].ctypes.data,
        n_q, n_docs, dim, top_k, n_threads, ref_i.ctypes.data, ref_s.ctypes.data,
    )
    # Time baseline
    t0 = time.perf_counter()
    for _ in range(reps):
        lib.e1v3_baseline_fp16_multitok_doc_topk(
            b["q_f32"].ctypes.data, b["q_offsets"].ctypes.data,
            b["d_f16"].view(np.uint16).ctypes.data, b["doc_offsets"].ctypes.data,
            n_q, n_docs, dim, top_k, n_threads, ref_i.ctypes.data, ref_s.ctypes.data,
        )
    base_ms = (time.perf_counter() - t0) * 1e3 / float(reps)

    ref_sets = [set(int(x) for x in ref_i[qi] if x >= 0) for qi in range(n_q)]
    t_grid = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, float("inf")]
    points: list[dict[str, Any]] = []
    for tv in t_grid:
        # Warmup + accuracy
        cand_i, _, st = _call_siftmax(lib, b, tv, top_k, n_threads)
        recalls = [len(ref_sets[qi].intersection(int(x) for x in cand_i[qi] if x >= 0)) / max(1, len(ref_sets[qi])) for qi in range(n_q)]
        rec10 = float(np.mean(recalls))
        t1 = time.perf_counter()
        for _ in range(reps):
            _call_siftmax(lib, b, tv, top_k, n_threads)
        ms = (time.perf_counter() - t1) * 1e3 / float(reps)
        points.append({
            "t_sigma": "inf" if math.isinf(tv) else tv,
            "recall@10": round(rec10, 6),
            "doc_prune_rate": round(float(st[0]) / max(1, total_pairs), 6),
            "subvec_eval_frac": round(float(st[1]) / max(1, total_q_d_pairs), 6),
            "ms_total": round(ms, 4),
            "ms_per_q": round(ms / max(1, n_q), 4),
            "speedup_vs_fp16": round(base_ms / max(ms, 1e-6), 3),
        })

    # Extract fastest operating point meeting each recall target (>=0.90, >=0.95, >=0.99, ==1.00)
    targets = {}
    for thresh in (0.90, 0.95, 0.99, 1.00):
        ok = [pt for pt in points if pt["recall@10"] >= thresh - 1e-9]
        targets[f"recall_{thresh:.2f}"] = min(ok, key=lambda x: x["ms_total"]) if ok else None

    return {
        "n_q": n_q,
        "n_docs": n_docs,
        "dim": dim,
        "mean_q_toks": round(float(b["q_offsets"][-1]) / max(1, n_q), 2),
        "n_threads": n_threads,
        "baseline_fp16_ms_total": round(base_ms, 4),
        "baseline_fp16_ms_per_q": round(base_ms / max(1, n_q), 4),
        "sweep": points,
        "pareto_targets": targets,
    }


# ---------------------------------------------------------------------------
# 5. Isolated Fresh-Process ABBA Worker & Uncontended Coordinator
# ---------------------------------------------------------------------------


def _worker_main(args: argparse.Namespace) -> int:
    swap0 = read_host_swap_used_mib()
    la0 = os.getloadavg()[0]
    lib = load_v3_lib(args.dylib)
    _, prod_lib = get_cpu_retrieval_lib(cpu_backend="auto", use_neon=True)
    assert prod_lib is not None

    z = np.load(args.bundle_npz)
    arm = args.arm
    mode = args.mode
    nt = int(args.threads)
    reps = int(args.reps)
    top_k = 10

    if arm.startswith("siftmax_") or arm == "base_f16_mt":
        q_f32 = np.ascontiguousarray(z["q_f32"], dtype=np.float32)
        q_offsets = np.ascontiguousarray(z["q_offsets"], dtype=np.int32)
        d_f16 = np.ascontiguousarray(z["d_f16"], dtype=np.float16)
        doc_offsets = np.ascontiguousarray(z["doc_offsets"], dtype=np.int32)
        n_q = len(q_offsets) - 1
        n_docs = len(doc_offsets) - 1
        dim = int(q_f32.shape[1])
        out_i = np.empty((n_q, top_k), dtype=np.int32)
        out_s = np.empty((n_q, top_k), dtype=np.float32)
        st = np.zeros(2, dtype=np.int64)
        if arm.startswith("siftmax_"):
            t_val = float("inf") if args.t_sigma == "inf" else float(args.t_sigma)
            q_planes = np.ascontiguousarray(z["q_planes"], dtype=np.uint8)
            q_min = np.ascontiguousarray(z["q_min"], dtype=np.float32)
            q_delta = np.ascontiguousarray(z["q_delta"], dtype=np.float32)
            q_sum_u = np.ascontiguousarray(z["q_sum_u"], dtype=np.float32)
            q_norm = np.ascontiguousarray(z["q_norm"], dtype=np.float32)
            q_const = np.ascontiguousarray(z["q_const"], dtype=np.float32)
            q_4b_err = np.ascontiguousarray(z["q_4b_err"], dtype=np.float32)
            d_bits = np.ascontiguousarray(z["d_bits"], dtype=np.uint8)
            d_pop_sign = np.ascontiguousarray(z["d_pop_sign"], dtype=np.float32)
            d_bias = np.ascontiguousarray(z["d_bias"], dtype=np.float32)
            d_scale = np.ascontiguousarray(z["d_scale"], dtype=np.float32)
            d_sigma = np.ascontiguousarray(z["d_sigma"], dtype=np.float32)
            d_det_scale = np.ascontiguousarray(z["d_det_scale"], dtype=np.float32)
            d_det_eta = np.ascontiguousarray(z["d_det_eta"], dtype=np.float32)
            d_norm = np.ascontiguousarray(z["d_norm"], dtype=np.float32)

        def run_once() -> None:
            if arm == "base_f16_mt":
                lib.e1v3_baseline_fp16_multitok_doc_topk(
                    q_f32.ctypes.data, q_offsets.ctypes.data,
                    d_f16.view(np.uint16).ctypes.data, doc_offsets.ctypes.data,
                    n_q, n_docs, dim, top_k, nt, out_i.ctypes.data, out_s.ctypes.data,
                )
            else:
                lib.e1v3_rabitq_siftmax_doc_topk(
                    q_f32.ctypes.data, q_planes.ctypes.data, q_min.ctypes.data, q_delta.ctypes.data,
                    q_sum_u.ctypes.data, q_norm.ctypes.data, q_const.ctypes.data, q_4b_err.ctypes.data,
                    q_offsets.ctypes.data,
                    d_bits.ctypes.data, d_pop_sign.ctypes.data, d_bias.ctypes.data, d_scale.ctypes.data,
                    d_sigma.ctypes.data, d_det_scale.ctypes.data, d_det_eta.ctypes.data, d_norm.ctypes.data,
                    d_f16.view(np.uint16).ctypes.data, doc_offsets.ctypes.data,
                    t_val, n_q, n_docs, dim, top_k, nt, out_i.ctypes.data, out_s.ctypes.data, st.ctypes.data,
                )
    else:
        n_docs = int(z["n_docs"])
        n_caps = int(z["n_caps"])
        dim = int(z["dim"])
        ell_i8 = float(z["ell_max_i8"])
        ell_f16 = float(z["ell_max_f16"])
        d_i8 = np.ascontiguousarray(z["d_i8"], dtype=np.int8)
        d_sc_f16 = np.ascontiguousarray(z["d_sc_f16"], dtype=np.float16)
        d_sc_f32 = np.ascontiguousarray(z["d_sc_f32"], dtype=np.float32)
        d_f16 = np.ascontiguousarray(z["d_f16"], dtype=np.float16)
        doc_offsets = np.ascontiguousarray(z["doc_offsets"], dtype=np.int32)
        doc_cap_offsets = np.ascontiguousarray(z["doc_cap_offsets"], dtype=np.int32)
        cap_sub_offsets = np.ascontiguousarray(z["cap_sub_offsets"], dtype=np.int32)
        cap_i8 = np.ascontiguousarray(z["cap_i8"], dtype=np.int8)
        cap_sc_unit = np.ascontiguousarray(z["cap_sc_unit"], dtype=np.float32)
        cap_cos_i8 = np.ascontiguousarray(z["cap_cos_i8"], dtype=np.float32)
        cap_sin2_i8 = np.ascontiguousarray(z["cap_sin2_i8"], dtype=np.float32)
        cap_cos_f16 = np.ascontiguousarray(z["cap_cos_f16"], dtype=np.float32)
        cap_sin2_f16 = np.ascontiguousarray(z["cap_sin2_f16"], dtype=np.float32)
        q_f32 = np.ascontiguousarray(z["q_f32"], dtype=np.float32)
        q_i8 = np.ascontiguousarray(z["q_i8"], dtype=np.int8)
        q_sc_f16 = np.ascontiguousarray(z["q_sc_f16"], dtype=np.float16)
        q_sc_f32 = np.ascontiguousarray(z["q_sc_f32"], dtype=np.float32)
        q_i8_norm = np.ascontiguousarray(z["q_i8_norm"], dtype=np.float32)
        q_f32_norm = np.ascontiguousarray(z["q_f32_norm"], dtype=np.float32)
        q_sc_unit = np.ascontiguousarray(z["q_sc_unit"], dtype=np.float32)
        q_quant_err = np.ascontiguousarray(z["q_quant_err"], dtype=np.float32)

        n_q = int(q_i8.shape[0])
        out_i = np.empty((n_q, top_k), dtype=np.int32)
        out_s = np.empty((n_q, top_k), dtype=np.float32)
        o1_i = np.empty((1, top_k), dtype=np.int32)
        o1_s = np.empty((1, top_k), dtype=np.float32)
        st = np.zeros(2, dtype=np.int64)

        def run_once() -> None:
            if mode == "q1_stream":
                for qi in range(n_q):
                    qi8_p = q_i8.ctypes.data + qi * dim
                    qf32_p = q_f32.ctypes.data + qi * dim * 4
                    qsf16_p = q_sc_f16.view(np.uint16).ctypes.data + qi * 2
                    qsf32_p = q_sc_f32.ctypes.data + qi * 4
                    qsu_p = q_sc_unit.ctypes.data + qi * 4
                    qni_p = q_i8_norm.ctypes.data + qi * 4
                    qnf_p = q_f32_norm.ctypes.data + qi * 4
                    qe_p = q_quant_err.ctypes.data + qi * 4
                    if arm == "prod_i8":
                        prod_lib.fast_cpu_int8_doc_topk(
                            qi8_p, qsf16_p, d_i8.ctypes.data, d_sc_f16.view(np.uint16).ctypes.data,
                            doc_offsets.ctypes.data, 1, n_docs, dim, 0, 0.7, top_k, nt, o1_i.ctypes.data, o1_s.ctypes.data,
                        )
                    elif arm == "base_i8":
                        lib.e1v3_baseline_int8_doc_topk(
                            qi8_p, qsf32_p, d_i8.ctypes.data, d_sc_f32.ctypes.data,
                            doc_offsets.ctypes.data, 1, n_docs, dim, top_k, nt, o1_i.ctypes.data, o1_s.ctypes.data,
                        )
                    elif arm == "cand_i8":
                        lib.e1v3_pruned_i8cap_int8_doc_topk(
                            qi8_p, qsf32_p, qsu_p, qni_p,
                            cap_i8.ctypes.data, cap_sc_unit.ctypes.data, cap_cos_i8.ctypes.data, cap_sin2_i8.ctypes.data,
                            doc_cap_offsets.ctypes.data, cap_sub_offsets.ctypes.data,
                            d_i8.ctypes.data, d_sc_f32.ctypes.data, ell_i8,
                            1, n_docs, n_caps, dim, top_k, nt, o1_i.ctypes.data, o1_s.ctypes.data, st.ctypes.data,
                        )
                    elif arm == "base_f16":
                        lib.e1v3_baseline_fp16_doc_topk(
                            qf32_p, d_f16.view(np.uint16).ctypes.data, doc_offsets.ctypes.data,
                            1, n_docs, dim, top_k, nt, o1_i.ctypes.data, o1_s.ctypes.data,
                        )
                    elif arm == "cand_f16":
                        lib.e1v3_pruned_i8cap_fp16_doc_topk(
                            qf32_p, qi8_p, qsu_p, qe_p, qnf_p,
                            cap_i8.ctypes.data, cap_sc_unit.ctypes.data, cap_cos_f16.ctypes.data, cap_sin2_f16.ctypes.data,
                            doc_cap_offsets.ctypes.data, cap_sub_offsets.ctypes.data,
                            d_f16.view(np.uint16).ctypes.data, ell_f16,
                            1, n_docs, n_caps, dim, top_k, nt, o1_i.ctypes.data, o1_s.ctypes.data, st.ctypes.data,
                        )
                    out_i[qi] = o1_i[0]
                    out_s[qi] = o1_s[0]
            else:
                if arm == "prod_i8":
                    prod_lib.fast_cpu_int8_doc_topk(
                        q_i8.ctypes.data, q_sc_f16.view(np.uint16).ctypes.data,
                        d_i8.ctypes.data, d_sc_f16.view(np.uint16).ctypes.data, doc_offsets.ctypes.data,
                        n_q, n_docs, dim, 0, 0.7, top_k, nt, out_i.ctypes.data, out_s.ctypes.data,
                    )
                elif arm == "base_i8":
                    lib.e1v3_baseline_int8_doc_topk(
                        q_i8.ctypes.data, q_sc_f32.ctypes.data, d_i8.ctypes.data, d_sc_f32.ctypes.data,
                        doc_offsets.ctypes.data, n_q, n_docs, dim, top_k, nt, out_i.ctypes.data, out_s.ctypes.data,
                    )
                elif arm == "cand_i8":
                    lib.e1v3_pruned_i8cap_int8_doc_topk(
                        q_i8.ctypes.data, q_sc_f32.ctypes.data, q_sc_unit.ctypes.data, q_i8_norm.ctypes.data,
                        cap_i8.ctypes.data, cap_sc_unit.ctypes.data, cap_cos_i8.ctypes.data, cap_sin2_i8.ctypes.data,
                        doc_cap_offsets.ctypes.data, cap_sub_offsets.ctypes.data,
                        d_i8.ctypes.data, d_sc_f32.ctypes.data, ell_i8,
                        n_q, n_docs, n_caps, dim, top_k, nt, out_i.ctypes.data, out_s.ctypes.data, st.ctypes.data,
                    )
                elif arm == "base_f16":
                    lib.e1v3_baseline_fp16_doc_topk(
                        q_f32.ctypes.data, d_f16.view(np.uint16).ctypes.data, doc_offsets.ctypes.data,
                        n_q, n_docs, dim, top_k, nt, out_i.ctypes.data, out_s.ctypes.data,
                    )
                elif arm == "cand_f16":
                    lib.e1v3_pruned_i8cap_fp16_doc_topk(
                        q_f32.ctypes.data, q_i8.ctypes.data, q_sc_unit.ctypes.data, q_quant_err.ctypes.data, q_f32_norm.ctypes.data,
                        cap_i8.ctypes.data, cap_sc_unit.ctypes.data, cap_cos_f16.ctypes.data, cap_sin2_f16.ctypes.data,
                        doc_cap_offsets.ctypes.data, cap_sub_offsets.ctypes.data,
                        d_f16.view(np.uint16).ctypes.data, ell_f16,
                        n_q, n_docs, n_caps, dim, top_k, nt, out_i.ctypes.data, out_s.ctypes.data, st.ctypes.data,
                    )

    for _ in range(2):
        run_once()
    t0 = time.perf_counter()
    for _ in range(reps):
        run_once()
    dt_ms = (time.perf_counter() - t0) * 1e3 / float(reps)
    swap1 = read_host_swap_used_mib()
    la1 = os.getloadavg()[0]
    mem = get_unified_memory_footprint()
    print(json.dumps({
        "arm": arm,
        "ms": round(dt_ms, 4),
        "ms_per_q": round(dt_ms / max(1, n_q), 4),
        "checksum": hashlib.sha256(np.ascontiguousarray(out_i, dtype=np.int32).tobytes()).hexdigest(),
        "loadavg_start": round(la0, 2),
        "loadavg_end": round(la1, 2),
        "peak_footprint_gb": round(float(mem["peak_footprint_gb"]), 4),
        "swap_delta_mib": round(swap1 - swap0, 2),
    }))
    return 0


def _run_fresh_abba_pair(
    py_exe: str,
    script: Path,
    dylib: Path,
    bundle_npz: Path,
    *,
    arm_a: str,
    arm_b: str,
    mode: str,
    threads: int,
    reps: int,
    blocks: int = 3,
    t_sigma: str = "inf",
    check_exact_checksum: bool = True,
) -> dict[str, Any]:
    a_vals, b_vals = [], []
    a_cs, b_cs = set(), set()
    max_swap = -1e9
    max_la = 0.0
    for _blk in range(blocks):
        for arm in (arm_a, arm_b, arm_b, arm_a):
            cmd = [
                py_exe, str(script), "--worker",
                "--dylib", str(dylib),
                "--bundle-npz", str(bundle_npz),
                "--arm", arm,
                "--mode", mode,
                "--threads", str(threads),
                "--reps", str(reps),
                "--t-sigma", str(t_sigma),
            ]
            out = subprocess.check_output(cmd, text=True).strip()
            rec = json.loads(out.splitlines()[-1])
            max_swap = max(max_swap, float(rec["swap_delta_mib"]))
            max_la = max(max_la, float(rec["loadavg_start"]), float(rec["loadavg_end"]))
            assert float(rec["swap_delta_mib"]) <= 0.0, f"Swap grew on arm {arm}: {rec}"
            if arm == arm_a:
                a_vals.append(float(rec["ms"]))
                a_cs.add(str(rec["checksum"]))
            else:
                b_vals.append(float(rec["ms"]))
                b_cs.add(str(rec["checksum"]))

    if check_exact_checksum:
        assert a_cs == b_cs and len(a_cs) == 1, f"Exact top-10 checksum mismatch: {arm_a}={a_cs} vs {arm_b}={b_cs}"
    med_a = statistics.median(a_vals)
    med_b = statistics.median(b_vals)
    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "mode": mode,
        "threads": threads,
        "blocks": blocks,
        "subprocesses": blocks * 4,
        "med_a_ms": round(med_a, 4),
        "med_b_ms": round(med_b, 4),
        "speedup_a_over_b": round(med_a / max(med_b, 1e-6), 3),
        "a_arms_ms": [round(x, 3) for x in a_vals],
        "b_arms_ms": [round(x, 3) for x in b_vals],
        "exact_checksum_match": bool(a_cs == b_cs),
        "max_swap_delta_mib": round(max_swap, 2),
        "max_loadavg_1m": round(max_la, 2),
    }


def _wait_uncontended(max_load: float, max_wait_s: int) -> tuple[float, bool]:
    t0 = time.perf_counter()
    while True:
        la = os.getloadavg()[0]
        if la < max_load:
            return round(la, 2), True
        if time.perf_counter() - t0 >= max_wait_s:
            return round(la, 2), False
        time.sleep(10)


def main() -> int:
    ap = argparse.ArgumentParser(description="NEON v3 Exact Cap + Compiled RaBitQ/SiftMax ABBA Benchmark.")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--self-test-only", action="store_true")
    ap.add_argument("--dylib", type=Path, default=None)
    ap.add_argument("--bundle-npz", type=Path, default=None)
    ap.add_argument("--arm", type=str, default="")
    ap.add_argument("--mode", type=str, default="batch")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--t-sigma", type=str, default="inf")
    ap.add_argument("--e1-dir", type=Path, default=None)
    ap.add_argument("--embs-dir", type=Path, default=None)
    ap.add_argument("--jensen-audit-only", action="store_true", help="Compute and write artifact/receipts/jensen_bias_audit.json for multi-token ColBERT suites.")
    ap.add_argument("--jensen-out", type=Path, default=RECEIPTS / "jensen_bias_audit.json")
    ap.add_argument("--max-loadavg", type=float, default=2.5)
    ap.add_argument("--max-wait-s", type=int, default=180)
    ap.add_argument("--out", type=Path, default=RECEIPTS / "wave2a_neon_v3_and_siftmax_abba.json")
    args = ap.parse_args()

    if args.worker:
        return _worker_main(args)

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        dylib = compile_v3_dylib(td_path / "libmaxsim_cap_neon_v3.dylib")
        lib = load_v3_lib(dylib)
        self_test = run_cpp_self_tests(lib)
        print(f"[NEON v3 self-tests] PASS: {json.dumps(self_test)}", flush=True)
        if args.self_test_only:
            return 0

        if args.jensen_audit_only:
            assert args.embs_dir is not None, "--embs-dir is required for --jensen-audit-only"
            embs_dir = args.embs_dir.resolve()
            j_res: dict[str, Any] = {}
            for enc_lbl, fname in [("colbertv2_NanoSciFact", "w2a_colbertv2.npz"), ("moderncolbert_NanoSciFact", "w2a_moderncolbert.npz")]:
                p = embs_dir / fname
                assert p.exists(), f"Missing {p}"
                ez = np.load(p)
                sb = build_rabitq_siftmax_bundle(
                    ez["NanoSciFact__q_vecs"],
                    ez["NanoSciFact__q_offsets"],
                    ez["NanoSciFact__d_vecs"],
                    ez["NanoSciFact__d_offsets"],
                )
                n_q = int(sb["n_q"])
                n_docs = int(sb["n_docs"])
                dim = int(sb["dim"])
                # Reconstruct exact 4-bit quantized Qrot matching C++ rabitq_4bq_ip_neon bit-for-bit!
                q_u4 = np.zeros((sb["q_f32"].shape[0], dim), dtype=np.float32)
                for b_bit in range(4):
                    unp = np.unpackbits(sb["q_planes"][:, b_bit, :], axis=1, bitorder="little")[:, :dim]
                    q_u4 += (1 << b_bit) * unp.astype(np.float32)
                d_bits01 = np.unpackbits(sb["d_bits"], axis=1, bitorder="little")[:, :dim].astype(np.float32)
                d_f16_f32 = sb["d_f16"].astype(np.float32)
                q_offs = sb["q_offsets"]
                d_offs = sb["doc_offsets"]
                d_starts = d_offs[:-1].astype(np.int64)
                nonempty = (d_offs[1:] > d_offs[:-1])

                # Compute exact FP16 MaxSim & RaBitQ 4-bit Stage-1 MaxSim estimates across all (q, d)
                all_diffs = []
                top10_diffs = []
                top10_est_ranks = []
                top10_preserved_at_t0 = 0
                for qi in range(n_q):
                    qt0, qt1 = int(q_offs[qi]), int(q_offs[qi + 1])
                    # Exact FP16 doc scores [n_docs]
                    ex_tok = sb["q_f32"][qt0:qt1] @ d_f16_f32.T  # [n_qt, N_vecs]
                    ex_doc = np.sum(np.maximum.reduceat(ex_tok, d_starts, axis=1), axis=0)
                    ex_doc = np.where(nonempty, ex_doc, -1e30)
                    # Stage-1 RaBitQ 4-bit doc estimates [n_docs] (exact C++ formula at t_sigma=0)
                    ip4 = q_u4[qt0:qt1] @ d_bits01.T  # exact integer popcount sum!
                    q_dot_b = (
                        sb["q_min"][qt0:qt1, None] * sb["d_pop_sign"][None, :]
                        + sb["q_delta"][qt0:qt1, None] * (2.0 * ip4 - sb["q_sum_u"][qt0:qt1, None])
                    )
                    est_tok = sb["q_const"][qt0:qt1, None] + sb["d_bias"][None, :] + sb["d_scale"][None, :] * q_dot_b
                    est_doc = np.sum(np.maximum.reduceat(est_tok, d_starts, axis=1), axis=0)
                    est_doc = np.where(nonempty, est_doc, -1e30)

                    valid_idx = np.where(nonempty)[0]
                    diffs = (est_doc[valid_idx] - ex_doc[valid_idx]).astype(np.float64)
                    all_diffs.append(diffs)
                    true_top10 = np.argsort(-ex_doc)[:10]
                    tau10 = float(ex_doc[true_top10[-1]])
                    top10_diffs.append((est_doc[true_top10] - ex_doc[true_top10]).astype(np.float64))
                    # Stage-1 rank of each true top-10 doc & whether est_doc >= tau10 (unpruned at t=0!)
                    order_est = np.argsort(-est_doc)
                    ranks = np.empty(n_docs, dtype=np.int32)
                    ranks[order_est] = np.arange(1, n_docs + 1)
                    top10_est_ranks.extend(ranks[true_top10].tolist())
                    top10_preserved_at_t0 += int(np.sum(est_doc[true_top10] >= tau10))

                ad = np.concatenate(all_diffs)
                td = np.concatenate(top10_diffs)
                j_res[enc_lbl] = {
                    "n_queries": n_q,
                    "n_docs": n_docs,
                    "dim": dim,
                    "mean_q_toks": round(float(np.mean(np.diff(q_offs))), 2),
                    "mean_d_toks": round(float(np.mean(np.diff(d_offs))), 2),
                    "all_docs_est_minus_exact": {
                        "mean": round(float(np.mean(ad)), 4),
                        "median": round(float(np.median(ad)), 4),
                        "p10": round(float(np.percentile(ad, 10)), 4),
                        "p90": round(float(np.percentile(ad, 90)), 4),
                        "frac_positive": round(float(np.mean(ad > 0.0)), 6),
                    },
                    "true_top10_est_minus_exact": {
                        "n_pairs": int(td.size),
                        "mean": round(float(np.mean(td)), 4),
                        "median": round(float(np.median(td)), 4),
                        "p10": round(float(np.percentile(td, 10)), 4),
                        "p90": round(float(np.percentile(td, 90)), 4),
                        "min": round(float(np.min(td)), 4),
                        "n_negative": int(np.sum(td < 0.0)),
                        "n_above_exact_tau10_at_t0": int(top10_preserved_at_t0),
                        "max_stage1_rank_of_true_top10": int(max(top10_est_ranks)),
                    },
                }
            audit_payload = {
                "paper": "07-bit-depth-beats-cardinality",
                "mode": "jensen_upward_bias_rabitq_4bq_diagnostic",
                "fwht_seed": 2026,
                "suites": j_res,
            }
            args.jensen_out.parent.mkdir(parents=True, exist_ok=True)
            args.jensen_out.write_text(json.dumps(audit_payload, indent=2) + "\n", encoding="utf-8")
            print(f"[Jensen bias audit] Wrote {args.jensen_out.name}:\n{json.dumps(audit_payload, indent=2)}", flush=True)
            return 0

        assert args.e1_dir is not None, "--e1-dir is required for full benchmark"
        e1_dir = args.e1_dir.resolve()
        pplx = np.load(e1_dir / "emb_cache_pplx.npz")

        lb2_2k_offs = group_offsets(pplx["lb2_chunk4k_offsets"], pplx["lb2_contract_offsets"], 8)
        lb2_D = pplx["lb2_sub_vecs"]
        lb2_4k_offs = pplx["lb2_chunk4k_offsets"].astype(np.int64)
        lb2_Q = pplx["lb2_q_vecs"]
        lb2_q64 = lb2_Q[np.linspace(0, lb2_Q.shape[0] - 1, 64, dtype=int)]
        sf_D, sf_offs, sf_Q = pplx["sf_sub_vecs"], pplx["sf_doc_offsets"].astype(np.int64), pplx["sf_q_vecs"]

        # Pre-flight uncontended check
        la_pre, is_uncontended = _wait_uncontended(args.max_loadavg, args.max_wait_s)
        print(f"[pre-flight] loadavg[0]={la_pre} (target < {args.max_loadavg}, uncontended={is_uncontended})", flush=True)

        # --- Part A: Exact Spherical-Cap v3 Fresh-Process Paired ABBA ---
        print("\n=== Part A: Exact Spherical-Cap v3 Fresh-Process Paired ABBA (3x4=12 procs/cell) ===", flush=True)
        cap_cases = [
            ("LB2_2K_1cap", lb2_D, lb2_2k_offs, lb2_q64, lb2_Q, 999.0, 1),
            ("LB2_2K_adaptK2", lb2_D, lb2_2k_offs, lb2_q64, lb2_Q, 14.0, 2),
            ("LB2_4K_adaptK4", lb2_D, lb2_4k_offs, lb2_q64, lb2_Q, 11.0, 4),
            ("NanoSciFact_adaptK4", sf_D, sf_offs, sf_Q, sf_Q, 14.0, 4),
        ]
        def _compute_med_angular_budget_deg(Q_arr: np.ndarray, D_arr: np.ndarray, offs_arr: np.ndarray) -> float:
            Q_u = _l2_norm(Q_arr).astype(np.float32)
            D_u = _l2_norm(D_arr).astype(np.float32)
            n_d = len(offs_arr) - 1
            centroids = np.empty((n_d, D_u.shape[1]), dtype=np.float32)
            for di in range(n_d):
                a, b = int(offs_arr[di]), int(offs_arr[di + 1])
                if a < b:
                    c = np.mean(D_u[a:b], axis=0)
                    cn = float(np.linalg.norm(c))
                    centroids[di] = c / cn if cn > 1e-12 else D_u[a]
                else:
                    centroids[di] = 0.0
            d_starts = offs_arr[:-1].astype(np.int64)
            doc_scores = np.maximum.reduceat(Q_u @ D_u.T, d_starts, axis=1)
            cent_scores = Q_u @ centroids.T
            k_idx = min(9, n_d - 1)
            tau10 = np.partition(-doc_scores, k_idx, axis=1)[:, k_idx] * -1.0
            med_c = np.median(cent_scores, axis=1)
            th10 = np.degrees(np.arccos(np.clip(tau10, -1.0, 1.0)))
            th_med = np.degrees(np.arccos(np.clip(med_c, -1.0, 1.0)))
            return round(float(np.mean(th_med - th10)), 3)

        cap_abba_results: dict[str, Any] = {}
        script_path = Path(__file__).resolve()
        for cname, D_arr, offs_arr, q_stream, q_batch, a_th, max_k in cap_cases:
            idx = build_exact_cap_index(D_arr, offs_arr, alpha_thresh_deg=a_th, max_k=max_k)
            med_budget_deg = _compute_med_angular_budget_deg(q_batch, D_arr, offs_arr)
            gate_allow = bool(lib.e1v3_should_use_cap_pruning(1, float(D_arr.shape[0]) / idx["n_docs"], idx["med_alpha_mesc_deg"], med_budget_deg))
            q_st_p = prepare_cap_queries(q_stream)
            q_ba_p = prepare_cap_queries(q_batch)

            b_stream = td_path / f"{cname}_stream.npz"
            b_batch = td_path / f"{cname}_batch.npz"
            np.savez(b_stream, **idx, **q_st_p)
            np.savez(b_batch, **idx, **q_ba_p)

            res_c: dict[str, Any] = {
                "n_docs": idx["n_docs"],
                "n_caps": idx["n_caps"],
                "med_alpha_mesc_deg": idx["med_alpha_mesc_deg"],
                "med_budget_deg": med_budget_deg,
                "v3_auto_gate_enabled": gate_allow,
                "arms": {},
            }
            for mode_lbl, bpath, mode_arg, nt, reps in [
                ("Q1_T1", b_stream, "q1_stream", 1, 5),
                ("Q1_T8", b_stream, "q1_stream", 8, 5),
                ("Batch_T8", b_batch, "batch", 8, 5),
            ]:
                ab_prod = _run_fresh_abba_pair(
                    sys.executable, script_path, dylib, bpath,
                    arm_a="prod_i8", arm_b="cand_i8", mode=mode_arg, threads=nt, reps=reps,
                )
                ab_base_i8 = _run_fresh_abba_pair(
                    sys.executable, script_path, dylib, bpath,
                    arm_a="base_i8", arm_b="cand_i8", mode=mode_arg, threads=nt, reps=reps,
                )
                ab_base_f16 = _run_fresh_abba_pair(
                    sys.executable, script_path, dylib, bpath,
                    arm_a="base_f16", arm_b="cand_f16", mode=mode_arg, threads=nt, reps=reps,
                )
                res_c["arms"][mode_lbl] = {
                    "i8cap_vs_prod_i8": ab_prod,
                    "i8cap_vs_matched_base_i8": ab_base_i8,
                    "i8cap_vs_matched_base_fp16": ab_base_f16,
                }
                print(
                    f"  {cname:20s} {mode_lbl:8s} | vs prod_i8={ab_prod['speedup_a_over_b']:5.2f}x | "
                    f"vs base_i8={ab_base_i8['speedup_a_over_b']:5.2f}x | vs base_f16={ab_base_f16['speedup_a_over_b']:5.2f}x "
                    f"| la<={max(ab_prod['max_loadavg_1m'], ab_base_f16['max_loadavg_1m']):.2f}",
                    flush=True,
                )
            cap_abba_results[cname] = res_c

        # --- Part B: Compiled C++ NEON Probabilistic RaBitQ / SiftMax Frontier Sweep + Paired ABBA ---
        print("\n=== Part B: Compiled C++ NEON RaBitQ/SiftMax Frontier (Q_toks=1 & Multi-Token ColBERT) ===", flush=True)
        siftmax_suites: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = [
            ("pplx_LB2_2K", lb2_q64, np.arange(len(lb2_q64) + 1, dtype=np.int32), lb2_D, lb2_2k_offs),
            ("pplx_LB2_4K", lb2_q64, np.arange(len(lb2_q64) + 1, dtype=np.int32), lb2_D, lb2_4k_offs),
            ("pplx_NanoSciFact", sf_Q, np.arange(len(sf_Q) + 1, dtype=np.int32), sf_D, sf_offs),
        ]
        if args.embs_dir is not None:
            embs_dir = args.embs_dir.resolve()
            for enc_lbl, fname in [("colbertv2_NanoSciFact", "w2a_colbertv2.npz"), ("moderncolbert_NanoSciFact", "w2a_moderncolbert.npz")]:
                ep = embs_dir / fname
                if ep.exists():
                    ez = np.load(ep)
                    siftmax_suites.append((
                        enc_lbl,
                        ez["NanoSciFact__q_vecs"],
                        ez["NanoSciFact__q_offsets"],
                        ez["NanoSciFact__d_vecs"],
                        ez["NanoSciFact__d_offsets"],
                    ))

        siftmax_results: dict[str, Any] = {}
        for sname, qv, qo, dv, do in siftmax_suites:
            sb = build_rabitq_siftmax_bundle(qv, qo, dv, do)
            sw_t1 = run_siftmax_sweep(lib, sb, n_threads=1, reps=3)
            sw_t8 = run_siftmax_sweep(lib, sb, n_threads=8, reps=3)

            # Fresh-process paired ABBA at fastest >=0.90, >=0.95, >=0.99 & 1.00 Recall@10 points (deduped by t_sigma)
            sb_path = td_path / f"siftmax_{sname}.npz"
            np.savez(sb_path, **sb)
            abba_pts: dict[str, Any] = {}
            abba_cache: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
            for tgt_lbl in ("recall_0.90", "recall_0.95", "recall_0.99", "recall_1.00"):
                pt = sw_t1["pareto_targets"].get(tgt_lbl)
                if pt is None:
                    continue
                tv_str = str(pt["t_sigma"])
                if tv_str not in abba_cache:
                    abba_t1 = _run_fresh_abba_pair(
                        sys.executable, script_path, dylib, sb_path,
                        arm_a="base_f16_mt", arm_b=f"siftmax_t_{tv_str}", mode="batch",
                        threads=1, reps=3, t_sigma=tv_str, check_exact_checksum=(tv_str == "inf"),
                    )
                    abba_t8 = _run_fresh_abba_pair(
                        sys.executable, script_path, dylib, sb_path,
                        arm_a="base_f16_mt", arm_b=f"siftmax_t_{tv_str}", mode="batch",
                        threads=8, reps=3, t_sigma=tv_str, check_exact_checksum=(tv_str == "inf"),
                    )
                    abba_cache[tv_str] = (abba_t1, abba_t8)
                abba_t1, abba_t8 = abba_cache[tv_str]
                abba_pts[tgt_lbl] = {
                    "t_sigma": pt["t_sigma"],
                    "recall@10": pt["recall@10"],
                    "doc_prune_rate": pt["doc_prune_rate"],
                    "fresh_abba_T1": abba_t1,
                    "fresh_abba_T8": abba_t8,
                }

            siftmax_results[sname] = {
                "sweep_T1": sw_t1,
                "sweep_T8": sw_t8,
                "fresh_abba_targets": abba_pts,
            }
            p90 = abba_pts.get("recall_0.90")
            p95 = abba_pts.get("recall_0.95")
            p99 = abba_pts.get("recall_0.99")
            p100 = abba_pts.get("recall_1.00")
            print(
                f"  {sname:26s} (D={sb['dim']:4d}, qt={sw_t1['mean_q_toks']:4.1f}) | "
                f"R>=0.90: t={p90['t_sigma'] if p90 else '-'} T1={p90['fresh_abba_T1']['speedup_a_over_b'] if p90 else 0:.2f}x | "
                f"R>=0.95: t={p95['t_sigma'] if p95 else '-'} T1={p95['fresh_abba_T1']['speedup_a_over_b'] if p95 else 0:.2f}x T8={p95['fresh_abba_T8']['speedup_a_over_b'] if p95 else 0:.2f}x | "
                f"R>=0.99: t={p99['t_sigma'] if p99 else '-'} T1={p99['fresh_abba_T1']['speedup_a_over_b'] if p99 else 0:.2f}x T8={p99['fresh_abba_T8']['speedup_a_over_b'] if p99 else 0:.2f}x | "
                f"Emp100: t={p100['t_sigma'] if p100 else '-'} T1={p100['fresh_abba_T1']['speedup_a_over_b'] if p100 else 0:.2f}x",
                flush=True,
            )

    payload = {
        "paper": "07-bit-depth-beats-cardinality",
        "wave": "2A",
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "preflight_loadavg_1m": la_pre,
        "preflight_uncontended": is_uncontended,
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "cpp_self_tests": self_test,
        "exact_cap_v3_abba": cap_abba_results,
        "rabitq_siftmax_frontier": siftmax_results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE in {payload['total_wall_s']}s! Wrote artifact/receipts/{args.out.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

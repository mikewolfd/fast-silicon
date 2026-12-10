"""Batched B > 1 `SketchKVCache` / `SketchKVCacheD512`, split prefix/suffix calibration,
inline 32-pair RoPE ALU fusion, and Stage-2 quantized/v_only gather tests (`fs-qmbh`).
"""

from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Iterator

import mlx.core as mx
import numpy as np
import pytest

from fast_shared import kv_sketch as ks


def _gpu_ok() -> bool:
    return bool(mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu)


@contextmanager
def _cpu_device_scope() -> Iterator[None]:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _apply_rope_3d(k_pre: np.ndarray, pos: np.ndarray, profile: ks.RoPEProfile) -> np.ndarray:
    """Apply exact `profile` RoPE to `[H_kv, T, D]` keys at positions `pos[T]`."""
    out = k_pre.astype(np.float32, copy=True)
    inv = profile.inv_freq_f64()
    ang = pos.astype(np.float64)[:, None] * inv[None, :]
    c = np.cos(ang).astype(np.float32)[None, :, :]
    s = np.sin(ang).astype(np.float32)[None, :, :]
    half = profile.n_pairs
    x0 = out[:, :, :half].copy()
    x1 = out[:, :, half : 2 * half].copy()
    out[:, :, :half] = x0 * c - x1 * s
    out[:, :, half : 2 * half] = x1 * c + x0 * s
    return out


def _ref_batched_sparse_sdpa_np(
    q: np.ndarray,
    k_4d: np.ndarray,
    v_4d: np.ndarray,
    surv: np.ndarray,
    slot_ids: list[int],
    *,
    layout: str,
    scale: float,
    k_pre: np.ndarray | None = None,
    v_pre: np.ndarray | None = None,
) -> np.ndarray:
    b_act, h_q, d = q.shape
    h_kv = k_4d.shape[2] if layout == "th" else k_4d.shape[1]
    gqa = h_q // h_kv
    l_pre = 0 if k_pre is None else (k_pre.shape[1] if layout == "th" else k_pre.shape[2])
    out = np.zeros((b_act, h_q, d), dtype=np.float64)
    for bi in range(b_act):
        s_id = slot_ids[bi]
        for qh in range(h_q):
            kvh = qh // gqa
            sh = 0 if surv.shape[1] == 1 else (qh if surv.shape[1] == h_q else kvh)
            valid = [int(t) for t in surv[bi, sh] if int(t) >= 0]
            if not valid:
                continue
            ks_list = []
            vs_list = []
            for tok in valid:
                if k_pre is not None and v_pre is not None and tok < l_pre:
                    if layout == "th":
                        ks_list.append(k_pre[0, tok, kvh, :].astype(np.float64))
                        vs_list.append(v_pre[0, tok, kvh, :].astype(np.float64))
                    else:
                        ks_list.append(k_pre[0, kvh, tok, :].astype(np.float64))
                        vs_list.append(v_pre[0, kvh, tok, :].astype(np.float64))
                else:
                    st = tok - l_pre
                    if layout == "th":
                        ks_list.append(k_4d[s_id, st, kvh, :].astype(np.float64))
                        vs_list.append(v_4d[s_id, st, kvh, :].astype(np.float64))
                    else:
                        ks_list.append(k_4d[s_id, kvh, st, :].astype(np.float64))
                        vs_list.append(v_4d[s_id, kvh, st, :].astype(np.float64))
            ks_v = np.stack(ks_list, axis=0)
            vs_v = np.stack(vs_list, axis=0)
            logits = (ks_v @ q[bi, qh].astype(np.float64)) * scale
            logits -= np.max(logits)
            w = np.exp(logits)
            w /= np.sum(w)
            out[bi, qh] = w @ vs_v
    return out.astype(np.float32)


# ===========================================================================
# 1. Pure-CPU Unit & Invariant Tests (zero Metal GPU work)
# ===========================================================================

def test_householder_o1_projection_identity_and_defl128_cpu() -> None:
    """Verify O(1) rank-1 Householder reflection matches dense `r_eff = r_base @ P_orth` across D=128/256/512."""
    with _cpu_device_scope():
        rng = np.random.default_rng(11)
        for d, m_bits in ((128, 127), (256, 240), (512, 496)):
            h_kv = 2
            r_base = ks.make_orthogonal_projection(h_kv, d, m_bits, seed=42)
            r_pad = np.asarray(ks.pad_r_base_f16(r_base).astype(mx.float32))  # guard: allow-fp32
            for h in range(h_kv):
                for sign_e0 in (-1.0, 1.0):
                    e0 = rng.standard_normal(d).astype(np.float32)
                    e0[0] = sign_e0 * (abs(float(e0[0])) + 0.1)
                    e0 /= np.linalg.norm(e0)
                    p_orth = ks.make_householder_basis(e0)
                    r_eff = (r_base[h] @ p_orth).astype(np.float32)
                    x = rng.standard_normal(d).astype(np.float32)
                    t0 = -1.0 if e0[0] >= 0.0 else 1.0
                    alpha = (float(np.dot(e0, x)) - t0 * float(x[0])) / (1.0 + abs(float(e0[0])))
                    x_refl = x - alpha * e0
                    x_refl[0] = 0.0
                    y_fast = r_pad[h] @ x_refl
                    y_dense = r_eff @ x
                    assert float(np.max(np.abs(y_fast - y_dense))) < 5e-3

        # Verify D=128 calibration & packing handles both normal and cal_n=1 degenerate input without NaN
        k_pre = rng.standard_normal((2, 64, 128)).astype(np.float32)
        r_base128 = ks.make_orthogonal_projection(2, 128, 127, seed=7)
        cal = ks.calibrate_causal_defl128(k_pre, k_pre * 0.5, r_base=r_base128)
        u64 = ks.encode_keys_defl128_32b_np(k_pre * 0.5, cal["mus"], cal["e0s"], cal["r_eff"], cal["s_heads"])
        assert u64.shape == (2, 64, 4) and u64.dtype == np.uint64
        cal1 = ks.calibrate_causal_defl128(k_pre[:, :1, :], k_pre[:, :1, :] * 0.0, r_base=r_base128)
        assert np.all(np.isfinite(cal1["s_heads"])) and np.all(cal1["s_heads"] > 0.0)


def test_batched_4d_layout_ragged_and_slot_lifecycle_cpu() -> None:
    """Pure-CPU lifecycle test: 4D layouts, ragged lengths, slot_idx, rewind_slot, reset_slot, & shortlist."""
    with _cpu_device_scope():
        rng = np.random.default_rng(22)
        ragged_lens = [0, 1, 17, 128, 700, 900]
        b_sz = len(ragged_lens)
        h_kv, h_q = 2, 8

        for head_dim, cache_cls in ((256, ks.SketchKVCache), (128, ks.SketchKVCache), (512, ks.SketchKVCacheD512)):
            if cache_cls is ks.SketchKVCacheD512:
                cache = cache_cls(n_kv_heads=h_kv, batch_size=b_sz, chunk_step=256, k_total=512, n_sinks=16, n_local=64)
            else:
                cache = cache_cls(
                    n_kv_heads=h_kv, head_dim=head_dim, batch_size=b_sz, chunk_step=256, k_total=512, n_sinks=16, n_local=64
                )
            q_3d = rng.standard_normal((b_sz, h_q, head_dim)).astype(np.float32)
            q_3d /= np.linalg.norm(q_3d, axis=-1, keepdims=True)
            planted = {4: 333, 5: 612}

            for s, seq_len in enumerate(ragged_lens):
                if seq_len == 0:
                    continue
                k_np = rng.standard_normal((h_kv, seq_len, head_dim)).astype(np.float32) * 0.25
                if s in planted:
                    for h in range(h_kv):
                        k_np[h, planted[s], :] += 10.0 * q_3d[s, h * (h_q // h_kv)]
                cache.append_slot_mx(s, mx.array(k_np, dtype=mx.bfloat16))

            np.testing.assert_array_equal(cache.slot_lengths, np.array(ragged_lens, dtype=np.int32))
            surv_mx = cache.shortlist(mx.array(q_3d, dtype=mx.bfloat16), k_total=512)
            surv = np.asarray(surv_mx)
            assert surv.shape == (b_sz, h_kv, 512)

            for s, seq_len in enumerate(ragged_lens):
                for h in range(h_kv):
                    row = surv[s, h].tolist()
                    valid = [x for x in row if x >= 0]
                    assert len(valid) == len(set(valid)), f"Duplicate indices in slot {s} head {h}"
                    assert all(0 <= x < seq_len for x in valid), f"Out-of-range index in slot {s} (L={seq_len})"
                    if seq_len <= 512:
                        assert valid == list(range(seq_len))
                        assert row[seq_len:] == [-1] * (512 - seq_len)
                    else:
                        assert len(valid) == 512
                        assert planted[s] in set(valid), f"Planted needle missed for D={head_dim} slot={s} h={h}"

            # Shuffled slot_idx subset query
            sub_slots = [5, 0, 2, 4]
            q_sub = mx.array(q_3d[sub_slots], dtype=mx.bfloat16)
            surv_sub = np.asarray(cache.shortlist(q_sub, k_total=512, slot_idx=sub_slots))
            assert surv_sub.shape == (4, h_kv, 512)
            assert np.all(surv_sub[1] == -1)  # slot 0 has L=0
            assert np.array_equal(surv_sub[2, 0, :17], np.arange(17, dtype=np.int32))
            assert np.all(surv_sub[2, 0, 17:] == -1)

            # Rewind & reset slot
            cache.rewind_slot(5, 650)
            assert int(cache.slot_lengths[5]) == 650
            cache.reset_slot(4)
            assert int(cache.slot_lengths[4]) == 0
            assert not bool(cache.slot_calibrated[4])


def test_split_prefix_suffix_o1_ram_and_zero_drift_branching_cpu() -> None:
    """Verify O(1) shared-prefix RAM, independent suffix calibration, and 0-drift prefix branching on CPU."""
    with _cpu_device_scope():
        rng = np.random.default_rng(33)
        h_kv, h_q, d, l_pre, l_suf = 2, 8, 256, 256, 640
        k_pre = rng.standard_normal((h_kv, l_pre, d)).astype(np.float32) * 0.15
        k_pre_mx = mx.array(k_pre, dtype=mx.float16)

        # 1. Shared-prefix RAM is strictly O(1) across B=1 vs B=16
        c1 = ks.SketchKVCache(n_kv_heads=h_kv, head_dim=d, batch_size=1, k_total=512, n_sinks=16, n_local=64)
        c16 = ks.SketchKVCache(n_kv_heads=h_kv, head_dim=d, batch_size=16, k_total=512, n_sinks=16, n_local=64)
        c1.attach_shared_prefix(k_pre_mx)
        c16.attach_shared_prefix(k_pre_mx)
        assert c1.shared_prefix_len == l_pre and c16.shared_prefix_len == l_pre
        assert c1.shared_prefix_nbytes() == c16.shared_prefix_nbytes() == h_kv * l_pre * d * 2

        # 2. Divergent OOD suffixes calibrate independently (different s_heads & mus per slot!)
        k_suf0 = rng.standard_normal((h_kv, l_suf, d)).astype(np.float32) * 0.2 + 1.0
        k_suf1 = rng.standard_normal((h_kv, l_suf, d)).astype(np.float32) * 4.0 - 8.0
        c_pair = ks.SketchKVCache(n_kv_heads=h_kv, head_dim=d, batch_size=2, k_total=512, n_sinks=16, n_local=64)
        c_pair.attach_shared_prefix(k_pre_mx)
        c_pair.append_batch_mx(mx.array(np.stack([k_suf0, k_suf1], axis=0), dtype=mx.bfloat16))
        assert float(c_pair._s_heads_all_np[1].mean()) > 5.0 * float(c_pair._s_heads_all_np[0].mean())

        # 3. Exact 0-drift prefix branching from sketched B=1 prefix cache
        pre_sk = ks.SketchKVCache(n_kv_heads=h_kv, head_dim=d, batch_size=1, k_total=512, n_sinks=16, n_local=64)
        pre_sk.append_prefill_mx(mx.array(k_pre, dtype=mx.bfloat16))
        assert pre_sk._keys_u64 is not None
        pre_bits_before = np.asarray(pre_sk._keys_u64[:, :l_pre, :]).copy()
        branch = ks.SketchKVCache(n_kv_heads=h_kv, head_dim=d, batch_size=2, k_total=512, n_sinks=16, n_local=64)
        branch.attach_shared_prefix(pre_sk)
        assert branch.shared_prefix_nbytes() == h_kv * l_pre * 32
        branch.append_batch_mx(mx.array(np.stack([k_suf0, k_suf1], axis=0), dtype=mx.bfloat16))
        assert branch._shared_prefix_u64 is not None
        assert np.array_equal(pre_bits_before, np.asarray(branch._shared_prefix_u64[0, :, :l_pre, :]))
        assert np.array_equal(pre_bits_before, np.asarray(pre_sk._keys_u64[:, :l_pre, :]))

        # 4. Same O(1) RAM & split suffix calibration on SketchKVCacheD512
        k_pre512 = rng.standard_normal((h_kv, l_pre, 512)).astype(np.float32) * 0.15
        d512_1 = ks.SketchKVCacheD512(n_kv_heads=h_kv, batch_size=1, k_total=512, n_sinks=16, n_local=64)
        d512_8 = ks.SketchKVCacheD512(n_kv_heads=h_kv, batch_size=8, k_total=512, n_sinks=16, n_local=64)
        d512_1.attach_shared_prefix(mx.array(k_pre512, dtype=mx.float16))
        d512_8.attach_shared_prefix(mx.array(k_pre512, dtype=mx.float16))
        assert d512_1.shared_prefix_nbytes() == d512_8.shared_prefix_nbytes() == h_kv * l_pre * 512 * 2


def test_b1_backward_compatibility_and_guards_cpu() -> None:
    """Verify B==1 ABI attributes, 3D buffer shapes, and validation guards remain intact."""
    with _cpu_device_scope():
        with pytest.raises(ValueError, match="batch_size must be >= 1"):
            ks.SketchKVCache(n_kv_heads=2, batch_size=0)
        with pytest.raises(ValueError, match="batch_size must be >= 1"):
            ks.SketchKVCacheD512(n_kv_heads=2, batch_size=0)
        with pytest.raises(NotImplementedError):
            ks.SketchKVCache(n_kv_heads=2, head_dim=64)
        with pytest.raises(ValueError, match="k_total >= 512"):
            ks.SketchKVCacheD512(n_kv_heads=2, k_total=256)

        rng = np.random.default_rng(44)
        c256 = ks.SketchKVCache(n_kv_heads=2, head_dim=256, batch_size=1, chunk_step=128)
        c256.append_prefill_mx(mx.array(rng.standard_normal((2, 64, 256)).astype(np.float32), dtype=mx.bfloat16))
        assert c256._keys_u64 is not None and c256._keys_u64.ndim == 3
        assert c256.keys_u64_4d is not None and c256.keys_u64_4d.shape == (1, 2, 128, 4)
        assert c256.offset == 64 and c256.calibrated
        assert c256.c_pre_np is not None and c256.c_pre_np.shape == (2, 256)
        assert c256.r_eff_f16_mx is not None and c256.r_eff_f16_mx.shape == (2, 240, 256)


# ===========================================================================
# 2. Live Metal GPU Parity, Tiny <=4 KiB, Inline RoPE, & Heterogeneous Recall
# ===========================================================================

@pytest.mark.skipif(not _gpu_ok(), reason="Requires Apple Silicon Metal GPU")
@pytest.mark.parametrize("head_dim", [256, 128, 512])
def test_batched_vs_b1_exact_parity_ragged_lengths_metal(
    monkeypatch: pytest.MonkeyPatch, head_dim: int
) -> None:
    """Verify exact B>1 batched vs B==1 per-slot bit & shortlist parity across ragged lengths (0,1,17,128,2048,4096)."""
    rng = np.random.default_rng(1000 + head_dim)
    ragged_lens = [0, 1, 17, 128, 2048, 4096]
    b_sz = len(ragged_lens)
    h_kv, h_q = 2, 8
    k_total = 512

    if head_dim == 512:
        c_batch = ks.SketchKVCacheD512(n_kv_heads=h_kv, batch_size=b_sz, k_total=k_total, chunk_step=512)
        c_singles = [
            ks.SketchKVCacheD512(n_kv_heads=h_kv, batch_size=1, k_total=k_total, chunk_step=512)
            for _ in range(b_sz)
        ]
    else:
        prof = ks.ROPE_QWEN35_D256 if head_dim == 256 else ks.ROPE_LLAMA31_D128
        c_batch = ks.SketchKVCache(
            n_kv_heads=h_kv, head_dim=head_dim, profile=prof, batch_size=b_sz, k_total=k_total, chunk_step=512
        )
        c_singles = [
            ks.SketchKVCache(
                n_kv_heads=h_kv, head_dim=head_dim, profile=prof, batch_size=1, k_total=k_total, chunk_step=512
            )
            for _ in range(b_sz)
        ]

    q_np = rng.standard_normal((b_sz, h_q, head_dim)).astype(np.float32)
    q_np /= np.linalg.norm(q_np, axis=-1, keepdims=True)
    planted = {4: 917, 5: 2513}

    for s, seq_len in enumerate(ragged_lens):
        if seq_len == 0:
            continue
        k_np = rng.standard_normal((h_kv, seq_len, head_dim)).astype(np.float32) * 0.3
        if s in planted:
            for h in range(h_kv):
                k_np[h, planted[s], :] += 14.0 * q_np[s, h * (h_q // h_kv)]
        k_mx = mx.array(k_np, dtype=mx.bfloat16)
        c_batch.append_slot_mx(s, k_mx)
        c_singles[s].append_mx(k_mx)

    q_mx = mx.array(q_np, dtype=mx.bfloat16)
    surv_batch = c_batch.shortlist(q_mx, k_total=k_total)
    mx.eval(surv_batch)  # guard: allow-eval
    surv_b_np = np.asarray(surv_batch)
    assert surv_b_np.shape == (b_sz, h_kv, k_total)

    # Exact per-slot packed bit parity & shortlist parity vs independent B==1 caches
    for s, seq_len in enumerate(ragged_lens):
        if seq_len == 0:
            assert np.all(surv_b_np[s] == -1)
            continue
        surv_s_mx = c_singles[s].shortlist(q_mx[s], k_total=k_total)
        mx.eval(surv_s_mx)  # guard: allow-eval
        surv_s_np = np.asarray(surv_s_mx)

        if seq_len > k_total:
            if head_dim == 512:
                assert c_batch._keys_u32 is not None and c_singles[s]._keys_u32 is not None
                mx.eval(c_batch._keys_u32, c_singles[s]._keys_u32)  # guard: allow-eval
                assert np.array_equal(
                    np.asarray(c_batch._keys_u32[s, :, :seq_len, :]),
                    np.asarray(c_singles[s]._keys_u32[:, :seq_len, :]),
                ), f"Packed u32 mismatch on D=512 slot={s}"
            else:
                assert c_batch._keys_u64 is not None and c_singles[s]._keys_u64 is not None
                mx.eval(c_batch._keys_u64, c_singles[s]._keys_u64)  # guard: allow-eval
                assert np.array_equal(
                    np.asarray(c_batch._keys_u64[s, :, :seq_len, :]),
                    np.asarray(c_singles[s]._keys_u64[:, :seq_len, :]),
                ), f"Packed u64 mismatch on D={head_dim} slot={s}"

        for h in range(h_kv):
            valid_b = [x for x in surv_b_np[s, h].tolist() if x >= 0]
            valid_s = [x for x in surv_s_np[h].tolist() if x >= 0]
            assert len(valid_b) == len(set(valid_b))
            assert all(0 <= x < seq_len for x in valid_b)
            if seq_len <= k_total:
                assert valid_b == valid_s == list(range(seq_len))
                assert surv_b_np[s, h, seq_len:].tolist() == [-1] * (k_total - seq_len)
            else:
                assert len(valid_b) == k_total
                assert planted[s] in set(valid_b)
                overlap = len(set(valid_b) & set(valid_s)) / float(k_total)
                # B>1 uses O(1)-RAM Householder r_base_pad_f16 while B==1 fast path uses pre-multiplied r_eff_f16;
                # <=1 ULP FP16 rounding at 4-bit quantization boundaries keeps overlap >= 0.990 (typically >=0.994).
                assert overlap >= 0.990, f"D={head_dim} slot={s} h={h} B>1 vs B==1 overlap {overlap:.4f} < 0.990"

    # Verify shuffled slot_idx returns matching rows (exact when L <= k_total; >=0.996 allowing parallel atomic boundary ties)
    perm = [5, 2, 0, 4, 1, 3]
    surv_perm = np.asarray(c_batch.shortlist(mx.array(q_np[perm], dtype=mx.bfloat16), k_total=k_total, slot_idx=perm))
    for i, s in enumerate(perm):
        seq_len = ragged_lens[s]
        for h in range(h_kv):
            if seq_len <= k_total:
                assert surv_perm[i, h].tolist() == surv_b_np[s, h].tolist()
            else:
                set_p = set(surv_perm[i, h].tolist())
                set_b = set(surv_b_np[s, h].tolist())
                assert planted[s] in set_p
                assert len(set_p & set_b) / float(k_total) >= 0.996

    # Verify ZERO np.array() GPU->CPU syncs during calibrated ragged T=1 decode append_batch_mx!
    cal_slots = [4, 5]
    k_step = mx.array(rng.standard_normal((2, h_kv, 1, head_dim)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    mx.eval(k_step)  # guard: allow-eval
    orig_np_array = np.array

    def _forbid_np_array(*args: object, **kwargs: object) -> object:
        raise AssertionError("np.array() must not be called during calibrated GPU batched decode append")

    monkeypatch.setattr(np, "array", _forbid_np_array)
    try:
        c_batch.append_batch_mx(k_step, slot_idx=cal_slots)
    finally:
        monkeypatch.setattr(np, "array", orig_np_array)
    assert int(c_batch.slot_lengths[4]) == 2049 and int(c_batch.slot_lengths[5]) == 4097


@pytest.mark.skipif(not _gpu_ok(), reason="Requires Apple Silicon Metal GPU")
def test_tiny_4kib_constant_promoted_buffers_metal() -> None:
    """Stress EVERY sketch & Stage-2 Metal kernel with tiny <=4 KiB inputs (`B=1, H_kv=1, H_q=4, L=4`)."""
    rng = np.random.default_rng(2026)
    h_kv, h_q, l_tiny = 1, 4, 4

    # 1. D=256 Defl240 tiny <= 4 KiB buffers
    k256 = mx.array(rng.standard_normal((1, h_kv, l_tiny, 256)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
    q256 = mx.array(rng.standard_normal((1, h_q, 256)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
    c256 = ks.SketchKVCache(n_kv_heads=h_kv, head_dim=256, batch_size=1, chunk_step=4, n_sinks=0, n_local=0, k_total=2)
    c256.append_batch_mx(k256)
    assert c256.keys_u64_4d is not None and c256.keys_u64_4d.nbytes <= 4096
    surv256 = c256.shortlist(q256, k_total=2)
    assert c256._c_pre_all_mx is not None and c256._mus_all_mx is not None
    assert c256._e0s_all_mx is not None and c256._s_heads_all_mx is not None
    qp, qm, qab = ks.q_prep_defl240_batched_metal(
        q256, mx.array([0], dtype=mx.uint32),
        c256._mus_all_mx, c256._e0s_all_mx, c256._s_heads_all_mx,
        c256.r_base_pad_f16_mx, c256._c_pre_all_mx,
    )
    assert qab.nbytes <= 4096 and qp.nbytes <= 4096 and qm.nbytes <= 4096
    sc_inline = ks.score_composed_defl240_metal(qp, qm, qab, c256.keys_u64_4d, out_len=l_tiny)
    rcs = ks.precompute_rope_cs_mx(np.arange(l_tiny, dtype=np.uint32))
    sc_ref = ks.score_composed_defl240_rope_cs_ref(qp, qm, qab, c256.keys_u64_4d, rcs, out_len=l_tiny)
    mx.eval(surv256, sc_inline, sc_ref)  # guard: allow-eval
    assert surv256.shape == (1, h_kv, 2)
    assert bool(mx.all(mx.isfinite(sc_inline)).item())
    assert float(mx.max(mx.abs(sc_inline - sc_ref)).item()) <= 1e-4

    # 2. D=128 Defl128 tiny <= 4 KiB buffers
    k128 = mx.array(rng.standard_normal((1, h_kv, l_tiny, 128)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
    q128 = mx.array(rng.standard_normal((1, h_q, 128)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
    c128 = ks.SketchKVCache(n_kv_heads=h_kv, head_dim=128, batch_size=1, chunk_step=4, n_sinks=0, n_local=0, k_total=2)
    c128.append_batch_mx(k128)
    surv128 = c128.shortlist(q128, k_total=2)
    mx.eval(surv128)  # guard: allow-eval
    assert surv128.shape == (1, h_kv, 2)

    # 3. D=512 Defl496 tiny <= 4 KiB buffers (via direct hist11 call with k_total=2)
    k512 = mx.array(rng.standard_normal((1, h_kv, l_tiny, 512)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
    q512 = mx.array(rng.standard_normal((1, h_q, 512)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
    r512_pad = ks.pad_r_base_f16(ks.make_orthogonal_projection_d512(h_kv))
    mus512 = mx.zeros((1, h_kv, 512), dtype=mx.float32)  # guard: allow-fp32
    e0s512 = mx.zeros((1, h_kv, 512), dtype=mx.float32)  # guard: allow-fp32
    e0s512[:, :, 0] = 1.0
    sh512 = mx.ones((1, h_kv), dtype=mx.float32)  # guard: allow-fp32
    u32_tiny = ks.encode_keys_defl496_64b_batched_gpu(
        k512, mx.array([0], dtype=mx.uint32), mus512, e0s512, sh512, r512_pad
    )
    assert u32_tiny.nbytes <= 4096
    surv512 = ks.hist11_exact_shortlist_defl496_notrig_batched(
        q512, mus512, e0s512, sh512, r512_pad, u32_tiny,
        slot_lengths=[l_tiny], k_total=2, n_sinks=0, n_local=0,
    )
    mx.eval(surv512)  # guard: allow-eval
    assert surv512.shape == (1, h_kv, 2)

    # 4. Stage-2 tiny <= 4 KiB buffers (BF16, Q4, kv_i8, v_only)
    out_bf256 = ks.sparse_gather_sdpa_4d_batched_metal(q256, k256, k256, surv256, layout="ht", num_splits=1)
    k512_th = mx.contiguous(mx.transpose(k512, (0, 2, 1, 3)))
    out_bf512 = ks.sparse_gather_sdpa_4d_batched_metal(q512, k512_th, k512_th, surv512, layout="th", num_splits=1)
    w_kn = mx.ones((512,), dtype=mx.bfloat16)
    inv_f = mx.array(1.0 / (1_000_000.0 ** (np.arange(0, 128, 2, dtype=np.float64) / 128.0)), dtype=mx.float32)  # guard: allow-fp32
    out_vo = ks.sparse_gather_sdpa_4d_d512_v_only_batched_metal(
        q512, k512_th, w_kn, inv_f, surv512, num_splits=1
    )
    mx.eval(out_bf256, out_bf512, out_vo)  # guard: allow-eval
    assert bool(mx.all(mx.isfinite(out_bf256)).item())
    assert bool(mx.all(mx.isfinite(out_bf512)).item())
    assert bool(mx.all(mx.isfinite(out_vo)).item())


@pytest.mark.skipif(not _gpu_ok(), reason="Requires Apple Silicon Metal GPU")
@pytest.mark.parametrize("gqa", [2, 4, 8])
def test_inline_32pair_rope_vs_rope_cs_parity_and_no_nan_metal(gqa: int) -> None:
    """Verify inline 32-pair RoPE (`spectral_split` & `positions`) matches FP64 `rope_cs` <= 1e-4 with 0 NaNs."""
    rng = np.random.default_rng(3000 + gqa)
    b_act, h_kv, l_len = 4, 2, 4099
    h_q = h_kv * gqa
    valid_lens = [17, 1024, 3511, l_len]
    pos_offsets = [0, 2048, 16384, 131072]

    c_pre = rng.standard_normal((b_act, h_kv, 256)).astype(np.float32) * 0.8
    mus = rng.standard_normal((b_act, h_kv, 256)).astype(np.float32) * 0.2
    e0s = rng.standard_normal((b_act, h_kv, 256)).astype(np.float32)
    e0s /= np.linalg.norm(e0s, axis=-1, keepdims=True)
    s_heads = np.full((b_act, h_kv), 0.25, dtype=np.float32)
    r_pad = ks.pad_r_base_f16(ks.make_orthogonal_projection(h_kv, 256, 240, seed=99))
    q_mx = mx.array(rng.standard_normal((b_act, h_q, 256)).astype(np.float32) * 0.4, dtype=mx.bfloat16)
    k_u64 = mx.array(rng.integers(0, 1 << 32, size=(b_act, h_kv, l_len, 4), dtype=np.uint64))
    slots = mx.arange(b_act, dtype=mx.uint32)

    qp, qm, qab = ks.q_prep_defl240_batched_metal(
        q_mx, slots,
        mx.array(mus, dtype=mx.float32),  # guard: allow-fp32
        mx.array(e0s, dtype=mx.float32),  # guard: allow-fp32
        mx.array(s_heads, dtype=mx.float32),  # guard: allow-fp32
        r_pad,
        mx.array(c_pre, dtype=mx.float32),  # guard: allow-fp32
    )
    pos_2d = np.stack([np.arange(po, po + l_len, dtype=np.uint32) for po in pos_offsets], axis=0)
    rcs_3d = ks.precompute_rope_cs_mx(pos_2d, profile=ks.ROPE_QWEN35_D256)

    sc_split = ks.score_composed_defl240_metal(
        qp, qm, qab, k_u64, out_len=l_len, valid_lens=valid_lens, pos_offsets=pos_offsets
    )
    sc_pos = ks.score_composed_defl240_metal(
        qp, qm, qab, k_u64, out_len=l_len, valid_lens=valid_lens, positions=mx.array(pos_2d, dtype=mx.uint32)
    )
    sc_ref = ks.score_composed_defl240_rope_cs_ref(
        qp, qm, qab, k_u64, rcs_3d, out_len=l_len, valid_lens=valid_lens
    )
    mx.eval(sc_split, sc_pos, sc_ref)  # guard: allow-eval
    sp_np, pos_np, ref_np = np.asarray(sc_split), np.asarray(sc_pos), np.asarray(sc_ref)

    for bi, vl in enumerate(valid_lens):
        assert not np.any(np.isnan(sp_np[bi]))
        assert not np.any(np.isnan(pos_np[bi]))
        diff_split = float(np.max(np.abs(sp_np[bi, :, :vl] - ref_np[bi, :, :vl])))
        diff_pos = float(np.max(np.abs(pos_np[bi, :, :vl] - ref_np[bi, :, :vl])))
        assert diff_split <= 1e-4, f"GQA={gqa} slot={bi} spectral_split vs rope_cs diff {diff_split:.3e} > 1e-4"
        assert diff_pos <= 1e-4, f"GQA={gqa} slot={bi} positions vs rope_cs diff {diff_pos:.3e} > 1e-4"
        if vl < l_len:
            assert np.all(np.isneginf(sp_np[bi, :, vl:]))
            assert np.all(np.isneginf(pos_np[bi, :, vl:]))
            assert np.all(np.isneginf(ref_np[bi, :, vl:]))


@pytest.mark.skipif(not _gpu_ok(), reason="Requires Apple Silicon Metal GPU")
@pytest.mark.parametrize("head_dim", [256, 512])
def test_heterogeneous_b16_16k_split_prefix_suffix_recall_metal(head_dim: int) -> None:
    """Verify >=98% 16K top-K needle recall across B=16 OOD heterogeneous files with split prefix/suffix vs naive prefix-only."""
    rng = np.random.default_rng(4000 + head_dim)
    b_sz = 16
    h_kv, h_q = 2, 8
    l_pre, l_suf = 2048, 14336  # total L = 16384
    l_tot = l_pre + l_suf
    k_total = 512
    n_needles_per_file = 8

    # Shared system prompt: small amplitude, tight cone (causes severe cone-collapse & FP8 clipping if reused on OOD files!)
    c_sys = rng.standard_normal((h_kv, head_dim)).astype(np.float32) * 0.25
    k_sys_pre = c_sys[:, None, :] + rng.standard_normal((h_kv, l_pre, head_dim)).astype(np.float32) * 0.06
    if head_dim == 256:
        k_sys_post = _apply_rope_3d(k_sys_pre, np.arange(l_pre, dtype=np.uint32), ks.ROPE_QWEN35_D256)
    else:
        k_sys_post = k_sys_pre.copy()

    # Build 16 wildly heterogeneous OOD files with realistic LLM anisotropic cones (mean shift + rank-1 cone + residual)
    # and moderate-SNR needles that exact attention + per-file suffix deflation recover at >=98% while naive prefix-only
    # calibration suffers Hamming cone collapse and FP8/UFP8 saturation.
    q_np = np.empty((b_sz, h_q, head_dim), dtype=np.float32)
    k_suf_all = np.empty((b_sz, h_kv, l_suf, head_dim), dtype=np.float32)
    needles_per_slot: list[list[int]] = []

    for b in range(b_sz):
        amp = 2.0 + 1.5 * b  # 2.0x .. 24.5x amplitude vs 0.06 system prompt!
        shift_dir = rng.standard_normal((h_kv, head_dim)).astype(np.float32)
        shift_dir /= np.linalg.norm(shift_dir, axis=-1, keepdims=True)
        cone_dir = rng.standard_normal((h_kv, head_dim)).astype(np.float32)
        if head_dim == 256:
            # In Qwen3.5 partial-RoPE, the rank-1 anisotropic cone lives in the 75% NoPE dims [64..255],
            # while shift_dir spans all 256 dims including RoPE carrier dims [0..63].
            cone_dir[:, :64] = 0.0
        cone_dir -= np.sum(cone_dir * shift_dir, axis=-1, keepdims=True) * shift_dir
        if head_dim == 256:
            cone_dir[:, :64] = 0.0
        cone_dir /= np.linalg.norm(cone_dir, axis=-1, keepdims=True)
        k_b_pre = (
            (amp * 14.0) * shift_dir[:, None, :]
            + (amp * 6.0) * rng.standard_normal((h_kv, l_suf, 1)).astype(np.float32) * cone_dir[:, None, :]
            + (amp * 0.14) * rng.standard_normal((h_kv, l_suf, head_dim)).astype(np.float32)
        )
        if head_dim == 256:
            k_b_post = _apply_rope_3d(k_b_pre, np.arange(l_pre, l_tot, dtype=np.uint32), ks.ROPE_QWEN35_D256)
        else:
            k_b_post = k_b_pre

        # Query per head orthogonal to the file's dominant cone & mean shift so needle signal lives in deflated residual
        n_pos = rng.choice(np.arange(100, l_suf - 200), size=n_needles_per_file, replace=False).tolist()
        for h in range(h_kv):
            q_dir = rng.standard_normal((head_dim,)).astype(np.float32)
            q_dir -= float(np.dot(q_dir, shift_dir[h])) * shift_dir[h]
            q_dir -= float(np.dot(q_dir, cone_dir[h])) * cone_dir[h]
            q_dir /= np.linalg.norm(q_dir) + 1e-8
            gqa = h_q // h_kv
            for g in range(gqa):
                qg = q_dir + rng.standard_normal((head_dim,)).astype(np.float32) * 0.03
                qg /= np.linalg.norm(qg) + 1e-8
                q_np[b, h * gqa + g, :] = qg
            for p_loc in n_pos:
                # Realistic moderate-SNR needle (~18% of uncentered shift_dir norm; 100% recoverable in FP32
                # and with per-file suffix deflation, but buried under cone collapse & FP8 clipping when prefix-only).
                k_b_post[h, p_loc, :] += (amp * 2.4) * q_dir
        k_suf_all[b] = k_b_post
        needles_per_slot.append([l_pre + p_loc for p_loc in n_pos])

    # A. Split shared-prefix (1x FP16 O(1) RAM) + per-slot suffix calibration
    if head_dim == 256:
        split_cache = ks.SketchKVCache(n_kv_heads=h_kv, head_dim=256, batch_size=b_sz, k_total=k_total)
        naive_caches = [ks.SketchKVCache(n_kv_heads=h_kv, head_dim=256, batch_size=1, k_total=k_total) for _ in range(b_sz)]
    else:
        split_cache = ks.SketchKVCacheD512(n_kv_heads=h_kv, batch_size=b_sz, k_total=k_total)
        naive_caches = [ks.SketchKVCacheD512(n_kv_heads=h_kv, batch_size=1, k_total=k_total) for _ in range(b_sz)]

    k_sys_f16 = mx.array(k_sys_post, dtype=mx.float16)
    split_cache.attach_shared_prefix(k_sys_f16)
    assert split_cache.shared_prefix_nbytes() == h_kv * l_pre * head_dim * 2
    for b in range(b_sz):
        split_cache.append_slot_mx(b, mx.array(k_suf_all[b], dtype=mx.bfloat16))
        # Naive prefix-only calibration: freeze stats on [:2048] shared system prompt!
        if head_dim == 256:
            naive_caches[b].append_prefill_mx(mx.array(k_sys_post, dtype=mx.bfloat16))
            naive_caches[b].append_decode_mx(mx.array(k_suf_all[b], dtype=mx.bfloat16))
        else:
            naive_caches[b].append_mx(mx.array(k_sys_post, dtype=mx.bfloat16))
            naive_caches[b]._flush_staging()
            naive_caches[b].append_mx(mx.array(k_suf_all[b], dtype=mx.bfloat16))

    q_mx = mx.array(q_np, dtype=mx.bfloat16)
    surv_split = np.asarray(split_cache.shortlist(q_mx, k_total=k_total))
    assert surv_split.shape == (b_sz, h_kv, k_total)

    hits_split = 0
    hits_naive = 0
    total_needles = b_sz * h_kv * n_needles_per_file
    for b in range(b_sz):
        surv_naive = np.asarray(naive_caches[b].shortlist(q_mx[b], k_total=k_total))
        for h in range(h_kv):
            s_split = set(surv_split[b, h].tolist())
            s_naive = set(surv_naive[h].tolist())
            for np_global in needles_per_slot[b]:
                if np_global in s_split:
                    hits_split += 1
                if np_global in s_naive:
                    hits_naive += 1

    recall_split = hits_split / float(total_needles)
    recall_naive = hits_naive / float(total_needles)
    assert recall_split >= 0.98, f"D={head_dim} split prefix/suffix recall {recall_split:.4f} < 0.98"
    assert recall_split > recall_naive, f"Expected split recall ({recall_split:.4f}) > naive ({recall_naive:.4f})"


@pytest.mark.skipif(not _gpu_ok(), reason="Requires Apple Silicon Metal GPU")
def test_batched_stage2_quantized_quarot_kvi8_and_v_only_metal() -> None:
    """Verify batched Stage-2 sparse gather across BF16, Q8/Q4-QuaRot (shared H), D=512 kv_i8, & D=512 v_only + 1x prefix."""
    from fast_shared.kv_quant import get_hadamard_bank  # noqa: PLC0415

    rng = np.random.default_rng(5050)
    b_slots, b_act, h_kv, h_q = 4, 4, 2, 8
    l_pre, l_suf = 64, 512
    slot_ids = [3, 1, 0, 2]
    top_k = 96

    # Build survivors spanning BOTH shared prefix [0..63] and suffix [64..575] + -1 masked tail
    surv_np = np.empty((b_act, h_kv, top_k), dtype=np.int32)
    for bi in range(b_act):
        for h in range(h_kv):
            picks = rng.choice(l_pre + l_suf, size=top_k, replace=False).astype(np.int32)
            picks[-11:] = -1
            if bi == 2 and h == 1:
                picks[:] = -1  # all-masked row -> exact 0.0
            surv_np[bi, h] = picks
    surv_mx = mx.array(surv_np, dtype=mx.int32)

    # 1. BF16 batched gather (D=128 & D=256, HT, with 1x O(1) shared prefix)
    for d in (128, 256):
        q_mx = mx.array(rng.standard_normal((b_act, h_q, d)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
        k_pre = mx.array(rng.standard_normal((1, h_kv, l_pre, d)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
        v_pre = mx.array(rng.standard_normal((1, h_kv, l_pre, d)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
        k_suf = mx.array(rng.standard_normal((b_slots, h_kv, l_suf, d)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
        v_suf = mx.array(rng.standard_normal((b_slots, h_kv, l_suf, d)).astype(np.float32) * 0.3, dtype=mx.bfloat16)

        got = ks.sparse_gather_sdpa_4d_batched_metal(
            q_mx, k_suf, v_suf, surv_mx, layout="ht", slot_ids=slot_ids, k_prefix_bf16=k_pre, v_prefix_bf16=v_pre
        )
        mx.eval(got)  # guard: allow-eval
        ref = _ref_batched_sparse_sdpa_np(
            np.asarray(q_mx.astype(mx.float32)),  # guard: allow-fp32
            np.asarray(k_suf.astype(mx.float32)),  # guard: allow-fp32
            np.asarray(v_suf.astype(mx.float32)),  # guard: allow-fp32
            surv_np, slot_ids, layout="ht", scale=1.0 / math.sqrt(float(d)),
            k_pre=np.asarray(k_pre.astype(mx.float32)),  # guard: allow-fp32
            v_pre=np.asarray(v_pre.astype(mx.float32)),  # guard: allow-fp32
        )
        assert float(np.max(np.abs(np.asarray(got.astype(mx.float32)) - ref))) <= 1.5e-2  # guard: allow-fp32

        # 2. Q4-QuaRot (shared H invariant) + Q8 batched HT gather with 1x shared prefix
        bank = get_hadamard_bank(d)
        k_q4 = tuple(mx.quantize(bank.transform(k_suf, inverse=False), group_size=64, bits=4))
        v_q4 = tuple(mx.quantize(bank.transform(v_suf, inverse=False), group_size=64, bits=4))
        got_q4 = ks.sparse_gather_sdpa_4d_quant_ht_batched_metal(
            q_mx, k_q4, v_q4, surv_mx, bits=4, slot_ids=slot_ids,
            use_quarot=True, k_prefix_bf16=k_pre, v_prefix_bf16=v_pre, prefix_rotated=False,
        )
        # Verify q_already_rotated + return_rotated roundtrip matches exact shared-H basis
        q_rot = bank.transform(q_mx, inverse=False)
        kp_rot = bank.transform(k_pre, inverse=False)
        vp_rot = bank.transform(v_pre, inverse=False)
        got_q4_rot = ks.sparse_gather_sdpa_4d_quant_ht_batched_metal(
            q_rot, k_q4, v_q4, surv_mx, bits=4, slot_ids=slot_ids,
            use_quarot=True, q_already_rotated=True, return_rotated=True,
            k_prefix_bf16=kp_rot, v_prefix_bf16=vp_rot, prefix_rotated=True,
        )
        got_q4_unrot = bank.transform(got_q4_rot, inverse=True)
        k_dq = mx.dequantize(*k_q4, group_size=64, bits=4, dtype=mx.bfloat16)
        v_dq = mx.dequantize(*v_q4, group_size=64, bits=4, dtype=mx.bfloat16)
        mx.eval(got_q4, got_q4_unrot, q_rot, kp_rot, vp_rot, k_dq, v_dq)  # guard: allow-eval
        assert float(mx.max(mx.abs(got_q4.astype(mx.float32) - got_q4_unrot.astype(mx.float32))).item()) <= 1e-4  # guard: allow-fp32
        ref_rot = _ref_batched_sparse_sdpa_np(
            np.asarray(q_rot.astype(mx.float32)),  # guard: allow-fp32
            np.asarray(k_dq.astype(mx.float32)),  # guard: allow-fp32
            np.asarray(v_dq.astype(mx.float32)),  # guard: allow-fp32
            surv_np, slot_ids, layout="ht", scale=1.0 / math.sqrt(float(d)),
            k_pre=np.asarray(kp_rot.astype(mx.float32)),  # guard: allow-fp32
            v_pre=np.asarray(vp_rot.astype(mx.float32)),  # guard: allow-fp32
        )
        ref_q4 = np.asarray(bank.transform(mx.array(ref_rot, dtype=mx.bfloat16), inverse=True).astype(mx.float32))  # guard: allow-fp32
        assert float(np.max(np.abs(np.asarray(got_q4.astype(mx.float32)) - ref_q4))) <= 2.0e-2  # guard: allow-fp32

    # 3. D=512 batched kv_i8 TH + v_only (BF16 & kv_i8, online 25% RoPE) with 1x shared prefix
    q512 = mx.array(rng.standard_normal((b_act, h_q, 512)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    v_pre_th = mx.array(rng.standard_normal((1, l_pre, h_kv, 512)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    v_suf_np = rng.standard_normal((b_slots, l_suf, h_kv, 512)).astype(np.float32) * 0.2
    v_suf_th = mx.array(v_suf_np, dtype=mx.bfloat16)
    v_sc = np.maximum(np.max(np.abs(v_suf_np), axis=-1) / 127.0, 1e-6).astype(np.float16)
    v_i8 = np.clip(np.rint(v_suf_np / v_sc[..., None].astype(np.float32)), -127, 127).astype(np.int8)
    v_i8_mx, v_sc_mx = mx.array(v_i8), mx.array(v_sc)

    out_i8 = ks.sparse_gather_sdpa_4d_d512_kvi8_th_batched_metal(
        q512, v_i8_mx, v_sc_mx, v_i8_mx, v_sc_mx, surv_mx,
        slot_ids=slot_ids, scale=1.0, k_prefix_bf16=v_pre_th, v_prefix_bf16=v_pre_th,
    )
    v_dq_np = v_i8.astype(np.float32) * v_sc[..., None].astype(np.float32)
    ref_i8 = _ref_batched_sparse_sdpa_np(
        np.asarray(q512.astype(mx.float32)), v_dq_np, v_dq_np, surv_np, slot_ids,  # guard: allow-fp32
        layout="th", scale=1.0,
        k_pre=np.asarray(v_pre_th.astype(mx.float32)),  # guard: allow-fp32
        v_pre=np.asarray(v_pre_th.astype(mx.float32)),  # guard: allow-fp32
    )
    mx.eval(out_i8)  # guard: allow-eval
    assert float(np.max(np.abs(np.asarray(out_i8.astype(mx.float32)) - ref_i8))) <= 3e-3  # guard: allow-fp32

    # 4. D=512 v_only (online 25% RoPE + w_kn) in both BF16 and kv_i8 with 1x shared prefix!
    w_kn_np = (0.8 + 0.4 * rng.standard_normal(512)).astype(np.float32)
    w_kn_mx = mx.array(w_kn_np, dtype=mx.bfloat16)
    w_kn_eff = np.asarray(w_kn_mx.astype(mx.float32))  # guard: allow-fp32
    inv_freq_np = (1.0 / (1_000_000.0 ** (np.arange(0, 128, 2, dtype=np.float64) / 128.0))).astype(np.float32)
    inv_freq_mx = mx.array(inv_freq_np, dtype=mx.float32)  # guard: allow-fp32

    def _reconstruct_k_vonly(v_src: np.ndarray, pos_start: int) -> np.ndarray:
        k_out = v_src * w_kn_eff[None, None, None, :]
        t_len = v_src.shape[1]
        pos = np.arange(pos_start, pos_start + t_len, dtype=np.float64)
        ang = pos[:, None] * inv_freq_np.astype(np.float64)[None, :]
        c = np.cos(ang).astype(np.float32)[None, :, None, :]
        s = np.sin(ang).astype(np.float32)[None, :, None, :]
        a0 = k_out[:, :, :, :64].copy()
        a2 = k_out[:, :, :, 256:320].copy()
        k_out[:, :, :, :64] = a0 * c - a2 * s
        k_out[:, :, :, 256:320] = a2 * c + a0 * s
        return k_out

    v_pre_f32 = np.asarray(v_pre_th.astype(mx.float32))  # guard: allow-fp32
    v_suf_f32 = np.asarray(v_suf_th.astype(mx.float32))  # guard: allow-fp32
    out_vo_bf = ks.sparse_gather_sdpa_4d_d512_v_only_batched_metal(
        q512, v_suf_th, w_kn_mx, inv_freq_mx, surv_mx,
        slot_ids=slot_ids, scale=1.0, rotary_dims=128, v_prefix_bf16=v_pre_th,
    )
    out_vo_i8 = ks.sparse_gather_sdpa_4d_d512_v_only_batched_metal(
        q512, v_i8_mx, w_kn_mx, inv_freq_mx, surv_mx,
        v_s_3d=v_sc_mx, slot_ids=slot_ids, scale=1.0, rotary_dims=128, v_prefix_bf16=v_pre_th,
    )
    mx.eval(out_vo_bf, out_vo_i8)  # guard: allow-eval
    ref_vo_bf = _ref_batched_sparse_sdpa_np(
        np.asarray(q512.astype(mx.float32)),  # guard: allow-fp32
        _reconstruct_k_vonly(v_suf_f32, l_pre), v_suf_f32, surv_np, slot_ids,
        layout="th", scale=1.0,
        k_pre=_reconstruct_k_vonly(v_pre_f32, 0), v_pre=v_pre_f32,
    )
    ref_vo_i8 = _ref_batched_sparse_sdpa_np(
        np.asarray(q512.astype(mx.float32)),  # guard: allow-fp32
        _reconstruct_k_vonly(v_dq_np, l_pre), v_dq_np, surv_np, slot_ids,
        layout="th", scale=1.0,
        k_pre=_reconstruct_k_vonly(v_pre_f32, 0), v_pre=v_pre_f32,
    )
    assert float(np.max(np.abs(np.asarray(out_vo_bf.astype(mx.float32)) - ref_vo_bf))) <= 3e-3  # guard: allow-fp32
    assert float(np.max(np.abs(np.asarray(out_vo_i8.astype(mx.float32)) - ref_vo_i8))) <= 3e-3  # guard: allow-fp32


# ===========================================================================
# 3. Round-1 Review P0/P1/P2 Regression Suite (CPU + Live Metal GPU)
# ===========================================================================

def test_p0_p1_p2_bounds_slot_validation_and_state_machine_cpu() -> None:
    """Verify P0-1..4, P1-1..5, and P2-1..4 fail-closed guards, O(1) UMA, and state-machine safety on CPU."""
    with _cpu_device_scope():
        rng = np.random.default_rng(6060)
        h_kv, h_q = 2, 8

        # P0-2: k_total <= 0 and k_total < n_sinks + n_local fail closed
        with pytest.raises(ValueError, match="k_total"):
            ks.SketchKVCache(n_kv_heads=h_kv, head_dim=256, k_total=0, n_sinks=0, n_local=0)
        with pytest.raises(ValueError, match="n_sinks"):
            ks.SketchKVCache(n_kv_heads=h_kv, head_dim=256, k_total=64, n_sinks=32, n_local=64)
        with pytest.raises(ValueError, match="n_sinks"):
            ks.SketchKVCacheD512(n_kv_heads=h_kv, k_total=512, n_sinks=256, n_local=300)
        # P2-1: Wrong RoPE profile pair count for Defl240 fails closed
        with pytest.raises(ValueError, match="32-pair"):
            ks.SketchKVCache(n_kv_heads=h_kv, head_dim=256, profile=ks.ROPE_LLAMA31_D128)

        # Build B=3 caches for D=256 and D=512
        for head_dim, cls in ((256, ks.SketchKVCache), (512, ks.SketchKVCacheD512)):
            if cls is ks.SketchKVCacheD512:
                cache = cls(n_kv_heads=h_kv, batch_size=3, chunk_step=128, k_total=512, n_sinks=16, n_local=128, cal_tokens=64)
            else:
                cache = cls(
                    n_kv_heads=h_kv, head_dim=256, batch_size=3, chunk_step=128, k_total=512, n_sinks=16, n_local=128, cal_tokens=64
                )

            k_small = mx.array(rng.standard_normal((h_kv, 32, head_dim)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
            k_batch = mx.array(rng.standard_normal((2, h_kv, 32, head_dim)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
            q_batch = mx.array(rng.standard_normal((2, h_q, head_dim)).astype(np.float32) * 0.2, dtype=mx.bfloat16)

            # P0-4: bool / negative / OOB / duplicate slot validation
            for bad_bool in (True, False, np.bool_(True)):
                with pytest.raises(TypeError):
                    cache.append_slot_mx(bad_bool, k_small)  # type: ignore[arg-type]
                with pytest.raises(TypeError):
                    cache.reset_slot(bad_bool)  # type: ignore[arg-type]
                with pytest.raises(TypeError):
                    cache.rewind_slot(bad_bool, 0)  # type: ignore[arg-type]
                with pytest.raises(TypeError):
                    cache.prefix_snapshot(slot=bad_bool)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                cache.append_batch_mx(k_batch, slot_idx=mx.array([True, False], dtype=mx.bool_))
            with pytest.raises(IndexError):
                cache.append_slot_mx(-1, k_small)
            with pytest.raises(IndexError):
                cache.append_slot_mx(3, k_small)
            with pytest.raises(IndexError):
                cache.append_batch_mx(k_batch, slot_idx=[-1, 0])
            with pytest.raises(IndexError):
                cache.append_batch_mx(k_batch, slot_idx=[0, 3])
            with pytest.raises(ValueError, match="duplicate"):
                cache.append_batch_mx(k_batch, slot_idx=[1, 1])
            with pytest.raises(IndexError):
                cache.shortlist(q_batch, slot_idx=[0, 3])
            with pytest.raises(TypeError):
                cache.shortlist(q_batch, slot_idx=[True, 1])

            # P2-2: custom positions before calibration fails closed on SketchKVCache
            if cls is ks.SketchKVCache:
                with pytest.raises(ValueError, match="calibrated"):
                    cache.append_slot_mx(0, k_small, positions=np.arange(10, 42, dtype=np.uint32))

            # P2-4: empty-slot prefix_snapshot & prefix_restore (c_pre=None / mus=None) roundtrip cleanly
            empty_snap = cache.prefix_snapshot(slot=0)
            assert empty_snap["offset"] == 0
            cache.prefix_restore(empty_snap, slot=1)
            assert int(cache.slot_lengths[1]) == 0 and not bool(cache.slot_calibrated[1])

            # P0-1 & P0-2: L_b < 0, L_b > cap, and k_total < n_sinks + n_local fail closed in shortlist()
            k_full = mx.array(rng.standard_normal((h_kv, 600, head_dim)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
            cache.append_slot_mx(0, k_full)
            # P1-3: _r_eff_slot_np MUST remain None for B > 1 after calibration!
            assert cache._r_eff_slot_np[0] is None
            with pytest.raises(ValueError, match="negative"):
                cache.shortlist(q_batch, slot_idx=[0, 1], slot_lengths=[-1, 0])
            with pytest.raises(ValueError, match="populated length"):
                cache.shortlist(q_batch, slot_idx=[0, 1], slot_lengths=[cache.capacity + 100, 0])
            # P2-4: tightened upper bound rejects slot_lengths > populated length even when <= capacity
            assert int(cache.slot_lengths[0]) < cache.capacity
            with pytest.raises(ValueError, match="populated length"):
                cache.shortlist(q_batch, slot_idx=[0, 1], slot_lengths=[int(cache.slot_lengths[0]) + 1, 0])
            with pytest.raises(ValueError, match="n_sinks"):
                cache.shortlist(q_batch, slot_idx=[0, 1], k_total=64)
            # Run CPU fallback shortlist & verify _r_eff_slot_np STILL remains None for B > 1
            surv_cpu = cache.shortlist(q_batch, slot_idx=[0, 1], k_total=512)
            assert surv_cpu.shape == (2, h_kv, 512)
            assert cache._r_eff_slot_np[0] is None
            # Snapshot/restore on B > 1 also keeps _r_eff_slot_np None
            snap0 = cache.prefix_snapshot(slot=0)
            cache.prefix_restore(snap0, slot=2)
            assert cache._r_eff_slot_np[2] is None

            # P1-1 & P1-2: Shared prefix >= k_total, L_b = L_pre + 1 must NOT flush staging prematurely;
            # detach_shared_prefix & nested attach_shared_prefix state machine
            l_pre = 640
            k_pre = mx.array(rng.standard_normal((h_kv, l_pre, head_dim)).astype(np.float32) * 0.2, dtype=mx.float16)
            if cls is ks.SketchKVCacheD512:
                sp = cls(n_kv_heads=h_kv, batch_size=2, chunk_step=128, k_total=512, n_sinks=16, n_local=128, cal_tokens=256)
                pre_holder = cls(n_kv_heads=h_kv, batch_size=1, chunk_step=128, k_total=512, n_sinks=16, n_local=128)
            else:
                sp = cls(
                    n_kv_heads=h_kv, head_dim=256, batch_size=2, chunk_step=128, k_total=512, n_sinks=16, n_local=128, cal_tokens=256
                )
                pre_holder = cls(n_kv_heads=h_kv, head_dim=256, batch_size=1, chunk_step=128, k_total=512, n_sinks=16, n_local=128)

            # Nested attach_shared_prefix forwarding sketched shared prefix (store_fp16_keys=False)
            pre_holder.attach_shared_prefix(k_pre, store_fp16_keys=False)
            sp.attach_shared_prefix(pre_holder)
            assert sp.shared_prefix_len == l_pre
            assert sp.shared_prefix_nbytes() == h_kv * l_pre * (32 if head_dim == 256 else 64)

            # Append 1 suffix token (L_b = 641, L_b - n_local = 513 <= 640 = L_pre): must NOT flush cal_n=1!
            k_one = mx.array(rng.standard_normal((h_kv, 1, head_dim)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
            sp.append_slot_mx(0, k_one)
            assert not bool(sp.slot_calibrated[0])
            surv_one = np.asarray(sp.shortlist(q_batch, k_total=512))
            assert surv_one.shape == (2, h_kv, 512)
            assert not bool(sp.slot_calibrated[0]), f"D={head_dim} prematurely flushed cal_n=1 suffix!"
            assert l_pre in set(surv_one[0, 0].tolist())

            # P1-2: detach_shared_prefix rejects non-empty suffixes unless reset_slots=True
            with pytest.raises(ValueError, match="empty per-slot suffixes"):
                sp.detach_shared_prefix()
            # Reject attaching a cache with BOTH shared prefix AND non-empty suffix
            pre_holder.append_slot_mx(0, k_one)
            if cls is ks.SketchKVCacheD512:
                sp2 = cls(n_kv_heads=h_kv, batch_size=2, k_total=512, n_sinks=16, n_local=128)
            else:
                sp2 = cls(n_kv_heads=h_kv, head_dim=256, batch_size=2, k_total=512, n_sinks=16, n_local=128)
            with pytest.raises(ValueError, match="both a shared prefix and a non-empty suffix"):
                sp2.attach_shared_prefix(pre_holder)
            sp.detach_shared_prefix(reset_slots=True)
            assert sp.shared_prefix_len == 0 and int(sp.slot_lengths[0]) == 0

            # P1-4: B == 1 calibrated cache must reject 3D q with B_act == 2 (not silently take B == 1 fast path)
            if cls is ks.SketchKVCacheD512:
                b1 = cls(n_kv_heads=h_kv, batch_size=1, k_total=512, n_sinks=16, n_local=128, cal_tokens=64)
            else:
                b1 = cls(n_kv_heads=h_kv, head_dim=256, batch_size=1, k_total=512, n_sinks=16, n_local=128, cal_tokens=64)
            b1.append_slot_mx(0, k_full)
            assert bool(b1.slot_calibrated[0])
            assert b1._r_eff_slot_np[0] is not None  # B == 1 preserves cached r_eff
            with pytest.raises(IndexError):
                b1.shortlist(q_batch, k_total=512)

        # P1-5: Stage-2 half-prefix & empty B_act==0 / top_k==0 guards
        q0 = mx.zeros((0, h_q, 256), dtype=mx.bfloat16)
        q2 = mx.zeros((2, h_q, 256), dtype=mx.bfloat16)
        k2 = mx.zeros((2, h_kv, 16, 256), dtype=mx.bfloat16)
        s0 = mx.zeros((0, h_kv, 8), dtype=mx.int32)
        s_empty_k = mx.zeros((2, h_kv, 0), dtype=mx.int32)
        s_ok = mx.zeros((2, h_kv, 4), dtype=mx.int32)
        pre_only = mx.zeros((1, h_kv, 8, 256), dtype=mx.bfloat16)
        assert ks.sparse_gather_sdpa_4d_batched_metal(q0, k2, k2, s0, layout="ht").shape == (0, h_q, 256)
        assert ks.sparse_gather_sdpa_4d_batched_metal(q2, k2, k2, s_empty_k, layout="ht").shape == (2, h_q, 256)
        with pytest.raises(ValueError, match="k_prefix_bf16 and v_prefix_bf16"):
            ks.sparse_gather_sdpa_4d_batched_metal(q2, k2, k2, s_ok, layout="ht", k_prefix_bf16=pre_only)
        with pytest.raises(ValueError, match="k_prefix_bf16 and v_prefix_bf16"):
            ks.sparse_gather_sdpa_4d_metal(q2[0], k2, k2, s_ok[0], layout="ht", v_prefix_bf16=pre_only)
        q512_0 = mx.zeros((0, h_q, 512), dtype=mx.bfloat16)
        q512_2 = mx.zeros((2, h_q, 512), dtype=mx.bfloat16)
        v512_th = mx.zeros((2, 16, h_kv, 512), dtype=mx.bfloat16)
        vi8_th = mx.zeros((2, 16, h_kv, 512), dtype=mx.int8)
        vs_th = mx.ones((2, 16, h_kv), dtype=mx.float16)
        w_kn = mx.ones((512,), dtype=mx.bfloat16)
        inv_f = mx.ones((64,), dtype=mx.float32)  # guard: allow-fp32
        assert ks.sparse_gather_sdpa_4d_d512_kvi8_th_batched_metal(q512_0, vi8_th, vs_th, vi8_th, vs_th, s0).shape == (0, h_q, 512)
        assert ks.sparse_gather_sdpa_4d_d512_kvi8_th_batched_metal(q512_2, vi8_th, vs_th, vi8_th, vs_th, s_empty_k).shape == (2, h_q, 512)
        with pytest.raises(ValueError, match="k_prefix_bf16 and v_prefix_bf16"):
            ks.sparse_gather_sdpa_4d_d512_kvi8_th_batched_metal(
                q512_2, vi8_th, vs_th, vi8_th, vs_th, s_ok, k_prefix_bf16=mx.zeros((1, 8, h_kv, 512), dtype=mx.bfloat16)
            )
        assert ks.sparse_gather_sdpa_4d_d512_v_only_batched_metal(q512_0, v512_th, w_kn, inv_f, s0).shape == (0, h_q, 512)
        assert ks.sparse_gather_sdpa_4d_d512_v_only_batched_metal(q512_2, v512_th, w_kn, inv_f, s_empty_k).shape == (2, h_q, 512)


@pytest.mark.skipif(not _gpu_ok(), reason="Requires Apple Silicon Metal GPU")
def test_p0_p1_gpu_edge_cases_broadcast_store_sketched_and_stage2_q8_metal() -> None:
    """Live Metal GPU regressions: valid_lens=0 + 1D positions broadcast (B>1), store_fp16_keys=False,
    P1-1 deferred flush on L_b=L_pre+1, Stage-2 Q8 parity, tiny <=4 KiB quant_ht/kvi8, & OOB survivor clamping."""
    rng = np.random.default_rng(7070)
    b_act, h_kv, h_q = 4, 2, 8

    # 1. P0-1 & P0-3: score_composed_defl240_metal with valid_lens=[0, 17, 128, 256] & 1D positions broadcast on B=4
    l_len = 256
    c_pre = mx.array(rng.standard_normal((b_act, h_kv, 256)).astype(np.float32) * 0.5, dtype=mx.float32)  # guard: allow-fp32
    mus = mx.array(rng.standard_normal((b_act, h_kv, 256)).astype(np.float32) * 0.2, dtype=mx.float32)  # guard: allow-fp32
    e0_np = rng.standard_normal((b_act, h_kv, 256)).astype(np.float32)
    e0_np /= np.linalg.norm(e0_np, axis=-1, keepdims=True)
    e0s = mx.array(e0_np, dtype=mx.float32)  # guard: allow-fp32
    sh = mx.full((b_act, h_kv), 0.25, dtype=mx.float32)  # guard: allow-fp32
    r_pad = ks.pad_r_base_f16(ks.make_orthogonal_projection(h_kv, 256, 240, seed=19))
    q_mx = mx.array(rng.standard_normal((b_act, h_q, 256)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
    k_u64 = mx.array(rng.integers(0, 1 << 32, size=(b_act, h_kv, l_len, 4), dtype=np.uint64))
    qp, qm, qab = ks.q_prep_defl240_batched_metal(q_mx, mx.arange(b_act, dtype=mx.uint32), mus, e0s, sh, r_pad, c_pre)

    pos_1d = mx.arange(1000, 1000 + l_len, dtype=mx.uint32)
    pos_2d = mx.broadcast_to(pos_1d[None, :], (b_act, l_len))
    rcs_1d = ks.precompute_rope_cs_mx(pos_1d, profile=ks.ROPE_QWEN35_D256)
    v_lens = [0, 17, 128, l_len]

    sc_1d = ks.score_composed_defl240_metal(qp, qm, qab, k_u64, out_len=l_len, valid_lens=v_lens, positions=pos_1d)
    sc_2d = ks.score_composed_defl240_metal(qp, qm, qab, k_u64, out_len=l_len, valid_lens=v_lens, positions=pos_2d)
    sc_ref = ks.score_composed_defl240_rope_cs_ref(qp, qm, qab, k_u64, rcs_1d, out_len=l_len, valid_lens=v_lens)
    mx.eval(sc_1d, sc_2d, sc_ref)  # guard: allow-eval
    a1, a2, ar = np.asarray(sc_1d), np.asarray(sc_2d), np.asarray(sc_ref)
    assert np.all(np.isneginf(a1[0])) and not np.any(np.isnan(a1))
    for bi, vl in enumerate(v_lens):
        if vl > 0:
            assert float(np.max(np.abs(a1[bi, :, :vl] - a2[bi, :, :vl]))) == 0.0
            assert float(np.max(np.abs(a1[bi, :, :vl] - ar[bi, :, :vl]))) <= 1e-4
        if vl < l_len:
            assert np.all(np.isneginf(a1[bi, :, vl:]))

    # P0-1 Python bounds guards on score_composed_defl240_metal
    with pytest.raises(ValueError, match="valid_lens"):
        ks.score_composed_defl240_metal(qp, qm, qab, k_u64, out_len=128, valid_lens=[200, 0, 0, 0])
    with pytest.raises(ValueError, match="exceeds keys_u64 capacity"):
        ks.score_composed_defl240_metal(qp, qm, qab, k_u64, out_len=l_len, start_idxs=[200, 0, 0, 0], valid_lens=[100, 0, 0, 0])

    # P0-3: 1D positions broadcast on hist11_exact_shortlist_defl240_batched & defl128_batched (B=4)
    l_long = 768
    k_u64_long = mx.array(rng.integers(0, 1 << 32, size=(b_act, h_kv, l_long, 4), dtype=np.uint64))
    mid_max = l_long - 16 - 128
    pos_mid_1d = mx.arange(16, 16 + mid_max, dtype=mx.uint32)
    surv_240_1d = ks.hist11_exact_shortlist_defl240_batched(
        q_mx, mus, e0s, sh, r_pad, c_pre, k_u64_long,
        slot_lengths=[0, 128, 640, l_long], k_total=512, n_sinks=16, n_local=128, positions=pos_mid_1d,
    )
    r_pad128 = ks.pad_r_base_f16(ks.make_orthogonal_projection(h_kv, 128, 127, seed=21))
    q128 = mx.array(rng.standard_normal((b_act, h_q, 128)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
    e0_128 = rng.standard_normal((b_act, h_kv, 128)).astype(np.float32)
    e0_128 /= np.linalg.norm(e0_128, axis=-1, keepdims=True)
    surv_128_1d = ks.hist11_exact_shortlist_defl128_batched(
        q128,
        mx.zeros((b_act, h_kv, 128), dtype=mx.float32),  # guard: allow-fp32
        mx.array(e0_128, dtype=mx.float32),  # guard: allow-fp32
        sh, r_pad128,
        mx.zeros((b_act, h_kv, 128), dtype=mx.float32),  # guard: allow-fp32
        k_u64_long,
        slot_lengths=[0, 128, 640, l_long], k_total=512, n_sinks=16, n_local=128, positions=pos_mid_1d,
    )
    mx.eval(surv_240_1d, surv_128_1d)  # guard: allow-eval
    assert np.all(np.asarray(surv_240_1d)[0] == -1) and np.all(np.asarray(surv_128_1d)[0] == -1)
    assert np.array_equal(np.asarray(surv_240_1d)[1, 0, :128], np.arange(128, dtype=np.int32))

    # 2. Live GPU shortlist() with store_fp16_keys=False + P1-1 L_b=L_pre+1 deferred flush on D=256 & D=512
    l_pre, l_suf = 640, 640
    for head_dim, cls in ((256, ks.SketchKVCache), (512, ks.SketchKVCacheD512)):
        q_d = rng.standard_normal((b_act, h_q, head_dim)).astype(np.float32)
        q_d /= np.linalg.norm(q_d, axis=-1, keepdims=True)
        k_pre_np = rng.standard_normal((h_kv, l_pre, head_dim)).astype(np.float32) * 0.25
        # Plant a prefix needle at pos 200 for slot 0 and a suffix needle at local pos 250 for slots 1..3
        for h in range(h_kv):
            k_pre_np[h, 200, :] += 14.0 * q_d[0, h * (h_q // h_kv)]
        if cls is ks.SketchKVCacheD512:
            c_sk = cls(n_kv_heads=h_kv, batch_size=b_act, k_total=512, n_sinks=16, n_local=128, cal_tokens=256)
        else:
            c_sk = cls(n_kv_heads=h_kv, head_dim=256, batch_size=b_act, k_total=512, n_sinks=16, n_local=128, cal_tokens=256)
        c_sk.attach_shared_prefix(mx.array(k_pre_np, dtype=mx.bfloat16), store_fp16_keys=False)
        assert c_sk.shared_prefix_nbytes() == h_kv * l_pre * (32 if head_dim == 256 else 64)

        # Slot 0 gets 1 suffix token (L_b = 641 <= L_pre + n_local) -> must NOT prematurely flush calibration!
        c_sk.append_slot_mx(0, mx.array(rng.standard_normal((h_kv, 1, head_dim)).astype(np.float32) * 0.2, dtype=mx.bfloat16))
        for b in range(1, b_act):
            k_s = rng.standard_normal((h_kv, l_suf, head_dim)).astype(np.float32) * 0.25
            for h in range(h_kv):
                k_s[h, 250, :] += 14.0 * q_d[b, h * (h_q // h_kv)]
            c_sk.append_slot_mx(b, mx.array(k_s, dtype=mx.bfloat16))

        surv_sk = np.asarray(c_sk.shortlist(mx.array(q_d, dtype=mx.bfloat16), k_total=512))
        assert not bool(c_sk.slot_calibrated[0]), f"D={head_dim} GPU prematurely flushed cal_n=1 suffix!"
        for h in range(h_kv):
            assert 200 in set(surv_sk[0, h].tolist())
            assert l_pre in set(surv_sk[0, h].tolist())
            for b in range(1, b_act):
                assert (l_pre + 250) in set(surv_sk[b, h].tolist())

        # P1-4 on live GPU: calibrated B == 1 cache rejects 3D q with B_act > 1 cleanly
        if cls is ks.SketchKVCacheD512:
            b1_gpu = cls(n_kv_heads=h_kv, batch_size=1, k_total=512, n_sinks=16, n_local=128, cal_tokens=64)
        else:
            b1_gpu = cls(n_kv_heads=h_kv, head_dim=256, batch_size=1, k_total=512, n_sinks=16, n_local=128, cal_tokens=64)
        b1_gpu.append_slot_mx(0, mx.array(k_pre_np, dtype=mx.bfloat16))
        assert bool(b1_gpu.slot_calibrated[0])
        with pytest.raises(IndexError):
            b1_gpu.shortlist(mx.array(q_d[:2], dtype=mx.bfloat16), k_total=512)

    # 3. P1-5: Stage-2 Q8 (bits=8) parity + tiny <= 4 KiB quant_ht (bits=4 & 8) & kvi8 + OOB survivor clamping
    l_tiny, h_kv1, h_q1 = 4, 1, 4
    q_t256 = mx.array(rng.standard_normal((1, h_q1, 256)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
    k_t256 = mx.array(rng.standard_normal((1, h_kv1, l_tiny, 256)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
    v_t256 = mx.array(rng.standard_normal((1, h_kv1, l_tiny, 256)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
    # Include an OOB survivor index (999) alongside valid [0, 1, 2, 3] and -1 pad -> must skip OOB cleanly!
    surv_oob = mx.array([[[0, 1, 999, -1, 2, 3]]], dtype=mx.int32)
    surv_clean = mx.array([[[0, 1, -1, -1, 2, 3]]], dtype=mx.int32)
    for bits in (8, 4):
        k_qt = tuple(mx.quantize(k_t256, group_size=64, bits=bits))
        v_qt = tuple(mx.quantize(v_t256, group_size=64, bits=bits))
        assert k_qt[0].nbytes <= 4096 and k_qt[1].nbytes <= 4096
        out_oob = ks.sparse_gather_sdpa_4d_quant_ht_batched_metal(q_t256, k_qt, v_qt, surv_oob, bits=bits, num_splits=1)
        out_cln = ks.sparse_gather_sdpa_4d_quant_ht_batched_metal(q_t256, k_qt, v_qt, surv_clean, bits=bits, num_splits=1)
        k_dq = mx.dequantize(*k_qt, group_size=64, bits=bits, dtype=mx.bfloat16)
        v_dq = mx.dequantize(*v_qt, group_size=64, bits=bits, dtype=mx.bfloat16)
        mx.eval(out_oob, out_cln, k_dq, v_dq)  # guard: allow-eval
        assert float(mx.max(mx.abs(out_oob.astype(mx.float32) - out_cln.astype(mx.float32))).item()) == 0.0  # guard: allow-fp32
        ref_q = _ref_batched_sparse_sdpa_np(
            np.asarray(q_t256.astype(mx.float32)),  # guard: allow-fp32
            np.asarray(k_dq.astype(mx.float32)),  # guard: allow-fp32
            np.asarray(v_dq.astype(mx.float32)),  # guard: allow-fp32
            np.asarray(surv_clean), [0], layout="ht", scale=1.0 / math.sqrt(256.0),
        )
        assert float(np.max(np.abs(np.asarray(out_cln.astype(mx.float32)) - ref_q))) <= 1.5e-2  # guard: allow-fp32

    # Tiny <= 4 KiB D=512 kv_i8 + OOB survivor clamping
    q_t512 = mx.array(rng.standard_normal((1, h_q1, 512)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    k_t512_i8 = mx.array(rng.integers(-60, 61, size=(1, l_tiny, h_kv1, 512), dtype=np.int8))
    k_t512_sc = mx.full((1, l_tiny, h_kv1), 0.01, dtype=mx.float16)
    assert k_t512_i8.nbytes <= 4096 and k_t512_sc.nbytes <= 4096
    out_i8_oob = ks.sparse_gather_sdpa_4d_d512_kvi8_th_batched_metal(
        q_t512, k_t512_i8, k_t512_sc, k_t512_i8, k_t512_sc, surv_oob, num_splits=1
    )
    out_i8_cln = ks.sparse_gather_sdpa_4d_d512_kvi8_th_batched_metal(
        q_t512, k_t512_i8, k_t512_sc, k_t512_i8, k_t512_sc, surv_clean, num_splits=1
    )
    mx.eval(out_i8_oob, out_i8_cln)  # guard: allow-eval
    assert float(mx.max(mx.abs(out_i8_oob.astype(mx.float32) - out_i8_cln.astype(mx.float32))).item()) == 0.0  # guard: allow-fp32


def test_round2_p1_p2_validation_atomicity_and_seed_fidelity_cpu() -> None:
    """Round-2 CPU regressions: P1-1 mixed cal/staged shared-prefix, P1-2 fail-closed missing prefix buffers,
    P1-3 atomic positions normalization, P2-5 Stage-2/wrapper guards, P2-6 atomicity, prefill-after-staging, & seed fidelity."""
    rng = np.random.default_rng(8181)
    h_kv, h_q = 2, 8

    with mx.stream(mx.cpu):
        # P1-1 (CPU): slot 0 calibrated (32 toks, chunk_step=64 -> l_cap=64) + slot 1 staged (100 toks inside n_local=128)
        l_pre = 640
        for head_dim, cls in ((256, ks.SketchKVCache), (512, ks.SketchKVCacheD512)):
            q_d = rng.standard_normal((2, h_q, head_dim)).astype(np.float32)
            q_d /= np.linalg.norm(q_d, axis=-1, keepdims=True)
            k_pre_np = rng.standard_normal((h_kv, l_pre, head_dim)).astype(np.float32) * 0.25
            for h in range(h_kv):
                k_pre_np[h, 220, :] += 14.0 * q_d[1, h * (h_q // h_kv)]
            if cls is ks.SketchKVCacheD512:
                c = cls(n_kv_heads=h_kv, batch_size=2, chunk_step=64, k_total=512, n_sinks=16, n_local=128, cal_tokens=256)
            else:
                c = cls(
                    n_kv_heads=h_kv, head_dim=256, batch_size=2, chunk_step=64, k_total=512, n_sinks=16, n_local=128, cal_tokens=256
                )
            c.attach_shared_prefix(mx.array(k_pre_np, dtype=mx.float16), store_fp16_keys=True)
            k_32 = mx.array(rng.standard_normal((h_kv, 32, head_dim)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
            k_100 = mx.array(rng.standard_normal((h_kv, 100, head_dim)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
            if cls is ks.SketchKVCacheD512:
                c.append_slot_mx(0, k_32)
                c._flush_staging_slot(0)
            else:
                c.append_prefill_mx(k_32, slot=0)
            c.append_slot_mx(1, k_100)
            assert bool(c.slot_calibrated[0]) and not bool(c.slot_calibrated[1])
            assert c.capacity == 64 and int(c.slot_lengths[1]) == l_pre + 100 > l_pre + c.capacity
            surv = np.asarray(c.shortlist(mx.array(q_d, dtype=mx.bfloat16), k_total=512))
            assert surv.shape == (2, h_kv, 512)
            assert not bool(c.slot_calibrated[1])
            assert 220 in set(surv[1, 0].tolist())
            assert (l_pre + 99) in set(surv[1, 0].tolist())

        # P1-2: fail closed when pre_mid > 0 without backing prefix buffers OR shared_prefix_u64/u32 without cal
        q256 = mx.zeros((2, h_q, 256), dtype=mx.bfloat16)
        q128 = mx.zeros((2, h_q, 128), dtype=mx.bfloat16)
        q512 = mx.zeros((2, h_q, 512), dtype=mx.bfloat16)
        mu256 = mx.zeros((2, h_kv, 256), dtype=mx.float32)  # guard: allow-fp32
        mu128 = mx.zeros((2, h_kv, 128), dtype=mx.float32)  # guard: allow-fp32
        mu512 = mx.zeros((2, h_kv, 512), dtype=mx.float32)  # guard: allow-fp32
        sh2 = mx.ones((2, h_kv), dtype=mx.float32)  # guard: allow-fp32
        rp240 = ks.pad_r_base_f16(ks.make_orthogonal_projection(h_kv, 256, 240, seed=1))
        rp128 = ks.pad_r_base_f16(ks.make_orthogonal_projection(h_kv, 128, 127, seed=2))
        rp496 = ks.pad_r_base_f16(ks.make_orthogonal_projection(h_kv, 512, 496, seed=3))
        ku64 = mx.zeros((2, h_kv, 64, 4), dtype=mx.uint64)
        ku32 = mx.zeros((2, h_kv, 64, 16), dtype=mx.uint32)
        pre_u64 = mx.zeros((1, h_kv, 640, 4), dtype=mx.uint64)
        pre_u32 = mx.zeros((1, h_kv, 640, 16), dtype=mx.uint32)

        with pytest.raises(ValueError, match="requires shared_prefix"):
            ks.hist11_exact_shortlist_defl240_batched(
                q256, mu256, mu256, sh2, rp240, mu256, ku64,
                slot_lengths=[680, 680], k_total=512, n_sinks=16, n_local=128, shared_prefix_len=640,
            )
        with pytest.raises(ValueError, match="shared_prefix_cal"):
            ks.hist11_exact_shortlist_defl240_batched(
                q256, mu256, mu256, sh2, rp240, mu256, ku64,
                slot_lengths=[680, 680], k_total=512, n_sinks=16, n_local=128,
                shared_prefix_len=640, shared_prefix_u64=pre_u64, shared_prefix_cal=None,
            )
        with pytest.raises(ValueError, match="requires shared_prefix"):
            ks.hist11_exact_shortlist_defl128_batched(
                q128, mu128, mu128, sh2, rp128, mu128, ku64,
                slot_lengths=[680, 680], k_total=512, n_sinks=16, n_local=128, shared_prefix_len=640,
            )
        with pytest.raises(ValueError, match="shared_prefix_cal"):
            ks.hist11_exact_shortlist_defl128_batched(
                q128, mu128, mu128, sh2, rp128, mu128, ku64,
                slot_lengths=[680, 680], k_total=512, n_sinks=16, n_local=128,
                shared_prefix_len=640, shared_prefix_u64=pre_u64, shared_prefix_cal=None,
            )
        with pytest.raises(ValueError, match="requires shared_prefix"):
            ks.hist11_exact_shortlist_defl496_notrig_batched(
                q512, mu512, mu512, sh2, rp496, ku32,
                slot_lengths=[680, 680], k_total=512, n_sinks=16, n_local=128, shared_prefix_len=640,
            )
        with pytest.raises(ValueError, match="shared_prefix_cal"):
            ks.hist11_exact_shortlist_defl496_notrig_batched(
                q512, mu512, mu512, sh2, rp496, ku32,
                slot_lengths=[680, 680], k_total=512, n_sinks=16, n_local=128,
                shared_prefix_len=640, shared_prefix_u32=pre_u32, shared_prefix_cal=None,
            )

        # P1-3: append_batch_mx pre-validates & normalizes positions BEFORE mutating cache
        cb = ks.SketchKVCache(n_kv_heads=h_kv, head_dim=256, batch_size=2, chunk_step=64, cal_tokens=32)
        k_init = mx.array(rng.standard_normal((2, h_kv, 40, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        cb.append_batch_mx(k_init)
        assert all(cb.slot_calibrated)
        k_step = mx.array(rng.standard_normal((2, h_kv, 4, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)

        # (1, t_len) broadcast and (b_act, t_len + 4) wide slice succeed cleanly
        cb.append_batch_mx(k_step, positions=mx.array([[100, 101, 102, 103]], dtype=mx.int32))
        assert np.array_equal(cb._positions_np[0, 40:44], np.array([100, 101, 102, 103], dtype=np.uint32))
        assert np.array_equal(cb._positions_np[1, 40:44], np.array([100, 101, 102, 103], dtype=np.uint32))
        wide_pos = np.array([[200, 201, 202, 203, 999, 999, 999, 999], [300, 301, 302, 303, 888, 888, 888, 888]], dtype=np.int32)
        cb.append_batch_mx(k_step, positions=wide_pos)
        assert np.array_equal(cb._positions_np[0, 44:48], np.array([200, 201, 202, 203], dtype=np.uint32))
        assert np.array_equal(cb._positions_np[1, 44:48], np.array([300, 301, 302, 303], dtype=np.uint32))

        # Negative / bool / float / bad-shape positions fail closed WITHOUT mutating cache state
        lens_before = cb.slot_lengths.copy()
        keys_before = np.asarray(cb._keys_u64).copy()
        for bad_pos, exc_cls in (
            (mx.array([[-1, 1, 2, 3]], dtype=mx.int32), ValueError),
            (mx.array([[True, False, True, False]], dtype=mx.bool_), TypeError),
            (np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32), TypeError),
            ([[True, 1, 2, 3]], TypeError),
            (np.zeros((3, 4), dtype=np.int32), ValueError),
            (np.zeros((2, 2), dtype=np.int32), ValueError),
        ):
            with pytest.raises(exc_cls):
                cb.append_batch_mx(k_step, positions=bad_pos)
            assert np.array_equal(cb.slot_lengths, lens_before)
            assert np.array_equal(np.asarray(cb._keys_u64), keys_before)

        # Atomic check: mixed calibrated slot 0 + uncalibrated slot 1 with custom positions mutates NEITHER slot
        cb.reset_slot(1)
        lens_mix_before = cb.slot_lengths.copy()
        with pytest.raises(ValueError, match="uncalibrated"):
            cb.append_batch_mx(k_step, positions=np.array([[400, 401, 402, 403]], dtype=np.int32))
        assert np.array_equal(cb.slot_lengths, lens_mix_before)

        # P2-5: Stage-2 wrapper guards, _prepare_positions_2d_u32, score_composed, sparse_gather slot_id, q_prep b_act==0
        k2 = mx.zeros((2, h_kv, 16, 256), dtype=mx.bfloat16)
        k2_q = tuple(mx.quantize(k2, group_size=64, bits=4))
        v512_th = mx.zeros((2, 16, h_kv, 512), dtype=mx.bfloat16)
        vi8_th = mx.zeros((2, 16, h_kv, 512), dtype=mx.int8)
        vs_th = mx.ones((2, 16, h_kv), dtype=mx.float16)
        w_kn = mx.ones((512,), dtype=mx.bfloat16)
        inv_f = mx.ones((64,), dtype=mx.float32)  # guard: allow-fp32
        s_2d = mx.zeros((h_kv, 4), dtype=mx.int32)
        s_bad_b = mx.zeros((3, h_kv, 4), dtype=mx.int32)
        s_bad_h = mx.zeros((2, 3, 4), dtype=mx.int32)
        s_ok = mx.zeros((2, h_kv, 4), dtype=mx.int32)
        pre_a = mx.zeros((1, h_kv, 8, 256), dtype=mx.bfloat16)
        pre_b = mx.zeros((1, h_kv, 12, 256), dtype=mx.bfloat16)
        pre512_a = mx.zeros((1, 8, h_kv, 512), dtype=mx.bfloat16)
        pre512_b = mx.zeros((1, 12, h_kv, 512), dtype=mx.bfloat16)

        for bad_s in (s_2d, s_bad_b, s_bad_h):
            with pytest.raises(ValueError, match="survivors_i32"):
                ks.sparse_gather_sdpa_4d_batched_metal(q256, k2, k2, bad_s, layout="ht")
            with pytest.raises(ValueError, match="survivors_i32"):
                ks.sparse_gather_sdpa_4d_quant_ht_batched_metal(q256, k2_q, k2_q, bad_s, bits=4)
            with pytest.raises(ValueError, match="survivors_i32"):
                ks.sparse_gather_sdpa_4d_d512_kvi8_th_batched_metal(q512, vi8_th, vs_th, vi8_th, vs_th, bad_s)
            with pytest.raises(ValueError, match="survivors_i32"):
                ks.sparse_gather_sdpa_4d_d512_v_only_batched_metal(q512, v512_th, w_kn, inv_f, bad_s)
        with pytest.raises(ValueError, match="k_prefix_bf16 shape"):
            ks.sparse_gather_sdpa_4d_batched_metal(q256, k2, k2, s_ok, layout="ht", k_prefix_bf16=pre_a, v_prefix_bf16=pre_b)
        with pytest.raises(ValueError, match="k_prefix_bf16 shape"):
            ks.sparse_gather_sdpa_4d_quant_ht_batched_metal(q256, k2_q, k2_q, s_ok, bits=4, k_prefix_bf16=pre_a, v_prefix_bf16=pre_b)
        with pytest.raises(ValueError, match="k_prefix_bf16 shape"):
            ks.sparse_gather_sdpa_4d_d512_kvi8_th_batched_metal(
                q512, vi8_th, vs_th, vi8_th, vs_th, s_ok, k_prefix_bf16=pre512_a, v_prefix_bf16=pre512_b
            )
        with pytest.raises(TypeError):
            ks.sparse_gather_sdpa_4d_metal(q256[0], k2, k2, s_ok[0], layout="ht", slot_id=True)  # type: ignore[arg-type]
        with pytest.raises(IndexError):
            ks.sparse_gather_sdpa_4d_metal(q256[0], k2, k2, s_ok[0], layout="ht", slot_id=9)

        # _prepare_positions_2d_u32 rejects bool & float
        with pytest.raises(TypeError):
            ks._prepare_positions_2d_u32(mx.array([True, False], dtype=mx.bool_), 2, 2)
        with pytest.raises(TypeError):
            ks._prepare_positions_2d_u32(mx.array([1.0, 2.0], dtype=mx.float32), 2, 2)  # guard: allow-fp32

        # score_composed_defl240_metal rejects negative pos_offset, invalid pos_stride, & bools
        qp0 = mx.zeros((2, h_q, 16), dtype=mx.uint64)
        qm0 = mx.zeros((2, h_q, 4), dtype=mx.float32)  # guard: allow-fp32
        qab0 = mx.zeros((2, h_q, 64), dtype=mx.float32)  # guard: allow-fp32
        with pytest.raises(ValueError, match="pos_offset"):
            ks.score_composed_defl240_metal(qp0, qm0, qab0, ku64, out_len=16, pos_offset=-1)
        with pytest.raises(ValueError, match="pos_stride"):
            ks.score_composed_defl240_metal(qp0, qm0, qab0, ku64, out_len=16, pos_stride=0)
        with pytest.raises(TypeError):
            ks.score_composed_defl240_metal(qp0, qm0, qab0, ku64, out_len=16, pos_stride=True)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ks.score_composed_defl240_metal(qp0, qm0, qab0, ku64, out_len=16, pos_offset=False)  # type: ignore[arg-type]

        # q_prep_*_batched_metal early return on b_act == 0
        e_u32 = mx.zeros((0,), dtype=mx.uint32)
        qp240_0, qm240_0, qab240_0 = ks.q_prep_defl240_batched_metal(
            mx.zeros((0, h_q, 256), dtype=mx.bfloat16), e_u32, mu256, mu256, sh2, rp240, mu256
        )
        assert qp240_0.shape == (0, h_q, 16) and qm240_0.shape == (0, h_q, 4) and qab240_0.shape == (0, h_q, 64)
        qp128_0, qm128_0, qab128_0 = ks.q_prep_defl128_batched_metal(
            mx.zeros((0, h_q, 128), dtype=mx.bfloat16), e_u32, mu128, mu128, sh2, rp128, mu128
        )
        assert qp128_0.shape == (0, h_q, 12) and qm128_0.shape == (0, h_q, 4) and qab128_0.shape == (0, h_q, 128)
        qp496_0, qm496_0 = ks.q_prep_defl496_batched_metal(
            mx.zeros((0, h_q, 512), dtype=mx.bfloat16), e_u32, mu512, mu512, sh2, rp496, q_bits=4
        )
        assert qp496_0.shape == (0, h_q, 64) and qm496_0.shape == (0, h_q, 3)

        # P2-6a: attach_shared_prefix atomicity on error (D=256 & D=512)
        for head_dim, cls in ((256, ks.SketchKVCache), (512, ks.SketchKVCacheD512)):
            if cls is ks.SketchKVCacheD512:
                tgt = cls(n_kv_heads=h_kv, batch_size=2, k_total=512, n_sinks=16, n_local=128)
                broken = cls(n_kv_heads=h_kv, batch_size=1, k_total=512, n_sinks=16, n_local=128)
            else:
                tgt = cls(n_kv_heads=h_kv, head_dim=256, batch_size=2, k_total=512, n_sinks=16, n_local=128)
                broken = cls(n_kv_heads=h_kv, head_dim=256, batch_size=1, k_total=512, n_sinks=16, n_local=128)
            k_good = mx.array(rng.standard_normal((h_kv, 128, head_dim)).astype(np.float32) * 0.2, dtype=mx.float16)
            tgt.attach_shared_prefix(k_good, store_fp16_keys=True)
            old_kc = tgt._shared_prefix_k_centered
            broken._shared_prefix_len = 99
            with pytest.raises(ValueError, match="without backing keys"):
                tgt.attach_shared_prefix(broken)
            assert tgt.shared_prefix_len == 128 and tgt._shared_prefix_k_centered is old_kc

        # P2-6b: append_prefill_mx & append_prefill with pre-existing staged keys (no stranded zeros!)
        q_pf = rng.standard_normal((h_q, 256)).astype(np.float32)
        q_pf /= np.linalg.norm(q_pf, axis=-1, keepdims=True)
        k_st_np = rng.standard_normal((h_kv, 64, 256)).astype(np.float32) * 0.25
        for h in range(h_kv):
            k_st_np[h, 25, :] += 16.0 * q_pf[h * (h_q // h_kv)]  # needle in staged chunk!
        k_rest_np = rng.standard_normal((h_kv, 600, 256)).astype(np.float32) * 0.25

        c_pf_mx = ks.SketchKVCache(n_kv_heads=h_kv, head_dim=256, batch_size=2, k_total=256, n_sinks=16, n_local=64, cal_tokens=128)
        c_pf_mx.append_slot_mx(0, mx.array(k_st_np, dtype=mx.bfloat16))
        assert not bool(c_pf_mx.slot_calibrated[0]) and int(c_pf_mx._slot_n_staged[0]) == 64
        c_pf_mx.append_prefill_mx(mx.array(k_rest_np, dtype=mx.bfloat16), slot=0)
        assert bool(c_pf_mx.slot_calibrated[0]) and int(c_pf_mx.slot_lengths[0]) == 664
        surv_pf_mx = np.asarray(c_pf_mx.shortlist(mx.array(q_pf[None, ...], dtype=mx.bfloat16), slot_idx=[0], k_total=256))
        for h in range(h_kv):
            assert 25 in set(surv_pf_mx[0, h].tolist()), f"Staged needle lost after append_prefill_mx on head {h}"

        c_pf_np = ks.SketchKVCache(n_kv_heads=h_kv, head_dim=256, batch_size=2, k_total=256, n_sinks=16, n_local=64, cal_tokens=128)
        c_pf_np.append_slot_mx(0, mx.array(k_st_np, dtype=mx.bfloat16))
        with pytest.raises(ValueError, match="k_pre_np"):
            c_pf_np.append_prefill(k_rest_np, k_rest_np, slot=0)
        c_pf_np.append_prefill(None, k_rest_np, slot=0)
        assert bool(c_pf_np.slot_calibrated[0]) and int(c_pf_np.slot_lengths[0]) == 664
        surv_pf_np = np.asarray(c_pf_np.shortlist(mx.array(q_pf[None, ...], dtype=mx.bfloat16), slot_idx=[0], k_total=256))
        for h in range(h_kv):
            assert 25 in set(surv_pf_np[0, h].tolist()), f"Staged needle lost after append_prefill on head {h}"

        # P2-6c: mismatched-seed sketched prefix CPU fallback uses prefix's own r_base (D=256 & D=512)
        for head_dim, cls in ((256, ks.SketchKVCache), (512, ks.SketchKVCacheD512)):
            q_sd = rng.standard_normal((1, h_q, head_dim)).astype(np.float32)
            q_sd /= np.linalg.norm(q_sd, axis=-1, keepdims=True)
            k_pre_sd = rng.standard_normal((h_kv, 640, head_dim)).astype(np.float32) * 0.25
            for h in range(h_kv):
                k_pre_sd[h, 300, :] += 16.0 * q_sd[0, h * (h_q // h_kv)]
            if cls is ks.SketchKVCacheD512:
                pre_c = cls(n_kv_heads=h_kv, batch_size=1, seed=111, k_total=512, n_sinks=16, n_local=128)
                main_c = cls(n_kv_heads=h_kv, batch_size=2, seed=222, k_total=512, n_sinks=16, n_local=128)
                pre_c.append_mx(mx.array(k_pre_sd, dtype=mx.bfloat16))
                pre_c._flush_staging_slot(0)
            else:
                pre_c = cls(n_kv_heads=h_kv, head_dim=256, batch_size=1, seed=111, k_total=512, n_sinks=16, n_local=128)
                main_c = cls(n_kv_heads=h_kv, head_dim=256, batch_size=2, seed=222, k_total=512, n_sinks=16, n_local=128)
                pre_c.append_prefill_mx(mx.array(k_pre_sd, dtype=mx.bfloat16))
            main_c.attach_shared_prefix(pre_c)
            assert main_c._shared_prefix_cal is not None
            # Force lazy reconstruction from r_base_np & also verify r_base_pad_f16 fallback
            main_c._shared_prefix_cal["r_eff_np"] = None
            surv_a = np.asarray(main_c.shortlist(mx.array(q_sd, dtype=mx.bfloat16), slot_idx=[0], k_total=512))
            main_c._shared_prefix_cal.pop("r_base_np", None)
            surv_b = np.asarray(main_c.shortlist(mx.array(q_sd, dtype=mx.bfloat16), slot_idx=[0], k_total=512))
            for h in range(h_kv):
                assert 300 in set(surv_a[0, h].tolist()), f"D={head_dim} mismatched-seed prefix needle missed (r_base_np)"
                assert 300 in set(surv_b[0, h].tolist()), f"D={head_dim} mismatched-seed prefix needle missed (r_base_pad_f16)"


@pytest.mark.skipif(not _gpu_ok(), reason="Requires Apple Silicon Metal GPU")
def test_round2_p1_gpu_mixed_cal_staged_and_positions_metal() -> None:
    """Live Metal GPU regressions: P1-1 mixed calibrated (l_cap=64) + staged-in-n_local (100 toks) shared-prefix
    shortlist on D=256 & D=512, P1-3 GPU append_batch_mx (1,T) & (B,T+4) positions, & single-batch positions guard."""
    rng = np.random.default_rng(9292)
    h_kv, h_q = 2, 8
    l_pre = 640

    # 1. P1-1 on live GPU: slot 0 calibrated (32 toks, chunk_step=64 -> l_cap=64), slot 1 staged (100 toks inside n_local=128)
    for head_dim, cls in ((256, ks.SketchKVCache), (512, ks.SketchKVCacheD512)):
        q_d = rng.standard_normal((2, h_q, head_dim)).astype(np.float32)
        q_d /= np.linalg.norm(q_d, axis=-1, keepdims=True)
        k_pre_np = rng.standard_normal((h_kv, l_pre, head_dim)).astype(np.float32) * 0.25
        for h in range(h_kv):
            k_pre_np[h, 240, :] += 14.0 * q_d[1, h * (h_q // h_kv)]
        if cls is ks.SketchKVCacheD512:
            c = cls(n_kv_heads=h_kv, batch_size=2, chunk_step=64, k_total=512, n_sinks=16, n_local=128, cal_tokens=256)
        else:
            c = cls(
                n_kv_heads=h_kv, head_dim=256, batch_size=2, chunk_step=64, k_total=512, n_sinks=16, n_local=128, cal_tokens=256
            )
        c.attach_shared_prefix(mx.array(k_pre_np, dtype=mx.bfloat16), store_fp16_keys=True)
        k_32 = mx.array(rng.standard_normal((h_kv, 32, head_dim)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        k_100 = mx.array(rng.standard_normal((h_kv, 100, head_dim)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        if cls is ks.SketchKVCacheD512:
            c.append_slot_mx(0, k_32)
            c._flush_staging_slot(0)
        else:
            c.append_prefill_mx(k_32, slot=0)
        c.append_slot_mx(1, k_100)
        assert bool(c.slot_calibrated[0]) and not bool(c.slot_calibrated[1])
        assert c.capacity == 64 and int(c.slot_lengths[1]) == l_pre + 100 > l_pre + c.capacity
        surv = np.asarray(c.shortlist(mx.array(q_d, dtype=mx.bfloat16), k_total=512))
        assert surv.shape == (2, h_kv, 512)
        assert not bool(c.slot_calibrated[1]), f"D={head_dim} GPU flushed staged slot inside n_local!"
        for h in range(h_kv):
            assert 240 in set(surv[1, h].tolist())
            assert (l_pre + 99) in set(surv[1, h].tolist())

    # 2. P1-3 on live GPU: calibrated B=2 append_batch_mx with (1, t_len) and (2, t_len + 4) positions + atomic failure
    cb = ks.SketchKVCache(n_kv_heads=h_kv, head_dim=256, batch_size=2, chunk_step=64, cal_tokens=32)
    cb.append_batch_mx(mx.array(rng.standard_normal((2, h_kv, 40, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16))
    k_step = mx.array(rng.standard_normal((2, h_kv, 4, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    cb.append_batch_mx(k_step, positions=mx.array([[500, 501, 502, 503]], dtype=mx.int32))
    cb.append_batch_mx(
        k_step,
        positions=mx.array([[600, 601, 602, 603, 7, 8, 9, 10], [700, 701, 702, 703, 1, 2, 3, 4]], dtype=mx.int32),
    )
    assert np.array_equal(cb._positions_np[0, 40:48], np.array([500, 501, 502, 503, 600, 601, 602, 603], dtype=np.uint32))
    assert np.array_equal(cb._positions_np[1, 40:48], np.array([500, 501, 502, 503, 700, 701, 702, 703], dtype=np.uint32))
    mx.eval(cb._keys_u64)  # guard: allow-eval
    keys_snap = np.asarray(cb._keys_u64).copy()
    lens_snap = cb.slot_lengths.copy()
    with pytest.raises(ValueError, match="non-negative"):
        cb.append_batch_mx(k_step, positions=mx.array([[-5, 1, 2, 3]], dtype=mx.int32))
    assert np.array_equal(cb.slot_lengths, lens_snap) and np.array_equal(np.asarray(cb._keys_u64), keys_snap)

    # 3. P2-5 single-batch hist11_exact_shortlist_defl240 positions length & dtype validation
    q1 = mx.zeros((h_q, 256), dtype=mx.bfloat16)
    mu1 = mx.zeros((h_kv, 256), dtype=mx.float32)  # guard: allow-fp32
    sh1 = mx.ones((h_kv,), dtype=mx.float32)  # guard: allow-fp32
    reff1 = mx.zeros((h_kv, 240, 256), dtype=mx.float16)
    ku1 = mx.zeros((h_kv, 600, 4), dtype=mx.uint64)
    with pytest.raises(TypeError):
        ks.hist11_exact_shortlist_defl240(
            q1, mu1, mu1, sh1, reff1, mu1, ku1, seq_len=600, k_total=512, n_sinks=16, n_local=128,
            positions=mx.ones((456,), dtype=mx.bool_),
        )
    with pytest.raises(ValueError, match="mid_len"):
        ks.hist11_exact_shortlist_defl240(
            q1, mu1, mu1, sh1, reff1, mu1, ku1, seq_len=600, k_total=512, n_sinks=16, n_local=128,
            positions=mx.arange(100, dtype=mx.uint32),
        )

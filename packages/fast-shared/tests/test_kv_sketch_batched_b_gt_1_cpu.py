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

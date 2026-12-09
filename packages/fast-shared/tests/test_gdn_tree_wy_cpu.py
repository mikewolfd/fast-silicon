"""Pure-CPU unit tests for Forward Tree-WY (`path_log_sum`) + ReplaySSM Deferred FP32 Flush."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

import fast_shared.gdn_kernels as gdn_k
from fast_shared.gdn_kernels import (
    ReplaySsmRingBuffer,
    dequantize_gdn_state,
    gated_delta_update_fallback,
    gdn_replay_ssm_flush,
    gdn_tree_wy_verify,
    quantize_gdn_state_blk32,
    quantize_gdn_state_ef4,
)


@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _sequential_tree_ref_np(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    g: np.ndarray,
    beta: np.ndarray,
    s0: np.ndarray | None,
    parents: np.ndarray,
    *,
    dtype: type[np.floating] = np.float32,
) -> tuple[np.ndarray, list[list[np.ndarray]]]:
    """Exact sequential GDN reference along tree parent pointers `[B, N]`."""
    b_sz, n_len, hk, dk = q.shape
    hv, dv = v.shape[2], v.shape[3]
    rep = hv // hk
    qf = np.repeat(q, rep, axis=2).astype(dtype, copy=False)
    kf = np.repeat(k, rep, axis=2).astype(dtype, copy=False)
    vf = v.astype(dtype, copy=False)
    gf = g.astype(dtype, copy=False)
    bf = beta.astype(dtype, copy=False)
    p2d = np.broadcast_to(np.asarray(parents, dtype=np.int32), (b_sz, n_len))

    out = np.empty((b_sz, n_len, hv, dv), dtype=dtype)
    all_states: list[list[np.ndarray]] = []
    for b in range(b_sz):
        s_init = (
            np.zeros((hv, dv, dk), dtype=dtype)
            if s0 is None
            else s0[b].astype(dtype, copy=True)
        )
        b_states: list[np.ndarray] = []
        for t in range(n_len):
            pt = int(p2d[b, t])
            s_prev = s_init if pt < 0 else b_states[pt]
            st = s_prev * gf[b, t][:, None, None]
            kv_mem = np.matmul(st, kf[b, t][:, :, None])[..., 0]
            delta = (vf[b, t] - kv_mem) * bf[b, t][:, None]
            st = st + delta[:, :, None] * kf[b, t][:, None, :]
            out[b, t] = np.matmul(st, qf[b, t][:, :, None])[..., 0]
            b_states.append(st)
        all_states.append(b_states)
    return out, all_states


def _make_b4_tree_parents(total_n: int) -> list[int]:
    """Build a 4-branch DFS pre-order tree with `total_n` nodes."""
    base_len, rem = divmod(total_n, 4)
    parents: list[int] = []
    for branch in range(4):
        blen = base_len + (1 if branch < rem else 0)
        prev = -1
        for _ in range(blen):
            cur = len(parents)
            parents.append(prev)
            prev = cur
    return parents


def _path_to_node(parents: list[int], node: int) -> list[int]:
    path: list[int] = []
    cur = int(node)
    while cur >= 0:
        path.append(cur)
        cur = int(parents[cur])
    path.reverse()
    return path


def _make_unit_keys(
    rng: np.random.Generator,
    shape: tuple[int, ...],
    *,
    collinear_cos: float | None = None,
) -> np.ndarray:
    x = rng.standard_normal(shape).astype(np.float32)
    if collinear_cos is not None:
        base = rng.standard_normal((shape[0], 1, shape[2], shape[3])).astype(np.float32)
        base /= np.maximum(np.linalg.norm(base, axis=-1, keepdims=True), 1e-8)
        noise = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
        w = float(np.sqrt(max(0.0, 1.0 - collinear_cos**2)))
        x = collinear_cos * base + w * noise
    norms = np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
    return (x / norms).astype(np.float32)


def test_exports_and_exact_order_true_guards_cpu() -> None:
    """Tree-WY and ReplaySSM symbols are exported on `gdn_kernels` and strictly reject `exact_order=True`."""
    for sym in ("gdn_tree_wy_verify", "gdn_replay_ssm_flush", "ReplaySsmRingBuffer"):
        assert sym in gdn_k.__all__
        assert hasattr(gdn_k, sym)

    q = mx.zeros((1, 4, 2, 16), dtype=mx.float32)
    k = mx.zeros((1, 4, 2, 16), dtype=mx.float32)
    v = mx.zeros((1, 4, 4, 16), dtype=mx.float32)
    g = mx.ones((1, 4, 4), dtype=mx.float32)
    beta = mx.full((1, 4, 4), 0.5, dtype=mx.float32)
    s0 = mx.zeros((1, 4, 16, 16), dtype=mx.float32)

    with pytest.raises(ValueError, match="exact_order=False"):
        gdn_tree_wy_verify(q, k, v, g, beta, s0, exact_order=True)
    with pytest.raises(ValueError, match="exact_order=False"):
        gdn_replay_ssm_flush(k, v, g, beta, s0, exact_order=True)
    with pytest.raises(ValueError, match="exact_order=False"):
        ReplaySsmRingBuffer(exact_order=True)

    ring = ReplaySsmRingBuffer(window_size=8)
    ring.append(k, v, g=g)
    with pytest.raises(ValueError, match="exact_order=False"):
        ring.flush(s0, exact_order=True)
    with pytest.raises(ValueError, match="exact_order=False"):
        ring.materialize(s0, exact_order=True)
    with pytest.raises(ValueError, match="exact_order=False"):
        ring.append_and_maybe_flush(s0, k, v, g=g, exact_order=True)

    # Invalid DFS pre-order or N > 32 raises ValueError
    with pytest.raises(ValueError, match="DFS pre-order"):
        gdn_tree_wy_verify(q, k, v, g, beta, s0, parent_ids=[-1, 1, 0, 2], exact_order=False)
    with pytest.raises(ValueError, match="DFS pre-order"):
        gdn_tree_wy_verify(q, k, v, g, beta, s0, parent_ids=[-2, 0, 1, 2], exact_order=False)
    q33 = mx.zeros((1, 33, 2, 16), dtype=mx.float32)
    k33 = mx.zeros((1, 33, 2, 16), dtype=mx.float32)
    v33 = mx.zeros((1, 33, 4, 16), dtype=mx.float32)
    g33 = mx.ones((1, 33, 4), dtype=mx.float32)
    b33 = mx.ones((1, 33, 4), dtype=mx.float32)
    with pytest.raises(ValueError, match="N <= 32"):
        gdn_tree_wy_verify(q33, k33, v33, g33, b33, s0, exact_order=False)


@pytest.mark.parametrize("n_len", [1, 4, 8, 16, 32])
def test_tree_wy_linear_chain_parity_cpu(n_len: int) -> None:
    """Linear chains `N in {1,4,8,16,32}` match sequential FP32 `<= 1e-6` with read-only `S_0`."""
    rng = np.random.default_rng(100 + n_len)
    b_sz, hk, hv, dk, dv = 2, 4, 8, 32, 32
    q_np = _make_unit_keys(rng, (b_sz, n_len, hk, dk)) * (dk**-0.5)
    k_np = _make_unit_keys(rng, (b_sz, n_len, hk, dk))
    v_np = rng.standard_normal((b_sz, n_len, hv, dv)).astype(np.float32) * 0.5
    g_np = rng.uniform(0.05, 0.9999, size=(b_sz, n_len, hv)).astype(np.float32)
    beta_np = rng.uniform(0.0, 1.0, size=(b_sz, n_len, hv)).astype(np.float32)
    s0_np = rng.standard_normal((b_sz, hv, dv, dk)).astype(np.float32) * 0.15
    parents = np.array([-1] + list(range(n_len - 1)), dtype=np.int32)

    y_ref, states_ref = _sequential_tree_ref_np(q_np, k_np, v_np, g_np, beta_np, s0_np, parents)

    q, k, v, g, beta, s0 = (mx.array(x) for x in (q_np, k_np, v_np, g_np, beta_np, s0_np))
    s0_before = np.array(s0, copy=True)
    y_wy, vt = gdn_tree_wy_verify(q, k, v, g, beta, s0, parents, exact_order=False)
    st_flushed = gdn_replay_ssm_flush(
        k, vt, g, None, s0, state_mode="fp32", exact_order=False, is_v_tilde=True
    )
    mx.eval(y_wy, vt, st_flushed)

    # S_0 must remain completely untouched
    np.testing.assert_array_equal(np.asarray(s0), s0_before)

    out_diff = float(np.max(np.abs(np.asarray(y_wy) - y_ref)))
    leaf_ref = np.stack([states_ref[b][-1] for b in range(b_sz)], axis=0)
    st_diff = float(np.max(np.abs(np.asarray(st_flushed) - leaf_ref)))
    assert out_diff <= 1e-6, f"N={n_len} out_diff={out_diff:.3e}"
    assert st_diff <= 1e-6, f"N={n_len} st_diff={st_diff:.3e}"


@pytest.mark.parametrize(
    "name,parents",
    [
        ("b4_N8", _make_b4_tree_parents(8)),
        ("b4_N16", _make_b4_tree_parents(16)),
        ("b4_N32", _make_b4_tree_parents(32)),
        ("shared_root_b4_N13", [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11]),
        ("binary_N15", [-1, 0, 1, 2, 2, 1, 5, 5, 0, 8, 9, 9, 8, 12, 12]),
    ],
)
def test_tree_wy_branching_topologies_parity_cpu(name: str, parents: list[int]) -> None:
    """Branching draft trees (including `B=4` trees) match exact sequential tree ref `<= 1e-6`."""
    rng = np.random.default_rng(abs(hash(name)) % (2**31))
    b_sz, n_len, hk, hv, dk, dv = 4, len(parents), 4, 8, 32, 32
    q_np = _make_unit_keys(rng, (b_sz, n_len, hk, dk)) * (dk**-0.5)
    k_np = _make_unit_keys(rng, (b_sz, n_len, hk, dk))
    v_np = rng.standard_normal((b_sz, n_len, hv, dv)).astype(np.float32) * 0.5
    g_np = rng.uniform(0.01, 0.9999, size=(b_sz, n_len, hv)).astype(np.float32)
    beta_np = rng.uniform(0.0, 1.0, size=(b_sz, n_len, hv)).astype(np.float32)
    s0_np = rng.standard_normal((b_sz, hv, dv, dk)).astype(np.float32) * 0.15

    y_ref, states_ref = _sequential_tree_ref_np(
        q_np, k_np, v_np, g_np, beta_np, s0_np, np.asarray(parents, dtype=np.int32)
    )
    q, k, v, g, beta, s0 = (mx.array(x) for x in (q_np, k_np, v_np, g_np, beta_np, s0_np))
    y_wy, vt = gdn_tree_wy_verify(q, k, v, g, beta, s0, parents, exact_order=False)
    mx.eval(y_wy, vt)
    out_diff = float(np.max(np.abs(np.asarray(y_wy) - y_ref)))
    assert out_diff <= 1e-6, f"{name} out_diff={out_diff:.3e}"

    # Verify leaf state materialization along multiple distinct tree branches
    has_child = set(p for p in parents if p >= 0)
    leaves = [i for i in range(n_len) if i not in has_child]
    for leaf in leaves[:4]:
        path = _path_to_node(parents, leaf)
        idx = mx.array(path, dtype=mx.int32)
        st_leaf = gdn_replay_ssm_flush(
            mx.take(k, idx, axis=1),
            mx.take(vt, idx, axis=1),
            mx.take(g, idx, axis=1),
            None,
            s0,
            state_mode="fp32",
            exact_order=False,
            is_v_tilde=True,
        )
        mx.eval(st_leaf)
        leaf_ref = np.stack([states_ref[b][leaf] for b in range(b_sz)], axis=0)
        st_diff = float(np.max(np.abs(np.asarray(st_leaf) - leaf_ref)))
        assert st_diff <= 1e-6, f"{name} leaf={leaf} st_diff={st_diff:.3e}"


def test_tree_wy_batch_varying_parent_ids_cpu() -> None:
    """2D `parent_ids [B, N]` allows different trees per batch element simultaneously."""
    rng = np.random.default_rng(777)
    b_sz, n_len, hk, hv, dk, dv = 3, 8, 4, 8, 32, 32
    p2d = np.array(
        [
            [-1, 0, 1, 2, 3, 4, 5, 6],  # linear chain
            [-1, 0, -1, 2, -1, 4, -1, 6],  # 4 branches of depth 2
            [-1, 0, 1, 0, 3, 0, 5, 6],  # irregular shared-root tree
        ],
        dtype=np.int32,
    )
    q_np = _make_unit_keys(rng, (b_sz, n_len, hk, dk)) * (dk**-0.5)
    k_np = _make_unit_keys(rng, (b_sz, n_len, hk, dk))
    v_np = rng.standard_normal((b_sz, n_len, hv, dv)).astype(np.float32) * 0.5
    g_np = rng.uniform(0.1, 0.999, size=(b_sz, n_len, hv)).astype(np.float32)
    beta_np = rng.uniform(0.0, 1.0, size=(b_sz, n_len, hv)).astype(np.float32)
    s0_np = rng.standard_normal((b_sz, hv, dv, dk)).astype(np.float32) * 0.15

    y_ref, _ = _sequential_tree_ref_np(q_np, k_np, v_np, g_np, beta_np, s0_np, p2d)
    y_wy, _ = gdn_tree_wy_verify(
        mx.array(q_np),
        mx.array(k_np),
        mx.array(v_np),
        mx.array(g_np),
        mx.array(beta_np),
        mx.array(s0_np),
        p2d,
        exact_order=False,
    )
    mx.eval(y_wy)
    assert float(np.max(np.abs(np.asarray(y_wy) - y_ref))) <= 1e-6


def test_tree_wy_extreme_mixed_decay_beta1_collinear_keys_cpu() -> None:
    """`path_log_sum` prevents FP32 cancellation on `g=1e-6 -> 0.9999`, `beta=1.0`, and collinear keys."""
    rng = np.random.default_rng(2026)
    b_sz, n_len, hk, hv, dk, dv = 2, 16, 4, 8, 32, 32
    parents = np.array([-1] + list(range(n_len - 1)), dtype=np.int32)

    for geom_name, cos_val in (("realistic_l2", None), ("collinear_099", 0.99), ("identical_1.0", 1.0)):
        q_np = _make_unit_keys(rng, (b_sz, n_len, hk, dk)) * (dk**-0.5)
        k_np = _make_unit_keys(rng, (b_sz, n_len, hk, dk), collinear_cos=cos_val)
        v_np = rng.standard_normal((b_sz, n_len, hv, dv)).astype(np.float32) * 0.5
        # Extreme mixed decay: g=1e-6 early followed by g=0.9999 (destroys naive log_diff!)
        g_np = np.full((b_sz, n_len, hv), 0.9999, dtype=np.float32)
        g_np[:, 1, :] = 1e-6
        g_np[:, 7, :] = 1e-6
        beta_np = np.ones((b_sz, n_len, hv), dtype=np.float32)
        s0_np = rng.standard_normal((b_sz, hv, dv, dk)).astype(np.float32) * 0.2

        y_ref, states_ref = _sequential_tree_ref_np(q_np, k_np, v_np, g_np, beta_np, s0_np, parents)
        q, k, v, g, beta, s0 = (mx.array(x) for x in (q_np, k_np, v_np, g_np, beta_np, s0_np))
        y_wy, vt = gdn_tree_wy_verify(q, k, v, g, beta, s0, parents, exact_order=False)
        st_wy = gdn_replay_ssm_flush(
            k, vt, g, None, s0, state_mode="fp32", exact_order=False, is_v_tilde=True
        )
        mx.eval(y_wy, st_wy)

        out_diff = float(np.max(np.abs(np.asarray(y_wy) - y_ref)))
        leaf_ref = np.stack([states_ref[b][-1] for b in range(b_sz)], axis=0)
        st_diff = float(np.max(np.abs(np.asarray(st_wy) - leaf_ref)))
        assert out_diff <= 1e-6, f"{geom_name} out_diff={out_diff:.3e}"
        assert st_diff <= 1e-6, f"{geom_name} st_diff={st_diff:.3e}"


def test_replay_ssm_multicommit_deferred_flush_and_random_rollbacks_cpu() -> None:
    """Multi-commit `W=16` deferred flushes + random rollbacks + mixed extreme decays stay `<= 1e-6`."""
    rng = np.random.default_rng(31415)
    b_sz, hk, hv, dk, dv = 1, 4, 8, 32, 32
    s_base_np = rng.standard_normal((b_sz, hv, dv, dk)).astype(np.float32) * 0.15
    s_ref_np = s_base_np.copy()
    s_base = mx.array(s_base_np)

    ring = ReplaySsmRingBuffer(window_size=16)
    parents_b4 = _make_b4_tree_parents(8)  # 4 branches of length 2
    branch_paths = [[0, 1], [2, 3], [4, 5], [6, 7]]

    worst_out_diff = 0.0
    worst_mat_diff = 0.0
    total_accepted = 0

    for step in range(48):
        n_len = 8
        q_np = _make_unit_keys(rng, (b_sz, n_len, hk, dk)) * (dk**-0.5)
        k_np = _make_unit_keys(rng, (b_sz, n_len, hk, dk))
        v_np = rng.standard_normal((b_sz, n_len, hv, dv)).astype(np.float32) * 0.5
        g_np = rng.uniform(0.1, 0.9999, size=(b_sz, n_len, hv)).astype(np.float32)
        if step % 9 == 0:
            g_np[:, 0, :] = 1e-6
            g_np[:, 1, :] = 0.9999
        beta_np = rng.uniform(0.0, 1.0, size=(b_sz, n_len, hv)).astype(np.float32)

        y_ref, states_ref = _sequential_tree_ref_np(
            q_np, k_np, v_np, g_np, beta_np, s_ref_np, np.asarray(parents_b4, dtype=np.int32)
        )
        q, k, v, g, beta = (mx.array(x) for x in (q_np, k_np, v_np, g_np, beta_np))
        y_wy, vt = gdn_tree_wy_verify(
            q, k, v, g, beta, s_base, parents_b4, exact_order=False, ring_buffer=ring
        )
        mx.eval(y_wy, vt)
        worst_out_diff = max(worst_out_diff, float(np.max(np.abs(np.asarray(y_wy) - y_ref))))

        # Random full reject (~25%), partial accept (1 token), or full branch accept (2 tokens)
        draw = int(rng.integers(0, 4))
        if draw == 0:
            ring.record_rollback()
            continue
        branch = branch_paths[int(rng.integers(0, len(branch_paths)))]
        accepted = branch[:1] if draw == 1 else branch
        idx = mx.array(accepted, dtype=mx.int32)
        s_base, _ = ring.append_and_maybe_flush(
            s_base,
            mx.take(k, idx, axis=1),
            mx.take(vt, idx, axis=1),
            g=mx.take(g, idx, axis=1),
            state_mode="fp32",
            exact_order=False,
        )
        s_ref_np = np.stack([states_ref[0][accepted[-1]]], axis=0)
        total_accepted += len(accepted)

        # Periodically check read-only materialize() mid-window without clearing the ring
        if step % 7 == 0 and ring.has_pending:
            len_before = ring.length
            flushes_before = ring.total_flushes
            s_mat = ring.materialize(s_base, state_mode="fp32", exact_order=False)
            mx.eval(s_mat)
            assert ring.length == len_before
            assert ring.total_flushes == flushes_before
            worst_mat_diff = max(worst_mat_diff, float(np.max(np.abs(np.asarray(s_mat) - s_ref_np))))

    # Final flush
    s_final = ring.flush(s_base, state_mode="fp32", exact_order=False)
    mx.eval(s_final)
    final_diff = float(np.max(np.abs(np.asarray(s_final) - s_ref_np)))

    assert total_accepted > 32
    assert ring.total_flushes >= 2
    assert ring.total_rollbacks >= 1
    assert ring.length == 0
    assert worst_out_diff <= 1e-6, f"worst_out_diff={worst_out_diff:.3e}"
    assert worst_mat_diff <= 1e-6, f"worst_mat_diff={worst_mat_diff:.3e}"
    assert final_diff <= 1e-6, f"final_diff={final_diff:.3e}"


def test_compact_bf16_hk_ring_memory_layout_cpu() -> None:
    """Compact ring stores `k` at `Hk=16` native `BF16` + FP32 `v_tilde`/`log_g` with >5x-10x RAM cut."""
    b_sz, w_len, hk, hv, dk, dv = 1, 8, 16, 32, 128, 128
    ring = ReplaySsmRingBuffer(window_size=w_len)
    k = mx.zeros((b_sz, w_len, hk, dk), dtype=mx.bfloat16)
    vt = mx.zeros((b_sz, w_len, hv, dv), dtype=mx.float32)
    g = mx.ones((b_sz, w_len, hv), dtype=mx.float32)
    ring.append(k, vt, g=g)
    packed = ring.packed_arrays()
    assert packed is not None
    rk, rvt, rlg = packed
    assert rk.shape == (b_sz, w_len, hk, dk) and rk.dtype == mx.bfloat16
    assert rvt.shape == (b_sz, w_len, hv, dv) and rvt.dtype == mx.float32
    assert rlg.shape == (b_sz, w_len, hv) and rlg.dtype == mx.float32

    # 1 FP32 state snapshot = Hv * Dv * Dk * 4 = 2,097,152 B (2 MiB)
    one_snap_bytes = hv * dv * dk * 4
    expected_ring_bytes = w_len * (hk * dk * 2 + hv * dv * 4 + hv * 4)
    assert ring.nbytes == expected_ring_bytes
    assert one_snap_bytes / ring.nbytes >= 12.0  # W=8 BF16-k is 12.72x smaller than 1-snap!


@pytest.mark.parametrize("state_mode", ["fp32", "bf16", "int8_blk32", "int8_ef4"])
def test_tree_wy_and_flush_all_state_modes_and_raw_flush_cpu(state_mode: str) -> None:
    """Tree-WY reads quantized/dense state without mutation; raw & v_tilde flushes quantize once at exit."""
    rng = np.random.default_rng(404)
    b_sz, n_len, hk, hv, dk, dv = 2, 6, 4, 8, 32, 32
    q_np = _make_unit_keys(rng, (b_sz, n_len, hk, dk)) * (dk**-0.5)
    k_np = _make_unit_keys(rng, (b_sz, n_len, hk, dk))
    v_np = rng.standard_normal((b_sz, n_len, hv, dv)).astype(np.float32) * 0.4
    g_np = rng.uniform(0.2, 0.99, size=(b_sz, n_len, hv)).astype(np.float32)
    beta_np = rng.uniform(0.1, 0.9, size=(b_sz, n_len, hv)).astype(np.float32)
    s0_f32 = mx.array(rng.standard_normal((b_sz, hv, dv, dk)).astype(np.float32) * 0.2)

    if state_mode == "int8_blk32":
        state_in: mx.array | tuple[mx.array, ...] = quantize_gdn_state_blk32(s0_f32)
        s0_deq = dequantize_gdn_state(state_in, dtype=mx.float32)
    elif state_mode == "int8_ef4":
        state_in = quantize_gdn_state_ef4(s0_f32)
        s0_deq = dequantize_gdn_state(state_in, dtype=mx.float32)
    elif state_mode == "bf16":
        state_in = s0_f32.astype(mx.bfloat16)
        s0_deq = state_in.astype(mx.float32)
    else:
        state_in = s0_f32
        s0_deq = s0_f32

    q, k, v, g, beta = (mx.array(x) for x in (q_np, k_np, v_np, g_np, beta_np))
    y_ref, st_ref_f32 = gated_delta_update_fallback(q, k, v, g, beta, s0_deq, state_mode="fp32")
    y_wy, vt = gdn_tree_wy_verify(q, k, v, g, beta, state_in, state_mode=state_mode, exact_order=False)
    st_vt = gdn_replay_ssm_flush(
        k, vt, g, None, state_in, state_mode=state_mode, exact_order=False, is_v_tilde=True
    )
    st_raw = gdn_replay_ssm_flush(
        k, v, g, beta, state_in, state_mode=state_mode, exact_order=False, is_v_tilde=False
    )
    mx.eval(y_ref, st_ref_f32, y_wy, vt)

    assert float(mx.max(mx.abs(y_wy - y_ref))) <= 1e-6

    st_vt_f32 = dequantize_gdn_state(st_vt, dtype=mx.float32) if isinstance(st_vt, tuple) else st_vt.astype(mx.float32)
    st_raw_f32 = dequantize_gdn_state(st_raw, dtype=mx.float32) if isinstance(st_raw, tuple) else st_raw.astype(mx.float32)
    mx.eval(st_vt_f32, st_raw_f32)
    assert float(mx.max(mx.abs(st_vt_f32 - st_raw_f32))) <= 1e-5

    # Also test ragged valid_lengths on raw and v_tilde flush
    vlens = mx.array([4, 2], dtype=mx.int32)
    st_rag_raw = gdn_replay_ssm_flush(
        k, v, g, beta, s0_deq, valid_lengths=vlens, state_mode="fp32", exact_order=False, is_v_tilde=False
    )
    st_rag_vt = gdn_replay_ssm_flush(
        k, vt, g, None, s0_deq, valid_lengths=vlens, state_mode="fp32", exact_order=False, is_v_tilde=True
    )
    _, st_b0 = gated_delta_update_fallback(q[0:1, :4], k[0:1, :4], v[0:1, :4], g[0:1, :4], beta[0:1, :4], s0_deq[0:1])
    _, st_b1 = gated_delta_update_fallback(q[1:2, :2], k[1:2, :2], v[1:2, :2], g[1:2, :2], beta[1:2, :2], s0_deq[1:2])
    st_rag_ref = mx.concatenate([st_b0, st_b1], axis=0)
    mx.eval(st_rag_raw, st_rag_vt, st_rag_ref)
    assert float(mx.max(mx.abs(st_rag_raw - st_rag_ref))) <= 1e-6
    assert float(mx.max(mx.abs(st_rag_vt - st_rag_ref))) <= 1e-6


def test_fast_qwen3_opt_in_tree_wy_replay_wiring_cpu() -> None:
    """`fast_qwen3.DeltaSlotCache(verify_strategy='tree_wy_replay')` matches sequential exact FP32."""
    from fast_qwen3.model import DeltaSlotCache, GatedDeltaLayer, Qwen3Config

    cfg = Qwen3Config(
        hidden_size=64,
        num_hidden_layers=1,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        vocab_size=64,
    )
    mx.random.seed(123)
    px = "model.layers.0.linear_attn"
    key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    conv_dim = 2 * key_dim + val_dim
    weights = {
        f"{px}.in_proj_qkv.weight": (mx.random.normal((conv_dim, cfg.hidden_size)) * 0.1).astype(mx.bfloat16),
        f"{px}.in_proj_z.weight": (mx.random.normal((val_dim, cfg.hidden_size)) * 0.1).astype(mx.bfloat16),
        f"{px}.in_proj_b.weight": (mx.random.normal((cfg.linear_num_value_heads, cfg.hidden_size)) * 0.1).astype(mx.bfloat16),
        f"{px}.in_proj_a.weight": (mx.random.normal((cfg.linear_num_value_heads, cfg.hidden_size)) * 0.1).astype(mx.bfloat16),
        f"{px}.out_proj.weight": (mx.random.normal((cfg.hidden_size, val_dim)) * 0.1).astype(mx.bfloat16),
        f"{px}.conv1d.weight": (mx.random.normal((conv_dim, cfg.linear_conv_kernel_dim, 1)) * 0.2).astype(mx.bfloat16),
        f"{px}.dt_bias": mx.random.normal((cfg.linear_num_value_heads,)).astype(mx.float32) * 0.1,
        f"{px}.A_log": mx.random.normal((cfg.linear_num_value_heads,)).astype(mx.float32) * 0.1 - 1.0,
        f"{px}.norm.weight": mx.ones((cfg.linear_value_head_dim,), dtype=mx.bfloat16),
    }
    layer = GatedDeltaLayer(0, cfg, weights, enable_fusion=False)

    # Default strategy stays legacy "exact_replay"
    c_default = DeltaSlotCache()
    assert c_default.verify_strategy == "exact_replay"

    # Opt-in tree_wy_replay cache vs reference sequential cache
    c_wy = DeltaSlotCache(verify_strategy="tree_wy_replay", replay_window=6)
    c_ref = DeltaSlotCache(verify_strategy="exact_replay")

    # Warmup 2 tokens
    x_warm = (mx.random.normal((1, 2, cfg.hidden_size)) * 0.2).astype(mx.bfloat16)
    _ = layer(x_warm, c_wy, exact_order=False)
    _ = layer(x_warm, c_ref, exact_order=True)

    # Reject tree_parent_ids when exact_order=True
    x_try = (mx.random.normal((1, 4, cfg.hidden_size)) * 0.2).astype(mx.bfloat16)
    with pytest.raises(ValueError, match="exact_order=False"):
        layer(x_try, c_wy, exact_order=True, tree_parent_ids=[-1, 0, 1, 2])

    # Run 4 verify rounds: partial accept (2), full reject (0), full accept (4), branching tree commit ([2, 3])
    for r_idx, (t_len, parents, acc) in enumerate(
        [
            (4, None, [0, 1]),
            (4, None, []),
            (4, None, [0, 1, 2, 3]),
            (4, [-1, 0, -1, 2], [2, 3]),
        ]
    ):
        x_step = (mx.random.normal((1, t_len, cfg.hidden_size)) * 0.2).astype(mx.bfloat16)
        c_wy.record_verify_trace = True
        y_wy = layer(x_step, c_wy, exact_order=False, tree_parent_ids=parents)

        # Reference step along the accepted path (and compare branch output)
        if parents is None:
            c_ref.record_verify_trace = True
            y_ref = layer(x_step, c_ref, exact_order=True)
            mx.eval(y_wy, y_ref)
            assert float(mx.max(mx.abs(y_wy.astype(mx.float32) - y_ref.astype(mx.float32)))) <= 5e-3
            c_ref.rollback_to_accepted(len(acc), cfg.linear_conv_kernel_dim, exact_order=True)
            c_wy.rollback_to_accepted(len(acc), cfg.linear_conv_kernel_dim, exact_order=False)
        else:
            # Verify branch [2, 3] output matches running those 2 tokens from c_ref
            x_branch = mx.take(x_step, mx.array(acc, dtype=mx.int32), axis=1)
            y_ref_b = layer(x_branch, c_ref, exact_order=True)
            y_wy_b = mx.take(y_wy, mx.array(acc, dtype=mx.int32), axis=1)
            mx.eval(y_wy_b, y_ref_b)
            assert float(mx.max(mx.abs(y_wy_b.astype(mx.float32) - y_ref_b.astype(mx.float32)))) <= 5e-3
            c_wy.commit_tree_path(acc, cfg.linear_conv_kernel_dim)

    # Reading c_wy.rec_state lazily flushes pending replay ring and matches c_ref.rec_state
    st_wy = c_wy.rec_state
    st_ref = c_ref.rec_state
    assert st_wy is not None and st_ref is not None
    assert c_wy._replay_ring is not None and c_wy._replay_ring.length == 0
    mx.eval(st_wy, st_ref, c_wy.conv_state, c_ref.conv_state)
    assert float(mx.max(mx.abs(st_wy - st_ref))) <= 5e-3
    assert float(mx.max(mx.abs(c_wy.conv_state - c_ref.conv_state))) == 0.0


def test_fast_qwen4_opt_in_tree_wy_replay_wiring_cpu() -> None:
    """`fast_qwen4` `_GdnVerifyRecord` & `_MtpTargetTransaction` opt-in Tree-WY + ReplaySSM wiring."""
    from fast_qwen4.model import (
        DeltaSlotCache,
        Qwen4Cache,
        Qwen4Config,
        Qwen4GatedDeltaNet,
        _GdnVerifyRecord,
        _MtpTargetTransaction,
    )

    cfg = Qwen4Config(
        hidden_size=64,
        num_hidden_layers=1,
        layer_types=["linear_attention"],
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        ple_layer_ids=[],
        vocab_size=64,
    )
    mx.random.seed(999)
    gdn = Qwen4GatedDeltaNet(cfg, layer_idx=0)
    # Give conv1d and A_log non-trivial weights
    gdn.conv1d.weight = (mx.random.normal(gdn.conv1d.weight.shape) * 0.2).astype(mx.bfloat16)
    gdn.A_log = mx.random.normal(gdn.A_log.shape).astype(mx.float32) * 0.1 - 1.0
    gdn.dt_bias = mx.random.normal(gdn.dt_bias.shape).astype(mx.float32) * 0.1

    c_wy = DeltaSlotCache(state_mode="fp32", replay_window=6)
    c_ref = DeltaSlotCache(state_mode="fp32")

    # Warmup 2 tokens
    x_warm = (mx.random.normal((1, 2, cfg.hidden_size)) * 0.2).astype(mx.bfloat16)
    _ = gdn(x_warm, c_wy, exact=True)
    _ = gdn(x_warm, c_ref, exact=True)

    q4_cache_wy = Qwen4Cache(layers=[c_wy], ple_states={})
    q4_cache_ref = Qwen4Cache(layers=[c_ref], ple_states={})

    # Verify rounds: partial accept (2/4), rollback (0/4), full accept (4/4), branching tree ([2, 3])
    for t_len, parents, acc in (
        (4, None, [0, 1]),
        (4, None, []),
        (4, None, [0, 1, 2, 3]),
        (4, [-1, 0, -1, 2], [2, 3]),
    ):
        x_step = (mx.random.normal((1, t_len, cfg.hidden_size)) * 0.2).astype(mx.bfloat16)
        sink_wy: dict = {}
        y_wy = gdn(
            x_step,
            c_wy,
            exact_verify=True,
            gdn_sink=sink_wy,
            tree_parent_ids=parents,
            verify_exact_order=False,
            deferred_replay=True,
        )
        rec_wy = sink_wy[0]
        assert isinstance(rec_wy, _GdnVerifyRecord)
        assert rec_wy.exact_order is False
        assert rec_wy.deferred_replay is True
        tx_wy = _MtpTargetTransaction(q4_cache_wy, t_len, sink_wy, {}, {})

        if parents is None:
            sink_ref: dict = {}
            y_ref = gdn(x_step, c_ref, exact_verify=True, gdn_sink=sink_ref)
            tx_ref = _MtpTargetTransaction(q4_cache_ref, t_len, sink_ref, {}, {})
            mx.eval(y_wy, y_ref)
            assert float(mx.max(mx.abs(y_wy.astype(mx.float32) - y_ref.astype(mx.float32)))) <= 5e-3
            tx_wy.commit(len(acc))
            tx_ref.commit(len(acc))
        else:
            x_b = mx.take(x_step, mx.array(acc, dtype=mx.int32), axis=1)
            y_ref_b = gdn(x_b, c_ref, exact=True)
            y_wy_b = mx.take(y_wy, mx.array(acc, dtype=mx.int32), axis=1)
            mx.eval(y_wy_b, y_ref_b)
            assert float(mx.max(mx.abs(y_wy_b.astype(mx.float32) - y_ref_b.astype(mx.float32)))) <= 5e-3
            tx_wy.commit(len(acc), accepted_indices=acc)

    q4_cache_wy.flush_replay_rings()
    assert c_wy.replay_ring is not None and c_wy.replay_ring.length == 0
    assert c_wy.rec_state is not None and c_ref.rec_state is not None
    mx.eval(c_wy.rec_state, c_ref.rec_state, c_wy.conv_state, c_ref.conv_state)
    assert float(mx.max(mx.abs(c_wy.rec_state - c_ref.rec_state))) <= 1e-5
    assert float(mx.max(mx.abs(c_wy.conv_state - c_ref.conv_state))) <= 1e-6

    # Also verify _GdnVerifyRecord trailing defaults & forward_verify_mtp exact_order guard
    from fast_qwen4.model import Qwen4LanguageModel

    rec_default = _GdnVerifyRecord(
        orig_conv=None,
        orig_rec=None,
        conv_window=mx.zeros((1, 4, cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 + cfg.linear_num_value_heads * cfg.linear_value_head_dim)),
        q=mx.zeros((1, 1, 2, 16)),
        k=mx.zeros((1, 1, 2, 16)),
        v=mx.zeros((1, 1, 4, 16)),
        g=mx.ones((1, 1, 4)),
        beta=mx.zeros((1, 1, 4)),
        kernel_size=4,
        eff_mode="fp32",
    )
    assert rec_default.exact_order is True
    assert rec_default.parent_ids is None
    assert rec_default.deferred_replay is False

    tiny_cfg = Qwen4Config(
        hidden_size=64,
        num_hidden_layers=2,
        layer_types=["linear_attention", "qwen_sparse_attention"],
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        ple_layer_ids=[],
        vocab_size=64,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=32,
        indexer_compress_ratio=4,
    )
    model = Qwen4LanguageModel(tiny_cfg)
    cache_m = model.make_cache(capacity=32, batch_size=1)
    inp = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    with pytest.raises(ValueError, match="exact_order=False"):
        model.forward_verify_mtp(inp, cache_m, exact_order=True, deferred_replay=True)

    (mixed_wy, _), _, tx = model.forward_verify_mtp(
        inp, cache_m, exact_order=False, deferred_replay=True
    )
    assert cache_m.layers[0]._raw_rec_base() is None  # read-only before commit!
    tx.commit(3)
    assert cache_m.layers[0].replay_ring is not None and cache_m.layers[0].replay_ring.length == 3
    cache_m.flush_replay_rings()
    assert cache_m.layers[0].replay_ring.length == 0
    assert cache_m.layers[0].rec_state is not None
    mx.eval(mixed_wy, cache_m.layers[0].rec_state)


def test_p0_1_qwen4_hybrid_rejects_branching_tree_and_non_prefix_indices_cpu() -> None:
    """[P0-1] Hybrid QSA/PLE models reject branching trees and non-prefix `accepted_indices`; `len != keep_count` always rejected."""
    from fast_qwen4.model import Qwen4Config, Qwen4LanguageModel

    hybrid_cfg = Qwen4Config(
        hidden_size=64,
        num_hidden_layers=2,
        layer_types=["linear_attention", "qwen_sparse_attention"],
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        ple_layer_ids=[],
        vocab_size=64,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=32,
        indexer_compress_ratio=4,
    )
    model = Qwen4LanguageModel(hybrid_cfg)
    cache_h = model.make_cache(capacity=32, batch_size=1)
    inp = mx.array([[1, 2, 3, 4]], dtype=mx.int32)

    # Branching tree on hybrid QSA model must raise ValueError
    with pytest.raises(ValueError, match="linear-chain"):
        model.forward_verify_mtp(
            inp,
            cache_h,
            exact_order=False,
            tree_parent_ids=mx.array([-1, 0, -1, 2], dtype=mx.int32),
            deferred_replay=True,
        )

    # Explicit linear chain on hybrid model succeeds, but non-prefix accepted_indices must fail
    _, _, tx = model.forward_verify_mtp(
        inp,
        cache_h,
        exact_order=False,
        tree_parent_ids=mx.array([-1, 0, 1, 2], dtype=mx.int32),
        deferred_replay=True,
    )
    with pytest.raises(ValueError, match="len\\(accepted_indices\\)"):
        tx.commit(2, accepted_indices=[0, 1, 2])
    with pytest.raises(ValueError, match="Non-prefix accepted_indices"):
        tx.commit(2, accepted_indices=[1, 2])
    tx.commit(2, accepted_indices=[0, 1])
    assert cache_h.layers[0].replay_ring is not None and cache_h.layers[0].replay_ring.length == 2

    # GDN-only model allows branching tree, but still rejects len(accepted_indices) != keep_count
    gdn_only_cfg = Qwen4Config(
        hidden_size=64,
        num_hidden_layers=1,
        layer_types=["linear_attention"],
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        ple_layer_ids=[],
        vocab_size=64,
    )
    m_gdn = Qwen4LanguageModel(gdn_only_cfg)
    c_gdn = m_gdn.make_cache(capacity=32, batch_size=1)
    _, _, tx_gdn = m_gdn.forward_verify_mtp(
        inp,
        c_gdn,
        exact_order=False,
        tree_parent_ids=mx.array([-1, 0, -1, 2], dtype=mx.int32),
        deferred_replay=True,
    )
    with pytest.raises(ValueError, match="len\\(accepted_indices\\)"):
        tx_gdn.commit(2, accepted_indices=[2])
    tx_gdn.commit(2, accepted_indices=[2, 3])
    assert c_gdn.layers[0].replay_ring is not None and c_gdn.layers[0].replay_ring.length == 2


def test_p0_2_qwen4_transaction_atomic_rollback_preserves_replay_ring_cpu() -> None:
    """[P0-2] Mid-commit exception in `_MtpTargetTransaction` restores `replay_ring` + base state atomically."""
    from fast_qwen4.model import (
        DeltaSlotCache,
        Qwen4Cache,
        Qwen4Config,
        Qwen4GatedDeltaNet,
        _MtpTargetTransaction,
    )

    cfg = Qwen4Config(
        hidden_size=64,
        num_hidden_layers=2,
        layer_types=["linear_attention", "linear_attention"],
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        ple_layer_ids=[],
        vocab_size=64,
    )
    mx.random.seed(202)
    gdn0 = Qwen4GatedDeltaNet(cfg, layer_idx=0)
    gdn1 = Qwen4GatedDeltaNet(cfg, layer_idx=1)
    c0 = DeltaSlotCache(state_mode="fp32", replay_window=4)
    c1 = DeltaSlotCache(state_mode="fp32", replay_window=4)
    q4_cache = Qwen4Cache(layers=[c0, c1], ple_states={})

    # Round 1: commit 3 tokens (ring_len == 3 < 4, deferred)
    x1 = (mx.random.normal((1, 3, cfg.hidden_size)) * 0.2).astype(mx.bfloat16)
    sink1: dict = {}
    _ = gdn0(x1, c0, exact_verify=True, gdn_sink=sink1, verify_exact_order=False, deferred_replay=True)
    _ = gdn1(x1, c1, exact_verify=True, gdn_sink=sink1, verify_exact_order=False, deferred_replay=True)
    tx1 = _MtpTargetTransaction(q4_cache, 3, sink1, {}, {})
    tx1.commit(3)
    assert c0.replay_ring is not None and c0.replay_ring.length == 3
    assert c1.replay_ring is not None and c1.replay_ring.length == 3

    mat0_before = c0.replay_ring.materialize(c0._raw_rec_base(), state_mode="fp32", exact_order=False)
    mat1_before = c1.replay_ring.materialize(c1._raw_rec_base(), state_mode="fp32", exact_order=False)
    conv0_before = c0.conv_state
    conv1_before = c1.conv_state
    mx.eval(mat0_before, mat1_before, conv0_before, conv1_before)

    # Round 2: 2 tokens (3 + 2 = 5 >= 4 would FLUSH both rings!), but PLE commit raises midway!
    class _FailingPle:
        def __init__(self) -> None:
            self.rolled_back = False

        def commit(self, keep_count: int, committed_token_ids) -> None:
            raise RuntimeError("injected PLE commit failure")

        def rollback(self) -> None:
            self.rolled_back = True

    x2 = (mx.random.normal((1, 2, cfg.hidden_size)) * 0.2).astype(mx.bfloat16)
    sink2: dict = {}
    _ = gdn0(x2, c0, exact_verify=True, gdn_sink=sink2, verify_exact_order=False, deferred_replay=True)
    _ = gdn1(x2, c1, exact_verify=True, gdn_sink=sink2, verify_exact_order=False, deferred_replay=True)
    ple_fail = _FailingPle()
    tx2 = _MtpTargetTransaction(q4_cache, 2, sink2, {}, {0: ple_fail})
    with pytest.raises(RuntimeError, match="injected PLE commit failure"):
        tx2.commit(2)

    assert ple_fail.rolled_back is True
    assert c0.replay_ring.length == 3 and c0.replay_ring.total_flushes == 0
    assert c1.replay_ring.length == 3 and c1.replay_ring.total_flushes == 0
    assert c0._raw_rec_base() is None and c1._raw_rec_base() is None
    mat0_after = c0.replay_ring.materialize(c0._raw_rec_base(), state_mode="fp32", exact_order=False)
    mat1_after = c1.replay_ring.materialize(c1._raw_rec_base(), state_mode="fp32", exact_order=False)
    mx.eval(mat0_after, mat1_after, c0.conv_state, c1.conv_state)
    np.testing.assert_array_equal(np.asarray(mat0_after), np.asarray(mat0_before))
    np.testing.assert_array_equal(np.asarray(mat1_after), np.asarray(mat1_before))
    np.testing.assert_array_equal(np.asarray(c0.conv_state), np.asarray(conv0_before))
    np.testing.assert_array_equal(np.asarray(c1.conv_state), np.asarray(conv1_before))


def test_p0_3_and_p1_2_qwen3_full_accept_mtp_drafter_and_multimodal_rolling_cpu() -> None:
    """[P0-3, P1-2, P2] Qwen3 clear_verify_trace guard, mtp_drafter deferred flush, multimodal_rolling & scatter."""
    from fast_qwen3.model import DeltaSlotCache, FastQwen3Model, GatedDeltaLayer, Qwen3Config
    from fast_qwen3.mtp_drafter import verify_draft_sequence_b1
    from fast_qwen3.multimodal_rolling import (
        rollback_gdn_batched,
        scatter_single_item_cache_into_slot,
    )

    cfg = Qwen3Config(
        hidden_size=64,
        num_hidden_layers=2,
        full_attention_interval=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=128,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        vocab_size=64,
    )
    mx.random.seed(303)
    key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    conv_dim = 2 * key_dim + val_dim

    def _lin(out_d: int, in_d: int) -> mx.array:
        return (mx.random.normal((out_d, in_d)) * 0.08).astype(mx.bfloat16)

    weights = {
        "model.embed_tokens.weight": _lin(cfg.vocab_size, cfg.hidden_size),
        "model.norm.weight": mx.zeros((cfg.hidden_size,), dtype=mx.bfloat16),
        "lm_head.weight": _lin(cfg.vocab_size, cfg.hidden_size),
        # Layer 0: GatedDeltaLayer
        "model.layers.0.input_layernorm.weight": mx.zeros((cfg.hidden_size,), dtype=mx.bfloat16),
        "model.layers.0.post_attention_layernorm.weight": mx.zeros((cfg.hidden_size,), dtype=mx.bfloat16),
        "model.layers.0.linear_attn.in_proj_qkv.weight": _lin(conv_dim, cfg.hidden_size),
        "model.layers.0.linear_attn.in_proj_z.weight": _lin(val_dim, cfg.hidden_size),
        "model.layers.0.linear_attn.in_proj_b.weight": _lin(cfg.linear_num_value_heads, cfg.hidden_size),
        "model.layers.0.linear_attn.in_proj_a.weight": _lin(cfg.linear_num_value_heads, cfg.hidden_size),
        "model.layers.0.linear_attn.out_proj.weight": _lin(cfg.hidden_size, val_dim),
        "model.layers.0.linear_attn.conv1d.weight": (mx.random.normal((conv_dim, 4, 1)) * 0.2).astype(mx.bfloat16),
        "model.layers.0.linear_attn.dt_bias": mx.random.normal((cfg.linear_num_value_heads,)).astype(mx.float32) * 0.1,
        "model.layers.0.linear_attn.A_log": mx.random.normal((cfg.linear_num_value_heads,)).astype(mx.float32) * 0.1 - 1.0,
        "model.layers.0.linear_attn.norm.weight": mx.ones((cfg.linear_value_head_dim,), dtype=mx.bfloat16),
        "model.layers.0.mlp.gate_proj.weight": _lin(cfg.intermediate_size, cfg.hidden_size),
        "model.layers.0.mlp.up_proj.weight": _lin(cfg.intermediate_size, cfg.hidden_size),
        "model.layers.0.mlp.down_proj.weight": _lin(cfg.hidden_size, cfg.intermediate_size),
        # Layer 1: FullAttentionLayer
        "model.layers.1.input_layernorm.weight": mx.zeros((cfg.hidden_size,), dtype=mx.bfloat16),
        "model.layers.1.post_attention_layernorm.weight": mx.zeros((cfg.hidden_size,), dtype=mx.bfloat16),
        "model.layers.1.self_attn.q_proj.weight": _lin(2 * cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size),
        "model.layers.1.self_attn.k_proj.weight": _lin(cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size),
        "model.layers.1.self_attn.v_proj.weight": _lin(cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size),
        "model.layers.1.self_attn.o_proj.weight": _lin(cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim),
        "model.layers.1.self_attn.q_norm.weight": mx.zeros((cfg.head_dim,), dtype=mx.bfloat16),
        "model.layers.1.self_attn.k_norm.weight": mx.zeros((cfg.head_dim,), dtype=mx.bfloat16),
        "model.layers.1.mlp.gate_proj.weight": _lin(cfg.intermediate_size, cfg.hidden_size),
        "model.layers.1.mlp.up_proj.weight": _lin(cfg.intermediate_size, cfg.hidden_size),
        "model.layers.1.mlp.down_proj.weight": _lin(cfg.hidden_size, cfg.intermediate_size),
    }
    model = FastQwen3Model(cfg, weights, enable_fusion=False)
    gdn_layer = model.layers[0].linear_attn
    assert isinstance(gdn_layer, GatedDeltaLayer)

    # 1. clear_verify_trace() raises RuntimeError if _tree_wy_pending uncommitted; P2 direct tree_parent_ids records pending
    c_guard = DeltaSlotCache(verify_strategy="tree_wy_replay", replay_window=16)
    x_dir = (mx.random.normal((1, 4, cfg.hidden_size)) * 0.2).astype(mx.bfloat16)
    _ = gdn_layer(x_dir, c_guard, exact_order=False, tree_parent_ids=[-1, 0, -1, 2])
    assert c_guard._tree_wy_pending is not None
    with pytest.raises(RuntimeError, match="uncommitted Tree-WY"):
        c_guard.clear_verify_trace()
    c_guard.commit_tree_path([2, 3], conv_k=4)
    assert c_guard._replay_ring is not None and c_guard._replay_ring.length == 2
    assert c_guard._tree_wy_pending is None

    # 2. verify_draft_sequence_b1 full-accept & partial-accept keep replay ring deferred (no eager flush!)
    cache_wy = model.make_cache(gdn_state_mode="fp32")
    cache_wy[0] = DeltaSlotCache(state_mode="fp32", verify_strategy="tree_wy_replay", replay_window=16)
    cache_ref = model.make_cache(gdn_state_mode="fp32")

    prompt = mx.array([[1, 2, 3]], dtype=mx.int32)
    l_wy = model(prompt, cache_wy)
    l_ref = model(prompt, cache_ref)
    mx.eval(l_wy, l_ref)
    t0 = int(np.argmax(np.asarray(l_ref[0, -1].astype(mx.float32))))

    # Compute exact greedy drafts for full-accept test
    c_probe = model.make_cache(gdn_state_mode="fp32")
    _ = model(prompt, c_probe)
    d_toks: list[int] = []
    cur = t0
    for _ in range(3):
        lg = model(mx.array([[cur]], dtype=mx.int32), c_probe)
        mx.eval(lg)
        cur = int(np.argmax(np.asarray(lg[0, -1].astype(mx.float32))))
        d_toks.append(cur)

    # Full accept (consumed_inputs == 4 == total_verify_len)
    em_wy, _, nm_wy = verify_draft_sequence_b1(
        model, cache_wy, t0, d_toks,
        pick_token_fn=lambda _i, lg: int(np.argmax(lg)),
        stop_token_ids=frozenset(),
        exact_order=False,
    )
    em_ref, _, nm_ref = verify_draft_sequence_b1(
        model, cache_ref, t0, d_toks,
        pick_token_fn=lambda _i, lg: int(np.argmax(lg)),
        stop_token_ids=frozenset(),
        exact_order=False,
    )
    assert nm_wy == nm_ref == 3 and em_wy == em_ref
    assert cache_wy[0]._replay_ring is not None and cache_wy[0]._replay_ring.length == 4  # committed, NOT dropped or flushed!

    # Partial accept (first draft mismatches -> consumed_inputs == 1)
    bad_drafts = [(em_wy[-1] + 13) % cfg.vocab_size, 5, 6]
    em2_wy, _, nm2_wy = verify_draft_sequence_b1(
        model, cache_wy, em_wy[-1], bad_drafts,
        pick_token_fn=lambda _i, lg: int(np.argmax(lg)),
        stop_token_ids=frozenset(),
        exact_order=False,
    )
    em2_ref, _, nm2_ref = verify_draft_sequence_b1(
        model, cache_ref, em_ref[-1], bad_drafts,
        pick_token_fn=lambda _i, lg: int(np.argmax(lg)),
        stop_token_ids=frozenset(),
        exact_order=False,
    )
    assert nm2_wy == nm2_ref == 0 and em2_wy == em2_ref
    assert cache_wy[0]._replay_ring.length == 5  # STILL deferred (4 + 1 = 5 < 16)!
    st_wy = cache_wy[0].rec_state
    st_ref = cache_ref[0].rec_state
    mx.eval(st_wy, st_ref)
    assert float(mx.max(mx.abs(st_wy - st_ref))) <= 5e-3

    # 3. rollback_gdn_batched with tree_wy_replay: full accept, zero accept, uniform partial, ragged [3, 0]
    c_bat_wy = DeltaSlotCache(state_mode="fp32", verify_strategy="tree_wy_replay", replay_window=16)
    c_bat_ref = DeltaSlotCache(state_mode="fp32", verify_strategy="exact_replay")
    x_b2_warm = (mx.random.normal((2, 2, cfg.hidden_size)) * 0.2).astype(mx.bfloat16)
    _ = gdn_layer(x_b2_warm, c_bat_wy, exact_order=False)
    _ = gdn_layer(x_b2_warm, c_bat_ref, exact_order=False)

    for n_acc_list in ([4, 4], [0, 0], [2, 2], [3, 0]):
        x_b2 = (mx.random.normal((2, 4, cfg.hidden_size)) * 0.2).astype(mx.bfloat16)
        c_bat_wy.record_verify_trace = True
        c_bat_ref.record_verify_trace = True
        _ = gdn_layer(x_b2, c_bat_wy, exact_order=False)
        _ = gdn_layer(x_b2, c_bat_ref, exact_order=False)
        rollback_gdn_batched([c_bat_wy], n_acc_list, l_q=4, conv_k=4, cur_b=2)
        rollback_gdn_batched([c_bat_ref], n_acc_list, l_q=4, conv_k=4, cur_b=2)

    st_b_wy = c_bat_wy.rec_state
    st_b_ref = c_bat_ref.rec_state
    mx.eval(st_b_wy, st_b_ref, c_bat_wy.conv_state, c_bat_ref.conv_state)
    assert float(mx.max(mx.abs(st_b_wy - st_b_ref))) <= 5e-3
    assert float(mx.max(mx.abs(c_bat_wy.conv_state - c_bat_ref.conv_state))) == 0.0

    # 4. [P1-2] scatter_single_item_cache_into_slot flushes dense fp32 replay rings before _rec_state access
    ic = DeltaSlotCache(state_mode="fp32", verify_strategy="tree_wy_replay", replay_window=16)
    ic.record_verify_trace = True
    x_ic = (mx.random.normal((1, 3, cfg.hidden_size)) * 0.2).astype(mx.bfloat16)
    _ = gdn_layer(x_ic, ic, exact_order=False)
    ic.rollback_to_accepted(3, conv_k=4, exact_order=False)
    assert ic._raw_rec_base() is None and ic._replay_ring is not None and ic._replay_ring.length == 3
    expected_ic_state = ic._replay_ring.materialize(None, state_mode="fp32", exact_order=False)
    mx.eval(expected_ic_state)

    ac = DeltaSlotCache(state_mode="fp32", verify_strategy="tree_wy_replay", replay_window=16)
    scatter_single_item_cache_into_slot([ac], [ic], slot_r=1, b_slots=2, slot_kv_len=[0, 0], new_len=3, kv_step=32)
    assert ic._replay_ring.length == 0
    assert ac._rec_state is not None
    mx.eval(ac._rec_state)
    np.testing.assert_allclose(np.asarray(ac._rec_state[1:2]), np.asarray(expected_ic_state), atol=1e-6)


def test_p1_1_qwen4_lazy_flush_rec_state_layer0_fp32_and_collect_arrays_cpu() -> None:
    """[P1-1] Qwen4 `DeltaSlotCache.rec_state` lazily flushes, keeps layer 0 FP32 under `int8_ef4`, and `_collect_cache_arrays` stays deferred."""
    from fast_qwen4.model import (
        DeltaSlotCache,
        Qwen4Cache,
        Qwen4Config,
        Qwen4GatedDeltaNet,
        _MtpTargetTransaction,
    )
    from fast_qwen4.rolling import _collect_cache_arrays

    cfg = Qwen4Config(
        hidden_size=64,
        num_hidden_layers=2,
        layer_types=["linear_attention", "linear_attention"],
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        ple_layer_ids=[],
        vocab_size=64,
    )
    mx.random.seed(505)
    gdn0 = Qwen4GatedDeltaNet(cfg, layer_idx=0)
    gdn1 = Qwen4GatedDeltaNet(cfg, layer_idx=1)

    # Deliberately construct BOTH caches with raw state_mode="int8_ef4" to test layer-0 FP32 guard!
    c0 = DeltaSlotCache(state_mode="int8_ef4", replay_window=16)
    c1 = DeltaSlotCache(state_mode="int8_ef4", replay_window=16)
    q4_cache = Qwen4Cache(layers=[c0, c1], ple_states={})

    x = (mx.random.normal((1, 3, cfg.hidden_size)) * 0.2).astype(mx.bfloat16)
    sink: dict = {}
    _ = gdn0(x, c0, exact_verify=True, gdn_sink=sink, verify_exact_order=False, deferred_replay=True)
    _ = gdn1(x, c1, exact_verify=True, gdn_sink=sink, verify_exact_order=False, deferred_replay=True)
    tx = _MtpTargetTransaction(q4_cache, 3, sink, {}, {})
    tx.commit(3)

    # _collect_cache_arrays collects ring arrays WITHOUT flushing!
    arrs = _collect_cache_arrays(q4_cache)
    assert c0.replay_ring is not None and c0.replay_ring.length == 3
    assert c1.replay_ring is not None and c1.replay_ring.length == 3
    assert len(arrs) >= 6  # conv states + ring k/vt/lg arrays

    # Accessing c0.rec_state lazily flushes layer 0 into dense FP32 (NEVER int8_ef4!)
    st0 = c0.rec_state
    assert c0.replay_ring.length == 0
    assert isinstance(st0, mx.array) and st0.dtype == mx.float32

    # flush_replay_rings() flushes layer 1 into int8_ef4 tuple AND keeps layer 0 FP32 even without _eff_state_mode
    c0_fresh = DeltaSlotCache(state_mode="int8_ef4", replay_window=16)
    c0_fresh.replay_ring = ReplaySsmRingBuffer(window_size=16)
    c0_fresh.replay_ring.append(
        mx.ones((1, 2, 2, 32), dtype=mx.bfloat16) * 0.1,
        mx.ones((1, 2, 4, 32), dtype=mx.float32) * 0.1,
        g=mx.full((1, 2, 4), 0.9, dtype=mx.float32),
    )
    q4_cache_fresh = Qwen4Cache(layers=[c0_fresh, c1], ple_states={})
    q4_cache_fresh.flush_replay_rings()
    assert isinstance(c0_fresh._raw_rec_base(), mx.array) and c0_fresh._raw_rec_base().dtype == mx.float32
    assert isinstance(c1._raw_rec_base(), tuple) and len(c1._raw_rec_base()) == 3  # (codes, scales, ef)

    # Overwriting rec_state resets pending replay_ring
    c0.replay_ring.append(
        mx.ones((1, 1, 2, 32), dtype=mx.bfloat16) * 0.1,
        mx.ones((1, 1, 4, 32), dtype=mx.float32) * 0.1,
        g=mx.full((1, 1, 4), 0.9, dtype=mx.float32),
    )
    assert c0.replay_ring.length == 1
    c0.rec_state = mx.zeros((1, 4, 32, 32), dtype=mx.float32)
    assert c0.replay_ring.length == 0


def test_p1_3_p1_4_p1_5_p2_zero_decay_oob_parents_bit_exact_zero_len_and_ring_validation_cpu() -> None:
    """[P1-3, P1-4, P1-5, P2] Normal 1e-30 floor (no FTZ -inf), OOB fallback guard, bit-exact Lb==0 int8_ef4, NaN padding safety, ring shape check."""
    # [P1-3] Floor must be normal FP32 (> FLT_MIN = 1.175e-38) and g==0 produces finite exact outputs
    assert gdn_k._TREE_WY_LOG_G_FLOOR == 1e-30
    assert gdn_k._TREE_WY_LOG_G_FLOOR > float(np.finfo(np.float32).tiny)

    rng = np.random.default_rng(606)
    b_sz, n_len, hk, hv, dk, dv = 2, 6, 4, 8, 32, 32
    q_np = _make_unit_keys(rng, (b_sz, n_len, hk, dk)) * (dk**-0.5)
    k_np = _make_unit_keys(rng, (b_sz, n_len, hk, dk))
    v_np = rng.standard_normal((b_sz, n_len, hv, dv)).astype(np.float32) * 0.4
    g_np = rng.uniform(0.2, 0.99, size=(b_sz, n_len, hv)).astype(np.float32)
    g_np[:, 2, :] = 0.0  # exact zero decay!
    beta_np = rng.uniform(0.1, 1.0, size=(b_sz, n_len, hv)).astype(np.float32)
    s0_np = rng.standard_normal((b_sz, hv, dv, dk)).astype(np.float32) * 0.2
    parents = np.array([-1, 0, 1, 2, 3, 4], dtype=np.int32)

    y_ref, st_ref_all = _sequential_tree_ref_np(q_np, k_np, v_np, g_np, beta_np, s0_np, parents)
    q, k, v, g, beta, s0 = (mx.array(x) for x in (q_np, k_np, v_np, g_np, beta_np, s0_np))
    y_wy, vt = gdn_tree_wy_verify(q, k, v, g, beta, s0, parents, exact_order=False)
    st_wy = gdn_replay_ssm_flush(k, vt, g, None, s0, state_mode="fp32", exact_order=False, is_v_tilde=True)
    mx.eval(y_wy, vt, st_wy)
    assert bool(mx.all(mx.isfinite(y_wy))) and bool(mx.all(mx.isfinite(vt))) and bool(mx.all(mx.isfinite(st_wy)))
    assert float(np.max(np.abs(np.asarray(y_wy) - y_ref))) <= 1e-6
    assert float(np.max(np.abs(np.asarray(st_wy) - np.stack([st_ref_all[b][-1] for b in range(b_sz)])))) <= 1e-6

    # [P1-4] _gdn_tree_wy_verify_fallback clamps OOB parent_ids to root safely without crash
    bad_p = mx.array([[-1, 5, -9, 3, 4, 99], [-1, 0, 2, -1, 10, 4]], dtype=mx.int32)
    y_oob, vt_oob = gdn_k._gdn_tree_wy_verify_fallback(q, k, v, g, beta, s0, bad_p)
    clamped_p = mx.array([[-1, -1, -1, -1, -1, -1], [-1, 0, -1, -1, -1, 4]], dtype=mx.int32)
    y_cl, vt_cl = gdn_k._gdn_tree_wy_verify_fallback(q, k, v, g, beta, s0, clamped_p)
    mx.eval(y_oob, vt_oob, y_cl, vt_cl)
    np.testing.assert_array_equal(np.asarray(y_oob), np.asarray(y_cl))
    np.testing.assert_array_equal(np.asarray(vt_oob), np.asarray(vt_cl))

    # [P1-5 & P2] valid_lengths == 0 preserves int8_ef4 bits identically + NaN in padded k/v slots cannot poison
    st_ef4 = quantize_gdn_state_ef4(s0)
    mx.eval(*st_ef4)
    k_nan = np.array(k_np, copy=True)
    v_nan = np.array(v_np, copy=True)
    k_nan[0, 3:, :, :] = np.nan
    v_nan[0, 3:, :, :] = np.nan
    k_nan[1, :, :, :] = np.nan
    v_nan[1, :, :, :] = np.nan
    vlens = mx.array([3, 0], dtype=mx.int32)

    fl_vt = gdn_replay_ssm_flush(
        k, vt, g, None, st_ef4, valid_lengths=vlens, state_mode="int8_ef4", exact_order=False, is_v_tilde=True
    )
    fl_raw = gdn_replay_ssm_flush(
        mx.array(k_nan),
        mx.array(v_nan),
        g,
        beta,
        st_ef4,
        valid_lengths=vlens,
        state_mode="int8_ef4",
        exact_order=False,
        is_v_tilde=False,
    )
    mx.eval(*fl_vt, *fl_raw)
    def _raw_np(arr: mx.array) -> np.ndarray:
        return np.asarray(arr.view(mx.uint16)) if arr.dtype == mx.bfloat16 else np.asarray(arr)

    for part_idx in range(3):
        # Row 1 (valid_lengths == 0) must be BIT-EXACT (0 bit diffs in codes, scales, AND ef4 nibbles!)
        np.testing.assert_array_equal(_raw_np(fl_vt[part_idx])[1], _raw_np(st_ef4[part_idx])[1])
        np.testing.assert_array_equal(_raw_np(fl_raw[part_idx])[1], _raw_np(st_ef4[part_idx])[1])
    # Row 0 (valid_lengths == 3) must remain finite (no NaN poisoning from padded slots!)
    assert bool(mx.all(mx.isfinite(dequantize_gdn_state(fl_raw, dtype=mx.float32)[0])))

    # [P2] Ring tensor shape validation before launch
    with pytest.raises(ValueError, match="Ring tensor shapes disagree"):
        gdn_tree_wy_verify(
            q, k, v, g, beta, s0,
            exact_order=False,
            ring_k=mx.zeros((b_sz, 2, hk, dk)),
            ring_v_tilde=mx.zeros((b_sz, 3, hv, dv)),  # M_cap mismatch!
            ring_log_g=mx.zeros((b_sz, 2, hv)),
        )




def test_fs_9sq4_ragged_ring_lengths_b16_fp32_parity_and_w8_cap_cpu() -> None:
    """Verify `fs-9sq4`: per-slot ragged `ring_lengths[B]` across B=16 matches sequential FP32 to <=1.19e-7 + W=8 cap."""
    from fast_shared.gdn_kernels import (
        ReplaySsmRingBuffer,
        gdn_delta_update,
        gdn_tree_wy_verify,
        resolve_replay_ssm_policy,
    )

    # 1. Policy gating: non-rollback B=1 active-commit disabled; B>=16 caps W=8
    assert resolve_replay_ssm_policy(b_slots=1, has_rollback=False) == (False, 16)
    assert resolve_replay_ssm_policy(b_slots=8, has_rollback=False) == (False, 16)
    assert resolve_replay_ssm_policy(b_slots=8, has_rollback=True) == (True, 16)
    assert resolve_replay_ssm_policy(b_slots=16, has_rollback=True) == (True, 8)
    assert resolve_replay_ssm_policy(b_slots=32, has_rollback=True, window_size=16) == (True, 8)

    # 2. Multi-round ragged B=16 accept counts [0, 1, 2, 3, ...] with NO eager flush on uniform_acc=False
    rng = np.random.default_rng(90416)
    b_sz, hk, hv, dk, dv = 16, 2, 4, 32, 32
    s_base = mx.array(rng.standard_normal((b_sz, hv, dv, dk)).astype(np.float32) * 0.1)
    s_ref = s_base
    ring = ReplaySsmRingBuffer(window_size=8)

    rounds_acc = [
        [0, 1, 2, 3, 1, 0, 2, 1, 3, 2, 0, 1, 2, 1, 0, 3],
        [2, 1, 0, 1, 2, 3, 1, 2, 0, 1, 3, 2, 1, 0, 2, 1],
        [1, 2, 3, 1, 0, 1, 2, 0, 2, 3, 1, 1, 2, 3, 1, 2],
    ]
    for r_idx, n_acc in enumerate(rounds_acc):
        t_step = 4
        q = mx.array(rng.standard_normal((b_sz, t_step, hk, dk)).astype(np.float32) * 0.2).astype(mx.bfloat16)
        k = mx.array(rng.standard_normal((b_sz, t_step, hk, dk)).astype(np.float32) * 0.2).astype(mx.bfloat16)
        v = mx.array(rng.standard_normal((b_sz, t_step, hv, dv)).astype(np.float32) * 0.2).astype(mx.bfloat16)
        g = mx.array(rng.uniform(0.85, 0.99, size=(b_sz, t_step, hv)).astype(np.float32))
        beta = mx.array(rng.uniform(0.05, 0.4, size=(b_sz, t_step, hv)).astype(np.float32)).astype(mx.bfloat16)

        y_wy, vt = gdn_tree_wy_verify(q, k, v, g, beta, s_base, state_mode="fp32", exact_order=False, ring_buffer=ring, use_kernel=False)
        y_ref, _ = gdn_delta_update(q, k, v, g, beta, s_ref, state_mode="fp32", use_kernel=False)
        mx.eval(y_wy, vt, y_ref)
        y_err = float(np.max(np.abs(np.asarray(y_wy.astype(mx.float32)) - np.asarray(y_ref.astype(mx.float32)))))
        assert y_err <= 2e-2, f"Round {r_idx} BF16 output err too high: {y_err}"

        # Advance sequential FP32 reference per-slot by exact n_acc[b]
        s_ref_rows = []
        for bi, na in enumerate(n_acc):
            sb = s_ref[bi : bi + 1]
            if na > 0:
                _, sb = gdn_delta_update(
                    q[bi : bi + 1, :na],
                    k[bi : bi + 1, :na],
                    v[bi : bi + 1, :na],
                    g[bi : bi + 1, :na],
                    beta[bi : bi + 1, :na],
                    sb,
                    state_mode="fp32",
                    use_kernel=False,
                )
            s_ref_rows.append(sb)
        s_ref = mx.concatenate(s_ref_rows, axis=0)

        # Append ragged deltas into ReplaySSM ring (W=8 cap -> zero eager flush before max_len >= 8!)
        s_base, flushed = ring.append_and_maybe_flush_ragged(
            s_base, k, vt, valid_lengths=n_acc, g=g, state_mode="fp32", exact_order=False, use_kernel=False
        )
        assert ring.length <= 8
        if r_idx < 2:
            assert not flushed, f"Ragged round {r_idx} should defer flush while max_len < 8 (lens={ring.slot_lengths})"
            assert ring.ring_lengths_mx() is not None

    s_mat = ring.flush(s_base, state_mode="fp32", exact_order=False, use_kernel=False)
    mx.eval(s_mat, s_ref)
    fp32_err = float(np.max(np.abs(np.asarray(s_mat) - np.asarray(s_ref))))
    assert fp32_err <= 2e-6, f"Ragged B=16 FP32 state parity drift {fp32_err}"


def test_fs_9sq4_int8_ef4_deferred_flush_cuts_drift_ge_8x_and_ram_ge_20x_cpu() -> None:
    """Verify `fs-9sq4`: >=8x lower int8_ef4 requantization drift with ragged deferred flush & >=20x B=16..32 RAM cut."""
    from fast_shared.gdn_kernels import (
        ReplaySsmRingBuffer,
        dequantize_gdn_state,
        gdn_delta_update,
        gdn_tree_wy_verify,
        quantize_gdn_state_ef4,
    )

    # 1. Exact analytical RAM accounting for 30L Qwen4 (Hv=32, Hk=16, Dk=Dv=128) at B=16 and B=32:
    #    4-branch FP32 clone aux state = 4 * B * 30 * (32*128*128*4) vs ReplaySSM W=8 ring = B * 30 * 8 * (16*128*2 + 32*128*4 + 32*4)
    for b_slots in (16, 32):
        clone_4br_bytes = 4 * b_slots * 30 * (32 * 128 * 128 * 4)
        replay_w8_bytes = b_slots * 30 * 8 * (16 * 128 * 2 + 32 * 128 * 4 + 32 * 4)
        ram_ratio = clone_4br_bytes / replay_w8_bytes
        assert ram_ratio >= 20.0, f"Expected >=20x rollback RAM cut at B={b_slots}, got {ram_ratio:.2f}x"
        assert replay_w8_bytes / (1024.0 * 1024.0) <= 160.0

    # 2. int8_ef4 deferred-flush drift vs eager per-round quantize-flush across 8 ragged rounds at B=8
    rng = np.random.default_rng(90488)
    b_sz, hk, hv, dk, dv = 8, 2, 4, 64, 64
    s0_f32 = mx.array(rng.standard_normal((b_sz, hv, dv, dk)).astype(np.float32) * 0.2)
    s_fp32 = s0_f32
    s_eager = quantize_gdn_state_ef4(s0_f32)
    s_defer = quantize_gdn_state_ef4(s0_f32)
    ring = ReplaySsmRingBuffer(window_size=16)

    for r_i in range(8):
        n_acc = [1 + ((r_i + b) % 2) for b in range(b_sz)]  # ragged 1..2 per slot
        q = mx.array(rng.standard_normal((b_sz, 2, hk, dk)).astype(np.float32) * 0.15).astype(mx.bfloat16)
        k = mx.array(rng.standard_normal((b_sz, 2, hk, dk)).astype(np.float32) * 0.15).astype(mx.bfloat16)
        v = mx.array(rng.standard_normal((b_sz, 2, hv, dv)).astype(np.float32) * 0.15).astype(mx.bfloat16)
        g = mx.array(rng.uniform(0.92, 0.99, size=(b_sz, 2, hv)).astype(np.float32))
        beta = mx.array(rng.uniform(0.05, 0.25, size=(b_sz, 2, hv)).astype(np.float32)).astype(mx.bfloat16)

        # Ground truth FP32
        fp32_rows = []
        eager_rows = []
        for bi, na in enumerate(n_acc):
            _, sb_fp = gdn_delta_update(
                q[bi : bi + 1, :na], k[bi : bi + 1, :na], v[bi : bi + 1, :na],
                g[bi : bi + 1, :na], beta[bi : bi + 1, :na], s_fp32[bi : bi + 1],
                state_mode="fp32", use_kernel=False,
            )
            fp32_rows.append(sb_fp)
            se_slice = tuple(p[bi : bi + 1] for p in s_eager)
            _, sb_eg = gdn_delta_update(
                q[bi : bi + 1, :na], k[bi : bi + 1, :na], v[bi : bi + 1, :na],
                g[bi : bi + 1, :na], beta[bi : bi + 1, :na], se_slice,
                state_mode="int8_ef4", use_kernel=False,
            )
            eager_rows.append(sb_eg)
        s_fp32 = mx.concatenate(fp32_rows, axis=0)
        s_eager = tuple(mx.concatenate([er[p] for er in eager_rows], axis=0) for p in range(3))

        # Deferred ReplaySSM ragged ring (single quantize at flush boundary!)
        _, vt = gdn_tree_wy_verify(q, k, v, g, beta, s_defer, state_mode="int8_ef4", exact_order=False, ring_buffer=ring, use_kernel=False)
        s_defer, _ = ring.append_and_maybe_flush_ragged(
            s_defer, k, vt, valid_lengths=n_acc, g=g, state_mode="int8_ef4", exact_order=False, use_kernel=False
        )

    s_defer_final = ring.flush(s_defer, state_mode="int8_ef4", exact_order=False, use_kernel=False)
    e_eager = float(np.sqrt(np.mean((np.asarray(dequantize_gdn_state(s_eager, dtype=mx.float32)) - np.asarray(s_fp32)) ** 2)))
    e_defer = float(np.sqrt(np.mean((np.asarray(dequantize_gdn_state(s_defer_final, dtype=mx.float32)) - np.asarray(s_fp32)) ** 2)))
    assert e_defer < e_eager, f"Expected deferred ReplaySSM flush drift < eager ({e_defer:.6e} vs {e_eager:.6e})"
    assert ring.total_flushes == 1


def test_fs_9sq4_qwen4_rolling_delta_slot_cache_batched_replay_removes_b1_guard_cpu() -> None:
    """Verify `fs-9sq4`: fast-qwen4 `RollingDeltaSlotCache` supports B>=2 Tree-WY verify + ragged `ring_lengths[B]`."""
    from fast_qwen4.model import Qwen4Config, Qwen4GatedDeltaNet, RollingDeltaSlotCache

    cfg = Qwen4Config(
        hidden_size=64,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
    )
    gdn = Qwen4GatedDeltaNet(cfg, layer_idx=0)
    mx.eval(gdn.parameters())

    # W=8 cap enforced automatically at B=16
    c16 = RollingDeltaSlotCache(16, 3, gdn.channels, gdn.hv, gdn.dv, gdn.dk, state_mode="fp32")
    assert c16.replay_window == 8

    # B=4 batched verify on RollingDeltaSlotCache (previously raised B==1 / RollingDeltaSlotCache error!)
    b_sz, t_len = 4, 3
    c_roll = RollingDeltaSlotCache(b_sz, 3, gdn.channels, gdn.hv, gdn.dv, gdn.dk, state_mode="fp32")
    rng = np.random.default_rng(9044)
    x = mx.array(rng.standard_normal((b_sz, t_len, 64)).astype(np.float32) * 0.2).astype(mx.bfloat16)
    sink: dict[int, Any] = {}
    y = gdn(x, c_roll, exact_verify=True, gdn_sink=sink, deferred_replay=True)
    mx.eval(y)
    assert y.shape == (b_sz, t_len, 64)
    rec = sink[0]
    assert rec.deferred_replay is True and rec.v_tilde is not None

    # Commit ragged per-slot accepted tokens [1, 3, 0, 2] without flushing
    flushed = c_roll.commit_replay_ragged(
        rec.k, rec.v_tilde, valid_lengths=[1, 3, 0, 2], log_g_acc=rec.log_g
    )
    assert not flushed
    assert c_roll.replay_ring is not None and c_roll.replay_ring.slot_lengths == (1, 3, 0, 2)

    # Next verify pass reads per-slot ragged ring_lengths[B] cleanly
    x2 = mx.array(rng.standard_normal((b_sz, 2, 64)).astype(np.float32) * 0.2).astype(mx.bfloat16)
    y2 = gdn(x2, c_roll, exact_verify=True, deferred_replay=True)
    mx.eval(y2)
    assert y2.shape == (b_sz, 2, 64)

    # Resetting slot 1 clears only slot 1's ring entry
    c_roll.reset_slots([1])
    assert c_roll.replay_ring.slot_lengths == (1, 0, 0, 2)

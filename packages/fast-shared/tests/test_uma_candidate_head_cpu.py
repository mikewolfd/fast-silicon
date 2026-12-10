"""CPU unit tests for zero-copy UmaCandidateHeadView (`fs-9pxn`)."""

from __future__ import annotations

import types

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from fast_shared.cold_head import UMA_CANDIDATE_MAX_K, UmaCandidateHeadView


def test_uma_candidate_head_dense_bf16_and_softcap() -> None:
    mx.random.seed(7)
    emb = nn.Embedding(128, 64)
    emb.weight = emb.weight.astype(mx.bfloat16)
    mx.eval(emb.weight)

    view = UmaCandidateHeadView(emb)
    assert view.supported
    assert not view.is_quant
    assert view.vocab_size == 128
    assert view.in_dim == 64

    x = mx.random.normal((64,)).astype(mx.bfloat16)
    mx.eval(x)

    # Full GPU reference (exact BF16 matmul + FP32 softcap matching fast-gemma4)
    ref_raw = (x.reshape(1, 64) @ emb.weight.T).reshape(-1)
    mx.eval(ref_raw)
    ref_np = np.asarray(ref_raw.astype(mx.float32))
    sc = 30.0
    ref_sc = np.tanh(ref_np * (1.0 / sc)) * sc

    # Reversed strided + duplicates + out-of-bounds
    cids = np.array([100, 5, 5, -1, 128, 42, 0][::-1], dtype=np.int64)
    got_raw = view.score_1d(x, cids, softcap=None, round_to_bf16=True)
    got_sc = view.score_1d(x, cids, softcap=sc, round_to_bf16=True)
    assert got_raw is not None and got_sc is not None

    for idx, cid in enumerate(cids):
        if cid < 0 or cid >= 128:
            assert got_raw[idx] == -np.inf
            assert got_sc[idx] == -np.inf
        else:
            assert np.isclose(got_raw[idx], ref_np[cid], atol=1e-2, rtol=1e-2)
            assert np.isclose(got_sc[idx], ref_sc[cid], atol=1e-2, rtol=1e-2)


def test_uma_candidate_head_quantized_4bit_and_8bit_parity() -> None:
    for bits in (4, 8):
        mx.random.seed(11 + bits)
        w = mx.random.normal((96, 128)).astype(mx.bfloat16)
        wq, scales, biases = mx.quantize(w, group_size=64, bits=bits, mode="affine")
        mx.eval(wq, scales, biases)
        mod = types.SimpleNamespace(
            weight=wq,
            scales=scales,
            biases=biases,
            group_size=64,
            bits=bits,
            mode="affine",
            is_quantized=True,
        )
        view = UmaCandidateHeadView(mod)
        assert view.supported and view.is_quant and view.bits == bits

        x = mx.random.normal((128,)).astype(mx.bfloat16)
        mx.eval(x)
        ref = mx.quantized_matmul(
            x.reshape(1, 128),
            wq,
            scales=scales,
            biases=biases,
            transpose=True,
            group_size=64,
            bits=bits,
            mode="affine",
        ).reshape(-1)
        mx.eval(ref)
        ref_np = np.asarray(ref.astype(mx.float32))

        cids = np.array([95, 17, 0, 17, 63], dtype=np.int32)
        got = view.score_1d(x, cids, round_to_bf16=True)
        assert got is not None
        assert np.max(np.abs(got - ref_np[cids])) <= 5e-2


def test_uma_candidate_head_boundaries_and_fallback_guards() -> None:
    mx.random.seed(19)
    emb = nn.Embedding(256, 64)
    mx.eval(emb.weight)
    view = UmaCandidateHeadView(emb)
    x = mx.random.normal((64,)).astype(mx.float32)
    mx.eval(x)

    # Empty & all-OOB
    empty = view.score_1d(x, np.array([], dtype=np.int32))
    assert empty is not None and empty.shape == (0,)
    oob = view.score_1d(x, np.array([-3, 256, 999], dtype=np.int32))
    assert oob is not None and np.all(oob == -np.inf)

    # K > max_k returns None (defers to GPU MLX)
    assert view.score_1d(x, np.arange(UMA_CANDIDATE_MAX_K + 1, dtype=np.int32)) is None

    # Wrong input dim returns None
    bad_x = mx.zeros((32,), dtype=mx.float32)
    mx.eval(bad_x)
    assert view.score_1d(bad_x, np.array([0, 1], dtype=np.int32)) is None

    # Biased linear & unsupported quant mode rejected cleanly
    lin = nn.Linear(64, 32, bias=True)
    mx.eval(lin.weight, lin.bias)
    assert not UmaCandidateHeadView(lin).supported

    mxfp4_stub = types.SimpleNamespace(
        weight=mx.zeros((32, 4), dtype=mx.uint32),
        scales=mx.zeros((32, 1), dtype=mx.uint8),
        biases=None,
        group_size=32,
        bits=4,
        mode="mxfp4",
        is_quantized=True,
    )
    assert not UmaCandidateHeadView(mxfp4_stub).supported

    # Permutation support (`old_to_perm`)
    perm = np.arange(255, -1, -1, dtype=np.int32)
    emb.old_to_perm = perm
    pview = UmaCandidateHeadView(emb)
    assert pview.supported
    w_np = np.asarray(emb.weight)
    x_np = np.asarray(x)
    got_p = pview.score_1d(x, np.array([0, 7], dtype=np.int32))
    assert got_p is not None
    np.testing.assert_allclose(got_p, np.array([w_np[255] @ x_np, w_np[248] @ x_np]), atol=1e-5)


# ---------------------------------------------------------------------------
# fs-3mg8: O(K) Native Candidate Slicing & Single-Pass `@mx.custom_function` Chunked Head
# ---------------------------------------------------------------------------


def _with_cpu_device(fn):
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        return fn()
    finally:
        mx.set_default_device(prev)


def test_chunked_head_lazy_exports_preserve_mlx_free_import_cpu() -> None:
    """`import fast_shared` stays 100% MLX-free while lazily exposing `fast_shared.chunked_head`."""
    import os
    from pathlib import Path
    import subprocess
    import sys

    import fast_shared
    from fast_shared import chunked_head as ch_mod

    for sym in ch_mod.__all__:
        assert sym in fast_shared.__all__
        assert getattr(fast_shared, sym) is getattr(ch_mod, sym)

    env = dict(os.environ)
    src_root = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = f"{src_root}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_root
    code = (
        "import sys\n"
        "for m in ('mlx', 'mlx.core', 'mlx.nn'):\n"
        "    sys.modules[m] = None\n"
        "import fast_shared\n"
        "assert 'fast_shared.chunked_head' not in sys.modules\n"
        "try:\n"
        "    _ = fast_shared.chunked_ce_loss\n"
        "except ImportError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('Expected ImportError when mlx missing')\n"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"stderr={res.stderr}"


def test_project_candidate_head_rows_zero_ulp_parity_and_custom_fallback_cpu() -> None:
    """Verify `0.0 ULP` parity across dense BF16/FP16, tied emb, Q4/Q8, bias, softcap, and safe fallback."""
    from fast_shared.chunked_head import is_sliceable_lm_head, project_candidate_head_rows

    def _run() -> None:
        mx.random.seed(2026)
        v_dim, d_dim = 256, 128
        cids_np = np.array([0, 7, 13, 64, 127, 127, 255], dtype=np.int32)
        cids_mx = mx.array(cids_np, dtype=mx.int32)

        # 1. Dense nn.Linear (bias=False & bias=True) across BF16, FP16, FP32
        for dt in (mx.bfloat16, mx.float16, mx.float32):
            h = (mx.random.normal((3, 2, d_dim)) * 0.5).astype(dt)
            for has_bias in (False, True):
                lin = nn.Linear(d_dim, v_dim, bias=has_bias)
                lin.weight = (mx.random.normal((v_dim, d_dim)) * 0.1).astype(dt)
                if has_bias:
                    lin.bias = (mx.random.normal((v_dim,)) * 0.2).astype(dt)
                assert is_sliceable_lm_head(lin)
                ref = mx.take(lin(h), cids_mx, axis=-1)
                got = project_candidate_head_rows(lin, h, cids_mx, precision="native")
                assert got is not None
                mx.eval(ref, got)
                if dt in (mx.bfloat16, mx.float16):
                    assert bool(mx.array_equal(got, ref).item()), f"Non-zero ULP for dense {dt} bias={has_bias}"
                else:
                    assert float(mx.max(mx.abs(got - ref)).item()) <= 1e-5

                # Softcap parity (Gemma-4 exact formula; allow 1 FP32 ULP ~3e-8 from SIMD tanhf tail)
                cap = 30.0
                ref_sc = mx.tanh(ref.astype(mx.float32) * (1.0 / cap)) * cap  # guard: allow-fp32
                got_sc = project_candidate_head_rows(lin, h, cids_mx, precision="native", softcap=cap)
                assert got_sc is not None
                mx.eval(ref_sc, got_sc)
                tol = 1e-6 if dt in (mx.bfloat16, mx.float16) else 1e-5
                assert float(mx.max(mx.abs(got_sc - ref_sc)).item()) <= tol

        # 2. Tied nn.Embedding & bound as_linear
        emb = nn.Embedding(v_dim, d_dim)
        emb.weight = (mx.random.normal((v_dim, d_dim)) * 0.1).astype(mx.bfloat16)
        h_bf = (mx.random.normal((2, 1, d_dim)) * 0.5).astype(mx.bfloat16)
        ref_e = mx.take(emb.as_linear(h_bf), cids_mx, axis=-1)
        got_e1 = project_candidate_head_rows(emb, h_bf, cids_mx, precision="native")
        got_e2 = project_candidate_head_rows(emb.as_linear, h_bf, cids_mx, precision="native")
        assert got_e1 is not None and got_e2 is not None
        mx.eval(ref_e, got_e1, got_e2)
        assert bool(mx.array_equal(got_e1, ref_e).item())
        assert bool(mx.array_equal(got_e2, ref_e).item())

        # 3. Quantized Q4 & Q8 (nn.QuantizedLinear with/without bias & nn.QuantizedEmbedding)
        for bits in (4, 8):
            for dt in (mx.bfloat16, mx.float16):
                h_q = (mx.random.normal((2, 1, d_dim)) * 0.5).astype(dt)
                for has_bias in (False, True):
                    lin_q = nn.Linear(d_dim, v_dim, bias=has_bias)
                    lin_q.weight = (mx.random.normal((v_dim, d_dim)) * 0.1).astype(dt)
                    if has_bias:
                        lin_q.bias = (mx.random.normal((v_dim,)) * 0.1).astype(dt)
                    ql = nn.QuantizedLinear.from_linear(lin_q, group_size=64, bits=bits, mode="affine")
                    assert is_sliceable_lm_head(ql)
                    ref_q = mx.take(ql(h_q), cids_mx, axis=-1)
                    got_q = project_candidate_head_rows(ql, h_q, cids_mx, precision="native")
                    assert got_q is not None
                    mx.eval(ref_q, got_q)
                    assert bool(mx.array_equal(got_q, ref_q).item()), f"Q{bits} {dt} bias={has_bias} drift"

                    # FP32 precision mode matches dequantized FP32 dot product
                    w_deq = mx.dequantize(
                        mx.take(ql.weight, cids_mx, axis=0),
                        mx.take(ql.scales, cids_mx, axis=0),
                        mx.take(ql.biases, cids_mx, axis=0),
                        group_size=64,
                        bits=bits,
                        mode="affine",
                        dtype=mx.float32,  # guard: allow-fp32
                    )
                    ref_f32 = mx.matmul(h_q.astype(mx.float32), w_deq.T)  # guard: allow-fp32
                    if has_bias:
                        ref_f32 = ref_f32 + mx.take(ql.bias, cids_mx, axis=0).astype(mx.float32)  # guard: allow-fp32
                    got_f32 = project_candidate_head_rows(ql, h_q, cids_mx, precision="fp32")
                    assert got_f32 is not None and got_f32.dtype == mx.float32
                    mx.eval(ref_f32, got_f32)
                    assert float(mx.max(mx.abs(got_f32 - ref_f32)).item()) <= 1e-5

            qemb = nn.QuantizedEmbedding.from_embedding(emb, group_size=64, bits=bits, mode="affine")
            ref_qe = mx.take(qemb.as_linear(h_bf), cids_mx, axis=-1)
            got_qe = project_candidate_head_rows(qemb, h_bf, cids_mx, precision="native")
            assert got_qe is not None
            mx.eval(ref_qe, got_qe)
            assert bool(mx.array_equal(got_qe, ref_qe).item())

        # 4. Empty & OOB candidate IDs
        empty_out = project_candidate_head_rows(emb, h_bf, [], precision="native")
        assert empty_out is not None and empty_out.shape == (2, 1, 0)
        oob_partial = project_candidate_head_rows(emb, h_bf, [-1, 5, 999], precision="native")
        assert oob_partial is not None
        mx.eval(oob_partial)
        oob_np = np.asarray(oob_partial.astype(mx.float32))  # guard: allow-fp32
        assert np.all(np.isneginf(oob_np[..., 0])) and np.all(np.isneginf(oob_np[..., 2]))
        assert np.all(np.isfinite(oob_np[..., 1]))

        oob_all = project_candidate_head_rows(emb, h_bf, [-5, 300], precision="native")
        assert oob_all is not None and oob_all.dtype == h_bf.dtype
        mx.eval(oob_all)
        assert bool(np.all(np.isneginf(np.asarray(oob_all.astype(mx.float32)))))  # guard: allow-fp32

        # 5. Unrecognized custom/wrapped nn.Module subclass MUST return None (safe fallback)
        class _CustomWrappedHead(nn.Module):
            def __init__(self, inner: nn.Linear) -> None:
                super().__init__()
                self.weight = inner.weight
                self.inner = inner

            def __call__(self, x: mx.array) -> mx.array:
                return self.inner(x) * 2.0 + 1.0

        custom = _CustomWrappedHead(nn.Linear(d_dim, v_dim, bias=False))
        assert not is_sliceable_lm_head(custom)
        assert project_candidate_head_rows(custom, h_bf, cids_mx, precision="native") is None

    _with_cpu_device(_run)


def _finite_diff_grad(loss_fn, h_f32: mx.array, *, eps: float = 1e-3, coords: list[tuple[int, int]]) -> list[float]:
    h_np = np.asarray(h_f32, dtype=np.float32).copy()
    out: list[float] = []
    for r, c in coords:
        hp = h_np.copy()
        hm = h_np.copy()
        hp[r, c] += eps
        hm[r, c] -= eps
        lp = loss_fn(mx.array(hp, dtype=mx.float32))  # guard: allow-fp32
        lm = loss_fn(mx.array(hm, dtype=mx.float32))  # guard: allow-fp32
        mx.eval(lp, lm)  # guard: allow-eval
        out.append((float(lp.item()) - float(lm.item())) / (2.0 * eps))
    return out


def test_chunked_ce_loss_forward_backward_and_finite_diff_parity_cpu() -> None:
    """Verify exact forward + MLX autograd + finite-difference parity for `chunked_ce_loss`."""
    from fast_shared.chunked_head import chunked_ce_loss

    def _run() -> None:
        mx.random.seed(101)
        m_tot, d_dim, v_dim = 41, 64, 128
        h_f32 = mx.random.normal((m_tot, d_dim)).astype(mx.float32) * 0.4  # guard: allow-fp32
        y_raw = mx.random.randint(0, v_dim, (m_tot,)).astype(mx.int32)
        y_ign_np = np.asarray(y_raw).copy()
        y_ign_np[::5] = -100
        y_ign = mx.array(y_ign_np, dtype=mx.int32)
        valid_mask = mx.array((np.arange(m_tot) % 4 != 0).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
        tok_w = mx.array(np.linspace(0.5, 1.5, m_tot, dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
        tok_w = tok_w / mx.sum(tok_w)

        lin = nn.Linear(d_dim, v_dim, bias=True)
        lin.weight = (mx.random.normal((v_dim, d_dim)) * 0.1).astype(mx.float32)  # guard: allow-fp32
        lin.bias = (mx.random.normal((v_dim,)) * 0.1).astype(mx.float32)  # guard: allow-fp32

        emb = nn.Embedding(v_dim, d_dim)
        emb.weight = (mx.random.normal((v_dim, d_dim)) * 0.1).astype(mx.float32)  # guard: allow-fp32

        lin_bf = nn.Linear(d_dim, v_dim, bias=True)
        lin_bf.weight = lin.weight.astype(mx.bfloat16)
        lin_bf.bias = lin.bias.astype(mx.bfloat16)
        ql4 = nn.QuantizedLinear.from_linear(lin_bf, group_size=64, bits=4, mode="affine")
        ql8 = nn.QuantizedLinear.from_linear(lin_bf, group_size=64, bits=8, mode="affine")

        w_cap = mx.array(lin.weight)
        b_cap = mx.array(lin.bias)

        def _custom_callable(x: mx.array) -> mx.array:
            return x @ w_cap.T + b_cap

        mx.eval(h_f32, y_raw, y_ign, valid_mask, tok_w, lin.weight, lin.bias, emb.weight, ql4.weight, ql8.weight)

        cases = [
            ("dense_bias_f32", lin, h_f32, y_raw, None, None, None, None, "mean", 1e-5),
            ("dense_softcap_ignore", lin, h_f32, y_ign, 30.0, -100, None, None, "mean", 1e-5),
            ("tied_as_linear_mask", emb.as_linear, h_f32, y_raw, 30.0, None, valid_mask, None, "mean", 1e-5),
            ("callable_weighted_sum", _custom_callable, h_f32, y_raw, 30.0, None, None, tok_w, "sum", 1e-5),
            ("q4_bf16_softcap", ql4, h_f32.astype(mx.bfloat16), y_raw, 30.0, None, valid_mask, None, "mean", 5e-3),
            ("q8_bf16_nosoftcap", ql8, h_f32.astype(mx.bfloat16), y_ign, None, -100, None, None, "mean", 5e-3),
        ]

        for name, head, h_in, y_in, sc, ign, vm, tw, red, tol in cases:
            def _ref_fn(hx: mx.array) -> mx.array:
                z = head(hx).astype(mx.float32)  # guard: allow-fp32
                if sc is not None:
                    z = mx.tanh(z * (1.0 / sc)) * sc
                y_s = mx.where(y_in != ign, y_in, mx.zeros_like(y_in)) if ign is not None else y_in
                nll = nn.losses.cross_entropy(z, y_s, reduction="none")
                w = mx.ones((m_tot,), dtype=mx.float32)  # guard: allow-fp32
                if ign is not None:
                    w = w * (y_in != ign).astype(mx.float32)  # guard: allow-fp32
                if vm is not None:
                    w = w * vm
                if tw is not None:
                    w = w * tw
                if red == "sum":
                    return mx.sum(nll * w)
                return mx.sum(nll * w) / mx.maximum(mx.sum(w), mx.array(1.0, dtype=mx.float32))  # guard: allow-fp32

            def _ch_fn(hx: mx.array) -> mx.array:
                return chunked_ce_loss(
                    head,
                    hx,
                    y_in,
                    softcap=sc,
                    ignore_index=ign,
                    valid_mask=vm,
                    token_weights=tw,
                    reduction=red,
                    chunk_size=13,
                )

            v_ref, g_ref = mx.value_and_grad(_ref_fn)(h_in)
            v_got, g_got = mx.value_and_grad(_ch_fn)(h_in)
            mx.eval(v_ref, g_ref, v_got, g_got)
            v_diff = abs(float(v_ref.item()) - float(v_got.item()))
            g_diff = float(mx.max(mx.abs(g_ref.astype(mx.float32) - g_got.astype(mx.float32))).item())  # guard: allow-fp32
            assert v_diff <= tol, f"{name}: val diff {v_diff} > {tol}"
            assert g_diff <= tol, f"{name}: grad diff {g_diff} > {tol}"

        # Numerical finite-difference verification on FP32 dense+softcap+ignore_index
        def _fd_loss(hx: mx.array) -> mx.array:
            return chunked_ce_loss(lin, hx, y_ign, softcap=30.0, ignore_index=-100, chunk_size=13)

        _, g_ana = mx.value_and_grad(_fd_loss)(h_f32)
        mx.eval(g_ana)
        coords = [(0, 0), (1, 7), (14, 31), (40, 63)]  # includes ignored row 0 and cross-chunk rows
        fd_vals = _finite_diff_grad(_fd_loss, h_f32, eps=5e-3, coords=coords)
        g_ana_np = np.asarray(g_ana, dtype=np.float32)
        for (r, c), fd_v in zip(coords, fd_vals, strict=True):
            assert abs(float(g_ana_np[r, c]) - fd_v) <= 1e-4

        # All-masked & empty edge cases: zero NaN
        all_ign = mx.full((m_tot,), -100, dtype=mx.int32)
        v_z, g_z = mx.value_and_grad(lambda hx: chunked_ce_loss(lin, hx, all_ign, ignore_index=-100, chunk_size=13))(h_f32)
        mx.eval(v_z, g_z)
        assert float(v_z.item()) == 0.0 and float(mx.max(mx.abs(g_z)).item()) == 0.0

        h_empty = mx.zeros((0, d_dim), dtype=mx.float32)  # guard: allow-fp32
        y_empty = mx.zeros((0,), dtype=mx.int32)
        v_e, g_e = mx.value_and_grad(lambda hx: chunked_ce_loss(lin, hx, y_empty, chunk_size=13))(h_empty)
        mx.eval(v_e, g_e)
        assert float(v_e.item()) == 0.0 and g_e.shape == (0, d_dim)

    _with_cpu_device(_run)


def test_chunked_forward_kl_loss_all_modes_and_finite_diff_cpu() -> None:
    """Verify exact forward + MLX autograd + finite-diff parity for top-K, streaming `teacher_h`, and full logits KL."""
    from fast_shared.chunked_head import chunked_forward_kl_loss

    def _run() -> None:
        mx.random.seed(202)
        m_tot, d_dim, v_dim, k_top = 37, 64, 128, 12
        h_s = mx.random.normal((m_tot, d_dim)).astype(mx.float32) * 0.4  # guard: allow-fp32
        h_t = mx.random.normal((m_tot, d_dim)).astype(mx.float32) * 0.4  # guard: allow-fp32
        valid_mask = mx.array((np.arange(m_tot) % 5 != 0).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32

        lin = nn.Linear(d_dim, v_dim, bias=True)
        lin.weight = (mx.random.normal((v_dim, d_dim)) * 0.1).astype(mx.float32)  # guard: allow-fp32
        lin.bias = (mx.random.normal((v_dim,)) * 0.1).astype(mx.float32)  # guard: allow-fp32

        # Teacher logits & top-K targets
        zt = lin(h_t)
        zt_sc = mx.tanh(zt * (1.0 / 30.0)) * 30.0
        pt_full = mx.softmax(zt_sc, axis=-1, precise=True)
        top_ids = mx.argpartition(-zt_sc, kth=k_top, axis=-1)[:, :k_top].astype(mx.int32)
        top_probs = mx.take_along_axis(pt_full, top_ids, axis=-1)
        top_probs = top_probs / mx.sum(top_probs, axis=-1, keepdims=True)
        mx.eval(h_s, h_t, valid_mask, lin.weight, lin.bias, zt, top_ids, top_probs)

        # 1. Top-K KL (dense, softcap=30, temperature=1.5, valid_mask, include_teacher_entropy=True)
        def _ref_topk(hx: mx.array) -> mx.array:
            z = mx.tanh(lin(hx) * (1.0 / 30.0)) * 30.0 * (1.0 / 1.5)
            lse = mx.logsumexp(z, axis=-1)
            z_k = mx.take_along_axis(z, top_ids, axis=-1)
            ent_p = -mx.sum(top_probs * mx.log(mx.maximum(top_probs, mx.array(1e-12, dtype=mx.float32))), axis=-1)  # guard: allow-fp32
            kl = (lse - mx.sum(top_probs * z_k, axis=-1)) - ent_p
            return mx.sum(kl * valid_mask) / mx.sum(valid_mask)

        def _ch_topk(hx: mx.array) -> mx.array:
            return chunked_forward_kl_loss(
                lin,
                hx,
                topk_ids=top_ids,
                topk_probs=top_probs,
                softcap=30.0,
                temperature=1.5,
                valid_mask=valid_mask,
                include_teacher_entropy=True,
                chunk_size=11,
            )

        v_r, g_r = mx.value_and_grad(_ref_topk)(h_s)
        v_g, g_g = mx.value_and_grad(_ch_topk)(h_s)
        mx.eval(v_r, g_r, v_g, g_g)
        assert abs(float(v_r.item()) - float(v_g.item())) <= 1e-5
        assert float(mx.max(mx.abs(g_r - g_g)).item()) <= 1e-5

        # Duplicate token IDs in topk_ids with renormalize_topk=False + generic callable (fused KL+CE pattern!)
        dup_ids = mx.concatenate([top_ids, top_ids[:, :1]], axis=-1)
        dup_probs = mx.concatenate([top_probs * 0.7, mx.full((m_tot, 1), 0.3, dtype=mx.float32)], axis=-1)  # guard: allow-fp32
        w_cap, b_cap = mx.array(lin.weight), mx.array(lin.bias)
        _call_head = lambda x: x @ w_cap.T + b_cap

        def _ref_dup(hx: mx.array) -> mx.array:
            z = mx.tanh(_call_head(hx) * (1.0 / 30.0)) * 30.0
            lse = mx.logsumexp(z, axis=-1, keepdims=True)
            logp = mx.take_along_axis(z, dup_ids, axis=-1) - lse
            return mx.sum(-mx.sum(dup_probs * logp, axis=-1))

        v_rd, g_rd = mx.value_and_grad(_ref_dup)(h_s)
        v_gd, g_gd = mx.value_and_grad(
            lambda hx: chunked_forward_kl_loss(
                _call_head,
                hx,
                topk_ids=dup_ids,
                topk_probs=dup_probs,
                softcap=30.0,
                reduction="sum",
                include_teacher_entropy=False,
                renormalize_topk=False,
                chunk_size=11,
            )
        )(h_s)
        mx.eval(v_rd, g_rd, v_gd, g_gd)
        assert np.isclose(float(v_rd.item()), float(v_gd.item()), rtol=1e-5, atol=1e-5)
        assert float(mx.max(mx.abs(g_rd - g_gd)).item()) <= 1e-5

        # 2. Full-vocab KL via streaming `teacher_h` AND precomputed `teacher_logits`
        def _ref_full(hx: mx.array) -> mx.array:
            zs = mx.tanh(lin(hx) * (1.0 / 30.0)) * 30.0
            lse_s = mx.logsumexp(zs, axis=-1, keepdims=True)
            lse_t = mx.logsumexp(zt_sc, axis=-1, keepdims=True)
            p = mx.exp(zt_sc - lse_t)
            kl = mx.sum(p * ((zt_sc - lse_t) - (zs - lse_s)), axis=-1)
            return mx.mean(kl)

        v_rf, g_rf = mx.value_and_grad(_ref_full)(h_s)
        v_th, g_th = mx.value_and_grad(
            lambda hx: chunked_forward_kl_loss(lin, hx, teacher_h=h_t, softcap=30.0, chunk_size=11)
        )(h_s)
        v_tl, g_tl = mx.value_and_grad(
            lambda hx: chunked_forward_kl_loss(lin, hx, teacher_logits=zt, softcap=30.0, chunk_size=11)
        )(h_s)
        mx.eval(v_rf, g_rf, v_th, g_th, v_tl, g_tl)
        assert abs(float(v_rf.item()) - float(v_th.item())) <= 1e-5
        assert float(mx.max(mx.abs(g_rf - g_th)).item()) <= 1e-5
        assert abs(float(v_rf.item()) - float(v_tl.item())) <= 1e-5
        assert float(mx.max(mx.abs(g_rf - g_tl)).item()) <= 1e-5

        # Finite-difference check on streaming teacher_h KL
        coords = [(0, 2), (12, 19), (36, 63)]
        fd_vals = _finite_diff_grad(
            lambda hx: chunked_forward_kl_loss(lin, hx, teacher_h=h_t, softcap=30.0, chunk_size=11),
            h_s,
            eps=1e-3,
            coords=coords,
        )
        g_th_np = np.asarray(g_th, dtype=np.float32)
        for (r, c), fd_v in zip(coords, fd_vals, strict=True):
            assert abs(float(g_th_np[r, c]) - fd_v) <= 1e-4

    _with_cpu_device(_run)


def test_chunked_dynamic_kl_loss_onq_parity_and_finite_diff_cpu() -> None:
    """Verify exact OnQ (`arXiv:2610.29378` Eq. 3) forward, autograd, and finite-diff parity across modes."""
    from fast_shared.chunked_head import chunked_dynamic_kl_loss

    def _run() -> None:
        mx.random.seed(303)
        m_tot, d_dim, v_dim, k_t, k_s = 29, 64, 96, 8, 8
        h_s = mx.random.normal((m_tot, d_dim)).astype(mx.float32) * 0.4  # guard: allow-fp32
        h_t = mx.random.normal((m_tot, d_dim)).astype(mx.float32) * 0.4  # guard: allow-fp32
        valid_mask = mx.array((np.arange(m_tot) % 6 != 0).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32

        lin = nn.Linear(d_dim, v_dim, bias=True)
        lin.weight = (mx.random.normal((v_dim, d_dim)) * 0.12).astype(mx.float32)  # guard: allow-fp32
        lin.bias = (mx.random.normal((v_dim,)) * 0.1).astype(mx.float32)  # guard: allow-fp32
        mx.eval(h_s, h_t, valid_mask, lin.weight, lin.bias)

        for softcap in (None, 30.0):
            zt = lin(h_t)
            if softcap is not None:
                zt = mx.tanh(zt * (1.0 / softcap)) * softcap
            t_lse = mx.logsumexp(zt, axis=-1)
            pt_full = mx.exp(zt - t_lse[:, None])
            t_ids = mx.argpartition(-zt, kth=k_t, axis=-1)[:, :k_t].astype(mx.int32)
            t_probs = mx.take_along_axis(pt_full, t_ids, axis=-1)
            mx.eval(zt, t_lse, t_ids, t_probs)

            for mode in ("dynamic", "forward", "reverse"):
                def _ref_onq(hx: mx.array) -> mx.array:
                    zs = lin(hx)
                    if softcap is not None:
                        zs = mx.tanh(zs * (1.0 / softcap)) * softcap
                    lse_s = mx.logsumexp(zs, axis=-1)
                    s_ids = mx.stop_gradient(mx.argpartition(-zs, kth=k_s, axis=-1)[:, :k_s].astype(mx.int32))
                    p_on_s = mx.stop_gradient(mx.take_along_axis(pt_full, s_ids, axis=-1))
                    is_new = mx.stop_gradient(mx.all(s_ids[:, :, None] != t_ids[:, None, :], axis=-1).astype(mx.float32))  # guard: allow-fp32
                    m_cand = mx.concatenate([mx.ones((m_tot, k_t), dtype=mx.float32), is_new], axis=-1)  # guard: allow-fp32
                    cand_ids = mx.concatenate([t_ids, s_ids], axis=-1)
                    p_cand_raw = mx.concatenate([t_probs, p_on_s], axis=-1) * m_cand

                    z_cand = mx.take_along_axis(zs, cand_ids, axis=-1)
                    log_q_cand = z_cand - lse_s[:, None]
                    q_cand = mx.exp(log_q_cand) * m_cand

                    z_tail = mx.put_along_axis(zs, cand_ids, mx.full(cand_ids.shape, -mx.inf, dtype=mx.float32), axis=-1)  # guard: allow-fp32
                    log_q_bot = mx.logsumexp(z_tail, axis=-1) - lse_s
                    q_bot = mx.exp(log_q_bot)

                    eps_t = 1e-8
                    p_bot_raw = mx.maximum(mx.array(0.0, dtype=mx.float32), mx.array(1.0, dtype=mx.float32) - mx.sum(p_cand_raw, axis=-1))  # guard: allow-fp32
                    card_s = mx.sum(m_cand, axis=-1) + 1.0
                    norm_t = 1.0 + card_s * eps_t
                    p_bar_cand = ((p_cand_raw + eps_t) / norm_t[:, None]) * m_cand
                    p_bar_bot = (p_bot_raw + eps_t) / norm_t
                    log_p_cand = mx.log(mx.maximum(p_bar_cand, mx.array(1e-30, dtype=mx.float32))) * m_cand  # guard: allow-fp32
                    log_p_bot = mx.log(mx.maximum(p_bar_bot, mx.array(1e-30, dtype=mx.float32)))  # guard: allow-fp32

                    if mode == "dynamic":
                        a_cand = mx.stop_gradient(p_bar_cand / mx.maximum(p_bar_cand + q_cand, mx.array(1e-30, dtype=mx.float32))) * m_cand  # guard: allow-fp32
                        a_bot = mx.stop_gradient(p_bar_bot / mx.maximum(p_bar_bot + q_bot, mx.array(1e-30, dtype=mx.float32)))  # guard: allow-fp32
                    elif mode == "forward":
                        a_cand = m_cand
                        a_bot = mx.ones((m_tot,), dtype=mx.float32)  # guard: allow-fp32
                    else:
                        a_cand = mx.zeros_like(m_cand)
                        a_bot = mx.zeros((m_tot,), dtype=mx.float32)  # guard: allow-fp32

                    d_c = log_p_cand - log_q_cand
                    l_c = mx.sum(m_cand * (a_cand * p_bar_cand * d_c - (1.0 - a_cand) * q_cand * d_c), axis=-1)
                    d_b = log_p_bot - log_q_bot
                    l_b = a_bot * p_bar_bot * d_b - (1.0 - a_bot) * q_bot * d_b
                    return mx.sum((l_c + l_b) * valid_mask) / mx.sum(valid_mask)

                def _ch_onq(hx: mx.array) -> mx.array:
                    return chunked_dynamic_kl_loss(
                        lin,
                        hx,
                        h_t,
                        t_lse,
                        t_ids,
                        t_probs,
                        softcap=softcap,
                        valid_mask=valid_mask,
                        k_cand=k_s,
                        eps_t=1e-8,
                        mode=mode,
                        chunk_size=10,
                    )

                v_r, g_r = mx.value_and_grad(_ref_onq)(h_s)
                v_g, g_g = mx.value_and_grad(_ch_onq)(h_s)
                mx.eval(v_r, g_r, v_g, g_g)
                assert abs(float(v_r.item()) - float(v_g.item())) <= 1e-5, f"sc={softcap} mode={mode}"
                assert float(mx.max(mx.abs(g_r - g_g)).item()) <= 1e-5, f"sc={softcap} mode={mode}"

        # Also verify quantized Q4 head path & generic callable path run cleanly with tight parity
        lin_bf = nn.Linear(d_dim, v_dim, bias=False)
        lin_bf.weight = lin.weight.astype(mx.bfloat16)
        ql4 = nn.QuantizedLinear.from_linear(lin_bf, group_size=64, bits=4, mode="affine")
        h_s_bf = h_s.astype(mx.bfloat16)
        h_t_bf = h_t.astype(mx.bfloat16)
        zt_q = ql4(h_t_bf).astype(mx.float32)  # guard: allow-fp32
        t_lse_q = mx.logsumexp(zt_q, axis=-1)
        pt_q = mx.exp(zt_q - t_lse_q[:, None])
        t_ids_q = mx.argpartition(-zt_q, kth=k_t, axis=-1)[:, :k_t].astype(mx.int32)
        t_probs_q = mx.take_along_axis(pt_q, t_ids_q, axis=-1)
        mx.eval(ql4.weight, ql4.scales, ql4.biases, h_s_bf, h_t_bf, t_lse_q, t_ids_q, t_probs_q)

        v_q, g_q = mx.value_and_grad(
            lambda hx: chunked_dynamic_kl_loss(
                ql4, hx, h_t_bf, t_lse_q, t_ids_q, t_probs_q, k_cand=k_s, chunk_size=10
            )
        )(h_s_bf)
        v_q_call, g_q_call = mx.value_and_grad(
            lambda hx: chunked_dynamic_kl_loss(
                lambda x: ql4(x), hx, h_t_bf, t_lse_q, t_ids_q, t_probs_q, k_cand=k_s, chunk_size=10
            )
        )(h_s_bf)
        mx.eval(v_q, g_q, v_q_call, g_q_call)
        assert abs(float(v_q.item()) - float(v_q_call.item())) <= 1e-4
        assert float(mx.max(mx.abs(g_q.astype(mx.float32) - g_q_call.astype(mx.float32))).item()) <= 5e-3  # guard: allow-fp32

        # Finite-difference check on forward mode (smooth alpha=1, no stop-grad jump on alpha)
        zt0 = lin(h_t)
        lse0 = mx.logsumexp(zt0, axis=-1)
        pt0 = mx.exp(zt0 - lse0[:, None])
        tid0 = mx.argpartition(-zt0, kth=k_t, axis=-1)[:, :k_t].astype(mx.int32)
        tp0 = mx.take_along_axis(pt0, tid0, axis=-1)
        mx.eval(lse0, tid0, tp0)

        def _fd_dyn(hx: mx.array) -> mx.array:
            return chunked_dynamic_kl_loss(
                lin, hx, h_t, lse0, tid0, tp0, k_cand=k_s, mode="forward", chunk_size=10
            )

        _, g_fd_ana = mx.value_and_grad(_fd_dyn)(h_s)
        mx.eval(g_fd_ana)
        coords = [(1, 0), (11, 20), (28, 63)]
        fd_vals = _finite_diff_grad(_fd_dyn, h_s, eps=1e-4, coords=coords)
        g_np = np.asarray(g_fd_ana, dtype=np.float32)
        for (r, c), fd_v in zip(coords, fd_vals, strict=True):
            assert abs(float(g_np[r, c]) - fd_v) <= 2e-4

    _with_cpu_device(_run)


def test_chunked_head_analytical_and_live_peak_memory_reduction_cpu() -> None:
    """Verify analytical `32x` and live MLX `>= 10x` transient logit RAM cut for CE and Forward KL."""
    from fast_shared.chunked_head import chunked_ce_loss, chunked_forward_kl_loss

    # 1. Analytical check matching probe_t2_analytical.json (B*T=2048, V=248,320, chunk_size=64 -> 32.0x)
    bt, v_qwen, cs = 2048, 248320, 64
    full_single_fp32_bytes = bt * v_qwen * 4
    chunk_single_fp32_bytes = cs * v_qwen * 4
    assert full_single_fp32_bytes / chunk_single_fp32_bytes == 32.0
    assert full_single_fp32_bytes / (1024**3) > 1.89
    assert chunk_single_fp32_bytes / (1024**2) < 61.0

    # 2. Live MLX CPU peak memory check (M=1024, D=128, V=32768, chunk_size=32)
    def _run() -> None:
        mx.random.seed(404)
        m_tot, d_dim, v_dim = 1024, 128, 32768
        w = (mx.random.normal((v_dim, d_dim)) * 0.02).astype(mx.bfloat16)
        h_s = (mx.random.normal((m_tot, d_dim)) * 0.5).astype(mx.bfloat16)
        h_t = (mx.random.normal((m_tot, d_dim)) * 0.5).astype(mx.bfloat16)
        y = mx.random.randint(0, v_dim, (m_tot,)).astype(mx.int32)
        mx.eval(w, h_s, h_t, y)

        def _measure_peak_delta(fn) -> tuple[mx.array, mx.array, int]:
            mx.clear_cache()
            mx.reset_peak_memory()
            base = mx.get_active_memory()
            val, grad = mx.value_and_grad(fn)(h_s)
            mx.eval(val, grad)
            peak_delta = mx.get_peak_memory() - base
            return val, grad, peak_delta

        v_ce_ref, g_ce_ref, peak_ce_ref = _measure_peak_delta(
            lambda hx: nn.losses.cross_entropy((hx @ w.T).astype(mx.float32), y, reduction="mean")  # guard: allow-fp32
        )
        v_ce_ch, g_ce_ch, peak_ce_ch = _measure_peak_delta(
            lambda hx: chunked_ce_loss(w, hx, y, chunk_size=32)
        )
        assert abs(float(v_ce_ref.item()) - float(v_ce_ch.item())) <= 1e-4
        assert float(mx.max(mx.abs(g_ce_ref.astype(mx.float32) - g_ce_ch.astype(mx.float32))).item()) <= 1e-4  # guard: allow-fp32
        ce_ratio = float(peak_ce_ref) / float(max(1, peak_ce_ch))
        assert ce_ratio >= 10.0, f"Expected >=10x live CE peak RAM cut, got {ce_ratio:.2f}x ({peak_ce_ref} vs {peak_ce_ch})"

        def _kl_unchunked(hx: mx.array) -> mx.array:
            zs = (hx @ w.T).astype(mx.float32)  # guard: allow-fp32
            zt = mx.stop_gradient((h_t @ w.T).astype(mx.float32))  # guard: allow-fp32
            lse_s = mx.logsumexp(zs, axis=-1, keepdims=True)
            lse_t = mx.logsumexp(zt, axis=-1, keepdims=True)
            p = mx.exp(zt - lse_t)
            return mx.mean((lse_s[:, 0] - lse_t[:, 0]) + mx.sum(p * (zt - zs), axis=-1))

        v_kl_ref, g_kl_ref, peak_kl_ref = _measure_peak_delta(_kl_unchunked)
        v_kl_ch, g_kl_ch, peak_kl_ch = _measure_peak_delta(
            lambda hx: chunked_forward_kl_loss(w, hx, teacher_h=h_t, chunk_size=32)
        )
        assert abs(float(v_kl_ref.item()) - float(v_kl_ch.item())) <= 1e-4
        assert float(mx.max(mx.abs(g_kl_ref.astype(mx.float32) - g_kl_ch.astype(mx.float32))).item()) <= 1e-4  # guard: allow-fp32
        kl_ratio = float(peak_kl_ref) / float(max(1, peak_kl_ch))
        assert kl_ratio >= 10.0, f"Expected >=10x live KL peak RAM cut, got {kl_ratio:.2f}x ({peak_kl_ref} vs {peak_kl_ch})"

    _with_cpu_device(_run)


def test_review_p0_mx_array_oob_and_p1_permuted_cold_headrows_mpp_cpu(tmp_path) -> None:
    """Verify P0 (mx.array OOB masking, zero -1 wrap/SIGSEGV), P1 #3 (permuted/cold bias), P2 exact-type guards."""
    from fast_shared.chunked_head import is_sliceable_lm_head, project_candidate_head_rows
    from fast_shared.cold_head import ColdLMHead, HeadRows
    from fast_shared.mpp_linear import MppPackState, MppQuantizedLinear

    def _run() -> None:
        mx.random.seed(606)
        v_dim, d_dim = 64, 64
        h = (mx.random.normal((2, 1, d_dim)) * 0.4).astype(mx.bfloat16)
        oob_mx = mx.array([-1, 5, 999999, 0, -50], dtype=mx.int32)
        valid_id = mx.array([5, 0], dtype=mx.int32)

        # 1. Dense + Q4 mx.array OOB masking (zero -1 wrap-around to V-1, zero crash, exact -inf)
        lin = nn.Linear(d_dim, v_dim, bias=True)
        lin.weight = (mx.random.normal((v_dim, d_dim)) * 0.1).astype(mx.bfloat16)
        lin.bias = (mx.random.normal((v_dim,)) * 0.2).astype(mx.bfloat16)
        ql4 = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4, mode="affine")
        mx.eval(h, lin.weight, lin.bias, ql4.weight, ql4.scales, ql4.biases, ql4.bias)

        for mod in (lin, ql4):
            ref_full = mod(h)
            got_oob = project_candidate_head_rows(mod, h, oob_mx, precision="native")
            assert got_oob is not None
            mx.eval(ref_full, got_oob)
            got_np = np.asarray(got_oob.astype(mx.float32))  # guard: allow-fp32
            ref_np = np.asarray(mx.take(ref_full, valid_id, axis=-1).astype(mx.float32))  # guard: allow-fp32
            assert np.all(np.isneginf(got_np[..., 0]))
            assert np.all(np.isneginf(got_np[..., 2]))
            assert np.all(np.isneginf(got_np[..., 4]))
            np.testing.assert_array_equal(got_np[..., 1], ref_np[..., 0])
            np.testing.assert_array_equal(got_np[..., 3], ref_np[..., 1])

        # 2. PermutedTiedEmbedding + explicit caller bias (indexed by original `tids`, NOT permuted `row_ids`!)
        rng = np.random.default_rng(77)
        perm_to_old = rng.permutation(v_dim).astype(np.int32)
        old_to_perm = np.empty(v_dim, dtype=np.int32)
        old_to_perm[perm_to_old] = np.arange(v_dim, dtype=np.int32)
        w_orig = (mx.random.normal((v_dim, d_dim)) * 0.1).astype(mx.bfloat16)
        bias_orig = (mx.random.normal((v_dim,)) * 0.3).astype(mx.bfloat16)
        perm_mx = mx.array(perm_to_old, dtype=mx.int32)
        w_perm = mx.take(w_orig, perm_mx, axis=0)
        wq_p, sq_p, bq_p = mx.quantize(w_perm, group_size=64, bits=4, mode="affine")
        mx.eval(w_orig, bias_orig, w_perm, wq_p, sq_p, bq_p)

        class PermutedTiedEmbedding:
            def __init__(self, is_quantized: bool) -> None:
                self.is_quantized = is_quantized
                self.full_vocab = v_dim
                self.old_to_perm_mx = mx.array(old_to_perm, dtype=mx.int32)
                if is_quantized:
                    self.weight = wq_p
                    self.scales = sq_p
                    self.biases = bq_p
                    self.group_size = 64
                    self.bits = 4
                    self.mode = "affine"
                else:
                    self.weight = w_perm

        perm_dense = PermutedTiedEmbedding(is_quantized=False)
        perm_quant = PermutedTiedEmbedding(is_quantized=True)
        cids_perm = mx.array([3, 19, 42, -1, 999], dtype=mx.int32)
        for p_mod, w_ref_fn in (
            (perm_dense, lambda x: mx.matmul(x, w_orig.T) + bias_orig),
            (
                perm_quant,
                lambda x: mx.take(
                    mx.quantized_matmul(
                        x, wq_p, scales=sq_p, biases=bq_p, transpose=True, group_size=64, bits=4, mode="affine"
                    ),
                    mx.array(old_to_perm, dtype=mx.int32),
                    axis=-1,
                )
                + bias_orig,
            ),
        ):
            for prec in ("native", "fp32"):
                got_p = project_candidate_head_rows(p_mod, h, cids_perm, precision=prec, bias=bias_orig)
                assert got_p is not None
                ref_p = mx.take(w_ref_fn(h), mx.array([3, 19, 42], dtype=mx.int32), axis=-1)
                mx.eval(got_p, ref_p)
                got_p_np = np.asarray(got_p.astype(mx.float32))  # guard: allow-fp32
                ref_p_np = np.asarray(ref_p.astype(mx.float32))  # guard: allow-fp32
                assert np.all(np.isneginf(got_p_np[..., 3])) and np.all(np.isneginf(got_p_np[..., 4]))
                tol = 0.0 if (prec == "native" and p_mod is perm_quant) else 2e-2
                assert float(np.max(np.abs(got_p_np[..., :3] - ref_p_np))) <= tol

        # 3. ColdLMHead + explicit caller bias + mx.array OOB (zero IndexError!)
        sf_path = tmp_path / "cold_head_test.safetensors"
        mx.save_safetensors(str(sf_path), {"lm_head.weight": w_orig})
        with ColdLMHead({"weight": (str(sf_path), "lm_head.weight")}, active_vocab_size=v_dim) as cold:
            assert is_sliceable_lm_head(cold)
            for prec in ("native", "fp32"):
                got_c = project_candidate_head_rows(cold, h, oob_mx, precision=prec, bias=bias_orig)
                assert got_c is not None
                ref_c = mx.take(mx.matmul(h, w_orig.T) + bias_orig, valid_id, axis=-1)
                mx.eval(got_c, ref_c)
                gc_np = np.asarray(got_c.astype(mx.float32))  # guard: allow-fp32
                rc_np = np.asarray(ref_c.astype(mx.float32))  # guard: allow-fp32
                assert np.all(np.isneginf(gc_np[..., 0]))
                assert np.all(np.isneginf(gc_np[..., 2]))
                assert np.all(np.isneginf(gc_np[..., 4]))
                tol = 0.0 if prec == "native" else 2e-2
                assert float(np.max(np.abs(gc_np[..., 1] - rc_np[..., 0]))) <= tol
                assert float(np.max(np.abs(gc_np[..., 3] - rc_np[..., 1]))) <= tol

            # Custom subclass of ColdLMHead MUST be rejected by strict exact-type guard
            class _SubCold(ColdLMHead):
                pass

            sub_cold = _SubCold({"weight": (str(sf_path), "lm_head.weight")}, active_vocab_size=v_dim)
            try:
                assert not is_sliceable_lm_head(sub_cold)
                assert project_candidate_head_rows(sub_cold, h, valid_id) is None
            finally:
                sub_cold.close()

        # 4. HeadRows padded with pad_for_qmv(8) (logical vocab 13 < padded 16 -> id 14 is OOB!)
        wq13, sq13, bq13 = mx.quantize(w_orig[:13], group_size=64, bits=4, mode="affine")
        mx.eval(wq13, sq13, bq13)
        hr_pad = HeadRows(
            wq13, sq13, bq13, spec={"group_size": 64, "bits": 4, "mode": "affine"}, bias=bias_orig[:13]
        ).pad_for_qmv(8)
        assert hr_pad.weight.shape[0] == 16 and hr_pad.size == 13
        assert is_sliceable_lm_head(hr_pad)
        got_hr = project_candidate_head_rows(hr_pad, h, mx.array([0, 12, 14], dtype=mx.int32), precision="native")
        ref_hr = mx.take(hr_pad(h), mx.array([0, 12], dtype=mx.int32), axis=-1)
        assert got_hr is not None
        mx.eval(got_hr, ref_hr)
        assert np.all(np.isneginf(np.asarray(got_hr.astype(mx.float32))[..., 2]))  # guard: allow-fp32
        assert bool(mx.array_equal(got_hr[..., :2], ref_hr).item())

        class _SubHeadRows(HeadRows):
            pass

        assert not is_sliceable_lm_head(_SubHeadRows(w_orig[:13]))

        # 5. MppQuantizedLinear & custom subclass rejection
        mpp_mod = MppQuantizedLinear(ql4, bits=4, k=d_dim, n=v_dim, state=MppPackState(apple10_nax=False))
        assert is_sliceable_lm_head(mpp_mod)
        got_mpp = project_candidate_head_rows(mpp_mod, h, valid_id, precision="native")
        ref_mpp = mx.take(ql4(h), valid_id, axis=-1)
        assert got_mpp is not None
        mx.eval(got_mpp, ref_mpp)
        assert bool(mx.array_equal(got_mpp, ref_mpp).item())

        class _SubMpp(MppQuantizedLinear):
            pass

        assert not is_sliceable_lm_head(
            _SubMpp(ql4, bits=4, k=d_dim, n=v_dim, state=MppPackState(apple10_nax=False))
        )

    _with_cpu_device(_run)


def test_review_p1_dynamic_kl_empty_tail_v1_qbot0_and_distinct_teacher_cpu() -> None:
    """Verify P1 #2: `|S_cand|==V` empty tail, `v_dim==1`, `q_bot==0`, all-zero mask, distinct `teacher_head`."""
    import math

    from fast_shared.chunked_head import chunked_dynamic_kl_loss

    def _run() -> None:
        mx.random.seed(707)
        d_dim = 32

        # 1. Mixed empty-tail (`|S_cand| == V`) and non-empty-tail tokens (`V=10, k_t=6, k_cand=6`)
        m_tot, v_small, k_t, k_s = 8, 10, 6, 6
        h_s = mx.random.normal((m_tot, d_dim)).astype(mx.float32) * 0.5  # guard: allow-fp32
        h_t = mx.random.normal((m_tot, d_dim)).astype(mx.float32) * 0.5  # guard: allow-fp32
        lin_s = nn.Linear(d_dim, v_small, bias=True)
        lin_s.weight = (mx.random.normal((v_small, d_dim)) * 0.2).astype(mx.float32)  # guard: allow-fp32
        lin_s.bias = (mx.random.normal((v_small,)) * 0.1).astype(mx.float32)  # guard: allow-fp32
        # Distinct teacher head + teacher_bias!
        lin_t = nn.Linear(d_dim, v_small, bias=False)
        lin_t.weight = (mx.random.normal((v_small, d_dim)) * 0.2).astype(mx.float32)  # guard: allow-fp32
        t_bias = (mx.random.normal((v_small,)) * 0.15).astype(mx.float32)  # guard: allow-fp32
        zt = lin_t(h_t) + t_bias
        t_lse = mx.logsumexp(zt, axis=-1)
        pt = mx.exp(zt - t_lse[:, None])
        # Force rows 0..3 to cover all V=10 tokens (|S_cand| == V -> empty tail!) while rows 4..7 have non-empty tail
        zs_probe = lin_s(h_s)
        s_probe = mx.argpartition(-zs_probe, kth=k_s, axis=-1)[:, :k_s].astype(mx.int32)
        mx.eval(s_probe)
        s_probe_np = np.asarray(s_probe)
        t_ids_rows = []
        for r in range(m_tot):
            s_set = set(int(x) for x in s_probe_np[r])
            if r < 4:
                # Include ALL tokens outside s_set so S_T U S_S == {0..9} (|S_cand| == V == 10!)
                rem = [v for v in range(v_small) if v not in s_set]
                fill = [v for v in range(v_small) if v in s_set][: (k_t - len(rem))]
                t_ids_rows.append(rem + fill)
            else:
                # Identical to s_set so |S_cand| == 6 < 10 (non-empty tail!)
                t_ids_rows.append([int(x) for x in s_probe_np[r]])
        t_ids = mx.array(t_ids_rows, dtype=mx.int32)
        t_probs = mx.take_along_axis(pt, t_ids, axis=-1)
        mx.eval(h_s, h_t, lin_s.weight, lin_s.bias, lin_t.weight, t_bias, zt, t_lse, pt, t_ids, t_probs)
        # Sanity-check our test fixture genuinely tests BOTH empty-tail and non-empty-tail rows!
        is_new_chk = mx.all(s_probe[:, :, None] != t_ids[:, None, :], axis=-1).astype(mx.float32)  # guard: allow-fp32
        card_chk = np.asarray(mx.sum(is_new_chk, axis=-1) + float(k_t))
        assert np.all(card_chk[:4] == float(v_small)) and np.all(card_chk[4:] < float(v_small))

        def _ref_exact_tail(hx: mx.array, mode: str) -> mx.array:
            zs = lin_s(hx)
            lse_s = mx.logsumexp(zs, axis=-1)
            s_ids = mx.stop_gradient(mx.argpartition(-zs, kth=k_s, axis=-1)[:, :k_s].astype(mx.int32))
            p_on_s = mx.stop_gradient(mx.take_along_axis(pt, s_ids, axis=-1))
            is_new = mx.stop_gradient(mx.all(s_ids[:, :, None] != t_ids[:, None, :], axis=-1).astype(mx.float32))  # guard: allow-fp32
            m_cand = mx.concatenate([mx.ones((m_tot, k_t), dtype=mx.float32), is_new], axis=-1)  # guard: allow-fp32
            cand_ids = mx.concatenate([t_ids, s_ids], axis=-1)
            p_cand = mx.concatenate([t_probs, p_on_s], axis=-1) * m_cand

            z_c = mx.take_along_axis(zs, cand_ids, axis=-1)
            log_qc = z_c - lse_s[:, None]
            qc = mx.exp(log_qc) * m_cand

            card_c = mx.sum(m_cand, axis=-1)
            has_t = card_c < float(v_small)
            has_tf = has_t.astype(mx.float32)  # guard: allow-fp32
            z_tail = mx.put_along_axis(zs, cand_ids, mx.full(cand_ids.shape, -mx.inf, dtype=mx.float32), axis=-1)  # guard: allow-fp32
            lse_t_safe = mx.where(has_t, mx.logsumexp(z_tail, axis=-1), mx.array(0.0, dtype=mx.float32))  # guard: allow-fp32
            log_qb = mx.where(has_t, lse_t_safe - lse_s, mx.array(0.0, dtype=mx.float32))  # guard: allow-fp32
            qb = mx.where(has_t, mx.exp(log_qb), mx.array(0.0, dtype=mx.float32))  # guard: allow-fp32

            eps = 1e-8
            pb_raw = mx.where(has_t, mx.maximum(mx.array(0.0, dtype=mx.float32), 1.0 - mx.sum(p_cand, axis=-1)), mx.array(0.0, dtype=mx.float32))  # guard: allow-fp32
            norm = 1.0 + (card_c + has_tf) * eps
            pbc = ((p_cand + eps) / norm[:, None]) * m_cand
            pbb = mx.where(has_t, (pb_raw + eps) / norm, mx.array(0.0, dtype=mx.float32))  # guard: allow-fp32
            lpbc = mx.log(mx.maximum(pbc, mx.array(1e-30, dtype=mx.float32))) * m_cand  # guard: allow-fp32
            lpbb = mx.where(has_t, mx.log(mx.maximum(pbb, mx.array(1e-30, dtype=mx.float32))), mx.array(0.0, dtype=mx.float32))  # guard: allow-fp32
            if mode == "dynamic":
                ac = mx.stop_gradient(pbc / mx.maximum(pbc + qc, mx.array(1e-30, dtype=mx.float32))) * m_cand  # guard: allow-fp32
                ab = mx.stop_gradient(mx.where(has_t, pbb / mx.maximum(pbb + qb, mx.array(1e-30, dtype=mx.float32)), mx.array(0.0, dtype=mx.float32)))  # guard: allow-fp32
            elif mode == "forward":
                ac, ab = m_cand, has_tf
            else:
                ac, ab = mx.zeros_like(m_cand), mx.zeros((m_tot,), dtype=mx.float32)  # guard: allow-fp32
            dc = lpbc - log_qc
            lc = mx.sum(m_cand * (ac * pbc * dc - (1.0 - ac) * qc * dc), axis=-1)
            db = mx.where(has_t, lpbb - log_qb, mx.array(0.0, dtype=mx.float32))  # guard: allow-fp32
            lb = mx.where(has_t, ab * pbb * db - (1.0 - ab) * qb * db, mx.array(0.0, dtype=mx.float32))  # guard: allow-fp32
            return mx.mean(lc + lb)

        for mode in ("dynamic", "forward", "reverse"):
            v_r, g_r = mx.value_and_grad(lambda hx: _ref_exact_tail(hx, mode))(h_s)
            v_g, g_g = mx.value_and_grad(
                lambda hx: chunked_dynamic_kl_loss(
                    lin_s,
                    hx,
                    h_t,
                    t_lse,
                    t_ids,
                    t_probs,
                    teacher_head=lin_t,
                    teacher_bias=t_bias,
                    k_cand=k_s,
                    mode=mode,
                    chunk_size=3,
                )
            )(h_s)
            mx.eval(v_r, g_r, v_g, g_g)
            assert math.isfinite(float(v_g.item())) and float(v_g.item()) < 10.0
            assert abs(float(v_r.item()) - float(v_g.item())) <= 1e-5, f"empty-tail mode={mode}"
            assert float(mx.max(mx.abs(g_r - g_g)).item()) <= 1e-5, f"empty-tail grad mode={mode}"

        # Also verify teacher_head=None + explicit teacher_bias works cleanly
        zt_tb = mx.matmul(h_t, lin_s.weight.T) + t_bias
        t_lse_tb = mx.logsumexp(zt_tb, axis=-1)
        pt_tb = mx.exp(zt_tb - t_lse_tb[:, None])
        tid_tb = mx.argpartition(-zt_tb, kth=4, axis=-1)[:, :4].astype(mx.int32)
        tp_tb = mx.take_along_axis(pt_tb, tid_tb, axis=-1)
        v_tb, g_tb = mx.value_and_grad(
            lambda hx: chunked_dynamic_kl_loss(
                lin_s, hx, h_t, t_lse_tb, tid_tb, tp_tb, teacher_bias=t_bias, k_cand=4, chunk_size=4
            )
        )(h_s)
        v_tb_exp, g_tb_exp = mx.value_and_grad(
            lambda hx: chunked_dynamic_kl_loss(
                lin_s, hx, h_t, t_lse_tb, tid_tb, tp_tb, teacher_head=lin_s.weight, teacher_bias=t_bias, k_cand=4, chunk_size=4
            )
        )(h_s)
        mx.eval(v_tb, g_tb, v_tb_exp, g_tb_exp)
        assert abs(float(v_tb.item()) - float(v_tb_exp.item())) <= 1e-6
        assert float(mx.max(mx.abs(g_tb - g_tb_exp)).item()) <= 1e-6

        # 2. v_dim == 1 (no argpartition crash, exact 0.0 loss & 0.0 grad)
        lin1 = nn.Linear(d_dim, 1, bias=False)
        lin1.weight = mx.ones((1, d_dim), dtype=mx.float32) * 0.1  # guard: allow-fp32
        t_lse1 = mx.squeeze(lin1(h_t), axis=-1)
        t_ids1 = mx.zeros((m_tot, 1), dtype=mx.int32)
        t_probs1 = mx.ones((m_tot, 1), dtype=mx.float32)  # guard: allow-fp32
        v1, g1 = mx.value_and_grad(
            lambda hx: chunked_dynamic_kl_loss(lin1, hx, h_t, t_lse1, t_ids1, t_probs1, k_cand=4, chunk_size=3)
        )(h_s)
        mx.eval(v1, g1)
        assert abs(float(v1.item())) <= 1e-6 and float(mx.max(mx.abs(g1)).item()) <= 1e-6

        # 3. Extreme logit gap causing q_bot == 0.0 in FP32 (zero NaN/Inf, finite exact grad)
        lin_ext = nn.Linear(d_dim, 16, bias=True)
        lin_ext.weight = (mx.random.normal((16, d_dim)) * 0.05).astype(mx.float32)  # guard: allow-fp32
        ext_b = np.full((16,), -250.0, dtype=np.float32)
        ext_b[:4] = 250.0
        lin_ext.bias = mx.array(ext_b, dtype=mx.float32)  # guard: allow-fp32
        zt_e = lin_ext(h_t)
        lse_e = mx.logsumexp(zt_e, axis=-1)
        pt_e = mx.exp(zt_e - lse_e[:, None])
        tid_e = mx.argpartition(-zt_e, kth=4, axis=-1)[:, :4].astype(mx.int32)
        tp_e = mx.take_along_axis(pt_e, tid_e, axis=-1)
        v_e, g_e = mx.value_and_grad(
            lambda hx: chunked_dynamic_kl_loss(lin_ext, hx, h_t, lse_e, tid_e, tp_e, k_cand=4, chunk_size=4)
        )(h_s)
        mx.eval(v_e, g_e)
        assert math.isfinite(float(v_e.item())) and bool(mx.all(mx.isfinite(g_e)).item())

        # 4. All-zero valid_mask -> exact 0.0 loss & 0.0 grad (zero NaN)
        z_mask = mx.zeros((m_tot,), dtype=mx.float32)  # guard: allow-fp32
        v_m0, g_m0 = mx.value_and_grad(
            lambda hx: chunked_dynamic_kl_loss(
                lin_s, hx, h_t, t_lse, t_ids, t_probs, teacher_head=lin_t, teacher_bias=t_bias, valid_mask=z_mask, k_cand=4
            )
        )(h_s)
        mx.eval(v_m0, g_m0)
        assert float(v_m0.item()) == 0.0 and float(mx.max(mx.abs(g_m0)).item()) == 0.0

    _with_cpu_device(_run)


def test_review_p1_all_zero_topk_non_unit_cotangent_and_lora_head_guard_cpu() -> None:
    """Verify P1 #4 (all-zero topk_probs), P1 #5 (LoRA-wrapped head guard & fallback), and non-unit cotangents."""
    import pytest

    from fast_gemma4.lora_accel import chunked_softcap_ce_loss
    from fast_shared.chunked_head import (
        chunked_ce_loss,
        chunked_dynamic_kl_loss,
        chunked_forward_kl_loss,
    )

    def _run() -> None:
        mx.random.seed(808)
        m_tot, d_dim, v_dim = 12, 32, 48
        h = mx.random.normal((m_tot, d_dim)).astype(mx.float32) * 0.4  # guard: allow-fp32
        h_t = mx.random.normal((m_tot, d_dim)).astype(mx.float32) * 0.4  # guard: allow-fp32
        y = mx.random.randint(0, v_dim, (m_tot,)).astype(mx.int32)
        lin = nn.Linear(d_dim, v_dim, bias=True)
        lin.weight = (mx.random.normal((v_dim, d_dim)) * 0.1).astype(mx.float32)  # guard: allow-fp32
        lin.bias = (mx.random.normal((v_dim,)) * 0.1).astype(mx.float32)  # guard: allow-fp32
        mx.eval(h, h_t, y, lin.weight, lin.bias)

        # 1. P1 #4: renormalize_topk=True with all-zero unmasked topk_probs rows -> exact 0.0 loss & 0.0 grad!
        zero_ids = mx.zeros((m_tot, 4), dtype=mx.int32)
        zero_probs = mx.zeros((m_tot, 4), dtype=mx.float32)  # guard: allow-fp32
        v_z, g_z = mx.value_and_grad(
            lambda hx: chunked_forward_kl_loss(
                lin, hx, topk_ids=zero_ids, topk_probs=zero_probs, renormalize_topk=True, chunk_size=5
            )
        )(h)
        mx.eval(v_z, g_z)
        assert float(v_z.item()) == 0.0
        assert float(mx.max(mx.abs(g_z)).item()) == 0.0

        # 2. Non-unit cotangents via weighted multi-loss combination (0.3*CE + 0.7*FKL + 0.5*DynKL)
        zt = lin(h_t)
        lse_t = mx.logsumexp(zt, axis=-1)
        pt = mx.exp(zt - lse_t[:, None])
        t_ids = mx.argpartition(-zt, kth=6, axis=-1)[:, :6].astype(mx.int32)
        t_probs = mx.take_along_axis(pt, t_ids, axis=-1)
        mx.eval(zt, lse_t, pt, t_ids, t_probs)

        def _multi_chunked(hx: mx.array) -> mx.array:
            l_ce = chunked_ce_loss(lin, hx, y, chunk_size=5)
            l_fkl = chunked_forward_kl_loss(lin, hx, teacher_h=h_t, chunk_size=5)
            l_dkl = chunked_dynamic_kl_loss(lin, hx, h_t, lse_t, t_ids, t_probs, k_cand=6, mode="forward", chunk_size=5)
            return 0.3 * l_ce + 0.7 * l_fkl + 0.5 * l_dkl

        _, g_ce = mx.value_and_grad(lambda hx: chunked_ce_loss(lin, hx, y, chunk_size=5))(h)
        _, g_fkl = mx.value_and_grad(lambda hx: chunked_forward_kl_loss(lin, hx, teacher_h=h_t, chunk_size=5))(h)
        _, g_dkl = mx.value_and_grad(
            lambda hx: chunked_dynamic_kl_loss(lin, hx, h_t, lse_t, t_ids, t_probs, k_cand=6, mode="forward", chunk_size=5)
        )(h)
        _, g_multi = mx.value_and_grad(_multi_chunked)(h)
        mx.eval(g_ce, g_fkl, g_dkl, g_multi)
        expected_g = 0.3 * g_ce + 0.7 * g_fkl + 0.5 * g_dkl
        mx.eval(expected_g)
        assert float(mx.max(mx.abs(g_multi - expected_g)).item()) <= 1e-5

        # 3. P1 #5: LoRA-wrapped head raises ValueError in chunked_head AND falls back cleanly in lora_accel
        class _LoRAHead(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.base_w = mx.stop_gradient(lin.weight)
                self.lora_a = (mx.random.normal((d_dim, 4)) * 0.1).astype(mx.float32)  # guard: allow-fp32
                self.lora_b = (mx.random.normal((4, v_dim)) * 0.1).astype(mx.float32)  # guard: allow-fp32

            def __call__(self, x: mx.array) -> mx.array:
                return x @ self.base_w.T + (x @ self.lora_a) @ self.lora_b

            def as_linear(self, x: mx.array) -> mx.array:
                return self(x)

        lora_head = _LoRAHead()
        mx.eval(lora_head.parameters())

        for bad_head in (lora_head, lora_head.as_linear):
            with pytest.raises(ValueError, match="LoRA-wrapped"):
                chunked_ce_loss(bad_head, h, y, chunk_size=5)
            with pytest.raises(ValueError, match="LoRA-wrapped"):
                chunked_forward_kl_loss(bad_head, h, teacher_logits=zt, chunk_size=5)
            with pytest.raises(ValueError, match="LoRA-wrapped"):
                chunked_dynamic_kl_loss(bad_head, h, h_t, lse_t, t_ids, t_probs, k_cand=6, chunk_size=5)

        # lora_accel.chunked_softcap_ce_loss falls back to standard autograd -> non-zero exact grads on lora_a/lora_b!
        def _ref_lora(m: _LoRAHead) -> mx.array:
            z = mx.tanh(m(h) * (1.0 / 30.0)) * 30.0
            return nn.losses.cross_entropy(z, y, reduction="mean")

        v_lr, g_lr = nn.value_and_grad(lora_head, _ref_lora)(lora_head)
        v_la, g_la = nn.value_and_grad(
            lora_head,
            lambda m: chunked_softcap_ce_loss(m, h, y, softcap=30.0, chunk_size=5, compiled=False),
        )(lora_head)
        mx.eval(v_lr, g_lr, v_la, g_la)
        assert abs(float(v_lr.item()) - float(v_la.item())) <= 1e-5
        assert float(mx.max(mx.abs(g_la["lora_a"])).item()) > 1e-4
        assert float(mx.max(mx.abs(g_la["lora_b"])).item()) > 1e-4
        assert float(mx.max(mx.abs(g_lr["lora_a"] - g_la["lora_a"])).item()) <= 1e-5
        assert float(mx.max(mx.abs(g_lr["lora_b"] - g_la["lora_b"])).item()) <= 1e-5

    _with_cpu_device(_run)



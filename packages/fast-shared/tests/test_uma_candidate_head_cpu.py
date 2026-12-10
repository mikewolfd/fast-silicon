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


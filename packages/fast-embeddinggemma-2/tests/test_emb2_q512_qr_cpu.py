"""Lock-free 100% pure-CPU verification for EmbeddingGemma-2 512D thin-QR subspace (`fs-8sy6`).

Covers:
  1. Zero-MLX & zero-`scipy` import isolation of `_qr_subspace.py` (subprocess + AST audit).
  2. Canonical FP64 thin-QR math invariants (`diag(R) > 0`, `Q^T Q = I_512`, `Q @ R = W_proj`,
     sign-canonical determinism, exact 768D inner-product & norm parity `< 5e-6`, direct
     `R_512 @ h` pre-projection parity `< 1e-6`, lossless 768D & MRL reconstruction, and
     rank-deficiency / non-finite / wrong-shape rejection).
  3. Pure-NumPy `W_proj` loading from `.npz` (2D & 4D) and `.safetensors` (`BF16`, `F16`, `F32`,
     sharded index, unsafe shard path rejection).
  4. Real cached EmbeddingGemma-2 weights CPU parity check (exact receipt SHA256
     `9e89b777...` and `< 5e-6` inner-product parity; skips cleanly if cached weights are absent).
  5. `FastEmbeddingGemma2` end-to-end opt-in `vector_space="q512_qr"` integration on
     `build_compressed_index`, `search_compressed`, `build_index`, `encode_*`, and save/open
     round-trips, PLUS strict fail-closed gating (explicit `dim != 512`, OpenInfinity int8 CoreML,
     missing `W_proj`, untagged 512D MRL query rejection, reverse mismatch, unknown `vectorSpace`).
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
import types

import numpy as np
import pytest

from fast_embeddinggemma_2._qr_subspace import (
    EMB2_Q512_QR_VECTOR_SPACE,
    EMB2_SOURCE_DIM,
    EMB2_SUBSPACE_DIM,
    EMB2_W_PROJ_HF_KEY,
    EXPECTED_EMB2_Q512_QR_F32_SHA256,
    CanonicalQRSubspace,
    compute_canonical_qr_basis,
    load_canonical_qr_subspace,
    load_w_proj_from_npz,
    load_w_proj_from_safetensors,
)
from fast_embeddinggemma_2.engine import FastEmbeddingGemma2
from fast_shared.embeddings import truncate_and_normalize
from fast_shared.retrieval_index import (
    CompactRetrievalIndex,
    build_compressed_index,
    open_compressed_index,
    save_compressed_index,
    score_compressed_dense,
    search_compressed_dense,
    search_engine_compressed_vectors,
)
from fast_shared.vpack_compressed import l2_normalize_f32

QR_SUBSPACE_PY = (
    Path(__file__).resolve().parent.parent / "src" / "fast_embeddinggemma_2" / "_qr_subspace.py"
)


def _make_synthetic_w_proj(seed: int = 2026) -> np.ndarray:
    """Create a well-conditioned full-rank 768x512 W_proj matching EmbeddingGemma-2's spectrum."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((EMB2_SOURCE_DIM, EMB2_SUBSPACE_DIM)).astype(np.float32) * np.float32(0.45)
    return np.ascontiguousarray(w, dtype=np.float32)


def _det_hidden_512(text: str) -> np.ndarray:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed)
    return rng.standard_normal((EMB2_SUBSPACE_DIM,)).astype(np.float32)


def _make_emb2_linear_stub(
    w_proj: np.ndarray | None,
    *,
    openinfinity: bool = False,
    weights_npz: Path | None = None,
) -> FastEmbeddingGemma2:
    """Pure-CPU FastEmbeddingGemma2 stub whose 768D outputs lie strictly in col(W_proj)."""
    eng = FastEmbeddingGemma2.__new__(FastEmbeddingGemma2)
    eng.is_mrl_trained = True
    eng.max_dim = EMB2_SOURCE_DIM
    eng.dim = EMB2_SOURCE_DIM
    eng._gpu = None
    eng._openinfinity_dir = Path("/tmp/fake_openinfinity") if openinfinity else None
    eng._oi_handles = {32: 1} if openinfinity else {}
    eng._emb_proj_T32_np = np.ascontiguousarray(w_proj.T, dtype=np.float32) if w_proj is not None else None
    eng._qr_subspace = None
    eng.paths = types.SimpleNamespace(weights_npz=weights_npz) if weights_npz is not None else None  # type: ignore[assignment]
    eng._calls: list[dict[str, object]] = []  # type: ignore[attr-defined]

    ref_w = w_proj if w_proj is not None else _make_synthetic_w_proj(9999)

    class _FakeTok:
        bos_id = 2
        eos_id = 1

        def format_document_text(self, text: str, title: str | None = None) -> str:
            return f"title: {title} | text: {text}" if title else text

        def encode(self, text: str, **_kw: object) -> list[int]:
            return [2, len(text) + 10, 1]

        def encode_batch(self, texts: list[str], **_kw: object) -> list[list[int]]:
            return [self.encode(t) for t in texts]

    eng.tokenizer = _FakeTok()  # type: ignore[assignment]

    def _embed_keys(keys: list[str], dimensions: int) -> np.ndarray:
        if not keys:
            return np.empty((0, dimensions), dtype=np.float32)
        h = np.stack([_det_hidden_512(k) for k in keys], axis=0)
        x_768 = l2_normalize_f32(h @ ref_w.T)
        if dimensions == EMB2_SOURCE_DIM:
            return x_768
        return truncate_and_normalize(x_768, dimensions)

    def _encode_documents(texts, *, titles=None, mode=None, dimensions=768, add_document_prefix=False):
        eng._calls.append({"fn": "encode_documents", "n": len(texts), "dimensions": dimensions})
        items = [
            f"title: {t} | text: {txt}" if (titles is not None and t) else txt
            for txt, t in zip(texts, titles or [None] * len(texts))
        ]
        return _embed_keys(items, int(dimensions))

    def _encode_corpus(seqs, *, mode=None, dimensions=768):
        eng._calls.append({"fn": "encode_corpus", "n": len(seqs), "dimensions": dimensions})
        return _embed_keys([",".join(map(str, s)) for s in seqs], int(dimensions))

    def _encode_texts(
        queries,
        *,
        is_query=False,
        add_query_prefix=True,
        add_document_prefix=False,
        prefix=None,
        prompt_name=None,
        mode=None,
        max_length=None,
        dimensions=768,
    ):
        del add_document_prefix
        eng._calls.append(
            {
                "fn": "encode_texts",
                "is_query": is_query,
                "add_query_prefix": add_query_prefix,
                "dimensions": dimensions,
            }
        )
        if isinstance(queries, str):
            k_str = f"q:{queries}" if add_query_prefix else queries
            return _embed_keys([k_str], int(dimensions))[0]
        q_list = list(queries)
        return _embed_keys([f"q:{q}" if add_query_prefix else q for q in q_list], int(dimensions))

    eng.encode_documents = _encode_documents  # type: ignore[method-assign]
    eng.encode_corpus = _encode_corpus  # type: ignore[method-assign]
    eng.encode_texts = _encode_texts  # type: ignore[method-assign]
    return eng


def _write_minimal_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    hdr: dict[str, object] = {}
    body = bytearray()
    for name, (dtype_str, shape, raw) in tensors.items():
        b0 = len(body)
        body.extend(raw)
        b1 = len(body)
        hdr[name] = {"dtype": dtype_str, "shape": list(shape), "data_offsets": [b0, b1]}
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(body))


def test_qr_subspace_zero_mlx_zero_scipy_imports() -> None:
    """Prove `_qr_subspace.py` has zero `mlx` and zero `scipy` imports via AST and clean subprocess load."""
    tree = ast.parse(QR_SUBSPACE_PY.read_text(encoding="utf-8"), filename=str(QR_SUBSPACE_PY))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "mlx" not in imported
    assert "scipy" not in imported

    code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('_qr_subspace_iso', {str(QR_SUBSPACE_PY)!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "sys.modules['_qr_subspace_iso'] = mod; "
        "spec.loader.exec_module(mod); "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules; "
        "assert 'scipy' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Unexpected MLX/scipy import in _qr_subspace.py: {proc.stderr}"


def test_canonical_qr_basis_math_parity_direct_r512_and_guards() -> None:
    """Verify exact thin-QR orthogonality, diag(R) > 0 uniqueness, dot parity < 5e-6, and direct R_512 parity."""
    w = _make_synthetic_w_proj(2026)
    sub = compute_canonical_qr_basis(w)
    assert isinstance(sub, CanonicalQRSubspace)
    assert sub.vector_space == EMB2_Q512_QR_VECTOR_SPACE
    assert sub.source_dim == 768 and sub.subspace_dim == 512
    assert sub.q_f32.shape == (768, 512) and sub.q_f32.dtype == np.float32
    assert sub.r_f32.shape == (512, 512) and sub.r_f32.dtype == np.float32
    assert sub.r_T_f32.shape == (512, 512) and sub.r_T_f32.dtype == np.float32
    assert not sub.q_f32.flags.writeable and not sub.r_f32.flags.writeable
    assert sub.q_sha256.startswith("sha256:") and len(sub.q_sha256) == 71

    # Strict positive diagonal and orthonormality
    assert bool(np.all(np.diag(sub.r_f32) > 0.0))
    assert sub.r_diag_min > 1.0
    orth_err = float(np.max(np.abs(sub.q_f32.astype(np.float64).T @ sub.q_f32.astype(np.float64) - np.eye(512))))
    assert orth_err < 1e-6
    recon_rel = float(
        np.linalg.norm(sub.q_f32.astype(np.float64) @ sub.r_f32.astype(np.float64) - w.astype(np.float64))
        / np.linalg.norm(w.astype(np.float64))
    )
    assert recon_rel < 1e-6

    # Bit-exact determinism across repeated builds and 4D (768, 512, 1, 1) input
    sub_4d = compute_canonical_qr_basis(w[:, :, None, None])
    assert sub_4d.q_sha256 == sub.q_sha256
    assert np.array_equal(sub_4d.q_f32, sub.q_f32)

    # Exact 768D inner-product parity & direct R_512 @ h pre-projection equivalence
    rng = np.random.default_rng(77)
    h_d = rng.standard_normal((96, 512)).astype(np.float32)
    h_q = rng.standard_normal((12, 512)).astype(np.float32)
    d_768 = l2_normalize_f32(h_d @ w.T)
    q_768 = l2_normalize_f32(h_q @ w.T)

    d_512 = sub.project_768_to_512(d_768)
    q_512 = sub.project_768_to_512(q_768)
    d_direct = sub.project_hidden_to_512(h_d)
    q_direct = sub.project_hidden_to_512(h_q)

    dot_err = float(np.max(np.abs((q_512 @ d_512.T) - (q_768 @ d_768.T))))
    direct_err = float(np.max(np.abs(d_direct - d_512)))
    direct_dot_err = float(np.max(np.abs((q_direct @ d_direct.T) - (q_768 @ d_768.T))))
    assert dot_err < 5e-6
    assert direct_err < 2e-6
    assert direct_dot_err < 5e-6

    # 1D, 3D, and empty shapes
    assert float(np.max(np.abs(sub.project_768_to_512(q_768[0]) - q_512[0]))) < 1e-6
    assert float(np.max(np.abs(sub.project_hidden_to_512(h_q[0]) - q_direct[0]))) < 1e-6
    q_3d = q_768.reshape(3, 4, 768)
    assert sub.project_768_to_512(q_3d).shape == (3, 4, 512)
    assert sub.project_768_to_512(np.empty((0, 768), dtype=np.float32)).shape == (0, 512)
    assert sub.project_hidden_to_512(np.empty((0, 512), dtype=np.float32)).shape == (0, 512)

    # Lossless 768D & downstream MRL-256 reconstruction
    d_rec_768 = sub.reconstruct_512_to_768(d_512)
    assert float(np.max(np.abs(d_rec_768 - d_768))) < 5e-6
    d_rec_256 = sub.reconstruct_512_to_768(d_512, truncate_dim=256)
    d_mrl_256 = truncate_and_normalize(d_768, 256)
    assert float(np.max(np.abs(d_rec_256 - d_mrl_256))) < 5e-6

    # Error guards: rank-deficient, non-finite, wrong shape, bad truncate_dim
    w_rank_def = w.copy()
    w_rank_def[:, -1] = w_rank_def[:, 0]
    with pytest.raises(ValueError, match="rank-deficient"):
        compute_canonical_qr_basis(w_rank_def)

    w_nan = w.copy()
    w_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        compute_canonical_qr_basis(w_nan)

    with pytest.raises(ValueError, match="shape"):
        compute_canonical_qr_basis(np.ones((512, 512), dtype=np.float32))
    with pytest.raises(ValueError, match="trailing dim"):
        sub.project_768_to_512(np.ones((4, 512), dtype=np.float32))
    with pytest.raises(ValueError, match="trailing dim"):
        sub.project_hidden_to_512(np.ones((4, 768), dtype=np.float32))
    with pytest.raises(ValueError, match="truncate_dim"):
        sub.reconstruct_512_to_768(d_512, truncate_dim=999)


def test_w_proj_loaders_npz_and_safetensors_bf16_f16_f32_sharded(tmp_path: Path) -> None:
    """Verify pure-NumPy loaders for exported `.npz` and HF `.safetensors` (BF16/F16/F32/sharded)."""
    w_f32 = _make_synthetic_w_proj(1234)
    # Round to exact BF16 so BF16 == F32 bit-exact
    u32 = w_f32.view(np.uint32)
    bf16_u16 = (u32 >> np.uint32(16)).astype("<u2")
    w_bf16_ref = (bf16_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)

    # 1. NPZ (4D exported layout)
    npz_path = tmp_path / "embeddinggemma_2_f16.npz"
    np.savez(npz_path, emb_proj=w_bf16_ref.astype(np.float16)[:, :, None, None])
    loaded_npz = load_w_proj_from_npz(npz_path)
    assert loaded_npz.shape == (768, 512) and loaded_npz.dtype == np.float32
    assert float(np.max(np.abs(loaded_npz - w_bf16_ref))) < 1e-3

    # 2. Single safetensors (BF16, F16, F32)
    sf_bf16 = tmp_path / "bf16.safetensors"
    _write_minimal_safetensors(sf_bf16, {EMB2_W_PROJ_HF_KEY: ("BF16", (768, 512), bf16_u16.tobytes())})
    assert np.array_equal(load_w_proj_from_safetensors(sf_bf16), w_bf16_ref)

    sf_f16 = tmp_path / "f16.safetensors"
    w_f16 = w_f32.astype("<f2")
    _write_minimal_safetensors(sf_f16, {EMB2_W_PROJ_HF_KEY: ("F16", (768, 512), w_f16.tobytes())})
    assert np.array_equal(load_w_proj_from_safetensors(sf_f16), w_f16.astype(np.float32))

    sf_f32 = tmp_path / "f32.safetensors"
    _write_minimal_safetensors(sf_f32, {EMB2_W_PROJ_HF_KEY: ("F32", (768, 512), w_f32.astype("<f4").tobytes())})
    assert np.array_equal(load_w_proj_from_safetensors(sf_f32), w_f32)

    # 3. Sharded HF directory with model.safetensors.index.json
    sharded_dir = tmp_path / "hf_sharded"
    sharded_dir.mkdir()
    shard_file = sharded_dir / "model-00001-of-00002.safetensors"
    _write_minimal_safetensors(shard_file, {EMB2_W_PROJ_HF_KEY: ("BF16", (768, 512), bf16_u16.tobytes())})
    (sharded_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {EMB2_W_PROJ_HF_KEY: shard_file.name}}),
        encoding="utf-8",
    )
    sub_sharded = load_canonical_qr_subspace(sharded_dir)
    assert sub_sharded.q_sha256 == compute_canonical_qr_basis(w_bf16_ref).q_sha256

    # Reject path traversal in shard index
    (sharded_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {EMB2_W_PROJ_HF_KEY: "../bf16.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsafe shard path"):
        load_w_proj_from_safetensors(sharded_dir)


def test_real_cached_embeddinggemma2_weights_exact_sha256_and_dot_parity() -> None:
    """Verify real cached EmbeddingGemma-2 weights on pure CPU match receipt SHA256 `9e89b777...` and `< 5e-6` dot parity."""
    npz_cand = Path.home() / ".cache" / "fast-embeddinggemma-2" / "artifacts" / "weights" / "embeddinggemma_2_f16.npz"
    hf_repo = Path.home() / ".cache" / "huggingface" / "hub" / "models--mlx-community--embeddinggemma-2-bf16"
    sf_cand: Path | None = None
    if (hf_repo / "snapshots").is_dir():
        for snap in sorted((hf_repo / "snapshots").iterdir(), reverse=True):
            if (snap / "model.safetensors").is_file():
                sf_cand = snap / "model.safetensors"
                break

    if not npz_cand.is_file() and sf_cand is None:
        pytest.skip("Real cached EmbeddingGemma-2 weights not present on this host")

    w_sources: list[tuple[str, np.ndarray]] = []
    if sf_cand is not None:
        w_sources.append(("hf_safetensors", load_w_proj_from_safetensors(sf_cand)))
    if npz_cand.is_file():
        w_sources.append(("exported_npz", load_w_proj_from_npz(npz_cand)))

    if len(w_sources) == 2:
        assert float(np.max(np.abs(w_sources[0][1] - w_sources[1][1]))) == 0.0

    for label, w_real in w_sources:
        sub = compute_canonical_qr_basis(w_real)
        assert sub.q_sha256 == EXPECTED_EMB2_Q512_QR_F32_SHA256, (
            f"Canonical Q_512 SHA256 mismatch on {label}: {sub.q_sha256} != {EXPECTED_EMB2_Q512_QR_F32_SHA256}"
        )
        assert sub.r_diag_min > 10.0

        rng = np.random.default_rng(2026)
        h_d = rng.standard_normal((256, 512)).astype(np.float32)
        h_q = rng.standard_normal((32, 512)).astype(np.float32)
        d_768 = l2_normalize_f32(h_d @ w_real.T)
        q_768 = l2_normalize_f32(h_q @ w_real.T)

        d_512 = sub.project_768_to_512(d_768)
        q_512 = sub.project_768_to_512(q_768)
        d_direct = sub.project_hidden_to_512(h_d)

        dot_err = float(np.max(np.abs((q_512 @ d_512.T) - (q_768 @ d_768.T))))
        dir_err = float(np.max(np.abs(d_direct - d_512)))
        assert dot_err < 5e-6, f"{label}: max |dot_512 - dot_768| = {dot_err:.3e} >= 5e-6"
        assert dir_err < 1e-6, f"{label}: max |direct_R512 - Q512^T x| = {dir_err:.3e} >= 1e-6"


def test_fast_embeddinggemma2_q512_qr_end_to_end_and_strict_gating(tmp_path: Path) -> None:
    """Verify opt-in `q512_qr` on `FastEmbeddingGemma2`, seamless search, save/open, INT8 index, and all fail-closed gates."""
    w_proj = _make_synthetic_w_proj(4242)
    eng = _make_emb2_linear_stub(w_proj)
    docs = [f"document passage number {i} with distinct content" for i in range(24)]
    ids = [f"doc-{i}" for i in range(24)]

    # 1a. Default vector_space="auto" at 512d automatically selects lossless emb2_q512_qr_v1 when W_proj is available (fs-rpto)
    idx_auto = eng.build_compressed_index(docs, codec="e8_2b", doc_ids=ids, use_metal=False)
    assert idx_auto.dim == 512 and idx_auto.vector_space == EMB2_Q512_QR_VECTOR_SPACE
    assert eng._calls[-1]["dimensions"] == 768  # type: ignore[attr-defined]

    # 1b. Explicit vector_space="mrl" remains 100% backward-compatible (untagged None, encodes 512D)
    idx_mrl = eng.build_compressed_index(docs, codec="e8_2b", doc_ids=ids, use_metal=False, vector_space="mrl")
    assert idx_mrl.dim == 512 and idx_mrl.vector_space is None
    assert eng._calls[-1]["dimensions"] == 512  # type: ignore[attr-defined]
    mrl_ids, mrl_sc = eng.search_compressed(idx_mrl, "document passage number 5 with distinct content", k=4, use_metal=False, return_doc_ids=True, add_query_prefix=False)
    assert len(mrl_ids) == 4 and mrl_sc.shape == (4,)

    # 2. Opt-in vector_space="q512_qr" encodes at 768D, projects via Q_512, tags emb2_q512_qr_v1
    for codec in ("gw1b_fwht", "pq4d_c16", "e8_2b", "l5_r4"):
        idx_q = eng.build_compressed_index(
            docs, codec=codec, doc_ids=ids, use_metal=False, vector_space="q512_qr"
        )
        assert idx_q.dim == 512
        assert idx_q.vector_space == EMB2_Q512_QR_VECTOR_SPACE
        assert eng._calls[-1]["dimensions"] == 768  # type: ignore[attr-defined]

        # Seamless string query search auto-detects emb2_q512_qr_v1 and recovers exact doc 7 at rank 0
        hit_ids, hit_sc = eng.search_compressed(
            idx_q,
            docs[7],
            k=4,
            use_metal=False,
            add_query_prefix=False,
            return_doc_ids=True,
        )
        assert hit_ids[0] == "doc-7" and float(hit_sc[0]) > 0.99
        assert eng._calls[-1]["dimensions"] == 768  # type: ignore[attr-defined]

    # Batch string search, 768D ndarray auto-projection, and explicit Q_512 ndarray search
    idx_q = eng.build_compressed_index(docs, codec="e8_2b", doc_ids=ids, use_metal=False, vector_space="q512_qr")
    batch_ids, batch_sc = eng.search_compressed(
        idx_q, [docs[2], docs[11]], k=3, use_metal=False, add_query_prefix=False, return_doc_ids=True
    )
    assert batch_ids[0][0] == "doc-2" and batch_ids[1][0] == "doc-11" and batch_sc.shape == (2, 3)

    q_768 = eng.encode_documents([docs[9]], dimensions=768)[0]
    hi_768, hs_768 = eng.search_compressed(idx_q, q_768, k=3, use_metal=False, return_doc_ids=True)
    assert hi_768[0] == "doc-9" and float(hs_768[0]) > 0.99

    q_q512 = eng.project_to_q512(q_768)
    hi_q512, hs_q512 = eng.search_compressed(
        idx_q, q_q512, k=3, use_metal=False, return_doc_ids=True, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE
    )
    assert hi_q512[0] == "doc-9" and float(hs_q512[0]) > 0.99

    # Save -> open_compressed_index -> seamless search_compressed on mmap handle
    vp = tmp_path / "emb2_q512.vpack"
    dig = save_compressed_index(vp, idx_q, model_id="google/embeddinggemma-2#q512")
    with open_compressed_index(vp, trusted_sidecar_digest=dig) as handle:
        assert handle.vector_space == EMB2_Q512_QR_VECTOR_SPACE
        assert handle.index.vector_space == EMB2_Q512_QR_VECTOR_SPACE
        h_ids, h_sc = eng.search_compressed(
            handle, docs[4], k=3, use_metal=False, add_query_prefix=False, return_doc_ids=True
        )
        assert h_ids[0] == "doc-4" and float(h_sc[0]) > 0.99

    # 768D ndarray corpus & sub_chunk_chars corpus & empty corpus with q512_qr
    from fast_shared.hybrid_retrieval import split_subchunk_spans  # noqa: PLC0415

    vecs_768 = eng.encode_documents(docs, dimensions=768)
    idx_from_arr = eng.build_compressed_index(vecs_768, codec="e8_2b", use_metal=False, vector_space="q512_qr")
    assert idx_from_arr.vector_space == EMB2_Q512_QR_VECTOR_SPACE and idx_from_arr.dim == 512
    long_docs = [d * 6 for d in docs[:4]]
    sub_texts, sub_offs = split_subchunk_spans(long_docs, sub_chunk_chars=64)
    idx_sub = eng.build_compressed_index(
        long_docs, codec="e8_2b", sub_chunk_chars=64, use_metal=False, vector_space="q512_qr"
    )
    assert idx_sub.is_multi_vector and idx_sub.vector_space == EMB2_Q512_QR_VECTOR_SPACE
    # Query with an exact sub-chunk belonging to parent doc 1
    doc1_sub_text = sub_texts[int(sub_offs[1])]
    sub_i, sub_s = eng.search_compressed(idx_sub, doc1_sub_text, k=2, use_metal=False, add_query_prefix=False)
    assert int(sub_i[0]) == 1 and float(sub_s[0]) > 0.99

    idx_empty = eng.build_compressed_index([], codec="e8_2b", use_metal=False, vector_space="q512_qr")
    assert idx_empty.num_vectors == 0 and idx_empty.vector_space == EMB2_Q512_QR_VECTOR_SPACE and idx_empty.dim == 512

    # 3. CompactRetrievalIndex INT8 with q512_qr via build_index (dense, ndarray, and sub_chunk_chars)
    compact_q = eng.build_index(docs, mode="int8", vector_space="q512_qr")
    assert isinstance(compact_q, CompactRetrievalIndex)
    assert compact_q.dim == 512 and compact_q.vector_space == EMB2_Q512_QR_VECTOR_SPACE
    ci, cs = compact_q.search(q_q512, k=3, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE)
    assert int(ci[0]) == 9 and float(cs[0]) > 0.98
    with pytest.raises(ValueError, match="Vector space mismatch"):
        compact_q.search(q_q512, k=3)
    compact_arr = eng.build_index(vecs_768, mode="int8", vector_space="q512_qr")
    assert compact_arr.dim == 512 and compact_arr.vector_space == EMB2_Q512_QR_VECTOR_SPACE
    compact_sub = eng.build_index(long_docs, sub_chunk_chars=64, mode="int8", vector_space="q512_qr")
    assert compact_sub.dim == 512 and compact_sub.vector_space == EMB2_Q512_QR_VECTOR_SPACE and compact_sub.doc_offsets is not None
    sub_q_q512 = eng.project_to_q512(eng.encode_documents([doc1_sub_text], dimensions=768)[0])
    sci, scs = compact_sub.search(sub_q_q512, k=2, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE)
    assert int(sci[0]) == 1 and float(scs[0]) > 0.98

    # 4. Fail-closed search guards on FastEmbeddingGemma2.search_compressed
    q_mrl_512 = eng.encode_documents([docs[9]], dimensions=512)[0]
    with pytest.raises(ValueError, match="Vector space mismatch"):
        eng.search_compressed(idx_q, q_mrl_512, k=3, use_metal=False)
    with pytest.raises(ValueError, match="Vector space mismatch"):
        eng.search_compressed(idx_mrl, q_q512, k=3, use_metal=False, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE)
    with pytest.raises(ValueError, match="Vector space mismatch"):
        eng.search_compressed(idx_mrl, docs[0], k=3, use_metal=False, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE)

    # Unknown index.vector_space fails closed BEFORE encoding
    idx_bogus = build_compressed_index(np.ones((4, 512), dtype=np.float32), codec="e8_2b", use_metal=False)
    idx_bogus.vector_space = "unknown_space_v99"
    calls_before = len(eng._calls)  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="Unsupported vector_space"):
        eng.search_compressed(idx_bogus, "hello", k=2, use_metal=False)
    assert len(eng._calls) == calls_before  # type: ignore[attr-defined]

    # 5. Strict Gating checks (ALL fail fast BEFORE any encode call!)
    calls_before = len(eng._calls)  # type: ignore[attr-defined]
    # Gate A: explicit dim / mrl_dim != 512
    for bad_dim in (128, 256, 384, 768, True, False):
        with pytest.raises(ValueError, match="requires mrl_dim=512"):
            eng.build_compressed_index(docs, codec="e8_2b", mrl_dim=bad_dim, vector_space="q512_qr", use_metal=False)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="requires mrl_dim=512"):
            eng.build_index(docs, mrl_dim=bad_dim, vector_space="q512_qr")  # type: ignore[arg-type]
    # Reject 512D ndarray passed to engine build_* with q512_qr (prevents silently mis-tagging MRL-512D!)
    with pytest.raises(ValueError, match="768D EmbeddingGemma-2 vectors"):
        eng.build_compressed_index(
            np.ones((4, 512), dtype=np.float32), codec="e8_2b", vector_space="q512_qr", use_metal=False
        )
    with pytest.raises(ValueError, match="768D EmbeddingGemma-2 vectors"):
        eng.build_index(np.ones((4, 512), dtype=np.float32), vector_space="q512_qr")
    # Invalid vector_space string / type
    for bad_vs in ("", "unknown", True, 123):
        with pytest.raises(ValueError, match="vector_space"):
            eng.build_compressed_index(docs, codec="e8_2b", vector_space=bad_vs, use_metal=False)  # type: ignore[arg-type]
    assert len(eng._calls) == calls_before  # type: ignore[attr-defined]

    # Gate B: OpenInfinity int8 CoreML backend MUST be rejected even if W_proj exists!
    eng_oi = _make_emb2_linear_stub(w_proj, openinfinity=True)
    with pytest.raises(ValueError, match="OpenInfinity"):
        eng_oi.build_compressed_index(docs, codec="e8_2b", vector_space="q512_qr", use_metal=False)
    with pytest.raises(ValueError, match="OpenInfinity"):
        eng_oi.build_index(docs, vector_space="q512_qr")
    with pytest.raises(ValueError, match="OpenInfinity"):
        eng_oi.search_compressed(idx_q, "hello", k=2, use_metal=False)
    with pytest.raises(ValueError, match="OpenInfinity"):
        eng_oi.get_qr_subspace()
    assert len(eng_oi._calls) == 0  # type: ignore[attr-defined]

    # Gate C: Missing W_proj MUST be rejected loudly!
    eng_no_w = _make_emb2_linear_stub(None)
    with pytest.raises(ValueError, match="W_proj is unavailable"):
        eng_no_w.build_compressed_index(docs, codec="e8_2b", vector_space="q512_qr", use_metal=False)
    with pytest.raises(ValueError, match="W_proj is unavailable"):
        eng_no_w.build_index(docs, vector_space="q512_qr")
    with pytest.raises(ValueError, match="W_proj is unavailable"):
        eng_no_w.search_compressed(idx_q, "hello", k=2, use_metal=False)
    assert len(eng_no_w._calls) == 0  # type: ignore[attr-defined]

    # Direct encode_documents / encode_texts / encode_corpus vector_space="q512_qr" on real class methods
    eng_methods = _make_emb2_linear_stub(w_proj)
    # Restore real encode_documents to test its vector_space="q512_qr" path directly
    eng_methods.encode_documents = types.MethodType(FastEmbeddingGemma2.encode_documents, eng_methods)  # type: ignore[method-assign]
    v_q512_docs = eng_methods.encode_documents(docs[:3], vector_space="q512_qr")
    v_768_docs = eng_methods.encode_documents(docs[:3], dimensions=768)
    assert v_q512_docs.shape == (3, 512)
    assert float(np.max(np.abs(v_q512_docs - eng_methods.project_to_q512(v_768_docs)))) < 1e-6
    with pytest.raises(ValueError, match="requires dimensions=512"):
        eng_methods.encode_documents(docs[:2], dimensions=256, vector_space="q512_qr")
    assert eng_methods.encode_documents([], vector_space="q512_qr").shape == (0, 512)

    # Also test loading W_proj directly from weights_npz when _emb_proj_T32_np is None
    npz_file = tmp_path / "weights.npz"
    np.savez(npz_file, emb_proj=w_proj[:, :, None, None])
    eng_from_npz = _make_emb2_linear_stub(None, weights_npz=npz_file)
    assert eng_from_npz.get_qr_subspace().q_sha256 == eng.get_qr_subspace().q_sha256
    # Direct hidden-state pre-projection matches 768D -> Q_512 projection
    h_test = np.stack([_det_hidden_512(d) for d in docs[:4]], axis=0)
    assert float(np.max(np.abs(eng.project_hidden_to_q512(h_test) - eng.project_to_q512(l2_normalize_f32(h_test @ w_proj.T))))) < 2e-6
    assert float(np.max(np.abs(eng.reconstruct_from_q512(eng.project_to_q512(vecs_768[:4])) - vecs_768[:4]))) < 5e-6

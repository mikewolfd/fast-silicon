"""Pure-NumPy canonical thin-QR 512D lossless subspace projection for EmbeddingGemma-2.

EmbeddingGemma-2's text/vision trunk outputs 512D pooled hidden states mapped into 768D by a
single bias-free, activation-free rank-512 linear matrix ``W_proj`` (``768 x 512``):
``x_768 = l2(W_proj @ h_512)``.

Computing the unique FP64 thin QR factorization ``W_proj = Q_512 @ R_512`` with strictly positive
diagonal ``diag(R_512) > 0`` yields an exact orthonormal basis ``Q_512`` (``768 x 512``,
``Q_512^T Q_512 = I_512``) with zero extra model weights on disk:
  - ``y_512 = Q_512^T @ x_768`` preserves all 768D inner products and L2 norms losslessly
    (``< 5e-6`` max dot error, ``1.000000`` exact Top-10 parity).
  - Direct pre-projection ``l2(R_512 @ h_512)`` equals ``Q_512^T @ l2(W_proj @ h_512)``.
  - Reconstruction ``x_768 = Q_512 @ y_512`` recovers exact 768D coordinates (and any downstream
    MRL prefix ``x_768[:d]``) without loss.

Zero ``mlx`` and zero ``scipy`` imports by design.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
from typing import Any

import numpy as np

from fast_shared.retrieval_index import EMB2_Q512_QR_VECTOR_SPACE

EMB2_SOURCE_DIM: int = 768
EMB2_SUBSPACE_DIM: int = 512
EMB2_W_PROJ_HF_KEY: str = "language_model.embedding_projection.weight"
EMB2_W_PROJ_NPZ_KEY: str = "emb_proj"
EXPECTED_EMB2_Q512_QR_F32_SHA256: str = (
    "sha256:9e89b777b0a60b393f4fd4d297aaee925b018f085f13df60e1684d61f40a06ec"
)


def _l2_normalize_f32(vecs: np.ndarray) -> np.ndarray:
    """L2-normalize vectors along the last axis in float32 (zero vectors remain zero)."""
    f32 = np.ascontiguousarray(vecs, dtype=np.float32)
    if f32.size == 0:
        return f32
    norms = np.linalg.norm(f32, axis=-1, keepdims=True)
    return np.ascontiguousarray(
        np.where(norms > 1e-12, f32 / np.maximum(norms, 1e-12), np.float32(0.0)),
        dtype=np.float32,
    )


def _normalize_w_proj_shape(w_raw: np.ndarray) -> np.ndarray:
    arr = np.asarray(w_raw)
    if arr.ndim == 4 and arr.shape[2] == 1 and arr.shape[3] == 1:
        arr = arr[:, :, 0, 0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D (or [Out, In, 1, 1]) W_proj array, got shape {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def load_w_proj_from_npz(
    npz_path: str | Path,
    *,
    key: str = EMB2_W_PROJ_NPZ_KEY,
) -> np.ndarray:
    """Load EmbeddingGemma-2 ``W_proj`` ``[768, 512]`` float32 from an exported ``.npz`` archive."""
    path = Path(npz_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Weights archive not found: {path}")
    with np.load(path) as archive:
        if key not in archive.files:
            raise KeyError(f"Key {key!r} not found in {path} (available: {sorted(archive.files)[:10]}...)")
        return _normalize_w_proj_shape(archive[key])


def _read_safetensors_tensor_f32(sf_path: Path, tensor_name: str) -> np.ndarray:
    file_size = sf_path.stat().st_size
    if file_size < 8:
        raise ValueError(f"Safetensors file truncated ({file_size} bytes): {sf_path}")
    with sf_path.open("rb") as fp:
        hlen = struct.unpack("<Q", fp.read(8))[0]
        if hlen == 0 or 8 + hlen > file_size:
            raise ValueError(f"Invalid safetensors header length ({hlen}) in {sf_path}")
        hdr = json.loads(fp.read(hlen).decode("utf-8"))
        if not isinstance(hdr, dict) or tensor_name not in hdr:
            raise KeyError(f"Tensor {tensor_name!r} not found in {sf_path}")
        info: dict[str, Any] = hdr[tensor_name]
        dtype_str = str(info["dtype"]).upper()
        shape = tuple(int(s) for s in info["shape"])
        b0, b1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        base = 8 + hlen
        if b0 < 0 or b1 < b0 or base + b1 > file_size:
            raise ValueError(
                f"Invalid safetensors data offsets ({b0}, {b1}) for {tensor_name!r} in {sf_path}"
            )
        fp.seek(base + b0)
        raw = fp.read(b1 - b0)

    if dtype_str == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        arr = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(shape).copy()
    elif dtype_str == "F16":
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape).copy()
    elif dtype_str == "F32":
        arr = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    else:
        raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} for {tensor_name!r} in {sf_path}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def load_w_proj_from_safetensors(
    path_or_dir: str | Path,
    *,
    tensor_name: str = EMB2_W_PROJ_HF_KEY,
) -> np.ndarray:
    """Load ``W_proj`` ``[768, 512]`` float32 directly from a ``.safetensors`` file or HF model directory."""
    target = Path(path_or_dir).expanduser().resolve()
    if target.is_file():
        return _normalize_w_proj_shape(_read_safetensors_tensor_f32(target, tensor_name))
    if not target.is_dir():
        raise FileNotFoundError(f"Safetensors file or model directory not found: {target}")

    single = target / "model.safetensors"
    if single.is_file():
        return _normalize_w_proj_shape(_read_safetensors_tensor_f32(single, tensor_name))

    index_json = target / "model.safetensors.index.json"
    if index_json.is_file():
        idx_meta = json.loads(index_json.read_text(encoding="utf-8"))
        weight_map = idx_meta.get("weight_map") if isinstance(idx_meta, dict) else None
        if isinstance(weight_map, dict) and tensor_name in weight_map:
            shard_rel = str(weight_map[tensor_name])
            shard_name = Path(shard_rel).name
            if shard_name != shard_rel:
                raise ValueError(f"Unsafe shard path {shard_rel!r} in {index_json}")
            return _normalize_w_proj_shape(_read_safetensors_tensor_f32(target / shard_name, tensor_name))
        raise KeyError(f"Tensor {tensor_name!r} not listed in {index_json}")

    for sf_cand in sorted(target.glob("*.safetensors")):
        try:
            return _normalize_w_proj_shape(_read_safetensors_tensor_f32(sf_cand, tensor_name))
        except KeyError:
            continue

    raise FileNotFoundError(f"No safetensors file containing {tensor_name!r} found under {target}")


@dataclass(frozen=True)
class CanonicalQRSubspace:
    """Deterministic sign-canonical thin-QR basis ``W_proj = Q_512 @ R_512`` (``diag(R_512) > 0``)."""

    vector_space: str
    source_dim: int
    subspace_dim: int
    q_f32: np.ndarray
    r_f32: np.ndarray
    r_T_f32: np.ndarray
    q_sha256: str
    r_diag_min: float

    def project_768_to_512(
        self,
        vecs_768: np.ndarray,
        *,
        normalize: bool = True,
    ) -> np.ndarray:
        """Project 768D EmbeddingGemma-2 vectors into canonical 512D ``Q_512`` coordinates (``x @ Q_512``)."""
        arr = np.asarray(vecs_768, dtype=np.float32)
        if arr.ndim not in (1, 2, 3):
            raise ValueError(f"Expected 1D, 2D, or 3D array for project_768_to_512, got shape {arr.shape}")
        if int(arr.shape[-1]) != self.source_dim:
            raise ValueError(
                f"Expected trailing dim {self.source_dim} for {self.vector_space!r} projection, "
                f"got shape {arr.shape}"
            )
        if arr.size == 0:
            return np.empty((*arr.shape[:-1], self.subspace_dim), dtype=np.float32)
        proj = np.ascontiguousarray(arr @ self.q_f32, dtype=np.float32)
        return _l2_normalize_f32(proj) if normalize else proj

    def project_hidden_to_512(
        self,
        hidden_512: np.ndarray,
        *,
        normalize: bool = True,
    ) -> np.ndarray:
        """Direct pre-projection from 512D pooled hidden states into ``Q_512`` (``l2(h @ R_512^T)``)."""
        arr = np.asarray(hidden_512, dtype=np.float32)
        if arr.ndim not in (1, 2, 3):
            raise ValueError(f"Expected 1D, 2D, or 3D array for project_hidden_to_512, got shape {arr.shape}")
        if int(arr.shape[-1]) != self.subspace_dim:
            raise ValueError(
                f"Expected trailing dim {self.subspace_dim} for direct R_512 projection, "
                f"got shape {arr.shape}"
            )
        if arr.size == 0:
            return np.empty((*arr.shape[:-1], self.subspace_dim), dtype=np.float32)
        proj = np.ascontiguousarray(arr @ self.r_T_f32, dtype=np.float32)
        return _l2_normalize_f32(proj) if normalize else proj

    def reconstruct_512_to_768(
        self,
        vecs_512: np.ndarray,
        *,
        truncate_dim: int | None = None,
        normalize: bool = True,
    ) -> np.ndarray:
        """Losslessly reconstruct 768D embeddings (``y @ Q_512^T``), optionally MRL-truncating afterward."""
        arr = np.asarray(vecs_512, dtype=np.float32)
        if arr.ndim not in (1, 2, 3):
            raise ValueError(f"Expected 1D, 2D, or 3D array for reconstruct_512_to_768, got shape {arr.shape}")
        if int(arr.shape[-1]) != self.subspace_dim:
            raise ValueError(
                f"Expected trailing dim {self.subspace_dim} for {self.vector_space!r} reconstruction, "
                f"got shape {arr.shape}"
            )
        out_dim = self.source_dim
        if truncate_dim is not None:
            if (
                isinstance(truncate_dim, (bool, np.bool_))
                or not isinstance(truncate_dim, (int, np.integer))
                or int(truncate_dim) <= 0
                or int(truncate_dim) > self.source_dim
            ):
                raise ValueError(
                    f"truncate_dim must be an integer in [1, {self.source_dim}], got {truncate_dim!r}"
                )
            out_dim = int(truncate_dim)
        if arr.size == 0:
            return np.empty((*arr.shape[:-1], out_dim), dtype=np.float32)
        rec = np.ascontiguousarray(arr @ self.q_f32[:out_dim, :].T, dtype=np.float32)
        return _l2_normalize_f32(rec) if normalize else rec


def compute_canonical_qr_basis(
    w_proj: np.ndarray,
    *,
    expected_shape: tuple[int, int] | None = (EMB2_SOURCE_DIM, EMB2_SUBSPACE_DIM),
    vector_space: str = EMB2_Q512_QR_VECTOR_SPACE,
    min_diag_abs: float = 1e-8,
) -> CanonicalQRSubspace:
    """Compute canonical FP64 thin QR ``W_proj = Q @ R`` with ``diag(R) > 0``, cast to read-only FP32."""
    w32 = _normalize_w_proj_shape(w_proj)
    out_dim, in_dim = int(w32.shape[0]), int(w32.shape[1])
    if expected_shape is not None and (out_dim, in_dim) != expected_shape:
        raise ValueError(
            f"W_proj must have shape {expected_shape} for {vector_space!r}, got {(out_dim, in_dim)}"
        )
    if out_dim < in_dim or in_dim <= 0:
        raise ValueError(f"W_proj must satisfy out_dim >= in_dim > 0, got {(out_dim, in_dim)}")

    w64 = np.asarray(w32, dtype=np.float64)
    if not bool(np.all(np.isfinite(w64))):
        raise ValueError("W_proj contains non-finite values")

    q_raw, r_raw = np.linalg.qr(w64, mode="reduced")
    r_diag = np.diag(r_raw)
    r_diag_abs = np.abs(r_diag)
    r_diag_min = float(r_diag_abs.min())
    if not np.isfinite(r_diag_min) or r_diag_min <= float(min_diag_abs):
        raise ValueError(
            f"W_proj is rank-deficient or ill-conditioned (min |diag(R)|={r_diag_min:.3e} <= {min_diag_abs:.3e})"
        )

    qr_signs = np.where(r_diag >= 0.0, 1.0, -1.0)
    q_qr64 = np.ascontiguousarray(q_raw * qr_signs[None, :], dtype=np.float64)
    r_qr64 = np.ascontiguousarray(r_raw * qr_signs[:, None], dtype=np.float64)

    q_f32 = np.ascontiguousarray(q_qr64.astype(np.float32), dtype=np.float32)
    r_f32 = np.ascontiguousarray(r_qr64.astype(np.float32), dtype=np.float32)
    r_T_f32 = np.ascontiguousarray(r_f32.T, dtype=np.float32)
    q_sha256 = f"sha256:{hashlib.sha256(q_f32.tobytes()).hexdigest()}"

    q_f32.setflags(write=False)
    r_f32.setflags(write=False)
    r_T_f32.setflags(write=False)

    return CanonicalQRSubspace(
        vector_space=vector_space,
        source_dim=out_dim,
        subspace_dim=in_dim,
        q_f32=q_f32,
        r_f32=r_f32,
        r_T_f32=r_T_f32,
        q_sha256=q_sha256,
        r_diag_min=r_diag_min,
    )


def load_canonical_qr_subspace(
    source: str | Path | np.ndarray,
    *,
    expected_shape: tuple[int, int] | None = (EMB2_SOURCE_DIM, EMB2_SUBSPACE_DIM),
) -> CanonicalQRSubspace:
    """Load ``W_proj`` from an array, ``.npz``, ``.safetensors``, or checkpoint dir and compute canonical QR."""
    if isinstance(source, np.ndarray):
        w_proj = source
    else:
        p = Path(source).expanduser().resolve()
        if p.is_file():
            if p.suffix == ".npz":
                w_proj = load_w_proj_from_npz(p)
            elif p.suffix == ".safetensors":
                w_proj = load_w_proj_from_safetensors(p)
            else:
                raise ValueError(f"Unsupported W_proj weight file format: {p}")
        elif p.is_dir():
            npz_cands = (
                p / "embeddinggemma_2_f16.npz",
                p / "weights" / "embeddinggemma_2_f16.npz",
                p / "artifacts" / "weights" / "embeddinggemma_2_f16.npz",
            )
            found_npz = next((c for c in npz_cands if c.is_file()), None)
            if found_npz is not None:
                w_proj = load_w_proj_from_npz(found_npz)
            else:
                w_proj = load_w_proj_from_safetensors(p)
        else:
            raise FileNotFoundError(f"W_proj source path not found: {p}")
    return compute_canonical_qr_basis(w_proj, expected_shape=expected_shape)


__all__ = [
    "EMB2_Q512_QR_VECTOR_SPACE",
    "EMB2_SOURCE_DIM",
    "EMB2_SUBSPACE_DIM",
    "EMB2_W_PROJ_HF_KEY",
    "EMB2_W_PROJ_NPZ_KEY",
    "EXPECTED_EMB2_Q512_QR_F32_SHA256",
    "CanonicalQRSubspace",
    "compute_canonical_qr_basis",
    "load_canonical_qr_subspace",
    "load_w_proj_from_npz",
    "load_w_proj_from_safetensors",
]

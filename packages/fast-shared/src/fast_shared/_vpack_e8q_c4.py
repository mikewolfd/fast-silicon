"""Dense E8Q C4 codec. One nibble selects a unit root per eight coordinates."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np

from ._vpack_pq4d import (
    _build_pq4d_c16_dense_kernel,
    _build_pq4d_c16_dense_qtiled_kernel,
    pack_nibbles_u32,
    unpack_nibbles_u32,
)

# Wire order is part of the codec. Each support holds all even-negative sign
# patterns in lexicographic order, beginning with four negative coordinates.
_SIGNS = np.array(
    [s for s in itertools.product((-0.5, 0.5), repeat=4) if s.count(-0.5) % 2 == 0],
    dtype=np.float32,
)
C4_ROOTS = np.zeros((16, 8), dtype=np.float32)
C4_ROOTS[:8, :4] = _SIGNS
C4_ROOTS[8:, 4:] = _SIGNS
C4_ROOTS.setflags(write=False)


def encode_e8q_c4(rotated: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Select the nearest fixed root and compute the v3 unbiased scale and bias."""
    n, dim = rotated.shape
    packed = np.empty((n, dim // 64), dtype=np.uint32)
    sb = np.empty((n, 2), dtype=np.float16)
    for start in range(0, n, 512):
        x = rotated[start : start + 512]
        sl = slice(start, start + len(x))
        products = x.reshape(len(x), dim // 8, 8) @ C4_ROOTS.T
        best = products.argmax(axis=2)
        dot = np.take_along_axis(products, best[..., None], axis=2).sum(axis=1)[:, 0]
        norm2 = np.einsum("nd,nd->n", x, x)
        packed[sl] = pack_nibbles_u32(best)
        sb[sl, 0] = np.divide(norm2, dot, out=np.zeros_like(dot), where=dot > 0)
        sb[sl, 1] = -0.5 * norm2
    return packed, sb


def e8q_c4_score_cpu(
    q_rot: np.ndarray, q_const: np.ndarray, codes: np.ndarray, sb: np.ndarray
) -> np.ndarray:
    """Score packed rows against float lookup tables in bounded document chunks."""
    nq, dim = q_rot.shape
    groups = dim // 8
    table = q_rot.reshape(nq, groups, 8) @ C4_ROOTS.T
    group_ids = np.arange(groups)
    out = np.empty((nq, len(codes)), dtype=np.float32)
    for start in range(0, len(codes), 1024):
        sl = slice(start, start + 1024)
        ids = unpack_nibbles_u32(codes[sl])
        scale, bias = sb[sl].astype(np.float32).T
        for qi in range(nq):
            scores = table[qi, group_ids, ids].sum(axis=1) * scale + bias + q_const[qi]
            out[qi, sl] = np.where((bias > 0) & ~np.isnan(scores), 0.0, scores)
    return out


def e8q_c4_score_metal(
    mx: Any, q_rot: Any, q_const: Any, codes: Any, sb: Any, roots: Any
) -> Any:
    """Use the production nibble scanner with a C4-specific eight-coordinate LUT."""
    nq, dim = q_rot.shape
    n = codes.shape[0]
    lut = mx.contiguous(q_rot.reshape(nq, dim // 8, 8) @ roots.T)
    # The scanner consumes eight nibbles per word. Its layout dimension counts
    # four coordinates per LUT group, independent of how that LUT was generated.
    layout_dim = dim // 2
    if nq == 1:
        kernel, rows = _build_pq4d_c16_dense_kernel(layout_dim, use_scale_bias=True)
        tiles = 1
    else:
        kernel, rows = _build_pq4d_c16_dense_qtiled_kernel(
            layout_dim, q_tile=4, use_fp16_sram=True, use_scale_bias=True
        )
        tiles = (nq + 3) // 4
    (scores,) = kernel(  # guard: allow-fp32 — retrieval scores retain the v3 ABI
        inputs=[lut, q_const, codes, sb],
        output_shapes=[(nq, n)],
        output_dtypes=[mx.float32],
        grid=(((n + rows - 1) // rows) * 128, tiles, 1),
        threadgroup=(128, 1, 1),
    )
    return scores

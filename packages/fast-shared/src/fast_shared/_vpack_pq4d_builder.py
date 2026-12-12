"""Build PQ4D codes and refinement planes in bounded row groups."""

from __future__ import annotations

import numpy as np
from ._vpack_grouped9 import PACKED_TYPES
from ._vpack_common import _FWHT_BLAS_BLOCKS, _FWHT_BUILD_ROWS, _cached_fwht_signs, _resolve_use_metal, fwht128x2, fwht128x2_mlx, l2_normalize_f32
from ._vpack_pq4d import _train_pq4d_centroids, encode_pq4d_c16_with_codebook

# The ordinary in-memory builder is cheaper on small inputs. Above 64 MiB of FP32
# source coordinates, cap each normalization, rotation and assignment at 4,096 rows.
BOUNDED_BUILD_THRESHOLD_BYTES = 64 << 20
_GROUP = 4096


def _normalize(raw):
    rows = l2_normalize_f32(raw)
    valid = ~(np.linalg.norm(rows, axis=-1) < np.float32(1e-6))
    if not valid.all():
        rows[~valid] = 0
    return rows, valid


def build_rows(raw, *, seed, iters, use_metal, precision, include_fp16):
    n, dim = raw.shape
    valid_rows = np.empty(n, np.bool_)
    sums = np.zeros(dim, np.float64)
    step = min(_GROUP, max(1, (16 << 20) // (4 * dim)))
    high = low = scales = fp16 = None
    row_type = PACKED_TYPES.get(precision)
    if row_type is not None:
        high = np.empty((n, dim), np.int8)
        low = np.empty((n, dim // row_type.low_divisor), np.uint8)
        scales = np.empty(row_type.scale_shape(n, dim), np.float16)
    elif include_fp16:
        fp16 = np.empty((n, dim), np.float16)

    for pos in range(0, n, step):
        sl = slice(pos, pos + step)
        rows, valid = _normalize(raw[sl])
        valid_rows[sl] = valid
        # Carry the previous FP64 partial into the same row-order reduction as np.mean.
        block = np.empty((len(rows) + 1, dim), np.float64)
        block[0] = sums
        block[1:] = rows
        sums = np.sum(block, axis=0)
        if high is not None:
            if not np.all(np.isfinite(rows)):
                raise ValueError(f"{precision} requires finite normalized document vectors")
            high[sl], low[sl], scales[sl] = row_type.encode_planes(rows)
        elif fp16 is not None:
            fp16[sl] = rows
    count = int(np.count_nonzero(valid_rows))
    mu = (sums / max(count, 1)).astype(np.float32)
    codes = np.zeros((n, dim // 32), np.uint32)
    scale_bias = np.empty((n, 2), np.float16)
    scale_bias[:, 0] = 0
    scale_bias[:, 1] = 1
    centroids = np.zeros((16, 4), np.float32)
    if count:
        mx = _resolve_use_metal(use_metal)
        r1, r2 = _cached_fwht_signs(dim, int(seed))
        device_rotation = mx is not None and n >= 512
        if device_rotation:
            center, first_signs, second_signs = (mx.array(a) for a in (mu, r1, r2))

        def rotated_batches(selected):
            # CPU BLAS can sum a short matrix tail in a different order. Preserve
            # the ordinary builder's original row positions and matrix shapes.
            if not device_rotation:
                blocks = dim // 128
                rows_per_call, remainder = divmod(_FWHT_BLAS_BLOCKS, blocks)
                width = _FWHT_BUILD_ROWS
                if remainder == 0 and rows_per_call and width % rows_per_call == 0:
                    width = rows_per_call
                for start in range(0, n, width):
                    stop = min(start + width, n)
                    if selected is not None:
                        first, last = np.searchsorted(selected, (start, stop))
                        if first == last:
                            continue
                    rows, _ = _normalize(raw[start:stop])
                    rotated = fwht128x2(rows - mu[None, :], r1, r2)
                    if selected is None:
                        yield start, slice(start, stop), rotated
                    else:
                        ids = selected[first:last]
                        yield first, ids, rotated[ids - start]
                return

            size = n if selected is None else len(selected)
            for start in range(0, size, step):
                sl = slice(start, min(start + step, size))
                loc = sl if selected is None else selected[sl]
                rows, _ = _normalize(raw[loc])
                result = fwht128x2_mlx(mx.array(rows) - center[None, :], first_signs, second_signs, chunk_rows=step)
                mx.eval(result)  # guard: allow-eval
                yield start, loc, np.asarray(result, dtype=np.float32)

        # Sample the same 4D blocks and consume the same RNG draws as the ordinary builder.
        g = dim // 4
        rng = np.random.default_rng(int(seed) + 1)
        sample_ids = rng.choice(count * g, size=min(count * g, 65536), replace=False)
        ord_rows = sample_ids // g
        source = np.flatnonzero(valid_rows)[ord_rows] if count < n else ord_rows
        unique_rows, inverse = np.unique(source, return_inverse=True)
        sample = np.empty((len(sample_ids), 4), np.float32)
        # Sorting locates all requested four-coordinate blocks in a row group in O(log Q).
        perm = np.argsort(inverse, kind="stable")
        sorted_inverse = inverse[perm]
        for pos, _, rotated in rotated_batches(unique_rows):
            end = pos + len(rotated)
            sel = perm[np.searchsorted(sorted_inverse, pos) : np.searchsorted(sorted_inverse, end)]
            rotated = rotated.reshape(len(rotated), g, 4)
            sample[sel] = rotated[inverse[sel] - pos, sample_ids[sel] % g]
        centroids = _train_pq4d_centroids(sample, rng, iters, mx if count >= 256 else None)

        # Use original row order even when zero embeddings were excluded from fitting.
        nonzero = np.flatnonzero(valid_rows) if count < n else None
        for _, loc, rotated in rotated_batches(nonzero):
            codes[loc], scale_bias[loc] = encode_pq4d_c16_with_codebook(
                rotated,
                centroids,
                normalize=False,
                apply_fwht=False,
                return_scale_bias=True,
                use_metal=bool(mx is not None and count >= 256),
                _metal_min_rows=1,
                chunk_vecs=step,
            )
    packed = row_type(high, low, scales) if high is not None else None
    return dict(
        mu_f32=mu,
        codebook_f32=centroids,
        codes_u32=codes,
        scale_bias_f16=scale_bias,
        rerank_fp16=fp16,
        rerank_packed10=packed if precision == "packed10" else None,
        rerank_grouped9=packed if precision == "grouped9" else None,
    )

"""Bounded output projection, tiled greedy reduction, and disk-backed fallback."""

from contextlib import ExitStack
from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from fast_shared.exact_linear_kernels import (
    multi_row_gemv_exact_bf16,
    multi_row_qmv_exact_bf16,
)

from .ple import SafeTensorMMap, _DTYPES

ACTIVE_VOCAB_SIZE = 248_077
_TILE_ROWS = 4096


class HeadRows(nn.Module):
    def __init__(self, weight, scales=None, biases=None, *, spec=None, bias=None):
        super().__init__()
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self.spec = spec
        self.bias = bias
        self._active_size = weight.shape[0]

    @property
    def size(self):
        return self._active_size

    def pad_for_qmv(self, multiple=8):
        """Align affine weights to the fast QMV kernel without adding token IDs."""
        if multiple < 1:
            raise ValueError("row alignment must be positive")
        count = (-self.size) % multiple
        if self.spec is None or self.spec["mode"] != "affine" or not count:
            return self
        if self.weight.shape[0] == self.size + count:
            return self

        def pad(x):
            if x is None:
                return None
            return mx.pad(x[: self.size], [(0, count), *[(0, 0)] * (x.ndim - 1)])

        head = HeadRows(
            pad(self.weight),
            pad(self.scales),
            pad(self.biases),
            spec=self.spec,
            bias=pad(self.bias),
        )
        head._active_size = self.size
        return head

    def select(self, indices):
        if not isinstance(indices, (slice, mx.array)):
            indices = mx.array(np.asarray(indices, dtype=np.int32))

        def rows(x):
            return None if x is None else x[: self.size][indices]

        return HeadRows(
            rows(self.weight),
            rows(self.scales),
            rows(self.biases),
            spec=self.spec,
            bias=rows(self.bias),
        )

    def __call__(self, x):
        if self.spec is not None:
            y = mx.quantized_matmul(
                x,
                self.weight,
                self.scales,
                self.biases,
                transpose=True,
                **self.spec,
            )
        else:
            y = x @ self.weight.T
        y = y if self.bias is None else y + self.bias
        return y[..., : self.size]

    def exact_row(self, x):
        """Use shared decode kernels on the native formats they support."""
        row = x.reshape(1, 1, -1)
        result = None
        if self.spec is None:
            result = multi_row_gemv_exact_bf16(row, self.weight)
        elif self.spec["mode"] == "affine" and self.biases is not None:
            result = multi_row_qmv_exact_bf16(
                row,
                self.weight,
                self.scales,
                self.biases,
                group_size=self.spec["group_size"],
                bits=self.spec["bits"],
            )
        if result is None:
            return self(x)
        result = result.reshape(-1)
        if self.bias is not None:
            result = result + self.bias
        return result[: self.size]


def _mlx_tensor(payload, kind, shape):
    values = mx.array(np.frombuffer(payload, dtype=_DTYPES[kind]).reshape(shape))
    return values.view(mx.bfloat16) if kind == "BF16" else values


def restore_fp8(weight, scale, block_size, row_ids=None):
    br, bc = block_size
    r = (
        mx.arange(weight.shape[-2])
        if row_ids is None
        else mx.array(np.asarray(row_ids, dtype=np.int32))
    )
    c = mx.arange(weight.shape[-1])
    return (
        mx.from_fp8(weight, dtype=mx.bfloat16)
        * scale[..., (r // br)[:, None], (c // bc)[None, :]]
    ).astype(mx.bfloat16)


class ColdLMHead:
    """Hold only file mappings and tensor ranges until fallback needs output rows."""

    wired_bytes = 0

    def __init__(self, sources, active_vocab_size, *, spec=None, fp8_block_size=None):
        self.size = active_vocab_size
        self.spec = spec
        self.fp8_block_size = fp8_block_size
        self._files = ExitStack()
        files = {}
        self._tensors = {}
        try:
            for field, (path, key) in sources.items():
                if path not in files:
                    files[path] = self._files.enter_context(SafeTensorMMap(path))
                self._tensors[field] = files[path].tensor(key)
        except BaseException:
            self.close()
            raise

    def _read_fields(self, runs):
        fields = {}
        count = sum(len(run) for run in runs)
        for name, t in self._tensors.items():
            if name != "weight_scale_inv":
                data = b"".join(
                    t.read(int(run[0]), len(run)) for run in runs if len(run)
                )
                fields[name] = _mlx_tensor(data, t.kind, (count, *t.shape[1:]))
        return fields

    def _restore(self, fields, ordered):
        if self.fp8_block_size is not None:
            scale = self._tensors["weight_scale_inv"]
            values = _mlx_tensor(
                scale.read(count=scale.shape[0]), scale.kind, scale.shape
            )
            fields["weight"] = restore_fp8(
                fields["weight"], values, self.fp8_block_size, ordered
            )
        return HeadRows(**fields, spec=self.spec)

    def rows(self, indices):
        if isinstance(indices, slice):
            start, stop, step = indices.indices(self.size)
            if step == 1:
                run = range(start, stop)
                return self._restore(self._read_fields([run]), run)
            indices = range(start, stop, step)
        idx = np.asarray(indices, dtype=np.int64)
        if idx.ndim != 1 or np.any((idx < 0) | (idx >= self.size)):
            raise IndexError("LM head row outside the active vocabulary")
        if idx.size == 0:
            return self.rows(slice(0, 0))
        ordered, inverse = np.unique(idx, return_inverse=True)
        runs = np.split(ordered, np.flatnonzero(np.diff(ordered) != 1) + 1)
        head = self._restore(self._read_fields(runs), ordered)
        return head if np.array_equal(ordered, idx) else head.select(inverse)

    def compute_full_logits_1d(self, hidden):
        x = hidden.reshape(-1)
        tiles = []
        for start in range(0, self.size, _TILE_ROWS):
            y = self.rows(slice(start, start + _TILE_ROWS)).exact_row(x)
            mx.eval(y)  # guard: allow-eval
            tiles.append(y)
        return mx.concatenate(tiles)

    def close(self):
        self._files.close()


@lru_cache(maxsize=1)
def _bf16_tiles_kernel():
    # Each SIMD group accumulates a row. Only tile statistics leave the kernel.
    return mx.fast.metal_kernel(
        name="qwen4_bf16_output_tiles",
        input_names=["x", "weight", "allowed"],
        output_names=["winner", "summary"],
        source="""
            constexpr uint rows_per_tile = 64;
            threadgroup float scores[rows_per_tile];
            uint lane = thread_index_in_simdgroup;
            uint sg = simdgroup_index_in_threadgroup;
            uint tile = threadgroup_position_in_grid.x;
            uint rows = weight_shape[0], width = weight_shape[1];
            uint first = tile * rows_per_tile;
            for (uint j = sg; j < rows_per_tile; j += 8) {
                uint row = first + j;
                float dot = 0.0f;
                if (row < rows) {
                    for (uint k = lane; k < width; k += 32)
                        dot = metal::fma(float(x[k]), float(weight[row * width + k]), dot);
                }
                float sum = simd_sum(dot);
                if (lane == 0) scores[j] = row < rows ? float(static_cast<T>(sum)) : -INFINITY;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (thread_position_in_threadgroup.x != 0) return;
            float best = -INFINITY, second = -INFINITY, valid_best = -INFINITY;
            bool nan = false;
            int id = int(first);
            uint n = metal::min(rows - first, rows_per_tile);
            for (uint j = 0; j < n; ++j) {
                float score = scores[j];
                if ((as_type<uint>(score) & 0x7fffffffu) > 0x7f800000u) {
                    nan = true;
                    continue;
                }
                if (score > best) {
                    second = best;
                    best = score;
                    id = int(first + j);
                } else {
                    second = metal::max(second, score);
                }
                if (TELEMETRY && (!MASKED || allowed[first + j]))
                    valid_best = metal::max(valid_best, score);
            }
            winner[tile] = nan ? -1 : id;
            uint i = tile * (TELEMETRY ? 5 : 1);
            summary[i] = best;
            if (TELEMETRY) {
                float z = 0.0f, moment = 0.0f, valid_z = 0.0f;
                for (uint j = 0; j < n; ++j) {
                    float score = scores[j];
                    if (metal::isfinite(best) && metal::isfinite(score)) {
                        float diff = score - best;
                        float p = metal::exp(diff);
                        z += p;
                        moment += p * diff;
                    }
                    if (metal::isfinite(valid_best) && (!MASKED || allowed[first + j]))
                        valid_z += metal::exp(score - valid_best);
                }
                summary[i + 1] = second;
                summary[i + 2] = metal::isfinite(best) ? best + metal::log(z) : best;
                summary[i + 3] = metal::log(z) - moment / z;
                summary[i + 4] = metal::isfinite(valid_best) ? valid_best + metal::log(valid_z) : valid_best;
            }
        """,
    )


def _logit_tile(y, start, telemetry, valid_mask):
    best_idx = mx.argmax(y)
    best = mx.max(y)
    win = mx.where(mx.any(mx.isnan(y)), -1, best_idx.astype(mx.int32) + start)
    if not telemetry:
        return win, best.reshape(1)
    f = y.astype(mx.float32)
    second = mx.max(mx.where(mx.arange(y.size) == best_idx, -mx.inf, f))
    lse = mx.logsumexp(f)
    center = mx.where(mx.isfinite(best), best, 0)
    shift = f - center
    p = mx.exp(f - lse)
    entropy = lse - center - mx.sum(p * mx.where(mx.isfinite(shift), shift, 0))
    valid = (
        lse if valid_mask is None else mx.logsumexp(mx.where(valid_mask, f, -mx.inf))
    )
    return win, mx.stack((best.astype(mx.float32), second, lse, entropy, valid))


def _argmax_bf16_single_pass(
    x, head, *, telemetry=False, valid_mask=None, tile_rows=None
):
    """Score once and reduce before returning winner/telemetry.

    Dense BF16 GPU heads run a fused 64-row Metal tile kernel that never builds a
    vocab logits vector. Quantized heads run a single quantized matmul by default
    (matching the 0.5 MiB BF16 output buffer without 61 separate kernel launches),
    while explicit `tile_rows` or large dense CPU/non-BF16 heads tile cleanly.
    """
    if head.size < 1 or (tile_rows is not None and tile_rows < 1):
        raise ValueError("output projection requires positive row counts")
    if valid_mask is not None and (
        valid_mask.shape != (head.size,) or valid_mask.dtype != mx.bool_
    ):
        raise ValueError("valid_mask must be boolean and match active output rows")
    if (
        head.spec is None
        and head.bias is None
        and head.weight.dtype == x.dtype == mx.bfloat16
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
    ):
        tiles = (head.size + 63) // 64
        winners, stats = _bf16_tiles_kernel()(
            inputs=[
                x,
                head.weight,
                mx.array([True]) if valid_mask is None else valid_mask,
            ],
            template=[
                ("T", mx.bfloat16),
                ("TELEMETRY", telemetry),
                ("MASKED", valid_mask is not None),
            ],
            grid=(tiles * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(tiles,), (tiles, 5 if telemetry else 1)],
            output_dtypes=[mx.int32, mx.float32],
        )
    elif tile_rows is None and (head.spec is not None or head.size <= _TILE_ROWS):
        y = head(x)
        if not telemetry:
            best_idx = mx.argmax(y).astype(mx.int32)
            return mx.where(mx.any(mx.isnan(y)), -1, best_idx), None
        win, tile_stats = _logit_tile(y, 0, True, valid_mask)
        summary = mx.stack(
            (
                tile_stats[2],
                tile_stats[3],
                tile_stats[0] - tile_stats[1],
                tile_stats[4],
            )
        )
        return win, mx.where(win < 0, mx.full_like(summary, mx.nan), summary)
    else:
        step = _TILE_ROWS if tile_rows is None else tile_rows
        pieces = []
        for start in range(0, head.size, step):
            sl = slice(start, start + step)
            y = head.select(sl)(x)
            pieces.append(
                _logit_tile(
                    y, start, telemetry, None if valid_mask is None else valid_mask[sl]
                )
            )
        winners, stats = (mx.stack(values) for values in zip(*pieces))
    top_tile = mx.argmax(stats[:, 0])
    bad = mx.any(winners < 0)
    idx = mx.where(bad, -1, winners[top_tile])
    if not telemetry:
        return idx, None
    best = stats[top_tile, 0]
    second = mx.maximum(
        stats[top_tile, 1],
        mx.max(mx.where(mx.arange(winners.size) == top_tile, -mx.inf, stats[:, 0])),
    )
    masses = stats[:, 2]
    lse = mx.logsumexp(masses)
    log_mix = masses - lse
    entropy = mx.sum(
        mx.exp(log_mix) * mx.where(mx.isfinite(masses), stats[:, 3] - log_mix, 0)
    )
    summary = mx.stack((lse, entropy, best - second, mx.logsumexp(stats[:, 4])))
    return idx, mx.where(bad, mx.full_like(summary, mx.nan), summary)


@lru_cache(maxsize=16)
def _q6_g64_argmax_rows_kernel(n_rows: int, in_dims: int):
    """Single-weight-pass 6-bit BF16 g64 QMV + tile argmax (`0.0 ULP` vs MLX qmv_fast).

    Reads 4 six-bit codes per 3 bytes (vpt=8, step=256 = 4 g64 groups per loop step),
    accumulates `R <= 5` rows in registers, rounds each dot to BF16 before argmax,
    preserves lowest-index tie-breaking and NaN -> -1 sentinel, and masks odd vocab tails.
    """
    w_stride = (in_dims * 6) // 32
    s_stride = in_dims // 64
    return mx.fast.metal_kernel(
        name=f"qwen4_q6_g64_argmax_r{n_rows}_d{in_dims}",
        input_names=["x", "weight", "scales", "biases"],
        output_names=["tile_winners", "tile_scores"],
        header="""
            inline const device uchar* _as_uchar(const device uint32_t* p) { return (const device uchar*)p; }
            inline const constant uchar* _as_uchar(const constant uint32_t* p) { return (const constant uchar*)p; }
        """,
        source=f"""
            constexpr uint R = {n_rows};
            constexpr uint IN_D = {in_dims};
            constexpr uint W_STRIDE = {w_stride};
            constexpr uint S_STRIDE = {s_stride};
            constexpr uint ROWS_PER_TILE = 64;
            threadgroup float scores[R][ROWS_PER_TILE];
            uint lane = thread_index_in_simdgroup;
            uint sg = simdgroup_index_in_threadgroup;
            uint tile = threadgroup_position_in_grid.x;
            uint first = tile * ROWS_PER_TILE;
            for (uint j = sg; j < ROWS_PER_TILE; j += 8) {{
                uint row = first + j;
                float acc[R];
                #pragma unroll
                for (uint r = 0; r < R; ++r) acc[r] = 0.0f;
                if (row < ACTIVE_ROWS) {{
                    auto w_bytes = _as_uchar(weight + (size_t)row * W_STRIDE);
                    auto sc = scales + (size_t)row * S_STRIDE;
                    auto bi = biases + (size_t)row * S_STRIDE;
                    for (uint k = 0; k < IN_D; k += 256) {{
                        uint elem = k + lane * 8;
                        uint grp = elem / 64;
                        float s = float(sc[grp]);
                        float b = float(bi[grp]);
                        uint boff0 = (elem / 4) * 3;
                        uint v0 = uint(w_bytes[boff0]) | (uint(w_bytes[boff0 + 1]) << 8) | (uint(w_bytes[boff0 + 2]) << 16);
                        float c0 = float(v0 & 0x3Fu);
                        float c1 = float((v0 >> 6) & 0x3Fu);
                        float c2 = float((v0 >> 12) & 0x3Fu);
                        float c3 = float((v0 >> 18) & 0x3Fu);
                        uint boff1 = boff0 + 3;
                        uint v1 = uint(w_bytes[boff1]) | (uint(w_bytes[boff1 + 1]) << 8) | (uint(w_bytes[boff1 + 2]) << 16);
                        float c4 = float(v1 & 0x3Fu);
                        float c5 = float((v1 >> 6) & 0x3Fu);
                        float c6 = float((v1 >> 12) & 0x3Fu);
                        float c7 = float((v1 >> 18) & 0x3Fu);
                        #pragma unroll
                        for (uint r = 0; r < R; ++r) {{
                            auto xr = x + (size_t)r * IN_D + elem;
                            float x0 = float(xr[0]); float x1 = float(xr[1]);
                            float x2 = float(xr[2]); float x3 = float(xr[3]);
                            float x4 = float(xr[4]); float x5 = float(xr[5]);
                            float x6 = float(xr[6]); float x7 = float(xr[7]);
                            float dot_c = (x0 * c0 + x1 * c1 + x2 * c2 + x3 * c3)
                                        + (x4 * c4 + x5 * c5 + x6 * c6 + x7 * c7);
                            float sum_x = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
                            acc[r] += s * dot_c + b * sum_x;
                        }}
                    }}
                }}
                #pragma unroll
                for (uint r = 0; r < R; ++r) {{
                    float total = simd_sum(acc[r]);
                    if (lane == 0) {{
                        scores[r][j] = row < ACTIVE_ROWS ? float(bfloat(total)) : -INFINITY;
                    }}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (thread_position_in_threadgroup.x < R) {{
                uint r = thread_position_in_threadgroup.x;
                uint n = (first < ACTIVE_ROWS) ? metal::min(ACTIVE_ROWS - first, ROWS_PER_TILE) : 0;
                float best = -INFINITY;
                bool nan_seen = false;
                int id = int(first);
                for (uint j = 0; j < n; ++j) {{
                    float score = scores[r][j];
                    if ((as_type<uint>(score) & 0x7fffffffu) > 0x7f800000u) {{
                        nan_seen = true;
                        continue;
                    }}
                    if (score > best) {{
                        best = score;
                        id = int(first + j);
                    }}
                }}
                tile_winners[tile * R + r] = nan_seen ? -1 : id;
                tile_scores[tile * R + r] = bfloat(best);
            }}
        """,
    )


def lm_head_argmax_rows(x: mx.array, head: HeadRows) -> mx.array:
    """Compute exact argmax active IDs for `[B, T, H]` (`R <= 5`) without materializing `[T, V]` logits."""
    if x.ndim != 3:
        raise ValueError("lm_head_argmax_rows requires [B, T, H] hidden states")
    b, t, h = (int(d) for d in x.shape)
    n_rows = b * t
    if n_rows < 1 or n_rows > 5:
        raise ValueError(f"lm_head_argmax_rows enforces 1 <= R <= 5; got R={n_rows}")
    if (
        mx.default_device() == mx.gpu
        and mx.metal.is_available()
        and head.spec is not None
        and head.spec.get("mode") == "affine"
        and head.spec.get("bits") == 6
        and head.spec.get("group_size") == 64
        and head.bias is None
        and head.biases is not None
        and x.dtype == head.scales.dtype == head.biases.dtype == mx.bfloat16
        and h >= 256
        and h % 256 == 0
        and int(head.weight.shape[1]) == (h * 6) // 32
    ):
        tiles = (head.size + 63) // 64
        x_flat = mx.contiguous(x).reshape(n_rows, h)
        tile_w, tile_s = _q6_g64_argmax_rows_kernel(n_rows, h)(
            inputs=[x_flat, head.weight, head.scales, head.biases],
            template=[("ACTIVE_ROWS", head.size)],
            grid=(tiles * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(tiles, n_rows), (tiles, n_rows)],
            output_dtypes=[mx.int32, mx.bfloat16],
        )
        # Reduce tiles per row: lowest-index tie-break (argmax picks first max tile), NaN -> -1.
        best_tile = mx.argmax(tile_s.astype(mx.float32), axis=0)
        row_idx = mx.arange(n_rows, dtype=mx.int32)
        chosen = tile_w[best_tile, row_idx]
        has_nan = mx.any(tile_w < 0, axis=0)
        winners = mx.where(has_nan, mx.array(-1, dtype=mx.int32), chosen)
        return winners.reshape(b, t)

    # Exact singleton oracle / fallback: score and reduce one row at a time, stack only IDs.
    flat = x.reshape(n_rows, h)
    ids = [_argmax_bf16_single_pass(flat[r], head, telemetry=False)[0] for r in range(n_rows)]
    return mx.stack(ids, axis=0).astype(mx.int32).reshape(b, t)


def lm_head_topk_row(row_1d: mx.array, head: HeadRows, k: int = 16) -> mx.array:
    """Return top-`k` active indices for one hidden vector with deterministic lowest-index tie-break."""
    eff_k = min(int(k), head.size)
    if eff_k < 1:
        raise ValueError("top-k requires at least one candidate")
    logits = head(row_1d.reshape(-1)).astype(mx.float32)
    # Replace NaNs with -inf so they sort last; deterministic tie-break via lex sort on (-val, idx)
    # using argpartition + small k-element sort, keeping lowest active index first on exact ties.
    safe = mx.where(mx.isnan(logits), mx.array(-mx.inf, dtype=mx.float32), logits)
    # To break ties deterministically toward lowest index even across argpartition,
    # pull a slightly wider candidate pool when vocab > eff_k, or argsort when small.
    if head.size <= 4096:
        # Stable argsort on negated logits preserves ascending index on equal values.
        order = mx.argsort(-safe)
        return order[:eff_k].astype(mx.int32)
    pool = min(head.size, max(eff_k * 4, 64))
    part = mx.argpartition(-safe, kth=pool - 1)[:pool]
    part_vals = safe[part]
    # Sort pool by (-val, index) using two stable argsorts: first by index, then by -val.
    by_idx = part[mx.argsort(part)]
    by_idx_vals = safe[by_idx]
    ordered = by_idx[mx.argsort(-by_idx_vals)]
    return ordered[:eff_k].astype(mx.int32)

"""Qwen4 HyperConnections and zero-centered RMS normalization."""

import mlx.core as mx
import mlx.nn as nn

from fast_shared.exact_linear_kernels import (
    multi_row_gemv_exact_bf16,
    multi_row_qmv_exact_bf16,
)
from fast_shared.kv_quant import SpecBucketedLinearGroup


class Qwen4RMSNorm(nn.Module):
    def __init__(self, dims: int, group_size: int | None = None, eps: float = 1e-6):
        super().__init__()
        if dims <= 0 or (
            group_size is not None and (group_size <= 0 or dims % group_size)
        ):
            raise ValueError("group_size must evenly divide dims")
        self.weight = mx.zeros((dims,), dtype=mx.float32)
        self.group_size = group_size
        self.eps = eps
        self._weight_source = None

    @property
    def scale(self) -> mx.array:
        if self._weight_source is not self.weight:
            # Derived arrays are not checkpoint parameters.
            object.__setattr__(self, "_scale", 1.0 + self.weight.astype(mx.float32))
            object.__setattr__(self, "_weight_source", self.weight)
        return self._scale

    def __call__(self, x: mx.array) -> mx.array:
        dtype = x.dtype
        scale = self.scale
        if self.group_size is None:
            return mx.fast.rms_norm(x, scale, self.eps).astype(dtype)
        return _grouped_rms_norm(x, scale, self.group_size, self.eps)


@mx.compile
def _grouped_rms_norm(x, scale, group_size, eps):
    y = x.astype(mx.float32).reshape(*x.shape[:-1], -1, group_size)
    y = mx.fast.rms_norm(y, None, eps) * scale.reshape(-1, group_size)
    return y.reshape(x.shape).astype(x.dtype)


@mx.compile
def _hc_read(up, normed, streams, hidden_size):
    shape = (*normed.shape[:-1], streams, hidden_size)
    return mx.mean(mx.sigmoid(up).reshape(shape) * normed.reshape(shape), axis=-2)


def _pack_projections(projections):
    """Use the shared affine packer without merging unlike precision or modes."""
    from collections import defaultdict

    groups = defaultdict(list)
    for name, linear in projections:
        quantized = isinstance(linear, nn.QuantizedLinear)
        if quantized and linear.mode != "affine":
            # The shared packer builds affine modules.
            groups[name].append((name, linear))
        else:
            params = linear.parameters()
            groups[tuple((k, v.dtype) for k, v in sorted(params.items()))].append(
                (name, linear)
            )
    return tuple(SpecBucketedLinearGroup(group) for group in groups.values())


def _pack_into(module, projections, *, release_sources, sources):
    if all(linear is not None for _, linear in projections):
        object.__setattr__(module, "_packed", _pack_projections(projections))
    if release_sources:
        for owner, name in sources:
            setattr(owner, name, None)


def _linear_rows(linear, x, rows=slice(None)):
    all_rows = rows == slice(None) or rows == slice(0, linear.weight.shape[0])
    if all_rows:
        return linear(x)
    weight = linear.weight[rows]
    if isinstance(linear, nn.QuantizedLinear):
        scales = linear.scales[rows]
        biases = linear.get("biases")
        biases = None if biases is None else biases[rows]
        spec = dict(group_size=linear.group_size, bits=linear.bits, mode=linear.mode)
        result = mx.quantized_matmul(
            x, weight, scales, biases, transpose=True, **spec
        )
    else:
        result = x @ weight.T
    bias = linear.get("bias")
    return result if bias is None else result + bias[rows]


def _exact_linear(linear, x, rows=slice(None)):
    """Project `x` with single-row MLX rounding across `R <= 5` rows without repacking."""
    orig_shape = x.shape
    in_dim = int(orig_shape[-1])
    if x.size == in_dim:
        return _linear_rows(linear, x, rows)
    x_3d = x.reshape(1, -1, in_dim) if x.ndim != 3 else x
    all_rows = rows == slice(None) or rows == slice(0, linear.weight.shape[0])
    weight = linear.weight if all_rows else linear.weight[rows]
    bias = linear.get("bias")
    if bias is not None and not all_rows:
        bias = bias[rows]
    result = None
    if isinstance(linear, nn.QuantizedLinear):
        if linear.mode == "affine":
            scales = linear.scales if all_rows else linear.scales[rows]
            biases = linear.get("biases")
            if biases is not None:
                if not all_rows:
                    biases = biases[rows]
                result = multi_row_qmv_exact_bf16(
                    x_3d,
                    weight,
                    scales,
                    biases,
                    group_size=linear.group_size,
                    bits=linear.bits,
                )
    else:
        result = multi_row_gemv_exact_bf16(x_3d, weight)
    if result is not None:
        if bias is not None:
            result = result + bias
        return result.reshape(*orig_shape[:-1], int(weight.shape[0]))
    flat = x.reshape(-1, in_dim)
    pieces = [_linear_rows(linear, flat[j : j + 1], rows) for j in range(int(flat.shape[0]))]
    return mx.concatenate(pieces, axis=0).reshape(*orig_shape[:-1], int(weight.shape[0]))


def _project(x, projections, packed, *, exact=False):
    if exact:
        if packed is None:
            return {name: _exact_linear(linear, x) for name, linear in projections}
        return {
            name: value
            for group in packed
            for name, value in group(x, project_fn=_exact_linear).items()
        }
    if packed is None:
        return {name: _linear_rows(linear, x) for name, linear in projections}
    if x.size == x.shape[-1]:
        return {name: value for group in packed for name, value in group(x).items()}
    # Keep each prefill projection's original reduction shape without retaining
    # the unpacked checkpoint arrays.
    out = {}
    for group in packed:
        for bucket, (names, stops) in zip(group.buckets, group._bucket_meta):
            bounds = (0, *stops, bucket.weight.shape[0])
            out.update(
                (name, _linear_rows(bucket, x, slice(lo, hi)))
                for name, lo, hi in zip(names, bounds, bounds[1:])
            )
    return out


@mx.compile
def hc_write(hyper_input: mx.array, branch: mx.array, weights: mx.array) -> mx.array:
    """Write a branch back into the streams using the reference operand dtypes."""
    injection = branch[..., None, :] * weights[..., None]
    return hyper_input + injection.reshape(hyper_input.shape)


class Qwen4GatedResidual(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        hc_count: int = 4,
        hc_lowrank: int = 256,
        eps: float = 1e-6,
        use_combine: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.hc_count = hc_count
        self.use_combine = use_combine
        dims = hidden_size * hc_count
        self.hc_norm = Qwen4RMSNorm(dims, group_size=hidden_size, eps=eps)
        self.input_mix_weight_down = nn.Linear(dims, hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(hc_lowrank, dims, bias=False)
        if use_combine:
            self.block_inject_weight = nn.Linear(dims, hc_count, bias=False)
        self._packed = None

    def _projections(self):
        projections = [("down", self.input_mix_weight_down)]
        if self.use_combine:
            projections.append(("inject", self.block_inject_weight))
        return projections

    def pack(self, *, release_sources=False):
        """Call after loading or replacing the checkpoint projections."""
        names = ["input_mix_weight_down"]
        if self.use_combine:
            names.append("block_inject_weight")
        _pack_into(
            self,
            self._projections(),
            release_sources=release_sources,
            sources=[(self, name) for name in names],
        )
        return self

    fuse = pack

    def mix_from_normed(self, normed: mx.array, *, exact: bool = False):
        from . import _decode_kernels as b1

        projected = _project(normed, self._projections(), self._packed, exact=exact)
        up_in = nn.silu(projected["down"] / self.hc_count)
        up = (
            _exact_linear(self.input_mix_weight_up, up_in)
            if exact
            else self.input_mix_weight_up(up_in)
        )
        if (
            self.hc_count == 4
            and self.hidden_size == 2048
            and up.dtype == mx.bfloat16
            and normed.dtype == mx.bfloat16
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        ):
            mixed = b1.hc_read_prefill(up, normed)
        else:
            mixed = _hc_read(up, normed, self.hc_count, self.hidden_size)
        if not self.use_combine:
            return mixed
        return mixed, 2 * mx.sigmoid(projected["inject"] / self.hc_count)

    def __call__(self, hyper_input: mx.array, *, exact: bool = False):
        normed = self.hc_norm(hyper_input)
        projected = _project(normed, self._projections(), self._packed, exact=exact)
        up_in = nn.silu(projected["down"] / self.hc_count)
        up = (
            _exact_linear(self.input_mix_weight_up, up_in)
            if exact
            else self.input_mix_weight_up(up_in)
        )
        mixed = _hc_read(up, normed, self.hc_count, self.hidden_size)
        if not self.use_combine:
            return mixed
        return mixed, hyper_input, 2 * mx.sigmoid(projected["inject"] / self.hc_count)

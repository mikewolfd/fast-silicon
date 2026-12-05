"""Qwen4 HyperConnections and zero-centered RMS normalization."""

import mlx.core as mx
import mlx.nn as nn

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
        y = x.astype(mx.float32)
        scale = self.scale
        if self.group_size is not None:
            y = y.reshape(*x.shape[:-1], -1, self.group_size)
            scale = scale.reshape(-1, self.group_size)
        return (
            (mx.fast.rms_norm(y, None, self.eps) * scale)
            .reshape(x.shape)
            .astype(x.dtype)
        )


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


def _project(x, projections, packed):
    if packed is None:
        return {name: linear(x) for name, linear in projections}
    return {name: value for group in packed for name, value in group(x).items()}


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

    def pack(self):
        """Call after loading or replacing the checkpoint projections."""
        if self.use_combine:
            object.__setattr__(self, "_packed", _pack_projections(self._projections()))
        return self

    fuse = pack

    def __call__(self, hyper_input: mx.array):
        normed = self.hc_norm(hyper_input)
        projected = _project(normed, self._projections(), self._packed)
        up = self.input_mix_weight_up(nn.silu(projected["down"] / self.hc_count))
        shape = (*normed.shape[:-1], self.hc_count, self.hidden_size)
        mixed = mx.mean(mx.sigmoid(up).reshape(shape) * normed.reshape(shape), axis=-2)
        if not self.use_combine:
            return mixed
        return mixed, hyper_input, 2 * mx.sigmoid(projected["inject"] / self.hc_count)

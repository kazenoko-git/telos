"""BF16 Metal head with private gradient buffers reused across vocabulary bands."""

from functools import lru_cache
import importlib.util
from pathlib import Path
import sys
import sysconfig

import mlx.core as mx

_BAND_SIZE = 2048


def extension_path():
    return (Path.home() / ".cache" / "telos" / "mlx_projection" /
            f"{mx.__version__}-{sys.implementation.cache_tag}" /
            ("_telos_projection_native" + sysconfig.get_config_var("EXT_SUFFIX")))


@lru_cache(maxsize=1)
def _extension():
    path = extension_path()
    if not path.is_file():
        raise RuntimeError(
            "Build native projection with python -m telos.training.build_projection"
        )
    spec = importlib.util.spec_from_file_location("_telos_projection_native", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.mlx_version != mx.__version__:
        raise RuntimeError("Rebuild native projection for the installed MLX version")
    return module


@lru_cache(maxsize=1)
def _source():
    return Path(__file__).with_name("kernels").joinpath("projection.metal").read_text()


_stable_loss = mx.fast.metal_kernel(
    name="telos_native_projection_stable_loss",
    input_names=["logits", "targets"],
    output_names=["loss", "selected"],
    source=r"""
        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        uint simd = simdgroup_index_in_threadgroup;
        threadgroup float partial[8], maximum;
        uint target = targets[row];
        float largest = -INFINITY;
        for (uint v = tid; v < V; v += 256)
            if (v != target) largest = max(largest, float(logits[row * V + v]));
        largest = simd_max(largest);
        if (lane == 0) partial[simd] = largest;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        largest = simd_max(tid < 8 ? partial[tid] : -INFINITY);
        if (tid == 0) maximum = isfinite(largest) ? largest : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum = 0.0f;
        for (uint v = tid; v < V; v += 256)
            if (v != target) sum += exp(float(logits[row * V + v]) - maximum);
        sum = simd_sum(sum);
        if (lane == 0) partial[simd] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum = simd_sum(tid < 8 ? partial[tid] : 0.0f);
        if (tid == 0) {
            float score = float(logits[row * V + target]);
            selected[row] = score;
            float delta = log(sum) + (maximum - score);
            float small = exp(-abs(delta));
            float residual = small < 1e-3f ? small * (1.0f - 0.5f * small) : log(1.0f + small);
            loss[row] = max(delta, 0.0f) + residual;
        }
    """,
)


@mx.custom_function
def _loss(hidden, weight, targets):
    logits = hidden @ weight.T
    losses, selected = _stable_loss(
        inputs=[logits, targets], template=[("V", weight.shape[0])],
        grid=(targets.size * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[targets.shape] * 2, output_dtypes=[mx.float32] * 2,
    )
    return losses, mx.stop_gradient(selected), mx.stop_gradient(logits)


@_loss.vjp
def _backward(primals, cotangents, outputs):
    hidden, weight, targets = primals
    losses, selected, logits = outputs
    inputs = [hidden, weight, targets, selected, losses, cotangents[0], logits]
    inputs = [mx.contiguous(value) for value in inputs]
    dh, dw = _extension().backward(inputs, _source(), _BAND_SIZE)
    return dh.astype(hidden.dtype), dw, mx.zeros_like(targets)


def native_projection_cross_entropy(hidden, weight, targets):
    """First-order BF16 tied-head CE on M5 with a bounded gradient scratch buffer.

    Retains forward logits and avoids a full logits-gradient allocation.
    Targets must be valid vocabulary indices. Gradient reduction order differs
    from the standard head, so use tolerance-based numerical comparisons.
    """
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise ValueError("Native projection requires an MLX Metal GPU")
    if not mx.device_info(mx.gpu).get("architecture", "").startswith("applegpu_g17"):
        raise ValueError("Native projection currently requires M5")
    if hidden.ndim < 2 or weight.ndim != 2 or hidden.shape[-1] != weight.shape[-1]:
        raise ValueError("hidden and weight projection dimensions must match")
    if targets.shape != hidden.shape[:-1]:
        raise ValueError("targets must match hidden token dimensions")
    if hidden.dtype != mx.bfloat16 or weight.dtype != mx.bfloat16:
        raise ValueError("Native projection currently requires BF16 hidden and weights")
    if not mx.issubdtype(targets.dtype, mx.integer):
        raise ValueError("targets must contain integer class indices")
    if not hidden.size or not weight.size:
        raise ValueError("Native projection requires nonempty inputs")
    _extension()
    losses, _, _ = _loss(
        mx.contiguous(hidden.reshape(-1, weight.shape[-1])),
        mx.contiguous(weight), mx.contiguous(targets.reshape(-1).astype(mx.int32)),
    )
    return losses.reshape(targets.shape)

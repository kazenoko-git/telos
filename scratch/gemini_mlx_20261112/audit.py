"""Bounded independent audit of Gemini's QKV/RoPE fusion proposal."""
import argparse
import io
import json
import os
from pathlib import Path
import statistics
import sys
import time

# Use the validated release export, isolating this audit from unrelated edits
# currently being made to the shared checkout.
sys.path.insert(0, "/private/tmp/telos-v1.3.2-release/source")
if os.environ.get("TELOS_AUDIT_MLX_PATH"):
    sys.path.insert(0, os.environ["TELOS_AUDIT_MLX_PATH"])
os.environ["MLX_MAX_OPS_PER_BUFFER"] = "16"
os.environ["MLX_MAX_MB_PER_BUFFER"] = "16"

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from qkv_candidate import get_rope_cos_sin, reference_qkv_rope_bhtd, fused_qkv_rope_bhtd


def evaluate(function, *args):
    value = function(*args)
    mx.eval(value)
    return value


def differences(actual, expected):
    a, b = actual.astype(mx.float32), expected.astype(mx.float32)
    return {"max_abs": float(mx.max(mx.abs(a-b)).item()),
            "relative_l2": float((mx.sqrt(mx.sum((a-b)**2)) /
                                  mx.maximum(mx.sqrt(mx.sum(b*b)), 1e-12)).item())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(exist_ok=False, parents=True)
    mx.set_memory_limit(768 * 1024**2)
    mx.set_cache_limit(64 * 1024**2)
    result = {"mlx_version": mx.__version__, "device": mx.device_info(), "parity": []}
    print(mx.export_to_dot.__doc__, flush=True)
    q = mx.random.normal((8, 8, 256, 64)).astype(mx.bfloat16)
    k, v = mx.ones_like(q), mx.ones_like(q)
    mx.eval(q, k, v)
    grad = mx.grad(lambda q, k, v: mx.sum(mx.fast.scaled_dot_product_attention(
        q, k, v, scale=0.125, mask="causal", force_fused=True)), argnums=(0, 1, 2))(q, k, v)
    stream = io.StringIO()
    mx.export_to_dot(stream, grad)
    graph = stream.getvalue()
    (output / "sdpa_vjp.dot").write_text(graph)
    result["attention_graph"] = {name: graph.count(name) for name in
                                  ["ScaledDotProductAttentionVJP", "ScaledDotProductAttention", "Softmax", "Matmul"]}
    mx.eval(grad)
    print("attention_graph", result["attention_graph"], flush=True)
    del q, k, v, grad
    mx.clear_cache()
    for dtype in [mx.float32, mx.bfloat16]:
        for sequence in [17, 256]:
            mx.random.seed(42)
            x = mx.random.normal((2, sequence, 512)).astype(dtype)
            weight = (mx.random.normal((1536, 512)) * 0.02).astype(dtype)
            table = get_rope_cos_sin(sequence)
            dy = [mx.random.normal((2, 8, sequence, 64)).astype(dtype) for _ in range(3)]
            mx.eval(x, weight, table, dy)
            def loss(x, w, fused):
                packed = x @ w.T
                parts = fused_qkv_rope_bhtd(packed, table) if fused else reference_qkv_rope_bhtd(packed)
                return sum(mx.sum(a.astype(mx.float32) * b.astype(mx.float32)) for a, b in zip(parts, dy))
            ref = evaluate(mx.value_and_grad(lambda x, w: loss(x, w, False), argnums=(0, 1)), x, weight)
            new = evaluate(mx.value_and_grad(lambda x, w: loss(x, w, True), argnums=(0, 1)), x, weight)
            ref_parts = evaluate(reference_qkv_rope_bhtd, x @ weight.T)
            new_parts = evaluate(fused_qkv_rope_bhtd, x @ weight.T, table)
            record = {"dtype": str(dtype), "sequence": sequence,
                      "output": [differences(a, b) for a, b in zip(new_parts, ref_parts)],
                      "dx": differences(new[1][0], ref[1][0]), "dw": differences(new[1][1], ref[1][1]),
                      "loss_abs_difference": abs(float((new[0] - ref[0]).item()))}
            result["parity"].append(record)
            print(json.dumps(record), flush=True)
            # Relative L2 avoids treating near-zero reference components as a
            # permissive absolute tolerance over an entire weight matrix.
            tolerance = 2e-5 if dtype == mx.float32 else 0.005
            assert record["output"][2]["max_abs"] == 0
            assert all(r["relative_l2"] < tolerance for r in record["output"])
            assert record["dx"]["relative_l2"] < tolerance
            assert record["dw"]["relative_l2"] < tolerance
    mx.clear_cache()

    from telos.models.mlx_components import MLXBlock
    width, sequence = 512, 256
    mx.random.seed(53)
    block = MLXBlock(width, 8, 8, is_causal=True)
    block.update(__import__('mlx.utils', fromlist=['tree_map']).tree_map(lambda p: p.astype(mx.bfloat16), block.parameters()))
    block.force_fused_attention = True
    block.mlp.use_experimental_packed_kernel = True
    x = mx.random.normal((8, sequence, width)).astype(mx.bfloat16)
    upstream = (mx.random.normal(x.shape) / x.size).astype(mx.float32)
    table = get_rope_cos_sin(sequence)
    mx.eval(block.parameters(), x, upstream, table)

    def forward(model, x, fused):
        h = model.norm1(x)
        qkv = model.qkv_proj(h)
        q, k, v = fused_qkv_rope_bhtd(qkv, table) if fused else reference_qkv_rope_bhtd(qkv)
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask="causal", force_fused=True)
        x = x + model.out(a.transpose(0, 2, 1, 3).reshape(x.shape))
        return x + model.mlp(model.norm2(x))

    def build(fused):
        def objective(parameters, inputs):
            block.update(parameters)
            return mx.sum(forward(block, inputs, fused).astype(mx.float32) * upstream)
        return mx.compile(mx.value_and_grad(objective, argnums=(0, 1)))

    functions = {"reference": build(False), "candidate": build(True)}
    params = block.trainable_parameters()
    values = {}
    for name, function in functions.items():
        values[name] = evaluate(function, params, x)
    reference_flat = dict(tree_flatten(values["reference"][1][0]))
    candidate_flat = dict(tree_flatten(values["candidate"][1][0]))
    result["block_parity"] = {"dx": differences(values["candidate"][1][1], values["reference"][1][1]),
                              "parameters": {k: differences(candidate_flat[k], a) for k, a in reference_flat.items()}}
    assert result["block_parity"]["dx"]["relative_l2"] < 0.01
    assert all(v["relative_l2"] < 0.01 for v in result["block_parity"]["parameters"].values())
    for f in functions.values():
        for _ in range(5):
            evaluate(f, params, x)
    timings = {name: [] for name in functions}
    peaks = {name: [] for name in functions}
    for pair in range(16):
        for name in (["reference", "candidate"] if pair % 2 == 0 else ["candidate", "reference"]):
            mx.clear_cache()
            mx.reset_peak_memory()
            begin = time.perf_counter()
            for _ in range(5):
                value = functions[name](params, x)
                mx.eval(value)
            mx.synchronize()
            timings[name].append((time.perf_counter() - begin) / 5)
            peaks[name].append(mx.get_peak_memory())
    result["block_timings_seconds"] = timings
    result["block_peak_bytes"] = peaks
    result["block_medians_ms"] = {k: statistics.median(v)*1000 for k, v in timings.items()}
    result["block_median_peaks_mib"] = {k: statistics.median(v)/1024**2 for k, v in peaks.items()}
    (output / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k in ["block_medians_ms", "block_median_peaks_mib"]}), flush=True)


if __name__ == "__main__":
    main()

"""Screen Apple Neural Engine rollout offload with a changing GRPO policy."""

import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile
import time

import numpy as np
import torch
from torch import nn

from telos.posttrain import grpo


WIDTH, HEADS, VOCAB, RANK = 128, 4, 1024, 16
CONTEXT, GROUP, COMPLETION = 32, 4, 12
PROMPTS = ([3, 42, 61, 11, 17], [3, 83, 5, 113, 19, 23, 83])


class CorePolicy(nn.Module):
    def __init__(self, weights):
        super().__init__()
        for name, value in weights.items():
            self.register_buffer(name, torch.from_numpy(value))

    def forward(self, ids, select, adapter):
        x = self.emb[ids]
        qkv = (x @ self.qkv).reshape(len(PROMPTS) * GROUP, CONTEXT, 3, HEADS, WIDTH // HEADS)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        attn = torch.softmax(q @ k.transpose(-2, -1) / (WIDTH // HEADS) ** .5 + self.mask, dim=-1)
        h = x + (attn @ v).transpose(1, 2).reshape(len(PROMPTS) * GROUP, CONTEXT, WIDTH) @ self.out
        h = h + torch.relu(h @ self.up) @ self.down
        h = (select @ h).squeeze(1)
        return h @ self.head + (h @ self.adapter_a) @ adapter


class Tokenizer:
    @staticmethod
    def decode(tokens, *, skip_special_tokens):
        return " ".join(map(str, tokens))


def attended_mlx(mx, w, ids):
    x = w["emb"][ids]
    batch, length = ids.shape
    qkv = (x @ w["qkv"]).reshape(batch, length, 3, HEADS, WIDTH // HEADS)
    q, k, v = mx.split(qkv.transpose(2, 0, 3, 1, 4), 3, axis=0)
    q, k, v = q[0], k[0], v[0]
    attn = mx.softmax(q @ k.swapaxes(-2, -1) / (WIDTH // HEADS) ** .5 + w["mask"][:length, :length], axis=-1)
    return x + (attn @ v).transpose(0, 2, 1, 3).reshape(batch, length, WIDTH) @ w["out"]


def hidden_mlx(mx, w, ids):
    attended = attended_mlx(mx, w, ids)
    return attended + mx.maximum(attended @ w["up"], 0) @ w["down"]


def project(w, hidden, adapter):
    return hidden @ w["head"] + (hidden @ w["adapter_a"]) @ adapter


def projection_canary(ct, folder, weights):
    """Verify actual ANE eligibility independently of the full policy graph."""
    from coremltools.models.compute_device import MLComputeDevice

    devices = [type(device).__name__ for device in MLComputeDevice.get_all_compute_devices()]
    projection = nn.Sequential(
        nn.Conv2d(WIDTH, WIDTH, 3, padding=1, bias=False), nn.ReLU(),
        nn.Conv2d(WIDTH, VOCAB, 1, bias=False),
    ).eval()
    with torch.no_grad():
        projection[-1].weight.copy_(torch.from_numpy(weights["head"].T[:, :, None, None]))
    shape = (1, WIDTH, 32, 32)
    source = torch.jit.trace(projection, torch.zeros(shape))
    model = ct.convert(
        source, inputs=[ct.TensorType(name="hidden", shape=shape, dtype=np.float16)],
        outputs=[ct.TensorType(name="scores", dtype=np.float16)],
        minimum_deployment_target=ct.target.macOS15, compute_units=ct.ComputeUnit.CPU_AND_NE,
        compute_precision=ct.precision.FLOAT16,
    )
    path = Path(folder) / "projection.mlpackage"
    model.save(str(path))
    compiled = ct.models.utils.compile_model(str(path), destination_path=str(Path(folder) / "projection.mlmodelc"))
    operations, can_offload = compute_plan(ct, compiled)
    feature = {"hidden": np.ones(shape, dtype=np.float16)}
    elapsed = {}
    outputs = {}
    for label, units in (("cpu_and_ane", ct.ComputeUnit.CPU_AND_NE), ("cpu_only", ct.ComputeUnit.CPU_ONLY)):
        engine = ct.models.CompiledMLModel(str(compiled), compute_units=units)
        outputs[label] = engine.predict(feature)["scores"]
        latency = []
        for _ in range(12):
            started = time.perf_counter()
            engine.predict(feature)
            latency.append(time.perf_counter() - started)
        elapsed[label] = statistics.median(latency)
    return {"available_devices": devices, "preferred_ops": operations, "ane_planned": can_offload,
            "median_seconds": elapsed, "max_output_error": float(np.max(np.abs(outputs["cpu_and_ane"] - outputs["cpu_only"])))}


def compute_plan(ct, path):
    from coremltools.models.compute_device import MLNeuralEngineComputeDevice
    from coremltools.models.compute_plan import MLComputePlan

    plan = MLComputePlan.load_from_path(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    preferred = Counter()
    blocks = plan.model_structure.program.functions.values()
    for function in blocks:
        for operation in function.block.operations:
            device = plan.get_compute_device_usage_for_mlprogram_operation(operation)
            if device is not None:
                engine = type(device.preferred_compute_device).__name__
                preferred[f"{engine} / {operation.operator_name}"] += 1
    return dict(preferred), any(key.startswith(MLNeuralEngineComputeDevice.__name__) for key in preferred)


def feed_forward_lane(ct, mx, folder, tensors, weights):
    """Try a fixed MLX-to-Core ML partition with the current adapter on Metal."""
    stage = nn.Sequential(
        nn.Conv2d(WIDTH, 2 * WIDTH, 1, bias=False), nn.ReLU(),
        nn.Conv2d(2 * WIDTH, WIDTH, 1, bias=False),
    ).eval()
    with torch.no_grad():
        stage[0].weight.copy_(torch.from_numpy(tensors["up"].T[:, :, None, None]))
        stage[2].weight.copy_(torch.from_numpy(tensors["down"].T[:, :, None, None]))
    shape = (1, WIDTH, len(PROMPTS) * GROUP, CONTEXT)
    source = torch.jit.trace(stage, torch.zeros(shape))
    model = ct.convert(
        source, inputs=[ct.TensorType(name="hidden", shape=shape, dtype=np.float16)],
        outputs=[ct.TensorType(name="delta", dtype=np.float16)],
        minimum_deployment_target=ct.target.macOS15, compute_units=ct.ComputeUnit.CPU_AND_NE,
        compute_precision=ct.precision.FLOAT16,
    )
    path = Path(folder) / "feed-forward.mlpackage"
    model.save(str(path))
    compiled = ct.models.utils.compile_model(str(path), destination_path=str(Path(folder) / "feed-forward.mlmodelc"))
    operations, uses_ane = compute_plan(ct, compiled)

    def predict(ids, selection, adapter):
        hidden = attended_mlx(mx, weights, mx.array(ids))
        shaped = np.array(hidden.transpose(2, 0, 1)[None].astype(mx.float16))
        delta = model.predict({"hidden": shaped})["delta"]
        hidden = hidden + mx.array(delta[0].transpose(1, 2, 0), dtype=mx.float32)
        selected = (mx.array(selection) @ hidden)[:, 0]
        return np.array(project(weights, selected, adapter))

    return predict, {"preferred_ops": operations, "ane_planned": uses_ane}


def rollout_update(mx, predict, weights, adapter, seed):
    rng = np.random.default_rng(seed)
    row_indices = np.arange(len(PROMPTS) * GROUP)
    recent_logits = None

    def sample(ids, positions):
        nonlocal recent_logits
        if len(ids) != len(row_indices):
            raise RuntimeError("The fixed batch requires all rollout rows to stay active")
        padded = np.pad(ids, ((0, 0), (0, CONTEXT - ids.shape[1])))
        selection = np.zeros((len(ids), 1, CONTEXT), dtype=np.float32)
        selection[row_indices, 0, positions] = 1
        logits = predict(padded, selection, adapter).astype(np.float64)
        if recent_logits is None:
            recent_logits = logits
        mass = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = mass / mass.sum(axis=1, keepdims=True)
        tokens = np.minimum((probs.cumsum(axis=1) < rng.random((len(ids), 1))).sum(axis=1), VOCAB - 1)
        return tokens.tolist(), np.log(probs[row_indices, tokens]).tolist()

    started = time.perf_counter()
    rows, action_logps, advantages, reward, _ = grpo.collect_rollouts(
        [(None, list(ids)) for ids in PROMPTS], Tokenizer(), None, 0, GROUP, COMPLETION,
        sample, lambda _, completion: sum(map(int, completion.split())) % 31,
    )
    rollout_seconds = time.perf_counter() - started
    ids = np.zeros((len(rows), CONTEXT), dtype=np.int32)
    labels = np.full((len(rows), CONTEXT), -100, dtype=np.int32)
    for index, row in enumerate(rows):
        tokens, target, _ = row["_encoded"]
        ids[index, :len(tokens)] = tokens
        labels[index, :len(target)] = target
    old = mx.array(grpo.collate_old_logps(rows, action_logps, CONTEXT))
    ids, labels, advantages = map(mx.array, (ids, labels, advantages))

    def loss(policy_adapter):
        logits = project(weights, hidden_mlx(mx, weights, ids), policy_adapter)[:, :-1]
        targets = labels[:, 1:]
        policy = mx.take_along_axis(logits, mx.maximum(targets, 0)[..., None], axis=-1)[..., 0]
        policy = policy - mx.logsumexp(logits, axis=-1)
        return grpo.mlx_loss(policy, old, old, labels, advantages, 0.0, 0.2)

    value, grad = mx.value_and_grad(loss)(adapter)
    updated = adapter - 0.05 * grad
    mx.eval(value, updated)
    return updated, {
        "sequences": [row["_encoded"][0] for row in rows], "action_logps": action_logps,
        "reward": reward, "loss": value.item(), "rollout_seconds": rollout_seconds,
        "total_seconds": time.perf_counter() - started,
    }, recent_logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pairs", type=int, default=5)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("pairs must be positive")

    import coremltools as ct
    import mlx.core as mx

    rng = np.random.default_rng(273)
    shapes = {"emb": (VOCAB, WIDTH), "qkv": (WIDTH, 3 * WIDTH), "out": (WIDTH, WIDTH),
              "up": (WIDTH, 2 * WIDTH), "down": (2 * WIDTH, WIDTH), "head": (WIDTH, VOCAB),
              "adapter_a": (WIDTH, RANK)}
    tensors = {name: rng.normal(0, .6 / shape[0] ** .5, shape).astype(np.float32) for name, shape in shapes.items()}
    tensors["mask"] = np.triu(np.full((CONTEXT, CONTEXT), -1e4, dtype=np.float32), k=1)
    weights = {name: mx.array(value) for name, value in tensors.items()}
    inputs = (np.zeros((len(PROMPTS) * GROUP, CONTEXT), np.int32),
              np.zeros((len(PROMPTS) * GROUP, 1, CONTEXT), np.float32),
              np.zeros((RANK, VOCAB), np.float32))
    torch.set_num_threads(1)
    source = torch.jit.trace(CorePolicy(tensors).eval(), tuple(torch.from_numpy(item) for item in inputs))
    setup = time.perf_counter()
    converted = ct.convert(
        source, inputs=[ct.TensorType(name=name, shape=array.shape, dtype=array.dtype)
                        for name, array in zip(("ids", "select", "adapter"), inputs, strict=True)],
        outputs=[ct.TensorType(name="logits", dtype=np.float32)],
        minimum_deployment_target=ct.target.macOS15, compute_units=ct.ComputeUnit.CPU_AND_NE,
        compute_precision=ct.precision.FLOAT16,
    )
    conversion = time.perf_counter() - setup
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "policy.mlpackage"
        converted.save(str(path))
        compiled = ct.models.utils.compile_model(str(path), destination_path=str(Path(folder) / "policy.mlmodelc"))
        devices, ane_planned = compute_plan(ct, compiled)

        def core(ids, select, adapter):
            return converted.predict({"ids": ids, "select": select, "adapter": np.array(adapter)})["logits"]

        def metal(ids, select, adapter):
            selected = (mx.array(select) @ hidden_mlx(mx, weights, mx.array(ids)))[:, 0]
            return np.array(project(weights, selected, adapter))

        report = {"machine": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
                  "macos": platform.mac_ver()[0],
                  "power_source": subprocess.check_output(["pmset", "-g", "batt"], text=True).splitlines()[0],
                  "versions": {pkg: version(pkg) for pkg in ("coremltools", "mlx", "torch")},
                  "configuration": {"width": WIDTH, "vocabulary": VOCAB, "rank": RANK, "context": CONTEXT,
                                    "batch": len(PROMPTS), "group": GROUP, "completion": COMPLETION},
                  "coreml_conversion_seconds": conversion, "preferred_ops": devices, "ane_planned": ane_planned,
                  "pairs": []}
        cpu_model = ct.models.CompiledMLModel(str(compiled), compute_units=ct.ComputeUnit.CPU_ONLY)

        def cpu(ids, select, adapter):
            return cpu_model.predict({"ids": ids, "select": select, "adapter": np.array(adapter)})["logits"]

        hybrid, report["feed_forward_partition"] = feed_forward_lane(ct, mx, folder, tensors, weights)
        predict = {"metal": metal, "cpu_and_ane": core, "cpu_only": cpu, "hybrid": hybrid}
        adapters = {key: mx.zeros((RANK, VOCAB)) for key in predict}
        for fn in predict.values():
            rollout_update(mx, fn, weights, mx.zeros((RANK, VOCAB)), 44)
        last = {key: None for key in predict}
        for index in range(args.pairs):
            pair = {}
            first_logits = {}
            order = tuple(predict) if index % 2 == 0 else tuple(reversed(predict))
            for key in order:
                adapters[key], pair[key], first_logits[key] = rollout_update(mx, predict[key], weights, adapters[key], 723 + index)
                pair[key]["changed_since_previous_policy"] = (
                    None if last[key] is None else float(np.max(np.abs(first_logits[key] - last[key])))
                )
                last[key] = first_logits[key]
            pair["max_first_step_logit_error"] = float(np.max(np.abs(first_logits["metal"] - first_logits["cpu_and_ane"])))
            pair["max_sampled_logp_error"] = float(np.max(np.abs(
                np.asarray(pair["metal"]["action_logps"]) - np.asarray(pair["cpu_and_ane"]["action_logps"])
            )))
            pair["token_match"] = pair["metal"]["sequences"] == pair["cpu_and_ane"]["sequences"]
            pair["hybrid_token_match"] = pair["metal"]["sequences"] == pair["hybrid"]["sequences"]
            pair["hybrid_max_sampled_logp_error"] = float(np.max(np.abs(
                np.asarray(pair["metal"]["action_logps"]) - np.asarray(pair["hybrid"]["action_logps"])
            )))
            report["pairs"].append(pair)
            print(index + 1, pair["token_match"], pair["metal"]["total_seconds"], pair["cpu_and_ane"]["total_seconds"], flush=True)
        report["median_seconds"] = {
            key: {field: statistics.median(pair[key][field] for pair in report["pairs"])
                  for field in ("rollout_seconds", "total_seconds")}
            for key in predict
        }
        report["projection_canary"] = projection_canary(ct, folder, tensors)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

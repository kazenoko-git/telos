"""Compare native Télos and MLX-LM LoRA updates on the same Qwen3 and Dolly tokens."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random
import subprocess
import tempfile

from benchmark_held_out_moe import EnergyMeter, alternate, summarize


def paired_benchmark(checkpoint, dataset, meter, pairs, steps):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_lm.utils import load_model
    from mlx_lm.tuner.lora import LoRALinear
    from mlx_lm.tuner.trainer import default_loss
    from telos.data.tokenizer import load_tokenizer
    from telos.models.checkpoint import load_checkpoint
    from telos.posttrain.mlx_adapters import apply_lora
    from telos.posttrain.mlx_batches import collate_mlx, response_projection_rows
    from telos.posttrain.trainer import _encode, _mlx_loss, _mlx_response_only_loss, _special_token_ids

    base = checkpoint / "model.safetensors"
    native, _, _, config = load_checkpoint(base, device="mlx")
    competitor, _ = load_model(checkpoint, trust_remote_code=False)
    tokenizer = load_tokenizer(checkpoint / "tokenizer.json")
    special = _special_token_ids(tokenizer, base, config)
    rows = [json.loads(line) for line in dataset.read_text().splitlines() if line]
    train_and_test = random.Random(2718).sample(rows, 16)

    def encode(row):
        prompt = row["instruction"] + ("\n" + row["context"] if row["context"] else "")
        data = _encode(tokenizer, prompt, row["response"], 96, None, special_ids=special)
        rows = [{"_encoded": data}]
        ids, labels = collate_mlx(rows, 96, fixed=True)
        first = next(i for i, value in enumerate(data[1]) if value != -100)
        return ids, labels, mx.array([[first, len(data[0]) - 1]]), *response_projection_rows(rows, ids.shape[1])

    batches = [encode(row) for row in train_and_test]
    train, holdout = batches[:12], batches[12:]
    targets = {"query": "q_proj", "value": "v_proj"}
    mx.random.seed(847)
    apply_lora(native, rank=4, alpha=8, dropout=0, targets=tuple(targets))
    competitor.freeze()
    for native_layer, baseline_layer in zip(native.layers, competitor.model.layers, strict=True):
        for alias, key in targets.items():
            source = getattr(native_layer, alias)
            target = LoRALinear.from_base(getattr(baseline_layer.self_attn, key), r=4, scale=2.0, dropout=0)
            target.lora_a, target.lora_b = source.lora_a.T, source.lora_b.T
            setattr(baseline_layer.self_attn, key, target)

    native.train()
    competitor.train()
    def telos_loss(model, ids, labels, offsets, positions, targets):
        return _mlx_loss(model, ids, labels)

    def mlx_lm_loss(model, ids, labels, offsets, positions, targets):
        return default_loss(model, ids, offsets)[0]

    def sparse_loss(model, ids, labels, offsets, positions, targets):
        return _mlx_response_only_loss(model, ids, positions, targets)

    modes = {
        "telos": (native, telos_loss),
        "telos_response_only": (native, sparse_loss),
        "mlx_lm": (competitor, mlx_lm_loss),
    }
    initial = {name: tree_flatten(model.trainable_parameters()) for name, (model, _) in modes.items()}
    for name, params in initial.items():
        if len(params) != len(initial["telos"]):
            raise ValueError(f"Parameter coverage differs for {name}")
    expected = sum((labels[:, 1:] != -100).sum().item() for _, labels, *_ in train)
    responses = [int((labels[:, 1:] != -100).sum().item()) for _, labels, *_ in train]
    rows_out = []
    for index, names in enumerate(alternate(tuple(modes), pairs)):
        for name in names:
            model, loss_fn = modes[name]
            model.update(tree_unflatten(initial[name]))
            optimizer = optim.AdamW(learning_rate=2e-4)
            optimizer.init(model.trainable_parameters())
            loss_grad = nn.value_and_grad(model, loss_fn)

            def update(*batch):
                loss, grad = loss_grad(model, *batch)
                optimizer.update(model, grad)
                return loss

            state = [model.state, optimizer.state]
            compiled = mx.compile(update, inputs=state, outputs=state)

            def step(batch):
                loss = compiled(*batch)
                mx.eval(loss, *state)
                return loss.item()

            def score_holdout():
                return sum(float(loss_fn(model, *batch).item()) for batch in holdout) / len(holdout)

            before = score_holdout()
            first_loss, cold = meter.measure(lambda: step(train[0]))

            def run():
                return [step(train[i % len(train)]) for i in range(1, steps + 1)]

            losses, warm = meter.measure(run)
            tokens = (steps // len(train)) * expected + sum(responses[i % len(train)] for i in range(1, steps % len(train) + 1))
            rows_out.append({"pair": index, "runtime": name, "first_loss": first_loss,
                             "cold_step_s": cold["seconds"], "final_train_loss": losses[-1],
                             "holdout_before": before, "holdout_after": score_holdout(),
                             **warm, "response_tokens": tokens, "response_tokens_per_s": tokens / warm["seconds"],
                             "process_j_per_1000_tokens": warm["process_j"] * 1000 / tokens})
    return rows_out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.pairs, args.steps) < 1:
        parser.error("pairs and steps must be positive")
    with tempfile.TemporaryDirectory() as temp:
        rows = paired_benchmark(args.checkpoint, args.dataset, EnergyMeter(Path(temp)), args.pairs, args.steps)
    report = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "model_revision": args.checkpoint.name, "dataset_revision": args.dataset.parent.name,
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "mlx": version("mlx"), "mlx_lm": version("mlx-lm"), "pairs": args.pairs, "steps": args.steps,
        "energy_scope": "macOS process energy and IOReport host GPU readings, reported separately",
        "median": summarize(rows), "trials": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

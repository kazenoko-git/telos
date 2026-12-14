"""Training throughput only. Each trial reuses one code sequence to hold token IDs fixed."""

import argparse
import hashlib
import os
import tempfile
import time
from pathlib import Path

import numpy as np


def main(out):

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["UNSLOTH_DISABLE_STATISTICS"] = "1"

    parser = argparse.ArgumentParser(
        description="Matched MLX LoRA update microbenchmark on a locally cached Qwen3-0.6B"
    )
    parser.add_argument("mode", choices=("T", "U"), help="T for Télos, U for Unsloth")
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    mode = args.mode
    checkpoint = str(args.checkpoint.resolve(strict=True))
    N = 50
    B = 2
    L = 256
    targets = ["q_proj", "v_proj"]
    if mode == "U":
        import mlx.core as mx
        import unsloth  # noqa: F401 - install Apple training patches before importing MLX
        from unsloth_zoo.mlx.loader import FastMLXModel
        from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig

        model, tok = FastMLXModel.from_pretrained(
            checkpoint, max_seq_length=L, load_in_4bit=False, dtype="bfloat16"
        )
        model = FastMLXModel.get_peft_model(
            model,
            r=8,
            lora_alpha=16,
            target_modules=targets,
            lora_dropout=0,
            use_gradient_checkpointing=False,
        )
    else:
        import mlx.core as mx
        import mlx.optimizers as optim
        from mlx import nn
        from transformers import AutoTokenizer

        from telos.posttrain.mlx_adapters import apply_lora
        from telos.posttrain.trainer import _load_mlx_compatible, _mlx_loss

        tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        model, _, _ = _load_mlx_compatible(Path(checkpoint), max_length=L)
        model.set_dtype(mx.bfloat16)
        apply_lora(model, rank=8, alpha=16, targets=["query", "value"])
    from mlx.utils import tree_flatten, tree_unflatten

    updates = []
    for name, v in tree_flatten(model.trainable_parameters()):
        key = (
            name[name.index("layers.") :]
            .replace(".query.", ".self_attn.q_proj.")
            .replace(".value.", ".self_attn.v_proj.")
        )
        rng = np.random.default_rng(
            int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
        )
        if key.endswith("lora_a"):
            a = rng.uniform(-1 / 32, 1 / 32, (1024, 8)).astype("float32")
            updates.append((name, mx.array(a if mode == "U" else a.T)))
        else:
            updates.append((name, mx.zeros_like(v)))
    model.update(tree_unflatten(updates))
    mx.eval(model.parameters())
    params = tree_flatten(model.trainable_parameters())
    print(
        "TRAINABLE",
        sum(x.size for _, x in params),
        params[0][0],
        params[0][1].shape,
        params[0][1].dtype,
        flush=True,
    )
    ids = tok.encode(
        (Path(__file__).resolve().parents[1] / "telos/desktop_tools.py").read_text()
    )[:L]
    print("INPUT", hashlib.sha256(str(ids).encode()).hexdigest(), flush=True)
    assert len(ids) == L
    times = []

    def note(*args, **kwargs):
        mx.synchronize()
        now = time.monotonic()
        if args[0] == 10:
            times.append(now)
        if args[0] == N:
            print(
                "WARM_TARGETS_PER_SECOND",
                (N - 10) * B * (L - 1) / (now - times[0]),
                flush=True,
            )
        print("STEP", time.monotonic(), args, kwargs, flush=True)

    if mode == "U":
        from datasets import Dataset

        ds = Dataset.from_list(
            [{"input_ids": ids, "labels": ids} for _ in range(N * B)]
        )
        args = MLXTrainingConfig(
            output_dir=out,
            per_device_train_batch_size=B,
            gradient_accumulation_steps=1,
            max_steps=N,
            learning_rate=1e-4,
            warmup_steps=0,
            lr_scheduler_type="constant",
            weight_decay=0.01,
            logging_steps=1,
            max_seq_length=L,
            max_grad_leaf_norm=0,
            gradient_checkpointing=False,
        )
        trainer = MLXTrainer(model=model, tokenizer=tok, train_dataset=ds, args=args)
        trainer.add_step_callback(note)
        trainer.train()
    else:
        model.train()
        optimizer = optim.AdamW(
            learning_rate=1e-4, weight_decay=0.01, bias_correction=True
        )
        optimizer.init(model.trainable_parameters())
        state = [model.state, optimizer.state, mx.random.state]
        value_grad = nn.value_and_grad(model, _mlx_loss)

        def step(ids, labels):
            loss, g = value_grad(model, ids, labels)
            optimizer.update(model, g)
            return loss

        step = mx.compile(step, inputs=state, outputs=state)
        from telos.posttrain.mlx_batches import collate_mlx

        rows = [{"_encoded": (ids, ids, 0)}] * B
        for i in range(N):
            loss = step(*collate_mlx(rows, L))
            mx.eval(state, loss)
            note(i + 1, loss.item(), mx.get_peak_memory() / 1e9)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as out:
        main(out)

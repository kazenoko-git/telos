#!/usr/bin/env python3
"""Native Apple Silicon MLX 200M-token pilot trainer for Telos Alpha 1 (BitMoE-GDN-SWA-MTP).

Automatically pulls `shards/shard_0000.bin` (1B uint16 tokens) from
`Kazenowoko/telos-alpha1-shards` if not already cached locally, trains the full
150M-A50M BitLinear W1.58A8 + Hybrid GDN/SWA + Sparse MoE + 3x MTP model with
`mx.compile` + Metal token-chunked CE, saves checkpoints, and evaluates real
trained MTP K=3 greedy acceptance rates on held-out tokens at completion.

Usage:
  .venv/bin/python -u scripts/train_alpha1_pilot_mlx.py
  .venv/bin/python -u scripts/train_alpha1_pilot_mlx.py --max-steps 50   # quick speed check
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx.utils
import numpy as np
import yaml

from telos.models.bitmoe_mlx_train import BitMoETrainModelMLX


def _cosine_lr(step: int, warmup: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    if step <= warmup:
        return max_lr * max(1, step) / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _ensure_shard(shard_path: Path, hf_dataset_repo: str) -> Path:
    if shard_path.exists():
        return shard_path
    from huggingface_hub import hf_hub_download

    shard_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"  [Data] Downloading shards/shard_0000.bin from {hf_dataset_repo} -> {shard_path.parent}...", flush=True)
    dl = Path(hf_hub_download(
        repo_id=hf_dataset_repo,
        filename="shards/shard_0000.bin",
        repo_type="dataset",
        local_dir=str(shard_path.parent),
    ))
    if dl.resolve() != shard_path.resolve():
        dl.replace(shard_path)
    return shard_path


def _eval_mtp_acceptance(model: BitMoETrainModelMLX, val_tokens: np.ndarray, seq_len: int) -> dict[str, float]:
    """Measure real trained greedy top-1 accuracy for main AR head + MTP heads k=1,2,3."""
    ids = mx.array(val_tokens[:8, :seq_len].astype(np.int32))
    h, _ = model.hidden_states(ids)
    t = ids.shape[1]

    # Main next-token top-1
    main_logits = mx.matmul(h[:, :-1, :], model.tok_embeddings.T)
    main_acc = float(mx.mean((mx.argmax(main_logits, axis=-1) == ids[:, 1:]).astype(mx.float32)).item())

    head_accs = []
    h_curr = h[:, :-1, :]
    for k, head in enumerate(model.mtp_heads, start=1):
        h_in = h_curr[:, : t - k - 1, :]
        e_next = model.tok_embeddings[ids[:, k : t - 1]]
        h_next = head(h_in, e_next)
        logits_k = mx.matmul(h_next, model.tok_embeddings.T)
        acc_k = float(mx.mean((mx.argmax(logits_k, axis=-1) == ids[:, k + 1 :]).astype(mx.float32)).item())
        head_accs.append(acc_k)
        h_curr = h_next

    # Expected accepted tokens per K=3 verify cycle (1 main + product of prefix match probs)
    exp_accepted = 1.0
    prod = 1.0
    for a in head_accs:
        prod *= a
        exp_accepted += prod

    return {
        "main_top1": main_acc,
        "mtp_top1": head_accs,
        "expected_tokens_per_mtp_cycle": exp_accepted,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Telos Alpha 1 150M-A50M pilot in native MLX.")
    parser.add_argument("--config", default="configs/ar/bitmoe_pilot_150m_mlx.yaml")
    parser.add_argument("--shard-path", default="/tmp/alpha1_pilot_shards/shard_0000.bin")
    parser.add_argument("--hf-dataset-repo", default="Kazenowoko/telos-alpha1-shards")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    m_cfg = cfg["model"]
    t_cfg = cfg["training"]
    c_cfg = cfg["checkpoint"]

    seq_len = int(m_cfg["max_seq_len"])
    bs = int(args.batch_size or t_cfg["batch_size"])
    grad_accum = int(args.grad_accum or t_cfg["gradient_accumulation"])
    max_steps = int(args.max_steps or t_cfg["max_steps"])
    warmup_steps = int(t_cfg["warmup_steps"])
    max_lr = float(t_cfg["max_lr"])
    min_lr = float(t_cfg["min_lr"])
    weight_decay = float(t_cfg["weight_decay"])
    grad_clip = float(t_cfg["grad_clip"])
    ce_chunk = int(t_cfg.get("ce_chunk_size", 512))
    log_every = int(t_cfg.get("log_every", 25))
    save_every = int(t_cfg.get("save_every", 1000))
    seed = int(t_cfg.get("seed", 42))

    mx.random.seed(seed)
    np.random.seed(seed)
    # Cap MLX Metal allocator cache at 2 GiB so macOS stays in the green memory zone
    mx.set_cache_limit(2 * 1024 ** 3)

    shard_file = _ensure_shard(Path(args.shard_path), args.hf_dataset_repo)
    raw = np.memmap(shard_file, dtype=np.uint16, mode="r")
    n_seqs = len(raw) // seq_len
    dataset = raw[: n_seqs * seq_len].reshape(n_seqs, seq_len)
    # Hold out tail 64 sequences for MTP acceptance & val check
    train_rows = n_seqs - 64
    val_matrix = np.array(dataset[-64:], dtype=np.uint16)

    model = BitMoETrainModelMLX(m_cfg)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    total_params = sum(v.size for _, v in mlx.utils.tree_flatten(model.parameters()))
    tokens_per_step = bs * grad_accum * seq_len
    total_tokens = max_steps * tokens_per_step

    print("=" * 78, flush=True)
    print("  Telos Alpha 1 — Native MLX M5 Pro Pilot Trainer", flush=True)
    print(f"  MLX: {mx.__version__} | Device: {mx.default_device()} | Params: {total_params:,}", flush=True)
    print(f"  Batch: {bs} x {grad_accum} x {seq_len} = {tokens_per_step:,} tok/step | Target: {total_tokens/1e6:.1f}M tok ({max_steps:,} steps)", flush=True)
    print(f"  Dataset: {shard_file} ({train_rows:,} train seqs, 64 held-out val seqs)", flush=True)
    print("=" * 78, flush=True)

    optimizer = optim.AdamW(learning_rate=max_lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=weight_decay)
    optimizer.init(model.trainable_parameters())
    mx.eval(optimizer.state)

    def _loss_fn(model, batch_ids):
        total, ce, mtp, aux = model.compute_loss(batch_ids, ce_chunk_size=ce_chunk)
        return total, (ce, mtp, aux)

    loss_and_grad = nn.value_and_grad(model, _loss_fn)

    def _micro_step(batch_ids):
        (loss, (ce, mtp, aux)), grads = loss_and_grad(model, batch_ids)
        return loss, ce, mtp, aux, grads

    def _opt_step(grads_sum, lr_arr):
        inv = 1.0 / float(grad_accum)
        grads = mlx.utils.tree_map(lambda g: g * inv, grads_sum)
        grads, _ = optim.clip_grad_norm(grads, max_norm=grad_clip)
        optimizer.learning_rate = lr_arr
        optimizer.update(model, grads)
        return model.parameters(), optimizer.state

    if not args.no_compile:
        # Compile optimizer update; keep _micro_step eager so mx.checkpoint + 8-expert MoE
        # never exhaust Metal's 31-argument-buffer limit in a single fused backward kernel.
        _opt_step = mx.compile(_opt_step, inputs=[model.state, optimizer.state], outputs=[model.state, optimizer.state])

    ckpt_dir = Path(c_cfg["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = ckpt_dir / "train_log.jsonl"

    row_ptr = 0
    t0 = time.perf_counter()
    t_last = t0
    steps_since_log = 0

    for step in range(1, max_steps + 1):
        lr = _cosine_lr(step, warmup_steps, max_steps, max_lr, min_lr)
        grads_sum = None
        loss_acc = 0.0
        ce_acc = 0.0
        mtp_acc = 0.0
        aux_acc = 0.0

        for _ in range(grad_accum):
            end_ptr = row_ptr + bs
            if end_ptr <= train_rows:
                batch_np = dataset[row_ptr:end_ptr]
                row_ptr = end_ptr % train_rows
            else:
                idxs = (row_ptr + np.arange(bs)) % train_rows
                batch_np = dataset[idxs]
                row_ptr = end_ptr % train_rows
            batch_ids = mx.array(np.ascontiguousarray(batch_np, dtype=np.int32))
            loss, ce, mtp, aux, grads = _micro_step(batch_ids)
            if grads_sum is None:
                grads_sum = grads
            else:
                grads_sum = mlx.utils.tree_map(lambda a, b: a + b, grads_sum, grads)
            mx.eval(loss, ce, mtp, aux, grads_sum)
            loss_acc += float(loss.item())
            ce_acc += float(ce.item())
            mtp_acc += float(mtp.item())
            aux_acc += float(aux.item())

        _opt_step(grads_sum, mx.array(lr, dtype=mx.float32))
        mx.eval(model.parameters(), optimizer.state)
        steps_since_log += 1

        if step <= 5 or step % log_every == 0 or step == max_steps:
            now = time.perf_counter()
            dt = max(1e-6, now - t_last)
            tps = (steps_since_log * tokens_per_step) / dt
            eta_m = ((max_steps - step) * tokens_per_step / max(1.0, tps)) / 60.0
            act_gb = mx.get_active_memory() / (1024 ** 3)
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
            cache_gb = mx.get_cache_memory() / (1024 ** 3)
            l_m = loss_acc / grad_accum
            ce_m = ce_acc / grad_accum
            mtp_m = mtp_acc / grad_accum
            aux_m = aux_acc / grad_accum
            tok_seen = step * tokens_per_step
            print(
                f"  Step {step:>5d}/{max_steps} ({tok_seen/1e6:>6.2f}M tok) | "
                f"Loss: {l_m:.4f} (CE {ce_m:.3f} + MTP {mtp_m:.3f} + Aux {aux_m:.4f}) | "
                f"LR: {lr:.2e} | {tps:>7,.0f} tok/s | Mem: {act_gb:.1f}/{peak_gb:.1f}G (c:{cache_gb:.1f}G) | ETA: {eta_m:.1f}m",
                flush=True,
            )
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(json.dumps({
                    "step": step, "tokens": tok_seen, "loss": l_m, "ce": ce_m,
                    "mtp": mtp_m, "aux": aux_m, "lr": lr, "tok_s": tps,
                }) + "\n")
            t_last = now
            steps_since_log = 0

        if save_every > 0 and (step % save_every == 0 or step == max_steps):
            ckpt_file = ckpt_dir / f"pilot_step_{step}.safetensors"
            flat_weights = dict(mlx.utils.tree_flatten(model.parameters()))
            mx.save_safetensors(str(ckpt_file), flat_weights)
            mtp_stats = _eval_mtp_acceptance(model, val_matrix, seq_len)
            print(
                f"  [Checkpoint step {step}] Saved {ckpt_file.name} | "
                f"Val Main Top-1: {mtp_stats['main_top1']*100:.1f}% | "
                f"MTP Top-1: {[round(x*100, 1) for x in mtp_stats['mtp_top1']]}% | "
                f"Exp tok/cycle: {mtp_stats['expected_tokens_per_mtp_cycle']:.2f}",
                flush=True,
            )

    total_min = (time.perf_counter() - t0) / 60.0
    print("=" * 78, flush=True)
    print(f"  PILOT COMPLETE: {total_tokens/1e6:.2f}M tokens in {total_min:.1f} min ({total_tokens / max(1.0, total_min*60):,.0f} avg tok/s)", flush=True)
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()

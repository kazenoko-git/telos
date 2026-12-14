# Qwen3-0.6B LoRA update timing

M5 Pro, 24 GB, AC power mode 2. Python 3.13 with Unsloth 2026.12.8.
Run each trial in a fresh process from the repository root in an environment
with Télos and the Unsloth MLX trainer installed. Pass the local BF16 Qwen3-0.6B
snapshot directory as CHECKPOINT.

```sh
for mode in U T T U; do
  PYTHONPATH=. python scripts/benchmark_unsloth_mlx.py "$mode" "$CHECKPOINT"
done
```

| Trainer | First targets/s | Second targets/s | Mean | Peak GB | Final loss |
|---|---:|---:|---:|---:|---:|
| Unsloth MLXTrainer | 4559 | 5008 | 4783 | 2.94 | 0.12141 |
| Télos MLX step | 5593 | 5612 | 5602 | 3.04 | 0.12090 |

Each update uses two copies of one 256-token code sequence, accumulation 1,
510 predicted targets. Both use rank 8 Q/V adapters, alpha 16 and matching
initialization. Timing spans updates 11 through 50. The Télos benchmark
uses a compiled loop with bias-corrected AdamW to match Unsloth. Trainer
bookkeeping differs. These two runs per implementation measure warmed update
speed only. Repetition makes the loss unsuitable for judging generalization.
No startup, end-to-end speedup, energy or cost conclusion follows.

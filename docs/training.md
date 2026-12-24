# Training with the Télos CLI

The detailed reference for `telos pretrain` and `telos posttrain`: resuming, supervised fine-tuning, preference training, GRPO, LoRA and QLoRA, and the MLX performance options. For a first run, see the [README](../README.md#command-line); for every flag, run `telos pretrain --help` or `telos posttrain --help`.

## Resuming pretraining

Resume pretraining using the saved configuration and original total training budget:

```bash
# Apple Silicon / MLX: complete training state, separate from exported weights
telos pretrain --resume checkpoints/ar/checkpoint_step_1000.resume.npz

# PyTorch: CPU, CUDA, or XLA with the original worker topology
telos pretrain --resume checkpoints/ar/checkpoint_step_1000.pt
```

Resume validates corpus and tokenizer fingerprints. Keep all distributed rank files together and use the original backend and worker topology. Legacy weights-only checkpoints cannot restore the optimizer or data cursor; use `--init-checkpoint` to start a new pretraining run from those weights.

## Post-training

Post-train a pretrained causal checkpoint with SFT or DPO. Passing the checkpoint directory selects its final native weights:

```bash
telos posttrain --method sft --checkpoint checkpoints/ar \
  --data data/instructions.jsonl --output checkpoints/ar-sft
telos posttrain --method dpo --checkpoint checkpoints/ar-sft \
  --data data/preferences.jsonl --output checkpoints/ar-dpo
```

SFT JSONL records use `prompt` and `response` string fields. DPO records use `prompt`, `chosen`, and `rejected`. Use a PyTorch `.pt` checkpoint for CUDA or XLA, and a native MLX or PyTorch checkpoint for MLX. PyTorch MPS is not used. `telos train` remains an alias for `telos pretrain`.

Resume post-training by repeating the original run options and adding its complete training-state checkpoint:

```bash
telos posttrain --method sft --checkpoint checkpoints/ar \
  --data data/instructions.jsonl --output checkpoints/ar-sft \
  --resume checkpoints/ar-sft/checkpoint_step_250.resume.npz
```

This example uses MLX state; CPU/CUDA/XLA post-training uses `.resume.pt` instead of `.resume.npz`. DPO resume also restores the original frozen reference model. Keep the original data, tokenizer, method, and training settings.


## Reinforcement learning with GRPO

Train a causal checkpoint from prompts and verifiable rewards. Each rollout batch samples a group of completions per prompt, scores them, and uses their group-relative rewards for clipped policy updates.

```jsonl
{"prompt":"What is 2 + 2? Respond with the integer only.","answer":"4"}
```

```bash
telos posttrain --method grpo --checkpoint checkpoints/ar-sft \
  --data data/verifiable.jsonl --output checkpoints/ar-grpo \
  --hardware mlx --batch-size 2 --group-size 8 --max-new-tokens 32
```

`--reward exact` compares the full decoded completion and answer after Unicode NFC and whitespace normalization. Use `--reward module:function` to run a local Python verifier that accepts `(record, completion)` and returns a finite scalar. A custom verifier can use any fields in the JSONL record. Keep its implementation and inputs fixed when resuming.

`--batch-size` counts prompts, `--group-size` counts completions per prompt, and `--max-steps` counts rollout batches. `--policy-updates` controls how many optimizer updates reuse each batch and defaults to two. `--clip-epsilon` defaults to 0.2. Use `--beta 0` to omit the frozen reference and its KL penalty. The log reports mean reward and the share of groups with identical rewards, which have zero reward advantage. GRPO uses single-device MLX, CUDA or CPU and dropout-free rollouts and updates. Full, LoRA and QLoRA modes use the same native export and resume workflow.

For a supported external dense MLX checkpoint, select `--finetune lora` or `--finetune qlora`. Télos uses the checkpoint's tokenizer metadata, runs rollouts on Metal, and saves an adapter and resumable optimizer state. Stock Qwen3 and dense and quantized fixtures exercised this path.

## LoRA and QLoRA

Use the same SFT/DPO commands with `--finetune lora` or `--finetune qlora`:

```bash
telos posttrain --method sft --checkpoint checkpoints/ar \
  --data data/instructions.jsonl --output checkpoints/ar-lora \
  --finetune lora --lora-rank 16 --lora-alpha 32

telos posttrain --method dpo --checkpoint checkpoints/ar-sft \
  --data data/preferences.jsonl --output checkpoints/ar-qlora \
  --finetune qlora --hardware mlx

# CUDA: one worker per GPU; batch-size is per worker under torchrun.
torchrun --standalone --nproc-per-node=2 -m telos posttrain \
  --hardware cuda --method sft --checkpoint checkpoints/ar \
  --data data/instructions.jsonl --output checkpoints/ar-lora-cuda \
  --finetune lora --batch-size 4
```

All transformer attention/MLP projections are adapted by default; embeddings, output head and base weights stay frozen. `--lora-targets` accepts projection suffixes (PyTorch: `q_proj,v_proj`; MLX: `qkv_proj`). `--lora-dropout` defaults to zero. Adapter weights are FP32.

PyTorch QLoRA stores frozen projections as packed blockwise NF4, with a portable dequantize/matmul path for CPU, CUDA and XLA. MLX uses native grouped affine 4-bit quantized matmul; projection input widths must be divisible by 64. PyTorch recomputes dequantized frozen projections during backward to avoid retaining dense matrices for input gradients. These are distinct quantization formats. This implementation does not include double quantization or paged optimizers, and does not claim fused CUDA-kernel performance. Embeddings and output heads remain unquantized.

Each save produces a merged native model for ordinary evaluation, an adapter-only artifact, and complete `.resume.pt`/`.resume.npz` state. Resume with the **original base checkpoint**, original options and full resume artifact; merged exports are for evaluation or starting a new run. DPO resume restores its frozen reference. New resume identities include the base hash, adapter, precision, compilation and cache settings; older post-training resume files do not match v1.7 settings.

CUDA/XLA `--precision auto` chooses BF16 where natively supported (CUDA otherwise uses scaled FP16); `--precision float32` opts out. MLX auto preserves the loaded parameter dtype. MLX compiles the update by default; CUDA compiles the model. Use `--no-compile` to opt out. DPO reference caching is bounded by `--reference-cache-size` (128 batches by default); `--no-cache-reference` disables it. MLX reuses individual response scores across reshuffled batches, with an equivalent budget of `2 × batch_size × reference_cache_size` host scalars. Scores are recomputed after resume; batch padding width is part of the cache identity. XLA always pads to the configured maximum length for stable shapes; `--padding batch` is available on CPU/CUDA/MLX.

MLX pretraining uses compiled and bounded asynchronous gradient accumulation by default. Disable compilation with `--no-compiled-accumulation` or `training.compiled_accumulation: false`. Use `--no-async-accumulation` (or `training.async_accumulation: false`) for synchronous accumulation. The eager memory policy and stage profiler keep their synchronous fences. See [v1.7.6 validation](releases/v1.7.6-validation.md) for measured gains and limits.

Pretraining supports opt-in `--packed-projections` on PyTorch, `--experimental-qkv-rope` on MLX, and `--fused-vocab-loss --fused-vocab-chunk-size 256` for tiled AR loss on both. MLX additionally accepts `--fused-vocab-chunk-axis token` (default: `vocab`). These MLX projection/loss paths are experimental: BF16 gradient reductions can change, and the measured compiled head workloads used more memory and ran slower than the full projection. They remain disabled by default; tiling alone does not guarantee lower peak allocation. See [the measured limits](../reports/mlx_fusion_2026-11-16/REPORT.md). Choose activation checkpointing explicitly with `--gradient-checkpointing auto|on|off`. Benchmark JSON reports synchronized completed-update timing, five excluded warmup updates, input-token units and whether enough updates were measured.

Add `--fused-vocab-loss --fused-vocab-chunk-axis metal` for opt-in MLX fused projection and cross entropy in tied-head FP32 or BF16 AR pretraining. The kernel keeps logits and their derivatives in threadgroup memory. On M5 Pro, the largest tested BF16 head used 62% less peak MLX allocation than the full projection and took 2.2× as long. Atomic gradient accumulation can vary in the last bits. See [v1.7.8 validation](releases/v1.7.8-validation.md).

MLX pretraining now chooses a fitting microbatch within 60% of system RAM,
including at least 1 GiB of headroom, and preserves the effective batch through
variable accumulation. See [memory planning](mlx-memory-planning.md) for
estimation limits, checkpointing policy and measured tuning.

See [v1.7 optimization and validation notes](optimization-v1.7.0.md) for hardware limits and local evidence.

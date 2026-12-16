"""Command-line interface for SFT, DPO and GRPO post-training."""

import argparse

from .trainer import posttrain


def main():
    parser = argparse.ArgumentParser(description="Post-train a causal Télos checkpoint")
    parser.add_argument("--method", choices=["sft", "dpo", "grpo", "distill"], default="sft")
    parser.add_argument("--checkpoint", required=True, help="Native Telos .pt/.safetensors checkpoint or directory")
    parser.add_argument("--data", required=True, help="JSONL: prompt/response for SFT/distill; prompt/chosen/rejected for DPO; prompt/answer for GRPO")
    parser.add_argument("--output", required=True, help="Output directory for post-trained checkpoints")
    parser.add_argument("--tokenizer", default=None, help="Tokenizer JSON path (defaults to checkpoint setting or bundled tokenizer)")
    parser.add_argument("--hardware", "--device", dest="hardware", choices=["auto", "mlx", "cuda", "tpu", "xla", "cpu"], default="auto",
                        help="Training backend; Apple Silicon uses MLX (not PyTorch MPS)")
    parser.add_argument("--devices", default="auto", help="Device count to require, or auto. For native TPU use one torchrun process per device")
    parser.add_argument("--max-steps", type=int, default=1000, help="Training steps (rollout batches for GRPO)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation micro-steps per optimizer update")
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--beta", type=float, default=0.1, help="DPO divergence scale or GRPO reference KL weight")
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=250, help="Checkpoint cadence; 0 disables intermediate checkpoints")
    parser.add_argument("--resume", default=None, help="Full .resume.pt or .resume.npz checkpoint; repeat original run options")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--finetune", choices=["full", "lora", "qlora"], default="full")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--lora-targets", default=None, help="Comma-separated projection suffixes; default all transformer projections")
    parser.add_argument("--precision", choices=["auto", "float32", "bf16", "fp16"], default="auto")
    parser.add_argument("--compile", dest="compile_step", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--padding", choices=["auto", "batch", "fixed"], default="auto")
    parser.add_argument("--cache-reference", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--reference-cache-size", type=int, default=128, help="Maximum cached DPO reference batches (MLX uses an equivalent per-response budget)")
    parser.add_argument("--group-size", type=int, default=4, help="GRPO completions per prompt")
    parser.add_argument("--max-new-tokens", type=int, default=32, help="GRPO completion token limit")
    parser.add_argument("--policy-updates", type=int, default=2, help="GRPO optimizer updates per rollout batch")
    parser.add_argument("--clip-epsilon", type=float, default=0.2, help="GRPO policy ratio clipping radius")
    parser.add_argument("--reward", default="exact", help="GRPO verifier: exact or module:function")
    parser.add_argument("--external-rollout-cache", action=argparse.BooleanOptionalAction, default=True,
                        help="Use compatible Transformers KV caches for external GRPO rollouts")
    parser.add_argument("--autotune-external", action="store_true", help="Verify and time eager and compiled external Torch SFT or GRPO policy loss")
    parser.add_argument("--model-factory", help="Local Torch module:function accepting directory, configuration and dtype")
    parser.add_argument("--response-only-sft", action="store_true",
                        help="Project only supervised token positions during compatible MLX SFT")
    parser.add_argument("--objective", help="Local SFT module:function taking next-token logits and labels (-100 for ignored tokens)")
    parser.add_argument("--teacher", default=None, help="Teacher checkpoint for --method distill (defaults to starting weights)")
    parser.add_argument("--distill-alpha", type=float, default=0.5, help="Distillation KL weight in [0, 1]; remainder is response cross-entropy")
    parser.add_argument("--distill-temperature", type=float, default=1.0, help="Softmax temperature for distillation KL")
    parser.add_argument("--window-size", type=int, default=None, help="Pin decode MoE experts in W-token windows during distillation")
    parser.add_argument("--router-training", choices=("adapter", "full"), default="adapter", help="Train low-rank routing adapters or full-size routing weight updates")
    parser.add_argument("--selector-rank", type=int, default=32, help="Low-rank adapter rank for window-pinned MoE selectors")
    parser.add_argument("--window-cov-weight", type=float, default=0.25, help="Teacher expert coverage loss weight for window distillation")
    parser.add_argument("--memory-budget-mib", type=int, default=None, help="Combined RAM budget in MiB for native MLX MoE post-training")
    args = parser.parse_args()
    posttrain(
        args.checkpoint, args.data, args.output,
        method=args.method, tokenizer_path=args.tokenizer, hardware=args.hardware, devices=args.devices,
        max_steps=args.max_steps, batch_size=args.batch_size, grad_accum=args.grad_accum,
        learning_rate=args.learning_rate, beta=args.beta,
        max_length=args.max_length, save_every=args.save_every, seed=args.seed, resume=args.resume,
        finetune=args.finetune, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout, lora_targets=args.lora_targets, precision=args.precision,
        compile_step=args.compile_step, padding=args.padding, cache_reference=args.cache_reference,
        reference_cache_size=args.reference_cache_size,
        group_size=args.group_size, max_new_tokens=args.max_new_tokens,
        policy_updates=args.policy_updates, clip_epsilon=args.clip_epsilon, reward=args.reward,
        objective=args.objective, response_only_sft=args.response_only_sft,
        model_factory=args.model_factory, autotune_external=args.autotune_external,
        teacher=args.teacher, external_rollout_cache=args.external_rollout_cache, distill_alpha=args.distill_alpha, distill_temperature=args.distill_temperature,
        window_size=args.window_size, selector_rank=args.selector_rank,
        window_cov_weight=args.window_cov_weight, router_training=args.router_training,
        memory_budget_mib=args.memory_budget_mib,
    )


if __name__ == "__main__":
    main()

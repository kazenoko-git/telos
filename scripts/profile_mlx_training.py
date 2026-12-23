"""Profile a bounded MLX AR run through the normal training entry point.

Writes per-update timings and system telemetry without retaining activation
traces. GPU utilization is system-wide, not per-process NAX occupancy.
"""

import argparse
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import threading
import time


def system_sample():
    """Read macOS telemetry without requiring administrator privileges."""
    swap = subprocess.run(["sysctl", "vm.swapusage"], capture_output=True, text=True, check=True).stdout
    total = float(re.search(r"total = ([\d.]+)M", swap).group(1))
    used = float(re.search(r"used = ([\d.]+)M", swap).group(1))
    pressure = subprocess.run(["memory_pressure"], capture_output=True, text=True, check=True)
    pressure_text = pressure.stdout + pressure.stderr
    free_percent = int(re.search(r"System-wide memory free percentage: (\d+)%", pressure_text).group(1))
    result = subprocess.run(["ioreg", "-r", "-c", "AGXAccelerator", "-l"],
                            capture_output=True, text=True, check=True).stdout
    stats = {}
    for key in ("Device Utilization %", "Renderer Utilization %", "Tiler Utilization %", "In use system memory"):
        match = re.search(r'"' + re.escape(key) + r'"=(\d+)', result)
        if match:
            stats[key] = int(match.group(1))
    return {"time": time.time(), "swap_used_mb": used, "swap_free_mb": total - used,
            "memory_free_percent": free_percent, "gpu_system": stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", default="50M")
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--tokens", type=int, default=49_166_848)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--data", default="data/english_corpus_5b.bin")
    parser.add_argument("--output", required=True)
    parser.add_argument("--save-initial-weights", action="store_true",
                        help="Save and hash model weights before the first update")
    parser.add_argument("--max-mlx-gib", type=float, default=4.0)
    parser.add_argument("--cache-mib", type=int, default=256,
                        help="Reusable MLX buffer cache in MiB (default: 256)")
    parser.add_argument("--critical-memory-free-percent", type=int, default=12)
    parser.add_argument("--critical-swap-free-mib", type=float, default=512.0)
    parser.add_argument("--critical-swap-growth-mib", type=float, default=None,
                        help="Stop after sustained system swap growth from the initial sample")
    parser.add_argument("--swap-growth-baseline-updates", type=int, default=0,
                        help="Establish swap-growth baseline after this fixed warmup; hard guards remain active")
    parser.add_argument("--stage-profile", action="store_true",
                        help="Synchronize between stages to measure update work separately")
    parser.add_argument("--fused-step", action=argparse.BooleanOptionalAction, default=True,
                        help="Fuse the whole optimizer update when accumulation is one")
    parser.add_argument("--compile-microbatch", action=argparse.BooleanOptionalAction, default=True,
                        help="Compile the loss and gradient function (diagnostic comparison)")
    parser.add_argument("--async-stage-eval", action="store_true",
                        help="Use async MLX evaluation before the stage synchronization")
    parser.add_argument("--fused-vocab-loss", action="store_true",
                        help="Use tiled tied-embedding output projection and cross-entropy")
    parser.add_argument("--experimental-packed-swiglu", action="store_true",
                        help="Use the experimental packed SwiGLU Metal VJP")
    parser.add_argument("--experimental-qkv-rope", action="store_true",
                        help="Use fused QKV unpacking and rotary embedding")
    parser.add_argument("--compiled-accumulation", action="store_true",
                        help="Compile each later microbatch backward pass together with gradient accumulation")
    parser.add_argument("--async-accumulation", action="store_true",
                        help="Use bounded one-microbatch-ahead accumulation (experimental)")
    parser.add_argument("--force-fused-attention", action="store_true",
                        help="Force MLX fused SDPA for a diagnostic comparison")
    parser.add_argument("--trim-ar-final-token", action="store_true",
                        help="Skip the unused final hidden-state position in causal AR training")
    parser.add_argument("--fused-vocab-chunk-size", type=int, default=256)
    parser.add_argument("--fused-vocab-chunk-axis", choices=["vocab", "token", "metal", "native"], default="vocab")
    parser.add_argument("--vocab-size", type=int, default=8192)
    args = parser.parse_args()
    if args.cache_mib <= 0:
        parser.error("--cache-mib must be positive")
    if args.swap_growth_baseline_updates < 0:
        parser.error("swap-growth-baseline-updates must be nonnegative")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)

    import mlx.core as mx
    original_sdpa = mx.fast.scaled_dot_product_attention
    if args.force_fused_attention:
        def forced_sdpa(q, k, v, **keywords):
            keywords["force_fused"] = True
            return original_sdpa(q, k, v, **keywords)
        mx.fast.scaled_dot_product_attention = forced_sdpa
    from telos.train.cli import train
    from telos.training.mlx_step import MLXTrainingStep
    from telos.training import trainer_mlx

    original_next_token_logits = None
    if args.trim_ar_final_token:
        from telos.models.mlx_transformer import MLXTelosTransformer
        original_next_token_logits = MLXTelosTransformer.next_token_logits

        def trimmed_next_token_logits(model, input_ids):
            hidden = model.hidden_states(input_ids[:, :-1])
            return model.logits_from_hidden(hidden)

        MLXTelosTransformer.next_token_logits = trimmed_next_token_logits

    mx.set_memory_limit(int(args.max_mlx_gib * 1024**3))
    mx.set_cache_limit(args.cache_mib * 1024**2)
    initial = system_sample()
    metadata = {
        "arguments": vars(args), "device": mx.device_info(), "mlx_version": mx.__version__,
        "mlx_module": mx.__file__,
        "attention_backward_env": os.environ.get("MLX_SDPA_VJP_FALLBACK"),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "initial_system": initial, "pid": os.getpid(),
        "limitations": ["GPU utilization is system-wide, including other applications.",
                        "No dedicated Neural Accelerator occupancy counter exposed in this session.",
                        "MLX memory limit is advisory; memory-pressure and swap-headroom guards stop at update boundaries."],
    }
    metadata["command_buffer_limits"] = {
        key: os.environ.get(key)
        for key in ("MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER")
    }
    if args.fused_vocab_loss and args.fused_vocab_chunk_axis == "native":
        import hashlib
        from telos.training.mlx_native_projection import extension_path
        package = Path(__file__).resolve().parents[1] / "telos" / "training"
        sources = [
            package / "mlx_native_projection.py",
            package / "kernels" / "projection.cpp",
            package / "kernels" / "projection.metal",
            extension_path(),
        ]
        metadata["native_projection_sha256"] = {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources
        }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    original_init = MLXTrainingStep.__init__
    original_trainer_init = trainer_mlx.UnifiedMLXTrainer.__init__

    def measured_trainer_init(trainer, *positional, **keywords):
        original_trainer_init(trainer, *positional, **keywords)
        metadata["actual_batch_size"] = trainer.t_cfg["batch_size"]
        metadata["actual_grad_accum"] = trainer.t_cfg.get("gradient_accumulation", 1)
        metadata["memory_plan"] = getattr(trainer, "memory_plan", None)
        (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    trainer_mlx.UnifiedMLXTrainer.__init__ = measured_trainer_init
    original_batch_fetch = trainer_mlx.get_global_targets_contiguous
    active_stage_profile = [None]
    if args.stage_profile:
        def profiled_init(step, *positional, **keywords):
            original_init(step, *positional, **keywords)
            step.stage_profile = {"async_stage_eval": args.async_stage_eval}
            active_stage_profile[0] = step.stage_profile
        MLXTrainingStep.__init__ = profiled_init

        def profiled_batch_fetch(*positional, **keywords):
            begin = time.perf_counter()
            result = original_batch_fetch(*positional, **keywords)
            elapsed = time.perf_counter() - begin
            if active_stage_profile[0] is not None:
                profile = active_stage_profile[0]
                profile["outer_batch_prepare_seconds"] = (
                    profile.get("outer_batch_prepare_seconds", 0.0) + elapsed
                )
            return result

        trainer_mlx.get_global_targets_contiguous = profiled_batch_fetch
    stop = threading.Event()
    memory_stop = threading.Event()
    errors = []
    growth_baseline = [initial["swap_used_mb"] if args.swap_growth_baseline_updates == 0 else None]

    def monitor():
        critical_memory_samples = 0
        with (output / "system.jsonl").open("w", buffering=1) as stream:
            while not stop.is_set():
                try:
                    sample = system_sample()
                    stream.write(json.dumps(sample) + "\n")
                    critical = (
                        sample["memory_free_percent"] <= args.critical_memory_free_percent
                        or sample["swap_free_mb"] <= args.critical_swap_free_mib
                        or (args.critical_swap_growth_mib is not None and growth_baseline[0] is not None and
                            sample["swap_used_mb"] - growth_baseline[0] >= args.critical_swap_growth_mib)
                    )
                    critical_memory_samples = critical_memory_samples + 1 if critical else 0
                    if critical_memory_samples >= 3:
                        memory_stop.set()
                except Exception as error:
                    errors.append(str(error))
                stop.wait(5)

    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()
    original = MLXTrainingStep.__call__
    original_compile = mx.compile
    if not args.compile_microbatch:
        def diagnostic_compile(function, *positional, **keywords):
            if function.__name__ == "microbatch_step_uncompiled":
                return function
            return original_compile(function, *positional, **keywords)
        mx.compile = diagnostic_compile
    count = 0
    last_step = None
    status = "running"
    started = time.perf_counter()

    class MemoryGuardStopped(RuntimeError):
        pass

    with (output / "steps.jsonl").open("w", buffering=1) as timings:
        def measured_step(step, *positional, **keywords):
            nonlocal count, last_step
            last_step = step
            if count == 0 and args.save_initial_weights:
                import hashlib
                initial_weights = output / "initial.safetensors"
                step.model.save_weights(str(initial_weights))
                metadata["initial_weights_sha256"] = hashlib.sha256(initial_weights.read_bytes()).hexdigest()
                (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
            begin = time.perf_counter()
            result = original(step, *positional, **keywords)
            elapsed = time.perf_counter() - begin
            count += 1
            if count == args.swap_growth_baseline_updates:
                baseline_sample = system_sample()
                growth_baseline[0] = baseline_sample["swap_used_mb"]
                metadata["swap_growth_baseline"] = {"update": count, **baseline_sample}
                (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
            record = {"step": count, "time": time.time(), "training_step_seconds": elapsed,
                      "mlx_active_bytes": mx.get_active_memory(), "mlx_peak_bytes": mx.get_peak_memory(),
                      "mlx_cache_bytes": mx.get_cache_memory(),
                      "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
            if args.stage_profile:
                record.update(step.stage_profile)
            if count == 1 or count % 50 == 0:
                record["loss"] = result[0].item() / keywords.get("grad_accum", 1)
            timings.write(json.dumps(record) + "\n")
            if record["mlx_peak_bytes"] > args.max_mlx_gib * 1024**3 or memory_stop.is_set():
                step.synchronize()
                step.model.save_weights(str(output / "memory_stop.safetensors"))
                raise MemoryGuardStopped("Stopped at update boundary after the memory guard triggered")
            return result

        MLXTrainingStep.__call__ = measured_step
        try:
            train(paradigm="ar", params=args.params, tokens=args.tokens, hardware="mlx",
                  d_model=args.d_model, n_layers=args.n_layers,
                  batch_size=args.microbatch, grad_accum=args.grad_accum, seq_len=args.seq_len,
                  data_path=args.data, synthetic=False, autotune=False, fused_step=args.fused_step, async_eval=False,
                  fused_vocab_loss=args.fused_vocab_loss,
                  experimental_packed_swiglu=args.experimental_packed_swiglu,
                  experimental_qkv_rope=args.experimental_qkv_rope,
                  fused_vocab_chunk_size=args.fused_vocab_chunk_size,
                  fused_vocab_chunk_axis=args.fused_vocab_chunk_axis,
                  vocab_size=args.vocab_size,
                  autotune_memory_gb=args.max_mlx_gib,
                  compiled_accumulation=args.compiled_accumulation,
                  async_accumulation=args.async_accumulation,
                  max_lr=4e-4, min_lr=4e-5, weight_decay=0.01,
                  checkpoint_dir=str(output / "checkpoints"), save_every=1000, seed=42)
            status = "complete"
        except MemoryGuardStopped as error:
            status = "memory_guard_stopped"
            errors.append(str(error))
        finally:
            mx.fast.scaled_dot_product_attention = original_sdpa
            if original_next_token_logits is not None:
                from telos.models.mlx_transformer import MLXTelosTransformer
                MLXTelosTransformer.next_token_logits = original_next_token_logits
            mx.compile = original_compile
            MLXTrainingStep.__call__ = original
            trainer_mlx.UnifiedMLXTrainer.__init__ = original_trainer_init
            if args.stage_profile:
                MLXTrainingStep.__init__ = original_init
                trainer_mlx.get_global_targets_contiguous = original_batch_fetch
            if last_step is not None:
                last_step.synchronize()
            stop.set()
            monitor_thread.join(timeout=10)
            summary = {"status": status, "updates": count,
                       "input_tokens_processed": count * args.microbatch * args.grad_accum * args.seq_len,
                       "wall_seconds": time.perf_counter() - started, "errors": errors,
                       "final_system": system_sample()}
            (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            print("PROFILE_SUMMARY=" + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

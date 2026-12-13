"""
Unified MLX Trainer for all Telos paradigms (AR, MDLM, UNDLM, COROSred).
"""

import math
import time
import json
import numpy as np
from pathlib import Path

from .core import metal_usable

try:
    import mlx.core as mx
    if not metal_usable():
        raise ImportError("Metal is unavailable in this session.")
    import mlx.nn as mx_nn
    import mlx.optimizers as mx_optim
    MLX_AVAILABLE = True
except ImportError as err:
    raise ImportError(f"UnifiedMLXTrainer requires a working MLX runtime: {err}") from err

from .core import (
    clip_grad_norm_mlx,
    build_special_token_lut,
    get_sys_mem_str,
)
from .dataloader import get_global_targets_contiguous_mlx, get_global_targets_contiguous

from telos.diffusion.ar import ar_loss_fn_mlx
from telos.diffusion.mdlm import mdlm_loss_mlx, apply_masking_mlx, sample_beta_timesteps
from telos.diffusion.undlm import undlm_loss_mlx, apply_uniform_noise_mlx
from telos.diffusion.corosred import (
    crsr_phase_a_loss_fn_mlx,
    crsr_phase_b_loss_fn_mlx,
    crsr_phase_b_self_conditioned_loss_fn_mlx,
    corosred_unified_loss_fn_mlx,
)
from .schedule import COROSredSchedule, DynamicMetricTracker


from .hardware import detect_apple_silicon_profile
from .mlx_step import build_training_step


class UnifiedMLXTrainer:
    """Unified MLX Trainer orchestrator for all paradigms."""

    def __init__(self, paradigm: str, model, cfg: dict, eval_policy: str = "auto"):
        if not MLX_AVAILABLE:
            raise ImportError("MLX is not installed. Cannot use UnifiedMLXTrainer.")
        
        self.paradigm = paradigm.lower()
        self.model = model
        self.cfg = cfg
        self.m_cfg = cfg.setdefault("model", {})
        self.t_cfg = cfg.setdefault("training", {})
        self.c_cfg = cfg.setdefault("checkpoint", {})
        self.experimental_qkv_rope = bool(self.t_cfg.get("experimental_qkv_rope", False))
        if self.experimental_qkv_rope:
            eligible = [layer for layer in getattr(self.model, "layers", ())
                        if getattr(layer, "head_dim", None) == 64
                        and getattr(layer, "n_heads", None) == getattr(layer, "n_kv_heads", None)]
            if not eligible:
                raise ValueError("experimental_qkv_rope requires equal Q/K/V heads with head dimension 64")
            from telos.models.mlx_qkv_rope import make_rope_table
            table = make_rope_table(int(self.m_cfg.get("seq_len", 512)))
            for layer in eligible:
                # Bypass Module.__setattr__: constants must stay outside both
                # parameter and compiled model-state dictionaries.
                object.__setattr__(layer, "_qkv_rope_table", table)
                layer.use_experimental_qkv_rope = True
            print("  [Experimental] Fused QKV/RoPE enabled; BF16 rounding may differ slightly.")
        self.experimental_packed_swiglu = bool(self.t_cfg.get("experimental_packed_swiglu", False))
        if self.experimental_packed_swiglu:
            enabled_modules = 0
            for layer in getattr(self.model, "layers", ()):
                mlp = getattr(layer, "mlp", None)
                if hasattr(mlp, "use_experimental_packed_kernel"):
                    mlp.use_experimental_packed_kernel = True
                    enabled_modules += 1
            if enabled_modules == 0:
                raise ValueError("experimental_packed_swiglu requires an MLX transformer with SwiGLU layers")
            print("  [Experimental] Packed SwiGLU Metal VJP enabled; BF16 rounding may differ slightly.")
        self.force_fused_attention = bool(self.t_cfg.get("force_fused_attention", False))
        if self.force_fused_attention:
            enabled_layers = 0
            for layer in getattr(self.model, "layers", ()):
                if hasattr(layer, "force_fused_attention"):
                    layer.force_fused_attention = True
                    enabled_layers += 1
            if enabled_layers == 0:
                raise ValueError("force_fused_attention requires an MLX transformer with SDPA layers")
            print("  [Experimental] Forced fused SDPA enabled; full-model throughput gain is unconfirmed.")
        self.model.fused_vocab_loss_enabled = bool(self.t_cfg.get("fused_vocab_loss", False))
        self.model.fused_vocab_chunk_size = int(self.t_cfg.get("fused_vocab_chunk_size", 256))
        self.model.fused_vocab_chunk_axis = self.t_cfg.get("fused_vocab_chunk_axis", "vocab")
        if self.model.fused_vocab_chunk_axis not in {"vocab", "token", "metal"}:
            raise ValueError("fused_vocab_chunk_axis must be vocab, token or metal")
        if self.model.fused_vocab_chunk_size < 1:
            raise ValueError("fused_vocab_chunk_size must be positive")
        if (self.model.fused_vocab_loss_enabled and self.model.fused_vocab_chunk_axis == "metal"
                and not self.model.tied_embeddings):
            raise ValueError("fused_vocab_loss requires tied embeddings")
        if self.model.fused_vocab_loss_enabled and self.paradigm != "ar":
            raise ValueError("fused_vocab_loss is currently supported only for AR training")

        self.seed = int(self.t_cfg.get("seed", cfg.get("seed", 42)))
        from .core import set_global_seed
        set_global_seed(self.seed)

        # Ensure paradigm and architectural metadata are mirrored into configuration
        if "paradigm" not in self.cfg:
            self.cfg["paradigm"] = self.paradigm
        if "paradigm" not in self.m_cfg:
            self.m_cfg["paradigm"] = self.paradigm
        if "is_causal" not in self.m_cfg:
            self.m_cfg["is_causal"] = getattr(self.model, "is_causal", self.paradigm in ("ar", "corosred"))
        if "use_reliability_head" not in self.m_cfg:
            self.m_cfg["use_reliability_head"] = getattr(self.model, "use_reliability_head", self.paradigm == "corosred")
        
        # Hardware Profile & Memory Management
        self.hw_profile = detect_apple_silicon_profile(user_policy=eval_policy)
        print(f"  [Hardware] Detected {self.hw_profile.device_name} ({self.hw_profile.total_memory_gb:.1f}GB Unified Memory)")
        print(f"  [Hardware] Evaluation Policy: {self.hw_profile.eval_policy.upper()}")

        self.vocab_size = self.m_cfg.get("vocab_size", 8192)
        self.seq_len = self.m_cfg.get("seq_len", 512)
        self.special_lut = build_special_token_lut(self.vocab_size)
        self.grad_clip = float(self.t_cfg.get("grad_clip", 1.0))

        # Precision Management: Ensure model weights are bfloat16 and maintain fp32 master weights for optimizer
        precision = str(self.t_cfg.get("precision", self.hw_profile.precision)).lower()
        if precision in ("bfloat16", "bf16"):
            if hasattr(self.model, "to_bfloat16"):
                self.model.to_bfloat16()
            else:
                from mlx.utils import tree_map
                self.model.update(tree_map(lambda p: p.astype(mx.bfloat16) if isinstance(p, mx.array) and p.dtype == mx.float32 else p, self.model.parameters()))
            self.model.use_master_weights = True
            print("  [Precision] MLX weights cast to bfloat16 (maintaining fp32 master weights).")

        from mlx.utils import tree_flatten
        from .mlx_memory import GIB, plan_training_batch, training_memory_budget

        info = mx.device_info()
        cap_gb = float(self.t_cfg.get("autotune_memory_gb", 0))
        self.memory_budget = training_memory_budget(
            int(self.hw_profile.total_memory_gb * GIB),
            recommended_bytes=info.get("max_recommended_working_set_size"),
            limit_bytes=int(cap_gb * GIB) if cap_gb > 0 else None,
        )
        configured_bs = int(self.t_cfg.get("batch_size", 16))
        configured_accum = int(self.t_cfg.get("gradient_accumulation", 1))
        if min(configured_bs, configured_accum) < 1:
            raise ValueError("batch_size and gradient_accumulation must be positive")
        policy = self.t_cfg.get("gradient_checkpointing", "auto")
        if policy not in (True, False, "auto"):
            raise ValueError("gradient_checkpointing must be true, false or auto")
        self.checkpointing_policy = policy
        requested_chkpt = policy is True or (policy == "auto" and bool(
            self.m_cfg.get("use_grad_checkpoint", False)
            or getattr(self.model, "use_grad_checkpoint", False)))
        param_count = sum(p.size for _, p in tree_flatten(self.model.parameters()))
        self.memory_plan = plan_training_batch(
            param_count, self.m_cfg, configured_bs * configured_accum,
            self.memory_budget, checkpointing=requested_chkpt, allow_checkpointing=policy is not False,
        )
        previous = self.t_cfg.get("memory_plan")
        if (previous and previous.get("batch_size") == configured_bs
                and previous.get("grad_accum") == configured_accum
                and previous.get("checkpointing") == requested_chkpt):
            required = max(previous["estimated_peak_bytes"], previous.get("measured_peak_bytes", 0))
            if required > self.memory_budget.allocation_bytes:
                raise RuntimeError("Saved memory plan no longer fits this machine's training budget")
            # Keep checkpoint configuration identity, including measured metadata.
            self.memory_plan = dict(previous)
        plan = self.memory_plan
        self.t_cfg["batch_size"] = plan["batch_size"]
        self.t_cfg["gradient_accumulation"] = plan["grad_accum"]
        self.t_cfg["gradient_checkpointing"] = plan["checkpointing"]
        self.m_cfg["use_grad_checkpoint"] = plan["checkpointing"]
        self.model.use_grad_checkpoint = plan["checkpointing"]
        self.auto_enabled_checkpointing = plan["checkpointing"] and not requested_chkpt
        self.t_cfg["memory_plan"] = dict(plan)
        # MLX limits are advisory. Both estimates and measured tuning reserve
        # headroom inside the same ceiling; neither is an OS allocation cap.
        mx.set_memory_limit(self.memory_budget.allocation_bytes)
        set_wired_fn = getattr(mx, "set_wired_limit", getattr(getattr(mx, "metal", None), "set_wired_limit", None))
        if set_wired_fn is not None:
            try:
                set_wired_fn(self.memory_budget.ceiling_bytes)
            except Exception as e:
                print(f"  [Memory Notice] Could not set Metal wired memory limit ({e}).")
        print(f"  [Memory] BS={plan['batch_size']}, accum={plan['grad_accum']}, "
              f"checkpoint={plan['checkpointing']}; estimated peak {plan['estimated_peak_bytes'] / GIB:.2f} GiB "
              f"+ {self.memory_budget.headroom_bytes / GIB:.2f} GiB headroom "
              f"<= {self.memory_budget.ceiling_bytes / GIB:.2f} GiB ceiling (at most 60% RAM).")

        # Device-resident pre-sampled Beta(1.5, 1.5) buffer to eliminate per-microbatch CPU RNG & transfers
        if self.paradigm in ["mdlm", "undlm"]:
            self.beta_buffer_size = 1_000_000
            beta_np = np.random.beta(1.5, 1.5, size=(self.beta_buffer_size, 1)).astype(np.float32)
            self.beta_buffer = mx.clip(mx.array(beta_np), 1e-5, 1.0)
            self.beta_idx = 0

        if self.paradigm == "corosred":
            self.crsr_cfg = cfg.get("crsr", cfg.get("corosred", {}))
            self.metric_tracker = DynamicMetricTracker(
                trust_region=float(self.crsr_cfg.get("trust_region", .20)),
                rebalance_temp=float(self.crsr_cfg.get("rebalance_temp", .25)))
            self.is_unified = bool(self.crsr_cfg.get("unified", True))
            raw_phase = self.crsr_cfg.get("phase", "UNIFIED" if self.is_unified else "A")
            self.phase = str(raw_phase).upper()
            if self.phase == "UNIFIED":
                self.is_unified = True

    def load_checkpoint(self, path):
        from .checkpoint import read_resume, validate_resume
        saved = read_resume(path)
        validate_resume(saved, self.cfg, "mlx")
        from mlx.utils import tree_flatten
        self.model.load_weights(tree_flatten(saved["model"]), strict=True)
        self._resume_state = saved

    def _save_training_checkpoint(self, path, optimizer, step, next_row, signature):
        from .checkpoint import (save_mlx_state, host_rng_state, tokenizer_signature, FORMAT_VERSION)
        state = {
            "resume_format": FORMAT_VERSION,
            "backend": "mlx",
            "global_step": step,
            "config": self.cfg,
            "dataset": signature,
            "tokenizer": tokenizer_signature(self.cfg),
            "next_row": next_row,
            "model": self.model.parameters(),
            "optimizer": optimizer.state,
            "master_params": getattr(optimizer, "master_params", None),
            "mlx_rng": list(mx.random.state),
            "host_rng": host_rng_state(),
            "reliability_metrics": getattr(self, "reliability_metrics", None),
            "metric_tracker": vars(self.metric_tracker) if hasattr(self, "metric_tracker") else None,
            "beta_idx": getattr(self, "beta_idx", None),
            "beta_buffer": getattr(self, "beta_buffer", None),
        }
        save_mlx_state(path, state)

    def _sample_beta_timesteps(self, bs: int) -> mx.array:
        """Fetches bs timesteps directly from the pre-sampled device-resident Beta buffer without CPU copy."""
        if self.beta_idx + bs > self.beta_buffer_size:
            self.beta_idx = 0
        start = self.beta_idx
        self.beta_idx += bs
        return self.beta_buffer[start : start + bs]

    def _get_lr(self, step, warmup_steps, max_steps, max_lr, min_lr):
        if step <= warmup_steps:
            return max_lr * step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    def _setup_training_functions(self):
        """Returns the appropriate loss_and_grad_fn and compilation_targets based on paradigm."""
        special_lut = self.special_lut
        vocab_size = self.vocab_size

        if self.paradigm == "ar":
            loss_and_grad_fn = mx_nn.value_and_grad(self.model, ar_loss_fn_mlx)
            compilation_targets = [self.model.state]
            
            def microbatch_step_uncompiled(batch_seqs):
                (loss, ce), grads = loss_and_grad_fn(self.model, batch_seqs, vocab_size, special_token_lut=special_lut)
                return loss, ce, grads
                
        elif self.paradigm == "mdlm":
            loss_and_grad_fn = mx_nn.value_and_grad(self.model, mdlm_loss_mlx)
            compilation_targets = [self.model.state]
            
            def microbatch_step_uncompiled(batch_seqs, t_vals):
                masked_ids, mask_pos, t_vals_out = apply_masking_mlx(batch_seqs, t_vals, mask_token_id=1, special_token_lut=special_lut)
                (loss, ce), grads = loss_and_grad_fn(self.model, masked_ids, batch_seqs, mask_pos, t_vals_out, vocab_size)
                return loss, ce, grads

        elif self.paradigm == "undlm":
            loss_and_grad_fn = mx_nn.value_and_grad(self.model, undlm_loss_mlx)
            compilation_targets = [self.model.state]
            
            def microbatch_step_uncompiled(batch_seqs, t_vals):
                noisy_ids, corrupt_mask, t_vals_out = apply_uniform_noise_mlx(batch_seqs, t_vals, vocab_size, special_token_lut=special_lut)
                (loss, ce), grads = loss_and_grad_fn(self.model, noisy_ids, batch_seqs, t_vals_out, vocab_size, special_token_lut=special_lut)
                return loss, ce, grads

        elif self.paradigm == "corosred":
            if self.is_unified or self.phase == "UNIFIED":
                mask_token_id = self.m_cfg.get("mask_token_id", 1)
                mask_prob = float(self.crsr_cfg.get("mask_prob", 0.20))
                k_amb = int(self.crsr_cfg.get("k_amb", 5))
                causal_ratio = float(self.crsr_cfg.get("causal_ratio", 0.60))

                loss_and_grad_fn = mx_nn.value_and_grad(self.model, corosred_unified_loss_fn_mlx)
                compilation_targets = [self.model.state]

                def microbatch_step_uncompiled(batch_seqs, alpha, beta, gamma, mask_blend=0.0):
                    (loss, ce), grads = loss_and_grad_fn(
                        self.model,
                        batch_seqs,
                        vocab_size,
                        alpha=alpha,
                        beta=beta,
                        gamma=gamma,
                        mask_blend=mask_blend,
                        mask_token_id=mask_token_id,
                        mask_prob=mask_prob,
                        k_amb=k_amb,
                        causal_ratio=causal_ratio,
                        special_token_lut=special_lut
                    )
                    return loss, ce, grads
            elif self.phase == "A":
                k_amb = self.crsr_cfg.get("k_amb", 5)
                loss_and_grad_fn = mx_nn.value_and_grad(self.model, crsr_phase_a_loss_fn_mlx)
                compilation_targets = [self.model.state]
                
                def microbatch_step_uncompiled(batch_seqs):
                    (loss, ce), grads = loss_and_grad_fn(self.model, batch_seqs, vocab_size, special_token_lut=special_lut, k_amb=k_amb)
                    return loss, ce, grads
            elif self.phase == "B":
                # Phase B: 15% Uniform Random Masking on clean tokens
                mask_token_id = self.m_cfg.get("mask_token_id", 1)
                mask_prob = float(self.crsr_cfg.get("mask_prob", 0.15))
                loss_and_grad_fn = mx_nn.value_and_grad(self.model, crsr_phase_b_loss_fn_mlx)
                compilation_targets = [self.model.state]

                def microbatch_step_uncompiled(batch_seqs):
                    (loss, ce), grads = loss_and_grad_fn(
                        self.model,
                        batch_seqs,
                        vocab_size,
                        mask_token_id=mask_token_id,
                        mask_prob=mask_prob
                    )
                    return loss, ce, grads
            elif self.phase == "C":
                # Phase C: Self-Conditioned Model Drafts + Confidence Routing
                mask_token_id = self.m_cfg.get("mask_token_id", 1)
                mask_prob = float(self.crsr_cfg.get("mask_prob", 0.15))
                self_cond_prob = float(self.crsr_cfg.get("self_cond_prob", 0.5))
                loss_and_grad_fn = mx_nn.value_and_grad(self.model, crsr_phase_b_self_conditioned_loss_fn_mlx)
                compilation_targets = [self.model.state]

                def microbatch_step_uncompiled(batch_seqs):
                    (loss, ce), grads = loss_and_grad_fn(
                        self.model,
                        batch_seqs,
                        vocab_size,
                        mask_token_id=mask_token_id,
                        mask_prob=mask_prob,
                        self_cond_prob=self_cond_prob
                    )
                    return loss, ce, grads
            else:
                raise ValueError(f"Unknown COROSred phase: '{self.phase}'. Supported phases are 'A', 'B', or 'C'.")
        else:
            raise ValueError(f"Unknown paradigm: {self.paradigm}")

        return microbatch_step_uncompiled, compilation_targets

    def _warmup_trace(self, step_fn, bs):
        """Runs a dummy forward pass to compile the MLX graph."""
        dummy_seqs = mx.random.randint(0, self.vocab_size, (bs, self.seq_len))
        if self.paradigm in ["mdlm", "undlm"]:
            dummy_t_vals = self._sample_beta_timesteps(bs)
            d_loss, d_ce, d_grads = step_fn(dummy_seqs, dummy_t_vals)
        elif self.paradigm == "corosred" and (getattr(self, "is_unified", False) or self.phase == "UNIFIED"):
            d_loss, d_ce, d_grads = step_fn(
                dummy_seqs,
                mx.array(0.85, dtype=mx.float32),
                mx.array(0.15, dtype=mx.float32),
                mx.array(0.0, dtype=mx.float32),
                mx.array(0.0, dtype=mx.float32)
            )
        else:
            d_loss, d_ce, d_grads = step_fn(dummy_seqs)
        mx.eval(d_loss, d_ce, d_grads)

    def _print_benchmark_report(self, steps: int, elapsed: float, latencies: list[float], bs: int, grad_accum: int):
        """Prints a publication-style benchmark report table and saves results to JSON."""
        tokens_processed = steps * bs * grad_accum * self.seq_len
        sps = steps / elapsed if elapsed > 0 else 0.0
        tps = tokens_processed / elapsed if elapsed > 0 else 0.0
        mean_lat = np.mean(latencies) if latencies else 0.0
        p50_lat = np.median(latencies) if latencies else 0.0
        p95_lat = np.percentile(latencies, 95) if latencies else 0.0

        print("\n" + "=" * 76)
        print("  TELOS UNIFIED BENCHMARK REPORT (Apple Silicon / MLX)")
        print("=" * 76)
        print(f"  Paradigm:             {self.paradigm.upper()}")
        print(f"  Hardware:             {self.hw_profile.device_name}")
        print(f"  Unified Memory:       {self.hw_profile.total_memory_gb:.1f} GB")
        print(f"  Evaluation Policy:    {self.hw_profile.eval_policy.upper()}")
        print(f"  Batch Config:         batch_size={bs}, grad_accum={grad_accum}, seq_len={self.seq_len}")
        print(f"  Total Effective Batch: {bs * grad_accum} sequences ({bs * grad_accum * self.seq_len:,} tokens/step)")
        print("-" * 76)
        print(f"  Benchmark Duration:   {elapsed:.2f} seconds (limit: 300.0s / 5.0m)")
        print(f"  Steps Completed:      {steps:,}")
        print(f"  Tokens Processed:     {tokens_processed:,}")
        print(f"  Throughput:           {sps:.2f} steps/s  |  {tps:,.1f} tokens/s")
        print(f"  Latency per Step:     Mean: {mean_lat:.1f} ms  |  p50: {p50_lat:.1f} ms  |  p95: {p95_lat:.1f} ms")
        print(f"  Memory Usage:         {get_sys_mem_str()}")
        print("=" * 76 + "\n")

        # Save benchmark artifact to logs
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        bench_payload = {
            "paradigm": self.paradigm,
            "backend": "mlx",
            "device": self.hw_profile.device_name,
            "memory_gb": self.hw_profile.total_memory_gb,
            "eval_policy": self.hw_profile.eval_policy,
            "batch_size": bs,
            "grad_accum": grad_accum,
            "seq_len": self.seq_len,
            "steps": steps,
            "elapsed_seconds": elapsed,
            "timing": "synchronized_completed_updates",
            "warmup_updates": 5,
            "valid_measurement": steps > 0,
            "token_unit": "input_tokens",
            "tokens_processed": tokens_processed,
            "steps_per_sec": sps,
            "tokens_per_sec": tps,
            "latency_ms": {
                "mean": float(mean_lat),
                "p50": float(p50_lat),
                "p95": float(p95_lat)
            }
        }
        report_file = log_dir / f"benchmark_{self.paradigm}_mlx_{int(time.time())}.json"
        with open(report_file, "w", encoding="utf-8") as f:
            json.dump(bench_payload, f, indent=2)
        print(f"  Saved benchmark metrics to {report_file}\n")

    def train(self, resume_step: int = 0, benchmark: bool = False, benchmark_duration: float = 300.0):
        d_cfg = self.cfg.get("data", {})
        train_path = d_cfg.get("train_path", d_cfg.get("dataset_path", d_cfg.get("path", None)))
        use_synthetic = d_cfg.get("synthetic", False)

        if train_path is not None and not Path(train_path).exists():
            raise FileNotFoundError(f"Specified training data binary not found: {train_path}")

        train_bin = Path(train_path) if train_path else Path("data/python_corpus_mac.bin")
        if not train_bin.exists() and train_path is None:
            train_bin = Path("data/python_corpus.bin")
        if not train_bin.exists() and train_path is None:
            train_bin = Path("data/python_corpus_2.5b.bin")

        if train_bin.exists() and not use_synthetic:
            print(f"  Loading pre-tokenized dataset from {train_bin}...")
            # Detect dtype from metadata sidecar if available
            dtype = None
            for meta_cand in [Path(str(train_bin) + ".json"), train_bin.with_suffix(".json")]:
                if meta_cand.exists():
                    try:
                        with open(meta_cand, "r", encoding="utf-8") as mf:
                            m_info = json.load(mf)
                            dt_str = m_info.get("dtype", "uint16")
                            dtype = np.int32 if dt_str == "int32" else np.uint16
                            break
                    except Exception:
                        pass
            if dtype is None:
                dtype = np.int32 if "mac" in str(train_bin) or self.vocab_size > 65536 else np.uint16

            d_cfg["train_path"] = str(train_bin.resolve())
            raw_data = np.memmap(train_bin, dtype=dtype, mode="r")
            n_seqs = len(raw_data) // self.seq_len
            dataset_matrix = raw_data[:n_seqs * self.seq_len].reshape(n_seqs, self.seq_len)
        elif use_synthetic:
            print("  Notice: Using synthetic dataset stream...")
            dataset_matrix = np.random.RandomState(self.seed).randint(
                0, self.vocab_size, (10000, self.seq_len),
                dtype=np.int32 if self.vocab_size > 65536 else np.uint16)
        else:
            raise FileNotFoundError(
                f"No training data found at '{train_bin}'. Run 'telos dataprep' to generate token data, "
                "or pass '--synthetic' to train on synthetic random tokens."
            )

        max_steps = int(self.t_cfg.get("max_steps", 5000))
        warmup_steps = int(self.t_cfg.get("warmup_steps", 100))
        max_lr = float(self.t_cfg.get("max_lr", 3e-4))
        min_lr = float(self.t_cfg.get("min_lr", 3e-5))
        weight_decay = float(self.t_cfg.get("weight_decay", 0.1))
        saved = getattr(self, "_resume_state", None)
        if self.t_cfg.get("autotune", False) and saved is None:
            from .mlx_tuning import tune_mlx_batch
            report = tune_mlx_batch(self, dataset_matrix)
            plan = report["selected"]["plan"]
            self.t_cfg["batch_size"] = plan["batch_size"]
            self.t_cfg["gradient_accumulation"] = plan["grad_accum"]
            self.t_cfg["gradient_checkpointing"] = plan["checkpointing"]
            self.m_cfg["use_grad_checkpoint"] = plan["checkpointing"]
            self.model.use_grad_checkpoint = plan["checkpointing"]
            self.memory_plan.update(
                batch_size=plan["batch_size"], grad_accum=plan["grad_accum"],
                checkpointing=plan["checkpointing"],
                measured_peak_bytes=report["selected"]["peak_memory_bytes"],
            )
            from .mlx_memory import estimate_training_bytes
            from mlx.utils import tree_flatten
            self.memory_plan["estimated_peak_bytes"] = estimate_training_bytes(
                sum(p.size for _, p in tree_flatten(self.model.parameters())),
                self.m_cfg, plan["batch_size"], checkpointing=plan["checkpointing"],
            )
            self.t_cfg["memory_plan"] = dict(self.memory_plan)
            self.autotune_report = report
            report_dir = Path("logs")
            report_dir.mkdir(exist_ok=True)
            report_path = report_dir / f"autotune_mlx_{time.time_ns()}.json"
            report_path.write_text(json.dumps(report, indent=2))
            print(f"  [Autotune] Selected BS={plan['batch_size']}, accum={plan['grad_accum']}, checkpoint={plan['checkpointing']}; report: {report_path}", flush=True)
        bs = int(self.t_cfg.get("batch_size", 16))
        grad_accum = int(self.t_cfg.get("gradient_accumulation", 1))

        # Benchmark duration strictly capped at 300.0 seconds (5 minutes)
        max_bench_duration = min(float(benchmark_duration), 300.0)

        from .checkpoint import dataset_signature, validate_resume, restore_host_rng, atomic_write
        signature = dataset_signature(dataset_matrix)
        if resume_step and saved is None:
            raise ValueError("A step number alone cannot resume training; load a complete checkpoint first")
        idx_ptr = 0
        if saved is not None:
            validate_resume(saved, self.cfg, "mlx", signature)
            if resume_step not in (0, saved["global_step"]):
                raise ValueError("Requested resume step differs from checkpoint")
            resume_step = saved["global_step"]
            idx_ptr = saved["next_row"]

        optimizer = mx_optim.AdamW(
            learning_rate=max_lr,
            weight_decay=weight_decay,
            betas=[0.9, 0.95],
            bias_correction=True
        )

        if saved is not None:
            self.reliability_metrics = saved.get("reliability_metrics")
            if saved.get("metric_tracker") is not None:
                vars(self.metric_tracker).update(saved["metric_tracker"])
            optimizer.state = saved["optimizer"]
            if saved["master_params"] is not None:
                optimizer.master_params = saved["master_params"]
            optimizer.init(getattr(optimizer, "master_params", self.model.trainable_parameters()))
            if saved["beta_idx"] is not None:
                self.beta_idx = saved["beta_idx"]
                self.beta_buffer = saved["beta_buffer"]
            restore_host_rng(saved["host_rng"])
            # MLX 0.31+ exposes a read-only random-state sentinel. The two
            # uint32 words are the high/low halves of the seed key.
            high, low = saved["mlx_rng"][0].tolist()
            mx.random.seed((int(high) << 32) | int(low))

        uncompiled_step_fn, compilation_targets = self._setup_training_functions()
        compilation_targets.append(mx.random.state)
        training_step = build_training_step(
            self.model, optimizer, uncompiled_step_fn, compilation_targets,
            self.t_cfg, grad_clip=self.grad_clip,
        )

        # Restored Adam moments have already undergone their first-step cast.
        # Repeating initialization would change the resumed optimizer trajectory.
        if saved is not None and resume_step > 0:
            training_step._initialized = True

        ckpt_dir_name = f"checkpoints/{self.paradigm}"
        if self.paradigm == "corosred":
            if getattr(self, "is_unified", False) or self.phase == "UNIFIED":
                ckpt_dir_name += "/unified"
            else:
                ckpt_dir_name += f"/phase_{self.phase.lower()}"
        ckpt_dir = Path(self.c_cfg.get("checkpoint_dir", self.c_cfg.get("dir", ckpt_dir_name)))
        if not benchmark:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            print(f"  Checkpoint Directory: {ckpt_dir} (Paradigm: {self.paradigm.upper()})")
        else:
            print(f"  [Benchmark Mode] Starting throughput benchmark (Maximum limit: {max_bench_duration:.0f}s)...")

        # Initialize continuous multi-objective schedule if running COROSred in unified mode
        if self.paradigm == "corosred" and (getattr(self, "is_unified", False) or self.phase == "UNIFIED"):
            self.schedule = COROSredSchedule(
                max_steps=max_steps,
                alpha_max=float(self.crsr_cfg.get("alpha_max", 0.85)),
                alpha_min=float(self.crsr_cfg.get("alpha_min", 0.20)),
                beta_min=float(self.crsr_cfg.get("beta_min", 0.15)),
                beta_max=float(self.crsr_cfg.get("beta_max", 0.70)),
                gamma_max=float(self.crsr_cfg.get("gamma_max", 0.10)),
                hold_fraction=float(self.crsr_cfg.get("hold_fraction", 0.20)),
                decay_power=float(self.crsr_cfg.get("decay_power", 2.5)),
                gamma_gate_auc=float(self.crsr_cfg.get("gamma_gate_auc", 0.55)),
                acc_gate_threshold=float(self.crsr_cfg.get("acc_gate_threshold", 0.65)),
            )

        # Dynamic memory evaluation policy:
        # Low RAM (<24GB): eager microbatch eval
        # High RAM (>=24GB): evaluate only at step boundaries
        eval_micro = (self.hw_profile.eval_policy == "eager")

        start_time = time.time()
        from .benchmark_timing import BenchmarkTimer
        benchmark_timer = BenchmarkTimer(mx.synchronize) if benchmark else None

        diagnostic_interval = self.t_cfg.get("mlx_log_every")
        for step in range(resume_step + 1, max_steps + 1):
            log_step = step % (diagnostic_interval or 50) == 0 or step in (1, max_steps)
            diagnostic_times = [] if diagnostic_interval and log_step and self.paradigm == "mdlm" else None
            if benchmark_timer is not None:
                benchmark_timer.begin()

            lr = self._get_lr(step, warmup_steps, max_steps, max_lr, min_lr)
            optimizer.learning_rate = lr

            # Fetch contiguous batch as a numpy view without materializing all microbatches into MLX memory upfront
            global_targets_np, idx_ptr = get_global_targets_contiguous(dataset_matrix, idx_ptr, bs * grad_accum, self.seq_len)

            if self.paradigm == "corosred" and (getattr(self, "is_unified", False) or self.phase == "UNIFIED"):
                from .mlx_reliability import reliability_metrics
                probe_cadence = max(1, int(self.crsr_cfg.get("reliability_cadence", 1)))
                if getattr(self, "reliability_metrics", None) is None or step == 1 or step % probe_cadence == 0:
                    measured_acc, measured_auc, measured_causal, measured_infill = reliability_metrics(
                        self.model, mx.array(global_targets_np[:bs], dtype=mx.int32))
                    previous = getattr(self, "reliability_metrics", None)
                    self.reliability_metrics = (measured_acc, measured_auc) if previous is None else (
                        .95 * previous[0] + .05 * measured_acc, .95 * previous[1] + .05 * measured_auc)
                    self.metric_tracker.update_losses(measured_causal, measured_infill)
                w = self.schedule.get_weights(step, *self.reliability_metrics)
                # The head must learn before its competence can gate routing.
                w["gamma"] = self.schedule.gamma_max
                if self.crsr_cfg.get("adaptive_rebalance", False):
                    w["alpha"], w["beta"], _ = self.metric_tracker.get_balanced_weights(w["alpha"], w["beta"])
                alpha_mx = mx.array(w["alpha"], dtype=mx.float32)
                beta_mx = mx.array(w["beta"], dtype=mx.float32)
                gamma_mx = mx.array(w["gamma"], dtype=mx.float32)
                blend_mx = mx.array(w["mask_blend"], dtype=mx.float32)

            def batch_gen():
                # Slice lazily from the numpy array per microbatch to cut resident MLX batch memory ~grad_accum×
                for i in range(grad_accum):
                    batch_slice = global_targets_np[i * bs : (i + 1) * bs]
                    batch_seqs = mx.array(batch_slice, dtype=mx.int32)
                    if self.paradigm in ["mdlm", "undlm"]:
                        t_vals = self._sample_beta_timesteps(bs)
                        if diagnostic_times is not None:
                            diagnostic_times.append(t_vals)
                        yield (batch_seqs, t_vals)
                    elif self.paradigm == "corosred" and (getattr(self, "is_unified", False) or self.phase == "UNIFIED"):
                        yield (batch_seqs, alpha_mx, beta_mx, gamma_mx, blend_mx)
                    else:
                        yield batch_seqs

            accum_loss, accum_ce = training_step(
                batch_gen(),
                grad_accum=grad_accum,
                eval_every_microbatch=eval_micro,
                asynchronous=not benchmark and bool(self.t_cfg.get("async_eval", False)),
            )

            if benchmark_timer is not None:
                benchmark_timer.end()
                if benchmark_timer.steps and benchmark_timer.elapsed >= max_bench_duration:
                    self._print_benchmark_report(benchmark_timer.steps, benchmark_timer.elapsed,
                                                 benchmark_timer.latencies, bs, grad_accum)
                    return

            if log_step or (benchmark and step % 10 == 0):
                training_step.synchronize()
                avg_loss_val = accum_loss.item() / grad_accum
                avg_ce_val = accum_ce.item() / grad_accum
                elapsed = time.time() - start_time
                steps_taken = step - resume_step
                sps = steps_taken / elapsed if elapsed > 0 else 0
                tps = sps * bs * grad_accum * self.seq_len
                
                eta_mins = (max_steps - step) / sps / 60.0 if sps > 0 else 0.0
                mem_str = get_sys_mem_str()

                if self.paradigm == "corosred" and (getattr(self, "is_unified", False) or self.phase == "UNIFIED"):
                    w = self.schedule.get_weights(step)
                    log_msg = f"  [COROSRED] Step {step:>6d}/{max_steps} | Loss: {avg_loss_val:>6.4f} | CE: {avg_ce_val:>5.3f} | α: {w['alpha']:.2f} | β: {w['beta']:.2f} | γ: {w['gamma']:.2f} | LR: {lr:.2e} | {sps:>5.1f} st/s | {tps:>9,.0f} tok/s | {mem_str}"
                else:
                    log_msg = f"  [{self.paradigm.upper()}] Step {step:>6d}/{max_steps} | Loss: {avg_loss_val:>6.4f} | CE: {avg_ce_val:>5.3f} | LR: {lr:.2e} | {sps:>5.1f} st/s | {tps:>9,.0f} tok/s | {mem_str}"
                if not benchmark:
                    log_msg += f" | ETA: {eta_mins:>4.1f}m"
                if diagnostic_times:
                    weights = 1.0 / mx.clip(mx.concatenate(diagnostic_times), 1e-3, 1.0)
                    log_msg += f" | Mean 1/t: {mx.mean(weights).item():.4f} | Max 1/t: {mx.max(weights).item():.4f}"
                print(log_msg, flush=True)

            save_interval = self.c_cfg.get("save_every_steps", 1000)
            if not benchmark and save_interval > 0 and step % save_interval == 0:
                training_step.synchronize()
                ckpt_file = ckpt_dir / f"checkpoint_step_{step}.safetensors"
                atomic_write(ckpt_file, lambda temporary: self.model.save_weights(temporary))
                self._save_training_checkpoint(
                    ckpt_dir / f"checkpoint_step_{step}.resume.npz", optimizer, step, idx_ptr, signature)

                print(f"  [Checkpoint] Saved weights to {ckpt_file}")

        training_step.synchronize()
        total_time = time.time() - start_time
        if benchmark:
            self._print_benchmark_report(benchmark_timer.steps, benchmark_timer.elapsed,
                                         benchmark_timer.latencies, bs, grad_accum)
            return

        final_weights = ckpt_dir / "model.safetensors"
        atomic_write(final_weights, lambda temporary: self.model.save_weights(temporary))
        self._save_training_checkpoint(
            ckpt_dir / "checkpoint_final.resume.npz", optimizer, max_steps, idx_ptr, signature)

        with open(ckpt_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(self.cfg, f, indent=2, default=str)

        print("=" * 70)
        print(f"  {self.paradigm.upper()} Training Complete! Total time: {total_time/60.0:.2f} minutes.")
        print(f"  Saved standalone model artifact to {ckpt_dir}/")
        print("=" * 70)

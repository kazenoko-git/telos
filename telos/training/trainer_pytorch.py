"""
Unified PyTorch Trainer for all Telos paradigms (AR, MDLM, UNDLM, COROSred).
"""

import os
import threading
import time
import math
import json
import inspect
from contextlib import nullcontext
import numpy as np
from pathlib import Path

# Allocator hygiene: Set expandable_segments BEFORE torch is imported to prevent memory fragmentation during autotuning
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from .lr_schedule import WarmupCosineLR
from .dataloader import ShardedMemmapDataset, get_global_targets_contiguous_pytorch

from telos.diffusion.ar import ar_loss_fn_pytorch
from telos.diffusion.mdlm import mdlm_loss_from_model_pytorch, mdlm_loss_pytorch, apply_masking_pytorch, sample_beta_timesteps
from telos.diffusion.undlm import undlm_loss_pytorch, apply_uniform_noise_pytorch
from telos.diffusion.corosred import (
    crsr_phase_a_loss_fn_pytorch,
    crsr_phase_b_loss_fn_pytorch,
    crsr_phase_b_self_conditioned_loss_fn_pytorch
)
from telos.training.schedule import COROSredSchedule, DynamicMetricTracker
from telos.diffusion.corosred_unified import (
    RoutingMaskCache,
    corosred_unified_step_pytorch,
)
from telos.training.monitor import DualMetricMonitor


class UnifiedPyTorchTrainer:
    """Unified PyTorch Trainer orchestrator for all paradigms."""

    def __init__(self, paradigm: str, model, cfg: dict, device_type: str = "cpu"):
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is not installed. Cannot use UnifiedPyTorchTrainer.")

        if torch.cuda.is_available():
            # Enable TF32 and cuDNN autotuning for static-shape training on Ampere+ GPUs
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True

        self.paradigm = paradigm.lower()
        self.crsr_cfg = cfg.get("crsr", cfg.get("corosred", {}))

        # Determine if COROSred should run in unified continuous mode (default) or legacy multi-phase
        if self.paradigm == "corosred":
            if self.crsr_cfg.get("unified", None) is not None:
                self.is_unified = bool(self.crsr_cfg["unified"])
            elif self.crsr_cfg.get("legacy_phases", False):
                self.is_unified = False
            elif "phase" in cfg and cfg["phase"] in ["A", "B", "C"]:
                self.is_unified = False
            else:
                self.is_unified = True
            raw_phase = self.crsr_cfg.get("phase", cfg.get("phase", "unified"))
            self.phase = str(raw_phase).upper() if raw_phase else "UNIFIED"
        else:
            self.is_unified = False
            self.phase = "A"
        self.model = model
        self.cfg = cfg
        self.m_cfg = cfg.setdefault("model", {})
        self.t_cfg = cfg.setdefault("training", {})
        self.c_cfg = cfg.setdefault("checkpoint", {})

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

        self.vocab_size = self.m_cfg.get("vocab_size", 8192)
        self.seq_len = self.m_cfg.get("seq_len", self.m_cfg.get("max_seq_len", 512))
        self.precision = str(self.t_cfg.get("precision", "bf16")).lower()
        self.precision = {"bfloat16": "bf16", "float16": "fp16"}.get(self.precision, self.precision)

        # Build special token LUT manually for PyTorch
        self.special_lut = torch.zeros(self.vocab_size, dtype=torch.bool)
        self.special_lut[:4] = True

        local_rank = int(os.environ.get("LOCAL_RANK", -1))
        self.is_native_tpu = str(device_type).lower() == "tpu"
        if self.is_native_tpu:
            from telos.tpu import tpu_device
            self.device = tpu_device()
            self.is_tpu = False  # Legacy flag controls lazy XLA operations only.
            self.spmd_mesh = None
            self.is_spmd = False
            self.world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
            self.rank = torch.distributed.get_rank() if self.world_size > 1 else 0
            self.is_master = self.rank == 0
            self.is_ddp = self.world_size > 1
            torch.manual_seed(self.seed + self.rank)
        elif str(device_type).lower() == "xla":
            try:
                # Use cached XLA device and consistent xla_model context to guarantee
                # InitializeComputationClient() is invoked at most once per process lifetime.
                from .xla_utils import (configure_xla_persistent_cache, get_xla_device,
                                        get_xla_world_size, is_xla_master, get_xla_spmd_mesh)
                self.device = get_xla_device()
                configure_xla_persistent_cache(self.t_cfg.get("xla_cache_dir"))
                self.is_tpu = True
                self.spmd_mesh = get_xla_spmd_mesh()
                self.is_spmd = self.spmd_mesh is not None
                self.world_size = get_xla_world_size()
                self.is_master = is_xla_master()
                try:
                    import torch_xla.runtime as xr
                    self.rank = int(xr.global_ordinal())
                except Exception as e:
                    raise RuntimeError(
                        "Unable to determine TPU global rank; refusing to train "
                        "with potentially duplicated worker data slices."
                    ) from e
                if not self.is_spmd and not 0 <= self.rank < self.world_size:
                    raise RuntimeError(
                        f"TPU global rank {self.rank} is outside world size {self.world_size}."
                    )
                if self.is_spmd:
                    print(f"  [Hardware] Detected PyTorch-XLA SPMD Topology ({self.world_size} Cores).")
                else:
                    print(f"  [Hardware] Detected PyTorch-XLA TPU Topology ({self.world_size} Cores, Rank {self.rank}).")
            except ImportError as e:
                print(f"Warning: torch_xla not installed ({e}). Falling back to CPU.")
                self.device = torch.device("cpu")
                self.is_tpu = False
                self.spmd_mesh = None
                self.is_spmd = False
                self.world_size = 1
                self.rank = 0
                self.is_master = True
            except RuntimeError:
                # Re-raise hardware lock / initialization errors so users don't silently train on CPU
                raise
        elif str(device_type).lower() == "cuda":
            if local_rank != -1 and torch.cuda.is_available():
                torch.cuda.set_device(local_rank)
                self.device = torch.device(f"cuda:{local_rank}")
                if not torch.distributed.is_initialized():
                    torch.distributed.init_process_group(backend="nccl")
                self.world_size = int(os.environ.get("WORLD_SIZE", 1))
                self.rank = int(os.environ.get("RANK", 0))
                self.is_master = (self.rank == 0)
                self.is_ddp = True
            else:
                self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
                self.world_size = 1
                self.rank = 0
                self.is_master = True
                self.is_ddp = False

            self.is_tpu = False
            self.spmd_mesh = None
            self.is_spmd = False
            self.n_gpus = torch.cuda.device_count()
            # Check native BF16 support (e.g. Turing T4 does not support BF16, Ampere/Ada/Hopper do)
            from .hardware import cuda_has_native_bf16
            if self.precision in ("bf16", "bfloat16") and not cuda_has_native_bf16(self.device):
                print("  [Notice] Hardware lacks native BF16 support. Automatically falling back to FP16 with GradScaler.")
                self.precision = "fp16"
        else:
            self.device = torch.device(device_type)
            self.is_tpu = False
            self.spmd_mesh = None
            self.is_spmd = False
            self.world_size = 1
            self.rank = 0
            self.is_master = True
            self.is_ddp = False

        if getattr(self, "is_tpu", False):
            try:
                import torch_xla.core.xla_model as xm
                xm.set_rng_state(self.seed)
            except Exception:
                pass

        if self.t_cfg.get("packed_projections", self.m_cfg.get("packed_projections", False)):
            from telos.models.packed import pack_projections
            pack_projections(self.model)
            self.m_cfg["packed_projections"] = True
        self.model.to(self.device)
        self.special_lut = self.special_lut.to(self.device)

        # Keep model parameters in float32 on TPU to prevent optimizer update underflow,
        # or keep GPU weights in bfloat16 with CPU-offloaded fp32 master weights and AdamW states.
        self.cpu_offload_optimizer = bool(self.t_cfg.get("cpu_offload_optimizer", False))
        self.use_master_weights = False
        if self.cpu_offload_optimizer:
            if self.is_tpu or self.is_native_tpu:
                raise ValueError("cpu_offload_optimizer is only supported on CUDA/CPU backends.")
            if self.precision in ("bfloat16", "bf16"):
                self.model.to(dtype=torch.bfloat16)
            self.use_master_weights = True
            if self.is_master:
                print("  [Precision] CPU optimizer offload enabled: GPU weights in bfloat16, CPU master+AdamW in float32.")
        elif (self.is_tpu or self.is_native_tpu) and self.precision in ["bfloat16", "bf16"]:
            self.model.to(dtype=torch.float32)
            print("  [Precision] TPU model parameters kept in float32 (AdamW updates preserved; forward pass autocast to bfloat16).")

        # Re-tie weights after moving to device for PyTorch-XLA compatibility
        if hasattr(self.model, "tie_weights"):
            self.model.tie_weights()
        elif hasattr(getattr(self.model, "module", None), "tie_weights"):
            self.model.module.tie_weights()

        # Optional GSPMD FSDP parameter sharding across TPU chips (required for >700M models on 16 GiB v5e)
        if self.is_tpu and self.t_cfg.get("xla_fsdp", False):
            if not self.is_spmd or self.spmd_mesh is None:
                raise RuntimeError(
                    "xla_fsdp=True requires PyTorch/XLA SPMD mode (call torch_xla.runtime.use_spmd() before initializing "
                    "the trainer) so model weights are not silently replicated across TPU chips."
                )
            bs_cfg = int(self.t_cfg.get("batch_size", 16))
            if bs_cfg % self.world_size != 0:
                raise RuntimeError(
                    f"SPMD batch_size ({bs_cfg}) must be divisible by TPU world_size ({self.world_size})."
                )
            from .xla_utils import shard_model_fsdp_spmd
            sharded_count = shard_model_fsdp_spmd(self.model, self.spmd_mesh)
            if self.is_master:
                print(f"  [Sharding] PyTorch-XLA GSPMD FSDP sharded {sharded_count} parameter tensors across {self.world_size} chips.")

        # Multi-GPU wrapping: Prefer DDP over deprecated DataParallel
        if getattr(self, "is_ddp", False):
            # Allow unused parameters in DDP only when reliability head is frozen
            find_unused = (
                self.paradigm == "corosred"
                and not getattr(self, "is_unified", False)
                and str(self.phase).upper() in ["B", "C"]
            )
            self.model = nn.parallel.DistributedDataParallel(
                self.model,
                device_ids=None if self.is_native_tpu else [local_rank],
                find_unused_parameters=find_unused,
                gradient_as_bucket_view=True,
            )
            if self.is_master:
                print(f"  [Hardware] {self.device.type.upper()} DDP initialized across {self.world_size} processes.")
        elif getattr(self, "n_gpus", 1) > 1 and not self.is_tpu and self.device.type == "cuda":
            print("  [Hardware Notice] Multi-GPU detected without torchrun. For 1.8x-7x throughput scaling, launch with 'torchrun'. Falling back to DataParallel.")
            self.model = nn.DataParallel(self.model)

        # Select gradient checkpointing based on device VRAM and model dimension
        cuda_needs_chkpt = False
        if self.device.type == "cuda" and not self.is_tpu:
            cuda_gb = 0.0
            try:
                cuda_gb = torch.cuda.get_device_properties(self.device).total_memory / (1024 ** 3)
            except Exception:
                pass
            if (cuda_gb > 0 and cuda_gb <= 16.0) or (self.m_cfg.get("d_model", 512) >= 1024):
                cuda_needs_chkpt = True

        # Enable checkpointing on TPU for large models, MoE models, or large batches
        tpu_needs_chkpt = self.is_tpu and (
            self.m_cfg.get("d_model", 512) >= 1024
            or self.m_cfg.get("moe_num_experts", 0) > 0
            or self.t_cfg.get("batch_size", 32) > 128
        )
        checkpoint_policy = self.t_cfg.get("gradient_checkpointing", "auto")
        if checkpoint_policy not in (True, False, "auto"):
            raise ValueError("gradient_checkpointing must be true, false or auto")
        auto_chkpt = (tpu_needs_chkpt or cuda_needs_chkpt or self.m_cfg.get("use_grad_checkpoint", False)) if checkpoint_policy == "auto" else checkpoint_policy
        backbone = getattr(self.model, "module", self.model)
        if hasattr(backbone, "use_grad_checkpoint"):
            backbone.use_grad_checkpoint = bool(auto_chkpt)
        if auto_chkpt:
            print("  [Memory] PyTorch Gradient Checkpointing Enabled.")


        # torch.compile integration (fusing RMSNorm, SwiGLU, and RoPE)
        if self.t_cfg.get("compile", False) and hasattr(torch, "compile") and self.device.type == "cuda":
            # Default to "default" instead of "reduce-overhead" to avoid static CUDA Graph buffer
            # aliasing crashes when self-conditioned diffusion invokes the model multiple times per step.
            mode = self.t_cfg.get("compile_mode", "default")
            try:
                self.model = torch.compile(self.model, mode=mode)
                print(f"  [Compiler] torch.compile enabled (mode={mode}).")
            except Exception as e:
                print(f"  [Compiler] torch.compile skipped: {e}")

        self.max_steps = int(self.t_cfg.get("max_steps", 5000))
        self.max_lr = float(self.t_cfg.get("max_lr", 3e-4))
        self.min_lr = float(self.t_cfg.get("min_lr", 3e-5))
        self.warmup_steps = int(self.t_cfg.get("warmup_steps", 100))
        self.weight_decay = float(self.t_cfg.get("weight_decay", 0.1))
        self.grad_clip = float(self.t_cfg.get("grad_clip", 1.0))

        if self.paradigm == "corosred":
            if getattr(self, "is_unified", False):
                self.schedule = COROSredSchedule(
                    max_steps=self.max_steps,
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
                default_cadence = int(self.crsr_cfg.get("default_cadence", self.t_cfg.get("default_cadence", 25 if self.is_tpu else 1)))
                cadence = int(self.crsr_cfg.get("cadence", self.t_cfg.get("cadence", default_cadence)) or default_cadence)
                self.metric_tracker = DynamicMetricTracker(
                    trust_region=float(self.crsr_cfg.get("trust_region", 0.20)),
                    rebalance_temp=float(self.crsr_cfg.get("rebalance_temp", 0.25)),
                    cadence=cadence,
                )
                self.routing_cache = RoutingMaskCache(
                    refresh_every_steps=int(self.crsr_cfg.get("routing_cache_steps", 50)),
                    k_targeted_ratio=float(self.crsr_cfg.get("k_targeted_ratio", 0.70)),
                )
                self.adaptive_rebalance = bool(self.crsr_cfg.get("adaptive_rebalance", False))
                self.causal_ratio = float(self.crsr_cfg.get("causal_ratio", 0.60))
                self.dual_monitor = None
                if self.is_master:
                    print(
                        f"  [COROSred Unified] Initialized continuous multi-objective loop: "
                        f"alpha=[{self.schedule.alpha_max:.2f}->{self.schedule.alpha_min:.2f} floor], "
                        f"beta=[{self.schedule.beta_min:.2f}->{self.schedule.beta_max:.2f}], "
                        f"gamma_max={self.schedule.gamma_max:.2f}, hold={self.schedule.hold_fraction*100:.0f}%, "
                        f"adaptive_rebalance={self.adaptive_rebalance}."
                    )

        # Separate parameters into decayed and non-decayed groups:
        # Standard transformer optimization applies 0 weight decay to 1D parameters (biases, layer norms, RMS norms)
        # and embedding lookup tables to avoid regularizing scale/shift parameters.
        self.param_to_master = []
        decay_params = []
        no_decay_params = []
        # In PyTorch, named_parameters() does not deduplicate if tensors are on separate memory addresses.
        # Track seen parameter object IDs to strictly prevent tied embeddings from being placed in both groups.
        seen_param_ids = set()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param_id = id(param)
                if param_id in seen_param_ids:
                    continue
                seen_param_ids.add(param_id)

                if self.use_master_weights:
                    # Allocate fp32 master parameter copy (on CPU when offloading) to prevent bf16 underflow.
                    target_device = torch.device("cpu") if self.cpu_offload_optimizer else param.device
                    mp = param.detach().to(device=target_device, dtype=torch.float32).clone().requires_grad_(True)
                    self.param_to_master.append((param, mp))
                    target_param = mp
                else:
                    target_param = param

                if param.ndim == 1 or "embed" in name:
                    no_decay_params.append(target_param)
                else:
                    decay_params.append(target_param)

        self.master_params = [mp for _, mp in self.param_to_master] if self.use_master_weights else None

        # Fused AdamW merges kernel operations for faster gradient updates on CUDA
        use_fused = (self.device.type == "cuda") and (not self.cpu_offload_optimizer) and (
            "fused" in inspect.signature(torch.optim.AdamW).parameters
        )
        opt_kwargs = {
            "lr": self.max_lr,
            "betas": (0.9, 0.95),
            "eps": 1e-8,
        }
        if use_fused:
            opt_kwargs["fused"] = True

        optimizer_class = torch.optim.AdamW
        if self.t_cfg.get("cautious_optimizer", False):
            from .cautious_optimizer import CautiousAdamW
            optimizer_class = CautiousAdamW
            opt_kwargs.pop("fused", None)
        elif self.is_tpu and self.t_cfg.get("xla_dynamic_optimizer", False):
            from .xla_optimizer import XLAAdamW
            optimizer_class = XLAAdamW
            if self.is_spmd and self.t_cfg.get("xla_fsdp", False):
                opt_kwargs["spmd_mesh"] = self.spmd_mesh
                opt_kwargs["fsdp_sharded"] = True
        self.optimizer = optimizer_class(
            [
                {"params": decay_params, "weight_decay": self.weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            **opt_kwargs
        )

        # Quantize LR updates to cadence (defaults to default_cadence: 25 on TPU, 1 on CUDA/CPU)
        default_lr_cadence = int(self.t_cfg.get("default_cadence", 25 if self.is_tpu else 1))
        lr_cadence = int(self.t_cfg.get("lr_cadence", default_lr_cadence) or default_lr_cadence)
        self.scheduler = WarmupCosineLR(
            self.optimizer,
            warmup_steps=self.warmup_steps,
            max_steps=self.max_steps,
            min_lr=self.min_lr,
            update_cadence=lr_cadence
        )

        # Autocast AMP precision
        if self.is_tpu or self.is_native_tpu:
            # Enable hardware bfloat16 autocast on TPU to utilize systolic MXU arrays
            # while parameters in HBM remain in float32 for unadulterated AdamW updates.
            self.use_amp = (self.precision in ["fp16", "bf16", "bfloat16"])
            self.amp_device = self.device.type
            self.amp_dtype = torch.bfloat16
        else:
            self.use_amp = (self.precision in ["fp16", "bf16"]) and (self.device.type in ["cuda", "mps"])
            self.amp_device = self.device.type
            self.amp_dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16

        # Modern GradScaler API for FP16 training on CUDA
        self.use_scaler = (self.precision == "fp16") and (self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda") if self.use_scaler else None

        # Pre-sampled device-resident Beta(1.5, 1.5) buffer to eliminate per-microbatch host RNG & PCIe syncs
        if self.paradigm in ["mdlm", "undlm"]:
            self.beta_buffer_size = 1_000_000
            beta_np = sample_beta_timesteps(self.beta_buffer_size)
            # Retain float32 precision across all backends (MLX, CUDA, TPU) for exact masking probabilities
            self.beta_buffer = torch.from_numpy(beta_np).to(device=self.device, dtype=torch.float32)
            self.beta_counter = torch.zeros((), dtype=torch.int64, device=self.device)
            self.beta_idx = 0

        # Checkpoint thread primitives to eliminate torn async saves and filesystem race conditions
        self._save_lock = threading.Lock()
        self._save_thread = None

        self.global_step = 0

    def _sample_beta_timesteps(self, bs: int) -> torch.Tensor:
        """
        Fetches bs timesteps. On TPU, indexes device-resident Beta(1.5, 1.5) buffer
        with device-computed indices to ensure static XLA shapes and exact Beta distribution.
        """
        if self.is_tpu:
            # Device-computed tensor index: static shape (bs,), zero dynamic slice recompilations in XLA
            idx = (self.beta_counter + torch.arange(bs, device=self.device, dtype=torch.int64)) % self.beta_buffer_size
            self.beta_counter = (self.beta_counter + bs) % self.beta_buffer_size
            return self.beta_buffer[idx]

        if self.beta_idx + bs > self.beta_buffer_size:
            self.beta_idx = 0
        start = self.beta_idx
        self.beta_idx += bs
        return self.beta_buffer[start : start + bs]

    def save_checkpoint(self, path: str | Path, sync: bool = False):
        from .checkpoint import atomic_write, host_rng_state, tokenizer_signature, FORMAT_VERSION
        import copy

        if self.is_native_tpu:
            from telos.tpu import synchronize
            synchronize()

        def cpu_copy(value, *, cast_bf16: bool = False):
            if isinstance(value, torch.Tensor):
                t = value.detach()
                if cast_bf16 and t.is_floating_point() and t.dtype != torch.bfloat16:
                    t = t.to(dtype=torch.bfloat16)
                # .cpu() on non-CPU tensors already allocates a fresh host buffer; avoid doubling peak RAM via .clone()
                return t.cpu() if t.device.type != "cpu" else t.clone()
            if isinstance(value, dict):
                return {k: cpu_copy(v, cast_bf16=cast_bf16) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return type(value)(cpu_copy(v, cast_bf16=cast_bf16) for v in value)
            return copy.deepcopy(value)

        raw_model = getattr(self.model, "_orig_mod", self.model)
        raw_model = getattr(raw_model, "module", raw_model)
        opt_state_dict = self.optimizer.state_dict()
        opt_save_dtype = str(self.c_cfg.get("optimizer_state_dtype", "fp32")).lower()
        cast_opt_bf16 = opt_save_dtype in ("bf16", "bfloat16")

        if self.is_tpu:
            import torch_xla.core.xla_model as xm
            if cast_opt_bf16:
                # Batch on-device BF16 downcast into a single XLA mark_step before D2H copy
                opt_state_dict = {
                    "param_groups": copy.deepcopy(opt_state_dict.get("param_groups", [])),
                    "state": {
                        pid: {
                            k: (v.detach().to(dtype=torch.bfloat16) if (k != "step" and isinstance(v, torch.Tensor) and v.is_floating_point() and v.dtype != torch.bfloat16) else v)
                            for k, v in p_state.items()
                        }
                        if isinstance(p_state, dict) else p_state
                        for pid, p_state in opt_state_dict.get("state", {}).items()
                    },
                }
            xm.mark_step()
            cpu_opt_state_dict = cpu_copy(opt_state_dict)
        elif cast_opt_bf16:
            # On CUDA/CPU, downcast each optimizer tensor on-device immediately before moving to host RAM
            cpu_opt_state_dict = {
                "param_groups": copy.deepcopy(opt_state_dict.get("param_groups", [])),
                "state": {
                    pid: {
                        k: cpu_copy(v, cast_bf16=(k != "step"))
                        for k, v in p_state.items()
                    }
                    if isinstance(p_state, dict) else copy.deepcopy(p_state)
                    for pid, p_state in opt_state_dict.get("state", {}).items()
                },
            }
        else:
            cpu_opt_state_dict = cpu_copy(opt_state_dict)

        cpu_model_state = cpu_copy(raw_model.state_dict())
        saved_master_params = None
        if self.use_master_weights:
            if self.cpu_offload_optimizer:
                # Store exact fp32 master weights directly in model_state_dict to keep cross-backend parity and ~18 GB size.
                id_to_master = {id(p): mp for p, mp in self.param_to_master}
                for name, p in raw_model.named_parameters():
                    mp = id_to_master.get(id(p))
                    if mp is not None and name in cpu_model_state:
                        cpu_model_state[name] = mp.detach().to(device="cpu", dtype=torch.float32).clone()
            else:
                saved_master_params = cpu_copy([mp for _, mp in self.param_to_master])

        state = {
            "resume_format": FORMAT_VERSION,
            "backend": f"pytorch:{self.device.type}",
            "world_size": self.world_size,
            "cuda_devices": getattr(self, "n_gpus", 0) if self.device.type == "cuda" else 0,
            "precision": self.precision,
            "global_step": self.global_step,
            "model_state_dict": cpu_model_state,
            "optimizer_state_dict": cpu_opt_state_dict,
            "optimizer_state_dtype": opt_save_dtype,
            "scheduler_state_dict": cpu_copy(self.scheduler.state_dict()),
            "master_params": saved_master_params,
            "scaler": cpu_copy(self.scaler.state_dict()) if self.scaler is not None else None,
            "config": copy.deepcopy(self.cfg),
            "dataset": copy.deepcopy(getattr(self, "_dataset_signature", None)),
            "tokenizer": tokenizer_signature(self.cfg),
            "next_row": getattr(self, "_next_row", None),
            "shard_cursor": copy.deepcopy(getattr(self, "_shard_cursor", None)),
            "host_rng": host_rng_state(),
            "torch_rng": torch.get_rng_state().clone(),
            "cuda_rng": [t.clone() for t in torch.cuda.get_rng_state_all()] if self.device.type == "cuda" else None,
            "beta_idx": getattr(self, "beta_idx", None),
            "beta_buffer": cpu_copy(getattr(self, "beta_buffer", None)),
            "beta_counter": cpu_copy(getattr(self, "beta_counter", None)),
            "metric_tracker": copy.deepcopy(vars(self.metric_tracker)) if hasattr(self, "metric_tracker") else None,
            "routing_masks": cpu_copy(list(self.routing_cache.cached_masks)) if hasattr(self, "routing_cache") else None,
            "routing_refresh": self.routing_cache.last_refresh_step if hasattr(self, "routing_cache") else None,
            "head_ready": self.schedule.head_ready_override if hasattr(self, "schedule") else None,
            "monitor_history": copy.deepcopy(self.dual_monitor.history) if getattr(self, "dual_monitor", None) is not None else None,
        }
        if self.is_tpu:
            state["xla_rng"] = xm.get_rng_state(self.device)
        state["rank"] = self.rank
        state["step_rng"] = self.is_tpu or self.is_native_tpu
        # Checkpoint errors propagate to the caller; atomic replacement preserves
        # the last good checkpoint even if serialization or disk writes fail.
        from telos.posttrain.resume import rank_path
        atomic_write(rank_path(path, self.rank), lambda temporary: torch.save(state, temporary))

    def load_checkpoint(self, path: str | Path, *, cross_backend: bool = False):
        from .checkpoint import read_resume, validate_resume
        from telos.posttrain.resume import rank_path
        self._cross_backend_resume = bool(cross_backend)
        ckpt_target = Path(path) if (cross_backend and Path(path).exists()) else rank_path(path, self.rank)
        checkpoint = read_resume(ckpt_target)
        validate_resume(checkpoint, self.cfg, f"pytorch:{self.device.type}", cross_backend=cross_backend)
        if not cross_backend:
            if self.is_tpu and self.paradigm != "ar" and not checkpoint.get("step_rng", False):
                raise ValueError("Stochastic XLA resume requires a checkpoint using step-indexed RNG")
            if self.device.type == "cuda" and checkpoint.get("cuda_devices", getattr(self, "n_gpus", 0)) != getattr(self, "n_gpus", 0):
                raise ValueError("Resume requires the original visible CUDA device topology")
            if checkpoint["precision"] != self.precision:
                raise ValueError("Resume precision differs from the saved training run")
            if checkpoint.get("world_size", 1) != self.world_size or checkpoint.get("rank", 0) != self.rank:
                raise ValueError("Resume requires the original world size and rank")
        raw_model = getattr(self.model, "_orig_mod", self.model)
        raw_model = getattr(raw_model, "module", raw_model)
        raw_model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        # Restore master params before releasing model_state_dict to minimize host RAM spikes on CPU offload.
        if self.use_master_weights:
            masters = checkpoint.pop("master_params", None)
            if masters is None:
                if not (cross_backend or self.cpu_offload_optimizer):
                    raise ValueError("Checkpoint is missing fp32 master weights")
                id_to_name = {}
                for name, p in raw_model.named_parameters():
                    if id(p) not in id_to_name:
                        id_to_name[id(p)] = name
                saved_sd = checkpoint["model_state_dict"]
                with torch.no_grad():
                    for param, master in self.param_to_master:
                        src = saved_sd.get(id_to_name.get(id(param), ""), param)
                        master.copy_(src.detach().to(device=master.device, dtype=torch.float32))
            elif len(masters) != len(self.param_to_master):
                raise ValueError("Checkpoint is missing fp32 master weights")
            else:
                with torch.no_grad():
                    for (_, master), saved_master in zip(self.param_to_master, masters):
                        master.copy_(saved_master.to(master.device))
        checkpoint.pop("model_state_dict", None)
        # On TPU SPMD FSDP, materialize sharded weights immediately so replicated weight buffers are freed
        # from 16 GiB HBM before optimizer states are loaded onto device.
        if self.is_tpu and self.is_spmd and self.t_cfg.get("xla_fsdp", False):
            import torch_xla.core.xla_model as xm
            from .xla_utils import shard_model_fsdp_spmd
            shard_model_fsdp_spmd(raw_model, self.spmd_mesh)
            xm.mark_step()
        # Preserve destination optimizer backend flags (e.g. CUDA fused=True -> TPU XLAAdamW fused=False)
        backend_opt_keys = ("fused", "foreach", "capturable", "differentiable")
        target_group_flags = [
            {k: g.get(k, False) for k in backend_opt_keys}
            for g in self.optimizer.param_groups
        ]
        self.optimizer.load_state_dict(checkpoint.pop("optimizer_state_dict"))
        if cross_backend or self.is_tpu:
            for g, flags in zip(self.optimizer.param_groups, target_group_flags):
                for k, v in flags.items():
                    if k in g or v:
                        g[k] = False if self.is_tpu else v
        # Upcast any bf16-compressed optimizer states back to their parameter dtype and align step tensor device
        opt_uses_fused = any(bool(g.get("fused", False)) for g in self.optimizer.param_groups)
        for param, p_state in self.optimizer.state.items():
            if isinstance(p_state, dict):
                for k, v in p_state.items():
                    if k == "step" and isinstance(v, torch.Tensor):
                        if opt_uses_fused and v.device != param.device:
                            p_state[k] = v.to(device=param.device)
                        elif not opt_uses_fused and (self.is_tpu or self.is_native_tpu) and v.device.type != "cpu":
                            p_state[k] = v.cpu()
                    elif k != "step" and isinstance(v, torch.Tensor) and v.is_floating_point() and (v.dtype != param.dtype or v.device != param.device):
                        p_state[k] = v.to(device=param.device, dtype=param.dtype)
        # Materialize FSDP-sharded optimizer states immediately so unsharded/BF16 temporary buffers are freed from HBM
        if self.is_tpu and self.is_spmd and self.t_cfg.get("xla_fsdp", False):
            import torch_xla.core.xla_model as xm
            from .xla_utils import shard_optimizer_state_fsdp_spmd
            shard_optimizer_state_fsdp_spmd(self.optimizer, self.spmd_mesh)
            xm.mark_step()
        target_lr_cadence = getattr(self.scheduler, "update_cadence", None)
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if cross_backend:
            if hasattr(self.scheduler, "max_steps"):
                self.scheduler.max_steps = self.max_steps
            if target_lr_cadence is not None and hasattr(self.scheduler, "update_cadence"):
                self.scheduler.update_cadence = target_lr_cadence
        if self.scaler is not None and checkpoint.get("scaler") is not None:
            self.scaler.load_state_dict(checkpoint["scaler"])
        self.global_step = checkpoint["global_step"]
        for name in ("beta_idx", "beta_buffer", "beta_counter"):
            value = checkpoint[name]
            if value is not None:
                setattr(self, name, value.to(self.device) if isinstance(value, torch.Tensor) else value)
        if checkpoint["metric_tracker"] is not None:
            vars(self.metric_tracker).update(checkpoint["metric_tracker"])
            from collections import deque
            self.routing_cache.cached_masks = deque(v.to(self.device) for v in checkpoint["routing_masks"])
            self.routing_cache.last_refresh_step = checkpoint["routing_refresh"]
            self.schedule.head_ready_override = checkpoint["head_ready"]
        # Release heavy tensor dicts from _resume_state (train() only needs metadata/cursors/RNG)
        checkpoint.pop("model_state_dict", None)
        checkpoint.pop("optimizer_state_dict", None)
        checkpoint.pop("master_params", None)
        self._resume_state = checkpoint
        import gc
        gc.collect()

    def _execute_microbatch(self, batch_seqs, compute_metrics: bool = False):
        """Executes a single microbatch and returns loss and metrics."""
        loss = None
        metrics = None

        if self.paradigm == "ar":
            raw_model = getattr(self.model, "_orig_mod", self.model)
            raw_model = getattr(raw_model, "module", raw_model)
            has_mtp = getattr(raw_model, "mtp", None) is not None
            if self.t_cfg.get("fused_vocab_loss", False):
                chunk_axis = str(self.t_cfg.get("fused_vocab_chunk_axis", "vocab"))
                chunk_size = int(self.t_cfg.get("fused_vocab_chunk_size", 512 if chunk_axis == "token" else 256))
                out = self.model(batch_seqs, mask_override=True, next_token_only=True,
                                 loss_targets=batch_seqs[:, 1:],
                                 vocab_chunk_size=chunk_size,
                                 vocab_chunk_axis=chunk_axis,
                                 return_mtp_loss=has_mtp)
                if has_mtp:
                    token_losses, mtp_loss = out
                else:
                    token_losses, mtp_loss = out, None
                ce_loss = token_losses.mean()
                loss = ce_loss
                metrics = {"loss": loss, "unweighted_ce": ce_loss}
                if mtp_loss is not None:
                    loss = loss + mtp_loss
                    metrics["mtp_loss"] = mtp_loss
                aux_loss = raw_model.collect_aux_loss() if hasattr(raw_model, "collect_aux_loss") else None
                if aux_loss is not None:
                    loss = loss + aux_loss
                    metrics["aux_loss"] = aux_loss
                metrics["loss"] = loss
                return loss, metrics
            out = self.model(batch_seqs, mask_override=True, next_token_only=True, return_mtp_loss=has_mtp)
            if has_mtp:
                logits, mtp_loss = out
            else:
                logits, mtp_loss = out, None
            loss, metrics = ar_loss_fn_pytorch(logits, batch_seqs, special_token_lut=self.special_lut)
            if mtp_loss is not None:
                loss = loss + mtp_loss
                metrics["mtp_loss"] = mtp_loss
            aux_loss = raw_model.collect_aux_loss() if hasattr(raw_model, "collect_aux_loss") else None
            if aux_loss is not None:
                loss = loss + aux_loss
                metrics["aux_loss"] = aux_loss
            metrics["loss"] = loss

        elif self.paradigm == "mdlm":
            bs = batch_seqs.shape[0]
            t_vals = self._sample_beta_timesteps(bs)
            masked_ids, mask_pos, t_vals_out = apply_masking_pytorch(batch_seqs, t_vals, mask_token_id=1, special_token_lut=self.special_lut)
            loss, metrics = mdlm_loss_from_model_pytorch(self.model, masked_ids, batch_seqs, mask_pos, t_vals_out)

        elif self.paradigm == "undlm":
            bs = batch_seqs.shape[0]
            t_vals = self._sample_beta_timesteps(bs)
            noisy_ids, corrupt_mask, t_vals_out = apply_uniform_noise_pytorch(batch_seqs, t_vals, self.vocab_size, special_token_lut=self.special_lut)
            logits = self.model(noisy_ids, mask_override=False)
            loss, metrics = undlm_loss_pytorch(logits, batch_seqs, t_vals_out, special_token_lut=self.special_lut)

        elif self.paradigm == "corosred":
            if getattr(self, "is_unified", False):
                mask_token_id = self.m_cfg.get("mask_token_id", 1)
                mask_prob = float(self.crsr_cfg.get("mask_prob", 0.20))
                k_amb = int(self.crsr_cfg.get("k_amb", 5))

                # Fetch continuous schedule weights driven by step progress and empirical EMAs.
                # Defaults to 25 on TPU (to avoid XLA recompilations) and 1 on CUDA/CPU unless manually specified.
                default_sched_cadence = int(self.crsr_cfg.get("default_cadence", self.t_cfg.get("default_cadence", 25 if self.is_tpu else 1)))
                sched_cadence = int(self.crsr_cfg.get("sched_cadence", self.t_cfg.get("sched_cadence", default_sched_cadence)) or default_sched_cadence)
                sched_step = (self.global_step // sched_cadence) * sched_cadence if sched_cadence > 1 else self.global_step
                lrh_acc_ema = self.metric_tracker.lrh_acc_ema if hasattr(self, "metric_tracker") else None
                lrh_auc_ema = self.metric_tracker.lrh_auc_ema if hasattr(self, "metric_tracker") else None
                sched_w = self.schedule.get_weights(sched_step, lrh_acc_ema, lrh_auc_ema)

                loss, metrics = corosred_unified_step_pytorch(
                    self.model,
                    batch_seqs,
                    self.vocab_size,
                    schedule_weights=sched_w,
                    mask_token_id=mask_token_id,
                    mask_prob=mask_prob,
                    special_token_lut=self.special_lut,
                    k_amb=k_amb,
                    causal_ratio=getattr(self, "causal_ratio", 0.60),
                    routing_cache=getattr(self, "routing_cache", None),
                    metric_tracker=getattr(self, "metric_tracker", None),
                    adaptive_rebalance=getattr(self, "adaptive_rebalance", False),
                    compute_metrics=compute_metrics,
                )
            elif self.phase == "A":
                # Phase A: Causal Autoregressive backbone pretraining + detachable Learned Reliability Head
                k_amb = self.crsr_cfg.get("k_amb", 5)
                loss, metrics = crsr_phase_a_loss_fn_pytorch(self.model, batch_seqs, self.vocab_size, special_token_lut=self.special_lut, k_amb=k_amb)
            elif self.phase == "B":
                # Phase B: 15% Uniform Random Masking on clean ground-truth tokens (bidirectional infilling)
                mask_token_id = self.m_cfg.get("mask_token_id", 1)
                mask_prob = float(self.crsr_cfg.get("mask_prob", 0.15))
                loss, metrics = crsr_phase_b_loss_fn_pytorch(
                    self.model,
                    batch_seqs,
                    self.vocab_size,
                    mask_token_id=mask_token_id,
                    mask_prob=mask_prob
                )
            elif self.phase == "C":
                # Phase C: Self-Conditioned Model Drafts + Confidence Routing (70% low-confidence, 30% exploration)
                mask_token_id = self.m_cfg.get("mask_token_id", 1)
                mask_prob = float(self.crsr_cfg.get("mask_prob", 0.15))
                self_cond_prob = float(self.crsr_cfg.get("self_cond_prob", 0.5))
                loss, metrics = crsr_phase_b_self_conditioned_loss_fn_pytorch(
                    self.model,
                    batch_seqs,
                    self.vocab_size,
                    mask_token_id=mask_token_id,
                    mask_prob=mask_prob,
                    self_cond_prob=self_cond_prob
                )
            else:
                raise ValueError(f"Unknown COROSred phase: '{self.phase}'. Supported phases are 'A', 'B', 'C', or 'unified'.")

        return loss, metrics

    def _print_benchmark_report(self, steps: int, elapsed: float, latencies: list[float], bs: int, grad_accum: int):
        """Prints a publication-style benchmark report table and saves results to JSON."""
        if not self.is_master:
            return

        # In SPMD mode, batch size is already global across TPU mesh; avoid inflating tokens_processed by world_size
        world_mult = getattr(self, "world_size", 1) if not getattr(self, "is_spmd", False) else 1
        tokens_processed = steps * bs * grad_accum * self.seq_len * world_mult
        sps = steps / elapsed if elapsed > 0 else 0.0
        tps = tokens_processed / elapsed if elapsed > 0 else 0.0
        mean_lat = np.mean(latencies) if latencies else 0.0
        p50_lat = np.median(latencies) if latencies else 0.0
        p95_lat = np.percentile(latencies, 95) if latencies else 0.0

        device_desc = f"{self.device.type.upper()}"
        if getattr(self, "n_gpus", 1) > 1:
            device_desc += f" ({self.n_gpus} GPUs DataParallel)"
        elif self.is_tpu:
            device_desc += f" ({self.world_size} TPU Cores)"

        eff_batch = bs * grad_accum * world_mult

        print("\n" + "=" * 76)
        print("  TELOS UNIFIED BENCHMARK REPORT (PyTorch)")
        print("=" * 76)
        print(f"  Paradigm:             {self.paradigm.upper()}")
        print(f"  Hardware Target:      {device_desc}")
        print(f"  Precision:            {self.precision.upper()} (AMP: {self.use_amp})")
        print(f"  Batch Config:         batch_size={bs}, grad_accum={grad_accum}, seq_len={self.seq_len}")
        print(f"  Total Effective Batch: {eff_batch} sequences ({eff_batch * self.seq_len:,} tokens/step)")
        print("-" * 76)
        print(f"  Benchmark Duration:   {elapsed:.2f} seconds (limit: 300.0s / 5.0m)")
        print(f"  Steps Completed:      {steps:,}")
        print(f"  Tokens Processed:     {tokens_processed:,}")
        print(f"  Throughput:           {sps:.2f} steps/s  |  {tps:,.1f} tokens/s")
        print(f"  Latency per Step:     Mean: {mean_lat:.1f} ms  |  p50: {p50_lat:.1f} ms  |  p95: {p95_lat:.1f} ms")
        print("=" * 76 + "\n")

        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        bench_payload = {
            "paradigm": self.paradigm,
            "backend": "pytorch",
            "device": str(self.device),
            "precision": self.precision,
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
        report_file = log_dir / f"benchmark_{self.paradigm}_pytorch_{int(time.time())}.json"
        with open(report_file, "w", encoding="utf-8") as f:
            json.dump(bench_payload, f, indent=2)
        print(f"  Saved benchmark metrics to {report_file}\n")

    def train(
        self,
        resume_step: int = 0,
        benchmark: bool = False,
        benchmark_duration: float = 300.0,
        save_every_seconds: float | None = None,
        max_wall_seconds: float | None = None,
        on_checkpoint_saved=None,
        max_session_steps: int | None = None,
        log_every_step: bool = False,
    ):
        self.model.train()
        self.exited_early_for_wall_limit = False
        d_cfg = self.cfg.get("data", {})
        train_path = d_cfg.get("train_path", d_cfg.get("dataset_path", d_cfg.get("path", None)))
        use_synthetic = d_cfg.get("synthetic", False)

        if train_path is not None and not Path(train_path).exists():
            raise FileNotFoundError(f"Specified training data path not found: {train_path}")

        train_bin = Path(train_path) if train_path else Path("data/python_corpus.bin")
        if not train_bin.exists() and train_path is None:
            train_bin = Path("data/python_corpus_2.5b.bin")

        sharded_dataset = None
        dataset_matrix = None
        dtype = np.uint16
        if train_bin.exists() and not use_synthetic:
            if train_bin.is_dir():
                sharded_dataset = ShardedMemmapDataset(train_bin, seq_len=self.seq_len, vocab_size=self.vocab_size)
                dtype = sharded_dataset.shard_dtypes[0]
                d_cfg["train_path"] = str(train_bin.resolve())
                if self.is_master:
                    print(
                        f"  Loading multi-shard dataset from {train_bin} "
                        f"({sharded_dataset.num_shards} shards, {sharded_dataset.total_rows:,} sequences)..."
                    )
            else:
                if self.is_master:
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
            if self.is_master:
                print("  Notice: Using synthetic dataset stream...")
            dataset_matrix = np.random.RandomState(self.seed).randint(
                0, self.vocab_size, (10000, self.seq_len),
                dtype=np.int32 if self.vocab_size > 65536 else np.uint16)
        else:
            raise FileNotFoundError(
                f"No training data found at '{train_bin}'. Run 'telos dataprep' to generate token data, "
                "or pass '--synthetic' to train on synthetic random tokens."
            )

        # Initialize DualMetricMonitor on validation split for unified COROSred on single-node GPU/CPU
        if getattr(self, "is_unified", False) and self.is_master and not self.is_tpu and not (self.is_native_tpu and self.is_ddp):
            val_path = d_cfg.get("val_path", d_cfg.get("val_dataset_path", None))
            if val_path and Path(val_path).exists():
                try:
                    val_data = np.memmap(val_path, dtype=dtype, mode="r")
                    val_seqs = len(val_data) // self.seq_len
                    val_matrix = val_data[:val_seqs * self.seq_len].reshape(val_seqs, self.seq_len)
                    self.dual_monitor = DualMetricMonitor(val_matrix, self.vocab_size, self.seq_len, self.device)
                    if self.is_master:
                        print(f"  [Dual Monitor] Initialized on validation split ({val_seqs} sequences).")
                except Exception as e:
                    if self.is_master:
                        print(f"  Notice: Failed to initialize DualMetricMonitor ({e}).")
            if getattr(self, "dual_monitor", None) is None and dataset_matrix is not None and len(dataset_matrix) > 200:
                self.dual_monitor = DualMetricMonitor(dataset_matrix[-200:], self.vocab_size, self.seq_len, self.device)
                if self.is_master:
                    print("  [Dual Monitor] Initialized on tail 200 sequences of training corpus.")

        bs = int(self.t_cfg.get("batch_size", 16))
        grad_accum = int(self.t_cfg.get("gradient_accumulation", 1))
        local_step_seqs = bs * grad_accum
        world_mult = getattr(self, "world_size", 1) if not getattr(self, "is_spmd", False) else 1
        cluster_step_seqs = local_step_seqs * world_mult
        rank = getattr(self, "rank", 0) if not getattr(self, "is_spmd", False) else 0

        # Benchmark duration strictly capped at 300.0 seconds (5 minutes)
        max_bench_duration = min(float(benchmark_duration), 300.0)

        from .checkpoint import dataset_signature, validate_resume, restore_host_rng
        if sharded_dataset is not None:
            self._dataset_signature = {"train": sharded_dataset.signature()}
        else:
            self._dataset_signature = {"train": dataset_signature(dataset_matrix)}
        if getattr(self, "dual_monitor", None) is not None:
            self._dataset_signature["validation"] = dataset_signature(
                self.dual_monitor.probe_tensor.cpu().numpy())
        saved = getattr(self, "_resume_state", None)
        if resume_step and saved is None:
            raise ValueError("A step number alone cannot resume training; load a complete checkpoint first")
        if saved is not None:
            cross_backend = bool(getattr(self, "_cross_backend_resume", False))
            validate_resume(saved, self.cfg, f"pytorch:{self.device.type}", self._dataset_signature, cross_backend=cross_backend)
            if resume_step not in (0, saved["global_step"]):
                raise ValueError("Requested resume step differs from checkpoint")
            resume_step = saved["global_step"]
            restore_host_rng(saved["host_rng"])
            torch.set_rng_state(saved["torch_rng"])
            if not cross_backend:
                if saved["cuda_rng"] is not None:
                    torch.cuda.set_rng_state_all(saved["cuda_rng"])
                if self.is_tpu:
                    import torch_xla.core.xla_model as xm
                    xm.set_rng_state(saved["xla_rng"], self.device)
            if saved["monitor_history"] is not None and self.dual_monitor is not None:
                self.dual_monitor.history = saved["monitor_history"]
        n_rows = len(sharded_dataset) if sharded_dataset is not None else len(dataset_matrix)
        self.global_step = resume_step
        shard_idx = 0
        row_idx = 0
        if saved is not None:
            idx_ptr = saved["next_row"]
            saved_cursor = saved.get("shard_cursor")
            if sharded_dataset is not None:
                if isinstance(saved_cursor, dict) and "shard_idx" in saved_cursor and "row_idx" in saved_cursor:
                    shard_idx = int(saved_cursor["shard_idx"])
                    row_idx = int(saved_cursor["row_idx"])
                    idx_ptr = sharded_dataset.global_row_from_cursor(shard_idx, row_idx)
                elif idx_ptr is not None:
                    shard_idx, row_idx = sharded_dataset.cursor_from_global_row(idx_ptr)
                else:
                    raise ValueError("Checkpoint has no training data cursor")
            elif idx_ptr is None:
                raise ValueError("Checkpoint has no training data cursor")
        else:
            idx_ptr = (rank * local_step_seqs) % n_rows
            if sharded_dataset is not None:
                shard_idx, row_idx = sharded_dataset.cursor_from_global_row(idx_ptr)
        self._next_row = idx_ptr
        self._shard_cursor = {"shard_idx": shard_idx, "row_idx": row_idx} if sharded_dataset is not None else None

        ckpt_dir_name = f"checkpoints/{self.paradigm}"
        if self.paradigm == "corosred":
            if getattr(self, "is_unified", False):
                ckpt_dir_name += "/unified"
            else:
                ckpt_dir_name += f"/phase_{self.phase.lower()}"
        ckpt_dir = Path(self.c_cfg.get("checkpoint_dir", self.c_cfg.get("dir", ckpt_dir_name)))
        if self.is_master and not benchmark:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            print(f"  Checkpoint Directory: {ckpt_dir} (Paradigm: {self.paradigm.upper()})")
        elif self.is_master and benchmark:
            print(f"  [Benchmark Mode] Starting throughput benchmark (Maximum limit: {max_bench_duration:.0f}s)...")

        start_time = time.time()
        last_save_wall = start_time
        from .benchmark_timing import pytorch_benchmark_timer
        benchmark_timer = pytorch_benchmark_timer(self) if benchmark else None
        self.optimizer.zero_grad()
        if self.use_master_weights:
            self.model.zero_grad()

        # Eagerly materialize & FSDP-shard XLAAdamW state before step 1 so step 2 doesn't trigger a full recompile
        if self.is_tpu and hasattr(self.optimizer, "initialize_state"):
            if self.optimizer.initialize_state() > 0:
                import torch_xla.core.xla_model as xm
                xm.mark_step()

        end_step = (
            min(self.max_steps, resume_step + int(max_session_steps))
            if (max_session_steps is not None and max_session_steps > 0)
            else self.max_steps
        )

        # Dedicated copy stream with bounded reusable pinned host staging (single-file CUDA).
        prefetcher = None
        if sharded_dataset is None and self.device.type == "cuda" and self.t_cfg.get("prefetch", True):
            from .prefetch import CUDAPrefetcher
            prefetcher = CUDAPrefetcher(dataset_matrix, idx_ptr, local_step_seqs, self.seq_len,
                                       cluster_step_seqs, self.device, end_step - resume_step)

        # When marking XLA steps per microbatch, keep global_targets on CPU and transfer each
        # microbatch individually so constant slice offsets (i * bs) don't compile grad_accum distinct HLO graphs.
        xla_per_mb_transfer = bool(self.is_tpu and self.t_cfg.get("xla_mark_step_per_microbatch", False) and grad_accum > 1)
        batch_fetch_device = torch.device("cpu") if xla_per_mb_transfer else self.device

        try:
            for step in range(resume_step + 1, end_step + 1):
                step_t0 = time.time()
                if self.is_native_tpu:
                    # Reproduce the stochastic stream on resume without XLA RNG state.
                    torch.manual_seed(self.seed + step * self.world_size + self.rank)
                elif self.is_tpu and (self.paradigm != "ar" or float(self.m_cfg.get("dropout", 0.0)) > 0.0):
                    import torch_xla.core.xla_model as xm
                    # Stateless per-update seeding survives XLA graph retracing.
                    xm.set_rng_state(self.seed + step * max(1, self.world_size) + self.rank, self.device)
                if benchmark_timer is not None:
                    benchmark_timer.begin()

                if sharded_dataset is not None:
                    global_targets, _, _ = sharded_dataset.get_batch_pytorch(
                        shard_idx, row_idx, local_step_seqs, self.seq_len, batch_fetch_device, non_blocking=False
                    )
                    shard_idx, row_idx = sharded_dataset.advance_cursor(shard_idx, row_idx, cluster_step_seqs)
                    idx_ptr = sharded_dataset.global_row_from_cursor(shard_idx, row_idx)
                    self._next_row = idx_ptr
                    self._shard_cursor = {"shard_idx": shard_idx, "row_idx": row_idx}
                elif prefetcher is not None:
                    global_targets = prefetcher.get()
                    self._next_row = (self._next_row + cluster_step_seqs) % n_rows
                else:
                    global_targets, _ = get_global_targets_contiguous_pytorch(
                        dataset_matrix, idx_ptr, local_step_seqs, self.seq_len, batch_fetch_device, non_blocking=False
                    )
                    idx_ptr = (idx_ptr + cluster_step_seqs) % n_rows
                    self._next_row = (self._next_row + cluster_step_seqs) % n_rows
                # Periodically replenish routing cache only once confidence-routed masking is active (after hold phase)
                has_routing = getattr(self, "is_unified", False) and hasattr(self, "routing_cache")
                if has_routing and self.routing_cache.should_refresh(step):
                    sched_w_check = self.schedule.get_weights(step)
                    if sched_w_check.get("mask_blend", 0.0) > 0.0:
                        self.routing_cache.refresh(
                            self.model,
                            upcoming_seqs=global_targets.to(self.device) if xla_per_mb_transfer else global_targets,
                            current_step=step,
                            mask_prob=float(self.crsr_cfg.get("mask_prob", 0.15)),
                        )

                last_metrics = None
                steps_taken = step - resume_step
                is_log_step = (
                    log_every_step
                    or steps_taken <= 5
                    or (step <= 50 and step % 10 == 0)
                    or step % 25 == 0
                    or step == end_step
                    or (benchmark and step % 10 == 0)
                )
                default_metric_cadence = 25 if self.is_tpu else 1
                metric_cadence = int(self.crsr_cfg.get("cadence", self.t_cfg.get("cadence",
                    self.crsr_cfg.get("default_cadence", self.t_cfg.get("default_cadence", default_metric_cadence)))) or default_metric_cadence)
                metric_due = step == 1 or step % metric_cadence == 0

                xla_first_step_trace = self.is_tpu and self.is_master and (step == resume_step + 1)
                xla_step_t0 = time.time() if xla_first_step_trace else 0.0
                if xla_first_step_trace:
                    print(f"  [XLA Step {step}] Tracing/compiling microbatch 1/{grad_accum}...", flush=True)

                for i in range(grad_accum):
                    batch_seqs = global_targets[i * bs : (i + 1) * bs]
                    if xla_per_mb_transfer:
                        batch_seqs = batch_seqs.contiguous().to(self.device)

                    # In PyTorch-XLA SPMD mode, shard batch dimension across TPU chips so PJRT
                    # produces valid PjRtShardedData buffers and avoids ExecuteReplicated NULL pointer SIGSEGV.
                    if getattr(self, "is_spmd", False) and self.spmd_mesh is not None:
                        import torch_xla.distributed.spmd as xs
                        xs.mark_sharding(batch_seqs, self.spmd_mesh, ("data", None))

                    # CPU tracker updates historically happen on every microbatch.
                    eval_metrics = ((i == grad_accum - 1) and (is_log_step or metric_due)) or self.device.type == "cpu"
                    # DDP gradient accumulation optimization: disable all-reduce on non-final microbatches
                    sync_ctx = self.model.no_sync() if (getattr(self, "is_ddp", False) and i < grad_accum - 1) else nullcontext()
                    with sync_ctx:
                        if self.use_amp:
                            with torch.amp.autocast(device_type=getattr(self, "amp_device", self.device.type), dtype=self.amp_dtype):
                                loss, metrics = self._execute_microbatch(batch_seqs, compute_metrics=eval_metrics)
                        else:
                            loss, metrics = self._execute_microbatch(batch_seqs, compute_metrics=eval_metrics)

                        loss = loss / grad_accum
                        if self.use_scaler:
                            self.scaler.scale(loss).backward()
                        else:
                            loss.backward()
                    last_metrics = metrics
                    if self.is_tpu and self.t_cfg.get("xla_mark_step_per_microbatch", False) and i < grad_accum - 1:
                        import torch_xla.core.xla_model as xm
                        xm.mark_step()
                        if xla_first_step_trace:
                            print(f"  [XLA Step {step}] Microbatch {i + 1}/{grad_accum} marked ({time.time() - xla_step_t0:.1f}s)", flush=True)

                default_cadence = int(self.crsr_cfg.get("default_cadence", self.t_cfg.get("default_cadence", 25 if self.is_tpu else 1)))
                cadence = int(self.crsr_cfg.get("cadence", self.t_cfg.get("cadence", default_cadence)) or default_cadence)
                pre_reduced_lrh = None

                if self.use_scaler:
                    self.scaler.unscale_(self.optimizer)
                    if self.grad_clip > 0:
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                elif self.is_tpu:
                    import torch_xla.core.xla_model as xm
                    # Copy gradients from bfloat16 model parameters to float32 master parameters
                    if self.use_master_weights:
                        for p, mp in self.param_to_master:
                            if p.grad is not None:
                                mp.grad = p.grad.float()

                    # In SPMD mode, xs.mark_sharding on the batch automatically triggers the partitioner all-reduce.
                    if not getattr(self, "is_spmd", False):
                        xm.reduce_gradients(self.optimizer)
                    if self.grad_clip > 0:
                        target_params = self.master_params if self.use_master_weights else self.model.parameters()
                        nn.utils.clip_grad_norm_(target_params, self.grad_clip)
                    # Call self.optimizer.step() directly: xm.optimizer_step() would redundantly invoke
                    # reduce_gradients() a second time, multiplying gradients by 1/(world_size^2) (1/64x on 8 cores).
                    self.optimizer.step()

                    # Synchronize updated float32 master weights back to bfloat16 model parameters
                    if self.use_master_weights:
                        for p, mp in self.param_to_master:
                            p.data.copy_(mp.data.to(p.dtype))

                    # Queue COROSred metric all-reduce before mark_step so it fuses into the step HLO graph.
                    if getattr(self, "is_unified", False) and (step % cadence == 0 or step == 1) and last_metrics is not None:
                        raw_auc = last_metrics.get("lrh_bal_acc", last_metrics.get("lrh_auc", None))
                        raw_acc = last_metrics.get("lrh_acc", None)
                        if isinstance(raw_auc, torch.Tensor):
                            auc_t = raw_auc.detach().clone()
                            acc_t = raw_acc.detach().clone() if isinstance(raw_acc, torch.Tensor) else None
                            world_size = xm.xworld_size() if hasattr(xm, "xworld_size") else getattr(self, "world_size", 1)
                            if world_size > 1:
                                reduce_op = getattr(xm, "REDUCE_SUM", "sum")
                                tensors_to_reduce = [auc_t] + ([acc_t] if acc_t is not None else [])
                                reduced = xm.all_reduce(reduce_op, tensors_to_reduce, scale=1.0 / float(world_size))
                                auc_t = reduced[0]
                                if acc_t is not None:
                                    acc_t = reduced[1]
                            pre_reduced_lrh = (auc_t, acc_t)

                    if xla_first_step_trace:
                        print(f"  [XLA Step {step}] Final microbatch + optimizer queued ({time.time() - xla_step_t0:.1f}s); executing mark_step...", flush=True)
                    xm.mark_step()
                    if xla_first_step_trace:
                        print(f"  [XLA Step {step}] Optimizer mark_step complete ({time.time() - xla_step_t0:.1f}s)", flush=True)

                else:
                    if self.use_master_weights:
                        target_masters = [mp for _, mp in self.param_to_master]
                        for p, mp in self.param_to_master:
                            if p.grad is not None:
                                mp.grad = p.grad.detach().to(device=mp.device, dtype=torch.float32)
                                if self.cpu_offload_optimizer:
                                    p.grad = None
                        if self.grad_clip > 0:
                            nn.utils.clip_grad_norm_(target_masters, self.grad_clip)
                        self.optimizer.step()
                        with torch.no_grad():
                            for p, mp in self.param_to_master:
                                p.data.copy_(mp.data.to(device=p.device, dtype=p.dtype))
                    else:
                        if self.grad_clip > 0:
                            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                        self.optimizer.step()

                self.optimizer.zero_grad(set_to_none=self.cpu_offload_optimizer)
                if self.use_master_weights:
                    self.model.zero_grad(set_to_none=self.cpu_offload_optimizer)
                if self.device.type == "cuda" and self.is_master and (step - resume_step) <= 2:
                    peak_gb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
                    print(f"  [CUDA VRAM Step {step}] Peak allocated: {peak_gb:.2f} GiB", flush=True)
                self.scheduler.step()
                self.global_step = step

                # Synchronized cadence all-reduce of LRH AUC / balanced accuracy across all 8 replicas.
                # Executed synchronously by ALL ranks outside `if self.is_master` to ensure 100% identical schedule EMAs.
                if getattr(self, "is_unified", False) and (step % cadence == 0 or step == 1) and last_metrics is not None:
                    raw_auc = last_metrics.get("lrh_bal_acc", last_metrics.get("lrh_auc", None))
                    raw_acc = last_metrics.get("lrh_acc", None)
                    if raw_auc is not None:
                        if pre_reduced_lrh is not None:
                            auc_t, acc_t = pre_reduced_lrh
                            auc_val = float(auc_t.cpu().item())
                            acc_val = float(acc_t.cpu().item()) if acc_t is not None else auc_val
                        elif isinstance(raw_auc, torch.Tensor):
                            auc_t = raw_auc.detach().clone()
                            acc_t = raw_acc.detach().clone() if isinstance(raw_acc, torch.Tensor) else None
                            if getattr(self, "is_ddp", False):
                                import torch.distributed as dist
                                dist.all_reduce(auc_t, op=dist.ReduceOp.SUM)
                                auc_t /= dist.get_world_size()
                                if acc_t is not None:
                                    dist.all_reduce(acc_t, op=dist.ReduceOp.SUM)
                                    acc_t /= dist.get_world_size()

                            auc_val = float(auc_t.cpu().item())
                            acc_val = float(acc_t.cpu().item()) if acc_t is not None else auc_val
                        else:
                            auc_val = float(raw_auc)
                            acc_val = float(raw_acc) if raw_acc is not None else auc_val

                        # Update local metric tracker on ALL replicas with identical cluster-wide reduced scalar
                        if getattr(self, "metric_tracker", None) is not None:
                            self.metric_tracker.update_lrh(acc=acc_val, auc=auc_val, cadence=cadence)

                cleanup_cadence = int(self.t_cfg.get("xla_cleanup_every", 0))
                if self.is_tpu and cleanup_cadence > 0 and step % cleanup_cadence == 0:
                    import gc
                    gc.collect()
                    try:
                        import ctypes
                        ctypes.CDLL("libc.so.6").malloc_trim(0)
                    except Exception:
                        pass

                if benchmark_timer is not None:
                    benchmark_timer.end()
                    if benchmark_timer.steps and benchmark_timer.elapsed >= max_bench_duration:
                        self._print_benchmark_report(benchmark_timer.steps, benchmark_timer.elapsed,
                                                     benchmark_timer.latencies, bs, grad_accum)
                        return

                if self.is_native_tpu and is_log_step and benchmark_timer is None:
                    from telos.tpu import synchronize
                    synchronize()
                if self.is_master and is_log_step:
                    lr = self.scheduler.get_last_lr()[0]
                    now_log = time.time()
                    elapsed = now_log - start_time
                    step_dt = max(now_log - step_t0, 1e-6)
                    sps = steps_taken / elapsed if elapsed > 0 else 0
                    world_mult = getattr(self, "world_size", 1) if not getattr(self, "is_spmd", False) else 1
                    step_tokens = bs * grad_accum * self.seq_len * world_mult
                    tps = sps * step_tokens
                    step_tps = step_tokens / step_dt

                    l_val = float(last_metrics['loss'].detach().cpu().item()) if last_metrics and 'loss' in last_metrics else 0.0
                    ce_val = float(last_metrics['unweighted_ce'].detach().cpu().item()) if last_metrics and 'unweighted_ce' in last_metrics else 0.0
                    self.last_logged_loss = l_val
                    if self.t_cfg.get("fail_on_nonfinite_loss", False) and (not math.isfinite(l_val) or not math.isfinite(ce_val)):
                        raise RuntimeError(f"Training aborted at step {step}: non-finite loss (loss={l_val}, ce={ce_val})")

                    if getattr(self, "is_unified", False) and last_metrics and "causal_ce" in last_metrics:
                        c_ce = float(last_metrics["causal_ce"].detach().cpu().item())
                        i_ce = float(last_metrics["infill_ce"].detach().cpu().item())
                        a_w = float(last_metrics.get("alpha", 0.0))
                        b_w = float(last_metrics.get("beta", 0.0))
                        g_w = float(last_metrics.get("gamma", 0.0))
                        raw_acc = last_metrics.get("lrh_acc", 0.0)
                        tracker = getattr(self, "metric_tracker", None)
                        l_acc = tracker.lrh_acc_ema if tracker and tracker.lrh_acc_ema is not None else (float(raw_acc.detach().cpu().item()) if isinstance(raw_acc, torch.Tensor) else float(raw_acc))
                        raw_auc = last_metrics.get("lrh_bal_acc", last_metrics.get("lrh_auc", 0.0))
                        l_auc = tracker.lrh_auc_ema if tracker and tracker.lrh_auc_ema is not None else (float(raw_auc.detach().cpu().item()) if isinstance(raw_auc, torch.Tensor) else float(raw_auc))

                        log_msg = (
                            f"  [COROSRED-UNIFIED] Step {step:>6d}/{self.max_steps} | Loss: {l_val:>6.4f} | "
                            f"C-CE: {c_ce:>5.3f} | I-CE: {i_ce:>5.3f} | "
                            f"α={a_w:.2f} β={b_w:.2f} γ={g_w:.2f} | Acc={l_acc:.2f} AUC={l_auc:.2f} | "
                            f"{step_dt:>5.2f}s/st | {step_tps:>9,.0f} tok/s (avg {tps:,.0f})"
                        )
                    else:
                        log_msg = (
                            f"  [{self.paradigm.upper()}] Step {step:>6d}/{self.max_steps} | Loss: {l_val:>6.4f} | "
                            f"CE: {ce_val:>5.3f} | LR: {lr:.2e} | {step_dt:>5.2f}s/st | {step_tps:>9,.0f} tok/s (avg {tps:,.0f})"
                        )

                    if not benchmark:
                        eta_mins = (end_step - step) / sps / 60.0 if sps > 0 else 0.0
                        log_msg += f" | ETA: {eta_mins:>4.1f}m"
                    print(log_msg, flush=True)

                save_interval = self.c_cfg.get("save_every_steps", 1000)
                now_wall = time.time()
                step_save_due = (not benchmark and save_interval > 0 and step % save_interval == 0)
                wall_exit_due = (
                    not benchmark
                    and max_wall_seconds is not None
                    and max_wall_seconds > 0
                    and (now_wall - start_time) >= max_wall_seconds
                )
                # Suppress a periodic time save if wall_limit exit is imminent (<35% of one save interval away)
                near_wall_exit = (
                    max_wall_seconds is not None
                    and max_wall_seconds > 0
                    and save_every_seconds is not None
                    and save_every_seconds > 0
                    and (max_wall_seconds - (now_wall - start_time)) < 0.35 * save_every_seconds
                )
                time_save_due = (
                    not benchmark
                    and not wall_exit_due
                    and not near_wall_exit
                    and save_every_seconds is not None
                    and save_every_seconds > 0
                    and (now_wall - last_save_wall) >= save_every_seconds
                )
                if self.is_native_tpu and self.is_ddp and not benchmark and (max_wall_seconds or save_every_seconds):
                    # Different host clocks must not split workers across save/exit and backward.
                    flags = torch.tensor([int(wall_exit_due), int(time_save_due)], device=self.device, dtype=torch.int32)
                    torch.distributed.all_reduce(flags, op=torch.distributed.ReduceOp.MAX)
                    wall_exit_due, time_save_due = map(bool, flags.cpu().tolist())
                if step_save_due or time_save_due or wall_exit_due:
                    ckpt_file = ckpt_dir / f"checkpoint_step_{step}.pt"
                    save_reason = "wall_limit" if wall_exit_due else ("time" if time_save_due else "step")
                    if self.is_master:
                        print(f"\n  [Checkpoint Step {step:>6d} ({save_reason})] Saving checkpoint weights to {ckpt_file}...", flush=True)

                    # On multi-core TPU, in-loop evaluation on a single rank causes XLA graph desynchronization
                    # and barrier deadlocks against non-master ranks. Only run on non-TPU / single-device configurations.
                    if getattr(self, "is_unified", False) and getattr(self, "dual_monitor", None) is not None and self.is_master and not self.is_tpu and not (self.is_native_tpu and self.is_ddp):
                        probe_res = self.dual_monitor.evaluate(self.model, current_step=step)
                        print(
                            f"  [Dual Probe Step {step:>6d}] Causal Top-1: {probe_res['causal_top1']*100:.1f}% | "
                            f"C-CE: {probe_res['causal_ce']:.3f} | Infill Top-1: {probe_res['infill_top1']*100:.1f}% | "
                            f"I-CE: {probe_res['infill_ce']:.3f} | LRH AUC: {probe_res['lrh_auc']:.3f}",
                            flush=True
                        )
                        div_warn = self.dual_monitor.check_divergence()
                        if div_warn:
                            print(f"  {div_warn}", flush=True)
                        if getattr(self, "metric_tracker", None) is not None:
                            self.metric_tracker.update_lrh(probe_res["lrh_acc"], probe_res["lrh_auc"])

                    if getattr(self, "is_ddp", False) and not self.is_native_tpu and getattr(self, "metric_tracker", None) is not None:
                        # Master-only validation must not leave curriculum gates
                        # different on the other CUDA workers.
                        payload = [vars(self.metric_tracker) if self.is_master else None]
                        torch.distributed.broadcast_object_list(payload, src=0)
                        vars(self.metric_tracker).update(payload[0])

                    # In PyTorch-XLA multi-processing, all workers must synchronize at step boundaries
                    # so master rank can serialize model weights without worker desynchronization
                    if self.is_tpu:
                        import torch_xla.core.xla_model as xm
                        xm.rendezvous(f"checkpoint_save_{step}")

                    if self.is_master or self.world_size > 1:
                        self.save_checkpoint(ckpt_file)
                        print(f"  [Checkpoint Step {step:>6d}] Successfully saved weights to {ckpt_file}\n", flush=True)
                        if self.is_master and on_checkpoint_saved is not None:
                            on_checkpoint_saved(
                                ckpt_file,
                                step,
                                {
                                    "reason": save_reason,
                                    "shard_cursor": self._shard_cursor,
                                    "next_row": self._next_row,
                                    "last_loss": getattr(self, "last_logged_loss", None),
                                },
                            )
                    last_save_wall = time.time()

                    if self.is_tpu:
                        import torch_xla.core.xla_model as xm
                        xm.rendezvous(f"checkpoint_done_{step}")
                        import gc
                        gc.collect()
                        try:
                            import ctypes
                            ctypes.CDLL("libc.so.6").malloc_trim(0)
                        except Exception:
                            pass

                    if wall_exit_due:
                        self.exited_early_for_wall_limit = True
                        if self.is_master:
                            elapsed_min = (time.time() - start_time) / 60.0
                            print("=" * 70, flush=True)
                            print(
                                f"  [Wall-Clock Relay Exit] Cleanly paused at step {step}/{self.max_steps} "
                                f"after {elapsed_min:.1f}m. Resume next session with --continue.",
                                flush=True,
                            )
                            print("=" * 70, flush=True)
                        return

            total_time = time.time() - start_time
            if benchmark:
                self._print_benchmark_report(benchmark_timer.steps, benchmark_timer.elapsed,
                                             benchmark_timer.latencies, bs, grad_accum)
                return

            if self._save_thread is not None and self._save_thread.is_alive():
                self._save_thread.join()

            if self.is_tpu:
                import torch_xla.core.xla_model as xm
                xm.mark_step()
                xm.rendezvous("checkpoint_final_start")

            final_ckpt = ckpt_dir / "checkpoint_final.pt"
            if self.is_master or self.world_size > 1:
                self.save_checkpoint(final_ckpt, sync=True)
                if self.is_master and on_checkpoint_saved is not None:
                    on_checkpoint_saved(
                        final_ckpt,
                        self.global_step,
                        {
                            "reason": "final",
                            "shard_cursor": self._shard_cursor,
                            "next_row": self._next_row,
                            "last_loss": getattr(self, "last_logged_loss", None),
                        },
                    )
            if self.is_master:
                # Write standalone config.json for eval loader and downstream tools
                with open(ckpt_dir / "config.json", "w", encoding="utf-8") as f:
                    json.dump(self.cfg, f, indent=2, default=str)
                print("=" * 70)
                print(f"  {self.paradigm.upper()} PyTorch Training Complete! Total time: {total_time/60.0:.2f} minutes.")
                print(f"  Saved standalone model artifact to {ckpt_dir}/")
                print("=" * 70)

            if self.is_tpu:
                import torch_xla.core.xla_model as xm
                xm.rendezvous("checkpoint_final_done")

        finally:
            if prefetcher is not None:
                prefetcher.close()
            if sharded_dataset is not None:
                sharded_dataset.close()

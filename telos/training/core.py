import sys
import os
import math
import subprocess
import time

# MLX 0.32.2 defaults FP32 GEMMs to TF32 on M5 tensor hardware. Configure
# this before the first MLX matmul: the backend caches the environment setting.
# BF16/FP16 GEMMs keep their native acceleration; users can explicitly opt in
# to the reduced-precision FP32 path before starting the process.
if sys.platform == "darwin":
    os.environ.setdefault("MLX_ENABLE_TF32", "0")

_METAL_PROBE_COMPLETE = False
_METAL_PROBE_RESULT = False


def metal_usable() -> bool:
    """Probes Metal with one trivial op; mlx imports fine without it."""
    global _METAL_PROBE_COMPLETE, _METAL_PROBE_RESULT
    if _METAL_PROBE_COMPLETE:
        return _METAL_PROBE_RESULT
    _METAL_PROBE_COMPLETE = True
    try:
        import mlx.core as mx
        mx.eval(mx.array(0.0))
        _METAL_PROBE_RESULT = True
    except Exception:
        _METAL_PROBE_RESULT = False
    return _METAL_PROBE_RESULT


try:
    import mlx.core as mx
    from mlx.utils import tree_map, tree_flatten
    MLX_AVAILABLE = metal_usable()
except ImportError:
    MLX_AVAILABLE = False
    _METAL_PROBE_COMPLETE = True
    _METAL_PROBE_RESULT = False

_swap_cache = {"value": "0M", "counter": 0}

def get_sys_mem_str() -> str:
    """Returns Apple Silicon Metal unified memory and swap usage string."""
    if not MLX_AVAILABLE:
        return ""
    global _swap_cache
    try:
        active_gb = mx.get_active_memory() / 1e9
        peak_gb = mx.get_peak_memory() / 1e9
        _swap_cache["counter"] += 1
        # Refresh sysctl swap usage only on macOS every 5th log call
        if _swap_cache["counter"] % 5 == 1 and sys.platform == "darwin":
            swap_res = subprocess.run(["sysctl", "vm.swapusage"], capture_output=True, text=True)
            swap_parts = swap_res.stdout.strip().split()
            _swap_cache["value"] = swap_parts[6] if len(swap_parts) >= 7 else "0M"
        return f"Metal Unified GPU: {active_gb:.2f}GB (Peak: {peak_gb:.2f}GB) | Swap: {_swap_cache['value']}"
    except Exception:
        return ""

def clip_grad_norm_mlx(grads, max_norm: float = 1.0, scale: float = 1.0):
    """Clips global gradient L2 norm to max_norm in float32 for numerical stability.
    
    Fuses accumulation scaling and norm clipping into a single tree traversal.
    """
    total_norm_sq = mx.array(0.0, dtype=mx.float32)
    for _, g in tree_flatten(grads): total_norm_sq = total_norm_sq + mx.sum(g.astype(mx.float32) ** 2)
    total_norm = mx.sqrt(total_norm_sq)
    # Compute effective norm after scaling: ||g / scale||₂ = ||g||₂ / scale
    effective_norm = total_norm / scale if scale != 1.0 else total_norm
    clip_coef = max_norm / (effective_norm + 1e-6)
    # Fused coefficient: (1 / scale) * min(1, clip_coef)
    combined = mx.minimum(mx.array(1.0, dtype=mx.float32), clip_coef) / scale
    combined_bf16 = combined.astype(mx.bfloat16)
    clipped = tree_map(
        lambda g: g * (combined_bf16 if g.dtype == mx.bfloat16 else (combined if g.dtype == mx.float32 else combined.astype(g.dtype))),
        grads,
    )
    return clipped, effective_norm

def build_special_token_lut(vocab_size: int, special_tokens=(0, 1, 2, 3)):
    """Precomputes 1D boolean array for constant-time special token lookup."""
    lut = [False] * vocab_size
    for token_id in special_tokens:
        if token_id < vocab_size:
            lut[token_id] = True
    if MLX_AVAILABLE:
        return mx.array(lut, dtype=mx.bool_)
    try:
        import numpy as np
        return np.array(lut, dtype=bool)
    except ImportError:
        return lut

def cast_optimizer_moments_bf16(state_dict: dict, keep_v_fp32: bool = False) -> dict:
    """Casts AdamW moment tensors m (and optionally v) to bfloat16 to reduce memory footprint by ~50%.
    
    Args:
        state_dict: Optimizer state dictionary containing 'm' and 'v' moment arrays.
        keep_v_fp32: If True, retains the second moment 'v' in float32 for late-training numerical stability.
    """
    new_state = {}
    for k, v in state_dict.items():
        if isinstance(v, dict):
            new_state[k] = cast_optimizer_moments_bf16(v, keep_v_fp32=keep_v_fp32)
        elif isinstance(v, mx.array) and v.dtype == mx.float32:
            if k == "m":
                new_state[k] = v.astype(mx.bfloat16)
            elif k == "v" and not keep_v_fp32:
                new_state[k] = v.astype(mx.bfloat16)
            else:
                new_state[k] = v
        else:
            new_state[k] = v
    return new_state

def execute_mlx_training_step(
    model,
    optimizer,
    compiled_step_fn,
    batch_iterator,
    grad_accum: int,
    grad_clip: float,
    is_first_step: bool,
    eval_every_microbatch: bool = False,
    stage_profile: dict | None = None,
    accumulation_step_fn=None,
    async_accumulation: bool = True,
    optimizer_eval=None,
):
    if stage_profile is not None:
        async_stage_eval = bool(stage_profile.get("async_stage_eval", False))
        outer_batch_prepare = stage_profile.pop("outer_batch_prepare_seconds", 0.0)
        stage_profile.clear()
        stage_profile.update({
            "batch_prepare_seconds": outer_batch_prepare,
            "forward_backward_seconds": 0.0,
            "materialization_seconds": 0.0,
            "optimizer_update_seconds": 0.0,
            "compiled_call_seconds": 0.0,
            "eval_call_seconds": 0.0,
            "synchronization_wait_seconds": 0.0,
            "accumulation_eval_call_seconds": 0.0,
            "accumulation_sync_wait_seconds": 0.0,
            "microbatches": grad_accum,
            "async_stage_eval": async_stage_eval,
            "synchronized_stage_timing": True,
        })
    accum_grads = None
    accum_loss = mx.array(0.0, dtype=mx.float32)
    accum_ce = mx.array(0.0, dtype=mx.float32)
    pending_microbatch = None
    # The eager policy remains authoritative on memory-constrained devices;
    # synchronized stage timing must also retain its existing boundaries.
    pipeline = async_accumulation and grad_accum > 1 and not eval_every_microbatch and stage_profile is None

    for i in range(grad_accum):
        stage_start = time.perf_counter() if stage_profile is not None else None
        batch_data = next(batch_iterator)
        if stage_profile is not None:
            stage_profile["batch_prepare_seconds"] += time.perf_counter() - stage_start
            stage_start = time.perf_counter()
        dispatch_start = time.perf_counter() if stage_profile is not None else None
        use_compiled_accumulation = (
            accumulation_step_fn is not None and i > 0 and stage_profile is None
        )
        if use_compiled_accumulation:
            accum_grads, accum_loss, accum_ce = accumulation_step_fn(
                accum_grads, accum_loss, accum_ce,
                *(batch_data if isinstance(batch_data, tuple) else (batch_data,)),
            )
            loss, ce, grads = None, None, None
        elif isinstance(batch_data, tuple):
            loss, ce, grads = compiled_step_fn(*batch_data)
        else:
            loss, ce, grads = compiled_step_fn(batch_data)
        if stage_profile is not None:
            stage_profile["compiled_call_seconds"] += time.perf_counter() - dispatch_start
            eval_start = time.perf_counter()
            if stage_profile["async_stage_eval"]:
                grad_arrays = [value for _, value in tree_flatten(grads)]
                mx.async_eval(loss, ce, *grad_arrays)
            else:
                mx.eval(loss, ce, grads)
            eval_call_elapsed = time.perf_counter() - eval_start
            sync_start = time.perf_counter()
            mx.synchronize()
            sync_elapsed = time.perf_counter() - sync_start
            stage_profile["eval_call_seconds"] += eval_call_elapsed
            stage_profile["synchronization_wait_seconds"] += sync_elapsed
            stage_profile["forward_backward_seconds"] += time.perf_counter() - stage_start
            stage_start = time.perf_counter()
        
        if not use_compiled_accumulation:
            if accum_grads is None:
                accum_grads = grads
                accum_loss = loss
                accum_ce = ce
            else:
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)
                accum_loss = accum_loss + loss
                accum_ce = accum_ce + ce
        
        # Never retain an accumulation window of activation graphs. RAM-tier
        # heuristics cannot predict that window's size. Materialize each
        # microbatch's accumulated gradients before building the next graph.
        if eval_every_microbatch or grad_accum > 1:
            # The optimizer eval also materializes the final microbatch. Keep
            # earlier microbatches eager so activation memory stays bounded.
            if (grad_accum > 1 and i == grad_accum - 1 and not eval_every_microbatch
                    and stage_profile is None):
                continue
            if stage_profile is not None:
                eval_start = time.perf_counter()
                if stage_profile["async_stage_eval"]:
                    grad_arrays = [value for _, value in tree_flatten(accum_grads)]
                    mx.async_eval(accum_loss, accum_ce, *grad_arrays)
                else:
                    mx.eval(accum_grads, accum_loss, accum_ce)
                eval_call_elapsed = time.perf_counter() - eval_start
                sync_start = time.perf_counter()
                mx.synchronize()
                sync_elapsed = time.perf_counter() - sync_start
                stage_profile["accumulation_eval_call_seconds"] += eval_call_elapsed
                stage_profile["accumulation_sync_wait_seconds"] += sync_elapsed
                stage_profile["materialization_seconds"] += time.perf_counter() - stage_start
            else:
                if pipeline:
                    # Snapshot array handles: later accumulation replaces the
                    # tree. Submit the next microbatch before waiting for the
                    # previous one, retaining at most two submitted evaluations.
                    arrays = tuple(value for _, value in tree_flatten((accum_grads, accum_loss, accum_ce)))
                    mx.async_eval(*arrays)
                    if pending_microbatch is not None:
                        mx.eval(*pending_microbatch)
                    pending_microbatch = arrays
                else:
                    mx.eval(accum_grads, accum_loss, accum_ce)

    optimizer_start = time.perf_counter() if stage_profile is not None else None
    use_master_weights = getattr(model, "use_master_weights", False)
    if use_master_weights and not hasattr(optimizer, "master_params"):
        # Initialize fp32 master weights on optimizer to prevent polluting model.parameters()
        optimizer.master_params = tree_map(lambda p: p.astype(mx.float32), model.parameters())

    if is_first_step:
        # Run eager update on first step before casting optimizer moments to bfloat16
        if grad_clip > 0.0:
            accum_grads, _ = clip_grad_norm_mlx(accum_grads, max_norm=grad_clip, scale=float(grad_accum))
        else:
            accum_grads = tree_map(lambda g: g / float(grad_accum), accum_grads)

        if use_master_weights:
            optimizer.master_params = optimizer.apply_gradients(accum_grads, optimizer.master_params)
            model.update(tree_map(lambda p: p.astype(mx.bfloat16), optimizer.master_params))
        else:
            optimizer.update(model, accum_grads)

        optimizer.state = cast_optimizer_moments_bf16(
            optimizer.state,
            keep_v_fp32=getattr(optimizer, "keep_v_fp32", False)
        )
        eval_targets = [model.parameters(), optimizer.state, accum_loss, accum_ce]
        if use_master_weights:
            eval_targets.append(optimizer.master_params)
        mx.eval(*eval_targets)
        if stage_profile is not None:
            mx.synchronize()
            stage_profile["optimizer_update_seconds"] = time.perf_counter() - optimizer_start
        return accum_loss, accum_ce

    # Keep scaling/clipping in the compiled update. Pass their controls explicitly
    # so cached updates honor changes in accumulation count or clipping policy.
    compiled_opt = getattr(optimizer, "_compiled_opt_update", None)
    if compiled_opt is None:
        if use_master_weights:
            # Compiled update applying float32 gradients to master weights and projecting to bfloat16 model
            def update_fn(master_dict, g, clip, scale):
                if clip > 0.0:
                    g, _ = clip_grad_norm_mlx(g, max_norm=clip, scale=scale)
                else:
                    g = tree_map(lambda value: value / scale, g)
                new_master = optimizer.apply_gradients(g, master_dict)
                new_model = tree_map(lambda p: p.astype(mx.bfloat16), new_master)
                return new_master, new_model

            compiled_opt = mx.compile(update_fn, inputs=[optimizer.state], outputs=[optimizer.state])
        else:
            def update_fn(grads_inner, clip, scale):
                if clip > 0.0:
                    grads_inner, _ = clip_grad_norm_mlx(grads_inner, max_norm=clip, scale=scale)
                else:
                    grads_inner = tree_map(lambda value: value / scale, grads_inner)
                optimizer.update(model, grads_inner)
                return model.parameters(), optimizer.state

            compiled_opt = mx.compile(update_fn, inputs=[model.state, optimizer.state], outputs=[model.state, optimizer.state])
        optimizer._compiled_opt_update = compiled_opt

    evaluate_optimizer = optimizer_eval or mx.eval
    if use_master_weights:
        optimizer.master_params, new_model = compiled_opt(optimizer.master_params, accum_grads, grad_clip, float(grad_accum))
        model.update(new_model)
        evaluate_optimizer(optimizer.master_params, model.parameters(), optimizer.state, accum_loss, accum_ce)
    else:
        compiled_opt(accum_grads, grad_clip, float(grad_accum))
        evaluate_optimizer(model.parameters(), optimizer.state, accum_loss, accum_ce)

    if stage_profile is not None:
        mx.synchronize()
        stage_profile["optimizer_update_seconds"] = time.perf_counter() - optimizer_start

    return accum_loss, accum_ce


def set_global_seed(seed: int = 42):
    """Sets random seed across Python, NumPy, PyTorch (CPU/CUDA/XLA), and MLX."""
    import random
    random.seed(seed)

    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

    # Loading XLA here would initialize a competing runtime on native TPUs.
    if "torch_xla.core.xla_model" in sys.modules:
        sys.modules["torch_xla.core.xla_model"].set_rng_state(seed)

    if MLX_AVAILABLE:
        try:
            mx.random.seed(seed)
        except Exception:
            pass

#!/usr/bin/env python3
"""Unified M5 Pro benchmark suite for Telos v1.8.6, v1.8.7, and v1.8.8 (MLX/Metal).

Run locally on Apple Silicon outside any Metal-blocking sandbox:
    .venv/bin/python scratch/bench_v186_v188_m5pro.py

Writes a JSON summary to scratch/bench_v186_v188_m5pro.json and prints it to stdout.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from telos.diffusion.sampler import MLXMDLMSampler
from telos.models.mlx_transformer import MLXTelosTransformer
from telos.posttrain.mlx_adapters import LoRALinear, apply_lora, disable_lora_adapters
from telos.training.core import clip_grad_norm_mlx
from telos.training.mlx_fused_projection import fused_projection_cross_entropy
from telos.training.mlx_losses import cross_entropy


def _reset_mem():
    mx.clear_cache()
    mx.reset_peak_memory()


def _mb(nbytes: int) -> float:
    return round(nbytes / (1024 * 1024), 2)


def _time_fn(fn, *, warmup: int = 5, iters: int = 20) -> tuple[float, float]:
    """Return (mean_ms, peak_gpu_mb) using synchronized timing."""
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    mx.synchronize()
    _reset_mem()
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn()
        mx.eval(out)
    mx.synchronize()
    dt_ms = (time.perf_counter() - t0) / iters * 1000.0
    peak_mb = _mb(mx.get_peak_memory())
    return round(dt_ms, 3), peak_mb


# ---------------------------------------------------------------------------
# v1.8.6: Pretraining (Metal CE, MPP Fused Projection CE, Full AR Step)
# ---------------------------------------------------------------------------

def bench_v186_metal_ce(rows=2040, vocab=8192):
    results = {}
    for label, dtype in (("bf16", mx.bfloat16), ("fp32", mx.float32)):
        mx.random.seed(42)
        logits = mx.random.normal((rows, vocab)).astype(dtype)
        targets = mx.random.randint(0, vocab, (rows,)).astype(mx.int32)
        mx.eval(logits, targets)

        vg_custom = mx.value_and_grad(lambda z: cross_entropy(z, targets, reduction="mean"))
        vg_builtin = mx.value_and_grad(
            lambda z: mx.mean(nn.losses.cross_entropy(z.astype(mx.float32), targets, reduction="none"))
        )

        # ABBA ordering to reduce thermal drift
        t_c1, mem_c1 = _time_fn(lambda: vg_custom(logits), warmup=5, iters=25)
        t_b1, mem_b1 = _time_fn(lambda: vg_builtin(logits), warmup=5, iters=25)
        t_b2, _ = _time_fn(lambda: vg_builtin(logits), warmup=3, iters=25)
        t_c2, _ = _time_fn(lambda: vg_custom(logits), warmup=3, iters=25)

        t_custom = round((t_c1 + t_c2) / 2.0, 3)
        t_builtin = round((t_b1 + t_b2) / 2.0, 3)

        lc, _ = vg_custom(logits)
        lb, _ = vg_builtin(logits)
        mx.eval(lc, lb)
        results[label] = {
            "rows": rows,
            "vocab": vocab,
            "custom_metal_ce_ms": t_custom,
            "builtin_ce_ms": t_builtin,
            "speedup_vs_builtin": round(t_builtin / max(t_custom, 1e-6), 3),
            "custom_peak_mb": mem_c1,
            "builtin_peak_mb": mem_b1,
            "loss_abs_diff": float(mx.abs(lc - lb).item()),
        }
    return results


def bench_v186_fused_projection(rows=2040, d_model=512, vocab=8192):
    results = {}
    for label, dtype in (("bf16", mx.bfloat16), ("fp32", mx.float32)):
        mx.random.seed(42)
        hidden = mx.random.normal((rows, d_model)).astype(dtype)
        weight = (mx.random.normal((vocab, d_model)) * (d_model ** -0.5)).astype(dtype)
        targets = mx.random.randint(0, vocab, (rows,)).astype(mx.int32)
        mx.eval(hidden, weight, targets)

        vg_fused = mx.value_and_grad(
            lambda h, w: mx.mean(fused_projection_cross_entropy(h, w, targets)),
            argnums=(0, 1),
        )
        vg_dense = mx.value_and_grad(
            lambda h, w: mx.mean(
                nn.losses.cross_entropy((h @ w.T).astype(mx.float32), targets, reduction="none")
            ),
            argnums=(0, 1),
        )

        t_f1, mem_f1 = _time_fn(lambda: vg_fused(hidden, weight), warmup=4, iters=15)
        t_d1, mem_d1 = _time_fn(lambda: vg_dense(hidden, weight), warmup=4, iters=15)
        t_d2, _ = _time_fn(lambda: vg_dense(hidden, weight), warmup=2, iters=15)
        t_f2, _ = _time_fn(lambda: vg_fused(hidden, weight), warmup=2, iters=15)

        t_fused = round((t_f1 + t_f2) / 2.0, 3)
        t_dense = round((t_d1 + t_d2) / 2.0, 3)

        lf, _ = vg_fused(hidden, weight)
        ld, _ = vg_dense(hidden, weight)
        mx.eval(lf, ld)
        results[label] = {
            "rows": rows,
            "d_model": d_model,
            "vocab": vocab,
            "fused_mpp_ms": t_fused,
            "dense_proj_ce_ms": t_dense,
            "speedup_vs_dense": round(t_dense / max(t_fused, 1e-6), 3),
            "fused_peak_mb": mem_f1,
            "dense_peak_mb": mem_d1,
            "memory_reduction_pct": round((1.0 - mem_f1 / max(mem_d1, 1e-6)) * 100.0, 1),
            "loss_abs_diff": float(mx.abs(lf - ld).item()),
        }
    return results


def bench_v186_ar_step(batch_size=4, seq_len=512, d_model=512, n_layers=8, n_heads=8, vocab=8192):
    mx.random.seed(42)
    model = MLXTelosTransformer(
        vocab_size=vocab, d_model=d_model, n_layers=n_layers, n_heads=n_heads,
        n_kv_heads=n_heads, tied_embeddings=True, is_causal=True, precision="bfloat16",
    )
    model.fused_vocab_chunk_axis = "metal"
    optimizer = optim.AdamW(learning_rate=3e-4)
    tokens = mx.random.randint(0, vocab, (batch_size, seq_len)).astype(mx.int32)
    targets = tokens[:, 1:]
    mx.eval(model.parameters(), tokens)

    def loss_fn(m, x, y):
        return mx.mean(m.output_cross_entropy(x, y, chunk_axis="metal", next_token_only=True))

    vg = nn.value_and_grad(model, loss_fn)
    optimizer.init(model.trainable_parameters())

    def step():
        loss, grads = vg(model, tokens, targets)
        grads, _ = clip_grad_norm_mlx(grads, 1.0)
        optimizer.update(model, grads)
        return loss, model.parameters(), optimizer.state

    step_ms, peak_mb = _time_fn(step, warmup=3, iters=12)
    tokens_per_step = batch_size * (seq_len - 1)
    return {
        "config": dict(batch_size=batch_size, seq_len=seq_len, d_model=d_model, n_layers=n_layers, vocab=vocab),
        "step_ms": step_ms,
        "tok_per_sec": round(tokens_per_step / (step_ms / 1000.0), 1),
        "peak_gpu_mb": peak_mb,
    }


# ---------------------------------------------------------------------------
# v1.8.7: Diffusion & Decoding (reliability_scores skip + MLXMDLMSampler)
# ---------------------------------------------------------------------------

def bench_v187_reliability_skip(batch_size=4, seq_len=256, d_model=512, n_layers=6, n_heads=8, vocab=8192):
    mx.random.seed(42)
    model = MLXTelosTransformer(
        vocab_size=vocab, d_model=d_model, n_layers=n_layers, n_heads=n_heads,
        tied_embeddings=True, is_causal=False, use_reliability_head=True, precision="bfloat16",
    )
    tokens = mx.random.randint(0, vocab, (batch_size, seq_len)).astype(mx.int32)
    mx.eval(model.parameters(), tokens)

    t_skip1, mem_skip = _time_fn(lambda: model.reliability_scores(tokens), warmup=4, iters=20)
    t_full1, mem_full = _time_fn(lambda: model(tokens, return_reliability=True)[1], warmup=4, iters=20)
    t_full2, _ = _time_fn(lambda: model(tokens, return_reliability=True)[1], warmup=2, iters=20)
    t_skip2, _ = _time_fn(lambda: model.reliability_scores(tokens), warmup=2, iters=20)

    t_skip = round((t_skip1 + t_skip2) / 2.0, 3)
    t_full = round((t_full1 + t_full2) / 2.0, 3)

    r_skip = model.reliability_scores(tokens)
    _, r_full = model(tokens, return_reliability=True)
    mx.eval(r_skip, r_full)
    return {
        "reliability_scores_ms": t_skip,
        "full_logits_and_reliability_ms": t_full,
        "speedup": round(t_full / max(t_skip, 1e-6), 3),
        "skip_peak_mb": mem_skip,
        "full_peak_mb": mem_full,
        "max_abs_diff": float(mx.max(mx.abs(r_skip - r_full)).item()),
    }


def bench_v187_mlx_mdlm_sampler(seq_len=128, num_steps=32, d_model=512, n_layers=6, n_heads=8, vocab=8192):
    mx.random.seed(42)
    model = MLXTelosTransformer(
        vocab_size=vocab, d_model=d_model, n_layers=n_layers, n_heads=n_heads,
        tied_embeddings=True, is_causal=False, precision="bfloat16",
    )
    mx.eval(model.parameters())
    prompt = [2, 10, 11, 12, 13, 14, 15, 16]

    configs = {
        "cosine_default": dict(confidence_threshold=None, early_commit_margin=None),
        "fast_dllm_thresh_0.7": dict(confidence_threshold=0.7, early_commit_margin=None),
        "prophet_margin_0.25": dict(confidence_threshold=None, early_commit_margin=0.25),
    }
    out = {}
    for name, kwargs in configs.items():
        sampler = MLXMDLMSampler(model, mask_token_id=1, num_steps=num_steps, temperature=0.8, **kwargs)
        ms, peak_mb = _time_fn(lambda s=sampler: s.sample(seq_len, prompt_ids=prompt), warmup=1, iters=5)
        gen_tokens = seq_len - len(prompt)
        out[name] = {
            "sample_ms": ms,
            "gen_tok_per_sec": round(gen_tokens / (ms / 1000.0), 1),
            "peak_gpu_mb": peak_mb,
        }
    return out


# ---------------------------------------------------------------------------
# v1.8.8: Post-training (Zero-copy QLoRA base ref vs deepcopy)
# ---------------------------------------------------------------------------

def bench_v188_qlora_zero_copy_ref(batch_size=4, seq_len=256, d_model=512, n_layers=8, n_heads=8, vocab=8192):
    mx.random.seed(42)
    model = MLXTelosTransformer(
        vocab_size=vocab, d_model=d_model, n_layers=n_layers, n_heads=n_heads,
        tied_embeddings=True, is_causal=True, precision="float32",
    )
    apply_lora(model, rank=16, alpha=32.0, dropout=0.0, quantized=True)
    # Perturb lora_b so adapter output differs from base output
    for _, layer in model.named_modules():
        if isinstance(layer, LoRALinear):
            layer.lora_b = mx.random.normal(layer.lora_b.shape) * 0.02
    tokens = mx.random.randint(0, vocab, (batch_size, seq_len)).astype(mx.int32)
    mx.eval(model.parameters(), tokens)

    # Zero-copy base reference (v1.8.8)
    _reset_mem()
    active_before = _mb(mx.get_active_memory())

    def zero_copy_ref():
        with disable_lora_adapters(model):
            return mx.stop_gradient(model(tokens, is_causal=True, next_token_only=True))

    t_zc, mem_zc = _time_fn(zero_copy_ref, warmup=3, iters=12)
    out_zc = zero_copy_ref()
    mx.eval(out_zc)

    # Deepcopy reference (pre-v1.8.8 baseline)
    _reset_mem()
    t0 = time.perf_counter()
    ref_copy = copy.deepcopy(model)
    ref_copy.eval()
    # Zero out lora_b in copy so it represents the initial frozen base
    for _, layer in ref_copy.named_modules():
        if isinstance(layer, LoRALinear):
            layer.lora_b = mx.zeros_like(layer.lora_b)
    mx.eval(ref_copy.parameters())
    deepcopy_setup_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    active_with_copy = _mb(mx.get_active_memory())

    t_dc, mem_dc = _time_fn(
        lambda: ref_copy(tokens, is_causal=True, next_token_only=True),
        warmup=3, iters=12,
    )
    out_dc = ref_copy(tokens, is_causal=True, next_token_only=True)
    mx.eval(out_dc)

    max_diff = float(mx.max(mx.abs(out_zc - out_dc)).item())
    del ref_copy
    mx.clear_cache()

    return {
        "active_mb_zero_copy": active_before,
        "active_mb_with_deepcopy_ref": active_with_copy,
        "extra_model_memory_saved_mb": round(active_with_copy - active_before, 2),
        "deepcopy_setup_ms": deepcopy_setup_ms,
        "zero_copy_ref_fwd_ms": t_zc,
        "deepcopy_ref_fwd_ms": t_dc,
        "zero_copy_peak_mb": mem_zc,
        "deepcopy_peak_mb": mem_dc,
        "parity_max_abs_diff": max_diff,
    }


def main():
    report = {
        "mlx_version": mx.__version__,
        "device": mx.device_info(),
        "v1.8.6_metal_ce": bench_v186_metal_ce(),
        "v1.8.6_fused_projection_ce": bench_v186_fused_projection(),
        "v1.8.6_ar_step_50m_class": bench_v186_ar_step(),
        "v1.8.7_reliability_skip": bench_v187_reliability_skip(),
        "v1.8.7_mlx_mdlm_sampler": bench_v187_mlx_mdlm_sampler(),
        "v1.8.8_qlora_zero_copy_ref": bench_v188_qlora_zero_copy_ref(),
    }
    out_path = Path("scratch/bench_v186_v188_m5pro.json")
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()

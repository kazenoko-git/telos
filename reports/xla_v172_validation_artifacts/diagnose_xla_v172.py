#!/usr/bin/env python3
"""Diagnostic script for Télos v1.7.2 on TPU / PyTorch-XLA.

Tests:
1. Adapter-loaded vs merged-export logits parity on TPU (LoRA & QLoRA).
2. Complete frozen state verification (parameters & buffers) before and after training steps.
3. QLoRA backward pass through real XLA checkpoint wrapper (torch_xla.utils.checkpoint.checkpoint).
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Ensure clean TPU environment normalization before PJRT import
from telos.training.xla_utils import clean_tpu_environment
clean_tpu_environment()

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.runtime as xr

from telos.models import TelosTransformer
from telos.posttrain.adapters import (
    apply_lora,
    merged_state_dict,
    adapter_state_dict,
    NF4Linear,
    LoRALinear,
    _checkpoint_nf4
)
from telos.training import set_global_seed


def test_qlora_checkpoint_wrapper(device):
    """Exercise QLoRA backward pass through torch_xla.utils.checkpoint.checkpoint."""
    print("--- Test 1: QLoRA backward pass via XLA checkpoint wrapper ---")
    set_global_seed(42)
    in_features, out_features = 128, 128
    base_linear = nn.Linear(in_features, out_features, bias=True)
    nf4_layer = NF4Linear(base_linear).to(device)
    lora_layer = LoRALinear(nf4_layer, rank=4, alpha=16.0, dropout=0.0).to(device)
    
    # Input requiring grad
    x = torch.randn(2, 8, in_features, device=device, requires_grad=True)
    
    # Forward pass uses _checkpoint_nf4 inside NF4Linear
    y = lora_layer(x)
    loss = y.square().mean()
    loss.backward()
    xm.mark_step()
    
    # Verify outputs and gradients
    loss_val = loss.detach().cpu().item()
    assert torch.isfinite(torch.tensor(loss_val)).item(), "Loss is non-finite"
    assert x.grad is not None, "Input gradient is None"
    assert torch.isfinite(x.grad.cpu()).all().item(), "Input gradient is non-finite"
    assert lora_layer.lora_a.grad is not None, "lora_a gradient is None"
    assert torch.isfinite(lora_layer.lora_a.grad.cpu()).all().item(), "lora_a gradient non-finite"
    assert lora_layer.lora_b.grad is not None, "lora_b gradient is None"
    assert torch.isfinite(lora_layer.lora_b.grad.cpu()).all().item(), "lora_b gradient non-finite"
    
    # Check that frozen buffers have no grad
    assert getattr(nf4_layer.packed_weight, 'grad', None) is None, "packed_weight has grad"
    assert getattr(nf4_layer.scales, 'grad', None) is None, "scales has grad"
    
    print(f"PASS: QLoRA backward verified on {device}. Loss: {loss_val:.6f}")
    return {
        "status": "PASS",
        "device": str(device),
        "loss": loss_val,
        "input_grad_norm": float(x.grad.norm().item()),
        "lora_a_grad_norm": float(lora_layer.lora_a.grad.norm().item()),
        "lora_b_grad_norm": float(lora_layer.lora_b.grad.norm().item()),
    }


def test_frozen_state(device):
    """Verify frozen state of all base parameters and quantization buffers."""
    print("--- Test 2: Frozen state verification on TPU ---")
    set_global_seed(42)
    model = TelosTransformer(vocab_size=128, d_model=64, n_layers=2, n_heads=2, n_kv_heads=2, is_causal=True)
    
    # Apply QLoRA
    apply_lora(model, rank=4, alpha=16.0, dropout=0.0, quantized=True)
    model.to(device)
    model.train()
    
    # Record initial states and requires_grad status
    frozen_leaves = []
    initial_buffers = {}
    initial_base_params = {}
    
    for name, param in model.named_parameters():
        if name.endswith(('lora_a', 'lora_b')):
            assert param.requires_grad, f"{name} must require grad"
        else:
            assert not param.requires_grad, f"{name} must NOT require grad"
            frozen_leaves.append(name)
            initial_base_params[name] = param.detach().cpu().clone()
            
    for name, buf in model.named_buffers():
        frozen_leaves.append(name)
        initial_buffers[name] = buf.detach().cpu().clone()
        
    # Execute dummy training step
    tokens = torch.randint(0, 128, (2, 8), device=device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=0.01
    )
    optimizer.zero_grad()
    
    logits = model(tokens)
    loss = logits.mean()
    loss.backward()
    xm.optimizer_step(optimizer)
    xm.mark_step()
    
    # Verify no grad on frozen params
    for name, param in model.named_parameters():
        if not name.endswith(('lora_a', 'lora_b')):
            assert param.grad is None, f"Frozen param {name} accumulated gradient"
            assert torch.equal(param.detach().cpu(), initial_base_params[name]), f"Frozen param {name} changed!"
            
    # Verify buffers unchanged
    for name, buf in model.named_buffers():
        assert torch.equal(buf.detach().cpu(), initial_buffers[name]), f"Buffer {name} changed!"
        
    print(f"PASS: All {len(frozen_leaves)} frozen parameter/buffer leaves verified intact.")
    return {
        "status": "PASS",
        "frozen_leaves_count": len(frozen_leaves),
        "frozen_leaves": frozen_leaves,
    }


def test_adapter_logits_parity(device, quantized=False):
    """Compare adapter-loaded model logits vs merged-export logits on TPU."""
    mode_name = "QLoRA" if quantized else "LoRA"
    print(f"--- Test 3: Logits parity (Adapter vs Merged) for {mode_name} on TPU ---")
    set_global_seed(42)
    
    # 1. Base model with adapter
    model = TelosTransformer(vocab_size=128, d_model=64, n_layers=2, n_heads=2, n_kv_heads=2, is_causal=True)
    apply_lora(model, rank=4, alpha=16.0, dropout=0.0, quantized=quantized)
    model.eval()
    model.to(device)
    
    # Fixed test tokens
    tokens = torch.randint(0, 128, (2, 12), device=device)
    with torch.no_grad():
        logits_adapter = model(tokens).detach().cpu()
        
    # 2. Export merged state dict
    merged_sd = merged_state_dict(model.cpu())
    
    # 3. Clean base model loaded with merged state dict
    clean_model = TelosTransformer(vocab_size=128, d_model=64, n_layers=2, n_heads=2, n_kv_heads=2, is_causal=True)
    clean_model.load_state_dict(merged_sd)
    clean_model.eval()
    clean_model.to(device)
    
    with torch.no_grad():
        logits_merged = clean_model(tokens).detach().cpu()
        
    # 4. Compare logits
    max_abs_diff = (logits_adapter - logits_merged).abs().max().item()
    mean_abs_diff = (logits_adapter - logits_merged).abs().mean().item()
    
    # LoRA should be exact or near machine precision; QLoRA dequantizes with FP32 arithmetic
    tolerance = 1e-4 if quantized else 1e-5
    assert max_abs_diff < tolerance, f"{mode_name} logits mismatch: max diff {max_abs_diff} exceeds {tolerance}"
    
    print(f"PASS: {mode_name} logits parity verified. Max abs diff: {max_abs_diff:.8e}, Mean abs diff: {mean_abs_diff:.8e}")
    return {
        "status": "PASS",
        "mode": mode_name,
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "tolerance": tolerance,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/tmp/telos_xla_diagnostics"))
    args = parser.parse_args()
    
    args.output.mkdir(parents=True, exist_ok=True)
    device = xm.xla_device()
    
    results = {
        "xla_runtime": {
            "device": str(device),
            "device_type": xr.device_type(),
            "device_count": xr.global_runtime_device_count(),
            "torch_version": torch.__version__,
            "torch_xla_version": torch_xla.__version__,
        },
        "tests": {}
    }
    
    results["tests"]["qlora_checkpoint_wrapper"] = test_qlora_checkpoint_wrapper(device)
    results["tests"]["frozen_state"] = test_frozen_state(device)
    results["tests"]["logits_parity_lora"] = test_adapter_logits_parity(device, quantized=False)
    results["tests"]["logits_parity_qlora"] = test_adapter_logits_parity(device, quantized=True)
    
    results["status"] = "ALL_PASS"
    out_file = args.output / "diagnostics_xla.json"
    out_file.write_text(json.dumps(results, indent=2))
    print(f"\nAll diagnostics completed successfully! Results written to {out_file}")


if __name__ == "__main__":
    main()

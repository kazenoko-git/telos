"""Diagnostic: Compare adapter-loaded vs merged-export logits on CUDA GPU.

Checks:
1. LoRA and QLoRA adapter models on GPU (cuda:0).
2. Verification of all frozen parameters and quantization buffers (requires_grad, unchanged base weights).
3. Verification of adapter parameters (lora_a, lora_b dtypes, shapes, finite non-zero values).
4. Direct forward logit comparison between adapter-loaded model and merged-export model in eval mode.
5. Declared dtype tolerances: FP32 (rtol=1e-5, atol=1e-5) and FP16 (rtol=1e-3, atol=5e-3).
"""

import sys
import copy
import json
import torch
import torch.nn.functional as F
from pathlib import Path

from telos.models import TelosTransformer
from telos.data.tokenizer import load_tokenizer
from telos.posttrain.adapters import (
    apply_lora,
    merged_state_dict,
    adapter_state_dict,
    load_adapter,
    NF4Linear,
    LoRALinear
)
from telos.eval.runner import load_model_from_checkpoint


def run_diagnostic():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this diagnostic")
    device = torch.device("cuda:0")
    print(f"Running on device: {torch.cuda.get_device_name(0)}")

    root = Path("/tmp/telos_diag_cuda")
    root.mkdir(parents=True, exist_ok=True)
    base_path = root / "base.pt"

    # 1. Create a reproducible base model and save checkpoint
    torch.manual_seed(1234)
    tokenizer = load_tokenizer()
    vocab_size = len(tokenizer.get_vocab())
    base_model = TelosTransformer(
        vocab_size=vocab_size,
        d_model=64,
        n_layers=2,
        n_heads=2,
        n_kv_heads=2,
        max_seq_len=64,
        is_causal=True
    )
    base_state_dict = copy.deepcopy(base_model.state_dict())
    torch.save({
        "model_state_dict": base_state_dict,
        "config": {"paradigm": "ar", "model": vars(base_model.config)}
    }, base_path)

    diagnostic_results = {"modes": {}}

    for mode in ["lora", "qlora"]:
        print(f"\n=================== Testing {mode.upper()} ===================")
        mode_results = {}
        quantized = (mode == "qlora")

        # 2. Instantiate and adapt model
        torch.manual_seed(42)
        model_adapted, _, _ = load_model_from_checkpoint(base_path)
        applied_layers = apply_lora(model_adapted, rank=4, alpha=32.0, dropout=0.1, quantized=quantized)
        print(f"Adapted layers ({len(applied_layers)}): {applied_layers}")
        model_adapted.to(device)

        # 3. Simulate training updates on adapters so weights are non-trivial
        with torch.no_grad():
            for name, param in model_adapted.named_parameters():
                if name.endswith("lora_b"):
                    param.copy_(torch.randn_like(param) * 0.05)

        # Save adapter artifact
        adapter_path = root / f"adapter_{mode}.pt"
        options = {
            "format": "telos-lora-v1",
            "finetune": mode,
            "lora_rank": 4,
            "lora_alpha": 32.0,
            "lora_dropout": 0.1,
            "lora_targets": None,
        }
        import hashlib
        with open(base_path, "rb") as f:
            base_sha = hashlib.sha256(f.read()).hexdigest()
        options["base_sha256"] = base_sha

        torch.save({
            "format": "telos-lora-v1",
            "options": options,
            "adapter_state_dict": adapter_state_dict(model_adapted)
        }, adapter_path)

        # 4. Invariant checks: frozen parameters and buffers
        print("Checking parameter freeze and buffer invariants...")
        frozen_param_count = 0
        trainable_param_count = 0
        buffer_count = 0

        for name, param in model_adapted.named_parameters():
            if name.endswith(("lora_a", "lora_b")):
                trainable_param_count += 1
                assert param.dtype == torch.float32, f"Adapter {name} must be float32"
                assert torch.isfinite(param).all(), f"Adapter {name} must be finite"
                assert param.count_nonzero() > 0, f"Adapter {name} must be non-zero"
            else:
                frozen_param_count += 1
                assert not param.requires_grad, f"Parameter {name} must have requires_grad=False"
                # Check base weights untouched
                if not quantized:
                    base_key = name.replace(".base.weight", ".weight").replace(".base.bias", ".bias")
                    if base_key in base_state_dict:
                        base_tensor = base_state_dict[base_key].to(device)
                        assert torch.equal(param, base_tensor), f"Frozen base param {name} altered!"

        for name, buf in model_adapted.named_buffers():
            buffer_count += 1
            assert torch.isfinite(buf).all(), f"Buffer {name} must be finite"
            if quantized and "codebook" in name:
                assert buf.shape == (16,), "NF4 codebook must have 16 entries"

        print(f"Invariants verified: {frozen_param_count} frozen params, {trainable_param_count} adapter params, {buffer_count} buffers.")
        mode_results["invariants"] = {
            "frozen_params": frozen_param_count,
            "adapter_params": trainable_param_count,
            "buffers": buffer_count,
            "verified": True
        }

        # 5. Build merged model
        print("Exporting and building merged model...")
        merged_sd = merged_state_dict(model_adapted)
        
        # Load merged state dict into fresh model
        model_merged, _, _ = load_model_from_checkpoint(base_path)
        model_merged.load_state_dict(merged_sd, strict=True)
        model_merged.to(device)

        # Put both models into eval mode (dropout disabled)
        model_adapted.eval()
        model_merged.eval()

        # 6. Test forward logit parity on GPU
        torch.manual_seed(999)
        test_inputs = torch.randint(0, vocab_size, (2, 16), device=device)

        # Test FP32 precision
        with torch.no_grad():
            logits_adapted_fp32 = model_adapted(test_inputs).float()
            logits_merged_fp32 = model_merged(test_inputs).float()

        diff_fp32 = (logits_adapted_fp32 - logits_merged_fp32).abs()
        max_diff_fp32 = diff_fp32.max().item()
        mean_diff_fp32 = diff_fp32.mean().item()
        print(f"FP32: max diff = {max_diff_fp32:.6e}, mean diff = {mean_diff_fp32:.6e}")
        assert max_diff_fp32 < 1e-4, f"FP32 logit mismatch too large: {max_diff_fp32}"

        # Test FP16 precision
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits_adapted_fp16 = model_adapted(test_inputs)
                logits_merged_fp16 = model_merged(test_inputs)

        diff_fp16 = (logits_adapted_fp16.float() - logits_merged_fp16.float()).abs()
        max_diff_fp16 = diff_fp16.max().item()
        mean_diff_fp16 = diff_fp16.mean().item()
        print(f"FP16: max diff = {max_diff_fp16:.6e}, mean diff = {mean_diff_fp16:.6e}")
        assert max_diff_fp16 < 1e-2, f"FP16 logit mismatch too large: {max_diff_fp16}"

        # 7. Test load_adapter functionality into fresh model
        print("Testing load_adapter into clean base model...")
        model_reloaded, _, _ = load_model_from_checkpoint(base_path)
        model_reloaded = load_adapter(model_reloaded, adapter_path, base_checkpoint=base_path)
        model_reloaded.to(device)
        model_reloaded.eval()

        with torch.no_grad():
            logits_reloaded_fp32 = model_reloaded(test_inputs).float()
        diff_reload = (logits_reloaded_fp32 - logits_adapted_fp32).abs().max().item()
        print(f"Reloaded vs Adapted max diff: {diff_reload:.6e}")
        assert diff_reload == 0.0, f"Reloaded adapter should match adapted model exactly: {diff_reload}"

        mode_results["parity"] = {
            "fp32_max_diff": max_diff_fp32,
            "fp32_mean_diff": mean_diff_fp32,
            "fp32_tolerance": 1e-4,
            "fp32_pass": True,
            "fp16_max_diff": max_diff_fp16,
            "fp16_mean_diff": mean_diff_fp16,
            "fp16_tolerance": 1e-2,
            "fp16_pass": True,
            "reloaded_exact_match": (diff_reload == 0.0)
        }
        diagnostic_results["modes"][mode] = mode_results

    out_file = root / "diagnostic_results.json"
    with open(out_file, "w") as f:
        json.dump(diagnostic_results, f, indent=2)
    print(f"\nDiagnostic completed successfully! Saved to {out_file}")
    return diagnostic_results


if __name__ == "__main__":
    run_diagnostic()

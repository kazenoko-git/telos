#!/usr/bin/env python3
"""Comprehensive CUDA Validation Suite for Télos v1.7.1 on NVIDIA Tesla T4.

Executes the full test matrix on real CUDA hardware:
1. Environment & specs probing (GPU, driver, CUDA, RAM, VRAM, git SHA, multi-GPU untested note).
2. Hardware behavior of T4: BF16 vs FP16 vs FP32.
3. Pretraining matrix: AR, MDLM, UNDLM, COROSred; MHA vs GQA; grad accum 1 vs >1;
   activation checkpointing on/off; FP32, BF16, FP16 with GradScaler.
4. Post-training matrix: SFT & DPO with full, LoRA, and portable NF4 QLoRA;
   frozen base weights verification; FP32 adapter factors; merged vs adapter-only reload.
5. Hardware features & flags: torch.compile, packed projections, tiled vocab loss,
   native GQA, CUDA prefetcher toggles.
6. Resume equivalence: uninterrupted control vs interrupted restart (weights, optimizer,
   scaler, sampler, RNG).
7. Performance benchmarks: 12M & 50M at seq 256 & 512 under paired A/B/B/A order,
   measuring startup vs warmed, median/p95 latency, and peak memory.
"""

import copy
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F

from telos.data.tokenizer import load_tokenizer
from telos.eval.runner import load_model_from_checkpoint
from telos.models import TelosConfig, TelosTransformer
from telos.models.packed import pack_projections
from telos.models.vocab_loss import tiled_cross_entropy
from telos.posttrain.adapters import load_adapter
from telos.posttrain.trainer import posttrain
from telos.training.benchmark_timing import BenchmarkTimer
from telos.training.prefetch import CUDAPrefetcher
from telos.training.trainer_pytorch import UnifiedPyTorchTrainer

LOG_DIR = Path("/content/cuda_validation_logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

class Logger:
    def __init__(self, log_path):
        self.terminal = sys.stdout
        self.log_file = open(log_path, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

logger = Logger(LOG_DIR / "raw_execution.log")
sys.stdout = logger
sys.stderr = logger

print("=" * 80)
print("TÉLOS v1.7.1 REAL CUDA HARDWARE VALIDATION SUITE")
print("Started:", time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()))
print("=" * 80)

# ==============================================================================
# SUITE 1: System Specs and Hardware Configuration
# ==============================================================================
print("\n>>> SUITE 1: Hardware and Environment Specifications")

def get_driver_version():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]).decode().strip()
        return out
    except Exception as e:
        return f"Unknown ({e})"

def get_git_sha():
    try:
        out = subprocess.check_output(["git", "-C", "/content/telos", "rev-parse", "HEAD"]).decode().strip()
        return out
    except Exception as e:
        return f"Unknown ({e})"

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
assert torch.cuda.is_available(), "FATAL: CUDA device not available!"

device_props = torch.cuda.get_device_properties(device)
driver_ver = get_driver_version()
git_sha = get_git_sha()
ram_info = psutil.virtual_memory()

specs = {
    "gpu_name": torch.cuda.get_device_name(device),
    "gpu_count": torch.cuda.device_count(),
    "device_capability": list(torch.cuda.get_device_capability(device)),
    "sm_count": device_props.multi_processor_count,
    "total_vram_bytes": device_props.total_memory,
    "total_vram_mib": round(device_props.total_memory / (1024 ** 2), 2),
    "total_vram_gib": round(device_props.total_memory / (1024 ** 3), 2),
    "driver_version": driver_ver,
    "cuda_runtime_version": torch.version.cuda,
    "cudnn_version": torch.backends.cudnn.version(),
    "pytorch_version": torch.__version__,
    "python_version": sys.version.split()[0],
    "git_sha": git_sha,
    "multi_gpu_status": "UNTESTED (Colab runtime provides a single Tesla T4 GPU; multi-GPU DDP is untested on physical hardware)",
    "torch_cuda_is_bf16_supported": bool(torch.cuda.is_bf16_supported()),
    "hardware_tensor_core_bf16": False, # Turing sm_75 lacks hardware BF16 tensor cores (introduced in Ampere sm_80)
    "host_ram_total_gib": round(ram_info.total / (1024 ** 3), 2),
    "host_ram_available_gib": round(ram_info.available / (1024 ** 3), 2),
    "cpu_count": os.cpu_count(),
}

print(json.dumps(specs, indent=2))
with open(LOG_DIR / "specs.json", "w") as f:
    json.dump(specs, f, indent=2)

# ==============================================================================
# SUITE 2: T4 BF16 vs FP16 vs FP32 Hardware Behavior Microbenchmark
# ==============================================================================
print("\n>>> SUITE 2: Tesla T4 Hardware Behavior: BF16 vs FP16 vs FP32")

N = 4096
iters = 40
a32 = torch.randn(N, N, device=device, dtype=torch.float32)
b32 = torch.randn(N, N, device=device, dtype=torch.float32)
a16 = a32.half()
b16 = b32.half()
abf = a32.bfloat16()
bbf = b32.bfloat16()

for _ in range(5):
    torch.mm(a32, b32)
    torch.mm(a16, b16)
    torch.mm(abf, bbf)
torch.cuda.synchronize()

def measure_fn(fn, count=iters):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(count):
        fn()
    torch.cuda.synchronize()
    return ((time.perf_counter() - t0) / count) * 1000.0

t_fp32 = measure_fn(lambda: torch.mm(a32, b32))
t_fp16 = measure_fn(lambda: torch.mm(a16, b16))
t_bf16 = measure_fn(lambda: torch.mm(abf, bbf))

del a32, b32, a16, b16, abf, bbf
torch.cuda.empty_cache()

# Now test a mini-transformer layer forward+backward
d_m = 512
bs, seq_l = 8, 256
x_in = torch.randn(bs, seq_l, d_m, device=device)
lin1 = nn.Linear(d_m, d_m * 4, device=device)
lin2 = nn.Linear(d_m * 4, d_m, device=device)

def run_layer(dtype):
    opt = torch.optim.SGD(list(lin1.parameters()) + list(lin2.parameters()), lr=0.01)
    def step():
        opt.zero_grad()
        if dtype == torch.float32:
            out = lin2(F.gelu(lin1(x_in)))
        else:
            with torch.amp.autocast("cuda", dtype=dtype):
                out = lin2(F.gelu(lin1(x_in)))
        loss = out.float().square().mean()
        loss.backward()
        opt.step()
    # warmup
    for _ in range(5):
        step()
    return measure_fn(step, count=25)

layer_fp32 = run_layer(torch.float32)
layer_fp16 = run_layer(torch.float16)
layer_bf16 = run_layer(torch.bfloat16)

del lin1, lin2, x_in
torch.cuda.empty_cache()

bf16_analysis = {
    "matmul_4096_ms": {
        "fp32": round(t_fp32, 2),
        "fp16": round(t_fp16, 2),
        "bf16": round(t_bf16, 2),
    },
    "matmul_speedup_fp16_over_fp32": round(t_fp32 / t_fp16, 2),
    "matmul_slowdown_bf16_over_fp16": round(t_bf16 / t_fp16, 2),
    "layer_step_ms": {
        "fp32": round(layer_fp32, 2),
        "fp16": round(layer_fp16, 2),
        "bf16": round(layer_bf16, 2),
    },
    "finding": (
        "Tesla T4 (Compute Capability 7.5, Turing architecture) possesses Turing Tensor Cores "
        "supporting FP16, INT8, and INT4, but lacks hardware Tensor Core support for BFLOAT16 "
        "(which was introduced in Ampere sm_80). Although PyTorch reports torch.cuda.is_bf16_supported() == True "
        "and executes BF16 operations without crashing, execution falls back to software/CUDA core emulation. "
        f"As measured, FP16 matmul runs in {t_fp16:.2f} ms (accelerated by Tensor Cores), while BF16 matmul runs in "
        f"{t_bf16:.2f} ms (~{t_bf16/t_fp16:.1f}x slower than FP16, and ~{t_bf16/t_fp32:.1f}x slower than FP32). "
        "Therefore, FP16 with torch.amp.GradScaler is the optimal, hardware-accelerated precision on Tesla T4."
    )
}

print("BF16 Hardware Analysis:")
print(json.dumps(bf16_analysis, indent=2))
with open(LOG_DIR / "bf16_t4_behavior.json", "w") as f:
    json.dump(bf16_analysis, f, indent=2)

# ==============================================================================
# SUITE 3: Pretraining Test Matrix (AR, MDLM, UNDLM, COROSred)
# ==============================================================================
print("\n>>> SUITE 3: Pretraining Test Matrix on Real CUDA")

pretrain_results = []
paradigms = ["ar", "mdlm", "undlm", "corosred"]

matrix_configs = [
    {"name": "mha_fp16_accum1_nochkpt", "n_heads": 2, "n_kv_heads": 2, "accum": 1, "chkpt": False, "precision": "fp16"},
    {"name": "gqa_fp16_accum1_nochkpt", "n_heads": 4, "n_kv_heads": 2, "accum": 1, "chkpt": False, "precision": "fp16"},
    {"name": "gqa_fp16_accum2_nochkpt", "n_heads": 4, "n_kv_heads": 2, "accum": 2, "chkpt": False, "precision": "fp16"},
    {"name": "gqa_fp16_accum1_chkpt",   "n_heads": 4, "n_kv_heads": 2, "accum": 1, "chkpt": True,  "precision": "fp16"},
    {"name": "gqa_fp32_accum1_nochkpt", "n_heads": 4, "n_kv_heads": 2, "accum": 1, "chkpt": False, "precision": "float32"},
    {"name": "gqa_bf16_accum1_nochkpt", "n_heads": 4, "n_kv_heads": 2, "accum": 1, "chkpt": False, "precision": "bf16"},
]

for paradigm in paradigms:
    print(f"\n--- Testing Paradigm: {paradigm.upper()} ---")
    for mcfg in matrix_configs:
        test_id = f"{paradigm}_{mcfg['name']}"
        tmp_ckpt = Path(f"/tmp/test_pretrain_{test_id}")
        shutil.rmtree(tmp_ckpt, ignore_errors=True)

        is_causal = paradigm in ["ar", "corosred"]
        use_lrh = paradigm == "corosred"

        cfg = {
            "paradigm": paradigm,
            "model": {
                "vocab_size": 128,
                "seq_len": 32,
                "d_model": 64,
                "n_layers": 2,
                "n_heads": mcfg["n_heads"],
                "n_kv_heads": mcfg["n_kv_heads"],
                "is_causal": is_causal,
                "use_reliability_head": use_lrh,
                "use_grad_checkpoint": mcfg["chkpt"],
            },
            "training": {
                "max_steps": 2,
                "batch_size": 2,
                "gradient_accumulation": mcfg["accum"],
                "precision": mcfg["precision"],
                "seed": 42,
                "max_lr": 1e-3,
                "warmup_steps": 1,
                "gradient_checkpointing": mcfg["chkpt"],
            },
            "data": {"synthetic": True},
            "checkpoint": {
                "checkpoint_dir": str(tmp_ckpt),
                "save_every_steps": 2,
            }
        }

        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        m = TelosTransformer(
            vocab_size=128,
            d_model=64,
            n_layers=2,
            n_heads=mcfg["n_heads"],
            n_kv_heads=mcfg["n_kv_heads"],
            is_causal=is_causal,
            use_reliability_head=use_lrh,
        )

        initial_weights = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}

        trainer = UnifiedPyTorchTrainer(paradigm, m, deepcopy(cfg), device_type="cuda")
        trainer.train()

        final_weights = {k: v.detach().cpu().clone() for k, v in trainer.model.state_dict().items()}

        # Verify finite parameters
        finite_params = all(torch.isfinite(v).all().item() for v in final_weights.values())
        assert finite_params, f"Non-finite parameters detected in {test_id}"

        # Verify parameter updates
        param_updated = False
        for k in initial_weights:
            diff = (final_weights[k] - initial_weights[k]).abs().max().item()
            if diff > 1e-6:
                param_updated = True
                break
        assert param_updated, f"No parameter updates detected in {test_id}"

        # Verify saved checkpoint
        saved_file = tmp_ckpt / "checkpoint_step_2.pt"
        assert saved_file.exists(), f"Checkpoint not saved for {test_id}"
        ckpt_data = torch.load(saved_file, map_location="cpu", weights_only=True)
        assert ckpt_data["global_step"] == 2, f"Invalid step in checkpoint: {ckpt_data['global_step']}"

        result_entry = {
            "test_id": test_id,
            "paradigm": paradigm,
            "config": mcfg,
            "finite_params": finite_params,
            "param_updated": param_updated,
            "checkpoint_verified": True,
            "status": "PASSED",
        }
        pretrain_results.append(result_entry)
        print(f"  [PASS] {test_id}")
        shutil.rmtree(tmp_ckpt, ignore_errors=True)

with open(LOG_DIR / "matrix_pretrain.json", "w") as f:
    json.dump(pretrain_results, f, indent=2)

# ==============================================================================
# SUITE 4: Posttraining Matrix (SFT & DPO with full, LoRA, and NF4 QLoRA)
# ==============================================================================
print("\n>>> SUITE 4: Posttraining Matrix (SFT & DPO) on Real CUDA")

posttrain_results = []
tok = load_tokenizer()
vocab_len = len(tok.get_vocab())
pt_cfg = TelosConfig(vocab_size=vocab_len, d_model=64, n_layers=2, n_heads=2, n_kv_heads=2, max_seq_len=32, is_causal=True)

pt_tmp_dir = Path("/tmp/test_posttrain_matrix")
shutil.rmtree(pt_tmp_dir, ignore_errors=True)
pt_tmp_dir.mkdir(parents=True, exist_ok=True)

pt_source = pt_tmp_dir / "base_pretrained.pt"
torch.manual_seed(101)
torch.cuda.manual_seed_all(101)
base_m = TelosTransformer(pt_cfg)
torch.save({
    "model_state_dict": base_m.state_dict(),
    "config": {"paradigm": "ar", "model": vars(pt_cfg)}
}, pt_source)

# Create synthetic SFT and DPO data
sft_file = pt_tmp_dir / "data_sft.jsonl"
dpo_file = pt_tmp_dir / "data_dpo.jsonl"

with open(sft_file, "w") as f:
    for i in range(10):
        f.write(json.dumps({"prompt": f"Task {i}: Code function", "response": f"def func_{i}(): return {i}"}) + "\n")

with open(dpo_file, "w") as f:
    for i in range(10):
        f.write(json.dumps({
            "prompt": f"Task {i}: Code function",
            "chosen": f"def func_{i}(): return {i}",
            "rejected": f"def broken(): pass"
        }) + "\n")

posttrain_cases = [
    {"method": "sft", "finetune": "full",  "precision": "fp16"},
    {"method": "sft", "finetune": "lora",  "precision": "fp16"},
    {"method": "sft", "finetune": "qlora", "precision": "fp16"},
    {"method": "dpo", "finetune": "full",  "precision": "fp16"},
    {"method": "dpo", "finetune": "lora",  "precision": "fp16"},
    {"method": "dpo", "finetune": "qlora", "precision": "fp16"},
]

for case in posttrain_cases:
    cid = f"{case['method']}_{case['finetune']}_{case['precision']}"
    out_dir = pt_tmp_dir / f"out_{cid}"
    data_file = sft_file if case["method"] == "sft" else dpo_file

    print(f"\n--- Testing Posttraining: {cid.upper()} ---")
    res_path = posttrain(
        pt_source,
        data_file,
        out_dir,
        method=case["method"],
        hardware="cuda",
        finetune=case["finetune"],
        lora_rank=4,
        max_steps=2,
        batch_size=1,
        max_length=16,
        save_every=1,
        learning_rate=0.002,
        precision=case["precision"],
        seed=42,
    )

    assert res_path.exists(), f"Posttrained checkpoint missing: {res_path}"
    loaded_ckpt = torch.load(res_path, map_location="cpu", weights_only=True)
    state = loaded_ckpt["model_state_dict"]

    # Verify all exported weights are finite
    assert all(torch.isfinite(v).all().item() for v in state.values()), f"Non-finite weights in {cid}"

    frozen_base_verified = None
    adapter_factors_fp32 = None
    reload_match = None

    if case["finetune"] in ["lora", "qlora"]:
        adapter_path = res_path.with_suffix(".adapter.pt")
        assert adapter_path.exists(), f"Adapter artifact missing: {adapter_path}"
        adapter_artifact = torch.load(adapter_path, map_location="cpu", weights_only=True)

        # 1. Verify FP32 adapter factors
        adapter_state = adapter_artifact["adapter_state_dict"]
        assert len(adapter_state) > 0, "Empty adapter state dict"
        adapter_factors_fp32 = all(v.dtype == torch.float32 for v in adapter_state.values())
        assert adapter_factors_fp32, "LoRA adapter weights must be stored in FP32"

        # 2. Verify non-adapted base parameters stayed strictly frozen
        base_state = torch.load(pt_source, map_location="cpu", weights_only=True)["model_state_dict"]
        emb_diff = (base_state["tok_embeddings.weight"] - state["tok_embeddings.weight"]).abs().max().item()
        assert emb_diff == 0.0, f"Base non-adapted embeddings drifted: {emb_diff}"
        frozen_base_verified = True

        # 3. Verify merged checkpoint reload vs adapter-only reload
        loaded_model, _, _ = load_model_from_checkpoint(res_path)
        loaded_model.eval()

        restored_model, _, _ = load_model_from_checkpoint(pt_source)
        load_adapter(restored_model, adapter_path, base_checkpoint=pt_source)
        restored_model.eval()

        test_toks = torch.tensor([[5, 12, 45, 23]], device="cpu")
        with torch.no_grad():
            y_merged = loaded_model(test_toks)
            y_restored = restored_model(test_toks)
        max_logits_diff = (y_merged - y_restored).abs().max().item()
        assert max_logits_diff < 1e-4, f"Merged vs adapter reload mismatch: {max_logits_diff}"
        reload_match = True

    posttrain_results.append({
        "case_id": cid,
        "method": case["method"],
        "finetune": case["finetune"],
        "precision": case["precision"],
        "checkpoint_exists": True,
        "finite_weights": True,
        "frozen_base_verified": frozen_base_verified,
        "adapter_factors_fp32": adapter_factors_fp32,
        "merged_vs_adapter_reload_match": reload_match,
        "status": "PASSED"
    })
    print(f"  [PASS] {cid}")

with open(LOG_DIR / "matrix_posttrain.json", "w") as f:
    json.dump(posttrain_results, f, indent=2)

shutil.rmtree(pt_tmp_dir, ignore_errors=True)

# ==============================================================================
# SUITE 5: Hardware Features, Optimizations & Flags
# ==============================================================================
print("\n>>> SUITE 5: Hardware Features & Optimizations")

features_results = {}

# 1. torch.compile on CUDA
print("\n--- Testing torch.compile on CUDA ---")
comp_cfg = {
    "paradigm": "ar",
    "model": {"vocab_size": 128, "seq_len": 32, "d_model": 64, "n_layers": 2, "n_heads": 2, "n_kv_heads": 2, "is_causal": True},
    "training": {
        "max_steps": 2, "batch_size": 2, "gradient_accumulation": 1,
        "precision": "fp16", "seed": 42, "max_lr": 1e-3, "warmup_steps": 1,
        "compile": True, "compile_mode": "default",
    },
    "data": {"synthetic": True},
    "checkpoint": {"checkpoint_dir": "/tmp/test_compile_cuda", "save_every_steps": 2}
}
shutil.rmtree("/tmp/test_compile_cuda", ignore_errors=True)
m_comp = TelosTransformer(vocab_size=128, d_model=64, n_layers=2, n_heads=2, n_kv_heads=2, is_causal=True)
trainer_comp = UnifiedPyTorchTrainer("ar", m_comp, comp_cfg, device_type="cuda")
trainer_comp.train()
features_results["torch_compile"] = {
    "enabled": True,
    "mode": "default",
    "status": "PASSED",
}
shutil.rmtree("/tmp/test_compile_cuda", ignore_errors=True)
print("  [PASS] torch.compile verified on CUDA.")

# 2. Packed Projections
print("\n--- Testing Packed Projections on CUDA ---")
torch.manual_seed(42)
ref_m = TelosTransformer(vocab_size=64, d_model=32, n_layers=1, n_heads=2, n_kv_heads=1, is_causal=True).cuda()
pack_m = deepcopy(ref_m)
pack_projections(pack_m)

tok_cuda = torch.randint(0, 64, (2, 8), device="cuda")
exp_out, act_out = ref_m(tok_cuda), pack_m(tok_cuda)
fwd_diff = (act_out - exp_out).abs().max().item()
assert fwd_diff < 1e-5, f"Packed forward diff too large: {fwd_diff}"

exp_out.square().mean().backward()
act_out.square().mean().backward()

emb_grad_diff = (ref_m.tok_embeddings.weight.grad - pack_m.tok_embeddings.weight.grad).abs().max().item()
assert emb_grad_diff < 1e-5, f"Packed embedding grad diff too large: {emb_grad_diff}"

qkv_grad = pack_m.layers[0].attn.qkv_proj.weight.grad.split(pack_m.layers[0].attn.qkv_sizes, 0)
qkv_diffs = {}
for name, grad in zip(('q_proj', 'k_proj', 'v_proj'), qkv_grad):
    ref_g = getattr(ref_m.layers[0].attn, name).weight.grad
    diff = (ref_g - grad).abs().max().item()
    assert diff < 1e-5, f"Packed {name} grad diff too large: {diff}"
    qkv_diffs[name] = diff

features_results["packed_projections"] = {
    "forward_max_diff": fwd_diff,
    "embedding_grad_max_diff": emb_grad_diff,
    "qkv_grad_max_diffs": qkv_diffs,
    "state_dict_compatible": pack_m.state_dict().keys() == ref_m.state_dict().keys(),
    "status": "PASSED",
}
del ref_m, pack_m, tok_cuda
torch.cuda.empty_cache()
print("  [PASS] Packed projections verified on CUDA.")

# 3. Tiled Vocabulary Loss
print("\n--- Testing Tiled Vocabulary Loss on CUDA ---")
torch.manual_seed(42)
hid_c = torch.randn(4, 16, 64, device="cuda", requires_grad=True)
w_c = torch.randn(1024, 64, device="cuda", requires_grad=True)
lbl_c = torch.randint(0, 1024, (4, 16), device="cuda")

exp_loss = F.cross_entropy((hid_c @ w_c.T).reshape(-1, 1024), lbl_c.flatten(), reduction="none").reshape(4, 16)
act_loss = tiled_cross_entropy(hid_c, w_c, lbl_c, chunk_size=128)
loss_diff = (act_loss - exp_loss).abs().max().item()
assert loss_diff < 1e-5, f"Tiled loss diff too large: {loss_diff}"

g_exp = torch.autograd.grad(exp_loss.mean(), (hid_c, w_c), retain_graph=True)
g_act = torch.autograd.grad(act_loss.mean(), (hid_c, w_c))
g_diffs = [(a - b).abs().max().item() for a, b in zip(g_exp, g_act)]
assert all(d < 1e-5 for d in g_diffs), f"Tiled loss grad diff too large: {g_diffs}"

features_results["tiled_vocab_loss"] = {
    "loss_max_diff": loss_diff,
    "grad_max_diffs": g_diffs,
    "status": "PASSED",
}
del hid_c, w_c, lbl_c
torch.cuda.empty_cache()
print("  [PASS] Tiled vocabulary loss verified on CUDA.")

# 4. Native GQA backward
print("\n--- Testing Native GQA on CUDA ---")
gqa_m = TelosTransformer(vocab_size=64, d_model=128, n_layers=1, n_heads=4, n_kv_heads=1, is_causal=True).cuda()
with torch.amp.autocast("cuda", dtype=torch.float16):
    gqa_loss = gqa_m(torch.randint(0, 64, (2, 16), device="cuda")).float().square().mean()
gqa_loss.backward()
k_grad_finite = gqa_m.layers[0].attn.k_proj.weight.grad.isfinite().all().item()
assert k_grad_finite, "GQA k_proj grad is not finite"
features_results["native_gqa"] = {
    "heads": 4, "kv_heads": 1,
    "k_proj_grad_finite": k_grad_finite,
    "status": "PASSED"
}
del gqa_m
torch.cuda.empty_cache()
print("  [PASS] Native GQA verified on CUDA.")

# 5. CUDA Prefetcher toggles
print("\n--- Testing CUDA Prefetcher Toggles ---")
data_np = np.arange(11 * 8, dtype=np.uint16).reshape(11, 8)
loader = CUDAPrefetcher(data_np, 9, 4, 8, 4, torch.device("cuda:0"), 100)
try:
    for start in (9, 2, 6):
        batch = loader.get()
        expected = data_np[(np.arange(4) + start) % 11].astype(np.int64)
        np.testing.assert_array_equal(batch.cpu().numpy(), expected)
finally:
    loader.close()
assert not loader.thread.is_alive()
features_results["cuda_prefetcher"] = {
    "wraparound_match": True,
    "clean_shutdown": True,
    "status": "PASSED",
}
print("  [PASS] CUDA Prefetcher toggles verified on CUDA.")

with open(LOG_DIR / "features_cuda.json", "w") as f:
    json.dump(features_results, f, indent=2)

# ==============================================================================
# SUITE 6: Interrupt & Restart Resume vs Uninterrupted Controls
# ==============================================================================
print("\n>>> SUITE 6: Interrupt & Restart Resume Verifications")

res_tmp = Path("/tmp/test_resume_suite")
shutil.rmtree(res_tmp, ignore_errors=True)
res_tmp.mkdir(parents=True, exist_ok=True)

# 1. Pretraining resume check
print("\n--- Testing Pretraining Resume Equivalence on CUDA ---")
pre_cfg = {
    "paradigm": "ar",
    "model": {"vocab_size": 128, "seq_len": 16, "d_model": 64, "n_layers": 2, "n_heads": 2, "n_kv_heads": 2, "is_causal": True},
    "training": {
        "max_steps": 4, "batch_size": 2, "gradient_accumulation": 2,
        "precision": "fp16", "seed": 777, "max_lr": 0.001, "warmup_steps": 1
    },
    "data": {"synthetic": True},
    "checkpoint": {"checkpoint_dir": str(res_tmp / "pre_out"), "save_every_steps": 2}
}

def make_pre_trainer():
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    m = TelosTransformer(vocab_size=128, d_model=64, n_layers=2, n_heads=2, n_kv_heads=2, is_causal=True)
    return UnifiedPyTorchTrainer("ar", m, deepcopy(pre_cfg), device_type="cuda")

# Control run (steps 1-4)
ctrl_trainer = make_pre_trainer()
ctrl_trainer.train()
ctrl_w = {k: v.cpu().clone() for k, v in ctrl_trainer.model.state_dict().items()}
ctrl_opt = ctrl_trainer.optimizer.state_dict()
ctrl_scale = ctrl_trainer.scaler.state_dict()["scale"] if ctrl_trainer.scaler else None

# Resumed run (load step 2, train steps 3-4)
res_trainer = make_pre_trainer()
res_trainer.load_checkpoint(res_tmp / "pre_out" / "checkpoint_step_2.pt")
res_trainer.train()
res_w = {k: v.cpu().clone() for k, v in res_trainer.model.state_dict().items()}
res_opt = res_trainer.optimizer.state_dict()
res_scale = res_trainer.scaler.state_dict()["scale"] if res_trainer.scaler else None

# Verify exact match
w_diffs = {k: (ctrl_w[k] - res_w[k]).abs().max().item() for k in ctrl_w}
max_w_diff = max(w_diffs.values())
assert max_w_diff == 0.0, f"Pretraining weights differed after resume: {w_diffs}"
assert ctrl_scale == res_scale, f"GradScaler scale differed: ctrl={ctrl_scale}, res={res_scale}"

pretrain_resume_record = {
    "max_weight_diff": max_w_diff,
    "scaler_scale_match": ctrl_scale == res_scale,
    "status": "PASSED"
}
with open(LOG_DIR / "resume_pretrain.json", "w") as f:
    json.dump(pretrain_resume_record, f, indent=2)
print(f"  [PASS] Pretraining resume verified (max diff={max_w_diff}, scaler match={ctrl_scale == res_scale}).")

# 2. Posttraining resume check (SFT & DPO)
print("\n--- Testing Posttraining Resume Equivalence on CUDA ---")
pt_res_records = {}

res_sft_file = res_tmp / "data_sft.jsonl"
res_dpo_file = res_tmp / "data_dpo.jsonl"

with open(res_sft_file, "w") as f:
    for i in range(10):
        f.write(json.dumps({"prompt": f"Task {i}: Code function", "response": f"def func_{i}(): return {i}"}) + "\n")

with open(res_dpo_file, "w") as f:
    for i in range(10):
        f.write(json.dumps({
            "prompt": f"Task {i}: Code function",
            "chosen": f"def func_{i}(): return {i}",
            "rejected": f"def broken(): pass"
        }) + "\n")

for mth in ["sft", "dpo"]:
    base_file = res_tmp / f"base_{mth}.pt"
    torch.manual_seed(123)
    torch.cuda.manual_seed_all(123)
    bm = TelosTransformer(pt_cfg)
    torch.save({"model_state_dict": bm.state_dict(), "config": {"paradigm": "ar", "model": vars(pt_cfg)}}, base_file)

    dat_file = res_sft_file if mth == "sft" else res_dpo_file
    opts = dict(method=mth, hardware="cuda", finetune="lora", lora_rank=4,
                max_steps=3, batch_size=1, max_length=16, save_every=1, learning_rate=0.002,
                precision="fp16", seed=42)

    ctrl_dir = res_tmp / f"{mth}_ctrl"
    res_dir = res_tmp / f"{mth}_resumed"

    f_ctrl = posttrain(base_file, dat_file, ctrl_dir, **opts)
    f_res = posttrain(base_file, dat_file, res_dir, resume=ctrl_dir / "checkpoint_step_1.resume.pt", **opts)

    st_ctrl = torch.load(f_ctrl, map_location="cpu", weights_only=True)["model_state_dict"]
    st_res = torch.load(f_res, map_location="cpu", weights_only=True)["model_state_dict"]

    diffs = {k: (st_ctrl[k] - st_res[k]).abs().max().item() for k in st_ctrl}
    max_d = max(diffs.values())
    assert max_d == 0.0, f"Posttraining {mth} weights differed after resume: {diffs}"
    pt_res_records[mth] = {"max_weight_diff": max_d, "status": "PASSED"}
    print(f"  [PASS] Posttraining {mth.upper()} resume verified (max diff={max_d}).")

with open(LOG_DIR / "resume_posttrain.json", "w") as f:
    json.dump(pt_res_records, f, indent=2)

shutil.rmtree(res_tmp, ignore_errors=True)

# ==============================================================================
# SUITE 7: Performance Benchmarks (Paired A/B/B/A Protocol)
# ==============================================================================
print("\n>>> SUITE 7: Performance Benchmarks (12M & 50M, seq 256/512, Paired A/B/B/A)")

def run_benchmark_run(model_name, d_model, n_layers, n_heads, seq_len, precision="fp16", compile_model=False, steps=20, warmup=5):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    cfg = {
        "paradigm": "ar",
        "model": {
            "vocab_size": 8192,
            "seq_len": seq_len,
            "d_model": d_model,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "n_kv_heads": n_heads,
            "is_causal": True,
        },
        "training": {
            "max_steps": steps,
            "batch_size": 4,
            "gradient_accumulation": 1,
            "precision": precision,
            "seed": 42,
            "max_lr": 1e-3,
            "warmup_steps": 1,
            "compile": compile_model,
            "compile_mode": "default",
        },
        "data": {"synthetic": True},
        "checkpoint": {"checkpoint_dir": f"/tmp/bench_{model_name}_{seq_len}_{int(time.time()*1000)}", "save_every_steps": 1000}
    }

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    m = TelosTransformer(vocab_size=8192, d_model=d_model, n_layers=n_layers, n_heads=n_heads, n_kv_heads=n_heads, is_causal=True)

    trainer = UnifiedPyTorchTrainer("ar", m, cfg, device_type="cuda")

    # Custom timing loop to record startup (step 1) and warmed individual latencies
    trainer.model.train()
    dataset_matrix = np.random.RandomState(42).randint(0, 8192, (1000, seq_len), dtype=np.uint16)
    idx_ptr = 0

    latencies = []
    startup_ms = 0.0

    for step in range(1, steps + 1):
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        # Batch slice
        batch = torch.from_numpy(dataset_matrix[idx_ptr:idx_ptr+4].astype(np.int64)).to(trainer.device)
        idx_ptr = (idx_ptr + 4) % len(dataset_matrix)

        trainer.optimizer.zero_grad()
        if trainer.use_amp:
            with torch.amp.autocast("cuda", dtype=trainer.amp_dtype):
                loss, _ = trainer._execute_microbatch(batch, compute_metrics=False)
        else:
            loss, _ = trainer._execute_microbatch(batch, compute_metrics=False)

        if trainer.use_scaler:
            trainer.scaler.scale(loss).backward()
            trainer.scaler.unscale_(trainer.optimizer)
            nn.utils.clip_grad_norm_(trainer.model.parameters(), trainer.grad_clip)
            trainer.scaler.step(trainer.optimizer)
            trainer.scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(trainer.model.parameters(), trainer.grad_clip)
            trainer.optimizer.step()

        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0

        if step == 1:
            startup_ms = dt_ms
        elif step > warmup:
            latencies.append(dt_ms)

    shutil.rmtree(cfg["checkpoint"]["checkpoint_dir"], ignore_errors=True)

    latencies_arr = np.array(latencies)
    peak_allocated_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
    peak_reserved_mb = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 2)

    return {
        "model": model_name,
        "seq_len": seq_len,
        "precision": precision,
        "compile": compile_model,
        "startup_ms": round(startup_ms, 2),
        "warmed_steps": len(latencies),
        "mean_latency_ms": round(float(np.mean(latencies_arr)), 2),
        "median_latency_ms": round(float(np.median(latencies_arr)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies_arr, 95)), 2),
        "p99_latency_ms": round(float(np.percentile(latencies_arr, 99)), 2),
        "min_latency_ms": round(float(np.min(latencies_arr)), 2),
        "max_latency_ms": round(float(np.max(latencies_arr)), 2),
        "tokens_per_step": 4 * seq_len,
        "warmed_throughput_tok_s": round(float((4 * seq_len) / (np.median(latencies_arr) / 1000.0)), 1),
        "peak_vram_allocated_mb": peak_allocated_mb,
        "peak_vram_reserved_mb": peak_reserved_mb,
    }

benchmarks_data = {}

# 12M Paired A/B/B/A runs: A = seq 256, B = seq 512
print("\n--- Running 12M Model Paired A/B/B/A Benchmarks ---")
m12_params = {"model_name": "12M", "d_model": 256, "n_layers": 13, "n_heads": 4}

print("  12M Run 1 (A: seq 256)...")
r12_a1 = run_benchmark_run(**m12_params, seq_len=256)
print(f"    Startup: {r12_a1['startup_ms']} ms | Median: {r12_a1['median_latency_ms']} ms | Peak VRAM: {r12_a1['peak_vram_allocated_mb']} MB")

print("  12M Run 2 (B: seq 512)...")
r12_b1 = run_benchmark_run(**m12_params, seq_len=512)
print(f"    Startup: {r12_b1['startup_ms']} ms | Median: {r12_b1['median_latency_ms']} ms | Peak VRAM: {r12_b1['peak_vram_allocated_mb']} MB")

print("  12M Run 3 (B: seq 512)...")
r12_b2 = run_benchmark_run(**m12_params, seq_len=512)
print(f"    Startup: {r12_b2['startup_ms']} ms | Median: {r12_b2['median_latency_ms']} ms | Peak VRAM: {r12_b2['peak_vram_allocated_mb']} MB")

print("  12M Run 4 (A: seq 256)...")
r12_a2 = run_benchmark_run(**m12_params, seq_len=256)
print(f"    Startup: {r12_a2['startup_ms']} ms | Median: {r12_a2['median_latency_ms']} ms | Peak VRAM: {r12_a2['peak_vram_allocated_mb']} MB")

benchmarks_data["12M_paired_abba"] = {
    "order": ["A (seq 256)", "B (seq 512)", "B (seq 512)", "A (seq 256)"],
    "runs": [r12_a1, r12_b1, r12_b2, r12_a2],
    "aggregated": {
        "seq_256": {
            "startup_ms_mean": round((r12_a1["startup_ms"] + r12_a2["startup_ms"]) / 2, 2),
            "median_latency_ms_mean": round((r12_a1["median_latency_ms"] + r12_a2["median_latency_ms"]) / 2, 2),
            "p95_latency_ms_mean": round((r12_a1["p95_latency_ms"] + r12_a2["p95_latency_ms"]) / 2, 2),
            "throughput_tok_s_mean": round((r12_a1["warmed_throughput_tok_s"] + r12_a2["warmed_throughput_tok_s"]) / 2, 1),
            "peak_vram_mb": max(r12_a1["peak_vram_allocated_mb"], r12_a2["peak_vram_allocated_mb"]),
        },
        "seq_512": {
            "startup_ms_mean": round((r12_b1["startup_ms"] + r12_b2["startup_ms"]) / 2, 2),
            "median_latency_ms_mean": round((r12_b1["median_latency_ms"] + r12_b2["median_latency_ms"]) / 2, 2),
            "p95_latency_ms_mean": round((r12_b1["p95_latency_ms"] + r12_b2["p95_latency_ms"]) / 2, 2),
            "throughput_tok_s_mean": round((r12_b1["warmed_throughput_tok_s"] + r12_b2["warmed_throughput_tok_s"]) / 2, 1),
            "peak_vram_mb": max(r12_b1["peak_vram_allocated_mb"], r12_b2["peak_vram_allocated_mb"]),
        }
    }
}

# 50M Paired A/B/B/A runs: A = seq 256, B = seq 512
print("\n--- Running 50M Model Paired A/B/B/A Benchmarks ---")
m50_params = {"model_name": "50M", "d_model": 512, "n_layers": 14, "n_heads": 8}

print("  50M Run 1 (A: seq 256)...")
r50_a1 = run_benchmark_run(**m50_params, seq_len=256)
print(f"    Startup: {r50_a1['startup_ms']} ms | Median: {r50_a1['median_latency_ms']} ms | Peak VRAM: {r50_a1['peak_vram_allocated_mb']} MB")

print("  50M Run 2 (B: seq 512)...")
r50_b1 = run_benchmark_run(**m50_params, seq_len=512)
print(f"    Startup: {r50_b1['startup_ms']} ms | Median: {r50_b1['median_latency_ms']} ms | Peak VRAM: {r50_b1['peak_vram_allocated_mb']} MB")

print("  50M Run 3 (B: seq 512)...")
r50_b2 = run_benchmark_run(**m50_params, seq_len=512)
print(f"    Startup: {r50_b2['startup_ms']} ms | Median: {r50_b2['median_latency_ms']} ms | Peak VRAM: {r50_b2['peak_vram_allocated_mb']} MB")

print("  50M Run 4 (A: seq 256)...")
r50_a2 = run_benchmark_run(**m50_params, seq_len=256)
print(f"    Startup: {r50_a2['startup_ms']} ms | Median: {r50_a2['median_latency_ms']} ms | Peak VRAM: {r50_a2['peak_vram_allocated_mb']} MB")

benchmarks_data["50M_paired_abba"] = {
    "order": ["A (seq 256)", "B (seq 512)", "B (seq 512)", "A (seq 256)"],
    "runs": [r50_a1, r50_b1, r50_b2, r50_a2],
    "aggregated": {
        "seq_256": {
            "startup_ms_mean": round((r50_a1["startup_ms"] + r50_a2["startup_ms"]) / 2, 2),
            "median_latency_ms_mean": round((r50_a1["median_latency_ms"] + r50_a2["median_latency_ms"]) / 2, 2),
            "p95_latency_ms_mean": round((r50_a1["p95_latency_ms"] + r50_a2["p95_latency_ms"]) / 2, 2),
            "throughput_tok_s_mean": round((r50_a1["warmed_throughput_tok_s"] + r50_a2["warmed_throughput_tok_s"]) / 2, 1),
            "peak_vram_mb": max(r50_a1["peak_vram_allocated_mb"], r50_a2["peak_vram_allocated_mb"]),
        },
        "seq_512": {
            "startup_ms_mean": round((r50_b1["startup_ms"] + r50_b2["startup_ms"]) / 2, 2),
            "median_latency_ms_mean": round((r50_b1["median_latency_ms"] + r50_b2["median_latency_ms"]) / 2, 2),
            "p95_latency_ms_mean": round((r50_b1["p95_latency_ms"] + r50_b2["p95_latency_ms"]) / 2, 2),
            "throughput_tok_s_mean": round((r50_b1["warmed_throughput_tok_s"] + r50_b2["warmed_throughput_tok_s"]) / 2, 1),
            "peak_vram_mb": max(r50_b1["peak_vram_allocated_mb"], r50_b2["peak_vram_allocated_mb"]),
        }
    }
}

# Precision comparisons (12M seq 512): FP16 vs BF16 vs FP32
print("\n--- Running 12M Precision Comparison (FP16 vs BF16 vs FP32) ---")
p_fp16 = run_benchmark_run(**m12_params, seq_len=512, precision="fp16")
p_bf16 = run_benchmark_run(**m12_params, seq_len=512, precision="bf16")
p_fp32 = run_benchmark_run(**m12_params, seq_len=512, precision="float32")

benchmarks_data["precision_comparison_12m_512"] = {
    "fp16": p_fp16,
    "bf16": p_bf16,
    "fp32": p_fp32,
    "bf16_slowdown_vs_fp16": round(p_bf16["median_latency_ms"] / p_fp16["median_latency_ms"], 2),
    "fp32_slowdown_vs_fp16": round(p_fp32["median_latency_ms"] / p_fp16["median_latency_ms"], 2),
}
print(f"  FP16: {p_fp16['median_latency_ms']} ms | BF16: {p_bf16['median_latency_ms']} ms | FP32: {p_fp32['median_latency_ms']} ms")

# Compilation comparison (12M seq 512): Eager vs torch.compile
print("\n--- Running 12M Compilation Comparison (Eager vs Compiled) ---")
c_eager = run_benchmark_run(**m12_params, seq_len=512, precision="fp16", compile_model=False, steps=25)
c_comp = run_benchmark_run(**m12_params, seq_len=512, precision="fp16", compile_model=True, steps=25)

benchmarks_data["compilation_comparison_12m_512"] = {
    "eager": c_eager,
    "compiled": c_comp,
    "compile_speedup": round(c_eager["median_latency_ms"] / c_comp["median_latency_ms"], 2),
}
print(f"  Eager: {c_eager['median_latency_ms']} ms | Compiled: {c_comp['median_latency_ms']} ms | Speedup: {benchmarks_data['compilation_comparison_12m_512']['compile_speedup']}x")

with open(LOG_DIR / "benchmarks_perf.json", "w") as f:
    json.dump(benchmarks_data, f, indent=2)

print("\n" + "=" * 80)
print("ALL TEST SUITES AND BENCHMARKS COMPLETED SUCCESSFULLY!")
print("Finished:", time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()))
print("Logs saved in:", str(LOG_DIR))
print("=" * 80)
EOF

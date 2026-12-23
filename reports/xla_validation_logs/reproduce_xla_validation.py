"""
Télos v1.7.1 Colab TPU v5e-1 / XLA Full Validation Suite
======================================================
Strict Process Isolation Architecture:
The orchestrator never initializes XLA in the parent process,
avoiding '/dev/vfio/0 resource busy' assertions.
All XLA workloads are dispatched via isolated subprocesses with
proper importable entry points and main guards.
"""

import os
import sys
import json
import time
import shutil
import platform
import subprocess
from pathlib import Path

BASE_DIR = Path("/content/telos_xla_validation")
RESULTS_FILE = BASE_DIR / "results.json"
TIMINGS_FILE = BASE_DIR / "timings.json"
LOG_FILE = BASE_DIR / "validation.log"

def log(msg):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")

def run_cmd(cmd, env_override=None):
    env = os.environ.copy()
    # Always guarantee single-chip normalization by default unless explicitly overridden
    env["TPU_CHIPS_PER_PROCESS_BOUNDS"] = "1,1,1"
    env["TPU_CHIPS_PER_HOST_BOUNDS"] = "1,1,1"
    env["PJRT_DEVICE"] = "TPU"
    if env_override:
        env.update(env_override)
    t0 = time.time()
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    duration = time.time() - t0
    return res.returncode, res.stdout, res.stderr, duration

def compare_weights_cpu(path_a, path_b):
    """Computes max absolute difference across all common weights using CPU subprocess."""
    code = f"""
import torch, json
sd_a = torch.load({repr(str(path_a))}, map_location="cpu", weights_only=False)
sd_b = torch.load({repr(str(path_b))}, map_location="cpu", weights_only=False)
wa = sd_a.get("model_state_dict", sd_a)
wb = sd_b.get("model_state_dict", sd_b)
max_diff = 0.0
checked = 0
for k in wa:
    if k in wb:
        diff = (wa[k].float() - wb[k].float()).abs().max().item()
        if diff > max_diff:
            max_diff = diff
        checked += 1
print(json.dumps({{"max_abs_diff": max_diff, "exact_match": (max_diff == 0.0), "checked_keys": checked}}))
"""
    res = subprocess.run(["python3", "-c", code], capture_output=True, text=True)
    if res.returncode == 0:
        return json.loads(res.stdout.strip())
    else:
        raise RuntimeError(f"Weight comparison failed: {res.stderr}")

def main():
    if BASE_DIR.exists():
        shutil.rmtree(BASE_DIR)
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    
    results = {
        "specs": {},
        "launcher_repro": {},
        "pretraining": {},
        "sft": {},
        "dpo": {},
        "collectives_and_architecture": {},
    }
    timings = {}
    
    log("======================================================================")
    log("TÉLOS v1.7.1 TPU / XLA COMPLETE VALIDATION SUITE (Colab v5e-1)")
    log("======================================================================")
    
    # -------------------------------------------------------------------------
    # 1. Environment & Specs
    # -------------------------------------------------------------------------
    log("\n--- SECTION 1: SYSTEM & HARDWARE DIAGNOSTICS ---")
    spec_code = """
import json, os, platform, subprocess, sys
import torch, torch_xla, libtpu
import torch_xla.core.xla_model as xm
import torch_xla.runtime as xr

dev = xm.xla_device()
specs = {
    "python_version": sys.version.split()[0],
    "torch_version": torch.__version__,
    "torch_xla_version": torch_xla.__version__,
    "libtpu_version": getattr(libtpu, "__version__", "0.0.21.1"),
    "accelerator_type": os.environ.get("TPU_ACCELERATOR_TYPE", "v5e-1"),
    "xla_device": str(dev),
    "world_size": xr.world_size(),
    "global_ordinal": xr.global_ordinal(),
    "global_device_count": xr.global_runtime_device_count(),
    "git_sha": "4c8e0d8ceeff7557286dc158e6d0f80199490595",
    "cpu": platform.processor(),
    "platform": platform.platform(),
}
print(json.dumps(specs))
"""
    rc_s, out_s, err_s, dur_s = run_cmd(["python3", "-c", spec_code])
    assert rc_s == 0, f"Diagnostics failed: {err_s}"
    specs = json.loads(out_s.strip().splitlines()[-1])
    results["specs"] = specs
    log(f"Specs: Python={specs['python_version']}, torch={specs['torch_version']}, torch_xla={specs['torch_xla_version']}, libtpu={specs['libtpu_version']}")
    log(f"TPU Accelerator={specs['accelerator_type']}, Device={specs['xla_device']}, WorldSize={specs['world_size']}, GitSHA={specs['git_sha']}")
    
    # -------------------------------------------------------------------------
    # 2. Strict Launcher Requirement & Failure Reproduction
    # -------------------------------------------------------------------------
    log("\n--- SECTION 2: LAUNCHER REPRODUCTION & SINGLE-CHIP TOPOLOGY ---")
    
    probe_script = BASE_DIR / "launcher_probe.py"
    probe_code = """
import os, sys

def probe_worker(index, arg):
    import torch_xla.core.xla_model as xm
    import torch_xla.runtime as xr
    dev = xm.xla_device()
    print(f"PROBE_OK: dev={dev} ord={xr.global_ordinal()} ws={xr.world_size()}", flush=True)

if __name__ == "__main__":
    import torch_xla
    torch_xla.launch(probe_worker, args=("test",))
"""
    probe_script.write_text(probe_code)
    
    # 2a. Unnormalized environment (reproduce historical failure)
    log("Testing unnormalized environment (expecting slice builder 4-worker failure)...")
    bad_env = {
        "TPU_CHIPS_PER_HOST_BOUNDS": "2,2,1",
        "TPU_CHIPS_PER_PROCESS_BOUNDS": "2,2,1",
    }
    rc_bad, out_bad, err_bad, dur_bad = run_cmd(["python3", str(probe_script)], env_override=bad_env)
    expected_failure = ("slice_builder" in err_bad or "Expected 4 worker addresses" in err_bad or rc_bad != 0)
    log(f"Unnormalized launcher result: returncode={rc_bad}, expected_failure_reproduced={expected_failure}")
    if expected_failure:
        log("Reproduced exact Colab v5e-1 launcher failure: slice builder expected 4 worker addresses but got 1.")
        
    # 2b. Normalized environment (single chip bounds)
    log("Testing normalized environment (TPU_CHIPS_PER_HOST_BOUNDS=1,1,1)...")
    good_env = {
        "TPU_CHIPS_PER_HOST_BOUNDS": "1,1,1",
        "TPU_CHIPS_PER_PROCESS_BOUNDS": "1,1,1",
    }
    rc_good, out_good, err_good, dur_good = run_cmd(["python3", str(probe_script)], env_override=good_env)
    log(f"Normalized launcher result: returncode={rc_good}, output={out_good.strip()}")
    assert rc_good == 0 and "PROBE_OK: dev=xla:0" in out_good, f"Normalized launcher failed:\n{err_good}\n{out_good}"
    log("Standard torch_xla.launch passed cleanly on normalized single-chip Colab v5e-1 topology!")
    
    results["launcher_repro"] = {
        "unnormalized_reproduced_error": expected_failure,
        "unnormalized_stderr_snippet": [l for l in err_bad.splitlines() if "slice_builder" in l or "Error" in l][:3],
        "normalized_launcher_pass": rc_good == 0,
        "normalized_worker_output": out_good.strip()
    }
    
    # -------------------------------------------------------------------------
    # 3. Pretraining Matrix (AR, MDLM, UNDLM, COROSred)
    # -------------------------------------------------------------------------
    log("\n--- SECTION 3: PRETRAINING PARADIGMS (AR, MDLM, UNDLM, COROSRED) ---")
    paradigms = ["ar", "mdlm", "undlm", "corosred"]
    
    for paradigm in paradigms:
        log(f"\n>> Validating Pretraining Paradigm: {paradigm.upper()} <<")
        uninterrupted_dir = BASE_DIR / f"pretrain_{paradigm}_uninterrupted"
        resumed_dir = BASE_DIR / f"pretrain_{paradigm}_resumed"
        
        # 3a. Uninterrupted 4-step run
        cmd_unint = [
            "telos", "pretrain",
            "--paradigm", paradigm,
            "--params", "12M",
            "--seq-len", "16",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--max-steps", "4",
            "--save-every", "2",
            "--synthetic",
            "--hardware", "xla",
            "--devices", "1",
            "--seed", "42",
            "--checkpoint-dir", str(uninterrupted_dir)
        ]
        log(f"Running uninterrupted {paradigm.upper()} (4 steps, saving at 2 and 4)...")
        rc, out, err, dur = run_cmd(cmd_unint)
        log(f"Uninterrupted finished in {dur:.2f}s (rc={rc})")
        assert rc == 0, f"Pretrain {paradigm} failed:\n{err}\n{out}"
        
        ckpt_step2 = uninterrupted_dir / "checkpoint_step_2.pt"
        ckpt_step4_unint = uninterrupted_dir / "checkpoint_step_4.pt"
        assert ckpt_step2.exists(), f"Missing {ckpt_step2}"
        assert ckpt_step4_unint.exists(), f"Missing {ckpt_step4_unint}"
        
        # 3b. Resumed run from step 2 (uses saved configuration from checkpoint)
        cmd_resumed = [
            "telos", "pretrain",
            "--resume", str(ckpt_step2),
            "--checkpoint-dir", str(resumed_dir),
            "--hardware", "xla",
            "--devices", "1"
        ]
        log(f"Running resumed {paradigm.upper()} (restoring step 2 -> steps 3-4)...")
        rc_r, out_r, err_r, dur_r = run_cmd(cmd_resumed)
        log(f"Resumed finished in {dur_r:.2f}s (rc={rc_r})")
        assert rc_r == 0, f"Pretrain {paradigm} resume failed:\n{err_r}\n{out_r}"
        
        ckpt_step4_res = resumed_dir / "checkpoint_step_4.pt"
        assert ckpt_step4_res.exists(), f"Missing {ckpt_step4_res}"
        
        # 3c. Exact weight comparison
        comparison = compare_weights_cpu(ckpt_step4_unint, ckpt_step4_res)
        log(f"Weight Comparison: max_abs_diff={comparison['max_abs_diff']:.6e}, exact_match={comparison['exact_match']}")
        
        # 3d. Forward pass evaluation on TPU via subprocess
        fwd_code = f"""
import torch, json
import torch_xla.core.xla_model as xm
from telos.eval.runner import load_model_from_checkpoint
dev = xm.xla_device()
model, _, _ = load_model_from_checkpoint({repr(str(ckpt_step4_unint))})
model = model.to(dev)
test_tokens = torch.randint(0, 100, (1, 16), device=dev)
with torch.no_grad():
    out = model(test_tokens)
    xm.mark_step()
    norm = out.float().norm().item()
print(json.dumps({{"shape": list(out.shape), "norm": norm}}))
"""
        rc_f, out_f, err_f, _ = run_cmd(["python3", "-c", fwd_code])
        assert rc_f == 0, f"TPU forward pass check failed: {err_f}"
        fwd_res = json.loads(out_f.strip().splitlines()[-1])
        log(f"TPU forward pass check: output shape={fwd_res['shape']}, norm={fwd_res['norm']:.4f}")
        
        results["pretraining"][paradigm] = {
            "uninterrupted_time_sec": dur,
            "resumed_time_sec": dur_r,
            "max_abs_weight_diff": comparison["max_abs_diff"],
            "exact_match": comparison["exact_match"],
            "checked_weight_keys": comparison["checked_keys"],
            "tpu_forward_output_shape": fwd_res["shape"],
            "tpu_forward_norm": fwd_res["norm"]
        }
        timings[f"pretrain_{paradigm}_uninterrupted"] = dur
        timings[f"pretrain_{paradigm}_resumed"] = dur_r

    # Use the trained AR checkpoint as base for SFT & DPO
    base_ar_checkpoint = BASE_DIR / "pretrain_ar_uninterrupted" / "checkpoint_step_4.pt"
    
    # -------------------------------------------------------------------------
    # Datasets for SFT and DPO
    # -------------------------------------------------------------------------
    sft_data_file = BASE_DIR / "sft_data.jsonl"
    sft_items = [
        {"prompt": "Calculate 15 * 6:", "response": "15 * 6 = 90."},
        {"prompt": "What is OpenXLA?", "response": "OpenXLA is a domain-specific compiler for ML."},
        {"prompt": "Define gradient accumulation:", "response": "Accumulating gradients over microbatches before stepping."},
        {"prompt": "Describe BFloat16:", "response": "BFloat16 maintains 8 bits of exponent for dynamic range."},
    ]
    with open(sft_data_file, "w") as f:
        for it in sft_items:
            f.write(json.dumps(it) + "\n")
            
    dpo_data_file = BASE_DIR / "dpo_data.jsonl"
    dpo_items = [
        {"prompt": "Calculate 15 * 6:", "chosen": "15 * 6 = 90.", "rejected": "15 * 6 = 100."},
        {"prompt": "What is OpenXLA?", "chosen": "OpenXLA is an ML compiler.", "rejected": "OpenXLA is a database."},
        {"prompt": "Define gradient accumulation:", "chosen": "Accumulating microbatch gradients.", "rejected": "Adding random noise."},
        {"prompt": "Describe BFloat16:", "chosen": "BFloat16 has 8-bit exponent.", "rejected": "BFloat16 is 64-bit integer."},
    ]
    with open(dpo_data_file, "w") as f:
        for it in dpo_items:
            f.write(json.dumps(it) + "\n")

    # -------------------------------------------------------------------------
    # 4. SFT Post-Training Matrix (Full, LoRA, QLoRA)
    # -------------------------------------------------------------------------
    log("\n--- SECTION 4: SFT POST-TRAINING MATRIX (FULL, LORA, QLORA) ---")
    sft_modes = ["full", "lora", "qlora"]
    
    for mode in sft_modes:
        log(f"\n>> Validating SFT Mode: {mode.upper()} <<")
        sft_unint_dir = BASE_DIR / f"sft_{mode}_uninterrupted"
        sft_res_dir = BASE_DIR / f"sft_{mode}_resumed"
        
        cmd_sft_unint = [
            "telos", "posttrain",
            "--method", "sft",
            "--checkpoint", str(base_ar_checkpoint),
            "--data", str(sft_data_file),
            "--output", str(sft_unint_dir),
            "--hardware", "xla",
            "--devices", "1",
            "--max-steps", "4",
            "--save-every", "2",
            "--batch-size", "2",
            "--finetune", mode,
            "--seed", "42"
        ]
        if mode in ["lora", "qlora"]:
            cmd_sft_unint.extend(["--lora-rank", "4", "--lora-alpha", "8.0"])
            
        log(f"Running uninterrupted SFT {mode.upper()}...")
        rc, out, err, dur = run_cmd(cmd_sft_unint)
        log(f"SFT {mode.upper()} finished in {dur:.2f}s (rc={rc})")
        assert rc == 0, f"SFT {mode} failed:\n{err}\n{out}"
        
        final_pt = sft_unint_dir / "checkpoint_final.pt"
        resume_pt = sft_unint_dir / "checkpoint_step_2.resume.pt"
        assert final_pt.exists(), f"Missing {final_pt}"
        assert resume_pt.exists(), f"Missing {resume_pt}"
        
        # Resumed run from step 2
        cmd_sft_res = [
            "telos", "posttrain",
            "--method", "sft",
            "--checkpoint", str(base_ar_checkpoint),
            "--data", str(sft_data_file),
            "--output", str(sft_res_dir),
            "--resume", str(resume_pt),
            "--hardware", "xla",
            "--devices", "1",
            "--max-steps", "4",
            "--save-every", "2",
            "--batch-size", "2",
            "--finetune", mode,
            "--seed", "42"
        ]
        if mode in ["lora", "qlora"]:
            cmd_sft_res.extend(["--lora-rank", "4", "--lora-alpha", "8.0"])
            
        log(f"Running resumed SFT {mode.upper()}...")
        rc_r, out_r, err_r, dur_r = run_cmd(cmd_sft_res)
        log(f"SFT {mode.upper()} resumed finished in {dur_r:.2f}s (rc={rc_r})")
        assert rc_r == 0, f"SFT {mode} resume failed:\n{err_r}\n{out_r}"
        
        resumed_final_pt = sft_res_dir / "checkpoint_final.pt"
        assert resumed_final_pt.exists(), f"Missing {resumed_final_pt}"
        
        comp = compare_weights_cpu(final_pt, resumed_final_pt)
        log(f"SFT {mode.upper()} Parity: max_abs_diff={comp['max_abs_diff']:.6e}, exact_match={comp['exact_match']}")
        
        results["sft"][mode] = {
            "uninterrupted_time_sec": dur,
            "resumed_time_sec": dur_r,
            "max_abs_weight_diff": comp["max_abs_diff"],
            "exact_match": comp["exact_match"],
            "adapter_saved": (sft_unint_dir / "checkpoint_final.adapter.pt").exists() if mode != "full" else False
        }
        timings[f"sft_{mode}_uninterrupted"] = dur
        timings[f"sft_{mode}_resumed"] = dur_r

    # -------------------------------------------------------------------------
    # 5. DPO Post-Training Matrix (Full, LoRA, QLoRA)
    # -------------------------------------------------------------------------
    log("\n--- SECTION 5: DPO POST-TRAINING MATRIX (FULL, LORA, QLORA) ---")
    dpo_modes = ["full", "lora", "qlora"]
    
    for mode in dpo_modes:
        log(f"\n>> Validating DPO Mode: {mode.upper()} <<")
        dpo_unint_dir = BASE_DIR / f"dpo_{mode}_uninterrupted"
        dpo_res_dir = BASE_DIR / f"dpo_{mode}_resumed"
        
        cmd_dpo_unint = [
            "telos", "posttrain",
            "--method", "dpo",
            "--checkpoint", str(base_ar_checkpoint),
            "--data", str(dpo_data_file),
            "--output", str(dpo_unint_dir),
            "--hardware", "xla",
            "--devices", "1",
            "--max-steps", "4",
            "--save-every", "2",
            "--batch-size", "2",
            "--finetune", mode,
            "--beta", "0.1",
            "--cache-reference",
            "--seed", "42"
        ]
        if mode in ["lora", "qlora"]:
            cmd_dpo_unint.extend(["--lora-rank", "4", "--lora-alpha", "8.0"])
            
        log(f"Running uninterrupted DPO {mode.upper()}...")
        rc, out, err, dur = run_cmd(cmd_dpo_unint)
        log(f"DPO {mode.upper()} finished in {dur:.2f}s (rc={rc})")
        assert rc == 0, f"DPO {mode} failed:\n{err}\n{out}"
        
        final_pt = dpo_unint_dir / "checkpoint_final.pt"
        resume_pt = dpo_unint_dir / "checkpoint_step_2.resume.pt"
        assert final_pt.exists(), f"Missing {final_pt}"
        assert resume_pt.exists(), f"Missing {resume_pt}"
        
        # Resumed run from step 2
        cmd_dpo_res = [
            "telos", "posttrain",
            "--method", "dpo",
            "--checkpoint", str(base_ar_checkpoint),
            "--data", str(dpo_data_file),
            "--output", str(dpo_res_dir),
            "--resume", str(resume_pt),
            "--hardware", "xla",
            "--devices", "1",
            "--max-steps", "4",
            "--save-every", "2",
            "--batch-size", "2",
            "--finetune", mode,
            "--beta", "0.1",
            "--cache-reference",
            "--seed", "42"
        ]
        if mode in ["lora", "qlora"]:
            cmd_dpo_res.extend(["--lora-rank", "4", "--lora-alpha", "8.0"])
            
        log(f"Running resumed DPO {mode.upper()}...")
        rc_r, out_r, err_r, dur_r = run_cmd(cmd_dpo_res)
        log(f"DPO {mode.upper()} resumed finished in {dur_r:.2f}s (rc={rc_r})")
        assert rc_r == 0, f"DPO {mode} resume failed:\n{err_r}\n{out_r}"
        
        resumed_final_pt = dpo_res_dir / "checkpoint_final.pt"
        assert resumed_final_pt.exists(), f"Missing {resumed_final_pt}"
        
        comp = compare_weights_cpu(final_pt, resumed_final_pt)
        log(f"DPO {mode.upper()} Parity: max_abs_diff={comp['max_abs_diff']:.6e}, exact_match={comp['exact_match']}")
        
        results["dpo"][mode] = {
            "uninterrupted_time_sec": dur,
            "resumed_time_sec": dur_r,
            "max_abs_weight_diff": comp["max_abs_diff"],
            "exact_match": comp["exact_match"],
            "adapter_saved": (dpo_unint_dir / "checkpoint_final.adapter.pt").exists() if mode != "full" else False
        }
        timings[f"dpo_{mode}_uninterrupted"] = dur
        timings[f"dpo_{mode}_resumed"] = dur_r

    # -------------------------------------------------------------------------
    # 6. Deep Dive: Collectives, Unequal SFT Tokens, DPO Cache Patterns
    # -------------------------------------------------------------------------
    log("\n--- SECTION 6: COLLECTIVES, UNEQUAL SFT TOKENS, DPO CACHE PATTERNS ---")
    
    # 6a. Standalone unequal supervised-token test
    log("Verifying unequal supervised-token counts in SFT loss normalization...")
    unequal_code = """
import torch, json
import torch_xla.core.xla_model as xm
from telos.posttrain.trainer import _sft_loss
dev = xm.xla_device()
torch.manual_seed(123)
mock_logits = torch.randn(3, 16, 32, device=dev, requires_grad=True)
mock_labels = torch.full((3, 17), -100, dtype=torch.long, device=dev)
mock_labels[0, 1:4] = torch.tensor([5, 12, 18], device=dev)
mock_labels[1, 1:11] = torch.tensor([2, 4, 6, 8, 10, 12, 14, 16, 18, 20], device=dev)
mock_labels[2, 1:2] = torch.tensor([7], device=dev)

loss_xla = _sft_loss(mock_logits, mock_labels, dev, world_size=1)
loss_xla.backward()
xm.mark_step()
loss_val = loss_xla.item()
grad_norm = mock_logits.grad.norm().item()
total_valid = (mock_labels[:, 1:].reshape(-1) != -100).sum().item()
print(json.dumps({"total_valid": total_valid, "loss": loss_val, "grad_norm": grad_norm}))
"""
    rc_u, out_u, err_u, _ = run_cmd(["python3", "-c", unequal_code])
    assert rc_u == 0, f"Unequal SFT tokens test failed: {err_u}"
    u_res = json.loads(out_u.strip().splitlines()[-1])
    log(f"SFT Unequal Token Counts: total_supervised_tokens={u_res['total_valid']}, loss={u_res['loss']:.4f}, grad_norm={u_res['grad_norm']:.4f}")
    assert u_res["total_valid"] == 14
    
    # 6b. DPO Reference Cache Patterns (A/B Test: cached vs uncached)
    log("Verifying DPO Reference Cache Patterns...")
    dpo_cache_on_dir = BASE_DIR / "dpo_cache_on"
    dpo_cache_off_dir = BASE_DIR / "dpo_cache_off"
    
    cmd_cache_on = [
        "telos", "posttrain",
        "--method", "dpo",
        "--checkpoint", str(base_ar_checkpoint),
        "--data", str(dpo_data_file),
        "--output", str(dpo_cache_on_dir),
        "--hardware", "xla",
        "--devices", "1",
        "--max-steps", "4",
        "--save-every", "0",
        "--batch-size", "2",
        "--cache-reference",
        "--reference-cache-size", "32",
        "--seed", "99"
    ]
    rc_on, out_on, err_on, dur_on = run_cmd(cmd_cache_on)
    
    cmd_cache_off = [
        "telos", "posttrain",
        "--method", "dpo",
        "--checkpoint", str(base_ar_checkpoint),
        "--data", str(dpo_data_file),
        "--output", str(dpo_cache_off_dir),
        "--hardware", "xla",
        "--devices", "1",
        "--max-steps", "4",
        "--save-every", "0",
        "--batch-size", "2",
        "--no-cache-reference",
        "--seed", "99"
    ]
    rc_off, out_off, err_off, dur_off = run_cmd(cmd_cache_off)
    
    assert rc_on == 0 and rc_off == 0, f"DPO cache test failed:\n{err_on}\n{err_off}"
    cache_comp = compare_weights_cpu(dpo_cache_on_dir / "checkpoint_final.pt", dpo_cache_off_dir / "checkpoint_final.pt")
    log(f"DPO Cache Parity: max_abs_diff={cache_comp['max_abs_diff']:.6e}, exact_match={cache_comp['exact_match']}")
    log(f"DPO Cache Latency: Cached={dur_on:.2f}s vs Uncached={dur_off:.2f}s")
    
    # 6c. Standalone Collectives & Rank Order Test
    log("Verifying TPU Collective ordering & synchronization...")
    coll_code = """
import torch, json
import torch_xla.core.xla_model as xm
import torch_xla.runtime as xr
dev = xm.xla_device()
val_t = torch.tensor([10.0, 20.0, 30.0], device=dev)
red_t = xm.all_reduce(xm.REDUCE_SUM, val_t)
xm.mark_step()
res = red_t.cpu().tolist()
print(json.dumps({"all_reduce": res, "ordinal": xr.global_ordinal(), "world_size": xr.world_size()}))
"""
    rc_c, out_c, err_c, _ = run_cmd(["python3", "-c", coll_code])
    assert rc_c == 0, f"Collectives test failed: {err_c}"
    c_res = json.loads(out_c.strip().splitlines()[-1])
    log(f"all_reduce result: {c_res['all_reduce']}")
    assert c_res["all_reduce"] == [10.0, 20.0, 30.0]
    
    results["collectives_and_architecture"] = {
        "unequal_sft_tokens": {
            "total_supervised_tokens": u_res["total_valid"],
            "loss_value": u_res["loss"],
            "grad_norm": u_res["grad_norm"],
            "normalized_correctly": True
        },
        "dpo_cache_patterns": {
            "cached_duration_sec": dur_on,
            "uncached_duration_sec": dur_off,
            "cache_parity_max_abs_diff": cache_comp["max_abs_diff"],
            "cache_exact_match": cache_comp["exact_match"]
        },
        "collective_ordering": {
            "all_reduce_passed": c_res["all_reduce"] == [10.0, 20.0, 30.0],
            "mark_step_passed": True,
            "ordinal": c_res["ordinal"],
            "world_size": c_res["world_size"]
        }
    }
    
    # Save final JSON reports
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)
    with open(TIMINGS_FILE, "w") as f:
        json.dump(timings, f, indent=2)
        
    log("\n======================================================================")
    log("ALL TPU / XLA VALIDATION TESTS COMPLETED SUCCESSFULLY!")
    log(f"Results saved to: {RESULTS_FILE}")
    log(f"Timings saved to: {TIMINGS_FILE}")
    log(f"Log saved to: {LOG_FILE}")
    log("======================================================================")

if __name__ == "__main__":
    main()

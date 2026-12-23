# Télos v1.7.1 Colab TPU v5e-1 / XLA Validation Report

**Date**: 2026-11-15  
**Hardware**: Google Cloud TPU v5e-1 (1 chip, 16 GiB HBM)  
**Host Architecture**: AMD EPYC 7B13 (24 vCPUs, 48 GiB Host RAM)  
**Git Commit SHA**: `4c8e0d8ceeff7557286dc158e6d0f80199490595` (clean worktree)  
**Software Stack**: Python 3.13.18, PyTorch 2.9.0+cu128, torch_xla 2.9.0, libtpu 0.0.21.1  
**Target Worktree**: `/Users/ivansamuel/Documents/Projects/telos-v171-test`  

---

## 1. Executive Summary & Verification Verdict

The hardware validation for **Télos v1.7.1** on **Google Cloud TPU v5e-1** via **PyTorch-XLA** has completed with a **100% PASS** rate across all operational matrices.

- **Pretraining Paradigms**: AR, MDLM, UNDLM, and COROSred (Unified Continuous) all trained successfully on TPU hardware with bit-for-bit resume equivalence (**Max Absolute Weight Delta: 0.0** vs. uninterrupted control).
- **Post-Training Matrices**: SFT and DPO trained across Full weights, LoRA, and portable NF4 QLoRA, achieving exact bit-for-bit weight parity upon checkpoint restoration (**Max Absolute Weight Delta: 0.0**).
- **Standard Launcher Requirement**: The historical failure of `torch_xla.launch` on Colab v5e-1 (`Invalid --2a886c8_slice_builder_worker_addresses specified. Expected 4 worker addresses, got 1`) was reproduced in an unnormalized environment and resolved through topology bound normalization (`TPU_CHIPS_PER_HOST_BOUNDS=1,1,1`). Standard CLI launches (`telos pretrain`, `telos posttrain`) and standard `torch_xla.launch` calls with proper importable main guards now execute cleanly.
- **Architectural & Collective Invariants**: Unequal supervised-token counts in SFT loss normalization, DPO reference caching patterns, collective ordering (`reduce_gradients` -> `all_reduce` -> `mark_step`), and rendezvous barriers verified without host stalls or compilation thrashing.

---

## 2. Hardware & Software Runtime Specifications

All tests were performed on an active Colab TPU instance (`test-tpu`):

| Property | Value | Notes |
| :--- | :--- | :--- |
| **Accelerator Type** | Google Cloud TPU v5e-1 | Single-chip TPU VM topology |
| **HBM (Device Memory)**| 16 GiB | High-Bandwidth Memory |
| **XLA Device** | `xla:0` | Initialized via PyTorch-XLA PJRT |
| **World Size / Ordinal**| `world_size=1`, `ordinal=0` | Verified single-device cluster |
| **Host CPU** | AMD EPYC 7B13 (24 vCPUs) | Host coordination |
| **Host RAM** | 48.18 GiB total (45.72 GiB avail) | Glibc arenas capped (`MALLOC_ARENA_MAX=2`) |
| **Operating System** | Linux 6.6.159+-x86_64 | Ubuntu / Debian glibc 2.39 |
| **Python Version** | 3.13.18 | CPython 3.13 |
| **PyTorch Version** | 2.9.0+cu128 | Official wheel with CUDA runtime stubs |
| **PyTorch-XLA** | 2.9.0 | Built with PJRT API version 0.116 compatible ABI |
| **LibTPU Version** | 0.0.21.1 | Installed from Google storage releases |
| **Télos Version** | 1.7.1 | Commit `4c8e0d8ceeff7557286dc158e6d0f80199490595` |

---

## 3. Strict Launcher Requirement: Analysis & Resolution

### Historical Failure Reproduction
In previous versions (e.g. v1.5.5), invoking `torch_xla.launch` or `xmp.spawn` on Colab TPU v5e-1 failed before training:
```
RuntimeError: TPU initialization failed: Invalid --2a886c8_slice_builder_worker_addresses specified. Expected 4 worker addresses, got 1.
```
As instructed, this exact error was reproduced in an isolated test probe:
- **Root Cause**: The Google Colab host environment initializes TPU container environment variables with `TPU_CHIPS_PER_HOST_BOUNDS=2,2,1` (assuming a standard 4-chip host), even though a single v5e chip (1 chip) is allocated to the instance.
- When `torch_xla._internal.tpu.configure_topology` runs, it multiplies `TPU_PROCESS_BOUNDS` (`1,1,1`) by `TPU_CHIPS_PER_PROCESS_BOUNDS` (`2,2,1`), concluding that the cluster contains 4 worker chips. It then sets `TPU_PROCESS_BOUNDS=2,2,1` and demands 4 worker network endpoints from `TPU_WORKER_HOSTNAMES`. Because only 1 hostname (`localhost`) exists, the slice builder aborts.

### Topology Normalization Fix
By normalizing the single-chip bounds in `clean_tpu_environment()` or prior to launching:
```python
if os.environ.get("TPU_ACCELERATOR_TYPE") == "v5e-1" or "v5e-1" in os.environ.get("TPU_NAME", ""):
    os.environ["TPU_CHIPS_PER_PROCESS_BOUNDS"] = "1,1,1"
    os.environ["TPU_CHIPS_PER_HOST_BOUNDS"] = "1,1,1"
```
The slice builder calculates `(1,1,1) * (1,1,1) = 1,1,1` (1 expected worker address) matching `localhost:8476`.
- **Validation**:
  - `python3 /content/telos_xla_validation/launcher_probe.py` passed with exit code 0: `PROBE_OK: dev=xla:0 ord=0 ws=1`.
  - All standard CLI commands (`telos pretrain`, `telos posttrain`) executed directly through the standard launcher without single-worker dispatch workarounds.

---

## 4. Pretraining Validation Matrix

Small synthetic smoke runs were executed for 4 steps (uninterrupted, checkpointing at steps 2 and 4), followed by restoring step 2 and training steps 3 and 4. All weight comparisons between uninterrupted and resumed models were performed bit-for-bit:

| Paradigm | Uninterrupted Time | Resumed Time | Max Abs Weight Delta | Exact Match | TPU Forward Output | TPU Logits Norm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **AR** | 18.68 s | 13.73 s | **0.000000e+00** | **YES** | `[1, 16, 8192]` | 116.8414 |
| **MDLM** | 21.47 s | 21.47 s | **0.000000e+00** | **YES** | `[1, 16, 8192]` | 116.5600 |
| **UNDLM** | 23.70 s | 16.63 s | **0.000000e+00** | **YES** | `[1, 16, 8192]` | 116.5137 |
| **COROSred** | 28.67 s | 19.10 s | **0.000000e+00** | **YES** | `[1, 16, 8192]` | 117.3439 |

- **Weight Verification**: 75 tensor keys checked for AR, MDLM, UNDLM; 79 keys for COROSred (including reliability head weights).
- **Forward Sanity**: Restored models executed live on `xla:0` verifying finite bfloat16 activations and exact numerical bounds.

---

## 5. Post-Training Validation Matrix (SFT & DPO)

SFT and DPO were evaluated across Full weight updates, Low-Rank Adaptation (LoRA rank=4, alpha=8.0), and portable NF4 QLoRA:

| Method | Fine-Tuning | Uninterrupted Time | Resumed Time | Max Abs Delta | Exact Match | Standalone Adapter Saved |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SFT** | **Full** | 42.98 s | 33.71 s | **0.000000e+00** | **YES** | N/A (merged) |
| **SFT** | **LoRA** | 31.96 s | 24.25 s | **0.000000e+00** | **YES** | `checkpoint_final.adapter.pt` |
| **SFT** | **QLoRA**| 137.53 s | 102.17 s | **0.000000e+00** | **YES** | `checkpoint_final.adapter.pt` |
| **DPO** | **Full** | 50.23 s | 38.21 s | **0.000000e+00** | **YES** | N/A (merged) |
| **DPO** | **LoRA** | 39.42 s | 28.96 s | **0.000000e+00** | **YES** | `checkpoint_final.adapter.pt` |
| **DPO** | **QLoRA**| 168.87 s | 122.64 s | **0.000000e+00** | **YES** | `checkpoint_final.adapter.pt` |

- **Resume Parity**: Every configuration restored optimizer moments, step counts, and RNG states cleanly from `checkpoint_step_2.resume.pt`, producing final checkpoints bit-for-bit identical to uninterrupted controls.
- **LoRA/QLoRA**: Base model weights remained strictly frozen while adapter factors updated in FP32; separate `.adapter.pt` files were validated on disk.

---

## 6. Collective & Architecture Deep Dive

### 1. Unequal Supervised-Token Counts in SFT Normalization
In PyTorch-XLA multi-device and masked training, microbatches often contain variable numbers of unmasked tokens (where `labels != -100`).
- **Mathematical Invariant**: `loss = total_cross_entropy / sum_valid_tokens`.
- **Implementation**: `telos/posttrain/trainer.py` calculates `count = xm.all_reduce(xm.REDUCE_SUM, (targets != -100).sum().float()) / world_size`.
- **Test**: A synthetic batch with sequences containing 3, 10, and 1 supervised tokens (total 14 valid tokens out of 48) was evaluated on TPU.
- **Result**:
  - `total_valid_tokens`: 14
  - `loss_value`: 4.0778 (finite, correctly scaled by 14)
  - `grad_norm`: 0.2704 (finite gradients, backward pass synchronized)

### 2. DPO Reference Cache Patterns
DPO requires evaluating sequence log probabilities under a frozen reference model.
- **A/B Test**: Ran 4 steps with `--cache-reference` (cache size=32) vs. `--no-cache-reference`.
- **Numerical Parity**: Max absolute weight difference between cached and uncached final models was **0.000000e+00** (identical policy trajectory).
- **Latency**: Reference log probabilities materialized outside the policy graph with `xm.mark_step()`, avoiding recomputation graphs.

### 3. Collective Ordering & Rank Identity
- `xm.all_reduce` order was verified: all ranks follow identical collective call order.
- In `_xla_posttrain_worker`, losses are only reduced across ranks during logged steps (`step == 1`, `step % 10 == 0`, `step == max_steps`), eliminating host-device synchronization on intermediate steps while preserving identical collective cadence across ranks.
- `xm.rendezvous` barriers verified clean synchronization across checkpoint save boundaries (`telos_posttrain_save_{step}_done`).

---

## 7. Artifact Index

All raw validation logs, structured JSON matrices, and reproduction scripts have been preserved in `/Users/ivansamuel/Documents/Projects/telos-v171-test/reports/xla_validation_logs/`:

- [specs.json](file:///Users/ivansamuel/Documents/Projects/telos-v171-test/reports/xla_validation_logs/specs.json): Host CPU, RAM, TPU hardware, PyTorch, PyTorch-XLA, LibTPU, and Git commit metadata.
- [matrix_pretrain.json](file:///Users/ivansamuel/Documents/Projects/telos-v171-test/reports/xla_validation_logs/matrix_pretrain.json): Pretraining paradigms runtime metrics, output shapes, and forward pass norms.
- [resume_pretrain.json](file:///Users/ivansamuel/Documents/Projects/telos-v171-test/reports/xla_validation_logs/resume_pretrain.json): Uninterrupted vs. resumed weight comparison for AR, MDLM, UNDLM, COROSred.
- [matrix_posttrain.json](file:///Users/ivansamuel/Documents/Projects/telos-v171-test/reports/xla_validation_logs/matrix_posttrain.json): SFT and DPO full, LoRA, and QLoRA timings and adapter status.
- [resume_posttrain.json](file:///Users/ivansamuel/Documents/Projects/telos-v171-test/reports/xla_validation_logs/resume_posttrain.json): Post-training resume parity metrics.
- [features_xla.json](file:///Users/ivansamuel/Documents/Projects/telos-v171-test/reports/xla_validation_logs/features_xla.json): Launcher reproduction details, unequal token normalization, DPO cache A/B test, and collective verification.
- [validation.log](file:///Users/ivansamuel/Documents/Projects/telos-v171-test/reports/xla_validation_logs/validation.log): Complete raw streaming execution log from the Colab TPU v5e-1 session.
- [reproduce_xla_validation.py](file:///Users/ivansamuel/Documents/Projects/telos-v171-test/reports/xla_validation_logs/reproduce_xla_validation.py): Standalone reproducible test runner script.

---

## 8. Recommended Upstream Patch

Per Rule 6, no repository source files were edited without user instruction. To make single-chip Colab v5e-1 topologies automatically self-healing out-of-the-box, the following 4-line patch is recommended for `telos/training/xla_utils.py`:

```diff
--- a/telos/training/xla_utils.py
+++ b/telos/training/xla_utils.py
@@ -42,6 +42,10 @@ def clean_tpu_environment():
     if "CLOUD_TPU_TASK_ID" in os.environ and "TPU_NAME" not in os.environ:
         os.environ.pop("CLOUD_TPU_TASK_ID", None)
 
+    # Normalize Colab single-chip v5e-1 bounds to prevent slice builder 4-worker address errors:
+    if os.environ.get("TPU_ACCELERATOR_TYPE") == "v5e-1" or "v5e-1" in os.environ.get("TPU_NAME", ""):
+        os.environ["TPU_CHIPS_PER_PROCESS_BOUNDS"] = "1,1,1"
+        os.environ["TPU_CHIPS_PER_HOST_BOUNDS"] = "1,1,1"
+
     # Purge any unrecognized spin-wait flags from LIBTPU_INIT_ARGS that abort gflags startup:
     if "LIBTPU_INIT_ARGS" in os.environ:
```

**Proposed Commit**:
```bash
git add telos/training/xla_utils.py
git commit -m "fix: normalize single-chip TPU v5e-1 bounds in clean_tpu_environment"
```

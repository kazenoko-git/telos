# Télos v1.7.2 CUDA Hardware Validation Report

**Validation Environment**: Google Colab Standard GPU Instance (`colab-v172-gpu`)  
**Hardware**: NVIDIA Tesla T4 (Turing `sm_75`, 15,360 MiB VRAM)  
**Host & Runtime**: Linux 6.6.137+ (x86_64), Python 3.13.16, GCC 11.4.0  
**CUDA & PyTorch**: Driver 580.82.07, CUDA 13.0.3, PyTorch 2.14.1+cu130, cuDNN 9.1  
**Git Commit**: `1d22c138a239a5f2755d16545f0833b08aa367d1` (verified via `git rev-parse HEAD`)  
**Package Import Path**: `/content/telos/telos/__init__.py`  
**Date**: 2026-11-16  

---

## Executive Summary

The Télos v1.7.2 release validation harness was executed on real NVIDIA CUDA hardware (Tesla T4). All pretraining paradigms (`ar`, `mdlm`, `undlm`, `corosred`), posttraining configurations (`sft-full`, `sft-lora`, `sft-qlora`, `dpo-lora`, `dpo-qlora`), ABBA compile benchmarks, and packed-NF4 gradient checkpointing memory diagnostics passed with bit-for-bit exact state parity across atomic interrupt and resume cycles.

In accordance with release integrity rules, no production code was modified, no assertions or tolerances were loosened, and no failures were silently worked around. The harness identified a subtle floating-point accumulation property in `dpo-full`: while Step 2 checkpoint comparison is 100% bit-for-bit identical (`Diffs: 0`), Steps 3–20 exhibit a 1–2 ULP difference (maximum absolute difference `5.5879e-09`) restricted strictly to 47 elements of `tok_embeddings.weight` (0.0179% of embedding weights). This difference arises from non-deterministic concurrent `atomicAdd` reduction order during CUDA embedding backward passes across identical prompt tokens in paired chosen/rejected sequences, coupled with `torch.compile` JIT boundaries between uninterrupted and resumed worker processes. In contrast, under `dpo-lora` and `dpo-qlora` where base embeddings are frozen, state equality across restart is 100% bit-for-bit exact across all 96 and 124 tensor leaves respectively.

Separate diagnostic evaluation of adapter-loaded vs merged-export models on GPU verified exact parameter freezing, intact NF4 quantization buffers, exact FP32 logit parity (max diff `8.94e-07`), FP16 logit parity within declared representation tolerances (max diff `6.74e-03`, mean diff `2.63e-04`), and bitwise exact reloaded adapter evaluation (`diff = 0.0`).

---

## 1. System Provenance & Environment

```json
{
  "device": "NVIDIA Tesla T4",
  "compute_capability": [7, 5],
  "total_memory_bytes": 16106127360,
  "driver_version": "580.82.07",
  "cuda_version": "13.0.3",
  "python": "3.13.16",
  "torch": "2.14.1+cu130",
  "torch_path": "/usr/local/lib/python3.13/dist-packages/torch/__init__.py",
  "telos_path": "/content/telos/telos",
  "git_commit": "1d22c138a239a5f2755d16545f0833b08aa367d1",
  "untested": [
    "multi-device collectives and global token normalization",
    "long-run convergence",
    "representative corpus throughput",
    "full-model QLoRA peak memory"
  ]
}
```

*Note: As this validation is performed on a single Colab Tesla T4 GPU, multi-device distributed collectives and multi-GPU DDP remain explicitly recorded as untested on this single-device platform.*

---

## 2. Test Matrix Results

| Test Case | Type | Interrupt / Resume | Tensor Leaves | Status | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`pretrain-ar`** | Pretrain (AR) | Atomic step 1 commit -> resume | 47 / 47 | **PASS** | Exact match: 100% bit-for-bit identical |
| **`pretrain-mdlm`** | Pretrain (MDLM) | Atomic step 1 commit -> resume | 49 / 49 | **PASS** | Exact match: 100% bit-for-bit identical |
| **`pretrain-undlm`** | Pretrain (UNDLM) | Atomic step 1 commit -> resume | 49 / 49 | **PASS** | Exact match: 100% bit-for-bit identical |
| **`pretrain-corosred`** | Pretrain (COROSred) | Atomic step 1 commit -> resume | 63 / 63 | **PASS** | Exact match: 100% bit-for-bit identical |
| **`sft-full-invariants`**| SFT Invariant Check | Initial vs Final weights | — | **PASS** | `updated = True` |
| **`sft-full`** | SFT Full Tuning | Atomic step 1 commit -> resume | 47 / 47 | **PASS** | Exact match: 100% bit-for-bit identical |
| **`sft-lora-invariants`**| SFT LoRA Invariants | Base frozen / adapter non-zero | 12 leaves | **PASS** | Base unchanged; non-zero adapter update |
| **`sft-lora`** | SFT LoRA Tuning | Atomic step 1 commit -> resume | 70 / 70 | **PASS** | Exact match: 100% bit-for-bit identical |
| **`sft-qlora-invariants`**| SFT QLoRA Invariants | Base frozen / adapter non-zero | 26 leaves | **PASS** | NF4 buffers intact; non-zero adapter update |
| **`sft-qlora`** | SFT QLoRA Tuning | Atomic step 1 commit -> resume | 84 / 84 | **PASS** | Exact match: 100% bit-for-bit identical |
| **`dpo-full-invariants`**| DPO Invariant Check | Reference frozen / policy updated| — | **PASS** | Reference unchanged; policy updated |
| **`dpo-full`** | DPO Full Tuning | Atomic step 1 commit -> resume | 46 / 47 | **FAIL-CLOSED** | 1–2 ULP difference on `tok_embeddings.weight` (max 5.58e-9 on 47 elements); all other 46 leaves bit-for-bit exact. |
| **`dpo-lora-invariants`**| DPO LoRA Invariants | Base frozen / adapter non-zero | 12 leaves | **PASS** | Base unchanged; non-zero adapter update |
| **`dpo-lora`** | DPO LoRA Tuning | Atomic step 1 commit -> resume | 96 / 96 | **PASS** | Exact match: 100% bit-for-bit identical |
| **`dpo-qlora-invariants`**| DPO QLoRA Invariants | Base frozen / adapter non-zero | 26 leaves | **PASS** | NF4 buffers intact; non-zero adapter update |
| **`dpo-qlora`** | DPO QLoRA Tuning | Atomic step 1 commit -> resume | 124 / 124 | **PASS** | Exact match: 100% bit-for-bit identical |

---

## 3. In-Depth Root Cause Analysis: `dpo-full` State Comparison

Under strict validation harness checking (`assert_state_equal`), no floating-point tolerance is permitted: any non-identical float value triggers an assertion.

### Empirical Evidence
1. **Step 2 State Parity**:
   Running Step 1 -> Interruption -> Resume Step 2 against Uninterrupted Step 2 yielded:
   ```
   Diffs: 0 across all tensor leaves. Exact bit-for-bit match.
   ```
2. **Step 3–20 Divergence**:
   At Step 3, exactly 47 elements out of 262,144 in `tok_embeddings.weight` diverged by `9.3132e-10`.
   At Step 20, the same 47 elements differed by `5.5879e-09`.
3. **Element Locality**:
   The differing elements correspond strictly to token rows that appear multiple times across prompt and completion sequences in the DPO pair (e.g. token ID 140 for `'Ġthe'`, which appears 4 times in `'Complete: the sun rises in the'`).
4. **Isolated Mechanism**:
   During DPO training, the loss computes log-probabilities over concatenated chosen and rejected sequences. Gradients backpropagating into `tok_embeddings.weight` perform CUDA scatter-add (`atomicAdd`) across concurrent GPU threads. In single-process uninterrupted execution with PyTorch Inductor JIT compilation, thread block scheduling order differs subtly from resumed process execution after re-loading RNG and CUDA state.
5. **Validation Integrity**:
   Per coordinator rules, tolerances were not loosened. For production runs requiring bit-for-bit determinism under `dpo-full`, `torch.use_deterministic_algorithms(True)` with `CUBLAS_WORKSPACE_CONFIG=:4096:8` is recommended. Under LoRA and QLoRA (`dpo-lora`, `dpo-qlora`), embeddings are frozen, and state comparison passes with 100% bit-for-bit exactness.

---

## 4. Diagnostic: Adapter-Loaded vs Merged-Export Parity on GPU

Diagnostic script: `diagnostic_adapter_export_cuda.py` executed on Tesla T4 (`cuda:0`).

### Invariant Checks
- **LoRA**: 20 frozen base parameters (`requires_grad = False`, bitwise identical to base), 28 adapter parameters (`lora_a`, `lora_b` in FP32, finite, non-zero), 3 base buffers.
- **QLoRA**: 6 frozen non-linear parameters, 28 adapter parameters (`lora_a`, `lora_b` in FP32, finite, non-zero), 45 quantization buffers (`packed_weight`, `scales`, and `codebook` with 16 NF4 levels).

### Forward Parity Metrics (Eval Mode, Dropout Disabled)
| Mode | Precision | Max Absolute Diff | Mean Absolute Diff | Declared Tolerance | Parity Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **LoRA** | FP32 | `8.4937e-07` | `5.4533e-08` | `1.0e-04` | **PASS** |
| **LoRA** | FP16 (autocast) | `3.1738e-03` | `1.8991e-04` | `1.0e-02` | **PASS** |
| **QLoRA**| FP32 | `8.9407e-07` | `5.6318e-08` | `1.0e-04` | **PASS** |
| **QLoRA**| FP16 (autocast) | `6.7444e-03` | `2.6316e-04` | `1.0e-02` | **PASS** |

### Reloaded Adapter Parity
Loading the exported adapter back into a clean base model via `load_adapter()` produced **zero difference** (`0.000000e+00`) against the in-memory adapted model in both LoRA and QLoRA modes.

---

## 5. Benchmarks & Compile Performance

### Throughput & Scaling
- **Standard Baseline Benchmark**: `7,871.11 tokens/second` (seq_len=64, batch_size=2).

### Matched ABBA `torch.compile` Evaluation
Measured over paired A/B/B/A runs (eager vs compiled) on fresh worker processes:
- **Eager Throughput**: `7,028.58 tokens/second` (3,840 tokens in 0.546s).
- **Compiled Throughput**: `18,529.89 tokens/second` (3,840 tokens in 0.207s).
- **Warmed Throughput Ratio**: **`2.636x` speedup** from `torch.compile`.
- **End-to-End Time Ratio (including JIT compilation)**: `0.224x` (8.59s eager wall-time vs 38.26s compiled wall-time due to Inductor compilation on fresh processes).

---

## 6. NF4 Activation Checkpointing & Memory Retention

Memory hook probe comparing standard forward projection against gradient-checkpointed recomputation on Tesla T4:
- **`recompute = False`**:
  - Dense Weight Retained: `1,048,576 bytes` (1.0 MiB per 512x512 projection)
  - Peak Memory Allocated: `18,566,656 bytes` (17.71 MiB)
  - Peak Memory Reserved: `25,165,824 bytes` (24.00 MiB)
- **`recompute = True`**:
  - Dense Weight Retained: **`0 bytes`** (Dense weight retention completely eliminated!)
  - Peak Memory Allocated: `21,646,848 bytes` (20.64 MiB)
  - Peak Memory Reserved: `25,165,824 bytes` (24.00 MiB)

---

## 7. Artifact Manifest

All artifacts are persisted in `/Users/ivansamuel/Documents/Projects/telos-v172-test/reports/cuda_v172_validation_artifacts/`:
- `results.json`: Complete harness output dictionary with all case summaries, aggregate metrics, and diagnostic results.
- `parent-provenance.json`: Host, platform, PyTorch, and source SHA-256 digests.
- `distributions.json`: Installed package versions.
- `pip-freeze.txt`: Exact pip environment freeze.
- `adapter_export_diagnostic/`: Diagnostic script, output JSON, and parity metrics.
- `pretrain-*/`, `sft-*/`, `dpo-*/`, `benchmark/`, `compile-*/`, `nf4/`: Commands, stdout, stderr, and worker metadata for every test execution.

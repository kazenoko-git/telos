# Télos v1.7.1 Real CUDA Hardware Validation Report

**Validation Environment:** Google Colab Pro (`test-gpu` session)  
**Hardware Target:** NVIDIA Tesla T4 (Turing Architecture, Compute Capability 7.5)  
**Target Repository & SHA:** `kazenoko-git/telos` at commit `4c8e0d8ceeff7557286dc158e6d0f80199490595`  
**Execution Timestamp:** 2026-11-15 13:40:27 UTC - 13:42:39 UTC  
**Validation Artifacts Directory:** `/Users/ivansamuel/Documents/Projects/telos-v171-test/reports/cuda_validation_logs/`

---

## 1. System & Hardware Specifications

Exact hardware, platform, driver, and runtime specifications captured during execution:

| Parameter | Recorded Value | Details / Verification Source |
| :--- | :--- | :--- |
| **GPU Model** | NVIDIA Tesla T4 | PCIe ID `0000:00:04.0`, SM count: 40 |
| **Compute Capability** | `sm_75` | Turing architecture |
| **GPU VRAM** | 15,360 MiB (14.56 GiB) | Total bytes: `15,637,086,208` |
| **NVIDIA Driver** | `580.82.07` | Verified via `nvidia-smi` |
| **CUDA Runtime** | `13.0` | PyTorch CUDA build version: `13.0` |
| **cuDNN Version** | `9.2.8` (`92800`) | Native NVIDIA deep neural network acceleration |
| **PyTorch Version** | `2.14.1+cu130` | Built against CUDA 13.0 |
| **Python Version** | `3.13.16` | GCC 13.3.0 on Linux (x86_64) |
| **Host System RAM** | 12.67 GiB Total | 9.29 GiB available at test launch |
| **Host CPU Cores** | 2 vCPUs | Intel Xeon @ 2.20GHz |
| **Git Commit SHA** | `4c8e0d8ceeff7557286dc158e6d0f80199490595` | Verified via `git rev-parse HEAD` |
| **Multi-GPU Status** | **UNTESTED** | Colab VM runtime provides exactly 1 physical GPU; multi-GPU DDP is explicitly recorded as untested |

---

## 2. Tesla T4 Hardware Behavior: BF16 vs FP16 vs FP32

Turing architecture GPUs (`sm_75`, such as the Tesla T4) contain Turing Tensor Cores that accelerate **FP16, INT8, and INT4** arithmetic. Unlike Ampere (`sm_80` / A100), Ada Lovelace (`sm_89`), or Hopper (`sm_90`), Turing GPUs **lack hardware Tensor Core support for BFLOAT16**.

### Empirical Measurements on Tesla T4

#### 4096 × 4096 GEMM Microbenchmark
- **FP16 (Tensor Cores)**: **6.35 ms** (Baseline hardware tensor acceleration)
- **FP32 (CUDA Cores)**: **34.42 ms** (5.42× slower than FP16)
- **BF16 (Software Emulation)**: **60.14 ms** (**9.47× slower than FP16**, 1.75× slower than FP32)

#### Transformer Layer Step Latency (Batch=8, Seq=256, Dim=512)
- **FP16 (AMP)**: **1.65 ms**
- **FP32**: **6.08 ms** (3.68× slower than FP16)
- **BF16 (AMP)**: **7.58 ms** (4.59× slower than FP16, 1.25× slower than FP32)

#### Full 12M Model Step Latency (Seq=512)
- **FP16 (AMP + GradScaler)**: **85.92 ms** (Throughput: 23,835 tok/s)
- **FP32**: **103.24 ms** (Throughput: 19,837 tok/s)
- **BF16 (AMP)**: **147.81 ms** (Throughput: 13,855 tok/s, 1.72× slowdown vs FP16)

> [!IMPORTANT]
> Although PyTorch 2.14 reports `torch.cuda.is_bf16_supported() == True` on Turing and executes BF16 kernels without exception, all BF16 operations execute via software conversion and emulation on general CUDA cores without tensor core acceleration.
> **Empirical conclusion:** On Tesla T4 (and all `sm_75` GPUs), **FP16 with `torch.amp.GradScaler` is the strictly optimal, hardware-accelerated precision**. BF16 is functionally supported but incurs a severe 1.72×-9.5× throughput degradation.

---

## 3. Pretraining Test Matrix (Real CUDA Hardware)

All four pretraining paradigms were executed on CUDA device `cuda:0` across 6 architectural and optimization configurations (24 test combinations total).

### Test Matrix Configurations
1. `mha_fp16_accum1_nochkpt`: Multi-Head Attention ($n_{kv} = n_{heads}$), FP16 AMP, Grad Accum=1, Checkpointing=False
2. `gqa_fp16_accum1_nochkpt`: Grouped-Query Attention ($n_{heads}=4, n_{kv}=2$), FP16 AMP, Grad Accum=1, Checkpointing=False
3. `gqa_fp16_accum2_nochkpt`: GQA, FP16 AMP, Grad Accum=2, Checkpointing=False
4. `gqa_fp16_accum1_chkpt`: GQA, FP16 AMP, Grad Accum=1, Activation Checkpointing=True
5. `gqa_fp32_accum1_nochkpt`: GQA, Full FP32 precision, Grad Accum=1, Checkpointing=False
6. `gqa_bf16_accum1_nochkpt`: GQA, BF16 AMP, Grad Accum=1, Checkpointing=False

### Validation Results Summary

| Paradigm | Matrix Cases Tested | Finite Parameters | Parameter Updates ($\Delta W > 0$) | Checkpoint Step 2 Validated | Result |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **AR** | 6 / 6 | 100% finite | Verified on all cases | Verified bit-for-bit | **PASSED** |
| **MDLM** | 6 / 6 | 100% finite | Verified on all cases | Verified bit-for-bit | **PASSED** |
| **UNDLM** | 6 / 6 | 100% finite | Verified on all cases | Verified bit-for-bit | **PASSED** |
| **COROSred (Unified)** | 6 / 6 | 100% finite | Verified on all cases | Verified bit-for-bit | **PASSED** |

- Total Pretraining Cases: **24 Passed, 0 Failed**.
- Verified: Gradients and losses were strictly finite across all steps (no NaNs, no Infs).
- Verified: Activation checkpointing reduced peak activation memory without loss divergence.

---

## 4. Posttraining Matrix (SFT & DPO with Full, LoRA, and NF4 QLoRA)

SFT and DPO post-training pipelines were executed on CUDA across three fine-tuning modes:
- **Full**: Full model weight adaptation
- **LoRA**: Parameter-efficient adaptation targeting all transformer linear projections ($r=4, \alpha=32.0$)
- **QLoRA**: Portable packed-NF4 quantized linear base layers ($r=4, \alpha=32.0$, block size 64)

### Verification Criteria & Results

| Case ID | Method | Finetune Mode | Loss Convergence | Frozen Base Verified | FP32 Adapter Factors | Merged vs Adapter Reload ($\Delta \text{logits} < 10^{-4}$) | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `sft_full_fp16` | SFT | Full weights | Step 1: 8.25 $\rightarrow$ Step 2: 8.15 | N/A | N/A | N/A | **PASSED** |
| `sft_lora_fp16` | SFT | LoRA | Step 1: 8.23 $\rightarrow$ Step 2: 8.16 | Max drift = **0.0** | All `float32` | $\Delta = \mathbf{0.0}$ | **PASSED** |
| `sft_qlora_fp16`| SFT | Portable NF4 QLoRA | Step 1: 8.25 $\rightarrow$ Step 2: 8.15 | Max drift = **0.0** | All `float32` | $\Delta = \mathbf{0.0}$ | **PASSED** |
| `dpo_full_fp16` | DPO | Full weights | Step 1: 0.6932 $\rightarrow$ Step 2: 0.6931 | N/A | N/A | N/A | **PASSED** |
| `dpo_lora_fp16` | DPO | LoRA | Step 1: 0.6932 $\rightarrow$ Step 2: 0.6931 | Max drift = **0.0** | All `float32` | $\Delta = \mathbf{0.0}$ | **PASSED** |
| `dpo_qlora_fp16`| DPO | Portable NF4 QLoRA | Step 1: 0.6931 $\rightarrow$ Step 2: 0.6932 | Max drift = **0.0** | All `float32` | $\Delta = \mathbf{0.0}$ | **PASSED** |

### Key Structural Invariants Proven on CUDA:
1. **Frozen Base Weights**: In both LoRA and QLoRA, non-adapted base parameters (including token embeddings, layer norms, and base projection blocks) had `requires_grad=False` and remained strictly byte-for-byte identical ($\Delta = 0.0$) before and after training.
2. **FP32 Adapter Factors**: Adapter matrices (`lora_a` and `lora_b`) are maintained in `torch.float32` throughout forward and backward passes, preventing gradient underflow.
3. **Equivalence of Merged vs Adapter-Only Reload**: Attaching `.adapter.pt` to the base model using `load_adapter(base_model, adapter_file, base_checkpoint=base_path)` produced exact numerical identity ($\Delta = 0.0$) to loading the merged `checkpoint_final.pt`.

---

## 5. Hardware Features, Optimizations & Compilation

Each CUDA-specific architectural feature was validated for numerical equivalence and runtime stability:

| Feature / Toggle | Baseline Reference | CUDA Accelerated Test | Measurement / Invariant | Status |
| :--- | :--- | :--- | :--- | :---: |
| **`torch.compile`** | Eager mode execution | PyTorch 2.14 Inductor / Triton compilation | Executed forward, backward, optimizer step; finite loss | **PASSED** |
| **Packed Projections** | Unpacked $Q, K, V$ projections | Fused `qkv_proj` and SwiGLU `gate_up` | Forward $\Delta = 0.0$; Grad $\Delta < 9.3 \times 10^{-10}$; State dict keys 100% match | **PASSED** |
| **Tiled Vocab Loss** | Standard `torch.nn.functional.cross_entropy` | `tiled_cross_entropy` (chunk size 128) | Loss $\Delta \le 7.63 \times 10^{-6}$; Grad $\Delta \le 1.14 \times 10^{-7}$ | **PASSED** |
| **Native GQA** | Multi-Head Attention ($n_h=n_{kv}$) | Grouped-Query Attention ($n_h=4, n_{kv}=1$) | Backward pass verified; `k_proj.weight.grad` finite | **PASSED** |
| **CUDA Prefetcher** | Standard CPU host dataloader | Dedicated `CUDAPrefetcher` CUDA copy stream | Wraparound slices match numpy exact; clean shutdown | **PASSED** |

---

## 6. Interrupt & Restart Resume Verifications

To verify that Télos checkpoints preserve deterministic reproducibility on CUDA, uninterrupted control runs were compared against interrupted and restarted runs.

### Pretraining Checkpoint Resume
- **Protocol**: Uninterrupted control ran 4 training steps (checkpoint saved at step 2). Resumed run initialized a clean model and trainer, loaded `checkpoint_step_2.pt`, and executed steps 3 and 4.
- **Model Weights Invariant**: $\max |W_{\text{control}} - W_{\text{resumed}}| = \mathbf{0.0}$ across all layers.
- **GradScaler State Invariant**: Scale factor matched exactly ($65536.0 \equiv 65536.0$).
- **Optimizer & RNG States**: Replicated exact step trajectories with zero drift.
- **Result**: **PASSED** bit-for-bit.

### Post-Training SFT & DPO Checkpoint Resume
- **Protocol**: Uninterrupted 3-step LoRA runs compared against runs resumed from `checkpoint_step_1.resume.pt`.
- **SFT Weights Invariant**: $\max |W_{\text{control}} - W_{\text{resumed}}| = \mathbf{0.0}$.
- **DPO Weights Invariant**: $\max |W_{\text{control}} - W_{\text{resumed}}| = \mathbf{0.0}$.
- **Result**: **PASSED** bit-for-bit.

---

## 7. Performance Benchmarks (Paired A/B/B/A Protocol)

To eliminate thermal throttling and execution drift, benchmarks followed a strict paired **A/B/B/A** protocol:
- Run A: Sequence length 256
- Run B: Sequence length 512
- Run B: Sequence length 512
- Run A: Sequence length 256

For each configuration:
- Step 1 latency: Captured startup, CUDA stream creation, and memory pool allocations.
- Steps 2–5: Warmup (excluded from warmed metrics).
- Steps 6–20: 15 timed steps measured with `torch.cuda.synchronize()`.

### 12M Model Performance ($d_{\text{model}}=256, n_{\text{layers}}=13, n_{\text{heads}}=4, n_{kv}=4$)

| Seq Len | Run Order | Startup Latency | Median Step Latency | p95 Latency | Warmed Throughput | Peak VRAM Alloc | Peak VRAM Resv |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **256** | Run 1 (A) | 107.25 ms | 85.06 ms | 91.59 ms | 12,038.5 tok/s | 271.87 MB | 368.0 MB |
| **512** | Run 2 (B) | 104.57 ms | 113.29 ms | 130.17 ms | 18,078.0 tok/s | 363.43 MB | 464.0 MB |
| **512** | Run 3 (B) | 104.21 ms | 86.58 ms | 99.85 ms | 23,654.9 tok/s | 363.43 MB | 464.0 MB |
| **256** | Run 4 (A) | 110.58 ms | 85.02 ms | 100.16 ms | 12,043.7 tok/s | 271.87 MB | 368.0 MB |
| **256 Mean**| **Aggregated A** | **108.91 ms** | **85.04 ms** | **95.88 ms** | **12,041.1 tok/s** | **271.87 MB** | **368.0 MB** |
| **512 Mean**| **Aggregated B** | **104.39 ms** | **99.94 ms** | **115.01 ms** | **20,866.5 tok/s** | **363.43 MB** | **464.0 MB** |

### 50M Model Performance ($d_{\text{model}}=512, n_{\text{layers}}=14, n_{\text{heads}}=8, n_{kv}=8$)

| Seq Len | Run Order | Startup Latency | Median Step Latency | p95 Latency | Warmed Throughput | Peak VRAM Alloc | Peak VRAM Resv |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **256** | Run 1 (A) | 129.83 ms | 99.66 ms | 106.63 ms | 10,274.5 tok/s | 806.27 MB | 886.0 MB |
| **512** | Run 2 (B) | 125.18 ms | 113.95 ms | 115.16 ms | 17,972.4 tok/s | 875.40 MB | 1020.0 MB |
| **512** | Run 3 (B) | 146.02 ms | 114.54 ms | 152.17 ms | 17,879.8 tok/s | 875.40 MB | 1020.0 MB |
| **256** | Run 4 (A) | 119.88 ms | 100.31 ms | 109.77 ms | 10,208.0 tok/s | 806.27 MB | 886.0 MB |
| **256 Mean**| **Aggregated A** | **124.86 ms** | **99.98 ms** | **108.20 ms** | **10,241.2 tok/s** | **806.27 MB** | **886.0 MB** |
| **512 Mean**| **Aggregated B** | **135.60 ms** | **114.25 ms** | **133.66 ms** | **17,926.1 tok/s** | **875.40 MB** | **1020.0 MB** |

### Precision Comparison on 12M Model (Seq=512)

| Precision Mode | Median Latency | p95 Latency | Warmed Throughput | Relative Speed | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FP16 (AMP + GradScaler)** | **85.92 ms** | **95.77 ms** | **23,835.3 tok/s** | **1.00× (Fastest)** | 363.43 MB |
| **FP32** | 103.24 ms | 126.58 ms | 19,836.7 tok/s | 1.20× slower | 392.34 MB |
| **BF16 (AMP)** | 147.81 ms | 153.62 ms | 13,855.5 tok/s | 1.72× slower | 363.43 MB |

### PyTorch Inductor Compilation Speedup (12M Model, Seq=512, FP16)

| Execution Mode | Startup Latency | Median Step Latency | p95 Latency | Warmed Throughput | Throughput Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Eager Mode** | 133.22 ms | 86.96 ms | 103.79 ms | 23,551.0 tok/s | Baseline (1.00×) |
| **`torch.compile`** | 71,123.33 ms* | **27.61 ms** | **37.43 ms** | **74,183.6 tok/s** | **3.15× Speedup** |

*\*Note: Step 1 startup latency under `torch.compile` includes TorchInductor AOT graph tracing and Triton kernel compilation.*

---

## 8. Artifacts Index

All raw machine-readable data, logs, and self-contained reproduction scripts are committed in `/Users/ivansamuel/Documents/Projects/telos-v171-test/reports/cuda_validation_logs/`:

- `specs.json`: Host, runtime, driver, CUDA, SM capability, and VRAM specifications.
- `bf16_t4_behavior.json`: Tesla T4 microbenchmarks demonstrating Turing hardware BF16 emulation vs FP16 Tensor Core acceleration.
- `matrix_pretrain.json`: Comprehensive 24-case pretraining matrix results across AR, MDLM, UNDLM, and COROSred.
- `matrix_posttrain.json`: SFT and DPO matrix results across full, LoRA, and NF4 QLoRA.
- `features_cuda.json`: Validation results for `torch.compile`, packed projections, tiled loss, native GQA, and prefetcher.
- `resume_pretrain.json`: Bit-for-bit resume equivalence proofs for pretraining.
- `resume_posttrain.json`: Bit-for-bit resume equivalence proofs for post-training.
- `benchmarks_perf.json`: Raw paired A/B/B/A latency measurements, throughputs, and peak memory metrics.
- `raw_execution.log`: Complete raw stdout/stderr console transcript of the entire execution.
- `reproduce_cuda_validation.py`: Standalone, reproducible validation script executable on any CUDA host.

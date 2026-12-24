# Telos Parallel Hardware Validation Swarm Report

- **Target commit**: `3eb97d4d67544de660bbf805d2563fd2f1c6d7f5`
- **Date**: 2026-11-19
- **Audit Reference**: `docs/training-optimization-fixes.md`
- **Swarm Structure**:
  - **Coordinator**: Antigravity Coordinator
  - **Monitor**: `monitor` (stall detection and recovery)
  - **Workers**: `tpu`, `cuda`, `mlx` (independent parallel validation agents)

---

## 1. Executive Summary

A parallel hardware-validation swarm was executed targeting commit `3eb97d4d` across TPU, CUDA, and MLX accelerator subsystems.

Per strict validation guidelines:
- Observed accelerator results are distinguished from hypotheses and CPU/mock runs.
- CPU tensor execution and monkeypatched unit tests are **not** reported as accelerator validation.
- Unavailable accelerators are reported as **BLOCKED**; no cloud resources were provisioned and no backend substitutions were performed.
- MLX Apple Silicon benchmarks were conducted on physical hardware without concurrent benchmark processes, with final GPU synchronization fences included in all timings.
- Machine-readable raw artifacts were generated for each subsystem under `reports/antigravity_training_validation/{tpu,cuda,mlx}/`.

### Overall Status
- **MLX Validation**: **PASS** (Physical Apple M5 Pro; bitwise numerical parity confirmed; async overlap demonstrated no speedup (-2.5% to -11.1%); autotuner execution parity and fences confirmed).
- **TPU Validation**: **BLOCKED** (No physical Cloud TPU or `torch_xla` runtime available on local host).
- **CUDA Validation**: **BLOCKED** (No physical NVIDIA GPU or CUDA-compiled PyTorch available on local host).

---

## 2. Validation Findings by Accelerator

### 2.1. MLX Worker (Physical Apple Silicon GPU)
- **Status**: **PASS**
- **Hardware**: Apple M5 Pro (15 CPU cores, 16 Metal 4 GPU cores, 24 GB Unified Memory), macOS 27.2 (Darwin 27.2.0 arm64), Python 3.13.14, MLX 0.32.2.
- **Raw Artifacts**:
  - `reports/antigravity_training_validation/mlx/overlap.json`
  - `reports/antigravity_training_validation/mlx/extended_abba.json`
  - `reports/antigravity_training_validation/mlx/checkpoint_resume.json`
  - `reports/antigravity_training_validation/mlx/autotuner_validation.json`
  - `reports/antigravity_training_validation/mlx/corosred_cadence.json`
  - `reports/antigravity_training_validation/mlx/report.md`

#### A. Baseline Update Overlap Replication
- Reproduced baseline test (`scripts/benchmark_mlx_update_overlap.py`):
  - Architecture: `d_model=512`, 14 layers, 8 heads, `vocab=8192`, `seq=256`, `microbatch=8`, `gradient_accumulation=8` (effective batch 64).
  - Synchronous pooled throughput: **37,226.7 tok/s**
  - Asynchronous pooled throughput: **36,308.0 tok/s** (**-2.47%**)
  - Saved state SHA-256: Bitwise match across all 4 ABBA trials (`ee1f3cbd0a07...`).
  - Peak memory anomaly replicated: Trial 2 reached **2.52 GB** peak allocation versus **2.13 GB** for synchronous trials.

#### B. Extended ABBA Comparisons & Telemetry
1. **Standard Configuration (`microbatch=8`, `accum=8`, 24 measured updates)**:
   - Synchronous throughput: **21,328.1 tok/s** (latency: 709.4 - 827.0 ms/step)
   - Asynchronous throughput: **18,965.3 tok/s** (**-11.08%**)
   - State hash: 100% bitwise identity (`9c31ccc2bd1c...`).
   - Device synchronization fence: Sync ~50 µs vs Async ~11.5 ms (deferred work completion).
2. **Accumulation-Heavy Configuration (`microbatch=4`, `accum=16`, 24 measured updates)**:
   - Synchronous throughput: **24,596.7 tok/s**
   - Asynchronous throughput: **22,874.8 tok/s** (**-7.00%**)
   - State hash: 100% bitwise identity (`9cfacc924331...`).
   - Telemetry: GPU active residency 83.8% - 99.9%, clock 883 - 1053 MHz, thermal state nominal (0).

#### C. Invariant & Autotuner Verification
- **Numerical Agreement & Checkpoint/Resume**: Max absolute difference across model parameters, optimizer states, master weights, losses, and PRNG state was **0.0** (bitwise identity). Interrupted training matched uninterrupted training exactly.
- **Fence Retention**: Eager evaluation policy (`eval_policy: "eager"`) and stage profiling (`self.stage_profile`) enforce synchronous fences and disable deferred execution.
- **Autotuner Parity & Isolation**: Autotuner honors `compiled_accumulation`, `async_accumulation`, `async_eval`, and `eval_policy`. Timing accounts for outstanding device work via final synchronization. Coordinator model and RNG state are completely unmutated.
- **COROSred Cadence**: Gating probes from cadence 1 to 25 decreased elapsed time by 88% (40.9k tok/s to 341.3k tok/s). This is strictly classified as a **training-feedback change**, not an equivalent execution optimization, because updating routing weights less frequently alters the loss trajectory.

---

### 2.2. TPU Worker
- **Status**: **BLOCKED**
- **Hardware Probed**: Darwin 27.2.0 arm64; no physical Cloud TPU device, no TPU environment variables (`TPU_NAME`, `XRT_TPU_CONFIG`), and `torch_xla` package not installed (`ModuleNotFoundError: No module named 'torch_xla'`).
- **Raw Artifacts**:
  - `reports/antigravity_training_validation/tpu/optimizer_validation.json`
  - `reports/antigravity_training_validation/tpu/report.md`
- **Findings & Policy**:
  - The dynamic optimizer candidate (`XLAAdamW`) transfers learning rate and decay controls as device tensors to avoid XLA graph recompilations.
  - While unit tests pass on host CPU with FP32 difference $\le 1.192 \times 10^{-7}$, CPU tensors do not construct or execute XLA computation graphs.
  - Per policy, CPU results are not accepted as TPU accelerator validation.
  - Physical Cloud TPU access is required to observe `metrics.metric_data('CompileTime')` and verify that recompilation ceases after warmup.

---

### 2.3. CUDA Worker
- **Status**: **BLOCKED**
- **Hardware Probed**: Apple M5 Pro (Darwin 27.2.0 arm64); `nvidia-smi` missing, `torch.cuda.is_available() == False`, `torch.backends.cuda.is_built() == False`.
- **Raw Artifacts**:
  - `reports/antigravity_training_validation/cuda/cuda_validation.json`
  - `reports/antigravity_training_validation/cuda/report.md`
- **Findings & Policy**:
  - Optimizations include:
    1. Native BF16 guard (`cuda_has_native_bf16`) falling back to FP16 + `GradScaler` on architectures lacking native BF16 (e.g. Turing T4).
    2. Zero/negative clipping guard (`if self.grad_clip > 0:`) ensuring nonzero gradients and valid updates when clipping is disabled in normal and `GradScaler` paths.
    3. COROSred diagnostic gating (`compute_metrics=False`) on non-logging microbatches.
  - Unit tests in `tests/test_training_optimization_fixes.py` pass using mock GradScaler dispatchers and monkeypatched device queries.
  - Mocks confirm Python branching, but cannot evaluate physical CUDA kernels, Tensor Core numerical stability, real `GradScaler` unscaling/stepping, or GPU memory bandwidth.
  - Per policy, mocked test results are not accepted as CUDA accelerator validation.

---

## 3. Validation Matrix

| Backend & Check | Status | Actual Hardware Used | Numerical Findings | Throughput & Memory Findings | Reproduction Command | Remaining Limitations |
|---|---|---|---|---|---|---|
| **MLX: Baseline Update Overlap** | **PASS** | Apple M5 Pro (16-core GPU, 24 GB) | 100% bitwise exact match across all ABBA trials (`ee1f3cbd0a07...`). | Sync: 37,226.7 tok/s; Async: 36,308.0 tok/s (-2.47%). Replicated 2.52 GB peak memory spike. | `.venv/bin/python scripts/benchmark_mlx_update_overlap.py --output reports/antigravity_training_validation/mlx/overlap.json` | Tested on single Apple M5 Pro chip; unified memory architecture. |
| **MLX: Extended ABBA (Std & Accum-Heavy)** | **PASS** | Apple M5 Pro (16-core GPU, 24 GB) | 100% bitwise exact match (`9c31ccc2bd1c...` and `9cfacc924331...`). | Std (8x8): -11.08% throughput. Accum-heavy (4x16): -7.00% throughput. Final fence 11-12 ms. | See `reports/antigravity_training_validation/mlx/report.md` Section 3. | Clock variation 883-1053 MHz under sustained load; thermal state nominal. |
| **MLX: Checkpoint / Resume** | **PASS** | Apple M5 Pro (16-core GPU, 24 GB) | Max absolute diff = 0.0 across all arrays (losses, weights, momentum, RNG). | Checkpoint write/read adds nominal I/O time; no numerical divergence. | `.venv/bin/python -m pytest tests/test_mlx_step.py` | Validated up to 10 sequential training updates. |
| **MLX: Autotuner Parity & Fences** | **PASS** | Apple M5 Pro (16-core GPU, 24 GB) | Fences strictly preserved for eager eval & stage profiling. Coordinator state untouched. | Autotuner accurately measures outstanding GPU work via final fence. | `.venv/bin/python -m pytest tests/test_mlx_tuning.py` | Autotuning search space tested on synthetic data. |
| **MLX: COROSred Cadence Gating** | **PASS** (Qualified) | Apple M5 Pro (16-core GPU, 24 GB) | Cadence 25 alters feedback timing (routing weight updates), changing trajectory. | Cadence 25 reduces probe overhead by 88% (40.9k $\to$ 341.3k tok/s). | See `reports/antigravity_training_validation/mlx/report.md` Section 7. | Must be treated as model feedback change, not drop-in execution parity. |
| **TPU: XLA Dynamic Optimizer** | **BLOCKED** | Host CPU (Darwin arm64) - TPU unavailable | Math identical in CPU tests (diff $\le 1.19 \times 10^{-7}$), but graph execution unverified. | Real `CompileTime` compilation counts and TPU HBM memory unmeasured. | `python scripts/validate_xla_dynamic_optimizer.py --device xla` (on TPU) | Requires physical Cloud TPU v4/v5/v6 VM with PyTorch XLA. |
| **CUDA: Native BF16 & FP16 Fallback** | **BLOCKED** | Host CPU (Darwin arm64) - CUDA unavailable | Python fallback logic verified via unit tests; Tensor Core execution unverified. | Throughput and GradScaler dynamic scale factor unmeasured on hardware. | `python -m telos.train --config configs/tpu_train.yaml` (on T4 & A100) | Requires physical NVIDIA T4 (FP16 fallback) and A100/H100 (native BF16). |
| **CUDA: Disabled Clipping (`grad_clip <= 0`)** | **BLOCKED** | Host CPU (Darwin arm64) - CUDA unavailable | Branch logic verified in unit tests; actual CUDA optimizer updates unverified. | CUDA kernel overhead and update execution unmeasured on hardware. | `python -m telos.train --training.grad_clip=0.0` (on CUDA) | Requires physical NVIDIA GPU environment. |
| **CUDA: COROSred Diagnostic Gating** | **BLOCKED** | Host CPU (Darwin arm64) - CUDA unavailable | Numerical equivalence on step 1 verified in unit tests; GPU timing unverified. | Device-to-host readback latency reduction unmeasured on hardware. | `python -m telos.train --corosred.cadence=25` (on CUDA) | Requires physical NVIDIA GPU environment. |

---

## 4. Recommendations for Optional Features

1. **`training.async_eval` (MLX Optimizer Overlap)**:
   - **Recommendation**: **KEEP OPTIONAL (`default: false`)**.
   - **Evidence**: On Apple Silicon unified memory, asynchronous overlap provides no throughput benefit (-2.47% to -11.08% throughput across multiple configurations), introduces higher final fence latency (11-12 ms), and can cause transient memory spikes (2.52 GB vs 2.13 GB).

2. **`training.xla_dynamic_optimizer` (TPU Dynamic LR Optimizer)**:
   - **Recommendation**: **KEEP OPTIONAL (`default: false`)**.
   - **Evidence**: Physical TPU compilation counts have not yet been observed. Although CPU unit tests pass, graph input specialization cannot be confirmed without real `CompileTime` verification on physical TPU hardware.

3. **`corosred.cadence` and `corosred.reliability_cadence`**:
   - **Recommendation**: **KEEP OPTIONAL / USER-CONFIGURED**.
   - **Evidence**: Gating diagnostics to every 25 updates dramatically reduces latency overhead, but modifying probe frequency changes the frequency of routing weight updates ($\alpha, \beta, \gamma$) and alters training trajectories. It should not be silently applied as an execution-only optimization.

---

## 5. Defect Analysis

No software defects were discovered in the target commit (`3eb97d4d`).
- The MLX optimizer overlap correctly preserves numerical exactness and respects synchronization fences.
- All unit tests pass locally.
- Hardware-dependent fallbacks in `telos/training/hardware.py` correctly handle device detection.

---

## 6. Git Artifact Commands

Per repository guidelines, the changes consist only of reports and raw machine-readable data. Run the following commands to commit the validation artifacts:

```bash
# Stage validation artifacts
git add reports/antigravity_training_validation/

# Commit validation artifacts
git commit -m "docs: add hardware validation reports and raw results for TPU, CUDA, and MLX"
```

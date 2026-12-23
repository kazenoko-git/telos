# MLX Training Optimization Hardware Validation Report

**Target Commit:** `3eb97d4d`  
**Date:** 2026-11-19  
**Platform:** Apple Silicon (macOS 27.2 / MLX 0.32.2)  
**Status:** VALIDATED (All tests passed, exact numerical parity confirmed)

---

## 1. System & Hardware Configuration

- **Hardware Model:** MacBook Pro (`Mac17,9`, Model MGDR4LL/A)
- **Processor:** Apple M5 Pro
  - CPU Cores: 15 (5 Super Cores, 10 Performance Cores)
  - GPU Cores: 16 Cores (Metal 4 support)
- **System Memory:** 24.0 GB Unified Memory
- **Operating System:** macOS 27.2 (Build 26B123, Darwin 27.2.0, arm64)
- **Python Version:** 3.13.14 (`.venv/bin/python`)
- **MLX Runtime Version:** 0.32.2 (`Device(gpu, 0)`)
- **PyTorch Version:** 2.13.0

---

## 2. Baseline Benchmark Comparison (`overlap.json`)

Reproduced the baseline comparison using:
```sh
.venv/bin/python scripts/benchmark_mlx_update_overlap.py \
  --output reports/antigravity_training_validation/mlx/overlap.json
```

### Configuration
- Architecture: `d_model=512`, `layers=14`, `heads=8`, `vocab=8192`, `seq=256`
- Batching: `microbatch=8`, `gradient_accumulation=8` (effective batch 64)
- Steps: 5 warmup updates, 12 measured updates with synchronized fences

### Measured Results
| Trial | Asynchronous | Elapsed (s) | Throughput (tok/s) | Peak Memory (bytes) | Peak Memory (GB) | State SHA256 |
|---|---|---|---|---|---|---|
| 1 | `False` | 5.237 | 37,545.1 | 2,125,926,150 | 2.13 GB | `ee1f3cbd0a070fdc...` |
| 2 | `True`  | 5.479 | 35,887.1 | 2,519,261,170 | 2.52 GB | `ee1f3cbd0a070fdc...` |
| 3 | `True`  | 5.351 | 36,738.9 | 2,125,926,530 | 2.13 GB | `ee1f3cbd0a070fdc...` |
| 4 | `False` | 5.326 | 36,913.6 | 2,125,926,732 | 2.13 GB | `ee1f3cbd0a070fdc...` |

- **Synchronous Pooled Throughput:** 37,226.7 tokens/s
- **Asynchronous Pooled Throughput:** 36,308.0 tokens/s
- **Throughput Delta:** -2.47% (prior documented trial reported -0.43%)
- **Exact Saved Numerical State:** Confirmed bitwise identical across all 4 trials (`ee1f3cbd0a070fdc5c8279979d694e681b5ff6d4dca87ccefcafa4843c50d227`).
- **Memory Allocation Observation:** One asynchronous trial reached 2.52 GB peak allocation versus ~2.13 GB for the other trials, replicating the documented audit note.
- **Conclusion:** Asynchronous overlap does not improve throughput on MLX Apple Silicon; the default `training.async_eval: false` remains correct.

---

## 3. Extended Repeated ABBA Benchmarks (`extended_abba.json`)

To evaluate sustained execution, clock stability, and accumulation scaling, extended 24-step ABBA trials were conducted across two configurations with hardware telemetry tracking (`scripts/mlx_hardware_monitor.py`).

### Configuration A: Standard ABBA (`microbatch=8`, `accum=8`, effective batch 64)
- 24 measured updates (393,216 tokens/trial), 5 warmup updates

| Trial | Async | Elapsed (s) | Throughput (tok/s) | Mean Step Latency | Peak Memory | Final Fence (s) | GPU Freq | Thermal | State SHA256 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `False` | 17.025 | 23,096.2 | 709.4 ms | 2.03 GB | 0.00006s | 970 MHz | nominal (0) | `9c31ccc2bd1c...` |
| 2 | `True`  | 21.881 | 17,970.4 | 911.7 ms | 2.03 GB | 0.01200s | 750 MHz | nominal (0) | `9c31ccc2bd1c...` |
| 3 | `True`  | 19.586 | 20,076.8 | 816.1 ms | 2.03 GB | 0.01135s | 786 MHz | nominal (0) | `9c31ccc2bd1c...` |
| 4 | `False` | 19.848 | 19,811.4 | 827.0 ms | 2.40 GB | 0.00005s | 806 MHz | nominal (0) | `9c31ccc2bd1c...` |

- **Pooled Synchronous Throughput:** 21,328.1 tokens/s (Std: 1,642.4 tok/s)
- **Pooled Asynchronous Throughput:** 18,965.3 tokens/s (Std: 1,053.2 tok/s)
- **Throughput Change:** -11.08%
- **State Match:** 100% exact bitwise match (`9c31ccc2bd1cf09ce38f335660f5d646fae95157f895373b31f5794f8344ca46`)
- **Compilation Overhead:** First-step compilation took 0.70s (sync) and 0.75s (async).
- **Device Fence Latency:** Sync final fence was ~50-60 µs; async final fence was ~11-12 ms, reflecting completion of deferred work.

### Configuration B: Accumulation-Heavy ABBA (`microbatch=4`, `accum=16`, effective batch 64)
- 24 measured updates (393,216 tokens/trial), 5 warmup updates

| Trial | Async | Elapsed (s) | Throughput (tok/s) | Mean Step Latency | Peak Memory | Final Fence (s) | GPU Freq | Thermal | State SHA256 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `False` | 17.693 | 22,224.6 | 737.2 ms | 2.29 GB | 0.00007s | 883 MHz | nominal (0) | `9cfacc924331...` |
| 2 | `True`  | 17.497 | 22,473.5 | 729.0 ms | 2.67 GB | 0.01019s | 897 MHz | nominal (0) | `9cfacc924331...` |
| 3 | `True`  | 16.883 | 23,290.7 | 703.5 ms | 3.05 GB | 0.00979s | 908 MHz | nominal (0) | `9cfacc924331...` |
| 4 | `False` | 14.280 | 27,535.8 | 595.0 ms | 3.41 GB | 0.00004s | 940 MHz | nominal (0) | `9cfacc924331...` |

- **Pooled Synchronous Throughput:** 24,596.7 tokens/s (Std: 2,655.6 tok/s)
- **Pooled Asynchronous Throughput:** 22,874.8 tokens/s (Std: 408.6 tok/s)
- **Throughput Change:** -7.00%
- **State Match:** 100% exact bitwise match (`9cfacc92433112fbe147c51645e5a775a39c327bd1761cc9c0cd2283ed8743d5`)
- **Compilation Overhead:** First-step compilation took 0.56s - 0.66s.
- **Hardware Telemetry:** GPU active residency was 83.8% - 99.9%; GPU frequency varied between 883 MHz and 1053 MHz; thermal state remained nominal (0) throughout.

---

## 4. Exact Numerical State Agreement & Checkpoint/Resume (`checkpoint_resume.json`)

To verify optimization invariants, checkpoint/resume tests were executed comparing uninterrupted training against training split at step 5 and resumed from disk:

| Test Case | Asynchronous Flag | Uninterrupted SHA256 | Resumed SHA256 | Max Absolute Difference | Exact Match |
|---|---|---|---|---|---|
| Synchronous Resume | `False` | `21f7b5b41c256...` | `21f7b5b41c256...` | `0.0` | **Passed (Bitwise)** |
| Asynchronous Resume | `True` | `21f7b5b41c256...` | `21f7b5b41c256...` | `0.0` | **Passed (Bitwise)** |
| Sync vs Async Cross-Check | Mixed | `21f7b5b41c256...` | `21f7b5b41c256...` | `0.0` | **Passed (Bitwise)** |

All state arrays (model parameters, optimizer momentum/second-moment states, optimizer master parameters, per-step losses, and MLX PRNG state vectors) matched with zero numerical difference.

---

## 5. Synchronization Fence Retention (`autotuner_validation.json`)

The MLX optimizer overlap implementation in `telos/training/mlx_step.py` enforces explicit fences when specialized evaluation policies or profiling are active:
```python
defer_update = (asynchronous and self._initialized and not eval_every_microbatch
                and getattr(self, "stage_profile", None) is None)
if not defer_update:
    self.synchronize()
```

Validation confirmed:
1. **Normal Asynchronous Execution:** Sets `defer_update = True`; subsequent step holds deferred handle in `self._pending`.
2. **Eager Evaluation Policy (`eval_policy: "eager"`):** Forces `eval_every_microbatch = True`, causing `defer_update = False`. `self._pending` is `None` after every step; fences are strictly preserved.
3. **Stage Profiling (`self.stage_profile` active):** Forces `defer_update = False`. `self._pending` is `None` after every step; profiling barriers are strictly preserved.

---

## 6. Autotuner Parity & Isolation (`autotuner_validation.json`)

Validated `tune_mlx_batch` and `_run_trial` from `telos/training/mlx_tuning.py`:
1. **Compilation Flags Honored:**
   - `training.compiled_accumulation`: Configured `True` compiles accumulation; configured `False` executes manual gradient tree summation.
   - `training.async_accumulation`: Configured `True`/`False` passed directly to step builder.
   - `training.async_eval`: Passed into trials as `asynchronous`.
   - `eval_policy`: Honored in trial execution (`eager` passes `eval_every_microbatch=True`).
2. **Timing Accuracy:** Autotuner timing explicitly incorporates outstanding device work via post-measurement fence:
   ```python
   fence_start = time.perf_counter()
   step.synchronize()
   times[-1] += time.perf_counter() - fence_start
   ```
3. **Coordinator Isolation:** Verified that coordinator's model weights and `mx.random.state` are completely untouched before and after `tune_mlx_batch` (`params_match: True`, `rng_match: True`).

---

## 7. COROSred Probe Cadence (`corosred_cadence.json`)

Tested `reliability_cadence: 1` versus `reliability_cadence: 25` in `UnifiedMLXTrainer`:

| Metric | Cadence 1 (Per-Step) | Cadence 25 (Gated) | Delta |
|---|---|---|---|
| Reliability Probe Invocations (50 steps) | 50 calls | 3 calls (steps 1, 25, 50) | -94.0% |
| Elapsed Time | 1.25 s | 0.15 s | -87.99% |
| Throughput | 40,982.1 tok/s | 341,333.0 tok/s | +732.88% |

> [!IMPORTANT]
> **Training Feedback Semantics:** Changing `reliability_cadence` from 1 to 25 is a **training-feedback change**, not an equivalent execution optimization. Probing reliability metrics every 25 updates updates routing weights ($\alpha, \beta, \gamma$) and adaptive rebalancing less frequently. This alters the numerical trajectory and schedule dynamics. It remains configurable (`corosred.reliability_cadence`) and is not enabled by default.

---

## 8. Summary of Findings

1. **Throughput Impact:** Asynchronous optimizer overlap (`training.async_eval: true`) does not improve training throughput on Apple Silicon MLX (-2.47% to -11.08% across tested configurations). The synchronous path remains faster due to unified memory architecture and host dispatch overheads.
2. **State Reproducibility:** Exact bitwise reproducibility is maintained under all combinations of sync/async, compiled accumulation, and checkpoint/resume.
3. **Safety Fences:** Eager evaluation and stage profiling successfully override asynchronous dispatch.
4. **Autotuning Parity:** Autotuning trials strictly replicate training step flags and do not leak state mutations to the coordinator.

---

## 9. Reproduction Commands

```sh
# 1. Baseline ABBA overlap test
.venv/bin/python scripts/benchmark_mlx_update_overlap.py \
  --output reports/antigravity_training_validation/mlx/overlap.json

# 2. Unit test suite
.venv/bin/python -m pytest tests/test_mlx_step.py tests/test_mlx_tuning.py tests/test_mlx_optimizer_boundary.py
```

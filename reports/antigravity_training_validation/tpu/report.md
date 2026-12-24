# TPU Hardware Validation Report

- **Target commit**: `3eb97d4d67544de660bbf805d2563fd2f1c6d7f5`
- **Date**: 2026-11-19
- **Validation Status**: **BLOCKED**

---

## 1. Executive Summary

Validation of the XLA dynamic learning rate optimizer (`XLAAdamW`, `training.xla_dynamic_optimizer: true`) on physical TPU accelerator hardware is **BLOCKED**. The current execution host is an Apple Silicon macOS system (`Darwin 27.2.0 arm64`). Physical Google Cloud TPU accelerator hardware (e.g., Cloud TPU v2/v3/v4/v5/v6) and the `torch_xla` runtime library are not present.

Per validation policy:
- CPU execution and mocked runs are **not** accepted as accelerator verification.
- Paid cloud resources were **not** silently provisioned.
- The status is documented as blocked pending access to a supported physical TPU environment.

---

## 2. Hardware and Environment Probed

| Item | Probed Value | Note |
| --- | --- | --- |
| Host Platform | Darwin 27.2.0 (macOS) | Local host architecture |
| Host Machine | arm64 (Apple Silicon) | Non-TPU architecture |
| Python Environment | `.venv/bin/python` (Python 3.13.14) | Repository virtual environment |
| PyTorch Version | 2.13.0 | Installed |
| `torch.cuda.is_available()` | `False` | No CUDA hardware |
| `torch.backends.mps.is_available()` | `True` | Apple Silicon GPU detected |
| `torch_xla` Package | Not installed | `ModuleNotFoundError: No module named 'torch_xla'` |
| Physical TPU Devices | None | No physical or virtual Cloud TPU endpoints |
| TPU Environment Variables | None | `TPU_NAME`, `XRT_TPU_CONFIG` unset |

### Execution Probe Details

Attempting to run the XLA validator script on device `xla`:
```bash
.venv/bin/python scripts/validate_xla_dynamic_optimizer.py --device xla
```
Output:
```text
Traceback (most recent call last):
  File "scripts/validate_xla_dynamic_optimizer.py", line 71, in <module>
    main()
  File "scripts/validate_xla_dynamic_optimizer.py", line 28, in main
    import torch_xla.core.xla_model as xm
ModuleNotFoundError: No module named 'torch_xla'
```

---

## 3. Findings and Policy Adherence

1. **Physical Hardware Requirement**:
   As documented in `docs/training-optimization-fixes.md`, `XLAAdamW` transfers changing learning rate and decay factors as device data to prevent graph recompilations during scheduler steps. Validating this graph behavior requires measuring real XLA compilation counts (`metrics.metric_data('CompileTime')`) on physical hardware.
2. **Rejection of CPU/Mock as TPU Validation**:
   While `scripts/validate_xla_dynamic_optimizer.py --device cpu` and `tests/test_xla_optimizer.py` succeed on host CPU (confirming mathematical equivalence to native AdamW within FP32 rounding tolerance `1.1920929e-7`), CPU tensors bypass XLA graph compilation entirely. CPU execution cannot evaluate graph stabilization, compilation frequency, memory footprint, or execution throughput. Therefore, CPU testing is not reported as TPU accelerator validation.
3. **No Unprompted Cloud Provisioning**:
   No external Cloud TPU resources were provisioned or billed.

---

## 4. Machine-Readable Artifact

A verification record has been saved to:
`reports/antigravity_training_validation/tpu/optimizer_validation.json`

Summary:
```json
{
  "target_commit": "3eb97d4d67544de660bbf805d2563fd2f1c6d7f5",
  "status": "BLOCKED",
  "reason": "Physical TPU accelerator hardware and torch_xla runtime unavailable in execution environment"
}
```

---

## 5. Reproduction Command on Physical TPU

When physical Cloud TPU hardware (v4, v5e, v5p, v6e) is provisioned with PyTorch XLA:

```bash
# 1. Run direct optimizer compilation validator
python scripts/validate_xla_dynamic_optimizer.py \
  --device xla \
  --steps 16 \
  --output reports/antigravity_training_validation/tpu/optimizer_validation.json

# 2. Run full unit regression
pytest tests/test_xla_optimizer.py tests/test_xla_posttrain_flow.py -v
```

### Full Training Comparison Procedure
Compare native AdamW against `XLAAdamW` in Telos training:
```bash
# Baseline: native AdamW (recompilation risk)
python -m telos.train --config configs/tpu_train.yaml --training.xla_dynamic_optimizer=false

# Candidate: XLA dynamic optimizer
python -m telos.train --config configs/tpu_train.yaml --training.xla_dynamic_optimizer=true
```

---

## 6. Remaining Limitations & Open Validation Tasks

The following metrics require physical TPU hardware before `training.xla_dynamic_optimizer: true` can be recommended as the default:
1. **Compilation Counts**: Verify `CompileTime` stops incrementing after the 4th update step during LR warmup and cosine decay.
2. **Step Throughput**: Measure tokens/sec for native AdamW versus `XLAAdamW`.
3. **HBM Memory Usage**: Confirm peak memory on TPU HBM is not degraded by vector allocations for dynamic controls.
4. **Numerical Parity on Device**: Confirm parameter divergence remains within expected FP32/BF16 tolerances under XLA device execution.
5. **State Dict Compatibility**: Confirm TPU checkpoint saving and resumption seamlessly load native AdamW state dicts.

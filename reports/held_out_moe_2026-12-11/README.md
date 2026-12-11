# Real MoE and custom objective benchmark

Measured on an M5 Pro Mac (`Mac17,9`) on AC power with Télos
`89a2b71`, Transformers 4.57.6, PyTorch 2.13, and MLX/MLX-LM 0.32.2.
The runtime used four Torch threads. Both comparisons used five alternating
timed rounds. The benchmark ran on owned hardware with no billed compute.

## Real MoE inference

[FlameF0X/TinyMoE-100m-2x8-retrained](https://huggingface.co/FlameF0X/TinyMoE-100m-2x8-retrained)
is a trained Mixtral-family checkpoint absent from the native Télos model
registry. All engines used the same pinned FP32 artifact at revision
`0c1d097c964b949bc0092fa8e99c88c325421167`. Télos loaded it through the existing
generic Torch path with no architecture integration changes. This was a
held-out checkpoint selected locally, not an independently blinded release.

Each round ran four identical raw token prompts at 48 greedy tokens per
prompt. All 20 prompt runs matched Transformers token for token for both
Télos and MLX-LM. The two Torch paths shared the same resident model weights,
and their attention used KV caching. A forward hook independently confirmed
single-token decoding after Transformers prefill despite the checkpoint
configuration's default of disabling cache. Both inference paths disabled
router training telemetry.

| Runtime | Tokens/s | Process J/1K tokens | Host GPU J/1K tokens |
| --- | ---: | ---: | ---: |
| Télos Torch CPU | 343.47 | 11.58 | 12.57 |
| Transformers CPU | 335.11 | 11.94 | 5.88 |
| MLX-LM Metal | 721.56 | 8.16 | 9.85 |

Télos was close to the same-backend Transformers baseline. MLX-LM was
2.10× faster on the same Mac. Local load and first-request timing are in
the raw trials. Filesystem caches were not cleared.

## Custom objective

A new differentiable neighborhood objective used 256 real embeddings
from the same checkpoint and a shared 384×96 trainable projection. The
workload measures forward and gradient execution without optimizer steps.
Every implementation's objective value and gradient matched the eager Torch
reference at `rtol=5e-4`, `atol=1e-6`. Each timed round ran 2,048
synchronized forward/backward steps.

| Runtime | Steps/s | Process J/1K steps | Host GPU J/1K steps |
| --- | ---: | ---: | ---: |
| Télos auto CPU | 4,773.56 | 1.444 | 0.324 |
| Torch eager CPU | 4,738.89 | 1.444 | 0.178 |
| TorchInductor CPU | 4,121.54 | 1.743 | 0.366 |
| MLX compiled Metal | 3,255.46 | 0.703 | 2.215 |

Télos selected eager, which was within 1% of the direct eager baseline.
Direct TorchInductor setup took 4.73 s. The 5.08 ms Télos planner measurement
came after that compilation, so it describes a cache-warm selection and
cannot be compared to the direct cold setup.

## Energy and verification

Process joules come from macOS `proc_pid_rusage` V6. Host GPU joules come
from IOReport and include other activity. These counters have different
attribution boundaries and must not be added. The host CPU aggregate
did not advance during the sampled windows, so the report excludes it
from cost comparisons. These are measured energy counters. They do not
represent wall-plug energy or a utility bill.

The NVFP4 change preserves BF16 dequantization, lane reduction order and
the BF16 boundary before activation. The widened tests verify exact GEMV
at widths 64, 128 and 256 plus fused activation parity at the existing
tolerance. Pytest finished with 644 passed and 8 skipped. `telos test` passed.

[Raw trials, weight SHA-256, and setup measurements](results.json)

To reproduce, use the pinned checkpoint on an Apple Silicon Mac with
MLX-LM 0.32.2 available in the environment:

```sh
PYTHONPATH="$PWD" TORCHINDUCTOR_COMPILE_THREADS=1 \
  .venv/bin/python scripts/benchmark_held_out_moe.py /path/to/pinned-checkpoint \
  --revision 0c1d097c964b949bc0092fa8e99c88c325421167 \
  --steps 2048 --output /tmp/telos-held-out-moe.json
```

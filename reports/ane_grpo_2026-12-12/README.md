# Apple Neural Engine GRPO rollout feasibility

The M5 Pro exposed the Apple Neural Engine to Core ML. Core ML assigned every
operator in the full policy and the split transformer feed-forward stage to
the CPU. As a positive control, a larger convolution graph was assigned to
the Neural Engine for both convolutions and its activation. The control
distinguishes hardware detection and operation placement from permission to
use an accelerator.

The fixture used a generated one-block causal policy at width 128 and
vocabulary 1,024. Two prompts generated four completions of 12 tokens each
per group. All configurations used Télos’s rollout collector and GRPO loss.
Policy updates ran in MLX, with the updated rank-16 adapter used on the next
rollout. Each lane used the same uniform random draws per rollout. The
Core ML graph took the current adapter as an input. In the partitioned
variant the frozen feed-forward stage ran through Core ML, with the active
adapter and other operations in MLX. Both whole-policy and partitioned
variants reproduced the MLX token sequences in all 15 trials.

Apple M5 Pro, macOS 27.2, on AC power. Core ML Tools 9.0, MLX 0.32.5, and
Torch 2.13.0. TF32 disabled. Medians exclude warm-up and one-time Core ML
conversion. The GRPO iteration includes rollout sampling, reward scoring,
loss and the adapter update. The larger convolution positive control timed
0.562 ms with CPU plus Neural Engine allowed and 0.605 ms with CPU only.

| Rollout configuration | Rollout ms | GRPO iteration ms | Core ML rollout plan |
| --- | ---: | ---: | --- |
| MLX Metal | 4.894 | 5.490 | — |
| Core ML, CPU plus Neural Engine allowed | 2.433 | 3.311 | CPU |
| Core ML, CPU only | 2.293 | 3.279 | CPU |
| MLX with the feed-forward stage in Core ML | 8.594 | 9.194 | CPU for Core ML stage |

The Core ML plan represents preferred device assignment, a different
measurement from a physical hardware trace. These results support keeping
the existing rollout backend. A rollout runtime would need demonstrated NPU
placement on a real checkpoint, current-policy parity across adapter
updates, and a lower end-to-end step time including transfers than the
existing cached Metal lane.

[Per-trial timings and placement](measurements.json) ·
[Apple Core ML compute-unit controls](https://apple.github.io/coremltools/docs-guides/source/model-prediction.html#specifying-compute-units)

Run the experimental harness on Apple Silicon with the existing Télos MLX
dependencies, Core ML Tools 9, and full Xcode available.

```sh
PYTHONPATH="$PWD" MLX_ENABLE_TF32=0 python scripts/benchmark_ane_grpo.py /tmp/ane-grpo.json --pairs 15
```

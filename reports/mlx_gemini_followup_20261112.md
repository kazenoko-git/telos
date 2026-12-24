# Gemini proposal audit and QKV/RoPE training results — 2026-11-12

The fused QKV unpack / traditional RoPE / head permutation proposal produced a
repeatable short-run training improvement. After matching the RoPE table and
backward operation order to MLX, the integrated opt-in implementation measured
**49,377 versus 46,147 input tokens/s (+7.0%)**, with mean peak MLX allocation
falling from **1.276 to 1.219 GiB**, approximately **59 MiB / 4.5%**. Both pair
orders improved throughput. The installed runtime remains MLX 0.32.2;
the separately tested 0.32.4 runtime did not establish a speed advantage and
used more allocation for this workload.

## Integrated implementation

`--experimental-qkv-rope` enables a custom Metal forward and first-order VJP.
It replaces split, head permutation and the two Q/K RoPE calls, producing
contiguous Q/K/V in `[B,H,T,64]`. Backward applies transpose rotations and writes
the packed QKV cotangent directly. Standard linear autodiff still computes
input and projection-weight gradients. Checkpoint parameter shapes are unchanged.

The option supports equal query/key/value head counts and head dimension 64.
The block uses its reference path for unsupported shapes, dtypes, devices, or
sequences longer than the precomputed table. Trainer configuration rejects an
opt-in model with no eligible layers. A shared FP32 trig table is prepared
before compilation and stored outside model state, parameters and checkpoints.
At sequence length 256 it is **64 KiB**, correcting the proposal's 32 KiB count.
No unbounded global sequence-table cache is added to production code.

The option is disabled by default. Its tested FP32 and BF16 outputs and
gradients match MLX RoPE bit for bit, including full masked-AR gradients on the
small test model. Four small-model AdamW updates, model weights, FP32 masters
and optimizer tensors also matched bit for bit. This establishes equivalence
for those tested shapes, dtype paths, update settings and MLX version. It is not
a proof covering every model, runtime, or long training run.

## Real-corpus training measurements

All comparisons used Apple M5 Pro / 24 GiB, AC power with mode 2, 49,166,848
parameters, real corpus, causal AR, width 512, 14 layers, eight equal heads,
sequence 256, MBS8 / accumulation8, seed 42 and 16,384 input tokens/update.
BF16 model weights, FP32 master weights, AdamW and clipping were unchanged.
The reference already enabled compiled accumulation, forced fused attention,
packed SwiGLU and `MLX_MAX_OPS_PER_BUFFER=16` / `MLX_MAX_MB_PER_BUFFER=16`.

Each fresh-process trial completed 64 updates; throughput excludes the first
12. Rates measure completed training-step calls, excluding initial setup,
corpus preparation outside those calls and final checkpoint writes. Peak
allocation includes warmup. Rates count input tokens, not next-token targets.
Pooled rates use total warmed tokens divided by summed step time.

Initial isolated source/runtime experiment, forward then reversed order:

| Runtime and path | Warmed tok/s, runs 1 / 2 | Pooled tok/s | Mean peak MLX GiB |
|---|---:|---:|---:|
| MLX 0.32.2 reference | 46,954 / 45,986 | 46,465 | 1.279 |
| MLX 0.32.2 + prototype QKV | 50,080 / 48,769 | 49,416 | 1.223 |
| MLX 0.32.4 reference | 46,505 / 45,200 | 45,843 | 1.528 |
| MLX 0.32.4 + prototype QKV | 47,273 / 46,891 | 47,081 | 1.454 |

The prototype gained 6.3% on MLX 0.32.2. Upgrading the reference alone was about
1.3% slower and consumed about 19.5% more peak allocation. Version comparisons
do not isolate one upstream change; no runtime upgrade was applied.

The isolated experiment imported an exact v1.3.2 source export while unrelated
work continued in the shared checkout. `source_manifest.json` verifies the
relevant snapshot files against the tag. Its per-trial `metadata.json` commit
fields record the working checkout's commit, not the exported source; use the
manifest for source provenance. MLX 0.32.4 was installed only into
`/private/tmp/telos-mlx-0.32.4` and selected in fresh subprocesses.

Final integrated current-checkout comparison, A/B/B/A:

| Path | Warmed tok/s, runs 1 / 2 | Pooled tok/s | Mean peak MLX GiB |
|---|---:|---:|---:|
| Existing fast path + 16/16 buffers | 46,674 / 45,228 | 45,939 | 1.279 |
| Same + `experimental_qkv_rope` | 49,624 / 48,465 | 49,038 | 1.215 |

After the RoPE constants and VJP operation order were aligned, the individual
pair gains were 5.4% and 8.7%. Absolute rates across the experiments should not
be interpreted as additional optimization gains.
All 12 full-model runs completed, processing 12,582,912 input tokens. No memory
guard fired and swap usage remained at 2,505 MiB with 1,591 MiB free. The
profiler used an advisory 3.2 GiB MLX cap and update-boundary/sampled system
guards; these are not hard OS limits. MLX allocation is not whole-system RAM.

Each trial lasted roughly 21–24 seconds. These measurements do not establish
multi-hour thermal throughput, model quality or convergence equivalence.

## Numerical and regression checks

- FP32/BF16 packed projection tests checked Q/K/V outputs, incoming activation
  gradients and projection-weight gradients. V permutation was exactly equal.
- At the shape-matched BF16 B8/T256/D512 block, all parameter and incoming-hidden
  gradient comparisons passed. Under 16/16 buffers, median block times were
  3.171 versus 3.016 ms on 0.32.2, and 3.638 versus 3.682 ms on 0.32.4.
  Absolute block peaks include retained audit/parity arrays and are not
  directly comparable with full-model peaks.
- Tests cover the actual masked AR reduction, including an entirely special-token
  sequence, compiled accumulation, four changing-LR optimizer updates, FP32
  masters, optimizer-state comparisons, and checkpointed/non-checkpointed paths.
- The final focused GPU suite passed **37 tests**. Python compilation, CLI flag
  exposure and `git diff --check` also passed.
- A broader run encountered two failures in the existing
  `test_mlx_checkpoint_gradients.py` tolerance comparisons. Both reproduced
  independently on the untouched v1.3.2 export, including the FP32 mismatch
  pattern. Their tolerances were not changed. Baseline reproduction output is
  in `logs/gemini_mlx_baseline_tests_20261112/pytest.txt`.

The earlier prototype results above used a Python-generated trig table and
different FP32 operation ordering; the following matched rerun supersedes its
numerical results. Both runs used the corrected integrated implementation in
ABBA order. Their pooled rate was **49,377 versus 46,147 tokens/s (+7.0%)**, and
mean peaks were **1.219 versus 1.276 GiB**.

| Paired final checkpoints | Relative L2 weight difference |
|---|---:|
| First reference vs first candidate | 0.00661 |
| Second reference vs second candidate | 0.00358 |
| Reference vs repeated reference | 0.00841 |

Maximum elementwise BF16 difference was 0.0078125. The corrected candidate's
per-operation results matched bitwise in the focused tests, but the full-model
training checkpoints were not identical. The repeated reference moved more
than either paired candidate comparison, showing substantial run-to-run GPU
variation in this workload. Final logged losses are saved in each trial's
console log. These short trajectories do not guarantee general model-quality
equivalence. The right claim is that the implementation computes the tested
operation and optimizer step identically, while long-run training quality and
cross-run final weights remain unproven.

## Corrections to the supplied analysis

The proposal correctly identified a Metal attention-backward version difference.
The shared 0.32.2 C++ VJP primitive exists, but its Metal backend's
`ScaledDotProductAttentionVJP::use_fallback` returns true and `eval_gpu` is
unimplemented. The 0.32.4 Metal backend supplies a dedicated blocked VJP.
The local graphs confirm composed Softmax/Matmul nodes on 0.32.2 and a dedicated
VJP node on 0.32.4. A dedicated primitive is not itself evidence of a speedup.

Sources: [0.32.2 Metal attention backend](https://github.com/ml-explore/mlx/blob/v0.32.2/mlx/backend/metal/scaled_dot_product_attention.cpp),
[0.32.4 Metal attention backend](https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/backend/metal/scaled_dot_product_attention.cpp).

Other unsupported guarantees were not adopted: exact trigonometric parity from
Python-generated tables, guaranteed zero saved activation storage, cache
residency, estimated launch counts, predicted memory savings, and a hardware
ceiling inferred from rejection of two candidates. Python `sum()` would also
retain a sequential addition chain in the proposed clipping rewrite. The
RMSNorm-fusion hypothesis was not implemented or benchmarked in this follow-up.

## Reproduction and artifacts

```sh
export MLX_MAX_OPS_PER_BUFFER=16
export MLX_MAX_MB_PER_BUFFER=16
# Add --experimental-qkv-rope to the same training command / config.

.venv/bin/python scripts/benchmark_mlx_round2.py \
  --output logs/my_qkv_comparison --updates 64 --warmup 12 \
  --variants buffers16 qkv_rope
```

Implementation: `telos/models/mlx_qkv_rope.py`, the guarded block branch,
trainer/config/CLI wiring, and `tests/test_mlx_qkv_rope.py`. Existing profiling
and round-two benchmark tools expose the new option.

Audit/prototype scripts: `scratch/gemini_mlx_20261112/`. These are local research
tools; the version comparison expects the source export and isolated runtime
paths described above. They are not required by production training.

Raw evidence:
- `logs/gemini_mlx_qkv_20261112/`: initial graph, parity and block timings.
- `logs/gemini_mlx_versions_audit_20261112/`: 16/16 block audits on both versions.
- `logs/gemini_mlx_full_20261112/`: isolated full-model runtime/prototype runs,
  source manifest and final-weight comparisons.
- `logs/gemini_mlx_integrated_20261112/`: integrated A/B/B/A runs, aggregate,
  final-weight comparisons and final regression JUnit report.
- `logs/gemini_mlx_exact_table_20261112/`: corrected-table A/B/B/A runs and
  final-weight comparison. This is the current full-model numerical evidence.

Model weights remain local. No release, commit, push, global shell changes,
training-default changes or installed-runtime upgrade was performed here.

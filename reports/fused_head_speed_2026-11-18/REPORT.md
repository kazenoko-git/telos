# Fused head speed investigation

The requested acceptance condition remains unmet. The v1.7.8 Metal head still
takes longer than the standard head. Its isolated head allocation advantage
also fails to reduce peak allocation in the tested complete training runs.

## Complete training measurements

Apple M5 Pro, 24 GB, MLX 0.32.2, BF16 weights and FP32 master weights.
Each shape uses four fresh processes in full/Metal/Metal/full order, 256
optimizer updates each. The first 64 updates are excluded from throughput.
Rates pool input tokens divided by synchronized training-step elapsed time.
The timer includes loss, backward, accumulation, clipping and optimizer work.
Peak allocations include initialization and all updates. Checkpoint export is
outside the update timer.

All runs use width 512, four transformer layers, effective batch four and the
same real corpus, seed, initial weights and schedule within a shape.
The planner selected microbatch four, accumulation one and no activation
checkpointing for every sustained run. The token budget is 524,288 per run at
context 512 and 262,144 at context 256. The larger vocabulary expands the model
to 46,141,952 parameters. The smaller-vocabulary model has 17,043,968 parameters.

| Vocabulary | Context | Standard tokens/s | Metal tokens/s | Throughput change | Standard peak MiB | Metal peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65,024 | 512 | 33,176 | 26,291 | −20.8% | 1,781.77 | 1,799.66 |
| 8,192 | 256 | 94,250 | 80,173 | −14.9% | 592.07 | 676.38 |

Initial weights have identical SHA-256 hashes within each shape. Both runs of
each mode completed without memory-guard failures. GPU clocks were unlocked.
These are short training-performance comparisons, with no convergence claim.
Raw metadata, step timings and completion summaries are in the adjacent
directories named by vocabulary and mode.

A preliminary 48-update sweep is also retained. It precedes the sustained
measurements and is excluded from the table. Its 4 GiB planning ceiling
selected a different microbatch and accumulation plan. It cannot be pooled
with the 5 GiB sustained runs.

## Kernel experiments

- Removing global atomics by assigning complete gradient regions to individual
  threadgroups repeated projection work per feature region. At the large head,
  the correct 128-feature version took about 99 ms and 270 MiB, slower than the
  existing Metal head. A wider version failed gradient comparison and was
  discarded.
- Retaining full logits and computing derivatives inside gradient-owner groups
  took about 88 ms and 516 MiB. This also failed the speed requirement.
- Native matrix multiplies with bounded vocabulary-gradient bands reached
  about 36–38 ms and 243 MiB with a one-operation command-buffer limit. The
  equivalent default command-buffer policy retained more allocations.
- Native vocabulary tiling with 1,024 classes per band and a one-operation
  command-buffer limit reached about 25 ms and 436 MiB. This reduces the head
  allocation advantage relative to the existing 270 MiB Metal implementation.
  It needs a matched baseline under the same runtime policy and complete
  training measurements.
- Static extents and additional tensor tile aspect ratios failed to beat the
  existing 64 × 128 tensor tile. Correctness comparisons checked per-token
  loss and both hidden and weight gradients. Failed variants were excluded.

The tests above do not establish a deployable kernel that meets the requested
speed and memory targets. The released kernel remains unchanged by this
investigation. The profiler now accepts the Metal mode so the full training
comparison can run through its existing entry point.


## Bounded native tiling follow-up

A second four-process full/vocabulary/vocabulary/full comparison used the same
large-vocabulary training workload, 256 updates and 64 excluded warmup updates.
Both modes set `MLX_MAX_OPS_PER_BUFFER=1` before importing MLX. The tiled mode
used `--fused-vocab-loss --fused-vocab-chunk-axis vocab
--fused-vocab-chunk-size 1024`. Raw measurements are in the `bounded-*`
directories. This compares the existing native matrix-multiply vocabulary
tiling path, whose runtime buffer retention depends on the command-buffer
policy.

| Mode | Pooled tokens/s | Peak MiB |
| --- | ---: | ---: |
| Standard, one-operation buffers | 29,031 | 1335.65 |
| Native vocabulary tiling, one-operation buffers | 33,312 | 1107.15 |

Native tiling improved throughput by 14.7% and reduced peak allocation by 17.1% relative to the standard head under the same one-operation-buffer policy. Against the earlier default-policy standard training runs, its throughput was approximately equal and its peak allocation was about 38% lower. These are separate process sets with unlocked clocks, so the cross-policy comparison remains provisional.

The isolated head comparison used 80 measured calls per process in
full/vocabulary/vocabulary/full order, with the same one-operation-buffer policy.
The standard head averaged 24.09 ms and 703 MiB. Native vocabulary tiling averaged
25.59 ms and 436 MiB. The head therefore remained approximately 6% slower,
missing the requested speed threshold even though complete training improved
under that same scheduling policy. A sweep of 1,536/2,048/3,072/4,096-class bands
also missed the head-speed threshold.

A full-forward/native-recomputed-backward prototype took approximately 38 ms
and 404 MiB. It was excluded from integration.


Validation after the investigation passed 416 tests with 7 skipped. Release lint and diff checks passed.

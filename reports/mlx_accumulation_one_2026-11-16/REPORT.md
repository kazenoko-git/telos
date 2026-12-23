# Accumulation=1 compiled evaluation targets — 2026-11-16

Implemented in the isolated `codex/mlx-accumulation-one` worktree, based on
`f558146`. This prototype removes a repeated host tree traversal. No throughput
improvement has been established. The original checkout and other agents'
worktrees were not edited. No commit, release or runtime change was made.

## Change

`MLXTrainingStep` previously rebuilt `model.parameters()` and flattened model,
optimizer, loss and FP32-master trees on the host after every compiled GA=1
update. The compiled function now returns those evaluation arrays as a flat
tuple. Tree collection occurs during tracing. Synchronous evaluation, bounded
asynchronous submission, learning-rate state and the public `(loss, metric)`
return contract are preserved. GA>1 still follows the existing helper.

The compiler already captures model/optimizer/master/RNG state. Returning the
arrays supplies evaluation roots without introducing new arithmetic. This is
consistent with MLX's explicit captured-state requirements:
https://ml-explore.github.io/mlx/build/html/usage/compile.html

## Correctness

`PYTHONPATH=. /Users/ivansamuel/Documents/Projects/telos/.venv/bin/python -m pytest -q tests/test_mlx_step.py tests/test_mlx_compiled_accumulation.py`

**13 passed.** Added FP32/BF16 tests compare synchronous versus asynchronous
updates, changing and zero learning rates, transitions from asynchronous to
synchronous calls, repeated draining, full model and optimizer state, masters,
and saved weights. Existing tests cover reference-update parity, accumulation
fallback and RNG advancement/replay. Benchmark script compilation and
`git diff --check` passed.

The real-corpus synchronous comparisons also produced exactly equal final
states: all **346 array tensors** (model, moments, masters, array-valued LR/step
state and RNG), across four 176-update runs and a separate 512-update pair.
`state_comparisons.json` records raw-tensor SHA256 comparisons. Full optimizer
restart/resume and large-model stochastic training were not exercised here.

## Timing evidence and limits

Apple M5 Pro, MLX 0.32.2, 49,166,848 parameters, causal AR, BF16 weights,
FP32 masters, vocabulary 8192, sequence 256, microbatch 8, GA=1, real local
`english_corpus_5b.bin`, seed 42, changing LR and AdamW. Model defaults were
matched; the other fusion experiments were not enabled. Rates count input
tokens and include the final GPU drain. Initialization, warmup and state
export are excluded.

| Run | Reference input tok/s | Candidate input tok/s |
| --- | ---: | ---: |
| Exploratory first pair | 30,804 | 31,624 |
| Exploratory reverse pair | 32,734 | 32,877 |
| Longer first pair | 30,899 | 15,184 |

Exploratory runs used 16 warmup + 160 measured updates. Focused tests overlapped
part of this sequence, so these are exploratory evidence only. The longer
comparison used 32 warmup + 480 measured updates. Desktop/screen-sharing load
changed substantially and timings deteriorated. The third long run was
terminated; the remaining long sequence was not run. A follow-up asynchronous
comparison stopped before model construction because system headroom was below
the 512-MiB free-swap guard. No asynchronous throughput result is available.

These measurements cannot support a speedup or regression estimate. The change
is a correctness-checked prototype pending clean timing confirmation; it should
not be promoted on a performance claim from this run.

## Reproduce

Run from this worktree with the existing MLX environment. The harness loads
reference source from the recorded Git revision; each trial uses a fresh process.

```sh
PYTHONPATH=. /Users/ivansamuel/Documents/Projects/telos/.venv/bin/python \
  scripts/benchmark_mlx_accumulation_one.py \
  --variant reference --steps 480 --warmup 32 \
  --data /Users/ivansamuel/Documents/Projects/telos/data/english_corpus_5b.bin \
  --output reports/mlx_accumulation_one_2026-11-16/new_reference.json
```

Repeat with `--variant candidate`, reversing order for the second pair. Add
`--asynchronous` to both sides for a separate dispatch comparison. The final
harness records system samples and separately measures reference target-tree
harvesting cost; those fields were added after the completed timing trials.
They are absent from the earlier JSON files. It rejects inadequate memory
headroom before training and samples headroom every 32 updates. State tensors
are saved locally alongside each completed result and are not intended for Git.

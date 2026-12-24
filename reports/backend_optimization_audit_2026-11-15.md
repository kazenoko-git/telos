# CUDA, MLX and XLA optimization audit — 2026-11-15

## Scope and evidence

Primary source: remote main `08e56fe6662ff7cc65ce253d27b20275cd25fab8`, inspected in
`/Users/ivansamuel/Documents/Projects/telos-document-release-v1.6.2`.
Remote HEAD/main matched that worktree when checked. The original checkout is
`0092161` with unfinished changes and experiments; it was inspected separately.
No production code, defaults, dependencies, commits or remote state were changed.

Reviewed shared model components, training loops, AR/MDLM/UNDLM and COROSred
dispatch/loss paths, data transfer, SFT/DPO, compilation and benchmark timing.
This is a source audit with focused baseline execution, not an exhaustive profile
of every inference/evaluation adapter or a hardware performance comparison.

Local runtime: Python 3.13.14, PyTorch 2.13.0 (CUDA unavailable), MLX 0.32.2
with working Metal. TPU execution was unavailable. No new speedup is established.

## Prioritized findings

Locations below refer to the v1.6.2 worktree unless explicitly marked local.
Priority is an engineering assessment; it is not a measured speed ranking.

| Priority | Backend / workload | Verified source observation | Proposed action and validation |
|---|---|---|---|
| 0 | CUDA benchmark | `training/trainer_pytorch.py:963` times host execution without a CUDA completion fence; reporting can return while work is queued. Logging synchronizations occur outside the step timer. | Establish completed-work aggregate throughput with fences at measurement boundaries, CUDA-event latency, explicit warmup and distributed maximum elapsed time. Avoid synchronizing every production update. |
| 1 | XLA SFT/DPO | `posttrain/trainer.py:95` pads only to each batch's longest example; chosen/rejected are collated independently. `_collate` constructs and assigns device tensors per example. | Pretokenize once; collate on CPU; use fixed or bounded bucket lengths and bulk device transfer. Measure compile counts/time and transfers. Preserve masking, truncation and resumed record selection. |
| 1 | XLA SFT/DPO | `posttrain/trainer.py:485` all-reduces loss and calls `.item()` on every worker every update, although printing happens every ten updates. This follows `xm.mark_step()`. | Run the reporting collective and scalar read only at a shared logging cadence on **all** ranks, with a deliberate graph boundary. Validate collective ordering, resume parity and compile counts on real TPU. |
| 1 | CUDA SFT/DPO | `posttrain/trainer.py:646` uses default AdamW; the update loop has no autocast, scaler or compile configuration. Multi-GPU uses DataParallel (`:107`). | Add explicit precision and compile options; benchmark fused AdamW and DDP. Keep FP32 update state and numerically stable reductions; validate FP16 scaling, BF16 updates and checkpoint/resume compatibility. A checkpoint's dtype still determines current arithmetic; absence of autocast alone does not prove every run is FP32. |
| 1 | MLX SFT/DPO | `posttrain/trainer.py:322–353` differentiates and updates without `mx.compile`; DPO rebuilds its loss closure/transformation inside the loop and separately evaluates reference scores. | Hoist loss transforms; compile stable-shape policy loss/gradient and update with explicit model/optimizer/RNG state. Assess merging reference evaluation or caching reference log probabilities. Preserve reference weights and FP32 masters in resume state. |
| 1 | All SFT/DPO | `_collate` tokenizes sampled records on every update; DPO performs two policy and two reference forwards per update. | Cache encoded records; optionally cache frozen-reference scores keyed by record, tokenizer, truncation and reference identity. Compare concatenated chosen/rejected forwards against separate forwards under a fixed memory budget. Preserve summed response log probabilities and sample order. |
| 2 | CUDA/XLA AR | `diffusion/ar.py` makes a contiguous `[B,T-1,V]` copy after the model has already projected all T positions. CE chunking happens after full logits/copy allocation. | Add a next-token projection path like MLX's, then investigate projection-plus-loss tiling/fusion. Validate all-token and special-token reduction semantics before changing interfaces. CUDA CE chunking does not remove the original logits allocation. XLA may optimize intermediate buffers; inspect HLO/memory rather than assuming physical copies. |
| 2 | MLX SFT/DPO | `_mlx_logps` casts full vocabulary logits to FP32 and forms full log-softmax before gathering selected classes. Pretraining already has a custom CE path. | Evaluate class-index CE with safe ignored labels for SFT and negative per-token CE summed per response for DPO; retain FP32 reductions. Compare outputs, gradients, masters and optimizer state. Projection fusion is a separate candidate. |
| 2 | CUDA/XLA GQA | `models/components.py:130` explicitly repeats K/V heads before SDPA. | Benchmark native grouped-query attention on supported CUDA kernels. Do not remove expansion universally: verify backend, dropout, mask and backward support; assess actual XLA lowering separately. |
| 2 | CUDA/XLA transformer | PyTorch uses separate Q/K/V GEMMs and separate gate/up GEMMs; MLX already packs these projections. | Prototype packed projections with checkpoint conversion and tied-parameter safeguards. Measure full updates, not only projection microbenchmarks; verify DDP and compiled execution. |
| 2 | CUDA memory policy | `trainer_pytorch.py:219–239` enables checkpointing for any GPU <=16 GiB or width >=1024, even if explicit config is false. | Support explicit auto/on/off and choose auto from model/batch/sequence memory headroom. Compare recomputation cost against the largest useful microbatch. This is a verified heuristic, not evidence that checkpointing is slower for every workload. |
| 2 | CUDA input | `training/dataloader.py` pins each fetched batch; the prefetch worker transfers on the default stream without an explicit copy stream/event pipeline. | Profile allocation and overlap; compare reusable pinned staging buffers and an event-controlled transfer stream. Handle buffer lifetime, cancellation and exact checkpoint cursor consumption. Threading plus nonblocking transfer does not establish overlap. |
| 2 | XLA pretraining | No device prefetch queue is used; scalar LR/schedule values change at a cadence, and manual GC/malloc trimming runs every 50 steps. | Profile input stalls, recompilation and maintenance pauses. Evaluate a device loader and tensor-valued schedules while preserving the current numerical schedule. Do not silently trade a new LR trajectory for fewer compiles. |
| 2 | MLX accumulation | `mlx_step.py` full-step fusion and async path apply only to accumulation=1; accumulation>1 uses the bounded-memory helper, materializing gradients between microbatches. | Compare compiled accumulation and bounded dispatch/pipelining at equal effective tokens/update. Keep the materialization bound; removing it can retain all activation graphs. |
| 3 | Masked objectives | MDLM computes CE for every position then applies the mask; UNDLM intentionally scores content beyond just corrupted positions. | Consider fixed-capacity selected-position projection for MDLM only, preserving per-example normalization and zero-mask behavior. Data-dependent compaction is especially risky for XLA shape stability. Do not restrict UNDLM to corrupted positions as a purported equivalent optimization. |

## Existing MLX experiments: carry forward carefully

The original checkout contains an untracked QKV/RoPE implementation plus modified
model/trainer/config/CLI wiring. It is absent from the inspected released model.
The local `reports/mlx_gemini_followup_20261112.md` reports +7.0% short-run
throughput and about 4.5% lower peak MLX allocation for one 49M AR workload.
`reports/mlx_optimisations_round2_20261112.md` reports command-buffer memory gains.
These are historical local results, not rerun measurements on v1.6.2.

Retest the existing opt-ins on current code before inventing replacement kernels:
compiled accumulation, forced fused attention, packed SwiGLU, command-buffer
limits, then QKV/RoPE. Use paired/reversed order and sustained measurements.
Keep the tested runtime fixed first; a newer attention implementation is not
automatically faster. Tiled vocabulary loss is already implemented but remains
an experimental memory/compute tradeoff, not a guaranteed throughput gain.

## Validation performed

Executed against the current v1.6.2 source using the original checkout's venv:

```sh
/Users/ivansamuel/Documents/Projects/telos/.venv/bin/python -m pytest -q \
  tests/test_attention.py tests/test_posttrain.py \
  tests/test_cuda_posttrain_devices.py tests/test_mlx_step.py \
  tests/test_mlx_compiled_accumulation.py tests/test_mlx_losses.py \
  tests/test_mlx_ar_projection.py
```

Result: **45 passed in 1.53s**. This includes CPU and local Metal execution plus
contract/mocked checks; it does not establish CUDA/TPU hardware behavior,
distributed throughput, long-run convergence or full-suite acceptance.

## Measurement gates for implementation

1. Fix timing and freeze baseline source/config/runtime first.
2. Measure AR, MDLM, UNDLM, COROSred, SFT and DPO separately. Include small and
   larger models, short/long sequences, MHA/GQA and accumulation=1/>1.
3. Match effective tokens/update, dataset position, optimizer, precision and LR
   schedule. Record both input tokens and supervised tokens; padding is not work.
4. Compare completed-work throughput, latency distribution, peak allocation/RSS,
   compile time/count, input time and communication time. Separate startup from
   steady state and include an end-to-end checkpoint-inclusive result.
5. Check loss, gradients, update state and interrupted/resumed behavior before
   sustained runs. Approximate precision changes need convergence/quality checks.
6. Run real single/multi-GPU CUDA and single/multi-device XLA before claiming
   cross-backend optimization success. Local CPU mocks cannot substitute.

## Primary documentation consulted

- [CUDA timing and stream semantics](https://docs.pytorch.org/docs/stable/notes/cuda)
- [PyTorch/XLA recompilation causes](https://docs.pytorch.org/xla/master/perf/recompilation.html)
- [PyTorch/XLA shapes and device loading](https://docs.pytorch.org/xla/release/r2.9/learn/xla-advanced.html)
- [MLX compilation and captured state](https://ml-explore.github.io/mlx/build/html/usage/compile.html)

Documentation describes mechanisms; expected gains above remain hypotheses
until measured in Télos on the relevant hardware and runtime.

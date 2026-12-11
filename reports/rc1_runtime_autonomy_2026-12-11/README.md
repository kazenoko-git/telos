# rc1 runtime autonomy on Apple M5 Pro

The final pass used PyTorch 2.13 on CPU, a single Torch thread, five
alternating pairs, and synthesized OPT and Mistral checkpoints. OPT
exercised a family outside Télos's external Torch allowlist. The Mistral
fixture loaded a local factory that changes the query projection. These
were holdout-style local fixtures. A live model release and independently
blinded fixtures remain separate acceptance tests.

The training baseline uses the same Télos recipe in eager mode or with
uncached GRPO rollout. Serving compares eight active requests with one
active request on the same in-process HTTP app. All pairs passed adapter
tensor or generated text parity. This checks equivalent computation over
these short workloads. Model quality at realistic training budgets remains
unmeasured.

| Workload | Baseline median | Candidate median | Relative end-to-end change |
| --- | ---: | ---: | ---: |
| OPT SFT, eager vs autotune | 1.809 s | 1.898 s | +4.9% time |
| Custom Mistral SFT, eager vs autotune | 1.803 s | 1.743 s | −3.3% time |
| External OPT GRPO, uncached vs shared prefill | 1.869 s | 1.851 s | −1.0% time |
| Eight requests, serial vs interleaved | 26.79 ms | 29.09 ms | +8.6% time |
| Same serving test, median trial p95 first token | 22.08 ms | 6.93 ms | −68.6% latency |

The final SFT trials skipped compilation because their short projected
eager runtimes were below the tuning threshold. In the initial three pairs
before that threshold was added, the custom compiled forward-and-backward
probe was approximately 3.2× faster at its warm median and had a 25.6 s
median compile cost. The tuner selected eager because the four-update run
could not amortize compilation. In that initial pass, full-graph capture
of the OPT workload was rejected by Torch and eager completed the run.

The results include modeled USD at an illustrative equal rate of USD 1 per
hour. The modeled batch cost changes in direct proportion to end-to-end
time. No cloud jobs were billed and no energy measurement was collected.
The data establishes a latency benefit for this serving fixture. No row
cleared the proposed 10% joint end-to-end speed and cost threshold.

[Initial raw trials](initial.json) · [Final raw trials](final.json)

Reproduce from the repository root:

```sh
PYTHONPATH="$PWD" .venv/bin/python scripts/benchmark_rc1_runtime.py \
  --pairs 5 --output /tmp/telos-rc1-runtime.json
```

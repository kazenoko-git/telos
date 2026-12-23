# AFM concurrency experiment — 31 October 2026

Hardware: MacBook Pro, M5 Pro (15 CPU cores), 24 GB unified memory.
OS: macOS 27.2 (26B123). Runtime variant: AFM 3 Core Advanced; contextSize: 8192.
Low Power Mode: OFF throughout. Thermal state: nominal at batch completion.

Independent LanguageModelSession objects in one process, sharing SystemLanguageModel.default.
Each task creates its own session and waits at a barrier so all N sessions exist before requests start.
Short similar prompts with distinct example IDs; temperature 0; maximumResponseTokens=192.
The framework reported 194 output tokens per successful response; counts below use its usage counters.
One preliminary single-session warmup was excluded. No output-quality scoring was performed.

| Sessions | Runs | Aggregate output tok/s | Mean per-session output tok/s over batch | Batch wall seconds | Median TTFT seconds | Max TTFT seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 46.86 | 46.86 | 4.16 | 1.06 | 1.36 |
| 2 | 2 | 50.23 | 25.12 | 7.72 | 2.64 | 4.63 |
| 4 | 2 | 51.74 | 12.94 | 15.00 | 6.33 | 11.98 |
| 8 | 1 | 51.38 | 6.42 | 30.21 | 14.07 | 27.13 |

All 22 requests across the seven measured batches succeeded. Streams' first-content-to-completion
intervals were successive rather than overlapping materially; active-stream decode was about
55–61 tok/s. Aggregate includes queueing, prefill, generation and small setup overhead. Per-session
batch throughput is aggregate/N, not the speed while a session is actually emitting output.
TTFT is measured at the first nonempty streamed snapshot and includes queueing; a snapshot can
contain multiple tokens. Decode excludes tokens already present in that first snapshot.

Memory pressure was normal before all batches. It was warning after the 8-session batch, so the
runner stopped before its second 8-session run and before 16/32 sessions. Pressure was sampled at
batch boundaries, not continuously; the experiment does not prove AFM caused the pressure.
8 is the largest simultaneous session count tested successfully, not an API maximum.
No full 8k prompts, independent processes, power-mode comparison, or controlled peak-memory
measurement were tested. Session construction is not evidence of N independent resident models.

Reproduce from the repository root:

```sh
xcrun swiftc -O -parse-as-library reports/afm_concurrency_2026-10-31/benchmark.swift -o /tmp/telos_concurrency_benchmark
python3 reports/afm_concurrency_2026-10-31/run.py
```

Raw per-request measurements are in results.jsonl. Existing application code was unchanged.

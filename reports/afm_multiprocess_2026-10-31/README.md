# AFM separate-process concurrency — 31 October 2026

MacBook Pro M5 Pro, 24 GB; macOS 27.2 (26B123).
High Power Mode confirmed: pmset powermode=2 for AC and battery; AC connected.
See power.txt for the recorded settings. Low Power Mode=false in every worker.
Every worker creates a fresh SystemLanguageModel() and LanguageModelSession in a distinct process.
Every worker reported AFM 3 Core Advanced, contextSize=8192. All workers announce readiness
before the controller releases their stdin barriers. Each requests 192 output tokens at temperature 0
with a short hash-table explanation prompt distinguished by worker ID. Actual usage reported 194
output tokens per response. No preliminary warmup was excluded in this run.

| Processes | Repeats | Mean aggregate output tokens/s | Mean batch wall seconds |
|---:|---:|---:|---:|
| 1 | 2 | 47.48 | 4.10 |
| 2 | 2 | 51.79 | 7.49 |
| 4 | 2 | 51.93 | 14.94 |
| 8 | 1 | 52.66 | 29.47 |

All 22 requests completed without errors. All measured nonempty token-increasing streamed
response intervals are disjoint across processes: total pairwise overlap is 0 seconds.
Full timestamped chunk events, readiness PIDs, variant and thermal status are in results.jsonl.
Batch wall time is earliest worker request start to latest worker completion, excluding process
startup and barrier readiness. Aggregate rate includes inference queueing, prefill and decode.

Eight-process stream intervals (seconds after the earliest request started), in emission order:

- Worker 7: 0.927–3.956 s
- Worker 1: 4.512–7.725 s
- Worker 6: 8.284–11.431 s
- Worker 0: 11.999–15.074 s
- Worker 5: 15.634–18.749 s
- Worker 4: 19.310–22.328 s
- Worker 2: 22.921–25.941 s
- Worker 3: 26.532–29.473 s

Memory pressure sampled about once per second stayed normal. End-of-request thermal states
were nominal. All worker processes exited. No system settings or application implementation changed.

Interpretation: separate processes do not enable parallel streamed generation in this workload.
Near-constant aggregate throughput and nonoverlapping output intervals are consistent with
serialization in the shared system inference backend. This does not reveal Apple's scheduling
implementation or rule out internal prefill overlap, different scheduling for other workloads,
or different behavior on other OS/hardware versions. Short contexts only; not an 8k-context test.

Reproduce from repository root:

```sh
xcrun swiftc -O -parse-as-library reports/afm_multiprocess_2026-10-31/worker.swift -o /tmp/telos_afm_process_worker
python3 reports/afm_multiprocess_2026-10-31/run.py
```

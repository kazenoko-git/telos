# LFM 3 Omni concurrent generation — 31 October 2026

## Setup verified

- MacBook Pro M5 Pro, 24 GB; macOS 27.2 (26B123).
- High Power Mode (powermode=2 for both sources), AC connected; recorded in power.txt.
- Upstream checkout: /Users/ivansamuel/Documents/Projects/testrepos/mlx-vlm
- Commit: 918763c6875c80e82f9f48344dfad4763346fea8; mlx-vlm 0.7.11, MLX/Metal 0.32.4, Transformers 5.22.1.
- Isolated Python 3.11 environment: upstream checkout's .venv. Package versions saved in local/requirements-lock.txt there.
- Existing LM Studio checkpoint: /Users/ivansamuel/.lmstudio/models/LiquidAI/LFM3-Omni-2B-MLX-4bit
- No weight copies or model redownload; native upstream architecture implementation; offline mode enabled during serving.
- Server: http://127.0.0.1:8088, continuous batching, max-num-seqs=8, one resident model copy.
- Health endpoint reports effective context limit 128000; long-context behavior was NOT tested.

## Method

A warmup request was excluded; then two repeats at 1, 2, 4 and 8 concurrent streaming
OpenAI-compatible requests. Similar short hash-table prompts distinguished by request ID;
temperature=0, max_tokens=192. Same subject and cap as the AFM experiment, with the
additional instruction “Respond with text.” needed for Omni. Every measured response
reported exactly 192 completion tokens and finish_reason=length. The 600-word instruction
intentionally keeps generation running to the cap; answers are therefore truncated.
All reported cached_tokens values were zero, and the health endpoint reports APC disabled.

Aggregate tokens/s is total completion tokens divided by earliest request start to latest
request completion. It includes local HTTP, scheduling, prefill and decoding, but excludes
model load. It is not a pure decode-rate measurement. First content and subsequent chunks
were timestamped; positive overlap means streams emitted during overlapping time intervals.
A single GPU service batches requests; these are not eight separate model copies/processes.

| Concurrent requests | Mean aggregate output tok/s | Aggregate/N | Mean batch seconds | Median TTFT seconds |
|---:|---:|---:|---:|---:|
| 1 | 183.99 | 183.99 | 1.044 | 0.040 |
| 2 | 308.74 | 154.37 | 1.248 | 0.079 |
| 4 | 478.89 | 119.72 | 1.620 | 0.212 |
| 8 | 626.26 | 78.28 | 2.453 | 0.158 |

All 30 measured requests succeeded. Every multi-request run had overlapping stream intervals.
At 8 requests, pairwise interval overlap sums were 64.13 and 63.69 seconds (this sums pairs,
so it can exceed batch wall time). Full content, usage and timestamps are in results.jsonl.
Mean per-request throughput during its own request lifetime differs slightly from Aggregate/N.

The omitted warmup completed coherently and server logs reported about 187 decode tok/s.
It is recorded in warmup.json. This was a text-generation smoke test, not a model-quality,
vision, speech or long-context evaluation.

Memory pressure rose to warning after initial model load. The first sweep attempt was aborted
before recording batches; after confirming successful warmup and available capacity, the runner
was adjusted to permit warning while monitoring roughly every 0.2 s and cancel at critical.
All recorded batches observed warning, never critical. After the sweep, pressure readings fluctuated between normal and warning while the server remained loaded.
This is not an idle-system or equal-memory comparison with AFM.

## Comparison with the saved AFM separate-process experiment

AFM aggregate output tok/s: 47.48 / 51.79 / 51.93 / 52.66 at 1 / 2 / 4 / 8 processes.
Its streamed output intervals never overlapped. AFM requested 192 output tokens but its usage
reported 194 per request; its trial counts were 2/2/2/1, versus 2/2/2/2 here. Runtime architecture,
model, prompt instructions, measurement transport, load state and memory conditions differ.
At 8 requests LFM's observed aggregate throughput is about 11.9x AFM's; that is a local
workload throughput comparison, not a model-quality or universal performance claim.

## Running it

Server launcher (kept running after the experiment):

```sh
/Users/ivansamuel/Documents/Projects/testrepos/mlx-vlm/local/serve-lfm3-omni.sh
```

Rerun the benchmark while that server is running:

```sh
/Users/ivansamuel/Documents/Projects/testrepos/mlx-vlm/.venv/bin/python /Users/ivansamuel/Documents/Projects/telos/reports/lfm3_omni_concurrency_2026-10-31/benchmark.py
```

API base URL: http://127.0.0.1:8088/v1. Model ID is the full checkpoint path above.
Server log: upstream checkout's local/lfm3-server.log. LM Studio's runtime and weights unchanged.

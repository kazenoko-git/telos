# Matched MLX LoRA on Qwen3-0.6B

Both runtimes used the same BF16 weights, 12 Dolly training examples,
four held-out examples, tokenization, masks, sample order, rank-4 query/value
adapters, initial adapter values and AdamW settings. The harness compared
compiled updates on an M5 Pro with MLX 0.32.5 and MLX-LM 0.32.2. In each of
five alternating rounds, it timed the first update separately and measured
12 more updates on 438 supervised response tokens. This measures the
training loop. It excludes downloads, data preparation and saving.
[Qwen3 checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) · [Dolly dataset](https://huggingface.co/datasets/databricks/databricks-dolly-15k)

| Run | Response tokens/s | Process J per 1K response tokens | Final held-out NLL |
| --- | ---: | ---: | ---: |
| Initial Télos | 1,281.6 | 1.553 | 2.8741 |
| Initial MLX-LM | 1,261.6 | 1.483 | 2.8639 |
| Rerun Télos dense projection | 1,055.8 | 2.326 | 2.8741 |
| Rerun Télos response-only projection | 1,088.9 | 2.339 | 2.9099 |
| Rerun MLX-LM | 1,071.8 | 2.218 | 2.8639 |

Compare rows within a run. Throughput and energy shifted between sessions.
The optional response-only path avoids vocabulary projection on most
ignored token positions and passed a fixture loss-and-gradient parity
check. On this real-model run, it improved Télos throughput by 3.1%, used
0.6% more process energy per response token, and finished with higher
held-out NLL. It remains opt-in using `--response-only-sft`. These short
runs on four held-out examples do not establish a time or energy advantage
at matched quality.

The stock checkpoint includes two identical tensor names for its tied
embedding. Télos now checks that the copies agree before discarding the
duplicate. A separate two-update CLI smoke run used the stock checkpoint
and the new response-only option and saved an adapter successfully.

The energy values are measured macOS process counters. Host GPU energy is
recorded separately in the raw output. No billed compute was used.

[Initial raw trials](baseline.json) · [Response-only raw trials](response-only.json)

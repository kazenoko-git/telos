# Wider COROSred proposal audit

Expanding the frozen editor search to 1, 2, 3, 4 and 6 tokens with two fills per query produced **no new repaired tasks and no observed repair to function logic**. On the same 60 MBPP drafts, 1 of 49 failing drafts had a passing candidate and all 11 passing drafts had at least one regressing candidate.

| Proposals included | Distinct changed sources | Fail-to-pass edits | Pass-to-fail edits | Neutral |
|---|---:|---:|---:|---:|
| 1–2 tokens | 479 | 1 | 93 | 385 |
| 3–6 tokens | 546 | 2 | 125 | 419 |
| Deduplicated union | 870 | 2 | 192 | 676 |

The two fail-to-pass sources came from MBPP/600 and differ only by a final newline. Both kept the target function's AST identical and passed after the evaluator removed the interactive demo. The second-choice fill found no additional passing task. The observed oracle upper bound remains 12/60, including the cleanup-mediated pass, versus 11/60 for the untouched drafts.

The editor made 1,325 queries and spent 48.57 seconds in model-side wall time on the same Apple M5 Pro and BF16 PyTorch MPS setup. Twenty-nine drafts received no query. The wider run used teacher-forced entropy on saved, retokenized completions, which allowed one draft excluded by the original token-alignment guard to receive queries. The expansion also increased the per-length position budget and added a second-choice fill. The overall comparison measures their joint effect. The span and fill groups in the summary overlap.

We replayed all 870 changed sources under the same MBPP harness and reproduced the recorded outcomes. The task-level bootstrap interval for 1/49 passing-candidate coverage is 0.0–6.1%. The empirical bootstrap for 11/11 regression exposure is degenerate. The all-successes sample is small, so the observed 100% exposure should be reported as 11/11.

The test covers a bounded search over the existing drafts and this frozen editor. It does not measure longer rewrites or a different proposal model. See the [protocol](PROTOCOL.md), [raw results](results.jsonl), and [summary](summary.json).

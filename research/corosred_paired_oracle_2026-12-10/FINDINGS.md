# Paired COROSred proposal audit

The frozen Qwen3 editor supplied a passing proposal for **1 of 49 failing drafts (2.0%)** under the existing evaluator. That single pass came from truncation during post-processing. The audit observed zero fixes to function logic. Four of the 11 passing drafts had at least one proposal that broke them.

| Proposal budget | Distinct changed programs | Fixes | Regressions | Neutral |
|---|---:|---:|---:|---:|
| Single tokens | 48 | 1 | 13 | 34 |
| Adjacent two-token spans | 30 | 1 | 9 | 20 |
| Deduplicated union | 68 | 1 | 20 | 47 |

Ten changed programs appeared under both span lengths. Both lengths reached the same four regression-exposed tasks and the same repaired task. The task-level percentile bootstrap intervals (10,000 draws) were 0.0–6.1% for repair coverage and 9.1–63.6% for regression exposure. The regression interval is wide because only 11 drafts passed at baseline. These are proposal-level opportunities and risks. A deployed policy's pass rate depends on the edits it accepts.

The sole fail-to-pass case was MBPP/600. The frozen editor changed the interactive demo's assignment from `n = int(input(...))` to the invalid `is = int(input(...))`. The existing compile-and-trim cleaner then dropped the demo, including the call to input. The target function body stayed identical. The single-token and two-token queries yielded the same executed program.

The editor made 318 queries in 12.35 seconds of model-side wall time. AR drafting took 100.57 seconds across the 60 tasks. Thirty drafts yielded no eligible query under the retained-token alignment and filtering rules. Twenty failing drafts and ten passing drafts received at least one query. Coverage includes all 49 failing drafts. All 60 reference solutions passed, and a second sandbox execution reproduced all 128 recorded outcomes.

The observed upper bound for this budget and evaluator is 12/60 if an oracle accepts the single successful candidate and rejects every other edit. This audit used greedy proposals and one- or two-token masks. It supplies evidence about this proposal budget, with limited resolution on rarer repairs or broader edits. The task holdout is relative to the inspected prior research artifacts. The audit did not use HumanEval.

## Reproducibility

- Apple M5 Pro, PyTorch 2.13.0, MPS, BF16, on AC with macOS powermode 2.
- Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`, weights SHA-256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`.
- Qwen3-0.6B diffusion MDLM revision `c8d24a3f4adaeef46881b450e1bf7d1005203bd7`, weights SHA-256 `3485d18016ce6c302e8973809b47aa6369d6612ef9978d0690b4575d1193e932`.
- MBPP suite SHA-256 `d52c74008c2082dfe086dda87f51fbbaf36df5f6d727223f506a991444d5cf4b`.
- [Protocol](PROTOCOL.md), [per-task results](results.jsonl), and [machine-readable summary](summary.json).

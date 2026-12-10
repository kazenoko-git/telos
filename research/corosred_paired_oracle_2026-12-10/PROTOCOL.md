# Paired COROSred proposal audit

Use the frozen Qwen3-0.6B and Qwen3-0.6B diffusion MDLM revisions from the October study. Draw 60 MBPP tasks with seed 20261210 from the suite after its first 100 rows, excluding task IDs found in prior research JSON and JSONL artifacts. Keep HumanEval reserved. Freshness is relative to the inspected local artifacts.

Generate one greedy completion per task with a 128-token cap and the existing October stop rules. For each draft, query up to eight single tokens and four adjacent two-token spans, ordered by AR entropy. Only mask eligible retained executable tokens. Fill each masked span in one bidirectional pass with greedy per-position decoding. Deduplicate by executed source within each task. Test the unchanged draft and every distinct changed source with the same test harness and timeout. Do not expose test outcomes to either model.

Report fixes, regressions and neutral edits, repair coverage among failing drafts and regression exposure among passing drafts, with task-bootstrap intervals. Report results by span length and record editor queries and wall time. This is a bounded proposal audit using the supplied MBPP tests.

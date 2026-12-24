# Invalid Historical Evaluation Run (2026-10-18)

This directory preserves the initial evaluation run of `Qwen2.5-Coder-0.5B-Instruct` across Native AR, Native MDLM, and COROSred.

## Reasons for Invalidation:
1. **Invalid Mask Token ID**: The script used hardcoded `MASK_TOKEN_ID = 151669` (inherited from Qwen3), whereas Qwen2.5-Coder uses `151665` for `<|mask|>`. Token `151669` was out-of-vocabulary for Qwen2.5-Coder, producing ungrounded embeddings during masked forward passes.
2. **Undocumented Custom Decoder**: MDLM generation did not use the documented native decoder from the official repository (which preserves committed tokens via `& (x == mask_id)`). Instead, an undocumented custom loop repeatedly remasked tokens and generated degenerate byte sequences.
3. **AST Validity Parsing Bug**: `check_ast_validity` returns `Tuple[bool, Optional[str]]`. The script assigned this tuple directly to a field evaluated truthy in Python (`sum(1 for r in results if r["ast_valid"])`), inflating reported AST validity to 100.0%. Furthermore, it validated `clean_code` alone instead of the assembled executable program `prog`.
4. **Missing Per-Task Persistence**: Only `summary.json` was saved; per-task raw drafts, token probabilities, candidate positions, and exact execution outcomes were not persisted.

Refer to `research/qwen25_coder_corosred_eval_corrected_2026-10-18/` for the corrected, verified run.

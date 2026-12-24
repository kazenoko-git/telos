# Evidence-Bounded Evaluation: Interleaved COROSred Decoder

## Executive Summary
This evaluation directly implements the frozen pretrained **interleaved COROSred decoder** combining causal autoregressive drafting with bidirectional diffusion (MDLM) token-level inspection and sequential remasking/refinement on `Qwen2.5-Coder-0.5B-Instruct` paired with `dllm-hub/Qwen2.5-Coder-0.5B-Instruct-diffusion-mdlm-v0.1`.

The evaluation was executed on a strictly holdout split of 30 previously untouched MBPP tasks (MBPP/72 through MBPP/105).
Inference and evaluation were strictly decoupled into separate stages, with all generated outputs frozen to disk before benchmark unit tests were run.

### Benchmark Results (30 Untouched Holdout Tasks)

| Metric | AR Baseline (Qwen2.5-Coder-0.5B) | Interleaved COROSred | Delta |
| :--- | :--- | :--- | :--- |
| **Pass@1 (%)** | **53.3%** (16/30) | **16.7%** (5/30) | **-36.7%** |
| **Paired Fixes (Fail -> Pass)** | — | **0** (None) | — |
| **Paired Regressions (Pass -> Fail)** | — | **11** (MBPP/72, MBPP/77, MBPP/79, MBPP/80, MBPP/93, MBPP/94, MBPP/97, MBPP/98, MBPP/99, MBPP/102, MBPP/105) | — |
| **Cleaned AST Syntax Validity** | **100.0%** (30/30) | **96.7%** (29/30) | **-3.3%** |
| **Raw AST Syntax Validity** | **0.0%** (0/30) | **0.0%** (0/30) | **+0.0%** |
| **Mean Latency (ms)** | **1972.7 ms** | **5061.0 ms** | **2.57x** |
| **Median Latency (ms)** | **1669.6 ms** | **3485.4 ms** | **2.09x** |
| **P95 Latency (ms)** | **4235.7 ms** | **11776.9 ms** | **2.78x** |

### Latency Component Breakdown (Interleaved COROSred)
- **AR Drafting:** 2100.4 ms (41.5%)
- **MDLM Disagreement Probing:** 2221.2 ms (43.9%)
- **MDLM Sequential Refinement:** 337.0 ms (6.7%)
- **AR Cache Invalidation & Rebuilding:** 317.2 ms (6.3%)
- **Lexical Filtering & Routing Overhead:** 85.2 ms (1.7%)

### Compute Forward Pass Accounting
- **Total AR Draft Forward Passes:** 2405
- **Total MDLM Probe Evaluated Positions:** 1451
- **Total MDLM Refinement Passes:** 130
- **Total AR Cache Rebuilds:** 94

## Architectural Constraints Verification
- **Frozen Weights:** Pretrained weights untouched.
- **Zero Test Harness Leakage:** AST inspection verified no imports of sandbox or benchmark answers in decoder.
- **Single Trajectory:** Exactly one evolving sequence with no candidate pools or branching.
- **Rebuilt KV-Cache:** Full-prefix cache reconstruction applied on edits; validated by unit tests.
- **Prompt Immutability:** Asserted for every task.
- **Zero Unresolved Masks:** Asserted for every task.

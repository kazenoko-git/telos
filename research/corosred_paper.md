# When Should a Diffusion Model Edit Code?
## An Evidence-Bounded Evaluation of Confidence-Routed Repair in COROSred

**Ivan Samuel** · Wing It Research<br />
10 December 2026

## Abstract

Confidence-Routed Selective Re-Diffusion (COROSred) uses a masked diffusion model to propose edits to code drafted by an autoregressive (AR) model. In a matched-scale 50M comparison, COROSred reached 47.6% top-1 accuracy on a bidirectional infill probe and passed fewer programs than AR on HumanEval and two private execution tracks. A conservative Qwen3-0.6B policy repaired one program in a 30-task development replay. A Qwen2.5-Coder interleaved decoder regressed 11 passing programs and repaired none on a separate 30-task holdout.

To measure how much a better acceptance policy could recover, we audited frozen Qwen3-0.6B diffusion proposals on 60 MBPP drafts. A bounded one- and two-token search yielded 68 distinct changed programs. Expanding to 1-, 2-, 3-, 4-, and 6-token spans and two fills per query yielded 870 changed programs in 1,325 queries. Both searches found a passing candidate for the same one of 49 failing drafts. Both passing sources in the wider search preserved the target function and passed after the evaluator removed an interactive demo. The wider search exposed all 11 passing drafts to at least one regressing candidate. For this model pair and budget, the observed proposal set offered no demonstrated repair to function logic for a learned router to select.

## 1. Introduction

Autoregressive (AR) code models generate a program from left to right. Once emitted, an earlier token is ordinarily fixed. Masked diffusion language models (MDLMs) instead predict masked tokens from the surrounding sequence, which gives them access to both preceding and following context [1]. This makes diffusion a plausible editor for an AR draft: preserve the draft where it is reliable, mask selected positions, and ask a bidirectional model to propose replacements.

COROSred—Confidence-Routed Selective Re-Diffusion—was developed around this combination. Its implementation family includes unified AR and masked-infill training with a learned reliability head (LRH), as well as inference-time systems that pair pretrained AR and diffusion models. These systems share a broad motivation, but they are not one interchangeable model or one controlled experiment. This paper therefore reports the evidence by experiment rather than presenting the collection as a single benchmark comparison.

The central difficulty is the distinction between **token uncertainty**, **token error**, and **edit utility**. A model may be uncertain about a correct token. It may confidently generate a logically incorrect token. A diffusion model may disagree with a correct AR token because its conditional distribution differs, not because the AR token needs repair. Even when a proposed replacement is locally plausible, its effect on the complete program may be neutral or harmful. Reliable repair therefore requires predicting the outcome of an intervention, not merely ranking tokens by disagreement or reference mismatch.

We ask:

1. Does the internally trained COROSred model show a functional advantage over a matched-size AR model in the completed evaluation?
2. Can frozen pretrained AR/MDLM pairs improve generated programs through confidence-routed edits?
3. How much repair coverage does the frozen editor offer when the proposal budget expands?

The paired audit scores each proposed edit against its own unedited draft. It measures the opportunity available to a hypothetical policy that can select the best observed candidate, alongside the risk of damaging a correct program.

## 2. Background and Related Work

Masked diffusion language models progressively corrupt a sequence with mask tokens and learn to reconstruct masked content. MDLM gives a simplified training objective for this family [1]. Diffusion models have also been studied specifically for code generation, including work analyzing their decoding behavior and training strategies [2]. These results motivate examining diffusion models as code generators and editors; they do not establish that a pretrained diffusion model can safely repair a separate AR model's draft.

Infilling operations have also been incorporated into AR decoding. Self-Infilling Code Generation studies non-monotonic generation mechanisms that combine AR progress with code infilling [3]. COROSred is related in its use of infill operations during generation, but the current evaluation does not establish novelty over that or other hybrid decoding methods. We make no priority or novelty claim here.

Our focus is narrower: **what supervision and decision target are required for an editor to make useful changes to generated code?** Token-level reconstruction or agreement with a reference is not the same objective as improving execution correctness after an intervention. This distinction determines both the interpretation of our results and the design of the proposed follow-up.

## 3. Systems and Evaluation Protocols

### 3.1 Unified COROSred and the internal AR comparison

The internal COROSred model combines causal next-token training with masked infill training and a learned reliability head. The final matched-scale TPU comparison used 50M AR and 50M unified COROSred checkpoints trained in the same run family. The archive report records the run configuration, data provenance, worker-rank evidence, and local CPU evaluation procedure [4].

The reported functional suites were HumanEval (164 tasks), a 512-task private-unseen no-hint track, and a separate 512-task private-unseen hint track. These tracks are reported separately. The small pass counts do not support claims of statistical significance or broad superiority across seeds. Contextual prediction probes used a separate set of examples and are not execution pass rates.

### 3.2 Frozen pretrained model pairs

Additional experiments paired pretrained AR models with diffusion derivatives. The Qwen3-0.6B gate replay used 30 MBPP development examples and exact recorded mask patterns. It tested single-token and three-candidate edit policies. Because the same development examples informed policy inspection, these numbers are development evidence, not an untouched final evaluation.

The Qwen2.5-Coder experiments used a corrected diffusion tokenizer and decoder after an earlier evaluation was found to contain an incorrect mask-token ID and block/AST handling errors. Only the corrected artifacts are discussed here. Frozen repair policies were evaluated on 30 MBPP tasks. A separate interleaved decoder evaluation used 30 previously untouched MBPP tasks (MBPP/72–105); inference outputs were frozen before benchmark tests were run [7]. Its results are not combined with the development replay.

The systems used frozen base-model weights. Benchmark tests were used offline to score final programs or to generate offline intervention labels; the decoder did not access test outcomes during inference. These evaluations concern the particular checkpoints, prompts, decoding procedures, and task subsets recorded in the artifacts. They are not estimates of general model performance.

### 3.3 Reliability-head and edit-utility analysis

The LRH experiments examined whether a small head trained on reference-token predictability could rank unreliable positions and support repair. The repository contains a 10M-parameter LRH evaluation and a separate repair-utility audit on held-out token positions and paired interventions [8, 9]. Token-level prediction metrics and program-level intervention outcomes measure different targets. We retain that distinction throughout.

### 3.4 Paired proposal audits

We sampled 60 MBPP tasks with seed 20261210 from the suite after its first 100 rows, excluding IDs found in prior research JSON and JSONL artifacts. The split records prior use in those artifacts. We generated one greedy, at-most-128-token draft per task with frozen Qwen3-0.6B and used its frozen diffusion MDLM counterpart for all proposals. Both audits used the same drafts and MBPP tests [10, 11].

The **bounded search** selected up to eight individual tokens and four adjacent two-token spans per draft in AR entropy order. The **wider search** selected up to 12 spans per length for 1, 2, 3, 4, and 6 tokens, ranking by maximum token entropy within each span. It recomputed entropy by teacher-forcing the retokenized saved draft. Each query produced a greedy fill and a second fill that used the runner-up token at the position with the smallest top-two logit gap. This change let one draft excluded by the bounded search's token alignment guard receive queries. The comparison measures the joint effect of span width, position budget, and fill diversity.

Both audits restricted masks to retained executable tokens under the eligibility filter. The production evaluation pipeline cleaned each edited completion, assembled source, deduplicated exact source within a task, and ran the same three-second sandboxed tests on each distinct changed program. Tests supplied offline outcomes only. A task counts toward repair coverage if any candidate changes a fail to a pass. Regression exposure is the corresponding fraction of passing drafts with any pass-to-fail candidate. Denominators include drafts with zero queries. Percentile intervals resample tasks within the passing and failing groups using 10,000 draws.

## 4. Results

### 4.1 Matched 50M comparison

*Table 1. Execution results for the matched 50M checkpoints.*

| Evaluation | AR 50M | COROSred 50M |
|---|---:|---:|
| HumanEval pass count | 4/164 | 3/164 |
| Private-unseen, no hint | 10/512 (1.95%) | 6/512 (1.17%) |
| Private-unseen, hint | 16/512 (3.12%) | 9/512 (1.76%) |

On the causal contextual probe, AR 50M scored 40.51% top-1 and 59.14% top-5; COROSred scored 39.35% top-1 and 59.38% top-5. The reported confidence intervals for causal top-1 overlapped. COROSred also achieved 47.6% top-1 on a separate 1,000-position bidirectional infill probe. That infill probe has no directly comparable AR infill score, since infill is not applicable to the causal-only baseline.

The completion diagnostics showed greater n-gram and line repetition for COROSred on both private-unseen tracks. Under this seed and recipe, the 50M run therefore demonstrated an infilling capability but did not demonstrate a practical functional benefit over the matched AR model. Small pass counts and a single run preclude broader statistical conclusions [4].

### 4.2 A conservative edit policy produced one development repair

In the Qwen3-0.6B MBPP development replay, the single-token policy moved from 4/30 passing programs to 5/30. It accepted one edit, which fixed MBPP/58, and had no observed regressions. A policy with a budget of up to three candidates reached the same 5/30 pass count; it changed six programs, including the same fix and five neutral changes. These results suggest that a restrictive gate can avoid some harmful edits in this sample, while the added edit budget did not produce an additional fix.

This is one development-set improvement on 30 tasks. It is not a held-out confirmation, and the observed zero regressions do not establish a zero regression rate. The experiment supports further measurement of edit-level outcomes; it does not show a reliable improvement across tasks.

### 4.3 Corrected frozen Qwen2.5-Coder policies did not repair programs

After correcting the mask ID and decoder handling, the standalone diffusion model passed 6/30 MBPP tasks, compared with 15/30 for its AR counterpart. The corrected rank-1 repair policy accepted no edits. The budget-k3 policy accepted eight edits but produced no fixes and no regressions in the 30-task evaluation. Thus, the tested policy did not improve functional pass count. The diffusion model's lower standalone score also limits the interpretation of this pair as an editor of the stronger AR model.

### 4.4 Interleaved disagreement-driven refinement caused regressions

On the separate 30-task MBPP holdout, the AR baseline passed 16/30 tasks and the interleaved COROSred decoder passed 5/30. Paired analysis found zero fail-to-pass repairs and 11 pass-to-fail regressions. Mean latency increased from 1,972.7 ms to 5,061.0 ms per task (2.57×); median latency increased 2.09×. The decoder used one evolving sequence and no benchmark tests during inference, but its model-disagreement signal still overwrote correct code too often [7].

This result rejects the tested interleaved policy for this setup. It does not isolate every possible routing or acceptance design, nor does it prove that all diffusion-based code editing will fail.

### 4.5 Reference-agreement prediction did not establish intervention utility

The LRH audit found that reference-agreement scores were not a useful proxy for whether a proposed MDLM edit improved the completed program. AR confidence features often performed at least as well on the token-level comparison, and combining LRH and AR features added only a small AUROC gain in that analysis. More fundamentally, token correctness labels do not specify the causal effect of committing a particular edit: a correct token can be changed harmfully, while a wrong token can be repaired by a replacement that is not the reference tokenization.

The offline traces include both beneficial and harmful interventions. For example, one edit changed a failing MBPP program to passing, while other proposed replacements damaged already passing code. The available traces demonstrate that edit outcomes can differ from token-level disagreement; they do not provide enough independent positive outcomes to claim a trained outcome model is effective [8, 9].

### 4.6 Wider search added no repaired tasks

*Table 2. Proposal outcomes on the same 60 drafts. The unchanged AR baseline passed 11 tasks.*

| Measure | Bounded | Wider |
|---|---:|---:|
| Editor queries | 318 | 1,325 |
| Drafts with zero queries | 30 | 29 |
| Distinct changed sources | 68 | 870 |
| Fail-to-pass edits | 1 | 2 |
| Pass-to-fail edits | 20 | 192 |
| Neutral edits | 47 | 676 |
| Failing drafts with any passing candidate | 1/49 | 1/49 |
| Passing drafts with any regressing candidate | 4/11 | 11/11 |
| Observed repairs to function logic | 0 | 0 |

The added search found 802 distinct changed sources absent from the bounded search. Spans of three or more tokens yielded 546 changed sources, including both passing variants and 125 regressions. The second-choice fill reached the same single passing task as greedy filling. The two span groups and the two fill groups share some resulting sources. Repair coverage was 2.0% in both audits (95% task-bootstrap interval, 0.0–6.1%). Bounded regression exposure was 36.4% (9.1–63.6%). All 11 passing drafts had a regression candidate in the wider search. Resampling those 11 observations produces a degenerate interval, so we report the count directly.

**The sole fail-to-pass task.** On MBPP/600 the target function already implemented parity. The unchanged draft also contained an interactive demo, including `n = int(input("Enter a number: "))`, which failed during sandbox execution. The bounded search made the following change in the demo.

```diff
- n = int(input("Enter a number: "))
+ is = int(input("Enter a number: "))
```

The invalid assignment caused the evaluator's compile-and-trim stage to remove the demo before executing the tests. The wider search reached two passing sources that differ only by a final newline. The target function's abstract syntax tree is identical in the original and both passing sources.

A hypothetical oracle could select the sole passing task and abstain elsewhere, taking the sample from 11/60 to 12/60. Its extra pass would come from cleanup. The 192 regressing candidates measure exposure under the wider search. An acceptance policy could abstain from any of them.

On an Apple M5 Pro using PyTorch 2.13.0, BF16 and MPS on AC power, editor queries took 12.35 seconds in the bounded search and 48.57 seconds in the wider search. These timings cover editor calls and exclude sandbox scoring. All 60 reference solutions passed. A replay reproduced the 128 bounded baseline and candidate outcomes and the 870 wider candidate outcomes [10, 11].

## 5. Why Token Confidence Is Not Enough

Let *x* be the task, *y* the drafted program, *i* a token position, and *v* a proposed replacement. A token-level router can estimate uncertainty at *i* or the probability of reference-token agreement. The effect of applying the proposed edit depends on the execution outcome.

For binary test utility *U*, define the effect of replacing span *S* with *v* as

> ΔU(x, y, S, v) = U(x, y[S ← v]) − U(x, y).

An uncertainty score at position *i* may help decide where to inspect, but it does not determine the sign of ΔU. A diffusion disagreement can identify a position where two models differ without indicating which token is correct. Reference agreement can identify a mismatch without revealing whether a replacement fixes the program. This explains why a system can have strong token-level discrimination while offering no demonstrated improvement in execution outcomes.

In code, the target is also context-dependent. Replacing an operator, identifier, delimiter, or indentation token can have very different consequences. Edits can interact: two individually plausible substitutions may jointly break syntax or semantics. A useful acceptance system should therefore observe both the proposed edit and relevant context, and its evaluation should score the completed program.

## 6. Implications for Outcome-Supervised Routing

A learned policy could split the decision into span routing and candidate acceptance. The routing head would predict whether inspecting a span is likely to produce a useful proposal. The acceptance head would estimate the utility of applying a specific edit. If regressions carry greater cost, one candidate score is **P(fix) − λ P(regression)** with λ > 1. Offline paired outcomes would supervise both heads. Inference would use model and code features, with the test suite reserved for labeling and scoring.

The audit evaluated the proposal prerequisite for this design. It supplied zero demonstrated repairs to function logic under either budget, so we did not fit the heads. Three hypotheses remain open: whether outcome labels improve net pass@1 over reference agreement, whether two-stage routing reduces query latency while preserving useful proposals, and whether asymmetric acceptance limits regressions while retaining repairs. Testing those hypotheses requires sufficient beneficial proposals and task-disjoint training, calibration, and evaluation sets.

## 7. Limitations

The wider search was a follow-up on the same 60 public MBPP tasks. It measures the frozen Qwen3 pair, the retained-token eligibility filter, fixed-length spans up to six tokens, and the specified two-fill rule. Twenty-nine drafts received no wider query. The observed oracle bound applies to the searched candidate set and the supplied tests. A different editor, broader structural rewrites, or a filter that reaches more drafts could change coverage. The cleanup case illustrates that evaluator behavior can change a test outcome independently of the target function.

The internal 50M comparison uses a single seed with low absolute pass counts. The earlier Qwen3 gate result is a development replay. The Qwen2.5-Coder and Qwen3 experiments differ in model, task subset, and protocol. Latencies are specific to the recorded hardware and implementation. We use the corrected mask and decoder artifacts for the frozen Qwen2.5-Coder comparisons.

## 8. Conclusion

COROSred demonstrated bidirectional infilling. Across the evaluated policies, confidence, disagreement, and reference agreement were insufficient to establish a reliable execution benefit. The paired audit tested an upstream condition for learning a better gate. Expanding the search to 870 changed programs kept coverage at one of 49 failing drafts, and the sole pass depended on removal of an interactive demo. All 11 passing drafts were exposed to at least one harmful proposal. Within this search, a better acceptance policy could reject harmful edits, while the observed proposals supplied no demonstrated function-logic repair to accept.

## References

[1] Subham Sekhar Sahoo, Marianne Arriola, Yair Schiff, Aaron Gokaslan, Edgar Marroquin, Justin T. Chiu, Alexander Rush, and Volodymyr Kuleshov. “Simple and Effective Masked Diffusion Language Models.” *NeurIPS 2024*. [arXiv:2406.07524](https://arxiv.org/abs/2406.07524).

[2] Shansan Gong, Ruixiang Zhang, Huangjie Zheng, Jiatao Gu, Navdeep Jaitly, Lingpeng Kong, and Yizhe Zhang. “DiffuCoder: Understanding and Improving Masked Diffusion Models for Code Generation.” 2025. [arXiv:2506.20639](https://arxiv.org/abs/2506.20639).

[3] Lin Zheng, Jianbo Yuan, Zhi Zhang, Hongxia Yang, and Lingpeng Kong. “Self-Infilling Code Generation.” *ICML 2024*. [arXiv:2311.17972](https://arxiv.org/abs/2311.17972).

## Repository Evidence

[4] [Internal matched-scale comparison and archive decision](AR_MAINLINE_COROSRED_ARCHIVE_2026-10-23.md)<br />
[5] [Qwen3-0.6B development gate replay](corosred_dev_retained_edits_30tasks_2026-10-18/complete_gate_replay.json)<br />
[6] [Corrected Qwen2.5-Coder frozen-pair results](qwen25_coder_corosred_eval_corrected_2026-10-18/summary.json)<br />
[7] [Interleaved decoder holdout report](qwen25_coder_interleaved_corosred_2026-10-19/summary_report.md)<br />
[8] [LRH repair-utility audit](qwen25_coder_lrh_10m_audit_2026-10-19/lrh_repair_utility_comparison.json)<br />
[9] [LRH generation/token evaluation](qwen25_coder_lrh_10m_eval_2026-10-19/lrh_10m_evaluation_report.json)<br />
[10] Paired proposal audit. [Protocol](corosred_paired_oracle_2026-12-10/PROTOCOL.md), [findings](corosred_paired_oracle_2026-12-10/FINDINGS.md), and [raw results](corosred_paired_oracle_2026-12-10/results.jsonl).<br />
[11] Wider proposal audit. [Protocol](corosred_wider_oracle_2026-12-10/PROTOCOL.md), [findings](corosred_wider_oracle_2026-12-10/FINDINGS.md), and [raw results](corosred_wider_oracle_2026-12-10/results.jsonl).

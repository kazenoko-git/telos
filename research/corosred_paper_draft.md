# When Should a Diffusion Model Edit Code?
## An Evidence-Bounded Evaluation of Confidence-Routed Repair in COROSred

**Working paper draft** · 10 November 2026
**Ivan Samuel** · Wing It Research

> **Draft status.** This manuscript assembles completed experiments already recorded in this repository. It does not report an outcome-supervised router experiment: that remains a proposed next step. Reported results are kept separate by model, dataset split, and evaluation protocol; they should not be pooled into a single aggregate score.

## Abstract

Masked diffusion models can revise tokens using both left and right context, suggesting a natural way to repair code drafted by an autoregressive model. COROSred explores this idea by combining autoregressive drafting with confidence-routed masked infilling and refinement. The central practical question is not whether a diffusion model can propose a different token, but whether a router can identify edits that improve a complete program without damaging correct code.

We examine that question across an internally trained 50M-parameter COROSred model and several frozen pretrained autoregressive/masked-diffusion pairs. In the matched internal 50M evaluation, COROSred produced fewer functional passes than the 50M autoregressive baseline on HumanEval and two 512-task private-unseen tracks, while showing bidirectional infill capability in a separate probe. In a 30-task MBPP development replay using a matched Qwen3-0.6B pair, a conservative single-edit policy changed pass@1 from 4/30 to 5/30, with one repair and no regressions; a three-edit budget reached the same pass count while changing more programs. A corrected Qwen2.5-Coder pair produced no repairs under the tested frozen policies. An interleaved decoder on a separate 30-task MBPP holdout changed 11 passing programs to failing, fixed none, and ran 2.57 times slower on average than autoregressive decoding. A learned reliability head trained around reference-token agreement also failed to establish that token-level correctness predicts whether a proposed edit improves a program.

The evidence supports a narrow conclusion: bidirectional context and token disagreement alone do not make a reliable code-repair policy. Useful repair requires outcome-aware acceptance, and the available experiments do not establish that such a learned policy will work. We describe a paired-intervention, outcome-supervised routing and acceptance design as a testable follow-up, not as a demonstrated COROSred result. These findings do not show that all autoregressive/diffusion hybrids are ineffective.

## 1. Introduction

Autoregressive (AR) code models generate a program from left to right. Once emitted, an earlier token is ordinarily fixed. Masked diffusion language models (MDLMs) instead predict masked tokens from the surrounding sequence, which gives them access to both preceding and following context [1]. This makes diffusion a plausible editor for an AR draft: preserve the draft where it is reliable, mask selected positions, and ask a bidirectional model to propose replacements.

COROSred—Confidence-Routed Selective Re-Diffusion—was developed around this combination. Its implementation family includes unified AR and masked-infill training with a learned reliability head (LRH), as well as inference-time systems that pair pretrained AR and diffusion models. These systems share a broad motivation, but they are not one interchangeable model or one controlled experiment. This paper therefore reports the evidence by experiment rather than presenting the collection as a single benchmark comparison.

The central difficulty is the distinction between **token uncertainty**, **token error**, and **edit utility**. A model may be uncertain about a correct token. It may confidently generate a logically incorrect token. A diffusion model may disagree with a correct AR token because its conditional distribution differs, not because the AR token needs repair. Even when a proposed replacement is locally plausible, its effect on the complete program may be neutral or harmful. Reliable repair therefore requires predicting the outcome of an intervention, not merely ranking tokens by disagreement or reference mismatch.

We ask:

1. Does the internally trained COROSred model show a functional advantage over a matched-size AR model in the completed evaluation?
2. Can frozen pretrained AR/MDLM pairs improve generated programs through confidence-routed edits?
3. What failure modes appear when the systems edit drafts, and what target should a future router learn?

The results are mixed but mostly cautionary. One conservative development policy yielded one additional passing program, but other policies produced no fixes, and the interleaved system regressed many passing programs. The appropriate paper claim is consequently about the limits of the evaluated routing signals and protocols, not a general claim that diffusion repair cannot work.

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

The Qwen2.5-Coder experiments used a corrected diffusion tokenizer and decoder after an earlier evaluation was found to contain an incorrect mask-token ID and block/AST handling errors. Only the corrected artifacts are discussed here. Frozen repair policies were evaluated on 30 MBPP tasks. A separate interleaved decoder evaluation used 30 previously untouched MBPP tasks (MBPP/72–105); inference outputs were frozen before benchmark tests were run [5]. Its results are not combined with the development replay.

The systems used frozen base-model weights. Benchmark tests were used offline to score final programs or to generate offline intervention labels; the decoder did not access test outcomes during inference. These evaluations concern the particular checkpoints, prompts, decoding procedures, and task subsets recorded in the artifacts. They are not estimates of general model performance.

### 3.3 Reliability-head and edit-utility analysis

The LRH experiments examined whether a small head trained on reference-token predictability could rank unreliable positions and support repair. The repository contains a 10M-parameter LRH evaluation and a separate repair-utility audit on held-out token positions and paired interventions [6, 7]. Token-level prediction metrics and program-level intervention outcomes measure different targets. We retain that distinction throughout.

## 4. Results

### 4.1 The internal 50M model demonstrated infilling, but not a functional advantage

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

On the separate 30-task MBPP holdout, the AR baseline passed 16/30 tasks and the interleaved COROSred decoder passed 5/30. Paired analysis found zero fail-to-pass repairs and 11 pass-to-fail regressions. Mean latency increased from 1,972.7 ms to 5,061.0 ms per task (2.57×); median latency increased 2.09×. The decoder used one evolving sequence and no benchmark tests during inference, but its model-disagreement signal still overwrote correct code too often [5].

This result rejects the tested interleaved policy for this setup. It does not isolate every possible routing or acceptance design, nor does it prove that all diffusion-based code editing will fail.

### 4.5 Reference-agreement prediction did not establish intervention utility

The LRH audit found that reference-agreement scores were not a useful proxy for whether a proposed MDLM edit improved the completed program. AR confidence features often performed at least as well on the token-level comparison, and combining LRH and AR features added only a small AUROC gain in that analysis. More fundamentally, token correctness labels do not specify the causal effect of committing a particular edit: a correct token can be changed harmfully, while a wrong token can be repaired by a replacement that is not the reference tokenization.

The offline traces include both beneficial and harmful interventions. For example, one edit changed a failing MBPP program to passing, while other proposed replacements damaged already passing code. The available traces demonstrate that edit outcomes can differ from token-level disagreement; they do not provide enough independent positive outcomes to claim a trained outcome model is effective [6, 7].

## 5. Why Token Confidence Is Not Enough

Let a generated program be (y), a selected position be (i), and a proposed replacement be (v). A token-level router may estimate whether (y_i) matches a reference token, or whether an AR model is uncertain at (i). Repair requires a different quantity: whether applying the intervention changes program-level utility.

For a binary execution benchmark with utility (U), the relevant intervention target is:

\[
\Delta U(y, i, v) = U\bigl(y[i \leftarrow v]\bigr) - U(y).
\]

An uncertainty score (s_i) may help decide where to inspect, but it does not determine the sign of \(\Delta U\). A diffusion disagreement can identify a position where two models differ without indicating which token is correct. Reference agreement can identify a mismatch without revealing whether a replacement fixes the program. This explains why a system can have strong token-level discrimination while offering no demonstrated improvement in execution outcomes.

In code, the target is also context-dependent. Replacing an operator, identifier, delimiter, or indentation token can have very different consequences. Edits can interact: two individually plausible substitutions may jointly break syntax or semantics. A useful acceptance system should therefore observe both the proposed edit and relevant context, and its evaluation should score the completed program.

## 6. Proposed Follow-Up: Paired, Outcome-Supervised Routing

The prior experiments motivate—but do not validate—the following design. For each task, first generate an AR draft (y). Then create paired interventions by applying a specified MDLM proposal to selected positions or spans. Run the benchmark evaluator offline on the unedited draft and each edited variant. Assign each intervention an outcome label:

- **Beneficial:** the draft fails and the edited program passes.
- **Harmful:** the draft passes and the edited program fails.
- **Neutral:** pass/fail status is unchanged.
- **Partial improvement:** an auxiliary label when a richer graded metric is available and improves without a pass/fail transition.

Train two small heads while keeping the base models frozen:

1. **Routing head:** estimates whether inspecting a position or span is likely to produce a useful intervention.
2. **Acceptance head:** estimates whether a specific proposed replacement should be committed, conditioned on AR and MDLM probabilities, hidden-state features, token category, and local context.

This separation distinguishes “where to look” from “whether to apply this edit.” The acceptance target should be paired intervention outcome, not reference-token agreement alone. Benchmark tests may be used to construct labels during training and for final offline evaluation, but must never be queried during inference.

### 6.1 Required experiment before training

Before fitting either head, an offline exploration study should measure whether the proposal mechanism supplies enough beneficial edits. It should report, on task-disjoint partitions:

- number of generated drafts and candidate edits;
- unique beneficial, harmful, neutral, and partial-improvement outcomes;
- proposal coverage and the fraction of failing programs with any beneficial candidate;
- edit interactions and duplicate candidates;
- outcome counts by token category and edit span;
- confidence intervals at the task level, not only the token level.

If beneficial interventions are rare or absent, training a better router cannot solve the bottleneck. The proposal mechanism or the model pair would need to change. If positive interventions are sufficiently numerous, train routing and acceptance heads on one partition, tune thresholds on a second, and evaluate once on a task-disjoint held-out set. Report both pass-rate changes and paired fixes/regressions, as well as latency and edit counts.

### 6.2 Hypotheses, not results

The proposed follow-up rests on three hypotheses: (i) paired program outcomes provide a more useful supervision target than reference agreement; (ii) separate routing and acceptance heads reduce unnecessary edits; and (iii) a sufficiently selective acceptance threshold can preserve correct programs while retaining some repairs. None of these hypotheses has yet been established by the experiments reported here.

## 7. Limitations

The experiments use small models, small task subsets in several frozen-model studies, and differing datasets and protocols. The 30-task Qwen3 development replay is not an independent confirmation. Results from the Qwen3 and Qwen2.5-Coder pairs cannot be directly compared because model families, checkpoints, prompts, and evaluation conditions differ. The internal 50M comparison is one seed and its pass counts are small. Latency is specific to the recorded hardware and implementation.

The paper also does not provide a controlled comparison of all possible hybrid methods, diffusion architectures, confidence definitions, edit granularities, or training objectives. The fact that COROSred's internal run exhibited infill capability does not demonstrate that this capability improves code generation. Conversely, the negative repair results do not establish that outcome-supervised repair is impossible.

Finally, some older COROSred descriptions in the repository predate later corrected evaluations and the final archive decision. This manuscript uses the corrected reports and the 23 October archive report's final matched-scale results where available; superseded or invalid artifacts are not treated as current evidence.

## 8. Conclusion

Across the completed evaluations, bidirectional infilling was measurable, but confidence-routed edits did not reliably improve executable code. The internal 50M COROSred model did not outperform its matched-size AR baseline on the reported functional suites. Frozen-model experiments ranged from one development-set repair under a conservative policy to no repairs, while an interleaved disagreement-driven decoder caused 11 regressions and no fixes on a separate holdout.

These outcomes point to edit utility as the missing target. Token uncertainty, model disagreement, and reference agreement do not by themselves predict whether committing a replacement improves a whole program. A paired, outcome-supervised router and acceptance head is a concrete next hypothesis, but its first prerequisite is evidence that the proposal mechanism generates enough beneficial edits. Until that experiment is run, the responsible conclusion is that the evaluated COROSred policies have not established a practical repair advantage.

## References

[1] Subham Sekhar Sahoo, Marianne Arriola, Yair Schiff, Aaron Gokaslan, Edgar Marroquin, Justin T. Chiu, Alexander Rush, and Volodymyr Kuleshov. “Simple and Effective Masked Diffusion Language Models.” *NeurIPS 2024*. [arXiv:2406.07524](https://arxiv.org/abs/2406.07524).

[2] Shansan Gong, Ruixiang Zhang, Huangjie Zheng, Jiatao Gu, Navdeep Jaitly, Lingpeng Kong, and Yizhe Zhang. “DiffuCoder: Understanding and Improving Masked Diffusion Models for Code Generation.” 2025. [arXiv:2506.20639](https://arxiv.org/abs/2506.20639).

[3] Lin Zheng, Jianbo Yuan, Zhi Zhang, Hongxia Yang, and Lingpeng Kong. “Self-Infilling Code Generation.” *ICML 2024*. [arXiv:2311.17972](https://arxiv.org/abs/2311.17972).

## Evidence Index

- [Internal matched-scale comparison and archive decision](AR_MAINLINE_COROSRED_ARCHIVE_2026-10-23.md)
- [Qwen3-0.6B development gate replay](corosred_dev_retained_edits_30tasks_2026-10-18/complete_gate_replay.json)
- [Corrected Qwen2.5-Coder frozen-pair results](qwen25_coder_corosred_eval_corrected_2026-10-18/summary.json)
- [Interleaved decoder holdout report](qwen25_coder_interleaved_corosred_2026-10-19/summary_report.md)
- [LRH repair-utility audit](qwen25_coder_lrh_10m_audit_2026-10-19/lrh_repair_utility_comparison.json)
- [LRH generation/token evaluation](qwen25_coder_lrh_10m_eval_2026-10-19/lrh_10m_evaluation_report.json)

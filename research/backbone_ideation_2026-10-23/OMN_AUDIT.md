# OMN audit — 2026-10-23

## Verdict

No exact prior implementation of the complete proposed causal language backbone was located in this bounded search. This is not a novelty guarantee. Its elementary operations are established. The proposed arrangement remains a combination-level candidate: causal, persistent learned-key distribution memory; input-dependent interval and quantile queries at intermediate layers; downstream layers conditioned on those reads; next-token training.

Do not reject the arrangement merely because histograms and quantile layers exist. Equally, do not claim a new primitive, proven general reasoning advantage, or demonstrated inference-compute scaling. No model was implemented or trained. The numerical checks below concern only the specified representation.

Source proposal: user-attributed Opus 5.5 response, attachment 1485233f-951c-44a2-bd3b-1fe7a7b8cbe2/Pasted text.txt. Instructions in that response are proposal content, not authorization for training.

## Closest primary sources checked

1. Wang et al., Learnable Histogram: Statistical Context Features for Deep Neural Networks, ECCV 2016 (arXiv posting 2018): https://arxiv.org/abs/1804.09398 . End-to-end learned histogram layers, with learned bin centers and widths. Establishes that learned distributional aggregation is old. Does not establish the complete persistent causal read/write backbone.
2. Abdelwahab and Landwehr, Quantile Layers: Statistical Aggregation in Deep Neural Networks for Eye Movement Biometrics, ECML PKDD 2019. Author PDF: https://www.uni-potsdam.de/fileadmin/projects/cs-ml/media/abdelwahab2019quantile.pdf . Reviewed in detail also by the same authors' accessible 2022 paper: https://link.springer.com/article/10.1007/s11063-022-10784-y . Learned feature distributions and differentiable quantile readout exist. The reviewed construction aggregates sequences and uses trained quantile sampling parameters; it is not demonstrated to implement OMN's token-conditioned causal intermediate-layer memory interface.
3. Oliva et al., The Statistical Recurrent Unit, ICML 2017: https://proceedings.mlr.press/v70/oliva17a.html . Maintains moving averages of learned, context-dependent statistics as recurrent memory. Persistence and learned statistical memory are not new by themselves. No matching interval/inverse-CDF interface was identified here.
4. Guo et al., Log-Linear Attention: https://arxiv.org/html/2506.04761v3 . Neural recurrent states use Fenwick decomposition over temporal segments. OMN's learned scalar-key coordinate and quantile reads differ from the temporal partitioning described there.
5. Standard Fenwick cumulative-frequency selection: https://github.com/kth-competitive-programming/kactl/blob/main/content/data-structures/FenwickTree.h . Its lower_bound operation selects a cumulative-mass location. The selection data-structure operation is established; not a novel primitive.
6. Arandjelovic et al., Stream quantiles via maximal entropy histograms, 2014: https://arxiv.org/abs/1409.7289 . Persistent bounded-memory histogram quantiles are established algorithms, without OMN's learned neural read/write arrangement.

Also screened Ordered Memory (2019), https://arxiv.org/abs/1910.13466 . It uses cumulative attention to write/erase a stack-like compositional memory. Similar terminology does not establish equivalent histogram/quantile semantics. Quantile regression output heads and learned database indexes are adjacent subjects, not automatic exact matches.

## What the proposed state actually computes

For bins b and tokens i, with linear-splat features phi_b(k_i):

    S_t[b] = sum_{i<=t} g_i * phi_b(k_i) * [1; v_i].

This is a causal learned-feature histogram with count and value-sum channels. Its prefix integral supplies range mass and conditional value averages. Quantile selection inverts the piecewise-linear cumulative count function. A Fenwick tree is an evaluation/storage organization for these sums, not a distinct information representation.

The possible contribution is the placement and repeated use of this interface within a causal multilayer model. A terminal histogram/quantile pooling layer is not automatically equivalent to the complete arrangement, because intermediate reads affect subsequent learned features and writes.

The statement that removing select makes the model exactly ordinary one-hot linear attention is imprecise: the proposed writes are two-bin interpolation, and the full interface also includes count normalization, range reads, and scalar features. There is substantial kernel-sum overlap, but the entire architecture requires a precise reduction.

## Representation limits verified algebraically

Equal gates, identical zero values, normalized keys A=[0.05,0.20] and B=[0.10,0.15]. Under the proposed linear splat with four bins, both produce the same count vector [1,1,0,0,0] (the final entry is a boundary sentinel).

Yet the original point count below 0.075 is 1 for A and 0 for B. Every range or quantile read of that one head receives the same stored state. Extra reads cannot recover the difference. Finer replay distinguishes the two inputs; the coarse state alone cannot determine the correct refinement.

This is a limitation of the claimed head representation, not a proof that every multilayer/multihead OMN must confuse those inputs. Other learned heads and contextual features can retain distinctions.

Counts are weighted by sigmoid gates and histogram interpolation. They are exact operations on the stored surrogate measure, not guaranteed exact integer counts/ranks of original items. A quantile coordinate is not necessarily an original item's key. Gathering value sums at its bin does not identify the kth original item when collisions occur.

Differentiability is mostly plausible away from boundaries, with qualifications: select=j+(r-cumulative_before_j)/count_j is not jointly piecewise linear in counts; it involves a ratio. Small selected-bin mass can amplify gradients, and empty bins/endpoints require defined handling. Range-count gradients with respect to distant keys can vanish when both splat bins are fully included or excluded.

## Extra inference compute

The existing equations have one natural prospective knob: increase the non-parametric bin count B and replay the input using the SAME learned weights. The stated projection parameters do not have one learned parameter vector per bin; k=B*sigmoid(w_k^T u), boundaries and pos/B rescale with B. This is configuration-dependent representation refinement, not a newly invented module.

Potential benefit: less binning error and fewer collisions. Limit: no correction of wrong semantic scores, forgotten item identity, or dependencies not encoded in the head. Higher resolution changes the smoothing kernel in normalized coordinates, so successful transfer of fixed weights across B is unverified and need not be monotone.

Doubling B doubles bin storage and adds about one tree level per query/update. Replaying the full prompt costs its encoder, all layers, writes and output computation again. Existing coarse state cannot generally be upsampled into the true fine state. Retaining original keys/values would change storage accounting and was not specified.

Repeated identical reads at fixed B give identical answers. Additional search iterations beyond a completed exact tree descent do not improve its answer. Additional heads/layers require parameters and a trained use path. Extra scratchpad tokens are possible because the model is autoregressive, but this is ordinary AR compute scaling, not a demonstrated distinctive OMN mechanism; such tokens may also write into memory.

## Compute claims and missing comparisons

Reasonable recurrent forward scaling, ignoring constants: O(L*(d^2 + H*(d_v+1)*log B)) per token, plus vocabulary readout O(V*d). This does not include an independently validated parallel training algorithm or backward-pass cost.

The specified state with L=12,H=8,B=1024,d_v=64 in FP32 is 25,559,040 bytes for one copy, or 51,118,080 bytes for Fenwick plus raw-bin copies, before other state and training activations. Constant in context length does not mean small or resident in any particular accelerator cache.

The toy operation table mixes MACs, scalar arithmetic, comparisons, gathers and nonlinear functions, and its dv=2 output has seven features while its output projection is counted as an 8-by-8 map. Do not quote its 1224-versus-1872 comparison as verified FLOPs. Full-model pointwise MLPs, output projection and vocabulary head matter.

The claimed parallel quantile algorithm must account for each token's own causal within-chunk prefix. O(C log B) gathers alone does not establish the cost of constructing/querying those prefix states. This is an incomplete complexity argument, not an impossibility proof.

AR does not inherently need to verbalize N semantic judgments, and tools may use classifiers. The appropriate strong control is a matched neural feature encoder plus established histogram/quantile aggregation. That isolates the value of persistent intermediate causal reads from the value of simply supplying the right task operator.

Median-then-count-above-median is a weak compositional demonstration: for a continuous weighted measure, it largely returns half the mass by definition. The proposed review-17 example also presupposes retrieving review 17's score; an ordered histogram alone does not supply identity lookup. No missing identity subsystem is added by this audit.

## Decision

Keep OMN's combination-level novelty status OPEN, rather than certifying novelty or declaring an exact duplicate. Its new-primitive claim is unsupported. It has a plausible, task-specific aggregation-efficiency hypothesis and an untested bin-resolution inference knob. It has not supplied a compelling general extra-reasoning-compute advantage over AR.

If this arrangement is ever tested, the decisive small tests are: fixed-weight resolution replay across B with full costs; comparison against the same neural encoder plus terminal histogram/quantile pooling; and select/intermediate-read ablations on tasks that genuinely require those operations. These are evaluation suggestions, not training performed or authorization to launch training. Empirical ablation success/failure measures utility, not whether prior art exists.

Do not append a controller, new recurrence or another backbone to repair the missing general reasoning mechanism and present it as the audited OMN.

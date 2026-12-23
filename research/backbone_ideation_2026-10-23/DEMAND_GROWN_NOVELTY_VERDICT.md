# Novelty verdict: retire the demand-grown relational backbone

> SUPERSEDED IN PART (2026-10-23): The blanket full-architecture retirement is withdrawn after combination-level review. The cell reduction and cost qualifications below remain valid. The complete arrangement is reopened as novelty unestablished, not certified novel. See COMBINATION_LEVEL_REVIEW.md. No architectural patch was applied.

Verdict: as specified, this is a sparse recursive neural tensor network with demand-driven conditional evaluation, memoization and an autoregressive recurrent readout. It does not establish the architectural difference sought by the user. No repair or successor feature is proposed in this audit.

This verdict distinguishes structural reduction from a claim that one prior publication contains every implementation detail. No exact end-to-end duplicate was established. The evidence is sufficient to reject the claimed new computational mechanism; it does not prove that the particular combination could never be an engineering research contribution.

## Direct reduction

The proposed feature is:

h[v,j] = tanh(bias[j] + sum_p w[j,p] * h[left,a[j,p]] * h[right,b[j,p]]).

Let l and r be complete child feature vectors. Define M_j[a,b] as the sum of weights whose selected pair is (a,b). Then:

h[v,j] = tanh(bias[j] + l^T M_j r).

For s=[l;r], choose tensor slice V_j=[[0,M_j/2],[M_j^T/2,0]]. Then s^T V_j s=l^T M_j r. This is sparse cross-child bilinear composition within the recursive neural tensor family. Per-level weights and a deterministic balanced tree are variants, not a demonstrated new operator.

Primary source: Socher et al. (2013), Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank, section 4.3 and Figure 5.
https://aclanthology.org/D13-1170.pdf

## Why demand-driven expansion does not change that reduction

For any fixed current token tree and parameters, all feature values H[v,j] are defined independently of the router. There are finitely many candidate features, at most O(N*Rmax). The router selects which values to evaluate. Its decisions can depend on previously exposed features and decoder state.

An eager evaluator can compute all feature values and keep the same visibility mask so the router sees precisely the information it would have seen lazily. With the same policy and randomness, outputs match. The lazy version can use fewer operations; it does not invent a different relational representation through its evaluation order.

This argument does not say that every fixed computational graph is unoriginal. The specific match matters: the proposed operator is established recursive bilinear composition, and the proposed change is conditional evaluation of its pre-existing channels. A learned arrangement can still be novel, but no nontrivial remaining contribution was established here.

## Proposed distinctions and their actual roles

| Proposed distinction | Role under inspection |
|---|---|
| Extra relational coordinates | Additional channels already present in a fixed learned feature catalog; no new basis functions or dependencies are created during inference. |
| Answer-conditioned requests | Task-conditioned channel/activation selection. Not an exact match to every earlier gate, but a member of established conditional-computation machinery. |
| Cheap initial features followed by selective computation | Base-plus-conditional execution. Channel Gating Neural Networks explicitly uses cheap initial computation to select additional activation work. |
| Different computed width by input/region | Dynamic width/channel gating; adaptive runtime width predates this proposal. |
| Original tokens retained | Source retention, not lossless representation of all deductions or a new composition operation. |
| Immutable feature dependencies | Enables ordinary memoization; the same property makes the fixed-feature reduction straightforward. |
| Reuse unchanged subtrees | Incremental evaluation of unchanged expressions. |
| GRU vocabulary readout | Standard recurrent autoregressive readout. |

Primary sources for conditional computation:
- Hua et al., Channel Gating Neural Networks, NeurIPS 2019: https://proceedings.neurips.cc/paper/2019/file/68b1fbe7f16e4ae3024973f12f3cb313-Paper.pdf
- Yu et al., Slimmable Neural Networks, ICLR 2019: https://arxiv.org/abs/1812.08928

Adaptive Neural Trees is an additional nearby tree-routing family, not an exact duplicate: it learns feature transformations/routing and conditional inference, with architecture growth during training. It should NOT be misrepresented as showing the identical token-tree model or identical inference-time expansion.
https://arxiv.org/abs/1807.06699

## Consequence for the equal-compute claim

The roughly 15.1x example counts fewer feature evaluations than eager evaluation of the same model, assuming a small useful prerequisite closure. It remains a conditional execution saving, not evidence of a new representation or an advantage over a capable AR system with comparable conditional computation and caching. Answer parity was never measured.

The equal-versus-opposite correlation example demonstrates information lost by individual marginals. It does not demonstrate a limitation of recursive tensor networks, general latent vectors, or autoregressive models. Bilinear features are already intended to represent interactions.

## Decision

Retire this architecture as the candidate for a genuinely new backbone. Preserve the specification as a rejected research artifact. Do not add generated weights, mutable topology, another router, or a new mathematical label to protect this proposal. Any future candidate must establish its own substantive architectural difference and closest-prior comparison before a full specification or performance narrative.

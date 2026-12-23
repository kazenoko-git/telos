# Backbone ideation: consolidated assessment

> CURRENT REASSESSMENT (2026-10-23): COMBINATION_LEVEL_REVIEW.md supersedes blanket full-architecture novelty retirements. Demand-grown computation, polynomial-choice states and the original Fable mechanisms are eligible for combination-level assessment. Valid mathematical objections and absence of trained results remain. Historical notes below are preserved.

> UPDATE 2026-10-23: The subsequently developed demand-grown relational backbone has been RETIRED after the novelty audit. See DEMAND_GROWN_NOVELTY_VERDICT.md. Earlier recommendations below are historical, not current endorsements.

This is a mechanism screen, not a completed novelty audit or a benchmark result. No architecture was trained. No claimed reasoning improvement was measured.

## What was actually run

Eight independent CLI consultations, not nested subagents: two Agy Gemini 3.8 Flash High, two Agy Claude Opus 4.6 Thinking, and OpenCode GLM 5.3 Flash Free, Nemotron 3 Ultra Free, Beam Free, Big Pickle. Model identity is the selected provider identifier, not independently attested backend identity.

All eight restarted prompts excluded Fable's three families. Raw initial logs were preserved under superseded/. Big Pickle was redirected after its local-relaxation ideas still overlapped. The two Opus initial calls timed out with no final response; short continuations recovered final responses. The provider exit/status alone was not treated as completion.

The four OpenCode sessions were continued with targeted corrections at the user's request. All four correction turns returned and were read; their responses are stored separately. No further Agy consultations were launched after the user requested consolidation.

User-supplied sources, kept separate from CLI outputs:
- Fable 5.1: pointer-chasing; local text rewriting; port-matched reactions.
- Argon: FOUR directions in ONE session, explicitly not independent agents: sheaf rewiring; interaction nets; adaptive tensor trains; reflection solvers.
- Gemini 3.8 Flash first external response: mutable registers; boundary-clamped trajectories; coupled hypotheses.
- Claude Opus 4.6 external response (corrected user attribution): polytope memory; interference codebook; braid register.
- Gemini 3.8 Flash Agent 2 external response: adversarial audit of operator doubling/tropical stencil; nilpotent repair.

## Distinct ideas worth retaining

These are research leads, not certified new architectures.

### 1. Increase relational capacity where computation needs it
State: a factorized joint representation. Operation: combine neighboring factors, transform the joint state, and refactor while allocating rank where needed. Extra compute buys richer dependencies, rather than only more updates.

Why potentially useful: heterogeneous problems may need high capacity at only a few relationships; uniform capacity wastes resources elsewhere.

Limits: adaptive tensor methods already exist; a novel language backbone contribution remains to be identified. Dense local gates and factorization costs can dominate. A singular-value criterion measures representation loss, not answer correctness. Input/output semantics and training must be specified.

Decision: retain as an architectural research direction. Do not call Argon's similar proposal an independent novelty validation or an additional distinct idea.

### 2. Reuse equivalent partial computation across alternatives
State: several partial reasoning states, plus a relation describing which subcomputations can safely be shared. Operation: merge an equivalent part and compute its continuation once, preserving distinctions that can affect later results.

Why potentially useful: savings can scale with genuinely duplicated work, rather than with the claim that a tiny operator matches a large model.

Limits: transposition tables, state abstraction, dynamic programming, probabilistic circuits, and common-subexpression elimination already embody forms of this idea. Approximate equivalence can merge incompatible states. A general backbone is not supplied by adding a hash table to search.

Decision: retain the precise question of what learned equivalence preserves. Reject current claims that learned hashing alone supplies a novel backbone.

### 3. Let alternatives communicate without collapsing them
State: several distinct candidate representations. Operation: exchange a specific reusable intermediate result while preserving incompatible assumptions.

Why potentially useful: branch A may discover a useful intermediate that branch B would otherwise recompute. The saving must exceed communication and matching costs.

Limits: interacting particles, population methods, coupled recurrent states, and shared search already exist. Wave interference does not automatically mean semantic agreement or contradiction detection. Coupling can spread mistakes. No current proposal specifies a demonstrably new and useful communication primitive.

Decision: retain as a computational objective; do not retain the claimed Hamiltonian/damping guarantees.

## Important corrections

### External Flash register/boundary/oscillator response
- The proposed register erase factor is KxK while the state is KxD, so the elementwise product is undefined for general K,D. The toy also silently changes the identity matrix to an all-ones matrix and still does not erase the full target row.
- Generic W2 sigma(W1 u+b) need not be the gradient of any scalar potential: its Jacobian need not be symmetric.
- AR is not inherently blind to the target, and exponential search is not a demonstrated lower bound against capable goal-conditioned AR systems.
- A fixed 8-16 relaxation steps is an assumption, not a bound independent of problem complexity.
- Skew coupling does not by itself prove the full force is Hamiltonian, the integrator is symplectic, or wrong hypotheses are damped. Dense Wc application is missing from the advertised coupling cost.

### External Opus polytope/interference/braid response
- Seidel LP is linear in the number of constraints for FIXED small dimension, with dimension-dependent cost hidden in that statement. It is not a generic O(dK) algorithm at d=512. Original paper: https://people.eecs.berkeley.edu/~jrs/meshpapers/SeidelLP.pdf
- A slack scan costs O(Kd) without cached valid values, not O(K), and one Newton step is not a computed Chebyshev center. Large slack at one interior point does not certify redundancy.
- The proposed polytope toy has an unbounded query: its negative z3 coefficient allows the objective to increase as z3 goes to minus infinity while the stated upper-bound constraints remain satisfied.
- Contradictory natural-language statements do not automatically receive opposite complex phases. The interference write rule has no such established guarantee. Dense resonance-based memory is not intrinsically a new primitive.
- Braid token bottleneck: for a fixed current state with n strands, the proposed input update chooses just 2(n-1) possible crossing actions; the label matrix only swaps existing labels. For n=64 and a vocabulary larger than 126, two distinct tokens must produce identical next states. This is an exact information-loss issue in the specified transition, separate from the Burau faithfulness question.
- Adding multiple crossings or token-dependent label writes might address that bottleneck, but those are architectural changes needing their own costs and justification. Noncommutative matrix products already appear in recurrent models. Novelty and a reasoning advantage are unestablished.

### External Flash adversarial audit is also not authoritative
- Its many-to-one orthogonality counterexample is valid for the specified exact mapping of distinct entity vectors to the same vector. This does not prove that every invertible latent system is incapable of many-to-one outputs through a decoder.
- An inverse linear map does not, by itself, establish that the model interprets reverse implication as logically valid.
- The audit assumes 8-10 polar iterations even though the proposed exact orthogonal transforms and their products remain orthogonal; this inflated fixed cost is not established. The earlier cheap count still omitted real operators. Neither count should be quoted as a measured result.
- Max-plus operations are not universally nondecreasing: negative offsets and removal of an identity self-transition can lower a value. Absence of an additive inverse is not a general impossibility proof for overwrite or negation under arbitrary encodings. The dense gate and affine costs were nevertheless genuinely omitted.
- For M=64,D=512, the stated dense gate and affine terms total 8*M*D^2 = 134,217,728 FLOPs per tick, before tropical updates and other costs. That arithmetic follows the supplied shapes; it is not a benchmark.
- For a complete set of mutually orthogonal block projectors, Pi=sum_k Pk=I. Therefore A Pi A=A^2; this does not introduce a new graded contraction beyond block-structured multiplication.
- Nilpotency does not bound learned/update dynamics. Explicit counterexample:

  A(x) = [[0,1,x],[0,0,1],[0,0,0]].

  Every A(x)^3=0, but the advertised A <- A+A^2-R update has R=0 for the example and sends x -> x+1. A tiny cutoff does not change these nonzero values. The state grows without bound while remaining nilpotent at every tick. See small_counterexamples.json.
- Thresholding tiny values does not eliminate rounding drift, logical errors, or growth of retained values. Signed addition of contradictory claims is not an exact truth-maintenance rule.

### Argon response
- Sheaf rewiring returns to an already considered family. Zero sections and deleting inconvenient constraints remain concerns; low residual is not semantic correctness.
- Tensor-train output requires a defined probability/readout construction; arbitrary signed cores are not automatically joint probabilities. A dense d^2-by-d^2 two-site gate acting across outer bonds has substantial cost omitted from the supplied count.
- Douglas-Rachford properties for suitable convex sets do not transfer automatically to unions of subspaces, learned priors, or changing active constraints.
- Interaction nets are established; continuous gates and hard wire routing require a genuinely specified new arrangement and cost model. Disjoint nodes alone does not establish every desired global confluence/termination property.

## Interpretation of the Agy Opus returns

The recovered Opus responses proposed Galois-connected lattice modules and operad-scheduled composition. These are descriptions of abstract computational organization, not complete neural backbones. They omit a concrete trained token-to-token model and a resource-supported advantage. Known abstract interpretation or typed composition is not made novel merely by calling it the backbone. Ordinary functions can be multivariate; an operad morphism does not generally gain arbitrary arity-changing powers by merging colors. Do not keep these as finalists just because their terminology is different.

## What we should change in our search

We overconstrained the search toward exotic mathematical primitives. A new architecture does not require new mathematics or new elementary arithmetic. A nontrivial new arrangement of familiar operators can qualify, but it needs an explicit representation, state transition, training path, and a defensible computational consequence.

We should carry only the three research leads above into the next design pass. For any candidate, specify a small real computation that it shares, avoids, or represents differently, then build the whole model around that operation. We have not yet established a genuinely new backbone or an equal-compute win. The current material should not be published as such.

## OpenCode correction-turn outcomes

- Beam Free: explicitly discarded both proposals as established cellular-automaton / projected-energy constructions; corrected learned-update cost from linear to generally quadratic in width.
- Big Pickle: corrected the invalid reverse-injectivity inference and explicitly discarded the encoder + classical congruence-closure + decoder proposal.
- GLM: conceded quotient merging is an execution policy; retained restricted chart folds with a learned profile alphabet. Remaining missing assumptions: a trained split selector has an uncounted selection cost; sufficient statistics may destroy task-relevant detail; AR with the same reusable input representation can also amortize understanding. Conditional efficiency and architecture novelty are still unestablished.
- Nemotron: retained factorized pivot blocks, but the revised shapes remain inconsistent: mean-pooled pivots have width d while Wc expects k*d; H=X.T@G has shape d*r, not r*d as assigned; gate/power-iteration costs do not follow the written operations. Do not reuse either the original speedup or its revised slowdown as a reliable count. No convincing new backbone is established.

## Practical decision

The strongest next DESIGN direction is adaptive relational capacity: represent correlations in a form whose capacity can expand at selected relationships. This is a choice for further invention, not a novelty verdict. Its benefit is directly inspectable in the state and cost; its serious weakness is overlap with adaptive tensor networks. A useful new arrangement must survive that comparison. Keep branch-equivalence sharing and cross-alternative communication as other leads, not additional named architectures. Do not combine all three merely to manufacture novelty.

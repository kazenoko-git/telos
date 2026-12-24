# A demand-grown relational backbone

> CURRENT STATUS (2026-10-23): Reopened as a combination-level research candidate. The historical retirement below concerned established primitives and conditional evaluation, which do not alone settle the full arrangement's novelty. See COMBINATION_LEVEL_REVIEW.md. Specification unchanged; no trained results or novelty guarantee.

> RETIRED AS A NOVEL-BACKBONE CANDIDATE (2026-10-23). Audit reduces this specification to sparse recursive tensor composition with conditional lazy evaluation and memoization. See DEMAND_GROWN_NOVELTY_VERDICT.md. Original specification retained below; no architectural patch applied.

Status: a proposed, complete Transformer-free model specification. Not implemented, trained, benchmarked, or certified novel. This is a development of adaptive relational capacity, not a claim that rank adaptation was invented here.

## Simple explanation

Build a hierarchy over the prompt. Each region initially exposes a few cheap features. A parent can expose additional features of how its two children relate. When the answer needs a distinction absent from the cheap features, the model requests another relational feature. Evaluating that feature recursively computes its missing prerequisites; previously computed features remain cached.

Extra compute therefore reveals additional coordinates of a structured representation. The system is not repeatedly editing one fixed-size vector. The proposed backbone consists of the hierarchy, its relational feature operators, a request policy, and a recurrent token readout. There is no pretrained base model or Transformer.

This is NOT a guarantee of novelty. Its strongest potential contribution is the combination of input recoverability, answer-conditioned demand, immutable feature definitions, and incremental relational evaluation. It may ultimately be a useful form of conditional recursive tensor network rather than a novel architecture. Lazy evaluation alone is an execution technique and not sufficient novelty.

## Input, state, and output

### Input representation

Store token IDs x_1,...,x_N as leaves of a deterministic, ordered, persistent binary tree. Use a complete binary tree over a power-of-two capacity, with PAD/validity leaves for unused positions. Left and right order is significant. At capacity expansion the root gains another level; changing node positions invalidates affected caches. A fixed parser is not assumed.

Leaf coordinate j is h_(i,j)=E[x_i,j], a learned scalar embedding lookup. Source token IDs remain available: expanding a representation does not attempt to recover detail from a lossy summary alone.

### Internal representation

For each internal node v and feature index j in {1,...,Rmax}, define:

h_(v,j) = tanh(b_(l,j) + sum_(p=1..P) w_(l,j,p) h_(left(v),a_(l,j,p)) h_(right(v),b_(l,j,p))).

Here l is node level, the feature indices a and b are in {1,...,Rmax}, and weights are shared across nodes at a level. The bias and right-child index use different implementation identifiers even though the equation uses b in two roles. A first implementation should name them bias and right_index.

This is sparse bilinear composition followed by a nonlinearity. It is not a normalized joint probability distribution and is not assumed to have a literal tensor-train rank equal to its feature count. Its computed width is an operational capacity measure; features may be redundant.

The dependencies of a feature are fixed during inference. They can be learned with discrete topology selection during training, or fixed initially as sparse patterns while continuous weights train. No per-input weight generation is needed in the first prototype.

State includes:
- original token IDs and the fixed tree;
- feature-value cache H[v,j];
- validity bit computed[v,j];
- the current active dependency frontier and remaining operation budget;
- decoder state q_t in R^D;
- root evidence accumulator z_t in R^D.

### Initial pass

Request r0 root features. Recursively evaluate all prerequisites. This may require up to O(N*r0) feature evaluations only if the chosen dependencies close within that width; arbitrary cross-channel dependencies can activate much more of the graph. Do not assume a narrow initial pass without enforcing or measuring that closure.

A practical initial topology makes features 1..r0 depend only on child features 1..r0; additional channels may use any child channels. This establishes a genuinely cheap initial pass without implying that initial features retain every relevant detail.

### Answer-conditioned request policy

Given q_t, current root evidence, remaining budget and root-feature availability, a small router scores not-yet-requested root features. Each selected request recursively opens the exact missing feature dependencies.

A request of h_(v,j):
1. Return the cached value if valid.
2. Otherwise request each child feature referenced by its P terms.
3. Evaluate the scalar bilinear operation, cache the value, mark valid, and charge its actual cost.

A selected ROOT request can activate different amounts of capacity at different internal relationships. There is no promise that a request visits only a logarithmic number of nodes. The complete missing prerequisite closure must be charged, including failed/partial requests at budget exhaustion.

The first version has an externally supplied inference budget, not a claimed learned correctness certificate. It evaluates request packets until that budget is exhausted, then emits a token. A learned stop action may be studied later without treating it as a proof of correctness.

### Output readout

For the completed root features A:

z_t = sum_(j in A) sigmoid(c_j^T q_t) B_j h_(root,j),
logits_t = W_vocab tanh(z_t + W_q q_t) + bias_vocab,
y_t ~ softmax(logits_t).

Shapes: c_j and B_j are D-vectors; h_(root,j) is scalar; W_vocab is V-by-D; W_q is D-by-D. This local readout is not a Transformer block or sequence self-attention.

Update q_(t+1)=GRU(q_t,E_out[y_t]) and append the emitted token as a new leaf. Invalidate caches only on changed ancestor nodes. Unchanged subtrees preserve their values exactly as a computational property of the fixed feature definitions. The decoder is not claimed to be retractable or semantically exact.

The resulting model is autoregressive at its OUTPUT. We are replacing the Transformer backbone and its internal compute allocation, not proving autoregressive factorization inferior.

## A small example

Consider two distributions over binary quantities:
- equal: {(0,0),(1,1)}, each with probability 1/2;
- opposite: {(0,1),(1,0)}, each with probability 1/2.

Both have individual means E[x]=E[y]=1/2. A representation restricted to those two means cannot answer whether x=y. The relational moment E[(2x-1)(2y-1)] is +1 in the equal case and -1 in the opposite case.

A new relational coordinate can preserve that distinction. This illustrates why adding relational capacity can matter; it is NOT a claim that an ordinary latent vector or AR model cannot encode the same information. Nor does the model automatically calculate these moments from language: its learned leaf/composition features must implement the required extraction.

Operationally, a root feature may request a missing correlation feature from the left child and an already-cached feature from the right child. The new work is the missing left feature plus any prerequisites and the root feature. Previously evaluated independent features are not recomputed. No invented exact semantic interpretation is attached to the learned channels.

## Difference from adaptive tensor methods

Adaptive bond dimension, truncation-error control, basis enrichment and tree tensor networks are established. We do not claim any of them.

This proposal evaluates sparse, immutable relational feature functions on demand rather than repeatedly merging, applying a dense operator, and refactorizing a global state using SVD. Query/answer state determines which outputs of the compositional model are evaluated; values themselves remain query-independent so they can be reused across decoding steps if their source subtrees remain unchanged.

Potential contribution to investigate: a complete trainable language transducer whose primary inference mechanism is demand-driven expansion of recoverable relational features, trained to select features by downstream predictive benefit per total cost.

Closest overlap includes recursive neural tensor networks, Tree-LSTM, conditional computation, variable-width networks, memoized neural evaluation and adaptive tensor methods. This could reduce to a lazy sparse recursive tensor network. If that description already covers the proposed arrangement, the novelty requirement is not met. The architecture must not be called genuinely new on the present evidence.

Sources checked:
- Socher et al. 2013, recursive neural tensor models: https://aclanthology.org/D13-1170/
- Tai et al. 2015, Tree-LSTM: https://arxiv.org/abs/1503.00075
- Yu et al. 2018, Slimmable Neural Networks: https://arxiv.org/abs/1812.08928
- ITensor adaptive bond-dimension/cutoff documentation: https://www.itensor.org/docs.cgi?page=tutorials/dmrg_params&vers=cppv3

## Full resource model

Let M be the NUMBER of previously uncached feature-node pairs actually evaluated, not the number of router actions. With P bilinear terms, each scalar evaluation costs about 3P arithmetic operations plus activation, index handling and memory loads; embedding lookups, cache hits and router scoring are also charged.

Total cost = token/tree setup + all M feature computations + prerequisite traversal/cache operations + router scoring + evidence accumulation + decoder updates + all vocabulary projections + append/invalidation work.

More formally:
C_total = C_setup + sum_(t) [C_route(t) + C_dependencies(t) + M_t*(3P+C_activation) + C_readout(t) + C_GRU(t) + C_vocab(t) + C_append(t)].

Memory = token/tree storage + cached scalar features and validity bits + dependency indices/weights + output state. Worst-case cache is O(N*Rmax); total parameter count, backbone-only count, embeddings and vocabulary head should be reported separately. A large embedding table cannot be used to pretend a tiny recurrent core is capability-matched to a dense model.

A feature-count illustration, not an AR speedup:
- 1,023 internal nodes; Rmax=64: eager full evaluation uses 65,472 scalar feature evaluations.
- A closure-restricted r0=4 initial pass uses 4,092.
- If a query completes 240 additional feature evaluations INCLUDING all missing prerequisites, total is 4,332.
- The feature evaluator executes about 15.1 times fewer features than that eager version. This is not 15.1 times less total compute, not an AR comparison, and not equal answer quality evidence.

## Why it could beat a strong AR backbone

The actual hypothesis is heterogeneous reasoning demand: most regions need shallow representation while a few relationships require richer composition. A conventional full-width model repeatedly computes many channels that are irrelevant to the particular deduction. This model could spend that budget on the exceptional relations and reuse the resulting values.

It is not enough that an operation is cheap. The feature graph must expose useful relational distinctions in a sparse dependency closure, the router must find them, and the readout must use them successfully. Source encoding, routing and vocabulary costs can eliminate the saving. Strong AR with comparable conditional computation and reuse may obtain the same benefit.

The strongest comparison is therefore not just full-width Transformer CoT. Include a non-Transformer recurrent model, uniform-width recursive tensor model, fixed sparse tree, randomly routed version, and the SAME backbone with the SAME adaptive schedule available to its autoregressive decoding. This separates state architecture, allocation policy and output factorization.

## Training from scratch

Train leaf embeddings, composition weights, request policy, readout and GRU jointly on ordinary next-token supervision. Sample several operation budgets per example. Backpropagate through completed differentiable feature computations. Use a policy-gradient or straight-through estimator for discrete requests/topology choices; estimator bias/variance is a real training risk, not solved by naming an estimator.

Loss: expected token cross-entropy plus a penalty on measured charged compute. Use occasional eager evaluation of the SAME model as a training target for budgeted outputs, with teacher gradients stopped if distillation is used. Charge this additional training work and match it in comparisons. No pretrained Transformer teacher is needed.

Avoid a purely greedy immediate-gain allocator: XOR-like structure can make individual requests useless until several related features are opened. Train on small request packets and budget-level rewards, counting their entire closure.

Cached parent features do not change when unrelated child features are computed because dependencies are fixed. This is deliberate. A design in which adding child coordinates silently changes all previous parent coordinates must instead invalidate and recompute them, and charge that cost.

## Smallest decisive experiment

A from-scratch prototype on paired relational tasks where individual marginals are identical but the answer depends on correlations. Mix many irrelevant regions with a few relevant joins; vary the location of relevant joins and correlation complexity at test time.

Controls: eager wide tree; fixed narrow tree; adaptive tree with random requests; adaptive tree with an oracle allocator; matched Transformer and non-Transformer AR with search/reuse. Match training compute/data and report inference operations, memory traffic and wall time separately.

Success would be a better answer-quality-versus-total-compute curve than the competent baselines, with gains attributable to adaptive relational evaluation rather than only omitting vocabulary projections or using a weaker baseline.

Reject as a useful architecture if even the oracle allocator does not help: that means the representation/operator is wrong. If the oracle helps but learned routing fails, the allocation mechanism remains unsolved. If ordinary conditional recursive models match it, the supposed novel backbone contribution is absent even if the engineering works.

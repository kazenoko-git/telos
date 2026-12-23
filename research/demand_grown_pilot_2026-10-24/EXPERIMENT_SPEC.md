# Demand-grown relational backbone: frozen diagnostic experiment

Date: 2026-10-24. Status: **specification and topology accounting only; no model implementation, training, or accuracy results.** No large run is authorized. This document freezes DG-12-v1, an experimental instantiation of the unchanged [original proposal](../backbone_ideation_2026-10-23/DEMAND_GROWN_RELATIONAL_BACKBONE.md). The source snapshot, configuration, dependency arrays, and SHA-256 manifest accompany this file.

## 1. What this actually does

Imagine putting the prompt's tokens at the bottom of a binary tree. Every junction has a small menu of learned numerical features describing its two children. Initially we calculate only a cheap part of that menu. Before answering, a small controller can request more root features. Each request follows a fixed recipe down the tree, calculates missing ingredients, and caches them.

An illustrative request is: “calculate feature 7 at the root; it needs features 3 and 8 below; feature 3 is already available, so calculate feature 8 and its missing ingredients.” These are numbered learned features, **not** explicit meanings such as “is assumption A false?” Training would have to make them useful.

The proposed saving is avoiding unnecessary **feature computations**, while retaining access to the original input. Extra inference work opens more of an already defined representation. It does not create new neurons, discover new feature definitions, or increase logical depth without limit. More features can also make an answer worse.

Crucial limitation: a feature's recipe visits both child subtrees. This design cannot simply jump to the relevant sentence and ignore everything else. A request can spread through much of the tree. “Demand-grown” means the *evaluated subset* grows, not that the architecture changes at inference.

The output remains autoregressive. The question is whether this backbone allocates work better than strong AR baselines, including those with conditional computation. AR factorization itself is not being disproved.

## 2. Hypotheses and claim boundaries

H1: some root-feature subsets preserve nearly all full-model accuracy at substantially lower **total** cost. H2: a controller can select useful subsets better than a fixed or random policy after paying its own cost. H3: the resulting system improves a matched-training, matched-inference-cost frontier against competent baselines.

Test H1 before H2 and H2 before H3. A label-informed oracle is an H1 diagnostic, never a deployable H3 competitor. A synthetic task win is not evidence of general language-model superiority.

[The focused prior-art check](PRIOR_ART.md) finds established recursive tensor composition, adaptive feature acquisition, shared-dependency cost optimization, and conditional channel evaluation. The defensible description is **a particular combination of these mechanisms in a token-tree transducer**, not a new mathematical primitive or certified first architecture. No exact duplicate was identified in the bounded search; priority remains unresolved. Familiar ingredients alone do not refute combination-level novelty.

## 3. Architecture freeze: DG-12-v1

Zero-based feature indices are used throughout. FP32 reference implementation; no quantization, pruning, distilled teacher, parser, attention, Transformer block, learned topology, or input-dependent dependency edges.

| Item | Frozen choice |
|---|---|
| Input | Original token IDs in a complete ordered binary tree, smallest power-of-two capacity; PAD fills unused leaves |
| Feature catalog | R=12 scalar features per node; base features 0 and 1; P=2 products per internal feature |
| Topology | Fixed arrays in `FROZEN_CONFIG.json`, generated once with Python `random.Random(20261024)`; level-specific, shared across positions |
| Dependencies | Base channels reference only base channels; other channels reference any of 12; both children always participate |
| Scope | Levels 1–10 defined; primary tests at capacities 128 and 256; 512 is the length stress test |
| Decoder | D=32, learned constant initial state q; no separate query encoder |
| Router | 90→8→12 tanh MLP; one score per root feature; external budget; greedy highest feasible score at evaluation |
| Vocabulary | 32 symbols, same full 32-way output head for all arms |
| Cache | Immutable node-feature values, FP32; validity flags; no eviction within an example |

For leaf i, `h[i,j] = E[x_i,j]`. For internal node v at level l:

`h[v,j] = tanh(bias[l,j] + Σ_p w[l,j,p] h[left(v),a[l,j,p]] h[right(v),b[l,j,p]])`.

For completed **requested** root features A:

`z = Σ_(j∈A) sigmoid(c[j]ᵀq) B[j] h[root,j]`

`logits = W_vocab tanh(z + W_q q) + bias_vocab`.

Features computed only as prerequisites are cached but not automatically exposed in z. Root prerequisites do not arise because dependencies go strictly downward. Cache hits cannot change values. Evaluate products in listed order and traverse left then right. Do not skip zero/PAD products.

Router inputs concatenate q (32), z (32), zero-filled root values (12), availability mask (12), remaining reference-work fraction (1), and log2(capacity)/10 (1). No internal feature values, correct label, generator trace, or future tokens. At the first answer q is constant: input-dependent selection must be learned from the tree evidence itself.

Router scores all channels; mask requested or unaffordable choices. Charge scoring and feasibility checks even when no action fits. No learned STOP. A request is an atomic packet: admit it only if all missing prerequisites and reserved final readout fit. Rejected planning work is still charged. This selects a precise packet interpretation of the original budgeted evaluation, rather than changing the feature operator. No partially completed packet is free.

Topology-only closure bitsets may be precompiled. Charge compilation separately, resident metadata memory, and per-example union/difference/popcount/masking work. Report cold cost and amortized cost at explicitly stated reuse counts. Do not hide metadata construction inside an uncharged oracle.

After an emitted token, the specified transducer updates `q' = GRU(E_out[y], q)` and appends y to the tree. Invalidate changed ancestors only. At capacity doubling preserve unchanged subtree identities and recompute the new ancestors; charge allocation and metadata changes. Primary evaluation stops after one answer, so GRU/append are not executed there, but their parameters remain counted. Multi-token cache correctness must be checked separately before any generation claim.

Architecture changes—including wider catalogs, alternative trees, direct query access, new relational operators, topology search, or eviction—require a new version and separate experiment. They cannot rescue this pilot under the same name. Training seed variation changes weights, not dependencies.

## 4. Stage 0: completed structural check, pending implementation checks

`check_accounting.py` enumerates the exact union of internal node-feature dependencies for all 1,024 optional-root subsets, always including the two base roots. It trains nothing. Eager work is all `(N−1)×12` internal features; this can exceed the union needed for all root outputs, so report both eager-all-nodes and root-demand-full controls later.

| Capacity | Eager internal features | Base closure | Cheapest base + optional root | Subsets ≤50% eager work, including base-only |
|---:|---:|---:|---:|---:|
| 16 | 180 | 30 | 45 | 42 |
| 64 | 756 | 125 | 224 | 8 |
| 128 | 1,524 | 252 | 754 | 2 |
| 256 | 3,060 | 506 | 1,243 | 2 |
| 512 | 6,132 | 1,014 | 3,283 | 1 |

These are **feature counts, not FLOPs, speedups, useful capacity, or accuracy**. At half the eager feature budget there is only one non-base subset available at each primary length; at 512 none. This already defeats a strong claim of rich low-budget adaptive choice for this frozen graph. Do not reroll the seed or change R/P to conceal it. Router benefits must be demonstrated at budgets that actually offer choices, and their greater cost must be visible.

Before learning: compare lazy and eager values to absolute tolerance 1e−6; test overlapping requests, repeated requests, PAD, budget rejection, append and capacity doubling; reconcile evaluator counts with exact closures. Verify router observations contain no uncomputed values. Any discrepancy blocks experiments until corrected; it is an implementation failure, not a scientific finding.

## 5. Diagnostic data, fixed before training

Use symbolic arithmetic rather than natural text to isolate relational computation. Vocabulary: PAD, BOS, EOS, REC, END, ASK, EQ, ADD, MUL, VAL, NOISE; IDs I0–I15; digits 0–4. Exactly 32 symbols. The model receives the entire token stream; no generated parse or relevant-record mask.

Record grammar: `REC ID expression END`; expressions are a digit, or prefix `ADD expression expression`, or `MUL expression expression`, with arithmetic modulo 5. ADD/MUL are equally likely; leaf digits are uniform before answer balancing. Query suffix: `ASK target_ID EQ`. Answer: one digit token, predicted with the full vocabulary head. IDs are unique within a prompt and randomly assigned independently of answers and positions. BOS begins the prompt; EQ immediately precedes the prediction position, with EOS omitted until after the answer. VAL is reserved and unused in this version.

Primary cells: capacities 128 and 256, expression maximum depths 2 and 3 respectively; four records at 128 and eight at 256. Generate variable-shape binary expressions with branch probability 0.7 until the depth limit, with at least one operator in every expression. Reject worlds exceeding capacity, never truncate; log rejection and balance statistics. All records follow the same expression distribution. PAD to capacity; charge PAD work. Retrieval control replaces each expression with one digit. Secondary depth-4 cell and capacity 512/eight-record cell test complexity and length; they cannot replace failing primary cells.

Balance answer labels by rejection sampling. For each independent world, make a counterfactual paired world by changing target-expression digits until the answer differs, preserving all distractors. Also produce a distractor-only perturbation with the same answer. Randomize record order, IDs, and leading NOISE length 0–7. Pair members stay in the same split. Report marginal balance and target-position/ID baselines. The evaluator knows the grammar; the network and allocator receive only tokens.

Train/validation/test seeds are 41001/42001/43001. For relational tasks, split by canonical selected-expression shape hash modulo 10: 0–7 train, 8 validation, 9 test; also use disjoint world seeds. Canonical shape is `L` for a leaf and `A(left,right)` / `M(left,right)` for operators; use SHA-256 of UTF-8 shape, interpreted as an unsigned big-endian integer. Hash excludes leaf values and IDs. Retrieval has only one shape, so its split uses disjoint world seeds and prompt deduplication instead. Reject duplicate serialized prompts across splits. Report sparse/empty shape bins rather than silently moving them. Test contains 2,000 independent worlds per primary cell plus their paired variants. Primary accuracy is on the original worlds; pairs diagnose causal sensitivity and invariance, not extra independent samples.

OOD tests: add one leading NOISE token, double distractor count, and move the selected record across dyadic boundaries. Keep expression complexity matched. For the decision gate, retain the same capacity and report how many worlds fit without truncation; insufficient coverage (<1,000 independent worlds/cell) is inconclusive. Capacity-512 tests and any examples requiring an extra root level are exploratory: level-specific weights above the training capacities have not been trained, so their failure cannot establish a pure allocation/topology defect. These tests directly expose positional sensitivity without silently blaming random, untrained levels. Test labels are never used for checkpoint, topology, budget, or hyperparameter selection.

## 6. Staged learning protocol — specified, NOT launched

The small catalog deliberately permits exhaustive diagnosis. Failure of this tiny model is not a theorem about all recursive networks.

1. **Representation calibration:** independently train (a) full-root-demand and (b) budget-exposed DG-12 with identical feature/readout shapes. The latter samples a uniform permutation of ten optional roots and a prefix length uniformly from 0…10, plus a full-root example every fourth update. Optimize next-answer CE, without teacher/distillation. This tests whether useful information exists before difficult policy optimization.
2. **Freeze representation weights.** Enumerate exact subset oracles and fixed/random controls. Do not train the router if the optimistic oracle fails its gate. Same frozen weights for all allocation comparisons; do not compare a different oracle model to the learned router.
3. **Router-only training:** sample budgets uniformly from the four predefined reference-work caps below. REINFORCE with terminal reward `−CE − 0.01 × actual_reference_work / eager_reference_work`, a running-mean scalar baseline (EMA 0.95), entropy coefficient 0.001; no test-label supervision or oracle imitation. Sample actions during training; greedy at test. Feature/readout weights stay frozen. Joint training would be a separately preregistered follow-up.

All phases: AdamW lr 0.001, betas (0.9,0.999), eps 1e−8, weight decay 0.01, gradient clip norm 1, batch 32, no schedule or sweep. Five weight seeds: 7101–7105. Embeddings/linear weights Xavier uniform; bilinear weights uniform in ±sqrt(6/(2P)); biases zero, initial q zero. Initialize each c/B vector with the same bound as a 12×32 Xavier matrix. PyTorch-style GRU weights and both biases use uniform ±1/sqrt(D); they are not exercised by the one-answer task. Train/validation curriculum gives probability 0.5 to retrieval (split equally across lengths) and 0.25 to each primary relational cell, with no test/OOD worlds. Save best validation CE checkpoint under the cap; validation every 100 updates on a fixed 256 original worlds per cell, without counterfactuals in checkpoint selection.

Hard future-run limits: each phase/model/seed ≤1,000,000 presented input tokens and ≤30 minutes, whichever comes first; all models and optimizer/oracle/validation overhead also share a **5 device-hour total pilot cap**. No automatic extension. Maintain an append-only spend ledger; stop when the global cap is reached even if some seeds remain. An incomplete five-seed comparison cannot pass a gate. CPU/GPU device must be named before execution. Exhaustive oracle evaluation is subject to this cap and may be the limiting expense. Tiny smoke tests are not substitutes for complete inference evidence.

The generator and implementation must receive a code-hash/run-manifest freeze before execution. This document freezes the mathematical architecture and experimental decisions; it does not falsely attest to code that has not been written.

## 7. Exact oracle comparison

Let U={2,…,11}. For each example and subset S⊆U, evaluate the same frozen readout with requested roots `{0,1}∪S`; include the union of **every** prerequisite. There are exactly 1,024 subsets, including empty and full. Replay the base roots then optional roots in ascending index order. The optimistic oracle supplies this subset for free, but traversal, planning, values and readout are charged. No semantic routing, selected-record shortcut, or new channels are granted to the oracle. If no subset is feasible, abstain, score accuracy zero and NLL infinity, and report the infeasible-example rate.

Compute two distinct envelopes at each budget:

- **Accuracy oracle:** choose a feasible subset yielding the correct argmax if one exists; tie-break by lower replay cost, then lower CE, then integer subset mask. If no subset is correct, choose minimum CE among feasible subsets. This gives attainable example accuracy with label-informed selection.
- **NLL oracle:** choose the feasible subset minimizing true-label CE; tie-break by replay cost then mask. This need not have the accuracy-oracle's argmax result. Publish both.

Exhaustive subset search is exact for the frozen catalog and specified reference-cost model, **not** for minimum wall-clock time or for all possible architectures. Greedy one-step gain is not a replacement: complementary features can defeat it.

Publish three cost views: (i) optimistic oracle replay with free subset selection, (ii) replay plus a conservative reservation of ten router calls and ten closure-planning rounds, (iii) all actual offline enumeration work, including 1,024 readouts. Replay starts with a clean cache; no sharing between counterfactual examples. Enumeration may share values only within one offline example, with that work logged separately. Measure representative replays rather than attributing search-shared cache timing to deployment. Oracle results never enter the deployable AR frontier.

Allocation controls on the same budget-exposed weights: base-only; all roots with dependency-aware lazy execution; eager-all-node-features; uniformly random feasible root requests (20 policy draws/example); globally fixed root ordering selected using validation only; and learned routing. Also train independent narrow/base and eager models to competence so budget training cannot artificially handicap full execution. A generic costly-feature-acquisition controller on this exact dependency graph is a necessary closest-method control; implement the same observation/action/cost interface, not an artificially independent-feature cost assumption. If it reduces to the same controller, record that equivalence rather than inventing a distinction.

## 8. Full cost accounting and budgets

Primary diagnostic caps: 25%, 50%, 75%, 100% of eager-all-nodes **end-to-end reference work at the same capacity**, not of root count. Freeze the counter before inspecting accuracy. An unaffordable base+readout returns abstention and counts incorrect. Also report feature-count envelopes, explicitly secondary. Never interpolate accuracy across a step where no subset fits.

For scheduling only, reference work assigns one unit to each scalar add/multiply/nonlinearity, lookup, index operation, cache check, or bitset machine-word operation. This is a transparent abstract machine cost, **not hardware FLOPs or equal physical compute**. Record categories separately. Declare bitset word size 64. Sparse traversal and vectorized eager execution can have very different hardware costs despite similar counters. The evaluator implementation must freeze the precise event counter and hash it before any learning: this document supplies the categories, not an already implemented instruction trace. Any data-dependent finalization cost must be conservatively reserved before admitting packets; q-dependent gates and W_q q may be cached within an answer, with the same optimization allowed to all arms.

| Ledger category | Required charge |
|---|---|
| Input/setup | Tokenization, all input bytes/tokens, tree/PAD setup, token storage, dependency compilation and per-request planning |
| Feature computation | Unique leaf lookups; each new internal feature uses 2P multiplies + P adds (bias included) and one tanh; every cache hit/check and dependency traversal |
| Router | Every 90→8→12 forward pass, biases/nonlinearities, masks, feasible-set calculation, selection/sampling, failed/rejected planning |
| Evidence/readout | Every visible cᵀq gate, sigmoid, B scaling and accumulation; W_q projection, tanh; all V-way logits and softmax/argmax |
| Decoding | All actually executed GRU updates, generated scratchpad/answer tokens, appends, invalidations, capacity changes |
| Systems | Metadata/cache allocations, gathers, read/write bytes, live and peak memory, kernel launches/synchronization, cold and warm latency |
| Training | All forward/backward/optimizer/validation work, full examples, controller training, failed runs, teacher/oracle work if any |

Fused multiply-add = two arithmetic FLOPs. Nonlinearities, integer operations and memory traffic remain separate measured counts; do not call a tanh or cache miss one physical FLOP. For orientation, a router's two matrix products alone cost 1,632 arithmetic FLOPs; a D=32, V=32 vocabulary projection alone costs 2,048. The “tiny” controller and common decoder can erase feature savings. Parameter, activation and metadata bytes must be measured, not inferred solely from feature count.

Time the whole example at batch 1 and 32 on the same named device/runtime/dtype, with warmup, synchronization, ≥200 measured examples and p50/p95/p99. Include input preparation in a separate cold end-to-end measurement. Disclose compilation and static-metadata amortization at reuse 1, 100, and 10,000. Cache across unchanged subtrees within a sequence is permitted to every baseline where applicable; no cache sharing between unrelated test worlds. Report energy only if measured.

**A reference-work win alone cannot establish “beats AR at the same compute.”** For that claim also require the end-to-end arithmetic/nonlinear ledger and actual latency/memory frontier; qualify any disagreement between them.

## 9. AR comparison only after the diagnostic gates

Use from-scratch causal Transformer and GRU baselines trained on the same input/target distribution; Transformer prohibition applies to the candidate, not its competitor. Include an ordinary conditional recursive tensor implementation with the same graph and feature acquisition interface. This last control may be mathematically equivalent to DG-12, which would limit the contribution to implementation/combination evaluation.

Baseline sizes are chosen before test within ±10% total parameters and ±10% parameters actually participating in the diagnostic, including input/output embeddings and vocabulary heads; otherwise report an unmatched exploratory result. DG-12 has 11,820 total parameters, but 7,360 in the output embedding/GRU are unused by this one-answer task. Do not match a competitor to those inactive parameters and call it capacity-matched. Also distinguish router-only versus backbone training. Match presented training tokens and total training compute to within 10%, with extra teacher/policy computation included. Count a MAC as two FLOPs consistently. If no adequate match is possible within the pilot cap, defer H3 rather than claiming a fair win.

Allow each AR baseline its validation-selected best strategy at each total budget: direct answer, trained scratchpad tokens, recurrent extra steps where implemented, or best-of-k using an identically available learned verifier. No label oracle or free generator checker for either side. All prefill, KV/state storage, intermediate vocabulary projections, branch evaluation and verifier calls count. Candidate output factorization is itself AR; claim backbone/compute allocation advantage only.

## 10. Preregistered decisions and kill criteria

All thresholds below are research decisions, not established results. Never use oracle label-selection cost as a deployable advantage. Primary statistical unit is the independent world; bootstrap paired differences across worlds and weight seeds (2,000 hierarchical resamples), keeping all counterfactual variants together. Report all five seeds, 95% CIs and both primary cells. Thresholds cannot be rescued by selecting the best seed, one favorable cell, or the secondary depth task.

| Gate | Pass requirement | Failure action |
|---|---|---|
| Correctness | Lazy/eager parity, exact closure counters, cache invalidation and leakage checks pass | Block learning; repair implementation only, not architecture |
| Learnability | Independently trained full-root model and budget-exposed model evaluated at all roots each ≥90% original-world accuracy on each primary cell within cap | Stop; mark representation/optimization or budget-training test inconclusive. No claim routing failed, no automatic scale-up |
| H1, oracle headroom | At the 75% total reference-work cap, optimistic accuracy oracle within 2 percentage points of full-root accuracy on **both** cells; selected replays use ≤75% full-root total reference work, not merely ≤75% wasteful eager work | Stop DG-12-v1's allocation experiment. A learned selector cannot exceed its attainable label-informed accuracy envelope; wider/topology variants need a new proposal |
| Useful extra work | Oracle accuracy at 100% minus 25% cap ≥10 points on each primary cell; report NLL too | If low budget already solves it, task is non-diagnostic; no capacity-scaling claim. Stop this registered task suite rather than choose a post-hoc harder task |
| H2, routing | Learned route at 75% cap within 2 points of full-root, ≥5 points above strongest validation-selected fixed/random allocator; 95% paired CI for that advantage above zero on both cells | Stop learned routing for this version. Oracle success alone does not justify pretraining |
| Actual cost | At matched accuracy within 2 points, learned route ≤75% full-root end-to-end reference work **and** ≤75% measured batch-1 median latency, no >10% p95 latency or peak-memory regression | Stop performance escalation; a feature-only win is insufficient. Slow reference code may justify engineering investigation, not an architecture win |
| Position/length stress | Learned-vs-full accuracy gap ≤5 points after one-token shift and doubled distractors; report changed absolute performance | Stop natural-language escalation if failed; scope result to tested layouts/lengths |
| H3, AR | Primary endpoint: cost to reach within 2 points of competent full-root accuracy. Learned candidate reduces both reference work and measured median latency ≥25% against the strongest deployable AR strategy, with paired accuracy CI excluding a deficit worse than 2 points, on both cells and matched training envelope | No “beats AR” claim; retain negative result. Do not replace primary endpoint with whichever accuracy-at-budget point looks best |

Reference-cost gates are point estimates; accuracy uncertainty is reported separately. If uncertainty overlaps the decisive accuracy threshold, the result is inconclusive and does not pass. If the global cap ends before required controls or five seeds finish, stop inconclusive. No large run follows automatically even after all gates pass: that requires a separate reviewed natural-language pilot specification.

## 11. What exists now and what happens next

Completed here: source/config/dependency freeze, focused prior-art mapping, exact untrained closure enumeration, oracle/cost/kill specification. Not completed: generator, model, training, allocator, baseline measurements, accuracy or latency results.

Next authorized work would be a small implementation of the frozen evaluator and generator, with the Stage-0 checks first. The first learning question is whether even a label-informed selector has useful headroom after paying for dependencies and readout. If it does not, we record the negative result and stop this version; we do not keep renaming patches as new backbones.

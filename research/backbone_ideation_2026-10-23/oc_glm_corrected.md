**Corrections first.**
(1) Chart cost: my fill count assumed one split per span, but a full chart folds over all split points — O(n³), erasing the saving. The primitive therefore requires an explicitly restricted parser: a trained integer gate admits only the top-G splits per entry (G≈2–4). Fill ≈ n²·G·B·192 ≈ 3·10⁹ int ops at n=1000, G=4, B=8 — still ≈10⁴× under a 70B autoregressive 300-token answer — but the restriction is load-bearing: bad split choices lose readings, and gate cost is counted.
(2) Speed example was invalid (240/(1/5)=1200, and duration was never given). Replaced: "240 km in 3 h; three 4-minute stops; average speed excluding stops?" → moving time 3−0.2=2.8 h; 240/2.8≈85.7 km/h. Two derivation orders (subtract-then-divide vs per-stop tally subtraction) reach equal profiles; agreement raises margin. Illustrative bookkeeping only.
(3) Conceded: approximate-signature quotient merging is transposition tables plus learned state abstraction — an execution policy over search, not a new backbone. Dropped.

**Strongest remaining primitive: the typed profile fold.**

**Representation.** Spans carry bounded integer profiles (role tallies, unmatched-role gaps, margins). System state is the profile chart plus a persistent library of canonical profiles; there is no token-sequence state.

**Actual operation.** join(i,k,j) over gate-admitted splits: per-role saturating tally add, gap cancellation, margin update; a pure function of the two child profiles and library matches.

**What learned equivalence preserves about future outputs.** The fold reads only child profiles, so two spans with identical profiles are interchangeable in every parent fold and in the readout *by construction* — preservation is structural, not probabilistic. What is learned is the profile alphabet itself: training must make tallies/gaps/margins a sufficient statistic for all downstream folds and the readout. Where sufficiency fails, equal profiles hide decision-relevant differences and errors are silent; that is the precise sense in which equivalence is "learned" — the alphabet, not the merge.

**How it is trained.** Supervised span-semantics targets (tallies/gaps/margins from labeled or synthetic corpora); straight-through gradients through saturating integer ops; the split gate trained to maximize readout accuracy per allowed split; library reliability weights updated from task outcomes.

**Tentative contribution (unestablished).** Comprehension as reusable sufficient statistics: each span's typed summary is computed once per query, and via the library reused across queries; generation reads the chart instead of re-encoding text. The backbone-level claim is that persistent state is a profile chart, not a token history.

**Why capable AR with the same merging cannot get the identical benefit.** AR with DAG/suffix merging shares *continuations of generated text*. It never builds typed span summaries of the input, so it re-pays comprehension per query and per branch (per-step attention over context), while the chart amortizes understanding across all branches and queries at integer-op cost. Honest limit: an AR system permitted arbitrary side computation could call the chart as a tool; then the claim reduces to "dense general machinery wastes per-step ops on non-reuse" — an efficiency argument, not a capability argument. That is why the contribution is labeled tentative.

**Is it merely an execution policy?** No, but narrowly: state and step both change (profile chart and fold, versus token append). The dropped quotient-merge *was* an execution policy; the fold is a representation change whose value rests entirely on alphabet sufficiency.

**Conditions for compute savings.** (i) The split gate keeps G small without readout loss; (ii) the profile alphabet is sufficient on the evaluation distribution (readout accuracy ceiling measured); (iii) library hit rate is high enough that cross-query reuse actually amortizes; (iv) accuracy parity with AR-with-search at ≤1/100 of its compute, counting gate, library maintenance, and readout. If (ii) fails, the system is a lossy parser, not a backbone.

**Falsification.** Three synthetic compositional families plus one natural subset; accuracy versus profile budget at matched FLOPs against a small autoregressive system with search; falsified if synthetic families score near-perfect while natural accuracy saturates well below the autoregressive bar.

Fable exclusions hold: folds are position-ordered binary compositions; entries are never consumed, nothing is rewritten, no cursors or link graphs.
Both proposals below are research artifacts only: novelty is deliberately labeled unestablished, no experiments exist, and every number is design arithmetic — an assumption to be broken, not a measurement.

---

## A — Salience-gated span chart with quantized profile joins *(novelty unestablished)*

**Plain idea.** Read the whole input once and fill a bottom-up chart over spans — the triangle familiar from chart parsing, promoted to the entire backbone, with no autoregressive loop except the readout. Each chart entry stores a few typed profiles: bounded signed integers recording which roles the span fills, which small invariants hold, and a margin of closure strength. Profiles are short integer lists, never dense vectors. A parent entry folds two adjacent children with a profile-join: match-and-count integer kernels over learned typed tables, no dense layer anywhere. Identical spans yield identical profiles, so all derivations of a span share child work once — the exponential set of readings is folded, not enumerated. A trained margin gate keeps an entry only above a threshold; failing spans are masked, and extra inference compute re-fills masked regions with narrower types and a larger profile budget.

**Persistent state (across queries).** An indexed profile library: canonical integer bundles keyed by role configuration, holding usage counts and per-type reliability updated from task outcomes; reliability weights join contributions. Kernels, gate, and readout are trained once.

**The one operation.** join(i,k,j): reads the profiles of spans (i,k) and (k,j) plus library matches; writes, if salient, the bounded profile set of (i,j) — merged role tallies, unmatched-role gap, margin. Pure in its children; never touches raw tokens; touches nothing else.

**Minimal equations.** For role r: tally′(r)=min(K, tally₍P₎(r)+tally₍Q₎(r)); gap′(r)=max(0, gap₍P₎(r)+gap₍Q₎(r)−1); keep iff margin=Σtally−Σgap ≥ θ(B).

**Worked example.** "Ann sold 3 crates; each held 12 bottles; 10 bottles broke; how many unbroken?" [3 crates]: {qty 3, unit crate}; [held 12 bottles]: {count 12, ref unit}; join: {total 36, unit bottle}; [10 broke]: {loss 10}; the final fold: {answer 26, margin 4 (two join paths agree)}; extraction emits "twenty-six bottles". The library already knew the pattern; a fresh domain would give thinner profiles and smaller margins.

**Input–output path (non-Transformer end to end).** Fixed subword table; per-token integer signature by trained quantized lookup (no dense embedding); fill sweeps by span length with equal-length entries batched (scheduling parallelism does not reduce op count); margin pruning; best-first full-span extraction; shallow quantized recurrent readout over the extracted path emits tokens; no attention anywhere; every task type shares this fill-and-extract path.

**Compute and break-even.** Fill ≈ (n²/2)·B·192 integer ops (B profiles per entry, three 64-wide passes): n=1000, B=8 gives ≈8·10⁸; gate, library, readout add little. A capable autoregressive system with parameter cache, batching, best-of-8, rollback editing, and cross-query reuse spends order 10¹⁴ multiply-accumulates for a 300-token answer at 70B-scale parameters. Design saving ≈10³–10⁴×. Break-even assumption: readout accuracy matches that system at ≤1/100 of its compute, counting gate, library maintenance, and emission. More compute buys larger B, lower threshold, budgeted re-fills.

**Likely failure and falsification.** The role alphabet likely misses long-range discourse shifts until the load-bearing assumption "a few typed roles suffice" collapses. Minimal falsification: train a tiny quantized chart plus readout on three synthetic compositional families (bracketed arithmetic, scope binding, mini-proofs) and one natural subset; compare accuracy at matched compute against a small autoregressive system with search; falsified if synthetic scores are high while natural accuracy saturates below the autoregressive bar.

**Closest prior art.** Semiring parsing (Goodman, 1999); k-best chart extraction (Huang & Chiang, 2005); neural supertagging over combinatory-categorial charts (Lewis & Steedman, 2014). Structural differences: bounded integer role profiles instead of learned continuous scorers; a trained margin gate making the chart sparse and multi-resolution; a persistent cross-query library, whereas prior charts restart per sentence.

---

## B — Quotient search: reasoning states merged by learned signatures *(novelty unestablished)*

**Plain idea.** Generation is graph search over reasoning states — each state a short record of derived facts, satisfied sub-invariants, and what remains. Beam search spends most added width on near-duplicates re-deriving the same meaning. Here a newly formed state computes a learned signature — a small bundle of typed integers encoding subtask type, invariant-checklist counts, topical coverage bits, and open deficits — via tiny quantized match kernels over the state text, no dense layer. If a bucket with that signature exists in a persistent dictionary, the state merges into it; only novel signatures earn their own expansion slot. Search then runs best-first over buckets, so incrementally added compute explores genuinely new meaning instead of paraphrase duplicates.

**Persistent state (across queries).** The quotient dictionary: buckets keyed by learned signature, each holding count, pooled sparse posterior over candidate answers, best margin, and parent index; it survives across queries and is refined by outcome feedback.

**The one operation.** absorb(s): reads the learned signature σ(s) and the dictionary; writes either a new bucket (with parent index and empty posterior) or one merge: count+1, pooled posterior, updated margin. Child expansion happens only when a bucket is popped by priority.

**Minimal equation.** merge: n′=n+1; Post

**Minimal equation.** merge into bucket b: n′=n+1; Post′(a)=(n·Post(a)+w·Post₍s₎(a))/(n+w).

**Worked example.** "240 km; three 4-minute stops; average speed excluding stops?" Path one derives t=12 min, then 240/(1/5)=72; path two jumps straight to 240/(1/5). Both signatures equal — (subtask speed-no-stops; km:1, hour:1, stops-excluded:1; deficits none; same 12-bit coverage) — so they merge: count 2, posterior {72 km/h: 0.9}; extraction emits 72. A path that includes stops carries a different stop-bit and dies as a separate, low-priority bucket.

**Input–output path (non-Transformer end to end).** Fixed tokenizer; states kept as short text spans; signature kernels are small quantized convolutions plus counting tables; local expansion heads propose child states via shallow quantized recurrent steps — no attention, no pretrained model anywhere; the answer is the token text of the best child chain inside the top bucket; understanding, drafting, and answering all run the same absorb–expand loop.

**Compute and break-even.** Signature cost ≈10⁴ integer ops per state; dictionary 2²⁴ buckets × 16 bytes ≈ 270 megabytes. If half of beam siblings are value-duplicates at width 32 (assumed merge rate 0.5), equal coverage needs width ≈64 in plain search but only 32 here — roughly half the rollouts. Break-even assumption: accuracy matches capable autoregressive search (batching, caching, rollback, reuse included) at ≤1/4 of its rollout compute, counting signature, dictionary, extraction, and rejected-expansion costs; a bigger saving requires merge rate ≥0.7 at fixed precision. Wider frontiers, deeper expansion, and conflict-triggered third-channel re-expansion are the compute knobs.

**Likely failure and falsification.** Dominant failure: imprecise signatures merge value-inequivalent states, silently discarding the better line; rollback then re-derives everything and erases the saving. Minimal falsification: synthetic tasks with exact ground-truth state values; train the signature; measure merge precision (merged states are truly value-equal) and merge recall; compare accuracy at matched rollout counts against equal-width beam search; falsified if precision ≥99% and recall ≥50% cannot coexist, or if gains vanish against plain best-of-N.

**Closest prior art.** Bisimulation minimization and transposition tables in game and planning search (exact state quotients, decades old); closed-set best-first search; confusion-network pooling in speech lattices. Structural differences: signatures are learned and approximate, because exact equivalence is unusable for soft semantics; buckets persist across queries; pooling is a Bayesian mixture over candidate answers rather than min/max value backups; merging is the backbone's central reuse move, not an add-on to a tree search.

---

## Contrast versus the three excluded families

| Excluded family | A differs by | B differs by |
|---|---|---|
| Per-token pointer/link graph; learned cursor hops; memoized reference lookup and path compression | No token links and no cursor: adjacency ((i,k),(k,j)) is positional arithmetic; reuse is span-indexed dynamic programming over typed profiles, not reference resolution | No token-level link graph: one merge links a whole reasoning state to a dictionary bucket, not tokens to tokens |
| Asynchronous event-driven local rewriting; dirty flags or tension scheduling; window edits; annotations as hidden state; summary cells | Nothing is rewritten and nothing is scheduled: one synchronous sweep of fixed position-ordered folds; gated-out spans are masked, never edited | No window patching: generation advances by best-first expansion of whole-state buckets, not local edits of a text buffer |
| Unordered fact entries reacting pairwise through quantized/codebook/hash ports; consumption–production rules | Every fold is a position-ordered pair of adjacent spans with typed saturating adds; entries are never consumed, matched through ports, or deleted | No pairwise reactions at all: a state interacts with exactly one dictionary bucket, once; buckets never consume one another |

Both mechanisms stay inside the assigned lens: computation is shared structurally (folded chart derivations; merged state buckets) rather than branched exponentially, and every state layer is small integers rather than dense vectors.
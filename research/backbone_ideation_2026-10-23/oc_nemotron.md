I'll develop two distinct mechanisms that avoid the three excluded families. Let me think through genuinely different primitives.

---

## Mechanism 1: Blockwise Residual Factorization with Learned Pivot Selection

**Plain-language idea.**  
Process input in fixed-size blocks. Each block is factorized into a low-rank core plus a sparse residual anchored at a few *pivot positions* chosen by a learned policy. Pivots act as compression anchors: the low-rank basis spans the block, and residuals correct only at pivot locations. Downstream blocks attend *only* to pivots of prior blocks, not full activations. The pivot policy learns which positions preserve reasoning-critical information. No token-level pointers, no local rewriting, no pairwise reactions—just block factorization with learned anchor selection.

**Persistent state.**  
- Factorized blocks: for each processed block `b`, matrices `U_b ∈ ℝ^{B×r}`, `V_b ∈ ℝ^{r×d}` (low-rank core), and sparse residual `R_b ∈ ℝ^{B×d}` non-zero only at pivot indices `P_b ⊂ {1..B}`.  
- Pivot policy network `π_θ`: maps block summary → distribution over pivot subsets (fixed cardinality `k ≪ B`).  
- Merge history: which prior pivots were used to condition current block (for reuse accounting).

**One operation (process block `b`).**  
*Reads:* raw block `X_b ∈ ℝ^{B×d}`, prior pivots `{(U_{b'}, V_{b'}, R_{b'}, P_{b'})}_{b'<b}`.  
*Changes:* appends new factorization `(U_b, V_b, R_b, P_b)` to state; updates `π_θ` via local gradient on reconstruction + downstream loss.  
*Computes:*  
1. Condition on prior pivots: `C_b = Concat([U_{b'} V_{b'} + R_{b'}]_{P_{b'}})_{b'<b}` (size `O(b·k·d)`).  
2. `X'_b = X_b + Proj(C_b)` (cheap cross-block conditioning).  
3. Sample `P_b ~ π_θ(X'_b)`.  
4. Factorize `X'_b ≈ U_b V_b` via `r`-step power iteration (or learned encoder), then `R_b = X'_b - U_b V_b` masked to `P_b`.  
5. Store `(U_b, V_b, R_b, P_b)`.

**Worked example (B=64, d=512, r=16, k=4).**  
Input block: 64 tokens. Prior blocks contributed 12 pivots total (3 blocks × 4). Conditioning vector: 12 × 512 = 6K elements. Project into block: 64 × 512 add. Pivot policy picks indices {3, 17, 42, 58}. Power iteration (16 steps) on 64×512 → U (64×16), V (16×512). Residual computed only at 4 positions. Storage per block: 64×16 + 16×512 + 4×512 ≈ 14K params vs full 32K. Next block attends to 4×512 = 2K elements instead of 64×512 = 32K.

**Non-Transformer I/O path.**  
Input tokens → embed → split into blocks → sequential block processing (above) → final block's `U V + R` → unembed → logits. No attention, no recurrence over tokens, no positional encoding beyond block index. Parallelism: blocks *within* a layer are sequential; multiple layers can pipeline.

**Concrete saving & break-even.**  
AR baseline: `L` layers, each `O(T²d)` attention + `O(Td²)` FFN. Here: `L` layers, each block `O(B·k·d + B·r·d + r·d²)` (conditioning + factorization + projection). With `T = N·B`, total `O(N·(Bkd + Brd + rd²))`. For `B=64, k=4, r=16, d=512`: per-block ~1.2M FLOPs vs attention 2M + FFN 33M. **Dominant saving: FFN replaced by cheap factorization.** Break-even: if pivot policy retains ≥90% of reasoning-relevant info (measured by downstream task drop <2%), the 10-15× FLOP reduction pays for extra blocks (deeper `L`) at same compute. Assumes batch=1; with batching, AR caches KV—here pivot cache is `O(N·k·d)` vs `O(N·B·d)`, so advantage grows with context.

**Closest prior & difference.**  
*Prior:* **Blockwise low-rank attention (e.g., Linformer, Performer)** — fixed projections, no learned pivots, no residual correction at anchors.  
*Difference:* Pivots are *learned per block* and *sparse residuals correct exactly at pivots*, making compression adaptive to reasoning structure. Fixed projections discard information uniformly; pivots preserve what the policy deems critical.

**Likely failure & falsification.**  
Failure: Pivot policy collapses to positional heuristics (e.g., always first/last tokens), losing semantic anchoring.  
*Minimal falsification:* Train on synthetic reasoning (e.g., 5-hop deduction) with `B=32, k=2`. Compare against full-attention AR at matched FLOPs. If pivot entropy < 1.5 bits/block or task accuracy drops >15%, mechanism fails.

**Equations.**  
```
C_b = Concat_{b'<b} [ (U_{b'} V_{b'} + R_{b'})[P_{b'}] ]          # (b·k × d)
X'_b = X_b + C_b W_cond                                           # (B × d), W_cond ∈ ℝ^{bkd × d}
P_b ~ Categorical(π_θ(MeanPool(X'_b)))                            # |P_b| = k
U_b, V_b = PowerIter(X'_b, r)                                     # rank-r approx
R_b = Mask_{P_b}(X'_b - U_b V_b)                                  # sparse residual
```

---

## Mechanism 2: Constraint-Satisfaction over Latent Program Sketches

**Plain-language idea.**  
Reasoning = filling typed holes in a *latent program sketch* under logical constraints. A sketch is a partial program with typed holes (e.g., `map(?, filter(?, ?))`). Constraints are type signatures, arithmetic invariants, or learned semantic predicates. The system maintains a population of partial sketches with satisfaction scores. Each step: pick a hole, propose a fill from a learned distribution, propagate constraints to update scores, accept if improvement exceeds threshold. State persists across queries: satisfied sketches become reusable *lemmas*. No token graph, no local rewriting, no unordered pairwise reactions—just constraint-driven hole filling in structured sketches.

**Persistent state.**  
- Sketch pool `S`: each `s = (AST_with_holes, hole_types, constraint_graph, score)`.  
- Lemma library `L`: fully satisfied sketches (no holes), indexed by signature hash.  
- Proposal network `φ_ψ`: maps `(hole_type, context_constraints)` → distribution over fills (sub-ASTs or constants).  
- Constraint propagator: deterministic type-checker + learned predicate evaluators.

**One operation (refine one hole in one sketch).**  
*Reads:* sketch `s ∈ S`, lemma library `L`, proposal net `φ_ψ`.  
*Changes:* `s`'s AST (hole filled), `s`'s score, possibly `L` (if `s` becomes hole-free).  
*Computes:*  
1. Select sketch `s` with lowest score (most unsatisfied). Pick hole `h` with highest constraint tension (most connected unsatisfied constraints).  
2. `context = (h.type, constraints_on(h), sibling_holes)`.  
3. Sample `fill ~ φ_ψ(context)`. If `fill` matches a lemma signature in `L`, retrieve lemma (reuse).  
4. Substitute `fill` into `s`. Run constraint propagation: type-check + evaluate predicates on newly grounded subterms.  
5. Update `s.score = Σ_{c∈constraints} w_c · satisfied(c)`.  
6. If `s` hole-free: add to `L`.

**Worked example.**  
Sketch: `sum(map(?, filter(?, list)))` with holes `h1: (int→int)`, `h2: (int→bool)`. Constraints: `h1` pure, `h2` monotonic, output = 42 for given `list`.  
Step 1: Pick `h2` (tighter constraints). `φ_ψ` proposes `λx. x > 5`. Type-checks. Predicate `monotonic` evaluates true. Score improves.  
Step 2: Pick `h1`. `φ_ψ` proposes `λx. x * 2`. Type-checks. Full sketch runs on `list` → output 42. Score=1.0. Add to `L` keyed by `(list_type, int, 42)`.

**Non-Transformer I/O path.**  
Input text → parser → initial sketch with holes (e.g., "compute X" → `solve(?)`) → iterative refinement (above) → final hole-free sketch → interpreter → output text. No token-level sequence model. Parser/proposal net are small encoders (not Transformers); interpreter is deterministic.

**Concrete saving & break-even.**  
AR baseline: generates tokens sequentially, `O(T·d²)` per token. Here: each refinement step is `O(d²)` for proposal + `O(constraints)` for propagation (cheap, symbolic). Typical sketch: 5-10 holes. **Total FLOPs ~ 10× proposal net vs T×AR.** If proposal net is 1/50th AR size (plausible: no attention, just MLP on constraint embeddings), 200× FLOP reduction per query. Break-even: if lemma reuse rate > 30% (amortized over queries), effective FLOPs drop further. Assumes constraint propagation is negligible (it is: type-checking is linear in AST size). At batch>1, AR caches KV; here lemma library `L` is shared across batch—*increasing* advantage.

**Closest prior & difference.**  
*Prior:* **Neural program synthesis (e.g., RobustFill, DreamCoder)** — search over discrete programs, no persistent constraint scores, no incremental refinement with learned proposals guided by continuous satisfaction.  
*Difference:* *Continuous constraint satisfaction scores* guide *incremental hole filling*; lemmas are *fully satisfied sketches* reused by signature match, not partial patterns. Search is replaced by gradient-informed proposal + deterministic propagation.

**Likely failure & falsification.**  
Failure: Proposal net cannot escape local optima; constraint scores misaligned with true correctness (reward hacking).  
*Minimal falsification:* 100 arithmetic word problems. Train `φ_ψ` on 80, test on 20. Compare against AR (same param count) at matched inference FLOPs. If solve rate < 60% of AR, or lemma reuse < 10% on test, mechanism fails.

**Equations.**  
```
s = (A, H, C, σ)          # AST, holes, constraints, score
h* = argmax_{h∈H} tension(h, C)                          # tension = Σ_{c∋h} w_c · (1 - satisfied(c))
fill ~ φ_ψ(type(h*), constraints(h*), siblings(h*))
A' = A[h* ↦ fill]
C' = Propagate(C, A')                                     # type-check + predicates
σ' = Σ_{c∈C'} w_c · satisfied(c)
if H' = ∅: L[hash(signature(A'))] = A'                    # lemma stored
```

---

## Three-Row Contrast vs. Excluded Families

| Excluded Family | Mechanism 1 (Blockwise Factorization) | Mechanism 2 (Sketch Constraint Satisfaction) |
|----------------|----------------------------------------|-----------------------------------------------|
| **1. Mutable pointer/link graph + cursor hops** | No graph, no cursors. State = factorized blocks + pivot indices. Operation = linear algebraic factorization + policy sampling. Navigation is *implicit* via pivot conditioning, not pointer traversal. | No graph, no cursors. State = ASTs with holes + constraint graph. Operation = hole fill + constraint propagation. Navigation = constraint tension, not pointer hops. |
| **2. Async local rewriting + dirty flags** | No local rewriting, no dirty flags. Blocks processed sequentially once; factorization is *global* over block, not windowed. No insertion/deletion—fixed block grid. | No local rewriting, no dirty flags. Refinement is *global* over sketch (constraint propagation touches all connected holes). No windowed edits—holes filled atomically. |
| **3. Unordered pairwise reactions via ports** | No unordered entries, no pairwise reactions, no ports. Blocks are *ordered* (sequence position). Interaction = conditioning on prior pivots (one-to-many, directed). | No unordered entries, no pairwise reactions, no ports. Sketches are *structured* (AST), not bag of facts. Interaction = constraint propagation over typed edges (many-to-many, but typed and directed). |

---

Both mechanisms are **novelty-unestablished**. Mechanism 1's closest real prior art: **Linformer-style fixed projections** (difference = learned pivots + sparse residuals). Mechanism 2's closest: **DreamCoder-style program synthesis** (difference = continuous constraint scores + incremental refinement + lemma library). Neither repairs previously rejected approaches.
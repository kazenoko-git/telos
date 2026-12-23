## 1. Rotating-Register Automaton (novelty unestablished)

**Plain idea.** Keep a fixed ring of `R` latent registers. A single global dial `k` cyclically shifts which register counts as “predecessor/successor” during an update. Each tick applies one small local rule to every register using its phase-shifted neighbors, then advances the dial. No attention, no per-token links, no fact entries.

**Persistent state.** Registers `r_i ∈ R^d` for `i ∈ Z_R`, plus dial `k ∈ Z_R`.

**One operation reads/changes.** Reads all `r_i` and `k`; writes all `r_i'` and `k'`:
\[
r_i^{t+1}= \phi(r_{i-1+k_t}^t,\; r_i^t,\; r_{i+1+k_t}^t),\qquad
k_{t+1}=k_t+1 \pmod R.
\]

**Worked example.** `R=4`, dial `0`: register 2 updates from registers 1,2,3. Dial becomes 1; next tick register 2 updates from registers 2,3,0. Thus one fixed local rule can emulate a changing receptive field as the dial rotates.

**I/O path.** Tokenize input; embed tokens into `r_0...r_{L-1}` (`L≤R`, else learned pooling to `R`); zero remaining registers; run `T` ticks; pool registers; linear projection; softmax; sample next token. No Transformer block is used.

**Potential saving / break-even.** Cost per tick is `O(R d)` if `φ` is small, e.g. `R=64,d=512`: roughly `0.01` of one 7B AR forward. Break-even if fewer than about `90` ticks buy an accuracy gain comparable to one extra AR sample or search branch. If required ticks grow with dependency distance, the ring crossing cost becomes `O(R^2 d)` and savings vanish.

**Closest prior / difference.** Recurrent cellular automata and ring LSTMs; structural difference is the global dial rotating adjacency rather than fixed neighbor indexing, without per-token pointers or event rewriting.

**Likely failure.** Information may need `R/2` ticks to cross the ring, so long dependencies become expensive.  
**Falsification:** train on associative recall with controlled dependency distance `D`; if required `T` scales linearly with `D` beyond `R/2`, the mechanism fails.

---

## 2. Energy-Descent Latent Assignment (novelty unestablished)

**Plain idea.** Represent reasoning state as `M` latent slots `X`. Each tick performs one deterministic gradient step on an input-conditioned energy `F(X;c)`, then projects rows back to unit norm. The descent itself is the backbone: not denoising of a full token sequence and not an external solver attached to a controller.

**Persistent state.** `X ∈ R^{M×d}`, step size `η`, energy `E`.

**One operation reads/changes.** Reads `X` and input summary `c`; writes `X'` and `E'`:
\[
X_{t+1}= \Pi_{\|\mathrm{row}\|=1}\bigl(X_t-\eta \nabla_X F(X_t;c)\bigr),\qquad
E_{t+1}=F(X_{t+1};c).
\]

**Worked example.** With `M=2` slots, initial `X_0` is random. Tick 1 moves slots toward lower energy; tick 2 re-normalizes rows; after `T` ticks, read out `X_T`. Slots can specialize if the energy has distinct attractors.

**I/O path.** Tokenize; embed; compress input to `c` (e.g. mean pooling); initialize `X_0` (learned or random); run `T` descent/projection ticks; flatten `X_T`; linear projection; softmax; sample token. No Transformer block is used.

**Potential saving / break-even.** Cost per tick is `O(M d^2 + M^2 d)`. For `M=32,d=512`, about `0.01` of one 7B AR forward. Break-even if fewer than about `100` ticks achieve a gain comparable to one extra AR sample. If the energy landscape has many local minima, many ticks or restarts may be needed.

**Closest prior / difference.** Hopfield/energy-based models and diffusion refinement; structural difference is explicit constrained slots with deterministic gradient-plus-projection, no stochastic noise or full-sequence denoising.

**Likely failure.** Slots may collapse to the same attractor, losing input-specific distinctions.  
**Falsification:** measure slot cosine diversity across inputs; if diversity is near zero while the task requires distinct memories, the mechanism fails.

---

### Contrast with excluded families

| Excluded family | Mechanism 1 difference | Mechanism 2 difference |
|---|---|---|
| Mutable pointer/link graph per token with cursor hops/memoized lookup | State is a fixed register ring plus one global dial; no per-token links, cursors, or path compression. | State is a latent slot matrix; no token-level links or cursor traversal. |
| Asynchronous event-driven local rewriting with dirty flags/insertion/deletion/summary cells | Updates are synchronous, fixed-size register writes; no text cells, dirty flags, or local insertion/deletion. | Updates are global gradient steps plus projection; no event scheduler or local cell rewriting. |
| Unordered fact/token/phrase entries reacting through quantized/codebook/hash ports | Registers are ordered by ring position and updated by local phase-shifted rule, not pair reactions or production rules. | Slots interact through a continuous energy gradient, not quantized/hash ports or consumption/production rules.
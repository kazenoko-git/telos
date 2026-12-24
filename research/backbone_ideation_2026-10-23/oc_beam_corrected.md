Discard both as standalone novel primitives.

**Ring automaton.** Representation: a fixed ring of `R` latent registers plus one global dial. Operation: synchronous local update with rotating adjacency. This is a cellular-automaton variant; a rotating phase can be represented as an extra input to a fixed local rule, so the dial is at best a scheduling choice, not a demonstrated new primitive. The learned `phi` cost was understated: if `phi` is a small MLP over three `d`-dimensional inputs with hidden size about `d`, one tick costs roughly `O(R d^2)`, not `O(R d)`. It could still be cheaper than full attention under explicit hypotheses—`R d^2` and `T` small relative to sequence length and model size—but capability is unestablished. Savings also fail if dependency distance requires `T` proportional to `R`.

**Energy descent.** Representation: `M` latent slots. Operation: projected gradient on an input-conditioned energy. This is a standard energy-model update with a constraint projection. The learned energy cost was understated if it includes slot interactions: roughly `O(M^2 d)` or `O(M d^2)` per tick, plus projection. Savings require small `M`, small `T`, and a landscape without many local minima; otherwise iterative refinement and restarts erase them. No new primitive is established beyond projected energy minimization.

**Tentative contribution.** Neither mechanism demonstrates a non-obvious representation-plus-operation pair. Both combine known ingredients: recurrence, local cellular updates, adaptive iteration, and constrained optimization. The ring dial and slot projection are implementation choices unless experiments show they enable behavior unavailable to standard recurrent or energy-based controllers.

**Conditions for compute savings.** For either to save compute, the number of ticks must stay small relative to the dependency distance or search budget it replaces, the learned update must remain genuinely small, and quality must not require large `R`, `M`, or restarts. These are hypotheses, not results.

**Fable exclusions.** Both avoid pointer graphs, event-driven rewriting, and unordered fact production systems. Avoiding those families is not evidence of novelty.

**Conclusion.** Discard both unless future evidence identifies a primitive not reducible to cellular automata or projected energy descent. Novelty remains unestablished.
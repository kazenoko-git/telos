# MECHANISM 1: Tension Lattice Projection 

### Plain-language idea
Instead of carrying a single hidden vector forward (recurrent depth) or re-using token sequences (strong AR), treat the problem as a fixed-topology lattice of cells that must satisfy local geometric constraints. Extra inference compute is spent not by unrolling the same linear recurrence, but by iteratively "pulling" the highest-tension cell into local agreement with its fixed neighbors. Capacity grows by resolving internal contradiction, not by lengthening a token trace. 

### Persistent state
- $L \in \{-1,0,1\}^{N}$ (ternary values per lattice cell)
- $T \in \mathbb{R}^{N}$ (tension per cell, >= 0)
- $A$ (a fixed set of input anchors attached to some cells at initialization; read-only after init)

$G$ is a fixed, small-degree lattice topology (unchanging over the query). No per-token linked list, no unordered fact bag, and no window rewrite stack. 

### Exactly what one operation reads/changes
**One operation = "project the max-tension site".**

- **Read:** $c^* = \arg\max_c T(c)$ (ties broken by a fixed rule), the neighborhood $N(c^*)$ under fixed $G$, current $L$ on $N(c^*) \cup \{c^*\}$, and the anchor values present for $N(c^*) \cup \{c^*\}$ (from $A$). 
- **Change:** only $L(c^*)$ may be flipped to exactly one of its allowed ternary values, and $T$ is recomputed only for $\{c^*\} \cup N(c^*)$ by a fixed local function of those values (no global re-scan of unrelated cells, no insertion/deletion of cells/entries, no rewriting of $A$). All other $L(c), c \notin \{c^*\}$ remain identical.

*(Minimal equation after explanation):* $T(c) = f_{fix}(\{L(d) : d \in N(c)\} \cup \alpha(c))$ with $\alpha(c)$ from $A$, and the step sets $L(c^*) := \pi_c(\{L(d):d\in N(c^*)\}\cup \alpha(c^*))$ where $\pi_c$ is the fixed local projection that minimizes $T(c^*)$ over allowed ternary assignments.

### Small worked example
A tiny 4-cell cross lattice must encode "two constraints conflict". Initialize anchors to force a contradiction between opposite arms. At tick 1, the junction cell has highest $T$ -> project it to break local imbalance (change only $L(junction)$). Tensions on junction and its 4 neighbors drop for some and rise for others. Tick 2 picks a new max-tension neighbor and projects it, etc. The "answer" is not moving tokens, but the stable ternary pattern of $L$ under fixed $G$. 

### Complete non-Transformer input/output path
1. **Input encoding (fixed):** tokenize/input is mapped by a *fixed* encoder to anchors $A$ and to an initial $L_0, T_0$ on the fixed lattice (no learned token-to-token cross-attention). 
2. **Tick loop (compute):** run operation above for $k$ ticks, with adaptive halting when $\max_c T(c) < \tau$ or $k >= k_{max}$ (halts on internal tension, not on generating the next token). 
3. **Output decoding (fixed):** a fixed readout maps the final $L$ to output symbols (no autoregressive hidden-state carry-over from a Transformer block). 
*Costs counted:* anchor encoding, state storage ($|L| + |T| + |A|$), per-tick selection of $c^*$, neighborhood reads, and fixed readout/verification of halt.

### Concrete potential saving and break-even assumption against capable AR with batching/caching/search/rollback/reuse
- **Potential saving idea:** if a global contradiction is localizable, tension concentrates to a small neighborhood and many ticks avoid re-evaluating an entire long context trace. The work scales with "tension mass" resolved, not with context length copied by KV-style reuse.
- **Break-even assumption (explicit):** break even with a capable AR system that already uses batching, caching, search, rollback, and reuse *only* if (a) the average active neighborhood $\bar{|N|}$ is much smaller than the tokens touched by an equivalent AR search path, (b) $T$ selection is cheap relative to a full AR forward pass, and (c) we do *not* count parallelism as FLOPs saved. Integer ops are not free and routing/memory for $T,L,A$ must be amortized.

### Closest prior mechanism and specific structural difference
- **Closest real prior art:** discrete local constraint relaxation (e.g. certain forms of Hopfield-like local updates or discrete energy minimization). 
- **Specific structural difference:** this is a *single-site projection driven by a persistent tension field with a global max-tension schedule*, not energy descent by synchronous parallel updates over all sites by default, and the "object" is a fixed-topology lattice constraint system acting as the standalone backbone state (not a memory attached to an AR controller). Novelty unestablished.

### Likely failure and minimal falsification experiment
- **Likely failure:** *tension myopia* - always projecting $\arg\max T$ greedily can lock into a local basin and fail to find a globally consistent ternary assignment that a broader search would reach, while using more ticks than AR+search for the same total compute.
- **Minimal falsification experiment:** a small, hand-constructed global constraint puzzle (e.g. a ring of mutually exclusive local constraints with exactly one consistent global assignment) with no natural "local" fix. Compare total compute (state memory + routing + all ops + halt checks) for this mechanism vs capable AR with caching/search/rollback/reuse. Failure = mechanism requires >= equivalent compute and hits lower consistency rate, or cannot reach the unique solution without raising $k_{max}$ past break-even. 


# MECHANISM 2: Interference Phase Field

### Plain-language idea
Rather than storing facts as items or links, store the computation as an interference pattern. Extra inference compute improves capacity by letting waves of alignment/desynchronization settle: more ticks = more precise resolution of phase interference between input-imposed anchors. This is a different axis from recurrent depth (weight-reuse over time) and from AR reuse (sequence extension/caching); compute buys *phase coherence*, not longer context traces. 

### Persistent state
- $\phi \in (S^1)^M$ (circular phase per field cell)
- $a \in \mathbb{R}_{>=0}^M$ (amplitude per field cell)
- $B$ (fixed boundary anchors from input: a set of $(cell, \phi_b, a_b)$ with fixed coupling targets; read-only after init)

The coupling graph $\Gamma$ is fixed. No mutable token graph, no window rewrites, no unordered reactive entry pool with consumption/production rules. 

### Exactly what one operation reads/changes
**One operation = "align the highest phase-gradient site".**

- **Read:** $s^* = \arg\max_s G(s)$ where $G(s)$ is a fixed measure of local phase gradient/coherence tension between $s$ and its fixed neighbors $N_\Gamma(s)$ (and against nearby boundary anchors in $B$), plus current $(\phi,a)$ on $N_\Gamma(s)\cup\{s\}$.
- **Change:** only $(\phi(s^*), a(s^*))$ are updated by a fixed local alignment step that reduces $G(s^*)$ under the fixed coupling (a projection onto the local phase agreement manifold), with no change to $B$, no creation/removal of cells, and no global phase reset. $G$ for $\{s^*\}\cup N_\Gamma(s)$ is recomputed after the change; others unchanged.

*(Minimal equation after explanation):* $G(s)=h_{fix}(\{\Delta(\phi(s),\phi(d)): d\in N_\Gamma(s)\}, \{\Delta(\phi(s),\phi_b): (s,\phi_b,a_b)\in B\})$ with circular difference $\Delta \in (-\pi,\pi]$, and $(\phi(s^*),a(s^*)) := \rho_s(\cdot)$ the fixed local projection that decreases $G(s^*)$.

### Small worked example
Encode two related constraints as boundary anchors with slightly "out of phase" coupling targets on a small ring. Initially high $G$ at several cells. Tick 1 picks the site with largest phase gradient (between an anchor-adjacent cell and its neighbor) and nudges its phase and amplitude slightly to align locally. That local alignment changes gradients to adjacent cells (constructive/destructive interference), so tick 2 picks a different site. After enough ticks the pattern becomes a coherent interference field whose fixed readout yields the combined constraint (not by listing facts, but by their resolved phase relation).

### Complete non-Transformer input/output path
1. **Input encoding (fixed):** input mapped by a fixed encoder to boundary anchors $B$ and initial $(\phi_0,a_0)$ on fixed $\Gamma$ (no token-pair attention).
2. **Tick loop (compute):** run the single-site alignment operation for $k$ ticks with adaptive halting when $\max_s G(s) < \epsilon$ or $k>=k_{max}$ (halt based on phase-coherence tension).
3. **Output decoding (fixed):** fixed readout maps final $(\phi,a)$ to output (e.g. by a fixed projection over cells), standalone (no AR generation over a KV cache as the backbone).

### Concrete potential saving and break-even assumption against capable AR with batching/caching/search/rollback/reuse
- **Potential saving idea:** overlapping constraints interfere; resolving the interference pattern can represent the joint effect in the field without enumerating all combinations as separate retrieved items in a long trace. Extra compute buys denser resolution of that pattern.
- **Break-even assumption (explicit):** break even only if (a) total cost (field state + gradient routing + ops + halt) per unit of "joint constraint" is below an equivalent AR path with batching/caching/search/rollback/reuse, (b) we do not treat GPU parallelism as free FLOPs (synchronous field-wide updates are *not* required and the chosen schedule is the cost), (c) circular arithmetic/routing is accounted for (integer/real ops not free), and (d) field size $M$ is fixed or grows slowly relative to context length.

### Closest prior mechanism and specific structural difference
- **Closest real prior art:** oscillator/phase-coupling models (e.g. discrete approximations of phase fields / local oscillator alignment). 
- **Specific structural difference:** used here as a *standalone reasoning backbone state* with a *single-site max-gradient schedule* and a fixed readout, not as a timing mechanism for a sequence model, not as a graph of mutable token pointers, and not as a pairwise reaction system over unordered entries. Novelty unestablished.

### Likely failure and minimal falsification experiment
- **Likely failure:** *interference trapping* - local phase alignment can create stable but globally incorrect interference (a coherent wrong pattern) that appears "low tension" to $G$ and halts early, or conversely create metastable frustration needing excessive ticks.
- **Minimal falsification experiment:** a controlled pair of boundary constraints that are jointly satisfiable in exactly one way but have two locally "coherent" phase basins. Compare total compute (all costs) and correctness against capable AR with caching/search/rollback/reuse. Failure = phase field halts in the wrong basin at break-even compute or cannot surpass AR on this joint-constraint task without increasing $k_{max}$ beyond break-even.


# CONTRAST AGAINST THE THREE EXCLUDED FAMILIES (required)

| Excluded family | How Mechanism 1 (Tension Lattice Projection) differs | How Mechanism 2 (Interference Phase Field) differs |
| :-- | :-- | :-- |
| **1) Mutable pointer/link graph per token; learned cursor hops along prev/next/same-token/resolved links; memoized reference lookup/path compression** | State is a fixed-topology lattice of cells with ternary values and a tension field, not a graph of token nodes with learned cursors/hops or path-compressed pointer chains. The operation moves *value assignment* by local projection from a max-tension site, not traversal of links between tokens. No per-token mutable link table or cursor memory is the defining primitive. | State is a fixed field of phases/amplitudes over $\Gamma$, not token-indexed pointers. The "position" of work is chosen by phase-gradient $G(s)$ over fixed coupling, not by learned cursor hops along token links. There is no reference lookup/path compression over a mutable token graph; coupling is fixed topology, not resolved links. |
| **2) Asynchronous event-driven local token/text/cell rewriting; dirty flags or tension scheduling; insertion/deletion/replacement in small windows; annotations as hidden state; compression into summary cells to bring distant material together** | No window insertion/deletion/replacement of text/cells, no summary-cell compression as the update, no annotation list as a separate rewrite target. Tension $T$ is a field value recomputed locally on neighborhood after changing *only* $L(c^*)$ (a value flip), and cells themselves are not created/destroyed or moved. Scheduling is by $\arg\max T$ but the primitive is constraint projection, not general text rewriting. | No rewriting of tokens/windows or generation of summary cells. Update changes only $(\phi(s^*),a(s^*))$ (continuous-circular values) to reduce local gradient; the "bringing together" is interference (superposition effect) across fixed cells, not compression into new rewriteable cells or deletion/insertion. No dirty-flag window queue is the core primitive. |
| **3) Unordered fact/token/phrase entries reacting in pairs through quantized/codebook/hash ports; consumption/production rules; goal-gated neural production systems or chemical-reaction-style chaining; same operation for parsing and reasoning; persistent derived entries across queries** | No unordered entry set, no consumption/production of entries, no ports/codebook pair reactions, no derived entries created/destroyed. The persistent state is geometric ($L,T$ on fixed lattice) with a fixed local constraint function. Parsing and reasoning are not the same "react" operation over a fact pool; the backbone is a constraint lattice, not a production system. | No fact entries consumed/produced, no hash/quantized port reactions between arbitrary entries, no rule chaining over a pool. State is the interference field $(\phi,a)$ on fixed $\Gamma$ with fixed coupling; relations appear as phase differences, not as derived entries generated by production rules. The operation is local phase alignment, not pairwise reaction between unordered items. | 

*Label:* novelty unestablished for both. Both contrast with recurrent depth (weight reuse over depth) and with strong AR reuse (sequence/caching) by spending additional inference compute on resolving internal tension/interference over fixed-structure state, with all memory/routing/encoding/decoding/verification costs counted and parallelism not conflated with fewer FLOPs.
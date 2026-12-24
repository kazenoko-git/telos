# MECHANISM: Forced Congruence Closure (single merge) 

### Plain-language idea
Instead of carrying values forward or resolving local gradients, treat the state as a partition of a fixed universe into equivalence classes. Extra inference compute buys progress toward *congruence closure*: each time, if some fixed constraint requires two different classes to be the same, the backbone performs exactly *one* forced merge of a specific pair (chosen by a fixed total order) and stops only when no constraints are violated. Capacity comes from collapsing distinctions by forced equalities, not from longer traces or local site relaxation.

### Persistent state
- $U$ (fixed finite universe of elements, derived once from input; read-only structure)
- $C$ (fixed finite set of congruence constraints over $U$, derived once from input anchors; read-only)
- $\pi$ (a disjoint set/partition of $U$ into classes; mutable)
- $v(\pi)$ (a fixed predicate/count of violated constraints under $\pi$: true if exists $c\in C$ with operands in different classes but $c$ requires equality; mutable only insofar as implied by $\pi$)

No mutable token graph, no window rewrite stack, no fact pool with consumption/production, no tension/phase field.

### Exactly what one operation reads/changes
**One operation = "perform exactly one forced merge".**

- **Read:** scan $C$ to find the set $V(\pi)=\{(x,y,c)\mid c\in C \text{ violated under }\pi,\ \text{operands map to }x,y \text{ in different classes of }\pi\}$ (or just determine non-empty). If $V(\pi)=\emptyset$, halt. Else let $P(\pi)=\{(X,Y)\mid \exists c: \text{operands of }c \text{ are in classes }X\neq Y \text{ and }c \text{ requires equality}\}$ be the class-pairs forced equal by some violated constraint. 
- **Change:** select $(X^*,Y^*) = \min_{<_f} P(\pi)$ where $<_f$ is a fixed total order on class-pairs (defined once at init, independent of values). Set $\pi := \pi \cup \{X^*\cup Y^*\}$ with $X^*,Y^*$ merged into one class (union-find union of their representatives); update membership only for that union. No elements added/removed from $U$, no constraints changed, no other classes touched. 

*(Minimal note):* the driver is *existence of any violated constraint + fixed pair order*, not $\arg\max$ of a local tension/gradient over a neighborhood.

### Small worked example
Input gives $U=\{a,b,d\}$ and $C=\{f(a)=f(b),\ f(b)=d\}$ (functional equalities). Initial $\pi$ puts each in its own class. Violated constraints give forced pairs $\{class(a),class(b)\}$ and $\{class(b),class(d)\}$. Fixed order picks one (e.g. the pair whose representative pair is smallest under $<_f$) -> merge first pair: now $a,b$ together. Re-evaluating under new $\pi$, $f(b)=d$ may still be violated between the new class and $d$ -> next operation merges that pair, etc. Final classes encode equalities; output read from partition.

### Complete non-Transformer input/output path
1. **Input encoding (fixed):** map input to $U, C$ and initial $\pi_0$ (each element alone) by a fixed encoder (no token-to-token cross-attention).
2. **Tick loop (compute):** repeat "forced merge" operation while $V(\pi)\neq\emptyset$ and merge count < $M_{max}$ (halt on closure or budget). 
3. **Output decoding (fixed):** map final $\pi$ to output symbols by a fixed function of class structure (no autoregressive generation over a KV cache).

### Honest cost hypothesis
- **Potential gain:** if equalities collapse a large symbolic space, closure may avoid enumerating combinations as a long AR trace. 
- **Break-even assumption:** only if union-find operations + the cost to detect violated constraints over fixed $C$ per merge (counted fully) are cheaper than equivalent AR with batching/caching/search/rollback/reuse for the task, *and* parallelism is not counted as fewer FLOPs. Integer ops and memory for $U,C,\pi$ are not free.

### Closest prior and specific difference
- **Closest real prior art:** congruence closure algorithms (e.g. Nelson–Oppen). 
- **Specific difference:** here it is a *standalone backbone* (not an attached solver/controller), with a *single forced merge per operation* and a *fixed total-order* for tie-breaking (not arbitrary implementation order treated implicitly), halt defined by closure/budget, and all I/O/maintenance costs counted against AR reuse. Novelty unestablished.

### Likely failure and minimal falsification experiment
- **Likely failure:** representation mismatch - many reasoning tasks do not reduce cleanly to fixed $U,C$ congruences, so closure gives trivial partitions while AR still does work, or constraint detection dominates cost.
- **Minimal falsification experiment:** construct a small task that is exactly equality/functional congruences vs an equivalent task needing conditional disjunctions not captured by $C$. Compare total compute (union-find + violation scans + encoding/decoding/verification) and correctness against capable AR with batching/caching/search/rollback/reuse. Failure = mechanism cannot reach correct partition within break-even compute on the congruence task, or gains disappear once all costs are counted.

*If no credible mechanism survives the constraints:* None of the above is asserted novel; it is a known algorithmic primitive repurposed as a backbone with explicit cost accounting. Without evidence of representational fit beyond congruences, I cannot claim a general replacement for AR at equal total compute.
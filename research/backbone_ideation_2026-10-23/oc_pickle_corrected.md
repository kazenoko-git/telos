**REPRESENTATION:** 

- $U$: A fixed finite universe of elements derived from input (structure read-only after init). 
- $C$: A fixed finite set of congruence constraints over $U$ (e.g equality of function applications given equal arguments), derived from input anchors (read-only). 
- $\pi$: A partition of $U$ into equivalence classes via a disjoint set (union-find) structure (mutable). 


**ACTUAL OPERATION:** 

**One operation = "perform exactly one forced merge".** 

- **Read:** Find violated congruence rules under $\pi$. A rule is only violated if its premises are satisfied by $\pi$ (e.g. arguments of a function are already equivalent under $\pi$), *forcing* the equality of its results. 
- **Change:** If any forced equalities exist between different classes, select exactly one class-pair to merge based off of a fixed total order $<_f$, and union them. Do *not* infer equalities of arguments from equal results. No elements or constraints are created or destroyed. 


**CORRECTED EXAMPLE:** 

Take $U = \{a,b,x,y\}$ with constraints $C = \{a = b,\ f(a)=x,\ f(b)=y\}$. 

1. Under initial $\pi$, $a=b$ is a constraint forcing a merge of $\{a\}$ and $\{b\}$ (premise of equality is explicit). 
2. Now that $a \equiv b$ under $\pi$, the congruence rule for function $f$ is satisfied, forcing $f(a) \equiv f(b)$, thus merging $\{x\}$ and $\{y\}$. 

Crucially, $\{f(a)=x,\ f(b)=y\}$ alone would *never* force $a \equiv b$ without injectivity. This is the correction from the previous incorrect inference. 


**TENTATIVE CONTRIBUTION:** 

There is **no nontrivial neural architectural contribution** that remains beyond an *encoder + classical congruence closure + decoder*. The update rule is exactly that of Nelson-Oppen style congruence closure, with a fixed tie-break order. Any trainable component would be strictly limited to the fixed mappings of the encoder and decoder, not to the closure dynamics itself. Novelty is unestablished, and as of now, there is nothing to distinguish this from a classical solver. 


**CONDITIONS FOR COMPUTE SAVINGS & VERDICT:** 

- **Conditions:** Savings would *only* be possible if the task is reducible to pure congruences, the extracted $U,C$ are minimal, and the full cost (violation detection, union-find, encoder, decoder, and verification) is under break-even against a capable AR with batching, caching, search, rollback, and reuse. Parallelism is not free. 
- **Verdict:** **Explicitly discard.** No credible, specified neural backbone remains under the constraints given. We will not rename or propose a replacement at this time.
# Next backbone screen — 2026-10-23

Status: No endorsed architecture. Research objective remains unresolved.

Three external CLI consultations were requested, without Codex subagents: Agy Gemini 3.8 Flash High, Agy Claude Opus 4.6 Thinking, and OpenCode Nemotron 3 Ultra Free. Provider labels are selected identifiers, not independent backend attestations. Gemini browser connection timed out; no prompt was submitted through it. User will submit Argon and Fable prompts directly.

## OpenCode Nemotron
Returned a complete transport/measure-state proposal. Rejected before endorsement:
- Native core is an energy/proximal solver, already outside requested scope.
- Moving particle locations require mapping back to vocabulary; decoding is not zero-cost. A fixed dense assignment also incurs computation. K particles cannot simply become a full vocabulary distribution by reading K weights.
- KL(atomic measure || continuous Gaussian reference) is infinite as written, because absolute continuity fails. No smoothing was specified.
- Convex mixing with an input delta is not generally a Bayesian posterior update.
- An unconstrained MLP potential does not establish convexity of joint JKO optimization over weights and locations.
- AR need not use full vocabulary softmax; hierarchical output distributions are established. Primary source: https://proceedings.mlr.press/r5/morin05a.html
- The claimed exhaustive impossibility of other geometries is unsupported.

## Agy Flash
CLI returned partial response at 240-second timeout. Its status SUCCESS does not make this a complete answer. Proposed max-plus trellis automaton is an established mechanism, not a survivor. Its claimed impossibility theorem is unsupported: no model class, precision assumptions, and valid general lower bound were established. Do not credit a proof that the design space is empty.

## Agy Opus
First call timed out without a final response. A 60-second continuation recovered a final response (stored separately). No complete candidate was endorsed by that response. Its lead, learned graph rewriting, overlaps excluded local rewriting/interaction mechanisms. Its blanket claim that GNN topology is fixed ignores dynamic GNNs. Parallel updates do not by themselves reduce total FLOPs.
Its statement that cached Transformer AR has O(1) marginal per-token cost in context length is incorrect: ordinary full-attention decoding still attends over the growing cache. KV caching avoids re-encoding old tokens, not that attention cost. Conversely AR does not have to spell out every logical dependency as a text token.

## Screening principle
Known arithmetic or membership in a generic RNN family does not alone eliminate architectural novelty. Require a specific state/transition arrangement, a precise difference versus the closest concrete predecessors, complete costs, and a falsifiable task-specific advantage. No equal-compute win, new impossibility theorem, or novelty guarantee was established this round. No architecture was implemented or trained.

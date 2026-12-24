# Relational state in Telos Blueprints

Proposed experiment on the 24 GiB M5 Pro. Can a model answer questions about
moving objects by updating one relationship and reusing the others?

## Graph

Token IDs → embedding → scan over a shared step subgraph → linear vocabulary head.
Train each position to predict the next token. Start with single-token entities
and actions. Reset at episode boundaries. Scan starts from zero on each call.

The step receives the current embedding and a flat state. Reserve one part for
the unfinished sentence and the rest for a small table of learned bindings.
Use a learned key for (entity, relation) and a value for the target entity.
For a first test use normalized key k, table M and scalar sigmoid gate g.

    read = M k
    M_next = M + g (value - read) kᵀ

With g = 1 the same key retrieves the new value. Other keys change in proportion
to their overlap with k. Log interference as the number of bindings increases.
Use a second lookup to follow a containment chain. Keys, gates and values must
come from the prefix alone. Use the simulator only to generate text and score answers.

## Tests

- Put the coin in the box, then move the box to the shelf. Ask where the coin is.
  In a paired episode remove the coin to the desk before moving the box.
  Randomize names and hold out combinations. Score both answers jointly.
- Separately generate switch circuits with shared causes and direct links.
  Describe the wiring and initial state, then force a switch and ask for the
  downstream result. Include cases where observing and forcing differ.
- Change suffixes and check that earlier logits stay fixed. Compare against
  a plain recurrent state of equal size and a small causal Transformer.
  Use identical token streams, tokenizer and evaluation splits.
- Record held-out loss, paired accuracy, peak memory and synchronized training
  seconds including backward and optimizer work. Track FLOPs separately.
  The current scan loops in Python. Measure overhead before scaling.

The table update touches every entry. A successful binding test alone establishes
neither sparse execution nor general causal reasoning. The eventual target is
100× lower training cost at comparable quality on the same token budget.

# Backbone ideation outputs

Start with [CONSOLIDATED.md](CONSOLIDATED.md). It separates source identity, research leads, mathematical corrections and unfinished novelty claims.

Eight independent CLI sessions returned final text: four Agy (two Gemini 3.8 Flash High, two Claude Opus 4.6 Thinking recovered after initial timeout) and four OpenCode (GLM 5.3 Flash Free, Nemotron 3 Ultra Free, Beam Free, Big Pickle). Four subsequent correction turns in the same OpenCode sessions also completed. No training or model downloads were run.

- `*.prompt.txt`: exact dispatched prompts.
- `*.stdout`, `*.stderr`: raw CLI outputs and completion warnings.
- `*.md`: extracted model responses; not endorsed findings.
- `FABLE_EXCLUSIONS.md`, `ARGON_OVERLAP_FILTER.md`: source-diversity rules.
- `small_counterexamples.json`: exact small-matrix check refuting the nilpotent-update boundedness claim.
- `superseded/`: outputs from the initial pass before the Fable exclusion restart.

No genuine architectural novelty or equal-compute reasoning win has been established.

# Frozen demand-grown pilot — 2026-10-24

**Documentation and untrained graph accounting only. No model or training run.**

- [Experiment specification and plain-language explanation](EXPERIMENT_SPEC.md): DG-12-v1 architecture, diagnostic data, exact oracle, full cost ledger, controls and stopping rules.
- [Focused prior-art check](PRIOR_ART.md): established ingredients, closest dependency-aware acquisition work, remaining combination claim and limits.
- [Frozen configuration](FROZEN_CONFIG.json): explicit dependency arrays, dimensions, seeds and budgets.
- [Original architecture snapshot](ARCHITECTURE_SOURCE_SNAPSHOT.md): exact copy; historical status notes retained rather than rewritten.
- [Untrained accounting results](accounting_checks.json): all 1,024 root subsets at five tree capacities; no accuracy or physical compute results.
- [Reproducible accounting script](check_accounting.py): Python standard library, no ML imports or downloads.
- [SHA-256 manifest](MANIFEST.json): hashes of the above; excludes the manifest itself.

Current caution: sparse root requests can activate large dependency closures. At capacities 128/256 only one non-base subset fits in half the eager internal-feature work; at 512 none does. This weakens the low-budget routing premise before training. It does not establish accuracy, exact-match prior art, or an AR comparison.

Next work, separately authorized: implement the frozen evaluator/generator, freeze code and cost-counter hashes, and pass Stage-0 correctness checks. No training is initiated by this packet.

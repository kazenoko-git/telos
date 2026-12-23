# AR mainline decision and COROSred archive — 2026-10-23

## Decision

By explicit research-owner decision, AR is the Telos mainline. COROSred is archived as an inactive research direction. Do not schedule further COROSred training, ablations, repair experiments, evaluations, or other compute unless the owner explicitly reopens it. Preserve code, checkpoints, raw evaluation reports, and negative results for reproducibility. Archiving does not mean deleting these artifacts or proving every possible hybrid approach fails.

## Experiment and provenance

Three final checkpoints from the two Kaggle notebook jobs were downloaded from `Kazenowoko/telos` at revision `5e66759c508891cbd9d9004c924e5d99315cec4a`: AR 50M, AR 100M and unified COROSred 50M, with run suffix `r50_tpu_v5e8_seed42_cad1_v120_20261021`. Downloaded final checkpoints were checked against remote size and LFS SHA256. Exact paths/revision are in `tpu_completed_2026-10-23/download_manifest.json`; training configuration, logs, dataset provenance and worker-rank records are preserved beside each local checkpoint.

Training used telos-ml 1.2.0, TPU v5e-8, batch 48 per worker, eight workers, accumulation 1, effective batch 384, sequence length 512, seed 42 and all cadence settings 1. Nominal token budgets were 2.5B for 50M and 5B for 100M. These are nominal size/ratio labels; explicit architectures determine actual parameter counts. COROSred used unified training, causal ratio 0.65, mask probability 0.20, alpha-min 0.6, beta-max 0.35 and hold fraction 0.20.

Local evaluations used the native PyTorch backend on CPU, greedy decoding and a 3-second execution sandbox timeout. Commands and progress are preserved in `tpu_completed_2026-10-23/run.py`, `resume.py` and their logs. Evaluation was paused; the suspended processes later exited. Completed reports were retained, and only unfinished COROSred private-unseen/probe/anti-cheat jobs were restarted. All requested reports completed successfully. Historical H100 results are not recomputed or used as a controlled backend comparison here.

## Functional results

| Model | HumanEval /164 | No hint /512 | Hint /512 |
|---|---:|---:|---:|
| ar_50m | 4 | 10 (1.95%) | 16 (3.12%) |
| ar_100m | 4 | 7 (1.37%) | 18 (3.52%) |
| corosred_50m | 3 | 6 (1.17%) | 9 (1.76%) |

Hint and no-hint are separate 512-task tracks; they must not be combined into one 512-task score. These small pass counts do not establish statistical significance or broad superiority across tasks/seeds.

## Contextual probes

| Model | Mode | Count | Top-1 % | Top-5 % | Mean CE |
|---|---|---:|---:|---:|---:|
| ar_50m | causal | 864 | 40.51 | 59.14 | 3.59 |
| ar_50m | infill | 0 | None | None | None |
| ar_100m | causal | 864 | 43.63 | 61.11 | 3.44 |
| ar_100m | infill | 0 | None | None | None |
| corosred_50m | causal | 864 | 39.35 | 59.38 | 3.68 |
| corosred_50m | infill | 1000 | 47.6 | 67.5 | 2.73 |

AR infill is not applicable, not a zero score. The causal suite contains 864 eligible probes, while COROSred infill contains 1,000. At 50M, causal Top-1 confidence intervals overlap (AR 37.50–43.75%, COROSred 36.23–42.71%).

## Repetition diagnostics on private-unseen

Each row describes one full 512-task track. Percentages are detector outputs, not human-labelled failure rates.

| Model | Track | Mean tokens | Rep-2 % | Rep-3 % | Rep-4 % | Repeated lines % | Consecutive duplicates % | Flagged loops % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ar_50m | no_hint | 60.4 | 29.6 | 22.3 | 19.7 | 13.2 | 5.9 | 62.3 |
| ar_50m | hint | 75.4 | 37.4 | 30.5 | 27.2 | 19.4 | 6.4 | 55.1 |
| ar_100m | no_hint | 66.5 | 31.1 | 23.0 | 18.8 | 10.1 | 2.1 | 57.8 |
| ar_100m | hint | 74.6 | 34.8 | 26.6 | 22.1 | 12.5 | 3.3 | 57.8 |
| corosred_50m | no_hint | 75.0 | 42.2 | 35.5 | 32.2 | 25.1 | 11.3 | 57.8 |
| corosred_50m | hint | 90.2 | 49.5 | 42.8 | 38.7 | 28.2 | 11.9 | 52.9 |

COROSred completions were longer and had substantially greater n-gram and line repetition. Its loop detector percentage was slightly lower than 50M AR; that metric should not be conflated with the other repetition measures.

## Anti-cheat results and limitations

AR reports `not_applicable`: causal-only models cannot perform this bidirectional suffix-conditioning test. COROSred was not flagged as a suspected cheater. The evaluator used 200 probes per requested span setting despite the requested 1,000 probes.

| Requested span | Exact match % | Token accuracy % | Suffix copy % | Prefix copy % |
|---|---:|---:|---:|---:|
| span_1 | 11.0 | 11.0 | 1.0 | 0.0 |
| span_2 | 11.0 | 11.25 | 1.0 | 0.0 |
| span_4 | 11.0 | 11.25 | 1.0 | 0.0 |
| span_8 | 11.0 | 11.25 | 1.0 | 0.0 |

Requested spans are truncated to available target-token lengths. Similar results for spans 2/4/8 therefore do not prove genuine multi-token span performance or rule out every shortcut. Do not interpret suffix-copy percentage as a direct measure of how much masked diffusion was trained.

## Interpretation

For this seed and recipe, 50M AR achieved more functional passes than 50M COROSred on HumanEval and both private-unseen tracks, with lower n-gram and line repetition. Causal probes were broadly similar. COROSred demonstrated infilling capability, but this run did not demonstrate a practical benefit sufficient to offset its generation tradeoffs and research compute cost. This supports the owner's resource-allocation decision to archive the implementation; it does not establish a universal impossibility result.

## Evidence index

All twelve raw reports remain in `research/tpu_completed_2026-10-23/` under `<model>_<suite>_<mode>.json`, alongside evaluation logs. `comparison_summary.json` contains extracted values; `evaluation_evidence_manifest.json` records the SHA256 of each raw report. Large checkpoint files remain local and on HF; preserve them outside ordinary source-control commits. No new model computation was started to write this decision.

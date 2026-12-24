# Kaggle notebook audit — 2026-10-21 (telos-ml 1.2.0)

Both notebooks target the published PyPI wheel `telos-ml==1.2.0`, SHA256 `544ecac5fdbf3d1441fb975b61cee0b2f291e03441060430fc822ee501c8647d`. The installed trainer/CLI source is verified against the wheel digests in `audit_summary.json` before any launch. 1.2.0 includes the TPU rank fix; its CLI still silently falls back to one core on `xmp.spawn` errors, so the notebook patches that exact message into a fail-fast exception and clears stale bytecode.

## Verified

- Actual 1.2.0 wheel argparse/config execution for AR 50M, AR 100M and unified COROSred 50M. Resolved outputs are in `verified_resolved_configs.json`.
- Batch 48, accumulation 1, eight devices, effective batch 384, BF16 precision, seed 42; each cadence setting is 1.
- 50M: width 512 × 14 layers, 8 heads; 12,716 updates for 2.5B nominal tokens. AR 100M: width 768 × 14 layers, 12 heads; 25,432 updates for 5B nominal tokens. The model labels are nominal parameter targets.
- Five real wheel rank regression tests passed. They simulate XLA rank identity and verify disjoint input slices, failed rank lookup and invalid ranks; they do not execute TPU kernels.
- Actual wheel spawn forwarding was checked for all three configurations. Simulated spawn failure raises rather than falling back to one core.
- Ten offline pipeline cases across both notebooks: success, transient upload retry, training failure, missing worker rank, and remote LFS hash mismatch. Failure cases kept the local final checkpoint and prevented the next AR model from starting.
- Four dataset-cell cases: correct/corrupt hash for each notebook, with both metadata sidecar names checked. Live HF metadata confirms the pinned corpus is 10,005,585,546 bytes with SHA256 `3941fb8594155c1049feff0e3f2be3415aa05de86905f649a43f2ab7e6bb7ebe`.
- Notebook Python and embedded preflight scripts compile.

## Before launching

Select **TPU v5e-8**, enable **Internet**, and enable the existing **HF_TOKEN** secret with write access to `Kazenowoko/telos`. Before downloading data or training, each notebook checks the package/configuration, launches eight lightweight XLA workers in a separate process, verifies ranks 0–7 and one master, and checks HF authentication/write access. The corpus is pinned and hash checked. Checkpoints are saved every 4,000 updates and at completion. AR runs 50M, uploads and verifies it, frees its checkpoint directory, then starts 100M. Logs and runtime/data/config manifests are uploaded and retained locally. Checkpoint cleanup happens only after remote paths, sizes and available LFS SHA256 values are verified.

No physical TPU run was performed during this audit. The new eight-worker check will run on Kaggle before the long jobs start; actual throughput and completion inside the nine-hour session remain hardware/network dependent. No Kaggle notebook version was submitted during this audit.

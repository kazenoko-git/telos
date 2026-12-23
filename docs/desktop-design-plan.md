# Télos Desktop design plan

Written 2026-12-23 after a live review of the installed build (commit `805a814a`) at 1200 × 800, plus a comparison with Unsloth Studio v0.1.934-beta. This plan supersedes the priorities in [gemini-4-neon-desktop.md](gemini-4-neon-desktop.md); that brief's quality bar and proof requirements still apply.

## The problem in one sentence

Each workspace is a form around one CLI command, and the app forgets what it produced, so every step starts from a pasted path and every result disappears after the next click.

The Paper theme, typography and browser-style tabs are not the problem and stay as they are.

## What the review found

| # | Finding | Evidence | Cause in code |
| --- | --- | --- | --- |
| 1 | Hardware estimate ignores the open blueprint. | Header named "Causal Transformer (Top-k MoE) · 9 blocks" but estimated 49,166,848 parameters. The real run had 95,780 trainable weights. | `hardwarePanel()` seeds "Target parameters" with `50M` and "Use benchmark size" reads `task-input-params` (`desktop/public/research.js`). |
| 2 | Research → Live misses Blueprint runs. | Training finished in 0.64 s while Live still showed "Waiting for a run". | `livePanel()` only reads `research_log` and `tool_status`; `run_blueprint` jobs are not registered there. |
| 3 | Run results are squeezed under the graph and then lost. | Loss chart and Run details open in the dock below the canvas, cutting the graph to about 350 px. The chart has no axes. Nothing lists past runs. | `blueprint-runner.js` renders results into `#blueprint-training-result`; there is no run record. |
| 4 | Blueprint training starts with no preview. | Train began immediately: "Training from random weights…". | Blueprint dock has no counterpart to Training's Run preview. |
| 5 | Research crowds Blueprints. | Title truncates to "Causal Tra…", subtitle to "9 operators · 1 input …". Graph view packs nodes in a left column and the zoom toolbar overlaps nodes. | Fixed three-column layout in `studio.css` / `interface.css`; graph layout does not use available width. |
| 6 | Research → Ask has no composer until a provider loads. | Panel shows "Connect your assistant" with nowhere to type. | `assistant.js` renders a setup prompt instead of `conversationView()` until a model ID is chosen. |
| 7 | Paths instead of choices. | Generate, Evaluation and Training ask for pasted checkpoint, model and `.bin` paths. | Fields are free text in `tools.js`; no shared artifact index. |
| 8 | Duplicated and cluttered account surfaces. | Endpoints' sign-in panel repeats inside Accounts. Each provider row has four buttons and "Not checked". | `hosting.js`, `connections.js`. |
| 9 | Blueprint editing friction. | Residual wiring is set through dropdowns; `64` repeats in five blocks; 3D convolutions top the palette for a transformer; two clay primaries ("Check graph", "Train"). | `studio.js`, `blocks.js`. |

Not yet verified: dark mode and the smallest window size. Both need foreground control of the app.

## What Unsloth Studio does better

It is not stronger at what Télos does: it has no architecture editor, no from-scratch pretraining and no diffusion objectives. Its lead is structure: a Library and Model hub, a Train page split into **Configure / Current Run / History**, and recent items on the home screen. Télos should match that structure and keep its own engine and identity.

## Plan

Phases are ordered by how much they fix per change. Each phase ends with captures of the affected workspaces in the native window, as the earlier brief requires.

### Phase 1 — Make the context real (small, high-trust fixes)

1. **Hardware uses what is open.** When a Blueprint is active, fill Target parameters, context and vocabulary from its report (`report.parameters`, input shape). On Training, use the form's model size. Label the source ("From Causal Transformer · 95,780 parameters"). Keep manual override.
2. **Live sees every job.** Register `run_blueprint` jobs in the same status channel as `start_tool`, or have Live subscribe to both. Show the last finished run instead of "Waiting for a run".
3. **Ask always shows a composer.** Disable it with a one-line reason until a provider is ready, instead of hiding it.

Done when: estimating on the MoE blueprint reports about 96k parameters, and a Blueprint run appears in Live while running and after finishing.

**Status: done 2026-12-23.** The dense-transformer estimator cannot model custom graphs and rejects models under about 1M parameters, so Blueprints now show memory measured during Train instead (weights, gradients, optimizer state and the largest update's saved activations; Python overhead excluded). Training-form estimates follow the form's size, context and batch.

### Phase 2 — Runs are kept

1. **Run record.** Every job (Blueprint train/run, pretrain, post-train, eval, bench) writes a small record: kind, source tab, config summary, start/end, status, metrics series, output paths. Store it in the workspace under Application Support.
2. **Run page.** One view per run: loss chart with step and loss axes, throughput, budget, Stop while running, details, checkpoint, and "Open in Generate / Evaluate".
3. **Where runs appear.** Training gains **Configure / Current run / History**. Blueprints shows a compact "Last run" summary with a link to the run page instead of expanding results under the canvas.
4. **Preview before start.** Blueprint Train shows the same Run preview as Training (steps, data, device, estimated time) and starts from there.

Done when: a finished run can be reopened after switching tabs and restarting the app, and the canvas height no longer changes when a run finishes.

**Status: done 2026-12-23.** Runs got their own **Runs** tab instead of Training segments. Records are JSON files in `Workspace/.telos/runs/`; Generate and Serve are not recorded. Blueprints show one "Last run" line with **Open run**, and a preview line above it (updates, data, optimizer, batch, device, time estimated from the last finished run of that blueprint, startup excluded). Not checked yet: dark mode, narrow windows, and a full pretrain or post-train run with a checkpoint.

### Phase 3 — A library of what you made

1. **Artifact index** of datasets, token files, blueprints, checkpoints and evaluation reports, built from run records plus a scan of the workspace.
2. **Pickers instead of paths.** Generate, Serve, Evaluation and Training choose from the index first and keep Browse and paste as fallbacks.
3. **Library workspace** that can be opened as a tab: recent items, filters by kind, and actions that open the item in the right tab.
4. **Useful empty states.** Generate and Evaluation show recent checkpoints and past results instead of blank space.

Done when: going from a finished training run to generating and evaluating with its checkpoint takes no typed path.

**Status: done 2026-12-23.** Checked in the app: Library → Prepare tokens on `train.txt` → Train with these tokens → a 200-step next-token run → Generate and Evaluate from the Recent row, with no typed path. The Library scans the workspace and links each item to the run that made it. Practice checkpoints (random tokens, no tokenizer) and diffusion checkpoints are labelled, and Generate and Serve are not offered for them. Training's old "Choose from workspace…" list was removed, replaced by the Recent row. Two engine bugs were fixed along the way: evaluating a local checkpoint passed a Hugging Face `revision` it could not accept, and pretraining's checkpoint line was not recognized.

### Phase 3b — Evaluation as a lab bench

Evaluation is still one model, one suite and a case limit over `telos eval`, and a finished run shows "Finished" with no score. A lab comparing models (Artificial Analysis, or anyone choosing between checkpoints) needs a matrix, controlled settings and readable results. The engine already does more than the form shows: `--models` takes several models and writes one combined report, it reaches OpenAI-compatible and Gemini endpoints, and it has temperature, output length, thinking, prompt template, case IDs, resume and an HTML report.

1. **Contenders, not a model field.** Add several models to one evaluation: local checkpoints from the Library, saved endpoints from Endpoints and Accounts, and Hugging Face IDs. Each shows where it runs (this Mac, an API) and whether it is ready.
2. **A suite set, not a suite.** Choose several suites (and document tracks) in one go. Desktop queues one engine call per suite when the engine takes only one.
3. **Shared, visible settings.** Temperature, output length, thinking, prompt template, case limit or fixed case IDs, repeats, all applied to every contender and saved with the run, so a comparison is fair and can be repeated.
4. **A leaderboard result.** Models × suites score table with case counts, then per-case drill-down showing each model's answer side by side with the reference and the grade. Where the backend reports them, add latency, tokens and cost per model.
5. **History and export.** Compare against earlier evaluations from Runs, rerun the same setup with one click, and export JSON, CSV and the engine's HTML report.
6. **Past results as the empty state.** Before a run, Evaluation shows the latest leaderboard rather than a blank panel.

To check first: whether one engine call can take several suites, what per-case and timing data the report holds (`tracks`, `fingerprint`, `manifest`), and how endpoint keys from Accounts reach `--api-key`.

Done when: three contenders (a local checkpoint, a hosted endpoint, a Hugging Face model) are scored on two suites in one setup, the result is a readable table with per-case answers, and the same setup can be rerun later from Runs.

### Phase 4 — Blueprints, the editor nobody else has

1. **Graph keeps its space.** At 1200 px with Research open the canvas gets at least half the window. Title and subtitle never truncate at the default size; secondary actions move to the overflow menu; the zoom toolbar never covers nodes.
2. **Layout uses the width.** Branches and residual paths spread horizontally; Fit centers the graph.
3. **Visible wiring in Blocks view.** Show skip connections as a side rail, and let users wire by dragging as well as by dropdown.
4. **Shared dimensions.** Named variables such as `d_model` and `n_heads` that blocks reference; changing one updates every block.
5. **Palette by relevance.** Order by the current architecture, recent use and search; collapse to a rail when space is short.
6. **One primary action.** "Check graph" becomes secondary; Train stays the single clay button.

### Phase 5 — Setup screens and polish

1. **Merge account surfaces.** Endpoints keeps endpoint management; sign-in lives in Accounts only.
2. **Provider rows.** Check status automatically on open, show a status dot, and keep one main action per row with the rest in a menu.
3. **Training form.** Merge "Train on" and "Hardware" into one choice of where to run. Rename "Language model" to "Pretrain". Show time, memory and cost estimates inline. Keep the Start button visible at 1200 × 800.
4. **Evaluation.** Describe each suite (what it tests, case count) and move the results filename into advanced options.
5. **Generate.** Prompt and response side by side, with history.
6. **Verify dark mode, compact density and the smallest window** for every workspace.

## Out of scope

Backend and CLI contracts, new dependencies, local assistant inference, the website and the TUI. Competitive benchmarks and external-model fine-tuning are separate tracks.

## Working rules

Plain JavaScript and CSS, as today. Fix conflicting rules at their source rather than adding override layers. Small commits with `fix:`, `add:` or `docs:`. Verify each phase in the native window with an isolated profile and no private credentials.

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

## Re-plan after Phase 3 (2026-12-23)

Phases 1–3 made the app remember what it did. They did not change what each tab *is*: a form over one CLI command. Each form shows 4–12 of the 11–64 options its command takes, every run starts without checking its inputs, and nothing helps compare, inspect or decide. A lab like Artificial Analysis could open Evaluation and score one model on one suite, and that is all.

| Tab | Desktop fields | Engine options | What is missing beyond the options |
|---|---|---|---|
| Training · Pretrain | 12 | 64 (`telos pretrain`) | Tokenizer choice, model geometry, learning-rate schedule, resume, seed, starting checkpoint, samples while training |
| Training · Fine-tune | 7 | 44 (`telos posttrain`) | Learning rate, LoRA rank/alpha/targets, max length, DPO beta, GRPO reward, distillation teacher, resume; no data check, no before/after comparison |
| Generate | 4 | 21 (`telos generate`) | Temperature, top-k/p, seed, stop, context length; no chat, no history, no side-by-side models |
| Serve | 5 | 20 (`telos serve`) | API key, chat template, context length, request limits; no test request or client snippet |
| Evaluation | 5 | 31 (`telos eval`) | Several models in one run (the engine already takes `--models`), endpoints, temperature, output length, thinking, case IDs, resume; the result says "Finished" with no score |
| Datasets | 5 | 14 (`telos dataprep`) | Split, tokenizer training, vocab size; no preview, format detection or validation |
| Benchmarks | 4 | 11 (`telos bench`) | Batch, accumulation, context length, autotune; no comparison between machines or runs |

**Principle: the CLI is the floor, not the ceiling.** Every workspace follows *Prepare → Check → Run → Review → Next*. Desktop adds what a terminal cannot: previews, checks before anything starts, recommendations, live samples, side-by-side comparison and history.

Two failures found today show why checking first matters. Generating from a practice checkpoint died on a tokenizer mismatch, and evaluating a local checkpoint crashed in the engine. Both surfaced only after Python started, as a traceback.

### Phase 4 — Every option, checked before it runs

The foundation for every later phase.

1. **Forms from the engine.** Export each command's parser (name, type, default, choices, help) into the Desktop tool specs. Each tab keeps its short curated form and adds **All options**, grouped and searchable, with the CLI's help text. A test fails if a spec falls behind its parser, so the app can no longer lag the CLI.
2. **Preflight for every run.** Before a job starts: inputs exist; the tokenizer matches the checkpoint's vocabulary; the checkpoint fits the tool (next-token for Generate and Serve); the JSONL fields match the chosen method; memory, time and disk space are enough. A failed check names the field and the fix, instead of a traceback.
3. **Saved setups.** Save any form as a named setup, start from one, and rerun a past run's exact settings from Runs.

### Phase 5 — Data you can see

1. **Preview and detect.** Show sample rows for any file or Hugging Face dataset, and detect its shape: plain text, chat messages, prompt/response, preference pairs.
2. **Validate for the job.** Check rows against the chosen method (SFT, DPO, GRPO, distillation). Count empty, duplicate and too-long rows, with a token-length histogram against the context length.
3. **Split and tokenize.** Held-out split, and tokenizer training or reuse (`--train-tokenizer` and `--vocab-size` exist). The Library records which tokenizer goes with which data.

### Phase 6 — Training as a guided workflow

Aimed at Unsloth Studio and Axolotl.

1. **Fine-tune:** choose a base model (Library checkpoints first) → data from Phase 5 → method cards that say what each method needs → recommended defaults by model size, with every option a click away → preflight → start.
2. **While it runs:** training and held-out loss, sample outputs from a fixed prompt set at each save, Stop and Resume (`--resume` and `--save-every` exist).
3. **After:** base and tuned model side by side on the same prompts, a one-click evaluation of the difference, then Serve or export.
4. **Pretraining gets the same:** tokenizer step, model geometry, samples during training, resume, and runs compared on one chart.

### Phase 7 — Evaluation as a lab bench

1. **Contenders, not a model field.** Several models in one evaluation: Library checkpoints, saved endpoints from Endpoints and Accounts, and Hugging Face IDs. Each shows where it runs and whether it is ready.
2. **A suite set, not a suite.** Several suites and document tracks at once, each described by what it tests and how many cases it has. Desktop queues one engine call per suite if the engine takes only one.
3. **Shared, visible settings.** Temperature, output length, thinking, prompt template, case limit or fixed case IDs, repeats, applied to every contender and saved with the run.
4. **A leaderboard result.** A models × suites score table with case counts, then per-case drill-down with each model's answer beside the reference and the grade. Latency, tokens and cost where the backend reports them.
5. **History and export.** Compare with earlier evaluations, rerun the same setup, and export JSON, CSV and the engine's HTML report.

Done when: a local checkpoint, a hosted endpoint and a Hugging Face model are scored on two suites in one setup, read as a table with per-case answers, and rerun later from Runs.

### Phase 8 — Playground and serving

1. **Generate becomes a playground:** chat with history and a system prompt, sampling controls, two or more models side by side on the same prompt, and saved prompt sets that fine-tuning samples and evaluation reuse.
2. **Serve:** API key, chat template, context length and limits; a test request panel; copyable `curl` and OpenAI-client snippets; a served endpoint becomes an Evaluation contender in one click.

### Phase 9 — Runs as experiment tracking

Select runs to compare: overlaid loss curves, a settings diff and a results diff. Tags and notes, rerun, archive.

### Phase 10 — Blueprints, the editor nobody else has

1. **Graph keeps its space.** At 1200 px with Research open the canvas gets at least half the window. Title and subtitle never truncate at the default size; secondary actions move to the overflow menu; the zoom toolbar never covers nodes.
2. **Layout uses the width.** Branches and residual paths spread horizontally; Fit centers the graph.
3. **Visible wiring in Blocks view.** Show skip connections as a side rail, and let users wire by dragging as well as by dropdown.
4. **Shared dimensions.** Named variables such as `d_model` and `n_heads` that blocks reference; changing one updates every block.
5. **Palette by relevance.** Order by the current architecture, recent use and search; collapse to a rail when space is short.
6. **One primary action.** "Check graph" becomes secondary; Train stays the single clay button.

### Phase 11 — Setup screens and polish

1. **Merge account surfaces.** Endpoints keeps endpoint management; sign-in lives in Accounts only.
2. **Provider rows.** Check status automatically on open, show a status dot, and keep one main action per row with the rest in a menu.
3. **Training form.** Merge "Train on" and "Hardware" into one choice of where to run, and rename "Language model" to "Pretrain".
4. **Verify dark mode, compact density and the smallest window** for every workspace.

### To check before each phase

- Phase 4: whether every parser can be imported without loading torch, so the export stays fast.
- Phase 5: what formats `telos posttrain` already detects, so Desktop validates the same way the engine reads.
- Phase 6: whether `telos posttrain` can start from a Hugging Face base model or only from a Télos checkpoint.
- Phase 7: whether one `telos eval` call takes several suites, and what timing and per-case data the report holds.
- Competitor notes come from the earlier live review of Unsloth Studio; Axolotl and the others have not been rechecked.

## Out of scope

New dependencies, local assistant inference, the website and the TUI. Competitive benchmarks are a separate track. The engine and CLI change only where a phase needs it (parser export, preflight, data inspection), each change with tests, and the CLI stays usable on its own.

## Working rules

Plain JavaScript and CSS, as today. Fix conflicting rules at their source rather than adding override layers. Small commits with `fix:`, `add:` or `docs:`. Verify each phase in the native window with an isolated profile and no private credentials.

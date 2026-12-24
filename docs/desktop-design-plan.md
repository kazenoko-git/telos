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

## Re-plan: Télos Desktop should feel like Scratch (2026-12-23)

**North star.** Someone who has never trained a model, a child even, can build an architecture, train it and see it work, without asking an AI assistant for help. People ask Claude or Astra to design architectures because doing it themselves is complicated. Desktop should make that unnecessary.

**The four rules,** which apply to every screen and not just Blueprints:

1. **Elegant.** Look at any item and everything you need is there, and nothing else.
2. **Every icon matches** what it stands for, in one visual language.
3. **Fluid.** Nothing jumps, flickers or waits without saying why.
4. **No friction.** Every step that can be removed is removed. Every choice the app can make well, it makes.

**What Scratch and Teachable Machine do that we do not.** (From what I know of them, not re-researched.) Scratch blocks only fit where they are valid, so a syntax error cannot happen. Their color and shape show the category and what fits. Clicking a block runs it at once. Teachable Machine puts the whole job on one page: gather, train, preview, with the result live. Both have a low floor (start in seconds) and a high ceiling (power is there when you look for it). Neither shows a file path, a log or a stack trace.

### What breaks the rules today

Found during Phases 1–3, in the app and the code.

| Rule | Where | What happens |
|---|---|---|
| Icons | Blueprint blocks | 82 blocks use text glyphs: 34 letters ("Wx", "th", "sm"), 39 math symbols. 9 fall back to a generic ◇. GRU and Until share ↻; Unsqueeze and Clamp share []. |
| Icons | Whole app | Three icon systems: line-drawn tab icons, a second button set that quietly falls back to an arrow for unknown names, and text glyphs for blocks. |
| Friction | Blueprints | Blocks connect by picking an input from a dropdown, not by snapping together. Wrong connections are possible and found only by "Check graph". |
| Friction | Every form | File paths in text boxes, such as `/Users/…/Library/Application Support/Telos Desktop/Workspace/checkpoints/ar`. Recent picks help, but the path is still the main control. |
| Friction | Defaults | Training defaults to Masked diffusion, which Generate cannot use. Practice data makes checkpoints that nothing can prompt. The automatic checkpoint folder overwrote an earlier model without asking. |
| Friction | Failures | Problems appear only after a job starts, as "Run failed. Open Details" over a Python traceback (tokenizer mismatch, adapter crash). |
| Elegant | Results | A finished evaluation says "Finished. Open Details to inspect the output", with no score. |
| Elegant | Tabs | Library actions open a new tab every time, so the strip fills with "Generate (2)" and "Training (2)" and scrolls under the pointer. |
| Friction | Datasets | Using Hugging Face data means: find it on the website, copy its ID, accept any terms there, paste the ID back, guess the text column ("Text field: content"), name an output file that must not exist yet, and paste a tokenizer path. If the text is in another column, the engine silently writes empty text. |
| Elegant | Words | "Text field: content", "Case limit", "Results JSON: evaluation.json", "CSV with labels last" ask beginners for engine details. |
| Elegant | Blueprints | "Check graph" is a second clay button competing with Train. Research crowds the canvas. Account screens are duplicated. |

### Design rules that follow

- **One screen, one job, one primary action.** Everything else is secondary or one step away.
- **Choose things, never type paths.** Models, data and results are picked by name, with a preview. Paths live behind a "Show in Finder" or "Copy path" action.
- **Impossible is unbuildable.** If a combination cannot work (a block whose shape does not fit, a diffusion model in Generate, data in the wrong format for a method), the app does not offer it, and says why when you look.
- **Every change shows its effect at once:** shapes, parameter count and a sample output, without pressing Run.
- **Defaults that work end to end.** The first thing anyone tries succeeds, from building through training to generating.
- **Plain words first.** Engine terms appear in a tooltip or under "More", never as a field label.
- **Low floor, high ceiling.** All engine options stay reachable through the block inspector or "More", never on the first screen.
- **One icon language,** one motion style, and no layout jumps when content changes.

### Phase 4 — Design foundation, for the whole app

**Done (2026-12-23).** `desktop/public/icons.js` holds every icon: 82 blocks, 12 workspaces and the actions, all 24 × 24 line drawings. Activations draw their curves, norms a bell curve over what they normalise, and shape blocks the rearrangement they make. `tests/test_desktop_icons.py` fails if a block has no icon, two blocks share one, or the app asks for one that does not exist. The page has no hand-drawn SVGs or text symbols left. Links reuse a workspace's tab unless its job is running. Settings use plain words, with the engine flag on hover. Each screen has one clay button. Panels, menus and dialogs slide or fade in using transform and opacity only.

Left for later phases: the tab strip still scrolls when tabs overflow; panels close without motion; long jobs still need progress in place of a bare spinner (Phase 6, ready checks and results on screen).

1. **One icon set.** Draw every block, tab and action in the tab icons' line style. A test checks that every operator and action has its own icon, and that no two share one.
2. **One button and icon component** with no silent fallbacks. A missing icon fails a test, not the user's eye.
3. **Plain-language pass** on every label, placeholder and status, with engine names kept as secondary text.
4. **Primary-action audit:** one clay button per screen.
5. **Motion and layout rules.** Results open in place without moving what you are looking at; panels slide instead of popping; long work shows progress, never a bare spinner.
6. **Tabs that reuse.** Opening something that is already open goes to its tab, and the strip never scrolls under the pointer.

### Phase 5 — Blueprints like Scratch

**Progress (2026-12-23): items 1–3 done.** After each edit, the app quietly builds the model on example data (about half a second). Every block then shows its output shape, its own weights and its kind of data: tokens, vector, sequence, image or volume. The tab under a block takes the shape of the data it gives. A broken block shows the problem in place, in plain words, with a one-click fix for size mismatches, so "Check graph" now appears only for Python. Stack order is the wiring, so the input dropdowns are gone. Skip connections are chips you click or drag onto a source. Blocks declare the kinds they take (`ACCEPTS` in `telos/desktop_schema.py`, checked against all 18 examples by `tests/test_blueprint_data_kinds.py`). Drops and wiring that don't fit are refused with the reason and a suggested block. A dropped block is sized to what feeds it. Item 4 is done too: the chosen block runs one real training example through the model and shows what it made, as pictures for images (its first 8 feature maps), a heat map for sequences, bars for vectors, or text for tokens. The input sits beside it, with trained weights used when this Blueprint has a checkpoint (`telos/blueprint_peek.py`, the `peek` action). Item 5 is done: an empty canvas offers three starters (`telos/blueprint_starters.py`), Shape spotter, Tiny writer and Color namer. Each trains as soon as it opens, in 0.1–1.2 s, and the dock shows what it gets right on examples it never saw. Shapes now vary in place, size and colour, so a classifier can't pass by memorising four pictures. After an edit the predictions dim until the remix is trained. Item 6 is done, so Phase 5 is complete. The Graph view lays blocks out in centred layers: branches sit side by side, skips loop to the right, and long chains continue in whichever number of columns shows them largest. Fit keeps the zoom toolbar clear. Shared sizes (`"sizes"` in a Blueprint, `"$d_model"` in a setting, resolved by `apply_sizes` in `telos/blueprints.py`, input shapes and subgraphs included) let one number drive every block. The canvas lists them above the stack, tags each linked setting, and offers to share a number that repeats in three or more places. The palette opens with up to six blocks that fit after the chosen one, ranked by this model's own blocks, then kind, then recent use; blocks that don't fit are dimmed with the reason.

1. **Snap together.** Drag a block from the palette onto the stack and it snaps into place, wired to the block above. Skip connections are dragged from one block to another. The dropdown wiring goes.
2. **Shape and color show what fits.** Each block's edges and color show the kind of data it takes and gives (sequence, image, vector). A block that does not fit cannot be dropped, and hovering says why.
3. **Live shapes everywhere.** Every block shows its output shape and parameter count as you edit, so "Check graph" is not needed.
4. **Click a block to peek.** Run the graph up to that block on a sample and show its output: numbers, an image or text.
5. **Start from something that works.** Starter models (an image classifier, a tiny language model, a color namer) that train in seconds and show predictions on the same screen, then remix.
6. **The canvas keeps its space,** with layout that uses the width, shared dimensions such as `d_model`, and a palette ordered by relevance (from the previous plan's Blueprint phase).

### Phase 6 — No friction anywhere else

1. **Pickers, not paths,** in every tab: the Library becomes the picker, with name, kind, run and a preview.
2. **Defaults that work end to end.** A new checkpoint never overwrites an old one. Practice runs are clearly marked and never offered where they cannot work. The default objective is one that Generate can use.
3. **Ready checks instead of failures.** Each run shows "Ready" or "Needs: …" before Start, in plain words, so no Python traceback reaches the screen in normal use.
4. **Results on the screen.** Scores, samples and charts in the result panel. The log is for experts, behind Details.

Phase 6 is done. Path fields are Library pickers: each item shows its name, kind, the run that made it and a preview (a model's layers and training steps, a token file's count, the first line of text). Items that cannot do the job are listed apart with the reason, and Browse or a typed path stay one click away. A blank output field gets a fresh name from the engine (`data/tiny-shakespeare.bin`, `checkpoints/ar-12m-2`, `results/document512-ar.json`), printed as a `Saving … to` line that the app reads, so no run replaces an earlier one. New language models default to next-token prediction, which Generate can use, and practice runs are named as such. Beside every Start button a line says "Ready" or what is still needed (a missing field, nothing saved at a path, a practice model where text is needed), each part a jump to its field; Start stays off until it is ready. A failed run is explained in plain words, and the traceback stays in Details. Evaluation shows its score, why answers were not marked right, a bar per category and some of the model's answers, read from the scores file.

### Phase 7 — Every job as a guided flow

Each flow follows the same rules, with power kept one step away.

1. **Data you can see:**
   - **Find data inside the app.** Search Hugging Face from Datasets, with starter datasets (Shakespeare, simple stories, code) one click away. Public datasets need no account.
   - **Preview before using.** Sample rows, size, license and language, read from the Hub before anything downloads.
   - **The app works out the details.** It finds the text column itself (a choice appears only when it is unclear), names the output from the dataset, never overwrites, and adds the result to the Library.
   - **Gated datasets explain themselves.** A lock shows they need accepted terms; one button opens the page on Hugging Face and signs in through Accounts. Access is checked again on return, so the ID is never copied by hand.
   - **Tokenizer is a choice, not a path:** "Standard" (the default), "Train one on this data", or "Use one from the Library". A custom file is under More. A trained tokenizer is saved with its data, not into one shared file.
   - **Format and problems shown before training:** detected shape (plain text, chat, prompt/response, preference pairs), plus empty, duplicate and too-long rows.
   Item 1 is done. Datasets opens on Hugging Face: a search box, three starters (Shakespeare, simple stories, Python code) and, for a chosen dataset, a preview read before anything downloads (rows, size, license, language, detected format, the text column, three samples and any empty or repeated rows). `telos/desktop_hub.py` does the lookups with the standard library and needs no account. The text column and part are worked out, with a choice only when several columns hold text. Big datasets start at about 10M tokens. The tokenizer is Standard, Train one on this data (now trained on the dataset's own text, Hugging Face included, and saved beside its tokens) or A file. Gated datasets show a lock, open their page on Hugging Face and check again on return. Still to do: sign-in to Hugging Face from Accounts (today it reads a token saved by `hf auth login`) and a Library entry for tokenizers.
2. **Train and fine-tune:** choose a model → data → method → start, with samples while training and the before/after comparison.
   Item 2 is done. Fine-tune is four numbered steps: Start from (a Library model), Teach it with (a JSONL file, or examples written in the app and saved under data/), How it learns (four cards in plain words; the ones the examples cannot feed are greyed out with what they would need, and the best fit is marked) and How long. The examples are read as soon as they are chosen: count, a first example, and which methods they fit. `telos/desktop_finetune.py` answers the first three prompts before and after training, and the result panel shows them side by side with the answer each example asked for. The comparison uses greedy decoding and 48 new tokens, so it is the same on every run.
3. **Playground:** chat and models side by side, replacing the one-prompt Generate form.
   Item 3 is done. Generate became the Playground (saved Generate tabs open as Playground). It opens with the newest usable model already in place. One message box sends to up to three models, each answering in its own column as the text streams in, with tokens, time, speed and whether it hit the length limit. Each column is Chat (the whole conversation, in the model's chat template) or Continue text (the model carries on what you wrote), picked from the model and switchable. Creativity and reply length are shared. `telos/desktop_playground.py` is one Python worker that keeps up to three models loaded and moves every open reply forward in turn; the app starts it on the first message and again if it stops. The Library's model actions say "Try it" and open the Playground.
4. **Evaluation:** several models × several suites, shared settings, a results table with each model's answer per case. Endpoints and Hugging Face models are contenders too.
   Item 4 is done. Evaluation is now Compare models, in three steps: Who answers (Library models one click each, or a Hugging Face model by name, or an OpenAI-compatible address with its model name), What they are asked (six bundled tests as cards: grade-school maths, science questions, science knowledge, Python functions, short Python tasks, reading documents) and How many questions (Quick 8, Careful 25, Thorough 100), with the total number of answers spelled out. While it runs, the panel shows which model is on which test and the scores so far. After, a table ranks the models by test and overall, and each question shows what was wanted and every model's answer, marked right or not, filtered to where they differ. `telos/desktop_eval.py` runs every pair with the same settings and keeps one results file. Along the way the engine now keeps each task's prompt, answer and expected answer, and the app runs the questions themselves instead of probes. Not yet tried in the app: a Hugging Face model (it would download) and a live address.
5. **More options:** generated from each engine command's parser, grouped and searchable, and hidden until asked for. A test keeps them in step with the CLI.

   Item 5 is done, and with it Phase 7. Every form for an engine command (pretrain, fine-tune, prepare data, serve, benchmark, checks) ends with All options, closed until opened. It lists every flag of that command that the form does not show, read from the command's own parser (`telos/desktop_options.py` catches the parser just before it parses), so a new flag appears in the app on its own. Options are grouped (LoRA, reward training, distillation, model shape, learning rate, batches and memory, speed, hardware, saving, files, server), searchable by name or by what they do, and shown as on/off switches, lists or number boxes with the default as a hint. A changed option is marked, counted and can be reset, and each one is checked against its flag before a run. A test checks that every form field is a real flag of its command, so the forms and the CLI cannot drift apart.

### Phase 8 — Polish and comparison

Runs compared side by side (overlaid charts, the differences in settings and results). One Accounts screen. Provider status checks automatically. Every screen checked in dark mode, compact density and the smallest window.

Phase 8 is done.

- **Runs side by side:** each run in the list has a pick button. Two to four picked runs show overlaid loss and speed charts, one colour per run, then the results and settings that differ, with the rest folded under "The same in every run". The run on screen joins a comparison only when it is the same kind. Settings now also record All options changes, and model names instead of JSON.
- **Accounts:** one screen with every service and the Télos account. Each service checks its sign-in when the screen opens (about two seconds, all at once), says what it is for, shows a status dot in plain words (Signed in, Not signed in, Not installed) and offers only the action that fits. Coming back from signing in in Terminal checks again.
- **One More options panel:** each form's own optional fields and the engine's flags are now one panel instead of two.
- **Dark, compact, smallest window (780 × 570):** checked Runs, the comparison, Accounts, Evaluation, Benchmarks, Library, Datasets, Blueprints and Playground. Fixed along the way: the tab strip's arrows moved a few pixels per click (they now move a page), Runs put the chosen run below the whole list in a narrow window (the list is now a row of cards), a service check could stay on "Checking…" after Accounts redrew, a picked run lost its colour on hover, and option help repeated defaults.

### Order and why

The foundation (Phase 4) comes first because every later phase draws on its icons, words and motion. Blueprints (Phase 5) is next because it is the north star. Phases 6–8 apply the same rules to every other tab.

### To check before each phase

- Phase 4: whether one icon style can stay legible at 16 px for 80-plus blocks, and which existing outlines can be reused.
- Phase 5: whether the graph format can store snap order and skip links without changing saved Blueprints, and how fast a partial "peek" run is on CPU.
- Phase 7: which Hub endpoints give search, size, license and sample rows without an account, and how gated access is detected after the user accepts the terms. Whether accepting terms can only happen on the Hugging Face website (likely). What formats `telos posttrain` detects, whether it can start from a Hugging Face model, and whether `telos eval` takes several suites in one call.

## Re-plan: any model, any data, any test (2026-12-24)

After Phase 8 the review was: the screens still need polish; you cannot fine-tune a model like Qwen 3 0.6B; fine-tuning examples still cannot come from Hugging Face; and Evaluation is the same few classic benchmarks with extra steps, only for language models. How do you evaluate a time-series model, an image model, a video model or an audio model?

### What the engine already does that the app hides

- `telos posttrain` fine-tunes Qwen3, Qwen2, Llama, Mistral and Phi checkpoints with LoRA or QLoRA, on MLX and on PyTorch (`EXTERNAL_MLX_ARCHITECTURES`, `telos/models/hf_causal.py`). `telos download` fetches them. The app only offers models already in the workspace.
- 20 test suites ship in `evals/benchmarks`, and Evaluation shows 6. Missing: HumanEval in C#, Java, JavaScript, TypeScript and Rust; GPQA Diamond; competition maths; cybersecurity; tool use; React; held-out private suites; contextual probes.
- `telos eval` takes any OpenAI-compatible model and Hugging Face models, and has a perplexity mode. The app does not offer your own text or your own questions.
- Blueprints train image, audio, video, time-series, graph, point-cloud, volume and multimodal models (`telos/blueprint_runner.py`, `telos/blueprint_media.py`). None of them can be evaluated: they show a few predictions after training, and that is all.

### What is wrong on the four screens

Playground
- "Compare with another model" fills half the window all the time, so one conversation gets half the room.
- The message box has a heavy double outline when focused.
- An empty conversation is a large blank area with one line in the middle; nothing suggests what to try.
- Only workspace models can be added: no Hugging Face search.
- "New conversation" looks the same disabled as enabled.

Training (fine-tune)
- Start from: only workspace models, no Hugging Face. A list of "Can't be used here" practice runs takes more room than the usable models.
- Model and example details use a monospace font ("25 layers × 192 · 200 training steps") unlike the rest of the app.
- Teach it with: only a local JSONL file. The preview is raw JSON with escaped line breaks.
- The open picker lets the cards beneath show through at its lower edge.
- How long: a number of steps, with no idea of time, memory or whether it fits this computer.

Evaluation
- Six cards of classic benchmarks, and nothing else: no other bundled suites, no Hugging Face datasets as tests, no test of your own, no choice of how answers are graded.
- Only quality: no speed, time to first token or memory.
- Only language models.
- Model cards cut their details off with an ellipsis.
- Past results with the same name ("ar on Document 512" twice) cannot be told apart.

### Phase 9 — Polish the screens above

Every item in the list above that does not need new capability: Playground gives one model the whole width and offers "Compare" as a narrow column or a button; a quieter focus ring; suggested first messages; a clearly disabled "New conversation". Pickers say "3 practice runs hidden" in one line; details use the app's own font; examples read as "Q: What colour is the sky? → Blue."; pickers have a solid edge. How long shows the time it should take and whether it fits in memory, from the run's own estimate. Model cards wrap instead of cutting off; past results carry their models and score. **Done.** Playground: one conversation gets the width, "Compare with another model" opens a narrow chooser beside it, and an empty conversation offers four first messages. Text boxes show focus with their own edge and a soft glow. Pickers fold what cannot be used into one line ("3 practice runs hidden"), use the app's font, and show a training file's first example as "Q: … → …"; the menu's edge only showed through during its opening animation. How long says the time from the model's own last run and whether it fits in memory, with the check the Hugging Face list uses. Evaluation: model cards wrap, every model is offered (the rest behind Show more), the answers total counts only the questions a short test has, past results show their winner and score and open in place, and a Blueprint comparison's run details name what it was shown and how many examples each model got. Time comes from the whole last run, loading included, so it runs long for a longer fine-tune.

### Phase 10 — Start from any model

One model picker, the same in Training, Playground and Evaluation: **In your Library**, **From Hugging Face** and **A file**. Hugging Face search shows only models Télos can run or fine-tune here, each with its size, whether it fits this computer's memory, its licence and whether it is gated. Choosing one downloads it with progress into the workspace, and it then sits in the Library like a model you trained. The point is the option itself: today there is no way at all, anywhere in the app, to get a model from Hugging Face and fine-tune it. Qwen 3 0.6B is only the example of a model someone would want. The flow: search, see whether it fits, download, fine-tune with LoRA, chat with it before and after, and compare the two in Evaluation.

**Done (2026-12-24).** `telos/desktop_models.py` searches the Hub for models that write text, says why the others cannot be used (an unsupported family, no Safetensors, or a format such as AWQ or NVFP4), and estimates whether LoRA fits this computer's memory, falling back to 4-bit weights. Downloads run beside any task (`desktop/src-tauri/src/downloads.rs`), report progress from the Hub's own byte counts, land in `models/owner--name/` with a `telos-download.json` marker, and show in the Library as "from Hugging Face". The finder (`desktop/public/hub-models.js`) is in every model picker, Playground, Evaluation and the Library. Checked end to end with `trl-internal-testing/tiny-LlamaForCausalLM-3.2`: search, download, Library, and a 10-step LoRA fine-tune on MLX with replies before and after. That run found that MLX padded every batch to the model's whole context (131K tokens, a 512 GB buffer); batches now pad to the longest example.

### Phase 11 — Training data from anywhere

Teach it with offers **In your Library**, **From Hugging Face** and **Write examples**. A Hugging Face dataset is matched to what the chosen method needs (a prompt and an answer; a better and a worse answer; a prompt and a checkable answer; chat messages): Télos picks the columns it can, shows the match as readable example cards, and lets you change a column or how many rows to use. The result is saved as a JSONL file in the workspace, so the run can be repeated. The same for the language-model and Blueprint datasets that still only read local files.

**Fine-tuning part done (2026-12-24).** "Teach it with" has **From Hugging Face** beside **Write examples**. `telos/desktop_hub_examples.py` matches a dataset to the chosen method from the rows it actually holds: separate columns (Alpaca's instruction and input are joined), chat lists in either `role/content` or `from/value` form, preference pairs as conversations or as transcripts whose shared opening becomes the prompt, and GSM8K-style answers cut to the final number. The match shows as example cards with a column menu for each part, follows the method when it changes, and saves up to 5,000 rows to `data/<name>-<method>.jsonl`. Checked in the app with GSM8K (copy the answers, then reward the right answer: 1,000 examples saved and chosen) and UltraFeedback (better and worse answer). Training on that GSM8K file found that GRPO also padded to the model's whole context; it now sizes by the longest prompt and its answer. Still to do: the Blueprint datasets, which read only local files.

### Phase 12 — Evaluation for every kind of model

**Language models**
- Every bundled suite, grouped (maths, science, code in six languages and React, reasoning, tool use, security, documents, probes) and searchable, each saying what it measures and where it comes from.
- **From Hugging Face:** any dataset with questions and answers becomes a test, matched like Phase 11.
- **Your own test:** a JSONL or CSV file, or questions written in the app, with a way to grade: exact answer, contains, a number, multiple choice, the code runs, a pattern, or judged by another model you choose.
- **Your own text:** how well a model predicts it (perplexity), to compare models on your domain.
- **Speed alongside quality:** tokens per second, time to first token and memory for every model in the table.

**Bundled suites done (2026-12-24).** Evaluation lists all 17 bundled suites by subject (maths, science, code, tools, security, documents), each with its size and source, and a search across names, descriptions and sources. Making them real found that most code suites had never run: the sandbox kept Homebrew's Node from loading its libraries, the JavaScript runner declared `assert` twice, Rust went through rustup's and xcrun's shims, and Java and TypeScript had no runner at all, so every answer failed. All four now run (TypeScript through Node's type stripping, Java with a small `org.javatuples.Pair`), and tool use runs downloaded models. C# (needs a runner for .NET) and React (needs React and a JSX compiler) say why they are unavailable. Contextual probes need their own result view and are left for later.

**Your own tests done (2026-12-24).** Evaluation's step 2 has **Make a test** and a **Your tests** group above the bundled suites. A test is one file, `tests/<name>.json` (`telos/desktop_owntest.py`), holding its questions, answers and way of grading, so it reruns with one click. It comes from a JSONL, JSON or CSV file (Library data first, or any file), from a Hugging Face dataset (read from its test or validation split, with suggestions: MMLU, GSM8K, ARC, MBPP, TruthfulQA), or from questions typed in the app. Columns are matched by name and shape (MMLU's choice index becomes a letter, ARC's choice lists, GSM8K's final number, MBPP's test lists), shown as the questions a model will see, and each can be changed. Grading is exact, contains, a number, a choice, a pattern, code that passes its tests in the sandbox, or a verdict from a judge model you pick; the likely one is chosen for you. Every wrong answer keeps why ("Said 853", "No choice in the reply", "Too long for this model: 960 tokens, and it reads 512"), shown under its badge, and each answer keeps its time and speed for the speed part of this phase. Checked in the app with MMLU from Hugging Face and a written test. Also fixed: the Hugging Face model finder in Evaluation was squeezed into half the width and opened by itself before the Library had loaded.

**Perplexity on your own text done (2026-12-24).** **Make a test** now asks first whether the test is questions to answer or a text to predict. A text comes from a file (plain text, Markdown, code, or a JSONL file whose text fields are read in order) or is pasted, and is saved as `tests/<name>.json` with schema `telos.text.v1` (`telos/desktop_perplexity.py`). Each model reads it in windows that fit its context, and the score is bits per byte: the same total surprise as perplexity, divided by the text's bytes instead of tokens, so models with different tokenizers compare fairly (on one sample the tiny Llama's perplexity was 465 times `ar`'s, though their bits per byte were within 2%). Every score keeps what a model guessing blindly would get. The table marks the least surprised model and draws a bar for how far below a blind guess it came. The detail tab shows the text shaded word by word by the chosen model's surprise, and its hardest passages with every model's score. Quick, Careful and Thorough read 2,000, 8,000 and 32,000 tokens. Models behind an address and models not yet downloaded say why they cannot be measured, since a measurement needs the model's own predictions.

**Speed beside quality done (2026-12-24).** After its tests, every model that ran gets the same timed request (`telos/desktop_speed.py`): one fixed prompt, a warm-up that is not counted, then three runs, keeping the middle one. Speed is in words a second, counting six characters as a word, so models with different tokenizers compare (tokens a second would not), plus how soon the first word appears (not known for a server that sends the whole reply at once). The score table has a Speed column with the fastest model marked, and one sentence weighs the two, naming a leader only when one is ahead: "b is right most often (75%). c is 30 times as fast as b, at 25% right." A model that cannot be timed shows "Not timed", with the reason, and keeps its scores. On models this small, speeds vary by about a third between runs.

**Classifiers, done.** Blueprint classifiers (pictures, colours, tables, sequences, graphs) are listed in Who answers and compared with each other, never with language models. They are tested on examples they never saw: fresh ones made of the same classes, or, for a table, the 1 row in 5 that training now keeps back (seeded, so it is the same rows every time). A table of yours can be added as a test too. Results give accuracy beside "always guess the most common class", each class, a grid of what it mixes up, and its mistakes, the surest first, drawn as pictures, swatches or lines. A table model that trained before rows were kept back says so and asks for a table, instead of scoring itself on what it learned.

**Forecasters, done.** Blueprint forecasters (LSTM, RNN, GRU, state-space) are compared with each other on steps they never saw: the last fifth of their own series, which training now keeps back, or new waves like the ones they learned. Each step is predicted from the real steps just before it, and scored by how far off it was on average, in the series' own units, beside guessing that nothing changes. The detail view draws the real line with the predictions over it, shades the stretch it never trained on, and marks and lists the steps it was furthest off. Training scales each column of a series around 0, from the rows it trains on only, saves that scale with the model, and undoes it in every prediction, so numbers come back in the series' own units.

**Generators, scores done.** Cleaners (the point, volume, audio and video denoisers, and image models that rebuild a picture) are scored on examples they never saw by how far their output is from the clean original, beside doing nothing or, for rebuilders, the average picture; the detail view shows given, cleaned and original side by side, best and worst. Makers (an image sampler, a GAN) are set beside real examples: how much of what they make falls among real ones (looks real), how much of the real ones they come near (variety), and how many are near-copies of training pictures, beside what real examples score against each other. Their pictures are shown beside real ones, and a number maker's spread is drawn over the real one. Training keeps one in five of your own clips, clouds and pictures back. Pixel nearness is strict: it shows when a maker is right, but not progress between two that are both clearly off. **Spot the real one, done.** Under a picture maker's results, you are shown a real picture and a made one, unlabelled and in random order, and pick the real one; the model with the fewest picks goes next. Each pick is saved into the comparison's results file, so the tally stays. The verdict waits for 10 picks, then says you can tell its pictures apart only when guessing would rarely do as well (under 1 in 20), and that they pass for real after 20 picks when it would not.

**Other models.** Evaluation reads a model's kind from its Blueprint and offers tests that fit, on the part of its dataset it never trained on, or on a new folder or file:
- Classifiers of images, audio, video, text or sequences: accuracy, accuracy per class, a confusion grid, and the examples it got wrong, shown as pictures or with a play button.
- Time series and other number predictions: average error, the worst cases, and the prediction drawn over the real values.
- Image generators: a gallery of samples, and how varied they are.
- Graphs, point clouds and volumes: accuracy per node or per item.
- Several models of the same kind compare side by side, like language models do today.

### Phase 13 — A second opinion

ChatGPT Skydive goes through the whole app as someone new to it and reports issues. Each issue is checked, then fixed or answered, in its own commit.

**Review received (2026-12-24).** Skydive tried Playground, Build my first model (Color detective), preparing tiny-shakespeare, a 5-step and a 100-step 12M language model on MLX, and Verification. What worked: the Color detective loop (98.2% in 0.45 s, 8 of 8 new colours right), the dataset preview and preparation, two finished training runs, both models showing up in Playground by themselves, and the side-by-side timing. What hurt it: the first Playground answer was gibberish from a tiny test checkpoint, shown as if it were the app's best; screens showed defaults you could act on before their real values arrived; progress was out of view; and nothing said how long training starts up. It tested one session on one machine, and not serving, accounts, saving and reopening, large training or recovering from failures. It left `data/tiny-shakespeare-2.bin`, `checkpoints/ar-12m` and `checkpoints/ar-12m-2` behind. Phase 14 is the fix.

## Re-plan: what Skydive found (2026-12-24)

The engine did everything it was asked. What failed was trust: the app said something wrong before it said something right, and a newcomer cannot tell a toy model from a broken app. So one more rule joins the design rules: **never show a value you can act on until it is the real one.** While something loads, say what is loading; when it has loaded, show it once.

### Phase 14 — Honest first impressions

**1. A first Playground answer worth reading**
- A model's mode is unknown until its details arrive. Today unknown counts as "can chat" (`columnMode` in `playground.js`), so Chat and its suggestions show, then switch to Continue text. Show "Reading this model…" instead, and show the mode switch and the first messages only once it is known.
- Under each model's name, one line on where it came from and what to expect: "Trained here · 100 steps on tiny-shakespeare · a toy: expect verse-shaped nonsense", or "From Hugging Face · a test model with random weights". Read from the run that made it, its download marker or its config.
- The first model is chosen, not taken from the top of the list: the one trained longest on the most data, and never a model known to be a test fixture when another exists. When every model is a toy, say so above the first answer.

**Done (2026-12-24).** A model just added says "Loading the model…" and offers no mode, first messages or Send until it has said whether it chats. The Library now reads from each config what a model trained on, what it was fine-tuned from, and whether it is a Hub test model (an owner such as `trl-internal-testing`, or a width under 64). `model-about.js` turns that into the line under its name ("Trained here for 100 steps on tiny-shakespeare · a toy: expect text-shaped nonsense"; "From Hugging Face · a test model with random weights: expect noise"), with under 2,000 steps counting as a toy. The Playground opens with the best-ranked model: anything real, then toys by steps, a fine-tune just above its base, test models last; in Skydive's workspace that is `sft-ar`, not the newest test fixture. When every model is a toy or a test, the empty conversation says so and offers Hugging Face. Also fixed: a long header line made a card wider than its column, hiding the next card's mode switch, and Compare opened on Hugging Face when the Library had not loaded yet.

**2. No stale values**
- Build my first model shows its own setup from the start (200 updates, the 768 colours, 87 weights). Today it shows the last Blueprint's for a moment: 17K weights, 0 operators and an 80-update preset.
- In Datasets, Ready and Prepare stay off while the preview is still reading from Hugging Face.
- Wherever a job starts, its progress card scrolls into view, so the right side is never blank.

**Done (2026-12-24).** Build my first model opened a new Blueprints tab on the default template, then swapped the lesson in. Its line under Train refreshed only every 800 ms, so the template's "80 updates · Sample table" showed first, and its weight count stayed until the lesson was measured. The tab now opens on the lesson itself, a weight count belongs to the model it measured and is cleared when the model is replaced, and the line under Train follows the run settings at once. The count going 48 → 87 is not stale: it is the first Linear block, then the second. In Datasets a Hugging Face choice says "Needs the dataset to finish reading" and keeps Prepare off until the preview arrives, and says "a dataset with text to read" when it cannot be read. When a job starts, the Results card scrolls into view if it is out of sight. Checked in the app with Color detective and tiny-shakespeare.

**3. Say what training will cost**
- Training shows how long a run should take and whether it fits in memory, the way fine-tuning already does (Phase 9).
- Startup has names: "Loading the data", "Compiling the model", "First step", instead of about 10 s of "Waiting for the first training step". The first step alone took about 10 s in both of Skydive's runs.
- A warning when the settings undo each other, such as a 50-step warmup in a 5-step run.

**Done (2026-12-24), but for memory before the first run.** Training's run preview says how long a run should take, with startup counted once: "About 8 min 7 s: 14 s to start, then 0.09 s a step, going by your last 12M runs here". Each run now keeps how long it took to start and how long a step took (`timing`), and the most memory the trainer reported (`memory`); older runs of two lengths give the same by difference, and a single older run gives its average step. Fine-tuning's How long uses the same estimate, and now reads run times over a minute ("1 min 53 s" was read as 1 s). While a run starts, Results names what the trainer is doing, from its own output: starting, planning memory, loading the data, trying batch sizes ("4 tried so far"), compiling and the first step; a fine-tune names loading the model and its before-training replies. Skydive's 10 s wait was the batch-size search. The preview warns when the warmup is as long as the run. Not done: memory before the first run of a size, which needs the trainer's planner run without training. The automatic warmup was at least 50 steps, so no run of 50 steps or fewer reached its full learning rate; it is now never more than a tenth of the run (5 steps: 1, 100: 10), unchanged from 500 steps on.

**4. Close the loop**
- When a model joins a conversation, offer "Ask it the last message" instead of only "Added after this message".
- A finished training result has "Try in Playground", opening the new model.
- The loss chart has axes and values on hover, and says "training loss", so a falling line is not read as a test score. It links to Evaluation for a score on held-out data.

**Done (2026-12-24).** A model that joins a conversation late shows "Ask it this message" under the newest message it missed, and answers it alone, with the turns before. A finished training run offers **Try in Playground** (which adds the model to the open conversation) and **Evaluate**. Its chart is now "Training loss", drawn with its highest, middle and lowest values, its first and last step, and the step and loss under the pointer, with a line saying that a score on text it never saw comes from Evaluation. Checked in the app with a 30-step run: the startup stages showed live, then the chart and both buttons.

**5. Legible at a normal size**
- The smallest labels and figures are raised to a size that reads in an ordinary window, checked screen by screen.

**Done (2026-12-24).** Body text is 13px. Nothing in `studio.css` is now set below 12px, except short labels in capitals with letter spacing (section headings, block kinds), which are 11px. That raised 37 sizes, the smallest from 9.5px: chart axes, notes, metrics, run logs, paths, Playground notes and option help. Checked in Playground and Blueprints.

### Phase 15 — Stop means stopped (Skydive's second review, 2026-12-24)

Most of Phase 14 held up in Skydive's retest: the toy-model warning, "Ask it this message", Color detective, Prepare's results, the training stages, the loss chart and the links to Playground and Evaluation. What failed was ending things. A run kept training to step 50 under "Stopping", Cmd-Q left its Python process running, and a stopped server answered for 20 more seconds. One more rule: **a label says what a process did, not what it was asked to do.** "Stopped" is shown once the process has exited.

**1. Stop and Quit end every process**
- Today Stop sends one interrupt (SIGINT) to the run's process group (`terminate` in `tools.rs`) and never follows up. During startup, or in a server finishing its open connections, that interrupt can be ignored for a long time.
- Stop sends the interrupt, waits a few seconds for a clean exit, then ends the whole group for good (SIGKILL). While it waits, Results says "Stopping… (ending it in 5 s)", and offers "End it now".
- "Stopped" shows only once the process has exited. A server's address goes only once its port is closed.
- Quit, the window's close button and Cmd-Q, while something runs, ask first: "Training is running. Stop it and quit?" Then they stop it as above and wait for it before the app exits. `on_exit` interrupts today and exits at once, which leaves the process behind.
- The same for Playground replies and downloads, which have their own processes.
- Check: a 500-step run stopped at 1 s, at the first step and mid-run; a server with a request open; Cmd-Q in each; then no Télos Python left in `ps`.

**Done (2026-12-24).** Stop still asks first, then ends the tool and everything it started, such as batch-size trials (its whole process group), if it is still running 5 s later. While it waits, Results says so, and the Stop button becomes **End it now**, in Results and in Runs. "Stopped" and the end of a server's address come only from the process having exited. On macOS the system Quit ends an app without asking it, so the app menu's Quit and Cmd-Q are now the app's own: while something runs they ask "Stop it and quit?" (Stop and quit / Keep running). Any way the app ends (the Dock's Quit too), it now stops the tool the same way and waits, and ends the Playground worker. Checked in the app: a 500-step run stopped during startup was gone 5 s later, at step 1. A server stopped answering within half a second. Quit during a run asked first, then left no Télos Python. A Rust test covers a tool and its child process that ignore the interrupt. Found on the way: another program on this Mac (`node`) also listens on port 8000, which may explain Skydive's server answering after Stop; part 3's port check should say when a port is taken.

**2. Values that are still updating say so**
- A value worked out from others (a weight count, a block's `in features`, a fine-tune's step time) is marked as updating until it is recomputed, and nothing uses it before then.
- A Linear block added after a width was changed takes the new width, not the old one (Skydive got 64 instead of 8).
- Redrawing a block's fields keeps the field being typed in focused.
- Fine-tune's step time follows the new step count at once.

**Done (2026-12-24).** The Blueprint editor now knows when its measured shapes belong to the graph before the last edit. Until the live check has measured the edit, the weight count reads "17K weights (updating…)", and a new block takes its width from the blocks above it (a Linear's out features, through activations, norms, dropout and Add) instead of the old measurement. Skydive's stale 64 came from that measurement. Redrawing the block stack puts the cursor back in the field being typed in, where it was. Fine-tune's How long shows the new time at once; only the memory check, asked once per model, comes after. Checked in the app: `head` changed to 6, then a Linear added at once got in features 6, while `head` still showed its old shape.

**3. Catch it before Start**
- A port outside 1–65535, or one already in use, is caught as it is typed, and Start stays off with the reason.
- Wherever a button is off, it says why ("Waits for Verification to finish").
- Picking or clearing a test in Evaluation keeps the page where it is.
- Evaluation warns when a test file's text also appears in the model's training data, since its score then measures recall, not held-out text.

**Done (2026-12-24).** Serve's port is checked as it is typed: outside 1–65535 it needs "a port from 1 to 65535", and when another program already answers on it, "a free port (another program already answers on 8000)". Télos connects to see this; binding would not show it, because a server on every address still lets another bind 127.0.0.1. While another tab's task runs, a form that is otherwise ready says "Ready once Verification finishes: one task runs at a time" instead of a greyed-out Start alone. Picking or clearing a test in Evaluation keeps every scrolled area where it was and the card focused. A text test now checks the model's own tokens file for eight 24-token runs of the text, word for word; when a quarter or more are there, the score says "Trained on this text" and a note says it shows what the model remembers. Skydive's Shakespeare sample is 62% in `ar-12m-3`'s training data. Checked in the app: the port line for 8000 and for an out-of-range port, Clear and picking a test without a jump, and the warning on `ar-12m-3`. Not checked in the app: the "Ready once…" line.

**4. Reopen where you left off**
- A Blueprints tab comes back with the Blueprint it had, not the default. Training comes back with its tokens and step limit.
- Opened from Finder or the Dock, the app finds its Python without `TELOS_PYTHON`, or says plainly that it cannot and where to set it, instead of "Unknown Blueprint action".
- Check: quit and reopen the app the way a user does, with a saved Blueprint, Training and Playground open.

**Done (2026-12-24).** Tabs saved only their kind and name. Now each Blueprints tab also saves its model, run settings and view, and every tab what its forms were filled with (tokens, step limit and the rest), shortly after each edit, since a quit may give the page no last moment. Undo history, results and scroll positions start fresh. Skydive's "Unknown Blueprint action" came from opening the app in Finder: with no TELOS_PYTHON it used the runtime in `~/Library/Application Support/Telos Desktop/runtime`, installed on 15 December with an older copy of Télos. A development build does not look for its checkout's `.venv` instead, since a Finder launch must not read Documents (macOS would ask for access). So when a Python answers "Unknown … action", the error now starts by naming that Python and saying it runs an older Télos, to update or to replace with TELOS_PYTHON. Checked in the app: a Blueprint with a block removed and Training with 777 steps both came back after Quit and reopen. Not checked: a Finder launch, which this session cannot do without changing the installed runtime.

### Order and why (Phase 15)

1 first: nobody should start a long run they cannot stop, and leftover processes hold memory and files. 2 is one rule applied in the Blueprint editor and fine-tuning. 3 and 4 are small fixes on screens that otherwise work.

### To check before Phase 15

- Why SIGINT goes unanswered during startup: whether the trainer catches it, or MLX or the batch-size search holds it off.
- How the server process handles SIGINT, and whether it waits for open connections.
- Which Python a Finder-launched app finds, and what "Unknown Blueprint action" comes from.

### Order and why

1 first, because it is the first thing anyone sees and the review's first priority. 2 next: it is one rule applied everywhere. 3 needs Phase 9's estimate brought to Training. 4 and 5 are polish on screens that already work.

### To check before Phase 14

- Where a downloaded or trained model's details come from fast enough to show before the first message (its config, `telos-download.json`, or the run record), and which marks a test fixture (such as `trl-internal-testing`).
- What the trainer reports during startup, and whether MLX compiling can be told apart from the first step.
- Which sizes are too small: list each screen's smallest text before changing any.

### Order and why

Phase 9 first, because it is small and every later phase builds on the same screens. Phase 10 before 11 and 12, because a Hugging Face model is what you then fine-tune and test. Phase 12 is the largest: language-model tests first, then other kinds of models.

### To check before each phase

- Phase 10: which Hub search filters find only the architectures Télos supports; how much memory LoRA on Qwen 3 0.6B needs on MLX; whether `telos download` reports progress the app can show. The flow can be checked end to end on a tiny model from the Hub; a real-size download is not needed.
- Phase 11: which Hub endpoints give column names and sample rows for a dataset without downloading it (Phase 7 found the dataset viewer API does).
- Phase 12: "time state model" means a time-series model (settled 2026-12-24); which graders `telos eval` has today; how to keep "judged by another model" honest (the same judge and prompt for every model, shown with the result).

## Out of scope

New dependencies, local assistant inference, the website and the TUI. Competitive benchmarks are a separate track. The engine and CLI change only where a phase needs it (parser export, preflight, data inspection), each change with tests, and the CLI stays usable on its own.

## Working rules

Plain JavaScript and CSS, as today. Fix conflicting rules at their source rather than adding override layers. Small commits with `fix:`, `add:` or `docs:`. Verify each phase in the native window with an isolated profile and no private credentials.

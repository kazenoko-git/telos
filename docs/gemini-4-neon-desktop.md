# Gemini 4 Neon — Télos Desktop design and implementation brief

You own the next design pass on Télos Desktop. Work in the existing Tauri app on `v2.0.0-rc1`. Inspect the running app, implement the changes, and verify them in the native macOS window. Deliver working software and screenshots. Keep the work scoped to Desktop.

## Preserve the identity

The user likes the original Paper theme. Keep the warm cream canvas, white surfaces, dark ink, muted clay accents, Iowan Old Style / Georgia headings, system sans for controls, monospace for technical values, and the repository’s actual Télos wordmark. Preserve the native macOS traffic lights aligned with the logo and browser tabs. Keep the theme, accent and density preferences functional.

Use Unsloth Studio and Qualia by Quadrillion as references for restraint, information hierarchy and how controls reveal themselves during work. Study the actual products or official screenshots where possible. Keep Télos recognizably itself. Avoid decorative waves, gratuitous gradients, stacks of cards, giant hero headings, generic dashboard chrome and a wholesale theme change.

## Start with the screen that failed review

Reproduce this exact working state at **1200 × 800 logical pixels**. Open Generate, Blueprints, Accounts, Endpoints and two New tabs. Select Blueprints → Residual MLP → expand. Open Research → Ask with Codex ACP configured, expand the provider controls and open the model list. Capture the full native window before editing. If the latest user screenshot is attached, use it as evidence of what went wrong.

At that size the operator library takes about 195 px, the graph 382 px, the Inspector 264 px and Research 359 px. The graph gets just 32% of the window. Open, Save, Fit and Test forward pass wrap under the title. The active model appears in the summary and again in the expanded form. A dark system menu covers the light assistant. Blank Inspector space competes with tiny graph labels. The previous review missed this because it checked Blueprints and Research separately.

Design for the person **editing an architecture while consulting the assistant**. Make the graph the primary surface. Start with these changes and use captures to refine them.

- Give the canvas at least half the window at 1200 px with Research open by default. Try a compact operator rail with searchable popover and an on-demand Inspector. Keep node properties one action away. Let users pin panels where space permits. Preserve selection, unsaved edits, zoom and pan across panel changes. Never silently discard a draft to gain space.
- Give the architecture title, Graph/Code switch and forward-pass action a deliberate layout. Move secondary file and view actions into a discoverable compact toolbar or overflow menu. Preserve shortcuts, accessible labels and visible keyboard focus. Avoid accidental wrapping and tiny click targets.
- Keep node types, names, shapes and wires legible. Check branch connections and residual paths at fit and actual size. Test a larger architecture as well. Verify pointer targeting after resize, panel toggles and zoom.
- Make Research an optional companion available across all tabs. Keep the conversation central and the composer reachable. Use one clear provider/model picker. Put connection, key management and refresh actions behind deliberate controls. Avoid repeating the active tab, provider, model and task title in adjacent rows.
- Inspect **open** menus in the native webview. CSS applied to a closed select may have no effect on its macOS popup. If a custom picker is necessary, implement arrow navigation, Enter, Escape, typeahead, selected state, outside dismissal, focus return, screen-reader semantics and viewport-aware positioning. Exercise long names, loading, failure and empty lists.

Capture that same state again before propagating changes. Compare graph width, toolbar wrapping, text clipping, duplicated information and how many actions it takes to edit a parameter. If the only difference is color or padding, keep working.

## Work through the whole app

| Surface | What to resolve and exercise |
| --- | --- |
| Window and New tab | Align controls, protect the draggable region, keep tabs distinguishable with duplicate names, and handle overflow without an abrupt switch to indistinguishable icons. Check search, rename, reorder, close, restore and keyboard navigation. |
| Generate | Prioritize prompt and response. Keep checkpoint selection, device and token controls easy to find. Check long prompts, output, cancellation and errors. |
| Serve | Separate required checkpoint and device settings from optional hosting details. Make the running address, copy action and Stop obvious. |
| Datasets | Make the mutually exclusive local and Hugging Face sources explicit. Preserve drafts, show relevant fields and give actionable validation near the problem. |
| Training | Check pretrain and post-train. Keep model, data and method prominent. Make optional overrides clear. During a run, prioritize progress, loss, throughput, budget and Stop. Keep raw logs available on demand. |
| Evaluation | Distinguish model evaluation from offline replay. Make scores, failures and report locations easy to scan. |
| Benchmarks | Show workload and hardware alongside results, with consistent units. Keep measured values distinct from estimates. |
| Verification | Show what will run and distinguish pending, passed, failed and skipped checks. Avoid empty results panels. |
| Blueprints | Exercise Graph and Code, JSON and Python, operator search, connections, parameter editing, undo/redo, save, validation and forward-pass output. Check with Research open and closed. |
| Accounts and Endpoints | Keep Google and email sign-in discoverable. Make local serving accessible while signed out. Check endpoint selection, status, prompting and key controls where authorized. Mask secrets. |
| Research | Check Ask, Live, Hardware, Compare and Budget. Test a long conversation, an approval proposal, changing active tabs, missing credentials and an open model picker. Distinguish job limits from separate provider billing. |
| Appearance and dialogs | Check Paper, dark, compact spacing, accent changes, focus return, destructive confirmations and readable menus. |

## Implementation map

Read the repository instructions and inspect the current diff first. The frontend uses plain JavaScript and CSS. Trace actual selectors and event handlers before changing them.

- `desktop/public/index.html` defines the shell. `studio.css` and `interface.css` overlap. Inspect computed styles and consolidate conflicting rules at their source. Establish shared spacing, type, field heights, radii, hover, focus, disabled and error states. Avoid another blanket override layer.
- `workspace-tabs.js`, `appearance.js` and `interface.js` own tab behavior, preferences, launcher content and icons.
- `studio.js` owns architecture editing and graph geometry. Check canvas sizing and hit testing when its container changes independently of the window.
- `tools.js` renders shared workflow forms and results. Read `telos/desktop_tools.py` for field contracts. Preserve submitted values when improving visible labels.
- `assistant.js`, `research.js` and `hosting.js` own the assistant, monitoring, budgets, accounts and endpoints. Preserve BYOK and ACP support, including Codex and agy. Never introduce local assistant inference or AFM. Keep approval mandatory before applying suggestions to the intended tab.
- `desktop/src-tauri/` owns the native shell. Keep native window behavior intact. Avoid new dependencies unless they solve a concrete problem.

Start with CSS for spacing, density, typography, alignment and responsive layout. Change markup or JavaScript where the problem is state, focus, disclosure or panel behavior. Keep the existing framework, backend contracts, CLI, TUI and website intact. Preserve unrelated work. Make small scoped commits using `fix:`, `add:` or `docs:`. Run bundled checks after coherent changes.

## Proof required

1. Capture every workspace in the actual Tauri window. Inspect full-resolution images. Check the default window, the smallest supported size and a wider desktop. Repeat the crowded Blueprints case, Training and long forms with Research open. Test keyboard-only use and resize while a menu is open.
2. Use an isolated test profile. Do not reset the user's tabs, use private credentials, send prompts externally, incur charges or publish endpoints for visual verification. Label fixtures clearly. Report authenticated or live states you could not verify. Keep screenshots free of secrets and private data.
3. Run `.venv/bin/python -m pytest -q tests/test_desktop*py tests/test_architecture_blueprints.py` from the repository root, plus relevant interaction tests. Add regression tests for changed behavior. Build the real macOS bundle from the checkout and launch it. Remove temporary instrumentation from anything delivered.
4. Return the native before/after pair for the failed screen first, a browsable gallery of the other tabs, the app path, commit IDs, checks passed and explicit gaps. Separate native visual inspection, automated interaction coverage and real backend execution. A successful build alone says nothing about visual quality.

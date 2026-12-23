// The Library: checkpoints, data and results from the workspace scan, joined to the runs that made them.
const LIBRARY_KINDS = {
  checkpoint: "Checkpoint",
  tokens: "Token file",
  jsonl: "Training data",
  text: "Text corpus",
  config: "Training config",
  results: "Results",
};
// Which items each path field offers, keyed by tool and field.
const LIBRARY_FIELDS = {
  "generate.checkpoint": ["checkpoint"],
  "serve.checkpoint": ["checkpoint"],
  "posttrain.checkpoint": ["checkpoint"],
  "eval.model": ["checkpoint"],
  "pretrain.data": ["tokens"],
  "pretrain.config": ["config"],
  "posttrain.data": ["jsonl"],
  "dataprep.corpus": ["text", "jsonl"],
};
// Generate and Serve need a next-token model; every tool that reads text needs a tokenizer,
// which a practice run on random tokens does not save.
const promptable = item => !item.practice;
const causal = item => promptable(item) && (!item.paradigm || item.paradigm === "ar");
const LIBRARY_ACCEPTS = {
  "generate.checkpoint": causal,
  "serve.checkpoint": causal,
  "posttrain.checkpoint": promptable,
  "eval.model": promptable,
};
let libraryItems = [];
let libraryWorkspace = "";
let libraryScanned = 0;
let libraryFilter = "all";
let libraryScan;

function absolutePath(path) {
  if (!path || /^(\/|[A-Za-z]:[\\/]|~)/.test(path) || !libraryWorkspace) return path;
  return libraryWorkspace.replace(/[\\/]$/, "") + "/" + path.replace(/^\.\//, "");
}

// Training logs name the weights file; the index lists the folder, which every tool accepts.
function checkpointFolder(path) {
  return path.replace(/[\\/](checkpoint_final|checkpoint_step_\d+)\.pt$/, "");
}

function mergeRunOutputs(items) {
  const byPath = new Map(items.map(item => [item.path, item]));
  for (const run of [...savedRuns].reverse()) {
    if (run.status !== "Complete") continue;
    const outputs = run.outputs || {};
    const found = [
      NATIVE_CHECKPOINT_KINDS.has(run.kind) && outputs.checkpoint && ["checkpoint", checkpointFolder(absolutePath(outputs.checkpoint))],
      outputs.results && ["results", absolutePath(outputs.results)],
      outputs.tokens && ["tokens", absolutePath(outputs.tokens)],
    ].filter(Boolean);
    for (const [kind, path] of found) {
      const known = byPath.get(path);
      const source = { run: run.id, runTitle: run.title };
      // Outputs outside the workspace are still listed, dated by their run.
      if (known) Object.assign(known, source);
      else byPath.set(path, { kind, path, name: path.split(/[\\/]/).pop(), modified: run.ended || run.started, ...source });
    }
  }
  return [...byPath.values()].sort((a, b) => b.modified - a.modified);
}

async function loadLibrary(force = false) {
  if (!force && Date.now() - libraryScanned < 15000) return;
  libraryScan ??= (async () => {
    try {
      await loadRuns().catch(() => {});
      const scan = await invoke("list_library");
      libraryWorkspace = scan.workspace;
      libraryItems = mergeRunOutputs(scan.items);
      libraryScanned = Date.now();
    } finally {
      libraryScan = undefined;
    }
  })();
  return libraryScan;
}

function libraryWhen(time) {
  const minutes = (Date.now() - time) / 60000;
  if (minutes < 1) return "just now";
  if (minutes < 60) return Math.round(minutes) + " min ago";
  if (minutes < 60 * 24) return Math.round(minutes / 60) + " h ago";
  return new Date(time).toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

function libraryMeta(item) {
  return [
    item.practice ? "Practice checkpoint" : LIBRARY_KINDS[item.kind],
    item.paradigm && optionLabels[item.paradigm],
    item.bytes ? formatBytes(item.bytes) : null,
    libraryWhen(item.modified),
    item.runTitle ? "from " + item.runTitle : null,
  ].filter(Boolean).join(" · ");
}

// Opens a tool in a new tab with the fields filled in.
function openInTool(view, tool, fields) {
  openBrowserTab(view);
  const tab = browserTabs.find(item => item.id === currentTab);
  Object.assign(taskState(tab, tool).fields, fields);
  showTool(tool);
}

function libraryActions(item) {
  const path = item.path;
  const actions = {
    checkpoint: [
      causal(item) && ["Generate", () => openInTool("Generate", "generate", { checkpoint: path })],
      promptable(item) && ["Evaluate", () => openInTool("Evaluation", "eval", { model: path })],
      promptable(item) && ["Fine-tune", () => openInTool("Training", "posttrain", { checkpoint: path })],
      causal(item) && ["Serve", () => openInTool("Serve", "serve", { checkpoint: path })],
    ].filter(Boolean),
    tokens: [["Pretrain", () => openInTool("Training", "pretrain", { source: "tokens", data: path })]],
    jsonl: [["Fine-tune with it", () => openInTool("Training", "posttrain", { data: path })]],
    text: [["Prepare tokens", () => openInTool("Datasets", "dataprep", { corpus: path })]],
    config: [["Pretrain", () => openInTool("Training", "pretrain", { source: "yaml", config: path })]],
    results: [],
  }[item.kind] || [];
  if (item.run) actions.push(["Open run", () => { openBrowserTab("Runs"); void showRunsView(item.run); }]);
  actions.push(["Copy path", event => {
    void navigator.clipboard.writeText(path).then(() => { event.target.textContent = "Copied"; });
  }]);
  return actions.map(([label, action], index) => button(label, action, index || actions.length === 1 ? "" : "primary-action"));
}

async function showLibraryView(force = true) {
  const list = $("library-list");
  if (!libraryItems.length) list.replaceChildren(element("p", "Looking through the workspace…", "empty-result"));
  try { await loadLibrary(force); }
  catch (error) {
    list.replaceChildren(element("p", "Could not read the workspace. " + error, "empty-result"));
    return;
  }
  renderLibraryView();
}

function renderLibraryView() {
  const counts = {};
  for (const item of libraryItems) counts[item.kind] = (counts[item.kind] || 0) + 1;
  const filters = $("library-filters");
  filters.replaceChildren(...[["all", "All", libraryItems.length], ...Object.entries(LIBRARY_KINDS)
    .filter(([kind]) => counts[kind]).map(([kind, label]) => [kind, label, counts[kind]])]
    .map(([kind, label, count]) => {
      const chip = button(label + " " + count, () => { libraryFilter = kind; renderLibraryView(); });
      chip.setAttribute("aria-pressed", String(libraryFilter === kind));
      return chip;
    }));
  const shown = libraryItems.filter(item => libraryFilter === "all" || item.kind === libraryFilter);
  const list = $("library-list");
  if (!shown.length) {
    list.replaceChildren(element("div", "", "runs-empty"));
    list.firstChild.append(
      element("strong", "Nothing here yet"),
      element("p", "Checkpoints, token files, training data and results appear here once a run or a dataset puts them in the workspace."),
      button("Train a Blueprint", () => openBrowserTab("Blueprints"), "primary-action"),
    );
    return;
  }
  list.replaceChildren(...shown.map(item => {
    const row = element("article", "", "library-item");
    row.dataset.kind = item.kind;
    const text = element("div", "", "library-text");
    const path = element("code", item.path, "library-path");
    path.title = item.path;
    text.append(element("strong", item.name), element("span", libraryMeta(item), "library-meta"), path);
    if (item.practice) {
      text.append(element("span", "Trained on random tokens to test the pipeline. It has no tokenizer, so it cannot be prompted, evaluated or fine-tuned.", "library-note"));
    } else if (item.kind === "checkpoint" && !causal(item)) {
      text.append(element("span", "Generate and Serve need a next-token model. This one can still be evaluated or fine-tuned.", "library-note"));
    }
    const actions = element("div", "", "library-actions");
    actions.append(...libraryActions(item));
    row.append(text, actions);
    return row;
  }));
}

// Recent matching items under a path field, so a finished run's output is one click away.
function libraryPicks(tool, spec, input, state) {
  const kinds = LIBRARY_FIELDS[tool + "." + spec.key];
  if (!kinds) return null;
  const wrap = element("div", "", "library-picks");
  wrap.hidden = true;
  const fill = () => {
    const accepts = LIBRARY_ACCEPTS[tool + "." + spec.key] || (() => true);
    const items = libraryItems.filter(item => kinds.includes(item.kind) && accepts(item)).slice(0, 4);
    wrap.hidden = !items.length;
    if (!items.length) return;
    wrap.replaceChildren(element("span", "Recent", "library-picks-label"), ...items.map(item => {
      const pick = button("", () => {
        state.fields[spec.key] = item.path;
        input.value = item.path;
        input.dispatchEvent(new Event("input", { bubbles: true }));
        input.dispatchEvent(new Event("change", { bubbles: true }));
      }, "library-pick");
      pick.title = item.path;
      pick.append(element("strong", item.name), element("span", item.runTitle || libraryWhen(item.modified)));
      return pick;
    }));
    const sync = () => {
      for (const pick of wrap.querySelectorAll(".library-pick")) pick.setAttribute("aria-pressed", String(pick.title === absolutePath(input.value.trim())));
    };
    sync();
    input.addEventListener("input", sync);
  };
  void loadLibrary().then(fill).catch(() => {});
  return wrap;
}

// What Evaluation shows before a run: earlier scores, each opening its run page.
function emptyTaskBlocks(tool) {
  if (tool !== "eval" && tool !== "document_replay") return [];
  const past = savedRuns.filter(run => (run.kind === "eval" || run.kind === "document_replay") && run.status === "Complete").slice(0, 5);
  if (!past.length) return [];
  const list = element("div", "", "past-results");
  list.append(element("strong", "Past results"));
  for (const run of past) {
    const item = button("", () => { openBrowserTab("Runs"); void showRunsView(run.id); }, "past-result");
    item.append(element("span", run.title), element("span", runWhen(run), "library-meta"));
    list.append(item);
  }
  return [list];
}

$("library-refresh").onclick = () => void showLibraryView(true);

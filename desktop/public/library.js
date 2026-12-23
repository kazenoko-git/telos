// The Library: checkpoints, data and results from the workspace scan, joined to the runs that made them.
const LIBRARY_KINDS = {
  checkpoint: "Model",
  tokens: "Tokens",
  jsonl: "Training data",
  text: "Text",
  config: "Training settings",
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
  // Weights saved by training (.pt) or fine-tuning (.safetensors) belong to the folder that holds them.
  return path.replace(/[\\/](checkpoint_final|checkpoint_step_\d+)\.pt$/, "")
    .replace(/[\\/](model|checkpoint_step_\d+)(\.adapter)?\.safetensors$/, "");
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
    item.practice ? "Practice model" : LIBRARY_KINDS[item.kind],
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
    tokens: [["Train a model", () => openInTool("Training", "pretrain", { source: "tokens", data: path })]],
    jsonl: [["Fine-tune with these", () => openInTool("Training", "posttrain", { data: path })]],
    text: [["Prepare tokens", () => openInTool("Datasets", "dataprep", { corpus: path })]],
    config: [["Train with these settings", () => openInTool("Training", "pretrain", { source: "yaml", config: path })]],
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
      element("p", "Models, tokens, training data and scores appear here once you train a model or prepare a dataset."),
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

// What an item holds, in one line: a model's shape, a token count, or the first words of text.
function libraryPreview(item) {
  if (item.kind === "checkpoint") {
    return [item.layers && item.width && `${item.layers} layers × ${item.width}`,
      item.steps && `${item.steps.toLocaleString()} training steps`].filter(Boolean).join(" · ");
  }
  if (item.kind === "tokens" && item.total_tokens) {
    return `${item.total_tokens.toLocaleString()} tokens` + (item.vocab_size ? ` · ${item.vocab_size.toLocaleString()} word pieces` : "");
  }
  return item.preview ? `“${item.preview}”` : "";
}

const LIBRARY_ICONS = { checkpoint: "layers", tokens: "kind-tokens", config: "sliders", results: "check" };
const PICKER_WORDS = { checkpoint: "a model", tokens: "tokens", jsonl: "training examples", text: "text", config: "a settings file" };
// Why an item cannot be used here, or "" when it can.
function pickRefusal(tool, key, item) {
  const accepts = LIBRARY_ACCEPTS[tool + "." + key];
  if (!accepts || accepts(item)) return "";
  return item.practice ? "Practice run on random tokens: it cannot read text" : `Uses ${optionLabels[item.paradigm] || item.paradigm}; this needs a next-token model`;
}

// A path field shown as a choice from the Library: name, kind, the run that made it and a preview.
// Browse and a typed path stay one click away for anything outside the Library.
function libraryPicks(tool, spec, input, state) {
  const kinds = LIBRARY_FIELDS[tool + "." + spec.key];
  if (!kinds) return null;
  const wrap = element("div", "", "library-picker");
  const box = input.closest(".path-input") || input;
  const card = button("", () => toggle(), "picker-card");
  card.type = "button";
  card.setAttribute("aria-haspopup", "listbox");
  card.setAttribute("aria-expanded", "false");
  card.setAttribute("aria-label", "Choose " + (PICKER_WORDS[kinds[0]] || spec.label));
  const menu = element("div", "", "picker-menu");
  menu.setAttribute("role", "listbox");
  menu.hidden = true;
  wrap.append(card, menu);
  let typing = false;
  const value = () => input.value.trim();
  const found = path => path && libraryItems.find(item => kinds.includes(item.kind)
    && [absolutePath(path), absolutePath(checkpointFolder(path)), absolutePath(path).replace(/[\\/]$/, "")].includes(item.path));
  const choose = path => {
    state.fields[spec.key] = path;
    input.value = path;
    input.dispatchEvent(new Event("input", { bubbles: true }));
    input.dispatchEvent(new Event("change", { bubbles: true }));
    close();
    paint();
  };
  const row = (item, refusal) => {
    const pick = button("", () => choose(item.path), "picker-item");
    pick.type = "button";
    pick.setAttribute("role", "option");
    pick.title = item.path;
    pick.disabled = Boolean(refusal);
    const icon = element("span", "", "picker-icon");
    icon.append(uiIcon(LIBRARY_ICONS[item.kind] || "file"));
    const text = element("span", "", "picker-text");
    text.append(element("strong", item.name), element("span", refusal || libraryMeta(item), "picker-meta"));
    const preview = libraryPreview(item);
    if (preview && !refusal) text.append(element("span", preview, "picker-preview"));
    pick.append(icon, text);
    return pick;
  };
  function paint() {
    const path = value(), item = found(path);
    const icon = element("span", "", "picker-icon");
    icon.append(uiIcon(item ? LIBRARY_ICONS[item.kind] || "file" : path ? "file" : "plus"));
    const text = element("span", "", "picker-text");
    if (item) {
      text.append(element("strong", item.name), element("span", libraryMeta(item), "picker-meta"));
      const preview = libraryPreview(item);
      if (preview) text.append(element("span", preview, "picker-preview"));
    } else if (path) {
      text.append(element("strong", path.split(/[\\/]/).filter(Boolean).pop() || path), element("span", path, "picker-meta"));
    } else {
      const count = libraryItems.filter(entry => kinds.includes(entry.kind) && !pickRefusal(tool, spec.key, entry)).length;
      text.append(element("strong", "Choose " + (PICKER_WORDS[kinds[0]] || spec.label.toLowerCase())),
        element("span", count ? `${count} in the Library` : "Nothing in the Library yet · browse for a file", "picker-meta"));
    }
    const chevron = uiIcon("chevron", "picker-chevron");
    card.replaceChildren(icon, text, chevron);
    card.classList.toggle("empty", !path);
    // A file field is the card alone; a field that also takes model IDs (Evaluation) keeps its box.
    box.hidden = !typing && (spec.kind === "path" || Boolean(item));
  }
  function fill() {
    const items = libraryItems.filter(item => kinds.includes(item.kind));
    const usable = items.filter(item => !pickRefusal(tool, spec.key, item));
    const refused = items.filter(item => pickRefusal(tool, spec.key, item));
    const other = element("div", "", "picker-other");
    const browse = button("Browse…", async () => {
      close();
      const path = await invoke("pick_tool_path", { folder: kinds.includes("checkpoint") }).catch(() => null);
      if (path) choose(path);
    });
    const paste = spec.kind === "path" && button("Type a path", () => {
      typing = true;
      close();
      paint();
      input.focus();
    });
    for (const action of [browse, paste].filter(Boolean)) action.type = "button";
    other.append(...[browse, paste].filter(Boolean));
    menu.replaceChildren(
      ...(usable.length ? usable.map(item => row(item, "")) : [element("p", "Nothing usable here yet. Train or prepare one, or browse for a file.", "picker-empty")]),
      ...(refused.length ? [element("p", "Can’t be used here", "picker-heading"), ...refused.slice(0, 4).map(item => row(item, pickRefusal(tool, spec.key, item)))] : []),
      other,
    );
  }
  function close() {
    menu.hidden = true;
    card.setAttribute("aria-expanded", "false");
    document.removeEventListener("pointerdown", outside, true);
  }
  function outside(event) { if (!wrap.contains(event.target)) close(); }
  function toggle() {
    if (!menu.hidden) return close();
    fill();
    menu.hidden = false;
    card.setAttribute("aria-expanded", "true");
    document.addEventListener("pointerdown", outside, true);
    menu.querySelector(".picker-item:not(:disabled)")?.focus();
  }
  menu.addEventListener("keydown", event => {
    if (event.key === "Escape") { close(); card.focus(); }
    if (!["ArrowDown", "ArrowUp"].includes(event.key)) return;
    event.preventDefault();
    const options = [...menu.querySelectorAll("button:not(:disabled)")];
    const at = options.indexOf(document.activeElement);
    options[(at + (event.key === "ArrowDown" ? 1 : -1) + options.length) % options.length]?.focus();
  });
  input.addEventListener("input", paint);
  input.addEventListener("blur", () => { if (typing && value()) { typing = false; paint(); } });
  paint();
  void loadLibrary().then(paint).catch(() => {});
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

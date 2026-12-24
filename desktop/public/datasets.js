// The Datasets tab: find text on Hugging Face (or pick your own files), see it before anything
// downloads, then turn it into tokens. The details (text column, part, output name) are worked out.
Object.assign(optionLabels, {
  "": "All of it", "1000000": "About 1M tokens", "10000000": "About 10M tokens", "100000000": "About 100M tokens",
  standard: "Standard", train: "Train one on this data", file: "A file…",
});

let hubStarters = null;
const hubSearches = new Map();
const hubPreviews = new Map();

function hubCount(number) {
  if (!Number.isFinite(number)) return "";
  return number >= 1e6 ? (number / 1e6).toFixed(number >= 1e7 ? 0 : 1) + "M" : number >= 1e3 ? Math.round(number / 1e3) + "K" : String(number);
}

// Hugging Face size tags ("1M<n<10M", "n<1K", "n>1T") in words.
function hubSize(range = "") {
  const between = range.match(/^(\S+)<n<(\S+)$/);
  if (between) return `${between[1]} to ${between[2]} rows`;
  const under = range.match(/^n<(\S+)$/), over = range.match(/^n>(\S+)$/);
  return under ? `under ${under[1]} rows` : over ? `over ${over[1]} rows` : "";
}

function renderDataprepFields(tool, state) {
  const rows = Object.fromEntries(tool.fields.map(spec => [spec.key, taskField(spec, state)]));
  const input = key => rows[key].querySelector("#task-input-" + key);
  const set = (key, value) => {
    const field = input(key);
    field.value = value;
    state.fields[key] = value;
    field.dispatchEvent(new Event("input", { bubbles: true }));
    field.dispatchEvent(new Event("change", { bubbles: true }));
    if (field.tagName === "SELECT") refreshSelect(field);
  };
  state.sourceMode ??= state.fields.corpus ? "local" : "huggingface";

  // Where the text comes from.
  const modeRow = element("div", "", "task-field full source-mode-field");
  const seg = element("div", "", "device-options");
  seg.setAttribute("role", "group");
  seg.setAttribute("aria-label", "Where the text comes from");
  const hubButton = button("Hugging Face", () => setMode("huggingface"));
  const localButton = button("My files", () => setMode("local"));
  for (const item of [hubButton, localButton]) item.type = "button";
  seg.append(hubButton, localButton);
  modeRow.append(element("label", "Text to learn from"), seg);
  const errNote = element("p", "", "field-error");
  errNote.setAttribute("role", "alert");
  errNote.hidden = true;
  errNote.id = "dataprep-source-error";

  // The finder: search, starters, then the chosen dataset's preview.
  const finder = element("div", "", "task-field full hub-finder");
  const search = element("input");
  search.type = "search";
  search.id = "hub-search";
  search.placeholder = "Search Hugging Face: stories, code, wikipedia…";
  search.setAttribute("aria-label", "Search Hugging Face datasets");
  for (const [name, value] of [["autocomplete", "off"], ["autocapitalize", "off"], ["autocorrect", "off"], ["spellcheck", "false"]]) search.setAttribute(name, value);
  search.value = state.hubQuery || "";
  const list = element("div", "", "hub-results");
  list.setAttribute("role", "list");
  const preview = element("div", "", "hub-preview");
  preview.setAttribute("aria-live", "polite");
  finder.append(search, list, preview);

  // The engine's own fields stay in the form; the finder fills them.
  rows.dataset.hidden = true;
  rows["text-key"].hidden = true;

  // Tokenizer: a choice, with a file only when asked for.
  const tokenizerRow = element("div", "", "task-field full");
  const tokenizerChoice = input("tokenizer-choice");
  const tokenizerSeg = element("div", "", "device-options");
  tokenizerSeg.setAttribute("role", "group");
  tokenizerSeg.setAttribute("aria-label", "Tokenizer");
  const help = {
    standard: "The tokenizer Télos models use by default. Works for most English text and code.",
    train: "Learn word pieces from this data. Best for other languages or unusual text. Saved beside the tokens.",
    file: "Use a tokenizer JSON file you already have.",
  };
  const tokenizerHint = element("p", "", "training-hint");
  for (const value of ["standard", "train", "file"]) {
    const item = button(optionLabels[value], () => { set("tokenizer-choice", value); syncTokenizer(); });
    item.type = "button";
    item.dataset.value = value;
    item.title = help[value];
    tokenizerSeg.append(item);
  }
  tokenizerRow.append(element("label", "Tokenizer"), tokenizerSeg, tokenizerHint);
  rows["tokenizer-choice"].hidden = true;
  function syncTokenizer() {
    const value = tokenizerChoice.value || "standard";
    for (const item of tokenizerSeg.children) item.setAttribute("aria-pressed", String(item.dataset.value === value));
    rows.tokenizer.hidden = value !== "file";
    input("tokenizer").disabled = value !== "file";
    tokenizerHint.textContent = help[value];
  }

  function setMode(mode) {
    state.sourceMode = mode;
    hubButton.setAttribute("aria-pressed", String(mode === "huggingface"));
    localButton.setAttribute("aria-pressed", String(mode === "local"));
    rows.corpus.hidden = mode !== "local";
    finder.hidden = mode !== "huggingface";
    input("corpus").disabled = mode !== "local";
    input("dataset").disabled = mode !== "huggingface";
    errNote.hidden = true;
    if (mode === "huggingface") showList();
    $("task-fields").dispatchEvent(new Event("change"));
  }

  function starterCard(starter) {
    const card = button("", () => choose(starter.id, starter), "hub-starter");
    card.type = "button";
    const icon = element("span", "", "picker-icon");
    icon.append(uiIcon(starter.icon));
    const text = element("span", "", "picker-text");
    text.append(element("strong", starter.title), element("span", starter.blurb, "picker-meta"));
    card.append(icon, text);
    return card;
  }

  function resultRow(found) {
    const item = button("", () => choose(found.id), "picker-item hub-result");
    item.type = "button";
    item.setAttribute("role", "listitem");
    const [org, name] = found.id.split("/");
    const icon = element("span", "", "picker-icon");
    icon.append(uiIcon(found.gated ? "key" : "file"));
    const text = element("span", "", "picker-text");
    const title = element("strong", "");
    title.append(element("span", org + " / ", "hub-org"), name);
    const meta = [hubCount(found.downloads) && hubCount(found.downloads) + " downloads", found.license, hubSize(found.size),
      found.languages.join(", "), found.gated && "Needs accepted terms"].filter(Boolean).join(" · ");
    text.append(title, element("span", meta, "picker-meta"));
    item.append(icon, text);
    item.setAttribute("aria-pressed", String(input("dataset").value === found.id));
    return item;
  }

  async function showList() {
    const query = search.value.trim();
    state.hubQuery = query;
    if (!query) {
      hubStarters ??= await invoke("hub", { request: { action: "starters" } }).then(r => r.starters).catch(() => []);
      if (search.value.trim()) return;
      list.replaceChildren(...(hubStarters.length ? [element("p", "Start with", "picker-heading"), element("div", "", "hub-starters")] : []));
      list.querySelector(".hub-starters")?.append(...hubStarters.map(starterCard));
      return;
    }
    list.replaceChildren(element("p", "Searching…", "picker-empty"));
    if (!hubSearches.has(query)) hubSearches.set(query, invoke("hub", { request: { action: "search", query } }));
    try {
      const { results } = await hubSearches.get(query);
      if (search.value.trim() !== query) return;
      list.replaceChildren(...(results.length ? results.map(resultRow) : [element("p", `Nothing on Hugging Face matches “${query}”. Try a shorter word.`, "picker-empty")]));
    } catch (error) {
      hubSearches.delete(query);
      list.replaceChildren(element("p", explainFailure(String(error)), "picker-empty"));
    }
  }
  let searchTimer;
  search.addEventListener("input", () => { list.hidden = false; clearTimeout(searchTimer); searchTimer = setTimeout(showList, 350); });
  search.addEventListener("focus", () => { list.hidden = false; });
  search.addEventListener("keydown", event => {
    if (event.key === "Enter") { event.preventDefault(); clearTimeout(searchTimer); void showList(); }
  });

  // Choosing a dataset reads its preview and fills in the text column and part it needs.
  async function choose(id, starter) {
    set("dataset", id);
    errNote.hidden = true;
    // Once chosen, the list folds away; the search box brings it back.
    list.hidden = true;
    if (starter && !state.tokensChosen) set("tokens", starter.tokens || "");
    for (const item of list.querySelectorAll(".hub-result")) item.setAttribute("aria-pressed", "false");
    await showPreview(id);
  }

  async function showPreview(id, again = false) {
    state.hubNeedsAccess = false;
    state.hubUnreadable = null;
    if (!id) { state.hubReading = null; preview.replaceChildren(); refreshReady(); return; }
    preview.replaceChildren(element("p", "Reading " + id + " from Hugging Face…", "picker-empty hub-reading"));
    state.hubReading = id;
    refreshReady();
    if (again || !hubPreviews.has(id)) hubPreviews.set(id, invoke("hub", { request: { action: "preview", dataset: id } }));
    let found;
    try { found = await hubPreviews.get(id); }
    catch (error) {
      hubPreviews.delete(id);
      if (input("dataset").value !== id) return;
      state.hubReading = null;
      state.hubUnreadable = id;
      preview.replaceChildren(element("p", explainFailure(String(error)), "field-error"));
      refreshReady();
      return;
    }
    if (input("dataset").value !== id) return;
    state.hubNeedsAccess = false;
    state.hubReading = null;
    if (found.unreadable) state.hubUnreadable = id;
    refreshReady();
    const card = element("article", "", "hub-card");
    const head = element("div", "", "hub-card-head");
    const title = element("div", "", "picker-text");
    title.append(element("strong", found.title), element("span", found.id, "picker-meta"));
    const change = button("Change", () => { set("dataset", ""); preview.replaceChildren(); list.hidden = false; search.focus(); });
    change.type = "button";
    head.append(title, change);
    card.append(head);
    const facts = [found.rows && hubCount(found.rows) + " rows", found.bytes && formatBytes(found.bytes),
      found.license ? "License: " + found.license : "No license listed", found.languages?.length && found.languages.join(", ")].filter(Boolean);
    card.append(element("p", facts.join(" · "), "picker-meta"));
    if (found.needs_access) {
      const lock = element("div", "", "hub-lock");
      lock.append(uiIcon("key"), element("span", "This dataset asks you to accept its terms on Hugging Face first. Accept them there, sign in on this computer with “hf auth login”, then check again."));
      const open = button("Open on Hugging Face", () => invoke("open_hub_page", { url: found.url }).catch(error => taskNotice(state, String(error))), "primary-action");
      const check = button("Check again", () => showPreview(id, true));
      for (const action of [open, check]) action.type = "button";
      const actions = element("div", "", "hub-actions");
      actions.append(open, check);
      card.append(lock, actions);
      preview.replaceChildren(card);
      state.hubNeedsAccess = true;
      refreshReady();
      return;
    }
    if (found.unreadable) {
      card.append(element("p", found.unreadable, "field-error"));
      preview.replaceChildren(card);
      return;
    }
    // Text column and part: worked out, with a choice only when it is unclear.
    if (!state.textKeyChosen) set("text-key", found.text_column || "");
    set("split", found.split || "train");
    const shape = element("p", "", "hub-shape");
    shape.append(element("span", found.format === "plain text" ? "Plain text" : "Looks like " + found.format, "badge"));
    if (found.text_column) shape.append(element("span", `Reading the “${input("text-key").value}” column`, "picker-meta"));
    card.append(shape);
    if (found.column_choices?.length) {
      const pick = element("select");
      pick.setAttribute("aria-label", "Column to read text from");
      for (const column of found.column_choices) pick.append(new Option(column, column));
      pick.value = input("text-key").value;
      pick.onchange = () => { state.textKeyChosen = true; set("text-key", pick.value); shape.lastChild.textContent = `Reading the “${pick.value}” column`; };
      const choice = element("label", "", "hub-column");
      choice.append(element("span", "Several columns hold text. Read from"), pick);
      card.append(choice);
    }
    if (found.format !== "plain text") {
      card.append(element("p", "Pretraining reads one column as plain text. For chat or question-and-answer data, fine-tuning uses all of it.", "training-hint"));
    }
    if (found.samples?.length) {
      const samples = element("div", "", "hub-samples");
      for (const text of found.samples) samples.append(element("pre", text));
      card.append(samples);
    }
    const issues = Object.entries(found.problems || {});
    card.append(element("p", issues.length
      ? `In the first ${found.checked} rows: ${issues.map(([kind, count]) => `${count} ${kind}`).join(", ")}. Empty rows are skipped.`
      : `The first ${found.checked} rows look clean.`, issues.length ? "hub-issues" : "picker-meta"));
    // A big dataset starts with a sample unless a size was chosen.
    if (found.bytes > 200e6 && !state.tokensChosen && !input("tokens").value) set("tokens", "10000000");
    preview.replaceChildren(card);
  }

  input("tokens").addEventListener("change", event => { if (event.isTrusted) state.tokensChosen = true; });
  input("tokens").addEventListener("input", event => { if (event.isTrusted) state.tokensChosen = true; });
  rows.tokens.querySelector("label").textContent = "How much text";
  setMode(state.sourceMode);
  list.hidden = Boolean(input("dataset").value);
  syncTokenizer();
  void showPreview(state.sourceMode === "huggingface" ? input("dataset").value : "");
  const more = buildOptionalSection("More", [rows.output, rows.split], Boolean(state.fields.output));
  modeRow.append(errNote);
  return [modeRow, rows.corpus, finder, rows.dataset, rows["text-key"], rows.tokens, tokenizerRow,
    rows["tokenizer-choice"], rows.tokenizer, more];
}

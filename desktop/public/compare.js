// Evaluation as a comparison: pick who answers (Library models, Hugging Face models, addresses),
// pick what they are asked, and read a table of scores with every answer beside the others.
let evalSuites;
let ownTests;  // your own tests in the workspace, as Evaluation lists them
const loadOwnTests = () => invoke("own_tests", { action: "list", request: {} }).then(found => { ownTests = found; return found; });
// Bundled suites and your own tests, in one list for choosing and naming.
const allSuites = () => [...(ownTests || []).map(test => ({ ...test, group: "Your tests",
  text: `Graded by ${gradeName(test.grade).toLowerCase()}.`, meta: `${test.count.toLocaleString()} questions · ${test.source}` })), ...(evalSuites || [])];

const contenderKey = item => item.kind === "local" ? "local:" + item.path : item.kind === "hub" ? "hub:" + item.id : "endpoint:" + item.url + "#" + item.model;
const contenderName = item => item.kind === "local" ? playgroundName(item.path) : item.kind === "hub" ? item.id : `${item.model} · ${item.url.replace(/^https?:\/\//, "")}`;
const QUESTION_COUNTS = [["8", "Quick", "8 questions each"], ["25", "Careful", "25 questions each"], ["100", "Thorough", "100 questions each"]];

function readContenders(state) {
  try {
    const list = JSON.parse(state.fields.contenders || "[]");
    return Array.isArray(list) ? list : [];
  } catch { return []; }
}

function renderEvalFields(tool, state) {
  const rows = Object.fromEntries(tool.fields.map(spec => [spec.key, taskField(spec, state)]));
  const input = key => rows[key].querySelector("#task-input-" + key);
  const set = (key, value) => {
    const field = input(key);
    field.value = value;
    state.fields[key] = value;
    field.dispatchEvent(new Event("input", { bubbles: true }));
  };
  // A model sent here from the Library or a run arrives as one contender.
  if (state.fields.model) {
    const item = { kind: "local", path: absolutePath(checkpointFolder(state.fields.model)) };
    const list = readContenders(state).filter(entry => contenderKey(entry) !== contenderKey(item));
    state.fields.contenders = JSON.stringify([...list, item]);
    delete state.fields.model;
    input("contenders").value = state.fields.contenders;
  }
  rows.contenders.hidden = true;
  rows.suites.hidden = true;
  rows["max-tasks"].hidden = true;

  // 1. Who answers.
  const chosen = element("div", "", "contender-list");
  const library = element("div", "", "contender-choices");
  const hubBox = element("input");
  hubBox.placeholder = "A Hugging Face model, e.g. HuggingFaceTB/SmolLM2-135M-Instruct";
  hubBox.setAttribute("aria-label", "Hugging Face model name");
  const urlBox = element("input");
  urlBox.placeholder = "Address, e.g. http://localhost:8000/v1";
  urlBox.setAttribute("aria-label", "Address of an OpenAI-compatible server");
  const nameBox = element("input");
  nameBox.placeholder = "Model name it serves";
  nameBox.setAttribute("aria-label", "Model name the address serves");
  for (const box of [hubBox, urlBox, nameBox]) { box.type = "text"; box.spellcheck = false; box.autocomplete = "off"; box.setAttribute("autocorrect", "off"); }
  const addNote = element("p", "", "flow-summary");
  const save = list => { set("contenders", JSON.stringify(list)); paint(); refreshReady(); };
  const add = item => {
    const list = readContenders(state);
    if (list.some(entry => contenderKey(entry) === contenderKey(item))) return false;
    save([...list, item]);
    return true;
  };
  const addHub = button("Add", () => {
    const id = hubBox.value.trim();
    if (!/^[\w.-]+\/[\w.-]+$/.test(id)) { addNote.textContent = "Use a name like org/model."; addNote.dataset.state = "error"; return; }
    addNote.textContent = ""; hubBox.value = ""; add({ kind: "hub", id });
  });
  const addUrl = button("Add", () => {
    const url = urlBox.value.trim(), model = nameBox.value.trim();
    if (!/^https?:\/\/\S+$/.test(url) || !model) { addNote.textContent = "An address needs its URL (http://…) and the name of the model it serves."; addNote.dataset.state = "error"; return; }
    addNote.textContent = ""; urlBox.value = ""; nameBox.value = ""; add({ kind: "endpoint", url, model });
  });
  hubBox.addEventListener("keydown", event => { if (event.key === "Enter") { event.preventDefault(); addHub.click(); } });
  nameBox.addEventListener("keydown", event => { if (event.key === "Enter") { event.preventDefault(); addUrl.click(); } });
  const hubRow = element("div", "", "contender-add");
  hubRow.append(hubBox, addHub);
  const urlRow = element("div", "", "contender-add");
  urlRow.append(urlBox, nameBox, addUrl);
  // Downloaded models run here like your own; a typed name or an address is asked as it is.
  const finder = hubModelFinder(path => add({ kind: "local", path }));
  const typed = element("p", "Or name any Hugging Face model, or a server that answers like OpenAI:", "training-hint");
  const elsewhere = buildOptionalSection("From Hugging Face or an address", [finder, typed, hubRow, urlRow, addNote]);
  elsewhere.classList.add("contender-elsewhere");
  // Open by itself only when the Library, once read, has no model that can answer.
  void loadLibrary().then(() => {
    if (!libraryItems.some(item => item.kind === "checkpoint" && promptable(item)) && !readContenders(state).length) elsewhere.open = true;
  }).catch(() => {});

  // 2. What they are asked: every bundled test, by subject, and searchable.
  const suiteSearch = element("input");
  suiteSearch.type = "search";
  suiteSearch.placeholder = "Search tests, like Rust, physics or tools";
  suiteSearch.setAttribute("aria-label", "Search tests");
  suiteSearch.spellcheck = false;
  suiteSearch.autocomplete = "off";
  suiteSearch.setAttribute("autocapitalize", "off");
  suiteSearch.setAttribute("autocorrect", "off");
  suiteSearch.addEventListener("input", () => paintSuites());
  const suitePicked = element("div", "", "suite-picked");
  const suiteCards = element("div", "", "suite-groups");
  // Making a test opens here, between the search and the list.
  const testSlot = element("div", "", "own-test-slot");
  const judges = () => {
    const seen = new Set(), found = [];
    for (const item of readContenders(state)) { seen.add(contenderKey(item)); found.push({ label: contenderName(item), contender: item }); }
    for (const item of libraryItems.filter(item => item.kind === "checkpoint" && promptable(item))) {
      const contender = { kind: "local", path: item.path };
      if (!seen.has(contenderKey(contender))) found.push({ label: item.name, contender });
    }
    return found;
  };
  const openTest = () => {
    if (testSlot.firstChild) return;
    makeTest.hidden = true;
    testSlot.append(ownTestPanel({
      judges,
      onClose: () => { makeTest.hidden = false; },
      onSaved: made => {
        makeTest.hidden = false;
        void loadOwnTests().then(() => {
          const picked = new Set((input("suites").value || "").split(",").filter(Boolean));
          picked.add("test:" + relativeTestPath(made.path));
          set("suites", allSuites().map(entry => entry.id).filter(id => picked.has(id)).join(","));
          paint();
          refreshReady();
        });
      },
    }));
  };
  const makeTest = button("Make a test", openTest, "flow-link");
  makeTest.prepend(uiIcon("plus"));
  suiteCards.setAttribute("role", "group");
  suiteCards.setAttribute("aria-label", "Tests");
  // 3. How many questions.
  const count = element("div", "", "device-options");
  count.setAttribute("role", "group");
  count.setAttribute("aria-label", "Questions per test");
  const countHint = element("p", "", "training-hint");
  const total = element("p", "", "flow-summary compare-total");

  function paint() {
    const list = readContenders(state);
    chosen.replaceChildren(...list.map(item => {
      const chip = element("span", "", "contender-chip");
      const icon = uiIcon(item.kind === "local" ? "layers" : item.kind === "hub" ? "cloud" : "globe");
      chip.append(icon, element("span", contenderName(item)));
      const remove = button("", () => save(list.filter(entry => contenderKey(entry) !== contenderKey(item))), "contender-remove");
      remove.setAttribute("aria-label", "Remove " + contenderName(item));
      remove.append(uiIcon("x"));
      chip.append(remove);
      return chip;
    }));
    if (!list.length) chosen.append(element("p", "Choose one or more models. Each one gets the same questions.", "training-hint"));
    const keys = new Set(list.map(contenderKey));
    const usable = libraryItems.filter(item => item.kind === "checkpoint" && promptable(item) && !keys.has("local:" + item.path));
    library.replaceChildren(...usable.slice(0, 6).map(item => {
      const pick = button("", () => add({ kind: "local", path: item.path }), "contender-choice");
      pick.append(uiIcon("plus"), element("strong", item.name), element("span", libraryMeta(item), "picker-meta"));
      return pick;
    }));
    paintSuites();
    const picked = new Set((input("suites").value || "").split(",").filter(Boolean));
    const questions = input("max-tasks").value || "8";
    count.replaceChildren(...QUESTION_COUNTS.map(([value, label, hint]) => {
      const option = button(label, () => { set("max-tasks", value); paint(); });
      option.setAttribute("aria-pressed", String(questions === value));
      option.title = hint;
      return option;
    }));
    countHint.textContent = (QUESTION_COUNTS.find(([value]) => value === questions)?.[2] || `${questions} questions each`)
      + ". More questions take longer but say more.";
    const answers = list.length * picked.size * Number(questions);
    total.textContent = answers ? `${list.length} model${list.length === 1 ? "" : "s"} × ${picked.size} test${picked.size === 1 ? "" : "s"} × ${questions} questions = ${answers.toLocaleString()} answers` : "";
  }
  function paintSuites() {
    const picked = new Set((input("suites").value || "").split(",").filter(Boolean));
    const choose = ids => {
      set("suites", allSuites().map(entry => entry.id).filter(id => ids.has(id)).join(","));
      paint();
      refreshReady();
    };
    const chosen = allSuites().filter(suite => picked.has(suite.id));
    suitePicked.replaceChildren();
    if (chosen.length) {
      suitePicked.append(element("span", `${chosen.length} chosen: ${chosen.map(suite => suite.title).join(", ")}`));
      const clear = button("Clear", () => choose(new Set()), "small");
      suitePicked.append(clear);
    }
    if (!evalSuites) { suiteCards.replaceChildren(element("p", "Reading the tests…", "training-hint")); return; }
    const words = suiteSearch.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
    const matches = suite => words.every(word => [suite.title, suite.text, suite.source, suite.group].join(" ").toLowerCase().includes(word));
    const everything = allSuites();
    const groups = [...new Set(everything.map(suite => suite.group))];
    suiteCards.replaceChildren(...groups.map(group => {
      const members = everything.filter(suite => suite.group === group && matches(suite));
      if (!members.length) return null;
      const section = element("section", "", "suite-group");
      const head = element("div", "", "suite-group-head");
      const count = members.filter(suite => picked.has(suite.id)).length;
      head.append(element("strong", group), element("span", count ? `${count} of ${members.length} chosen` : "", "picker-meta"));
      const cards = element("div", "", "suite-cards");
      cards.append(...members.map(suite => {
        const card = button("", () => {
          picked.has(suite.id) ? picked.delete(suite.id) : picked.add(suite.id);
          choose(picked);
        }, "method-card suite-card");
        card.setAttribute("aria-pressed", String(picked.has(suite.id)));
        card.disabled = Boolean(suite.unavailable) && !picked.has(suite.id);
        const meta = suite.unavailable || suite.meta || `${suite.count.toLocaleString()} questions · ${suite.source}`;
        card.append(element("strong", suite.title), element("span", suite.text), element("span", meta, suite.unavailable ? "picker-meta suite-unavailable" : "picker-meta"));
        if (suite.unavailable) card.title = suite.unavailable;
        return card;
      }));
      section.append(head, cards);
      return section;
    }).filter(Boolean));
    if (!suiteCards.children.length) suiteCards.append(element("p", `No test matches “${suiteSearch.value.trim()}”.`, "empty-result"));
  }
  if (!ownTests) void loadOwnTests().then(paint).catch(() => { ownTests = []; });
  if (!evalSuites) invoke("eval_suites").then(found => { evalSuites = found; paint(); }).catch(() => { evalSuites = []; paint(); });
  void loadLibrary().then(paint).catch(() => {});
  paint();
  const more = buildOptionalSection("More", [rows.output], Boolean(state.fields.output));
  return [
    flowStep(1, "Who answers", "", chosen, library, elsewhere, rows.contenders),
    flowStep(2, "What they are asked", "Pick bundled tests or your own. Every model gets the same questions.", suiteSearch, makeTest, testSlot, suitePicked, suiteCards, rows.suites),
    flowStep(3, "How many questions", "", count, countHint, total, rows["max-tasks"]),
    more,
  ];
}

// While it runs: which pair is being tested, and the scores so far.
function comparisonProgress(lines) {
  const testing = lines.findLast(line => /^Testing .+ \((\d+) of (\d+)\)$/.test(line));
  const scores = lines.map(line => line.match(/^Score: (.+) · (\S+) · (\d+)\/(\d+)$/)).filter(Boolean);
  const errors = lines.map(line => line.match(/^Error: (.+) on (\S+): (.+)$/)).filter(Boolean);
  if (!testing && !scores.length) return [];
  const blocks = [];
  if (testing) {
    const [, step, of] = testing.match(/\((\d+) of (\d+)\)$/);
    const progress = element("progress");
    progress.max = Number(of);
    progress.value = Number(step) - 1 + (scores.length >= Number(step) ? 1 : 0);
    progress.setAttribute("aria-label", "Comparison progress");
    blocks.push(element("p", testing.replace(/ \(\d+ of \d+\)$/, "…"), "flow-summary"), progress);
  }
  if (scores.length || errors.length) {
    const list = element("ul", "", "result-list");
    for (const [, model, suite, right, of] of scores) {
      const row = element("li");
      row.append(element("span", `${model} · ${suiteTitle(suite)}`), element("strong", `${right}/${of}`, Number(right) === Number(of) ? "badge pass" : "badge"));
      list.append(row);
    }
    for (const [, model, suite, message] of errors) {
      const row = element("li");
      row.append(element("span", `${model} · ${suiteTitle(suite)}`), element("strong", "Could not run", "badge fail"));
      row.title = message;
      list.append(row);
    }
    blocks.push(list);
  }
  return blocks;
}

const suiteTitle = id => allSuites().find(suite => suite.id === id)?.title || id.replace(/^test:tests\//, "").replace(/\.json$/, "");
// The workspace-relative path a test is named by, so its id has no spaces of the folder above it.
const relativeTestPath = path => { const at = path.lastIndexOf("/tests/"); return at >= 0 ? path.slice(at + 1) : path; };

// After it ran: the score table, then each question with every model's answer.
function comparisonBlocks(found, state) {
  const models = found.models.map(model => model.name);
  const suites = found.suites;
  const table = element("table", "", "compare-table");
  const head = table.createTHead().insertRow();
  head.append(element("th", "Model"), ...suites.map(suite => element("th", suite.title)), element("th", "Overall"));
  const body = table.createTBody();
  const overall = name => {
    const cells = Object.values(found.scores[name] || {}).filter(cell => !cell.error);
    const right = cells.reduce((sum, cell) => sum + cell.correct, 0), of = cells.reduce((sum, cell) => sum + cell.total, 0);
    return of ? right / of : -1;
  };
  const best = Math.max(...models.map(overall));
  for (const name of [...models].sort((a, b) => overall(b) - overall(a))) {
    const row = body.insertRow();
    const who = element("th", name);
    who.scope = "row";
    row.append(who);
    for (const suite of suites) {
      const cell = row.insertCell();
      const score = found.scores[name]?.[suite.id];
      if (!score) { cell.textContent = "–"; continue; }
      if (score.error) {
        cell.append(element("span", "Could not run", "badge fail"));
        cell.title = explainFailure(score.error);
        continue;
      }
      const share = score.total ? score.correct / score.total : 0;
      const bar = element("span", "", "compare-bar");
      const fill = element("span", "", "score-fill");
      fill.style.width = (100 * share) + "%";
      bar.append(fill);
      cell.append(element("strong", `${Math.round(100 * share)}%`), element("span", ` ${score.correct}/${score.total}`, "picker-meta"), bar);
    }
    const all = overall(name);
    const total = row.insertCell();
    total.append(element("strong", all < 0 ? "–" : `${Math.round(100 * all)}%`, all === best && models.length > 1 && all > 0 ? "badge pass" : ""));
  }
  const blocks = [table];
  const failures = models.flatMap(name => suites.map(suite => [name, suite, found.scores[name]?.[suite.id]?.error]).filter(([, , error]) => error));
  for (const [name, suite, error] of failures) blocks.push(element("p", `${name} could not run ${suite.title.toLowerCase()}: ${explainFailure(error)}`, "score-note"));

  // Questions: one test at a time, and by default the ones where the models disagree.
  state.compareSuite = suites.some(suite => suite.id === state.compareSuite) ? state.compareSuite : suites[0]?.id;
  const tabs = element("div", "", "device-options compare-tabs");
  tabs.setAttribute("role", "group");
  tabs.setAttribute("aria-label", "Test to read");
  for (const suite of suites) {
    const tab = button(suite.title, () => { state.compareSuite = suite.id; taskResult(state); });
    tab.setAttribute("aria-pressed", String(state.compareSuite === suite.id));
    tabs.append(tab);
  }
  const rows = found.cases[state.compareSuite] || [];
  const differ = row => new Set(Object.values(row.answers).map(answer => answer.correct)).size > 1;
  const anyDiffer = models.length > 1 && rows.some(differ);
  state.compareFilter ??= "all";
  const filter = element("div", "", "device-options compare-filter");
  for (const [key, label] of [["all", "All questions"], ["differ", "Where they differ"], ["right", "Someone got it right"]]) {
    if (key === "differ" && !anyDiffer) continue;
    if (key === "right" && !rows.some(row => Object.values(row.answers).some(answer => answer.correct))) continue;
    const option = button(label, () => { state.compareFilter = key; taskResult(state); });
    option.setAttribute("aria-pressed", String(state.compareFilter === key));
    filter.append(option);
  }
  const shown = rows.filter(row => state.compareFilter === "differ" ? differ(row)
    : state.compareFilter === "right" ? Object.values(row.answers).some(answer => answer.correct) : true);
  const list = element("div", "", "compare-cases");
  for (const row of shown.slice(0, 40)) {
    const card = element("article", "", "compare-case");
    card.append(element("p", row.question || questionOf(row.prompt), row.question ? "comparison-prompt compare-question" : "comparison-prompt"));
    if (row.expected) card.append(element("p", `Wanted: ${row.expected}`, "comparison-wanted"));
    const answers = element("div", "", "compare-answers");
    answers.style.setProperty("--models", String(models.length));
    for (const name of models) {
      const answer = row.answers[name];
      const side = element("div", "", "comparison-side");
      const label = element("div", "", "compare-answer-head");
      label.append(element("span", name), element("span", !answer ? "No answer" : answer.correct ? "Right" : "Not right", answer?.correct ? "badge pass" : "badge"));
      side.append(label);
      if (answer && !answer.correct && answer.why) side.append(element("p", answer.why, "compare-why"));
      side.append(element("pre", (answer?.text || "").trim() || "(no answer)"));
      answers.append(side);
    }
    card.append(answers);
    list.append(card);
  }
  if (!shown.length) list.append(element("p", state.compareFilter === "right" ? "No model got any of these right." : "Nothing to show here.", "empty-result"));
  if (shown.length > 40) list.append(element("p", `Showing 40 of ${shown.length}.`, "picker-meta"));
  blocks.push(element("strong", "The questions"), tabs, ...(filter.children.length > 1 ? [filter] : []), list);
  return blocks;
}

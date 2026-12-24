// Evaluation as a comparison: pick who answers (Library models, Hugging Face models, addresses),
// pick what they are asked, and read a table of scores with every answer beside the others.
let evalSuites;
let ownTests;  // your own tests in the workspace, as Evaluation lists them
const loadOwnTests = () => invoke("own_tests", { action: "list", request: {} }).then(found => { ownTests = found; return found; });
// Bundled suites and your own tests, in one list for choosing and naming.
const allSuites = () => [...(ownTests || []).map(test => ({ ...test, group: "Your tests", ...(test.grade === "text"
  ? { text: "Which model predicts it best.", meta: `${test.count.toLocaleString()} characters · ${test.source}` }
  : { text: `Graded by ${gradeName(test.grade).toLowerCase()}.`, meta: `${test.count.toLocaleString()} questions · ${test.source}` }) })),
  ...(evalSuites || [])];
// The bundled tests and your own, read once, so any screen can name a test by its id.
const loadSuiteNames = () => Promise.all([
  evalSuites ? evalSuites : invoke("eval_suites").then(found => { evalSuites = found; }).catch(() => { evalSuites = []; }),
  ownTests ? ownTests : loadOwnTests().catch(() => { ownTests = []; }),
]);
const suiteNamesKnown = () => Boolean(evalSuites && ownTests);
const isText = id => allSuites().find(suite => suite.id === id)?.grade === "text";
// How much of a text each choice of size reads, as Quick, Careful and Thorough ask more questions.
const TEXT_TOKENS = { 8: "2,000", 25: "8,000", 100: "32,000" };
const bits = value => value.toFixed(value < 10 ? 2 : 1);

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
    const texts = [...picked].filter(isText).length, tests = picked.size - texts;
    const each = QUESTION_COUNTS.find(([value]) => value === questions)?.[2] || `${questions} questions each`;
    const reads = `the first ${TEXT_TOKENS[questions] || "few thousand"} tokens of each text`;
    const said = !texts ? each : tests ? `${each}, and ${reads}` : reads[0].toUpperCase() + reads.slice(1);
    countHint.textContent = `${said}. More takes longer but says more.`;
    const answers = list.length * tests * Number(questions);
    total.textContent = !list.length || !picked.size ? ""
      : [answers ? `${list.length} model${list.length === 1 ? "" : "s"} × ${tests} test${tests === 1 ? "" : "s"} × ${questions} questions = ${answers.toLocaleString()} answers` : "",
         texts ? `${list.length} model${list.length === 1 ? "" : "s"} × ${texts} text${texts === 1 ? "" : "s"} to read` : ""].filter(Boolean).join(" · ");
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
  const timing = lines.findLast(line => /^Timing /.test(line));
  const timingNow = timing && lines.lastIndexOf(timing) > lines.lastIndexOf(testing);
  const scores = lines.map(line => line.match(/^Score: (.+) · (\S+) · (?:(\d+)\/(\d+)|([\d.]+) bits per byte)$/)).filter(Boolean);
  const errors = lines.map(line => line.match(/^Error: (.+) on (\S+): (.+)$/)).filter(Boolean);
  if (!testing && !scores.length) return [];
  const blocks = [];
  if (testing) {
    const [, step, of] = testing.match(/\((\d+) of (\d+)\)$/);
    const progress = element("progress");
    progress.max = Number(of);
    progress.value = Number(step) - 1 + (scores.length >= Number(step) ? 1 : 0);
    progress.setAttribute("aria-label", "Comparison progress");
    if (timingNow) progress.value = progress.max;
    blocks.push(element("p", timingNow ? `${timing}: how fast it writes…` : testing.replace(/ \(\d+ of \d+\)$/, "…"), "flow-summary"), progress);
  }
  if (scores.length || errors.length) {
    const list = element("ul", "", "result-list");
    for (const [, model, suite, right, of, perByte] of scores) {
      const row = element("li");
      row.append(element("span", `${model} · ${suiteTitle(suite)}`), perByte
        ? element("strong", `${bits(Number(perByte))} bits per byte`, "badge")
        : element("strong", `${right}/${of}`, Number(right) === Number(of) ? "badge pass" : "badge"));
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
  const measured = suite => found.texts?.[suite.id] || models.some(name => found.scores[name]?.[suite.id]?.bits_per_byte != null);
  const asked = suites.filter(suite => !measured(suite));
  const timed = found.speed && Object.values(found.speed).some(speed => !speed.error);
  head.append(element("th", "Model"), ...suites.map(suite => element("th", suite.title)), ...(asked.length ? [element("th", "Overall")] : []),
    ...(timed ? [element("th", "Speed")] : []));
  const fastest = timed ? Math.max(...Object.values(found.speed).map(speed => speed.words_per_second ?? 0)) : 0;
  const body = table.createTBody();
  // The model least surprised by each text.
  const leastSurprised = Object.fromEntries(suites.filter(measured).map(suite => [suite.id,
    Math.min(...models.map(name => found.scores[name]?.[suite.id]?.bits_per_byte ?? Infinity))]));
  const overall = name => {
    const cells = Object.values(found.scores[name] || {}).filter(cell => !cell.error && cell.total != null);
    const right = cells.reduce((sum, cell) => sum + cell.correct, 0), of = cells.reduce((sum, cell) => sum + cell.total, 0);
    return of ? right / of : -1;
  };
  const best = Math.max(...models.map(overall));
  const firstText = suites.find(measured);
  const order = asked.length ? (a, b) => overall(b) - overall(a)
    : (a, b) => (found.scores[a]?.[firstText.id]?.bits_per_byte ?? Infinity) - (found.scores[b]?.[firstText.id]?.bits_per_byte ?? Infinity);
  const ranked = [...models].sort(order);
  for (const name of ranked) {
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
      if (score.bits_per_byte != null) {
        // The bar is how far below a blind guess the model came: full means it was never surprised.
        const better = score.blind_bits_per_byte ? Math.max(0, 1 - score.bits_per_byte / score.blind_bits_per_byte) : 0;
        const bar = element("span", "", "compare-bar");
        const fill = element("span", "", "score-fill");
        fill.style.width = (100 * better) + "%";
        bar.append(fill);
        const best = models.length > 1 && score.bits_per_byte === leastSurprised[suite.id];
        cell.append(element("strong", bits(score.bits_per_byte), best ? "badge pass" : ""), element("span", " bits per byte", "picker-meta"), bar);
        cell.title = `Perplexity ${score.perplexity.toLocaleString()} over ${score.tokens.toLocaleString()} tokens`
          + (score.blind_bits_per_byte ? `. Guessing blindly: ${bits(score.blind_bits_per_byte)} bits per byte.` : "");
        continue;
      }
      const share = score.total ? score.correct / score.total : 0;
      const bar = element("span", "", "compare-bar");
      const fill = element("span", "", "score-fill");
      fill.style.width = (100 * share) + "%";
      bar.append(fill);
      cell.append(element("strong", `${Math.round(100 * share)}%`), element("span", ` ${score.correct}/${score.total}`, "picker-meta"), bar);
    }
    if (!asked.length) {
      if (timed) speedCell(row, found.speed[name], fastest, models.length > 1);
      continue;
    }
    const all = overall(name);
    const total = row.insertCell();
    total.append(element("strong", all < 0 ? "–" : `${Math.round(100 * all)}%`, all === best && models.length > 1 && all > 0 ? "badge pass" : ""));
    if (timed) speedCell(row, found.speed[name], fastest, models.length > 1);
  }
  const blocks = [table];
  const weighed = timed && weighSpeed(found, ranked, asked.length ? overall : null);
  if (weighed) blocks.push(element("p", weighed, "compare-verdict"));
  if (firstText) blocks.push(element("p", "Bits per byte: how many yes-or-no guesses each letter of a text cost the model. "
    + "Lower is better, and the bar shows how far below a blind guess it came.", "score-note"));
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
  if (found.texts?.[state.compareSuite]) {
    blocks.push(element("strong", "The text", "compare-heading"), tabs, ...textBlocks(found, state, models));
    return blocks;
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

// A measured text: tinted by how surprised the chosen model was, and the passages it found hardest.
function textBlocks(found, state, models) {
  const entry = found.texts[state.compareSuite];
  const read = models.filter(name => entry.models[name]);
  if (!read.length) return [element("p", "No model could read this text.", "empty-result")];
  state.compareReader = read.includes(state.compareReader) ? state.compareReader : read[0];
  const blocks = [];
  if (read.length > 1) {
    const pick = element("div", "", "device-options compare-filter");
    pick.setAttribute("role", "group");
    pick.setAttribute("aria-label", "Whose surprise to show");
    for (const name of read) {
      const option = button(name, () => { state.compareReader = name; taskResult(state); });
      option.setAttribute("aria-pressed", String(state.compareReader === name));
      pick.append(option);
    }
    blocks.push(pick);
  }
  const text = entry.text;
  const map = entry.models[state.compareReader].map || [];
  const shown = element("p", "", "surprise-text");
  // Shaded against this model's own range, so its easy and hard words stand apart even when it knows little.
  const costs = map.map(([, , cost]) => cost).sort((a, b) => a - b);
  const low = costs[Math.floor(costs.length * 0.1)] ?? 0, high = costs[Math.floor(costs.length * 0.9)] ?? 1;
  let at = 0;
  for (const [start, end, cost] of map) {
    if (start < at || start >= text.length) continue;
    if (start > at) shown.append(text.slice(at, start));
    const piece = element("span", text.slice(start, end), "surprise");
    piece.style.setProperty("--surprise", String(Math.max(0, Math.min(1, (cost - low) / Math.max(0.01, high - low)))));
    piece.title = `${bits(cost)} bits`;
    shown.append(piece);
    at = end;
  }
  const mapped = at;
  if (mapped < text.length) shown.append(text.slice(mapped, Math.max(mapped, Math.min(text.length, 3000))));
  blocks.push(element("p", "Darker words surprised this model more than the rest of the text did. Hold the pointer on a word to see by how much.", "training-hint"), shown);

  // The hardest passages for the chosen model, with every model's score beside them.
  const own = entry.models[state.compareReader].passages || [];
  const hardest = own.length < 3 ? [] : [...own].filter(([start, end]) => text.slice(start, end).trim().length > 20)
    .sort((a, b) => b[2] - a[2]).slice(0, 5);
  if (hardest.length) {
    blocks.push(element("strong", "Hardest passages", "compare-heading"));
    const list = element("div", "", "compare-cases");
    for (const [start, end] of hardest) {
      const card = element("article", "", "compare-case");
      card.append(element("p", text.slice(start, end), "comparison-prompt compare-question"));
      const scores = element("div", "", "compare-passage-scores");
      for (const name of read) {
        const match = (entry.models[name].passages || []).find(([from]) => from === start);
        const line = element("span", "", "compare-answer-head");
        line.append(element("span", name), element("strong", match ? `${bits(match[2])} bits per byte` : "Not read", "badge"));
        scores.append(line);
      }
      card.append(scores);
      list.append(card);
    }
    blocks.push(list);
  }
  return blocks;
}

// How fast a model writes, and how soon it starts. The Speed column comes after Overall.
function speedCell(row, speed, fastest, mark) {
  const target = row.insertCell();
  if (!speed) { target.textContent = "–"; return; }
  if (speed.error) {
    target.append(element("span", "Not timed", "picker-meta"));
    target.title = speed.error;
    return;
  }
  const best = mark && speed.words_per_second === fastest;
  target.classList.add("compare-speed");
  target.append(element("strong", Math.round(speed.words_per_second).toLocaleString(), best ? "badge pass" : ""),
    element("span", " words/s", "picker-meta"));
  target.title = "Words a second, counting six characters as a word, so models with different tokenizers compare.";
  const start = speed.first_seconds;
  if (start != null) target.append(element("span", start < 0.1 ? "starts at once" : `starts after ${start.toFixed(start < 10 ? 1 : 0)} s`, "compare-start"));
}

// One sentence that weighs being right against being quick. A leader is named only when it is ahead.
function weighSpeed(found, ranked, overall) {
  const speeds = ranked.map(name => [name, found.speed?.[name]?.words_per_second]).filter(([, value]) => value);
  if (ranked.length < 2 || speeds.length < 2) return "";
  const [quick, quickest] = speeds.reduce((a, b) => (b[1] > a[1] ? b : a));
  const [slow, slowest] = speeds.reduce((a, b) => (b[1] < a[1] ? b : a));
  const times = value => value >= 1.5 ? `${value < 10 ? value.toFixed(1).replace(/\.0$/, "") : Math.round(value)} times as fast as` : "a little faster than";
  // Quality: the share right over the question tests, or else how well the first text was predicted.
  const text = !overall && found.suites.find(suite => found.texts?.[suite.id]);
  const quality = name => overall ? overall(name) : -(found.scores[name]?.[text?.id]?.bits_per_byte ?? Infinity);
  const values = ranked.map(quality).filter(Number.isFinite).sort((a, b) => b - a);
  const best = ranked[0];
  const leads = values.length > 1 && values[0] > values[1] && (!overall || values[0] > 0);
  if (!leads) return `${quick} is the fastest, ${times(quickest / slowest)} ${slow}. None ${overall ? "is right more often" : "predicts your text better"} than the others.`;
  const right = overall ? `is right most often (${Math.round(100 * overall(best))}%)` : "predicts your text best";
  if (quick === best) return `${best} ${right}, and it is also the fastest.`;
  const own = found.speed?.[best]?.words_per_second;
  return `${best} ${right}. ${quick} is ${own ? times(quickest / own) : "faster than"} ${best}${overall && overall(quick) >= 0 ? `, at ${Math.round(100 * overall(quick))}% right` : ""}.`;
}

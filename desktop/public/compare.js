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

const contenderKey = item => item.kind === "local" ? "local:" + item.path : item.kind === "blueprint" ? "blueprint:" + item.path
  : item.kind === "hub" ? "hub:" + item.id : "endpoint:" + item.url + "#" + item.model;
const contenderName = item => item.kind === "local" ? playgroundName(item.path) : item.kind === "blueprint" ? item.name
  : item.kind === "hub" ? item.id : `${item.model} · ${item.url.replace(/^https?:\/\//, "")}`;
// Blueprint models in the workspace; classifiers are compared with classifiers, on examples they never saw.
let blueprintModels;
const loadBlueprintModels = () => invoke("blueprint_models").then(found => { blueprintModels = found; return found; });
const UNSEEN = "unseen";
const isUnseen = id => id === UNSEEN || id.startsWith(UNSEEN + ":");
const EXAMPLE_COUNTS = { 8: 100, 25: 400, 100: 1000 };
// Blueprint models come in families that are compared only with their own kind.
const familyOf = item => item.family || "classifier";
const FAMILY = {
  classifier: { plural: "Classifiers", one: "classifier", file: "table", unit: "examples",
    card: "New examples Télos makes of the same classes, or the rows kept back from its own table.",
    yours: "Your table: numbers in each row, the class last.", each: "Every row is a test",
    shown: "Every classifier is shown the same kind of examples, ones it never trained on.",
    hint: "A table only has the rows that were kept back." },
  forecaster: { plural: "Forecasters", one: "forecaster", file: "series", unit: "steps",
    card: "The last fifth of its own series, which training never saw, or new waves like the ones it learned.",
    yours: "Your series: one row per step, a number in each column.", each: "Every step is a test",
    shown: "Every forecaster predicts the same steps, ones it never trained on, each from the real steps before it.",
    hint: "A series only has its last fifth." },
  cleaner: { plural: "Cleaners", one: "cleaner", file: "file", unit: "examples",
    card: "New noisy examples of the kind it learned, or the ones kept back from its own file, to clean up.",
    yours: "Your file: sound, video, points or pictures of the kind it learned.", each: "Every example is a test",
    shown: "Every cleaner is given the same noisy examples, ones it never trained on, and compared with the clean originals.",
    hint: "A file only has the one in five kept back." },
  maker: { plural: "Makers", one: "maker", file: "folder", unit: "examples", made: true, counts: { 8: 48, 25: 128, 100: 256 },
    card: "It makes new examples, and they are set beside real ones it never trained on.",
    yours: "Your pictures, to set beside what it makes.", each: "Compared with all of them",
    shown: "Every maker makes the same number of examples, and they are set beside the same real ones.",
    hint: "Making more says more about variety." },
};
const QUESTION_COUNTS = [["8", "Quick", "8 questions each"], ["25", "Careful", "25 questions each"], ["100", "Thorough", "100 questions each"]];

function readContenders(state) {
  try {
    const list = JSON.parse(state.fields.contenders || "[]");
    return Array.isArray(list) ? list : [];
  } catch { return []; }
}

// Picking a test redraws the cards, and the page jumped back to the top. Every scrolled box
// above the cards keeps its position, and the clicked card keeps focus.
function keepPlace(anchor, redraw) {
  const boxes = [];
  for (let box = anchor; box; box = box.parentElement) if (box.scrollTop) boxes.push([box, box.scrollTop]);
  const root = document.scrollingElement, top = root?.scrollTop ?? 0;
  const key = document.activeElement?.dataset?.suite;
  redraw();
  const restore = () => {
    for (const [box, at] of boxes) box.scrollTop = at;
    if (root) root.scrollTop = top;
  };
  restore();
  if (key) [...anchor.querySelectorAll("[data-suite]")].find(el => el.dataset.suite === key)?.focus({ preventScroll: true });
  requestAnimationFrame(restore);
}

// The share of a text's sampled runs found word for word in a model's training data that
// counts as it having been trained on that text.
const SEEN_SHARE = 0.25;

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
  const save = list => {
    set("contenders", JSON.stringify(list));
    // Tests follow the family: classifiers get examples they never saw, language models questions and texts.
    const classifying = list.some(item => item.kind === "blueprint");
    const ids = (input("suites").value || "").split(",").filter(Boolean);
    const kept = ids.filter(id => isUnseen(id) === classifying);
    if (classifying && !kept.length) kept.push(UNSEEN);
    if (kept.join(",") !== ids.join(",")) set("suites", kept.join(","));
    paint();
    refreshReady();
  };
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
      const icon = uiIcon(item.kind === "local" || item.kind === "blueprint" ? "layers" : item.kind === "hub" ? "cloud" : "globe");
      chip.append(icon, element("span", contenderName(item)));
      const remove = button("", () => save(list.filter(entry => contenderKey(entry) !== contenderKey(item))), "contender-remove");
      remove.setAttribute("aria-label", "Remove " + contenderName(item));
      remove.append(uiIcon("x"));
      chip.append(remove);
      return chip;
    }));
    if (!list.length) chosen.append(element("p", "Choose one or more models. Each one gets the same questions.", "training-hint"));
    const keys = new Set(list.map(contenderKey));
    const classifying = list.some(item => item.kind === "blueprint"), talking = list.some(item => item.kind !== "blueprint");
    const family = classifying ? familyOf(list.find(item => item.kind === "blueprint")) : null;
    const usable = classifying ? [] : libraryItems.filter(item => item.kind === "checkpoint" && promptable(item) && !keys.has("local:" + item.path));
    const testable = (blueprintModels || []).filter(item => item.family);
    const classifiers = talking ? [] : testable.filter(item => (!family || item.family === family) && !keys.has("blueprint:" + item.path));
    const picks = [...usable.map(item => {
      const pick = button("", () => add({ kind: "local", path: item.path }), "contender-choice");
      pick.append(uiIcon("plus"), element("strong", item.name), element("span", libraryMeta(item), "picker-meta"));
      return pick;
    }), ...classifiers.map(item => {
      const pick = button("", () => add({ kind: "blueprint", path: item.path, name: item.name, family: item.family }), "contender-choice");
      pick.append(uiIcon("plus"), element("strong", item.name), element("span", `${item.kind} · ${item.steps} updates`, "picker-meta"));
      return pick;
    })];
    // Ten at first; the rest one click away, so none is out of reach.
    const shown = state.allChoices || picks.length <= 12 ? picks : picks.slice(0, 10);
    library.replaceChildren(...shown);
    if (shown.length < picks.length) {
      const more = button(`Show ${picks.length - shown.length} more`, () => { state.allChoices = true; paint(); }, "contender-more");
      more.type = "button";
      library.append(more);
    }
    const other = classifying ? libraryItems.some(item => item.kind === "checkpoint" && promptable(item)) || testable.some(item => item.family !== family)
      : talking && testable.length;
    if (other) library.append(element("p", classifying ? `${FAMILY[family].plural} are compared with ${FAMILY[family].plural.toLowerCase()}. Remove them to compare other models.`
      : "Language models are compared with language models. Remove them to compare Blueprint models.", "training-hint contender-family"));
    elsewhere.hidden = classifying;
    paintSuites();
    const picked = new Set((input("suites").value || "").split(",").filter(Boolean));
    const questions = input("max-tasks").value || "8";
    if (classifying) {
      const words = FAMILY[family], counts = words.counts || EXAMPLE_COUNTS;
      const examples = counts[questions] || counts[8];
      count.replaceChildren(...QUESTION_COUNTS.map(([value, label]) => {
        const option = button(label, () => { set("max-tasks", value); paint(); });
        option.setAttribute("aria-pressed", String(questions === value));
        option.title = words.made ? `It makes ${counts[value]}` : `${counts[value]} ${words.unit} each`;
        return option;
      }));
      countHint.textContent = words.made ? `Each one makes ${examples.toLocaleString()}. ${words.hint}` : `Up to ${examples.toLocaleString()} ${words.unit} each. ${words.hint}`;
      total.textContent = list.length && picked.size ? `${list.length} ${words.one}${list.length === 1 ? "" : "s"} × ${picked.size} test${picked.size === 1 ? "" : "s"}` : "";
      return;
    }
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
    // A test with fewer questions than asked for gives all it has.
    const asked = [...picked].filter(id => !isText(id)).map(id => Math.min(Number(questions), allSuites().find(suite => suite.id === id)?.count ?? Number(questions)));
    const perModel = asked.reduce((sum, count) => sum + count, 0), answers = list.length * perModel;
    const models = `${list.length} model${list.length === 1 ? "" : "s"}`, testWords = `${tests} test${tests === 1 ? "" : "s"}`;
    const asking = asked.every(count => count === Number(questions)) ? `${testWords} × ${questions} questions` : `${perModel.toLocaleString()} questions from ${testWords}`;
    total.textContent = !list.length || !picked.size ? ""
      : [answers ? `${models} × ${asking} = ${answers.toLocaleString()} answers` : "",
         texts ? `${list.length} model${list.length === 1 ? "" : "s"} × ${texts} text${texts === 1 ? "" : "s"} to read` : ""].filter(Boolean).join(" · ");
  }
  function paintSuites() {
    const picked = new Set((input("suites").value || "").split(",").filter(Boolean));
    const classifying = readContenders(state).some(item => item.kind === "blueprint");
    suiteSearch.hidden = classifying;
    makeTest.hidden = classifying || Boolean(testSlot.firstChild);
    if (classifying) { paintUnseen(picked); return; }
    const choose = ids => keepPlace(suiteCards, () => {
      set("suites", allSuites().map(entry => entry.id).filter(id => ids.has(id)).join(","));
      paint();
      refreshReady();
    });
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
        card.dataset.suite = suite.id;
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
  // A classifier's tests: examples it never saw, and any table of yours.
  function paintUnseen(picked) {
    suitePicked.replaceChildren();
    const toggle = id => keepPlace(suiteCards, () => {
      picked.has(id) ? picked.delete(id) : picked.add(id);
      set("suites", [...picked].join(","));
      paint();
      refreshReady();
    });
    const card = (id, title, text, meta) => {
      const pick = button("", () => toggle(id), "method-card suite-card");
      pick.setAttribute("aria-pressed", String(picked.has(id)));
      pick.append(element("strong", title), element("span", text), element("span", meta, "picker-meta"));
      return pick;
    };
    const words = FAMILY[familyOf(readContenders(state).find(item => item.kind === "blueprint") || {})];
    const cards = element("div", "", "suite-cards");
    cards.append(card(UNSEEN, "Examples it never saw", words.card, "Made for each model"));
    for (const id of picked) if (id.startsWith(UNSEEN + ":")) {
      const path = id.slice(UNSEEN.length + 1);
      cards.append(card(id, path.split(/[\\/]/).pop(), words.yours, words.each));
    }
    const browse = button(`Test on a ${words.file} of yours…`, async () => {
      const path = await invoke("pick_tool_path", { folder: words.file === "folder" }).catch(() => null);
      if (path) { picked.add(UNSEEN + ":" + path); set("suites", [...picked].join(",")); paint(); refreshReady(); }
    }, "flow-link");
    browse.prepend(uiIcon("plus"));
    const section = element("section", "", "suite-group");
    const head = element("div", "", "suite-group-head");
    head.append(element("strong", "For " + words.plural.toLowerCase()));
    section.append(head, cards, browse);
    suiteCards.replaceChildren(section);
  }
  if (!blueprintModels) void loadBlueprintModels().then(paint).catch(() => { blueprintModels = []; });
  if (!ownTests) void loadOwnTests().then(paint).catch(() => { ownTests = []; });
  if (!evalSuites) invoke("eval_suites").then(found => { evalSuites = found; paint(); }).catch(() => { evalSuites = []; paint(); });
  void loadLibrary().then(paint).catch(() => {});
  paint();
  const more = buildOptionalSection("More", [rows.output], Boolean(state.fields.output));
  const asked = flowStep(2, "What they are asked", "Pick bundled tests or your own. Every model gets the same questions.", suiteSearch, makeTest, testSlot, suitePicked, suiteCards, rows.suites);
  const howMany = flowStep(3, "How many questions", "", count, countHint, total, rows["max-tasks"]);
  // Classifiers are shown examples, not asked questions; the steps say so.
  const wording = () => {
    const classifying = readContenders(state).some(item => item.kind === "blueprint");
    asked.querySelector(".flow-head strong").textContent = classifying ? "What they are shown" : "What they are asked";
    const words = classifying && FAMILY[familyOf(readContenders(state).find(item => item.kind === "blueprint"))];
    asked.querySelector(":scope > .training-hint").textContent = classifying ? words.shown : "Pick bundled tests or your own. Every model gets the same questions.";
    howMany.querySelector(".flow-head strong").textContent = classifying ? `How many ${words.unit}` : "How many questions";
  };
  wording();
  chosen.addEventListener("click", () => queueMicrotask(wording));
  library.addEventListener("click", () => queueMicrotask(wording));
  return [flowStep(1, "Who answers", "", chosen, library, elsewhere, rows.contenders), asked, howMany, more];
}

// While it runs: which pair is being tested, and the scores so far.
function comparisonProgress(lines) {
  const testing = lines.findLast(line => /^Testing .+ \((\d+) of (\d+)\)$/.test(line));
  const timing = lines.findLast(line => /^Timing /.test(line));
  const timingNow = timing && lines.lastIndexOf(timing) > lines.lastIndexOf(testing);
  const scores = lines.map(line => line.match(/^Score: (.+) · (\S+) · (?:(\d+)\/(\d+)|([\d.]+) bits per byte|([\d.e+-]+) off on average|(\d+)% look real)$/)).filter(Boolean);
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
    for (const [, model, suite, right, of, perByte, off, real] of scores) {
      const row = element("li");
      row.append(element("span", `${model} · ${suiteTitle(suite)}`), real
        ? element("strong", `${real}% look real`, "badge")
        : off
        ? element("strong", `${amount(Number(off))} off`, "badge")
        : perByte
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

const suiteTitle = id => id === UNSEEN ? "Examples it never saw" : id.startsWith(UNSEEN + ":") ? id.split(/[\\/]/).pop()
  : allSuites().find(suite => suite.id === id)?.title || id.replace(/^test:tests\//, "").replace(/\.json$/, "");
// The workspace-relative path a test is named by, so its id has no spaces of the folder above it.
const relativeTestPath = path => { const at = path.lastIndexOf("/tests/"); return at >= 0 ? path.slice(at + 1) : path; };

// After it ran: the score table, then each question with every model's answer.
// The models of a comparison from best to worst, and how each score is weighed.
function rankComparison(found) {
  const models = found.models.map(model => model.name);
  const suites = found.suites;
  // Measured, not asked: a text's surprise, or a series' error. Lower is better for both.
  // A maker has no error: the more of it that looks real and the more varied it is, the better.
  const lower = score => score?.bits_per_byte ?? score?.mean_error ?? (score?.looks_real != null ? -makerQuality(score) : undefined);
  const measured = suite => found.texts?.[suite.id] || found.forecasts?.[suite.id] || found.cleaned?.[suite.id] || found.made?.[suite.id]
    || models.some(name => lower(found.scores[name]?.[suite.id]) != null);
  const asked = suites.filter(suite => !measured(suite));
  const overall = name => {
    const cells = Object.values(found.scores[name] || {}).filter(cell => !cell.error && cell.total != null);
    const right = cells.reduce((sum, cell) => sum + cell.correct, 0), of = cells.reduce((sum, cell) => sum + cell.total, 0);
    return of ? right / of : -1;
  };
  const firstText = suites.find(measured);
  const order = asked.length ? (a, b) => overall(b) - overall(a)
    : (a, b) => (lower(found.scores[a]?.[firstText.id]) ?? Infinity) - (lower(found.scores[b]?.[firstText.id]) ?? Infinity);
  return { models, suites, lower, measured, asked, overall, firstText, ranked: [...models].sort(order) };
}

// One line for a past comparison: who came first, and by how much.
function comparisonHeadline(found) {
  const { models, asked, overall, lower, firstText, ranked } = rankComparison(found);
  const leader = ranked[0];
  if (!leader) return "";
  // First only when ahead of the next one, and for a maker only when some of it looks real.
  const mark = name => asked.length ? overall(name) : -(lower(found.scores[name]?.[firstText.id]) ?? Infinity);
  const ahead = models.length > 1 && mark(leader) > mark(ranked[1])
    && !(found.scores[leader]?.[firstText?.id]?.looks_real != null && makerQuality(found.scores[leader][firstText.id]) <= 0);
  let said = "";
  if (asked.length) {
    const share = overall(leader);
    said = share < 0 ? "" : `${Math.round(100 * share)}% right`;
  } else {
    const score = found.scores[leader]?.[firstText.id] || {};
    said = score.looks_real != null ? `${Math.round(100 * score.looks_real)}% look real`
      : score.mean_error != null ? `${amount(score.mean_error)} ${score.baseline ? "error" : "off"}`
      : score.bits_per_byte != null ? `${bits(score.bits_per_byte)} bits per byte` : "";
  }
  if (models.length > 1 && !ahead) return `No clear winner${said ? ` · ${leader}: ${said}` : ""}`;
  return [models.length > 1 ? `Best: ${leader}` : leader, said].filter(Boolean).join(" · ");
}

function comparisonBlocks(found, state) {
  const { models, suites, lower, measured, asked, overall, firstText, ranked } = rankComparison(found);
  const table = element("table", "", "compare-table");
  const head = table.createTHead().insertRow();
  const timed = found.speed && Object.values(found.speed).some(speed => !speed.error);
  head.append(element("th", "Model"), ...suites.map(suite => element("th", suite.title)), ...(asked.length ? [element("th", "Overall")] : []),
    ...(timed ? [element("th", "Speed")] : []));
  const fastest = timed ? Math.max(...Object.values(found.speed).map(speed => speed.words_per_second ?? 0)) : 0;
  const body = table.createTBody();
  // The model least surprised by each text.
  const leastSurprised = Object.fromEntries(suites.filter(measured).map(suite => [suite.id,
    Math.min(...models.map(name => lower(found.scores[name]?.[suite.id]) ?? Infinity))]));
  // Marked best only when it is ahead of every other model, not level with one.
  const leads = (suite, score) => models.length > 1 && lower(score) === leastSurprised[suite.id]
    && models.filter(name => lower(found.scores[name]?.[suite.id]) === leastSurprised[suite.id]).length === 1;
  const best = Math.max(...models.map(overall));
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
      if (score.looks_real != null) {
        const best = makerQuality(score) > 0 && leads(suite, score);
        cell.append(element("strong", `${Math.round(100 * score.looks_real)}% look real`, best ? "badge pass" : ""),
          element("span", ` · variety ${Math.round(100 * (score.variety ?? 0))}%`, "picker-meta"), meterBar(makerQuality(score)));
        const spotted = found.spotted?.[suite.id]?.[name];
        if (spotted?.total) cell.append(element("span", `You spotted the real one ${spotted.right} of ${spotted.total} times`, "picker-meta compare-spotted"));
        cell.title = makerWords(score);
        continue;
      }
      if (score.mean_error != null) {
        // The bar is how much closer than the plain guess the model came: empty when it did no better.
        const guess = score.baseline || "no change";
        const best = leads(suite, score);
        cell.append(element("strong", `${amount(score.mean_error)} ${score.baseline ? "error" : "off"}`, best ? "badge pass" : ""),
          element("span", ` · ${guess}: ${amount(score.naive_error)}`, "picker-meta"), meterBar(Math.max(0, score.skill ?? 0)));
        cell.title = score.baseline
          ? `${cleanerWords(score)} Better than ${guess} on ${score.better} of ${score.total}.`
          : `${skillWords(score.skill)} Closer than “no change” on ${score.better} of ${score.total} steps.`;
        continue;
      }
      if (score.bits_per_byte != null) {
        // The bar is how far below a blind guess the model came: full means it was never surprised.
        const better = score.blind_bits_per_byte ? Math.max(0, 1 - score.bits_per_byte / score.blind_bits_per_byte) : 0;
        const bar = element("span", "", "compare-bar");
        const fill = element("span", "", "score-fill");
        fill.style.width = (100 * better) + "%";
        bar.append(fill);
        const best = leads(suite, score);
        cell.append(element("strong", bits(score.bits_per_byte), best ? "badge pass" : ""), element("span", " bits per byte", "picker-meta"), bar);
        if (score.seen_in_training >= SEEN_SHARE) cell.append(element("span", "Trained on this text", "picker-meta seen-in-training"));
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
  if (suites.some(suite => found.cleaned?.[suite.id])) blocks.push(element("p", "Error: how far its output was from the clean original, "
    + "squared and averaged. Doing nothing hands back the noisy input; a rebuilder is held against the average picture. The bar shows how much better it did.", "score-note"));
  if (suites.some(suite => found.made?.[suite.id])) blocks.push(element("p", "Look real: how much of what it made falls among real examples. "
    + "Variety: how much of the real examples it came near. A model that makes one good thing over and over looks real but has no variety; the bar is the two together.", "score-note"));
  if (suites.some(suite => found.forecasts?.[suite.id])) blocks.push(element("p", "Off: how far each prediction was from the real next step, on average, "
    + "in the series' own units. “No change” guesses each step is the same as the one before; the bar shows how much closer the model came.", "score-note"));
  if (suites.some(suite => found.texts?.[suite.id])) blocks.push(element("p", "Bits per byte: how many yes-or-no guesses each letter of a text cost the model. "
    + "Lower is better, and the bar shows how far below a blind guess it came.", "score-note"));
  // A text the model learned from measures what it remembers, not how it reads new text.
  for (const suite of suites.filter(suite => found.texts?.[suite.id])) {
    const seen = models.filter(name => found.scores[name]?.[suite.id]?.seen_in_training >= SEEN_SHARE);
    if (!seen.length) continue;
    const who = seen.length === 1 ? `${seen[0]} was` : `${seen.slice(0, -1).join(", ")} and ${seen.at(-1)} were`;
    blocks.push(element("p", `${who} trained on much of ${suite.title}: word-for-word runs of it are in the training data. `
      + "Its score there shows what it remembers, not how it reads text it never saw. Measure it on a text kept out of training, such as a dataset's held-out part.", "score-note score-warning"));
  }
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
  if (found.cleaned?.[state.compareSuite]) {
    blocks.push(element("strong", "What it cleaned", "compare-heading"), tabs, ...cleanerBlocks(found, state, ranked));
    return blocks;
  }
  if (found.made?.[state.compareSuite]) {
    blocks.push(element("strong", "What it made", "compare-heading"), tabs, ...makerBlocks(found, state, ranked));
    return blocks;
  }
  if (found.forecasts?.[state.compareSuite]) {
    blocks.push(element("strong", "What it predicted", "compare-heading"), tabs, ...forecastBlocks(found, state, ranked));
    return blocks;
  }
  if (found.classified?.[state.compareSuite]) {
    blocks.push(element("strong", "What it got right", "compare-heading"), tabs, ...classifierBlocks(found, state, ranked));
    return blocks;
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

// A classifier on examples it never saw: how it was tested, each class, what it mixes up, and its mistakes.
const SEEN_WORDS = {
  fresh: "Tested on new examples Télos made, of the same classes it learned.",
  "held out": "Tested on the rows of its table that training kept back.",
  "new file": "Tested on every row of this table.",
  "trained on": "Tested on the table it trained on: it trained before Télos kept rows back, so this score can be too high. Train it again to test it fairly.",
};

function classifierBlocks(found, state, models) {
  const entries = found.classified[state.compareSuite];
  const read = models.filter(name => entries[name]);
  if (!read.length) return [element("p", "No classifier could be tested on this.", "empty-result")];
  state.compareReader = read.includes(state.compareReader) ? state.compareReader : read[0];
  const blocks = [];
  if (read.length > 1) {
    const pick = element("div", "", "device-options compare-filter");
    pick.setAttribute("role", "group");
    pick.setAttribute("aria-label", "Which classifier to read");
    for (const name of read) {
      const option = button(name, () => { state.compareReader = name; taskResult(state); });
      option.setAttribute("aria-pressed", String(state.compareReader === name));
      pick.append(option);
    }
    blocks.push(pick);
  }
  const result = entries[state.compareReader];
  const share = value => `${Math.round(100 * value)}%`;
  blocks.push(element("p", `${SEEN_WORDS[result.seen] || ""} Always guessing “${result.common.name}” would be right ${share(result.common.accuracy)} of the time.`,
    result.seen === "trained on" ? "score-note compare-warning" : "score-note"));

  // Each class: how often it is named right.
  const classes = element("div", "", "class-bars");
  for (const item of result.per_class.filter(entry => entry.total)) {
    const row = element("div", "", "class-bar");
    const bar = element("span", "", "compare-bar");
    const fill = element("span", "", "score-fill");
    fill.style.width = (100 * item.correct / item.total) + "%";
    bar.append(fill);
    row.append(element("span", item.name), bar, element("span", `${item.correct}/${item.total}`, "picker-meta"));
    classes.append(row);
  }
  blocks.push(element("strong", "Each class", "compare-heading"), classes);

  // What it mixes up: the right class down the side, its guess along the top.
  const used = result.classes.map((_, index) => index).filter(index => result.confusion[index].some(Boolean) || result.confusion.some(row => row[index]));
  if (used.length > 1) {
    const grid = element("table", "", "confusion");
    const head = grid.createTHead().insertRow();
    head.append(element("th", "It was ↓ · it said →"), ...used.map(index => element("th", result.classes[index])));
    const body = grid.createTBody();
    // Right answers are tinted against the largest right count, mistakes against the largest mistake.
    const most = Math.max(1, ...used.map(index => result.confusion[index][index]));
    const worst = Math.max(1, ...used.flatMap(row => used.filter(column => column !== row).map(column => result.confusion[row][column])));
    for (const row of used) {
      const line = body.insertRow();
      const label = element("th", result.classes[row]);
      label.scope = "row";
      line.append(label);
      for (const column of used) {
        const value = result.confusion[row][column];
        const cell = line.insertCell();
        cell.textContent = value || "";
        cell.className = row === column ? "is-right" : value ? "is-wrong" : "";
        cell.style.setProperty("--amount", String(value / (row === column ? most : worst)));
        cell.title = `${value} ${result.classes[row]} called ${result.classes[column]}`;
      }
    }
    blocks.push(element("strong", "What it mixes up", "compare-heading"), grid);
  }

  // The mistakes it was surest of first: they say the most about what it learned.
  if (result.wrong.length) {
    const grid = element("div", "", "predictions-grid compare-wrong");
    for (const item of result.wrong) grid.append(item.picture || item.color ? predictionCard(item) : valuesCard(item));
    blocks.push(element("strong", `Its mistakes${result.wrong_count > result.wrong.length ? `, the ${result.wrong.length} it was surest of` : ""}`, "compare-heading"), grid);
  } else {
    blocks.push(element("p", "It got every example right.", "empty-result"));
  }
  return blocks;
}

// A sequence or a table row as a small line, with what it guessed under it.
function valuesCard(item) {
  const card = element("figure", "", "prediction is-wrong");
  if (item.values) {
    const values = item.values, low = Math.min(...values), high = Math.max(...values);
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 100 40");
    svg.setAttribute("class", "prediction-line");
    const line = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
    line.setAttribute("points", values.map((value, index) => `${(100 * index / Math.max(1, values.length - 1)).toFixed(1)},${(38 - 36 * (value - low) / Math.max(1e-9, high - low)).toFixed(1)}`).join(" "));
    svg.append(line);
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", "A " + item.truth);
    card.append(svg);
  } else {
    card.append(element("span", item.text || "", "prediction-text"));
  }
  const caption = element("figcaption");
  caption.append(withIcon(element("span", item.guess), "x"), element("small", "it was " + item.truth));
  caption.title = `Guessed ${item.guess}, ${Math.round(item.confidence * 100)}% sure`;
  card.append(caption);
  return card;
}

// A number in the series' own units, without more digits than it is worth.
const amount = value => value.toLocaleString(undefined, { maximumSignificantDigits: 3, minimumSignificantDigits: Math.abs(value) < 1 ? 2 : 1 });
const skillWords = skill => skill == null ? "Guessing no change was exact here."
  : skill >= 0 ? `${Math.round(100 * skill)}% closer than guessing no change.`
  : `Further off than guessing no change, by ${Math.round(-100 * skill)}%.`;

const FORECAST_SEEN = {
  fresh: "Tested on new waves Télos made, at the speeds it learned.",
  "held out": "Tested on the last fifth of its series, which training never saw.",
  "new file": "Tested on every step of this series.",
  "trained on": "Tested on the series it trained on: it trained before Télos kept the end back, so this score can be too good. Train it again to test it fairly.",
};

// A forecaster on steps it never saw: the real line, what it predicted over it, and where it was furthest off.
function forecastBlocks(found, state, models) {
  const entries = found.forecasts[state.compareSuite];
  const read = models.filter(name => entries[name]);
  if (!read.length) return [element("p", "No forecaster could be tested on this.", "empty-result")];
  state.compareReader = read.includes(state.compareReader) ? state.compareReader : read[0];
  const result = entries[state.compareReader];
  const switcher = (label, options, current, choose) => {
    const pick = element("div", "", "device-options compare-filter");
    pick.setAttribute("role", "group");
    pick.setAttribute("aria-label", label);
    for (const [value, title] of options) {
      const option = button(title, () => { choose(value); taskResult(state); });
      option.setAttribute("aria-pressed", String(current === value));
      pick.append(option);
    }
    return pick;
  };
  const blocks = [];
  if (read.length > 1) blocks.push(switcher("Which forecaster to read", read.map(name => [name, name]), state.compareReader, name => { state.compareReader = name; }));
  blocks.push(element("p", `${FORECAST_SEEN[result.seen] || ""} Each step is predicted from the real steps just before it. `
    + `It was off by ${amount(result.mean_error)} on average; guessing no change was off by ${amount(result.naive_error)}. ${skillWords(result.skill)}`,
    result.seen === "trained on" ? "score-note compare-warning" : "score-note"));

  const lineAt = Math.min(state.compareLine || 0, result.lines.length - 1);
  const columnAt = Math.min(state.compareColumn || 0, result.columns.length - 1);
  const choosers = element("div", "", "forecast-choosers");
  if (result.lines.length > 1) choosers.append(switcher("Which series", result.lines.map((line, index) => [index, line.title]), lineAt, index => { state.compareLine = index; }));
  if (result.columns.length > 1) choosers.append(switcher("Which column", result.columns.map((name, index) => [index, name]), columnAt, index => { state.compareColumn = index; }));
  if (choosers.children.length) blocks.push(choosers);
  const line = result.lines[lineAt];
  const worst = result.worst.filter(item => item.line === lineAt && item.column === result.columns[columnAt]);
  blocks.push(forecastChart(line, columnAt, worst));

  if (result.worst.length) {
    const list = element("ul", "", "result-list forecast-worst");
    for (const item of result.worst) {
      const row = element("li");
      const where = result.lines.length > 1 ? `${result.lines[item.line]?.title || "Series"}, step ${item.row + 1}` : `Step ${item.row + 1}`;
      row.append(element("span", `${where} · ${item.column}`), element("span", `it said ${amount(item.guess)}, it was ${amount(item.real)}`, "picker-meta"));
      list.append(row);
    }
    blocks.push(element("strong", "Furthest off", "compare-heading"), list);
  }
  return blocks;
}

function forecastChart(line, column, worst) {
  const svgNS = "http://www.w3.org/2000/svg";
  const make = (tag, attributes) => {
    const node = document.createElementNS(svgNS, tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    return node;
  };
  const real = line.real[column] || [], guess = line.guess[column] || [];
  const offset = line.start - line.first;  // where its predictions begin, along the drawn steps
  const values = [...real, ...guess].filter(Number.isFinite);
  const low = Math.min(...values), high = Math.max(...values), span = high - low || 1;
  const width = 640, height = 200, left = 44, top = 10, bottom = 24;
  const x = index => left + (width - left - 8) * index / Math.max(1, real.length - 1);
  const y = value => top + (height - top - bottom) * (1 - (value - low) / span);
  const path = (points, from) => points.map((value, index) => `${x(from + index).toFixed(1)},${y(value).toFixed(1)}`).join(" ");
  const svg = make("svg", { viewBox: `0 0 ${width} ${height}`, class: "forecast-chart", role: "img",
    "aria-label": `The real series and what the model predicted, from step ${line.start + 1}` });
  svg.append(make("rect", { x: x(offset), y: top, width: x(real.length - 1) - x(offset), height: height - top - bottom, class: "forecast-unseen" }));
  for (const [value, label] of [[high, amount(high)], [low, amount(low)]]) {
    const text = make("text", { x: left - 6, y: y(value) + 4, "text-anchor": "end", class: "forecast-axis" });
    text.textContent = label;
    svg.append(text);
  }
  const never = make("text", { x: x(offset) + 6, y: height - 8, class: "forecast-axis" });
  never.textContent = `Never trained on, from step ${line.start + 1} →`;
  svg.append(never,
    make("polyline", { points: path(real, 0), class: "forecast-real" }),
    make("polyline", { points: path(guess, offset), class: "forecast-guess" }));
  for (const item of worst) {
    const at = item.row - line.first;
    if (at >= 0 && at < real.length) svg.append(make("circle", { cx: x(at), cy: y(item.guess), r: 4, class: "forecast-worst" }));
  }
  const figure = element("figure", "", "forecast-figure");
  const legend = element("figcaption", "", "forecast-legend");
  legend.append(element("span", "Real", "forecast-key is-real"), element("span", "Predicted", "forecast-key is-guess"));
  if (worst.length) legend.append(element("span", "Furthest off", "forecast-key is-worst"));
  figure.append(svg, legend);
  return figure;
}

// Makers and cleaners.
const makerQuality = score => ((score.looks_real ?? 0) + (score.variety ?? 0)) / 2;
const percent = value => `${Math.round(100 * value)}%`;
const meterBar = share => {
  const bar = element("span", "", "compare-bar");
  const fill = element("span", "", "score-fill");
  fill.style.width = (100 * Math.max(0, Math.min(1, share))) + "%";
  bar.append(fill);
  return bar;
};
const cleanerWords = score => score.skill == null ? "" : score.baseline === "doing nothing"
  ? (score.skill >= 0 ? `It removed ${percent(score.skill)} of the noise.` : `It made things worse than doing nothing, by ${percent(-score.skill)}.`)
  : (score.skill >= 0 ? `${percent(score.skill)} closer to the original than ${score.baseline}.` : `Further from the original than ${score.baseline}.`);
const makerWords = score => {
  const words = [`${percent(score.looks_real ?? 0)} of what it made falls among real examples, and it comes near ${percent(score.variety ?? 0)} of the real ones.`];
  if (score.reference) words.push(`Real examples, set against each other, score ${percent(score.reference.looks_real)} and ${percent(score.reference.variety)}: about as good as it gets here.`);
  if (score.copies != null) words.push(score.copies ? `${score.copies} of ${score.total} are near-copies of pictures it trained on.` : "None is a near-copy of a picture it trained on.");
  return words.join(" ");
};
const GENERATOR_SEEN = {
  fresh: "Tested on new examples of the kind it learned.",
  "held out": "Tested on the one in five of its own files that training kept back.",
  "new file": "Tested on every example in this file.",
  "new folder": "Set beside every picture in this folder.",
  "built in": "Set beside the built-in pictures it learned from. There are no others, so how much it copies cannot be told.",
  "trained on": "Tested on what it trained on: it trained before Télos kept examples back, so this can look too good. Train it again to test it fairly.",
};

function readerSwitch(state, read) {
  state.compareReader = read.includes(state.compareReader) ? state.compareReader : read[0];
  if (read.length < 2) return [];
  const pick = element("div", "", "device-options compare-filter");
  pick.setAttribute("role", "group");
  pick.setAttribute("aria-label", "Which model to read");
  for (const name of read) {
    const option = button(name, () => { state.compareReader = name; taskResult(state); });
    option.setAttribute("aria-pressed", String(state.compareReader === name));
    pick.append(option);
  }
  return [pick];
}

// One example as it looks: a picture, a sound wave or points seen from the front.
function lookView(look, label) {
  const figure = element("figure", "", "generated-look");
  if (look.picture) {
    const { width, height, rgb } = look.picture;
    const canvas = element("canvas");
    canvas.width = width;
    canvas.height = height;
    const pixels = new ImageData(width, height);
    for (let i = 0, j = 0; i < rgb.length; i += 3, j += 4) pixels.data.set([rgb[i], rgb[i + 1], rgb[i + 2], 255], j);
    canvas.getContext("2d").putImageData(pixels, 0, 0);
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", label);
    figure.append(canvas);
  } else {
    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", label);
    if (look.values) {
      const values = look.values, low = Math.min(...values), high = Math.max(...values), span = high - low || 1;
      svg.setAttribute("viewBox", "0 0 200 60");
      const line = document.createElementNS(svgNS, "polyline");
      line.setAttribute("points", values.map((v, i) => `${(200 * i / Math.max(1, values.length - 1)).toFixed(1)},${(58 - 56 * (v - low) / span).toFixed(1)}`).join(" "));
      svg.append(line);
    } else {
      svg.setAttribute("viewBox", "-1.1 -1.1 2.2 2.2");
      for (const [x, y] of look.points || []) {
        const dot = document.createElementNS(svgNS, "circle");
        dot.setAttribute("cx", x);
        dot.setAttribute("cy", -y);
        dot.setAttribute("r", 0.025);
        svg.append(dot);
      }
    }
    figure.append(svg);
  }
  figure.append(element("figcaption", label));
  return figure;
}

function cleanerBlocks(found, state, models) {
  const entries = found.cleaned[state.compareSuite];
  const read = models.filter(name => entries[name]);
  if (!read.length) return [element("p", "No cleaner could be tested on this.", "empty-result")];
  const blocks = readerSwitch(state, read);
  const result = entries[state.compareReader];
  blocks.push(element("p", `${GENERATOR_SEEN[result.seen] || ""} ${cleanerWords(result)} Its error was ${amount(result.mean_error)}; `
    + `${result.baseline} would be ${amount(result.naive_error)}.`, result.seen === "trained on" ? "score-note compare-warning" : "score-note"));
  for (const rank of ["best", "worst"]) {
    const shown = result.examples.filter(item => item.rank === rank);
    if (!shown.length) continue;
    blocks.push(element("strong", rank === "best" ? "Where it did best" : "Where it did worst", "compare-heading"));
    for (const item of shown) {
      const row = element("div", "", "generated-row");
      if (!result.given_is_original) row.append(lookView(item.given, "Given"));
      row.append(lookView(item.made, result.given_is_original ? "Its version" : "Cleaned"), lookView(item.original, "The original"));
      blocks.push(row);
    }
  }
  return blocks;
}

function makerBlocks(found, state, models) {
  const entries = found.made[state.compareSuite];
  const read = models.filter(name => entries[name]);
  if (!read.length) return [element("p", "No maker could be tested on this.", "empty-result")];
  const blocks = readerSwitch(state, read);
  const result = entries[state.compareReader];
  blocks.push(element("p", `${GENERATOR_SEEN[result.seen] || ""} ${makerWords(result)}`, result.seen === "trained on" ? "score-note compare-warning" : "score-note"));
  blocks.push(...spotBlocks(found, state, read));
  if (result.made_samples) {
    const grid = samples => {
      const box = element("div", "", "generated-grid");
      box.append(...samples.map((look, index) => lookView(look, "")));
      return box;
    };
    blocks.push(element("strong", "It made", "compare-heading"), grid(result.made_samples),
      element("strong", result.seen === "built in" ? "The real ones it learned from" : "Real ones it never trained on", "compare-heading"), grid(result.real_samples));
  } else if (result.histogram) {
    blocks.push(element("strong", "How its numbers spread", "compare-heading"), spreadChart(result.histogram));
  }
  return blocks;
}

// How often each value came up, in what it made and in the real numbers.
function spreadChart(histogram) {
  const svgNS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("viewBox", "0 0 400 140");
  svg.setAttribute("class", "spread-chart");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "How often each value came up in what it made and in real numbers");
  const most = Math.max(...histogram.made, ...histogram.real, 1e-9), bins = histogram.made.length, width = 400 / bins;
  histogram.real.forEach((value, i) => {
    const bar = document.createElementNS(svgNS, "rect");
    Object.entries({ x: i * width + 1, y: 120 - 118 * value / most, width: width - 2, height: 118 * value / most, class: "spread-real" })
      .forEach(([key, v]) => bar.setAttribute(key, v));
    svg.append(bar);
  });
  const line = document.createElementNS(svgNS, "polyline");
  line.setAttribute("points", histogram.made.map((value, i) => `${(i + 0.5) * width},${120 - 118 * value / most}`).join(" "));
  line.setAttribute("class", "spread-made");
  svg.append(line);
  for (const [x, text] of [[0, histogram.edges[0]], [400, histogram.edges[bins]]]) {
    const label = document.createElementNS(svgNS, "text");
    label.setAttribute("x", x);
    label.setAttribute("y", 136);
    label.setAttribute("text-anchor", x ? "end" : "start");
    label.setAttribute("class", "forecast-axis");
    label.textContent = amount(text);
    svg.append(label);
  }
  const figure = element("figure", "", "forecast-figure");
  const legend = element("figcaption", "", "forecast-legend");
  legend.append(element("span", "Real", "forecast-key is-real"), element("span", "It made", "forecast-key is-guess"));
  figure.append(svg, legend);
  return figure;
}

// Spot the real one: a real picture and a made one, unlabelled, in random order. Picking the real one only
// about half the time means the model's pictures pass for real. Every pick is saved with the comparison.
const SPOT_LEAST = 10, SPOT_ENOUGH = 20;

// How likely k or more right out of n would be by guessing alone.
function guessingChance(k, n) {
  let total = 0;
  const logChoose = i => { let sum = 0; for (let j = 1; j <= i; j++) sum += Math.log(n - i + j) - Math.log(j); return sum; };
  for (let i = k; i <= n; i++) total += Math.exp(logChoose(i) - n * Math.LN2);
  return Math.min(1, total);
}

function spotVerdict(tally) {
  const { right = 0, total = 0 } = tally || {};
  if (total < SPOT_LEAST) return `Pick ${SPOT_LEAST - total} more before it says anything.`;
  if (guessingChance(right, total) < 0.05) return "You can tell its pictures from real ones.";
  if (guessingChance(total - right, total) < 0.05) return "You take its pictures for the real ones more often than not.";
  if (total >= SPOT_ENOUGH) return "You cannot tell its pictures from real ones: they pass for real.";
  return "Not clear yet. Keep picking.";
}

function spotBlocks(found, state, models) {
  const suite = state.compareSuite, path = state.scores?.path;
  const entries = found.made[suite];
  const players = models.filter(name => entries[name]?.spot?.made?.length && entries[name].spot.real.length);
  if (!players.length || !path) return [];
  const tallies = found.spotted?.[suite] || {};
  const random = list => list[Math.floor(Math.random() * list.length)];
  const deal = () => {
    // The model with the fewest picks goes next, so every model gets its share.
    const fewest = Math.min(...players.map(name => tallies[name]?.total || 0));
    const model = random(players.filter(name => (tallies[name]?.total || 0) === fewest));
    const pool = entries[model].spot;
    state.spot = { path, suite, model, made: random(pool.made), real: random(pool.real), realFirst: Math.random() < 0.5, picked: null };
    taskResult(state);
  };
  const section = element("section", "", "spot");
  section.append(element("strong", "Spot the real one", "compare-heading"),
    element("p", "One picture is real and one was made by a model. Pick the real one. If you can only guess, "
      + "right about half the time, the model's pictures pass for real.", "score-note"));
  const round = state.spot?.path === path && state.spot.suite === suite ? state.spot : null;
  if (!round) {
    const start = button(Object.keys(tallies).length ? "Keep picking" : "Start", deal, "primary");
    start.prepend(uiIcon("play"));
    section.append(start);
  } else {
    const pair = element("div", "", "spot-pair");
    const sides = round.realFirst ? ["real", "made"] : ["made", "real"];
    for (const side of sides) {
      const choice = button("", async () => {
        if (round.picked) return;
        round.picked = side;
        taskResult(state);
        try {
          const tally = await invoke("spot_pick", { request: { path, suite, model: round.model, right: side === "real" } });
          ((found.spotted ??= {})[suite] ??= {})[round.model] = tally;
        } catch (error) {
          round.error = String(error);
        }
        taskResult(state);
      }, "spot-choice");
      choice.setAttribute("aria-label", side === sides[0] ? "The first picture is real" : "The second picture is real");
      choice.append(lookView(round[side], ""));
      if (round.picked) {
        choice.disabled = true;
        choice.classList.add(side === "real" ? "is-real" : "is-made", ...(round.picked === side ? ["is-picked"] : []));
        choice.append(withIcon(element("span", side === "real" ? "Real" : `Made by ${round.model}`), side === "real" ? "check" : "x"));
      }
      pair.append(choice);
    }
    section.append(pair);
    if (round.picked) {
      const said = element("p", round.error ? `The pick could not be saved: ${round.error}` : round.picked === "real" ? "You spotted it." : "That one was made.",
        round.error ? "score-note compare-warning" : "flow-summary");
      const next = button("Next pair", deal, "primary");
      const stop = button("Stop", () => { state.spot = null; taskResult(state); }, "small");
      const row = element("div", "", "spot-next");
      row.append(said, stop, next);
      section.append(row);
      queueMicrotask(() => next.focus());
    }
  }
  const list = element("div", "", "spot-tally");
  for (const name of players) {
    const tally = tallies[name] || { right: 0, total: 0 };
    const row = element("div", "", "spot-row");
    const bar = element("span", "", "compare-bar spot-bar");
    const fill = element("span", "", "score-fill");
    fill.style.width = (tally.total ? 100 * tally.right / tally.total : 0) + "%";
    bar.append(fill, element("span", "", "spot-half"));
    row.append(element("strong", name), bar,
      element("span", tally.total ? `Spotted ${tally.right} of ${tally.total}` : "No picks yet", "picker-meta"),
      element("span", spotVerdict(tally), "spot-verdict"));
    list.append(row);
  }
  section.append(list);
  return [section];
}

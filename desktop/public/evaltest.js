// Your own test: questions with answers from a file, a Hugging Face dataset or typed here,
// shown as the questions a model will be asked, and a way to grade what it says.
// Or a text of your own, to see which model predicts it best.

const GRADES = [
  ["exact", "Exact answer", "The same answer, ignoring capitals, spaces and the full stop."],
  ["contains", "Contains the answer", "The answer appears anywhere in what the model says."],
  ["number", "The right number", "The last number the model says equals the answer."],
  ["choice", "The right choice", "The model picks the right letter: A, B, C…"],
  ["pattern", "Matches a pattern", "What the model says matches a regular expression you write."],
  ["code", "The code passes its tests", "The model's Python runs against each question's tests, in a sandbox."],
  ["judge", "Judged by a model", "Another model reads the question, the answer and the reply, and says if it is right."],
];
const TEST_PARTS = { prompt: "The question", answer: "The answer", choices: "The choices", tests: "The tests" };
const gradeName = how => GRADES.find(([key]) => key === how)?.[1] || how;

function ownTestPanel({ judges, onSaved, onClose }) {
  const panel = element("div", "", "examples-hub own-test");
  let asked = 0;
  const say = (text, state = "") => { const note = element("p", text, "flow-summary"); note.dataset.state = state; return note; };
  const close = () => { panel.remove(); onClose(); };

  // What the test is: questions to answer, or a text to predict.
  const kinds = element("div", "", "device-options own-test-kinds");
  kinds.setAttribute("role", "group");
  kinds.setAttribute("aria-label", "What the test is");
  const kindHint = element("p", "", "training-hint");
  let kind = "questions";
  const paintKinds = () => {
    kinds.replaceChildren(...[["questions", "Questions to answer"], ["text", "A text to predict"]].map(([key, label]) => {
      const option = button(label, () => { kind = key; source = key === "text" ? "textfile" : "file"; paintKinds(); paintSources(); show(); });
      option.setAttribute("aria-pressed", String(kind === key));
      return option;
    }));
    kindHint.textContent = kind === "text"
      ? "Each model reads your text and guesses it word by word. The one least surprised by it knows your kind of writing best."
      : "Each model answers your questions, and each answer is graded.";
  };

  // Where the questions come from.
  const sources = element("div", "", "device-options");
  sources.setAttribute("role", "group");
  sources.setAttribute("aria-label", "Where the questions come from");
  const body = element("div", "", "own-test-body");
  let source = "file";
  const paintSources = () => sources.replaceChildren(...(kind === "text" ? [["textfile", "A file"], ["paste", "Paste it"]]
    : [["file", "A file"], ["hub", "Hugging Face"], ["write", "Write them"]]).map(([key, label]) => {
    const option = button(label, () => { source = key; paintSources(); show(); });
    option.setAttribute("aria-pressed", String(source === key));
    return option;
  }));
  const show = () => ({ file: showFiles, hub: showSearch, write: showWriting, textfile: showTextFiles, paste: showPaste })[source]();

  // A text: any file of writing or code, or data in the Library whose text fields are read in order.
  function showTextFiles() {
    const files = libraryItems.filter(item => item.kind === "jsonl" || /\.(txt|md|markdown|rst|tex|html)$/i.test(item.path));
    const list = element("div", "", "examples-hub-list");
    list.append(...files.slice(0, 8).map(item => {
      const pick = button("", () => void showTextFile(item.path), "picker-item");
      const icon = element("span", "", "picker-icon");
      icon.append(uiIcon("file"));
      const text = element("span", "", "picker-text");
      text.append(element("strong", item.name), element("span", libraryMeta(item), "picker-meta"));
      pick.append(icon, text);
      return pick;
    }));
    const browse = button("Choose a file…", async () => {
      try {
        const path = await invoke("pick_tool_path", { folder: false });
        if (path) void showTextFile(path);
      } catch (error) { body.append(say(String(error), "error")); }
    });
    const hint = element("p", "Plain text, Markdown or code. From a JSONL file, the text in each row is read one after another.", "training-hint");
    body.replaceChildren(...(files.length ? [element("p", "In your Library", "picker-heading"), list] : []), hint, actions(browse));
  }

  async function showTextFile(path) {
    const ask = ++asked;
    body.replaceChildren(say("Reading the file…"));
    try {
      const found = await invoke("own_texts", { action: "read", request: { path } });
      if (ask !== asked) return;
      const start = element("pre", found.start + (found.characters > found.start.length ? "…" : ""), "own-text-start");
      const size = element("p", `${found.words.toLocaleString()} words · ${found.characters.toLocaleString()} characters`, "picker-meta");
      const named = path.split(/[\\/]/).pop().replace(/\.[^.]+$/, "");
      const save = textSave(named, () => null, title => invoke("own_texts", { action: "make", request: { path, title } }));
      body.replaceChildren(size, start, save.node);
    } catch (error) {
      if (ask === asked) body.replaceChildren(say(String(error), "error"), actions(button("Choose another", showTextFiles)));
    }
  }

  function showPaste() {
    const box = element("textarea");
    Object.assign(box, { rows: 8, placeholder: "Paste a few paragraphs of the writing you want a model to know: emails, notes, code, a story." });
    box.setAttribute("aria-label", "Your text");
    const size = element("p", "", "picker-meta");
    const save = textSave("", () => box.value.trim().length < 20 ? "Paste at least a sentence or two." : null,
      title => invoke("own_texts", { action: "make", request: { title, text: box.value } }));
    box.addEventListener("input", () => {
      const words = box.value.trim() ? box.value.trim().split(/\s+/).length : 0;
      size.textContent = words ? `${words.toLocaleString()} words` : "";
      save.refresh();
    });
    body.replaceChildren(box, size, save.node);
    box.focus();
  }

  // A text needs only a name before it is saved.
  function textSave(title, blocked, make) {
    const field = element("label", "", "own-test-grading");
    const name = element("input");
    Object.assign(name, { type: "text", value: title, placeholder: "Name of the text" });
    field.append(element("strong", "Name"), name);
    const note = element("p", "", "flow-summary");
    const save = button("Save the text", async () => {
      save.disabled = true;
      save.textContent = "Saving…";
      try {
        const made = await make(name.value.trim());
        panel.remove();
        onSaved(made);
      } catch (error) {
        save.disabled = false;
        save.textContent = "Save the text";
        note.textContent = String(error).replace(/^Error:\s*/, "");
        note.dataset.state = "error";
      }
    }, "primary-action");
    const refresh = () => {
      const problem = blocked() || (name.value.trim() ? null : "Give the text a name.");
      save.disabled = Boolean(problem);
      note.textContent = problem || "";
      note.dataset.state = "";
    };
    name.addEventListener("input", refresh);
    refresh();
    const node = element("div", "", "own-test-save");
    const box = element("div", "", "own-test-save");
    box.append(field, note, actions(save));
    node.append(box);
    return { node, refresh };
  }

  // A file: data in the Library, or any file on this computer.
  function showFiles() {
    // Rows of data: JSONL from the Library, and CSV or TSV tables. Results and tests are not questions.
    const files = libraryItems.filter(item => item.kind === "jsonl" || /\.(csv|tsv)$/i.test(item.path));
    const list = element("div", "", "examples-hub-list");
    list.append(...files.slice(0, 8).map(item => {
      const pick = button("", () => void showFile(item.path), "picker-item");
      const icon = element("span", "", "picker-icon");
      icon.append(uiIcon("file"));
      const text = element("span", "", "picker-text");
      text.append(element("strong", item.name), element("span", libraryMeta(item), "picker-meta"));
      pick.append(icon, text);
      return pick;
    }));
    const browse = button("Choose a file…", async () => {
      try {
        const path = await invoke("pick_tool_path", { folder: false });
        if (path) void showFile(path);
      } catch (error) { body.append(say(String(error), "error")); }
    });
    const hint = element("p", "JSONL, JSON or CSV, one question a row, with its answer beside it.", "training-hint");
    body.replaceChildren(...(files.length ? [element("p", "In your Library", "picker-heading"), list] : []), hint, actions(browse));
  }

  async function showFile(path, mapping = null) {
    const ask = ++asked;
    body.replaceChildren(say("Reading the file…"));
    try {
      const found = await invoke("own_tests", { action: "read", request: { path, mapping } });
      if (ask !== asked) return;
      const named = path.split(/[\\/]/).pop().replace(/\.[^.]+$/, "");
      showMatch(found, named, mapping, next => showFile(path, next), (title, grade) =>
        invoke("own_tests", { action: "make", request: { path, title, grade, mapping: found.mapping } }));
    } catch (error) {
      if (ask === asked) body.replaceChildren(say(String(error), "error"), actions(button("Choose another", showFiles)));
    }
  }

  // Hugging Face: suggestions that make good tests, then any dataset.
  function showSearch(query = "") {
    const box = element("input");
    Object.assign(box, { type: "search", value: query, placeholder: "Search Hugging Face datasets, like mmlu, gsm8k or truthfulqa", spellcheck: false, autocomplete: "off" });
    box.setAttribute("aria-label", "Search Hugging Face datasets");
    box.setAttribute("autocapitalize", "off");
    const heading = element("p", "", "picker-heading");
    const list = element("div", "", "examples-hub-list");
    body.replaceChildren(box, heading, list, actions());
    const row = (id, words, where = {}) => {
      const pick = button("", () => void showDataset(id, null, where), "picker-item");
      const icon = element("span", "", "picker-icon");
      icon.append(uiIcon("cloud"));
      const text = element("span", "", "picker-text");
      text.append(element("strong", id), element("span", words, "picker-meta"));
      pick.append(icon, text);
      return pick;
    };
    async function run(value) {
      const ask = ++asked;
      heading.textContent = value ? "Searching…" : "Good places to start";
      try {
        if (!value) {
          const found = await invoke("own_tests", { action: "suggested", request: {} });
          if (ask === asked) list.replaceChildren(...found.map(item => row(item.id, item.blurb, { config: item.config, split: item.split })));
          return;
        }
        const found = await invoke("hub", { request: { action: "search", query: value } });
        if (ask !== asked) return;
        heading.textContent = found.results.length ? `Datasets for “${value}”` : "";
        list.replaceChildren(...found.results.map(item => row(item.id, [item.downloads ? `${item.downloads.toLocaleString()} downloads` : "", item.license || ""].filter(Boolean).join(" · "))));
        if (!found.results.length) list.append(element("p", `Nothing on Hugging Face matches “${value}”.`, "picker-empty"));
      } catch (error) {
        if (ask === asked) list.replaceChildren(say(String(error), "error"));
      }
    }
    let timer;
    box.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(() => void run(box.value.trim()), 300); });
    box.addEventListener("keydown", event => { if (event.key === "Enter") { event.preventDefault(); clearTimeout(timer); void run(box.value.trim()); } });
    void run(query);
    box.focus();
  }

  async function showDataset(dataset, mapping = null, where = {}) {
    const ask = ++asked;
    body.replaceChildren(say(`Reading ${dataset}…`));
    try {
      const found = await invoke("own_tests", { action: "hub_read", request: { dataset, mapping, ...where } });
      if (ask !== asked) return;
      const place = { config: found.config, split: found.split };
      showMatch(found, dataset.split("/")[1], mapping, next => showDataset(dataset, next, place), (title, grade, limit) =>
        invoke("own_tests", { action: "hub_make", request: { dataset, ...place, mapping: found.mapping, title, grade, limit } }), dataset);
    } catch (error) {
      if (ask === asked) body.replaceChildren(say(String(error), "error"), actions(button("Choose another", () => showSearch())));
    }
  }

  // Typed here: a question and its answer per row.
  function showWriting() {
    const rows = element("div", "", "own-test-rows");
    const addRow = (question = "", answer = "") => {
      const row = element("div", "", "own-test-row");
      const q = element("input"), a = element("input");
      Object.assign(q, { type: "text", value: question, placeholder: "Question" });
      Object.assign(a, { type: "text", value: answer, placeholder: "Answer" });
      q.setAttribute("aria-label", "Question");
      a.setAttribute("aria-label", "Answer");
      a.setAttribute("autocapitalize", "off");
      a.setAttribute("autocorrect", "off");
      a.spellcheck = false;
      const remove = button("", () => { row.remove(); refresh(); }, "contender-remove");
      remove.setAttribute("aria-label", "Remove this question");
      remove.append(uiIcon("x"));
      for (const box of [q, a]) box.addEventListener("input", refresh);
      row.append(q, a, remove);
      rows.append(row);
      return q;
    };
    const written = () => [...rows.children].map(row => {
      const [q, a] = row.querySelectorAll("input");
      return { prompt: q.value.trim(), answer: a.value.trim() };
    }).filter(item => item.prompt);
    const more = button("Add a question", () => addRow().focus(), "flow-link");
    more.prepend(uiIcon("plus"));
    const grading = gradingFields({ grade: "exact", allowed: ["exact", "contains", "number", "pattern", "judge"], name: "" });
    const save = saveButton(() => written().length ? null : "Write at least one question.",
      (title, grade) => invoke("own_tests", { action: "make", request: { title, grade, cases: written() } }), grading);
    function refresh() { save.refresh(); }
    addRow().focus();
    addRow();
    body.replaceChildren(rows, more, grading.node, save.node);
  }

  // A file's or dataset's match: the questions as the model will see them, and the grading.
  function showMatch(found, name, mapping, rematch, make, dataset = null) {
    const head = element("div", "", "examples-hub-head");
    const what = element("span", "", "picker-text");
    what.append(element("strong", dataset || name), element("span", [
      found.rows ? `${found.rows.toLocaleString()} rows` : "", found.split ? `the ${found.split} split` : "", found.license && found.license !== "other" ? found.license : "",
    ].filter(Boolean).join(" · "), "picker-meta"));
    head.append(what, button("Choose another", show, "flow-link"));
    const current = { ...found.mapping, ...(mapping || {}) };
    const matchBox = element("div", "", "examples-hub-match");
    for (const part of Object.keys(TEST_PARTS)) {
      const label = element("label", "", "examples-hub-part");
      const pick = element("select");
      pick.append(Object.assign(element("option", part === "prompt" ? "Choose a column" : "None"), { value: "" }));
      for (const column of found.columns) {
        const option = element("option", column);
        option.value = column;
        option.selected = current[part] === column;
        pick.append(option);
      }
      pick.addEventListener("change", () => void rematch({ ...current, [part]: pick.value }));
      label.append(element("span", TEST_PARTS[part]), pick);
      matchBox.append(label);
    }
    const cards = element("div", "", "examples-hub-cards");
    for (const item of found.cases) {
      const card = element("div", "", "examples-hub-card");
      card.append(element("p", item.prompt, "examples-hub-prompt"));
      if (item.choices) {
        const list = element("ol", "", "own-test-choices");
        list.append(...item.choices.map(choice => element("li", choice)));
        card.append(list);
      }
      for (const [key, tag] of [["answer", "Answer"], ["tests", "Tests"]]) {
        if (!item[key]) continue;
        const reply = element("p", "", "examples-hub-reply");
        reply.append(element("span", tag, "examples-hub-tag"), element("span", item[key]));
        card.append(reply);
      }
      cards.append(card);
    }
    const grading = gradingFields({ grade: found.grade, name, count: dataset ? found.rows : 0 });
    const save = saveButton(() => !found.cases.length ? "No row makes a question with this match. Choose other columns." : null, make, grading);
    body.replaceChildren(head, matchBox, cards, grading.node, save.node);
  }

  // How answers are graded, the test's name and, for a dataset, how many questions to keep.
  function gradingFields({ grade, allowed = GRADES.map(([key]) => key), name, count = 0 }) {
    const node = element("div", "", "own-test-grading");
    const how = element("select");
    for (const [key, label] of GRADES.filter(([key]) => allowed.includes(key))) {
      const option = element("option", label);
      option.value = key;
      option.selected = key === grade;
      how.append(option);
    }
    const explain = element("p", "", "training-hint");
    const pattern = element("input");
    Object.assign(pattern, { type: "text", placeholder: "A regular expression, e.g. ^(yes|no)\\b", spellcheck: false });
    pattern.setAttribute("aria-label", "Pattern a right answer matches");
    const judge = element("select");
    judge.setAttribute("aria-label", "Model that judges");
    const nameBox = element("input");
    Object.assign(nameBox, { type: "text", value: name, placeholder: "Name of the test" });
    nameBox.setAttribute("aria-label", "Name of the test");
    const keep = element("select");
    keep.setAttribute("aria-label", "How many questions");
    for (const value of [50, 100, 500, 1000].filter((value, index) => !count || index === 0 || value <= count)) {
      const option = element("option", count && value >= count ? `All ${count.toLocaleString()}` : value.toLocaleString());
      option.value = String(value);
      option.selected = value === 100;
      keep.append(option);
    }
    const row = (label, field) => { const part = element("label", "", "examples-hub-part"); part.append(element("span", label), field); return part; };
    const patternRow = row("The pattern", pattern), judgeRow = row("Judged by", judge);
    const paint = () => {
      explain.textContent = GRADES.find(([key]) => key === how.value)?.[2] || "";
      patternRow.hidden = how.value !== "pattern";
      judgeRow.hidden = how.value !== "judge";
      const choices = judges();
      judge.replaceChildren(...(choices.length ? choices : [{ label: "Add a model to Who answers first", contender: null }]).map(({ label, contender }, index) => {
        const option = element("option", label);
        option.value = contender ? String(index) : "";
        return option;
      }));
      node.dispatchEvent(new Event("change"));
    };
    how.addEventListener("change", paint);
    node.append(row("Graded by", how), explain, patternRow, judgeRow, row("Name", nameBox), ...(count ? [row("How many questions", keep)] : []));
    paint();
    for (const field of [pattern, nameBox, judge]) field.addEventListener("input", () => node.dispatchEvent(new Event("change")));
    return {
      node,
      read() {
        const grade = { how: how.value };
        if (how.value === "pattern") grade.pattern = pattern.value;
        if (how.value === "judge") grade.judge = judges()[Number(judge.value)]?.contender || null;
        return { title: nameBox.value.trim(), grade, limit: Number(keep.value) || undefined };
      },
      problem() {
        if (!nameBox.value.trim()) return "Give the test a name.";
        if (how.value === "pattern" && !pattern.value.trim()) return "Write the pattern a right answer matches.";
        if (how.value === "judge" && !judge.value) return "Add the judging model to Who answers first, or choose another way of grading.";
        return null;
      },
    };
  }

  function saveButton(blocked, make, grading) {
    const note = element("p", "", "flow-summary");
    const save = button("Save the test", async () => {
      const { title, grade, limit } = grading.read();
      save.disabled = true;
      save.textContent = "Saving…";
      try {
        const made = await make(title, grade, limit);
        panel.remove();
        onSaved(made);
      } catch (error) {
        save.disabled = false;
        save.textContent = "Save the test";
        note.textContent = String(error).replace(/^Error:\s*/, "");
        note.dataset.state = "error";
      }
    }, "primary-action");
    const refresh = () => {
      const problem = blocked() || grading.problem();
      save.disabled = Boolean(problem);
      note.textContent = problem || "";
      note.dataset.state = "";
    };
    grading.node.addEventListener("change", refresh);
    refresh();
    const node = element("div", "", "own-test-save");
    node.append(note, actions(save));
    return { node, refresh };
  }

  function actions(...extra) {
    const row = element("div", "", "example-actions");
    row.append(button("Cancel", close), ...extra);
    return row;
  }

  paintKinds();
  paintSources();
  panel.append(kinds, kindHint, sources, body);
  void loadLibrary().catch(() => {}).finally(() => { if (source === "file") showFiles(); });
  showFiles();
  return panel;
}

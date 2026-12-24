// Fine-tuning as four steps: a model to start from, examples to teach it with, how it learns,
// and how long. The result shows the same prompts answered before and after.
const METHODS = {
  sft: { title: "Copy the answers", text: "Learns to reply like your examples.", needs: "a prompt and a response" },
  dpo: { title: "Prefer the better answer", text: "Learns which of two answers is better.", needs: "a prompt, a chosen and a rejected answer" },
  grpo: { title: "Reward the right answer", text: "Tries answers and is rewarded when one matches.", needs: "a prompt and an answer" },
  distill: { title: "Learn from a teacher", text: "Copies how another model answers the same prompts.", needs: "a prompt and a response" },
};

function flowStep(number, title, hint, ...content) {
  const step = element("section", "", "task-field full flow-step");
  const head = element("div", "", "flow-head");
  head.append(element("span", String(number), "flow-number"), element("strong", title));
  step.append(head);
  if (hint) step.append(element("p", hint, "training-hint"));
  step.append(...content.filter(Boolean));
  return step;
}

function renderPosttrainFields(tool, state) {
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
  // The step titles name each field, so the field labels step aside.
  for (const key of ["checkpoint", "data", "method"]) rows[key].querySelector("label").hidden = true;
  rows.method.hidden = true;

  // 2. Examples: checked as soon as they are chosen, or written here.
  const summary = element("p", "", "flow-summary");
  const editor = element("div", "", "examples-editor");
  editor.hidden = true;
  const write = button("Write examples", () => openEditor(), "flow-link");
  write.prepend(uiIcon("plus"));
  // Or from a Hugging Face dataset, matched to the method and saved to the workspace.
  const fromHub = button("From Hugging Face", () => openHub(), "flow-link");
  fromHub.prepend(uiIcon("cloud"));
  const sources = element("div", "", "examples-sources");
  sources.append(write, fromHub);
  const hubBox = element("div");
  let hubPanel = null;
  function openHub() {
    editor.hidden = true;
    sources.hidden = true;
    hubPanel = hubExamplesPanel({
      method: () => input("method").value || "sft",
      onSaved: saved => {
        hubPanel = null;
        sources.hidden = false;
        set("data", saved.path);
        void loadLibrary(true).then(() => input("data").dispatchEvent(new Event("input"))).catch(() => {});
      },
      onClose: () => { hubPanel = null; sources.hidden = false; },
    });
    hubBox.replaceChildren(hubPanel);
  }
  function editorRow(prompt = "", response = "") {
    const row = element("div", "", "example-row");
    const ask = element("textarea");
    ask.placeholder = "Prompt, e.g. What colour is the sky?";
    ask.value = prompt;
    const reply = element("textarea");
    reply.placeholder = "The answer you want, e.g. Blue.";
    reply.value = response;
    const remove = button("", () => { row.remove(); }, "example-remove");
    remove.setAttribute("aria-label", "Remove this example");
    remove.append(uiIcon("x"));
    // Examples are taught word for word, so nothing may rewrite them as they are typed.
    for (const box of [ask, reply]) { box.rows = 2; box.spellcheck = false; box.setAttribute("autocorrect", "off"); }
    row.append(ask, reply, remove);
    return row;
  }
  function openEditor() {
    editor.hidden = false;
    sources.hidden = true;
    if (!editor.children.length) {
      const list = element("div", "", "example-rows");
      list.append(editorRow(), editorRow(), editorRow());
      const another = button("Another example", () => { list.append(editorRow()); list.lastChild.querySelector("textarea").focus(); });
      another.prepend(uiIcon("plus"));
      const name = element("input");
      name.type = "text";
      name.placeholder = "Name, e.g. colours";
      name.setAttribute("aria-label", "Name for these examples");
      name.spellcheck = false;
      name.autocomplete = "off";
      name.setAttribute("autocorrect", "off");
      const saveButton = button("Save examples", async () => {
        const pairs = [...list.children].map(row => {
          const [prompt, response] = row.querySelectorAll("textarea");
          return { prompt: prompt.value, response: response.value };
        });
        try {
          const saved = await invoke("examples", { action: "save", request: { rows: pairs, name: name.value || "examples" } });
          editor.hidden = true;
          sources.hidden = false;
          set("data", saved.path);
          void loadLibrary(true).then(() => input("data").dispatchEvent(new Event("input"))).catch(() => {});
        } catch (error) { summary.textContent = String(error); summary.dataset.state = "error"; }
      }, "primary-action");
      const cancel = button("Cancel", () => { editor.hidden = true; sources.hidden = false; });
      const actions = element("div", "", "example-actions");
      actions.append(another, name, cancel, saveButton);
      editor.append(element("p", "A few examples are enough to see a change. Each one is a prompt and the answer you want.", "training-hint"), list, actions);
    }
    editor.querySelector("textarea").focus();
  }

  // 3. Method cards: the ones the examples can feed, the best fit marked.
  const cards = element("div", "", "method-cards");
  cards.setAttribute("role", "radiogroup");
  cards.setAttribute("aria-label", "How it learns");
  function paintMethods() {
    const fit = state.examples?.methods;
    const chosen = input("method").value;
    cards.replaceChildren(...Object.entries(METHODS).map(([key, method]) => {
      const card = button("", () => { set("method", key); paintMethods(); hubPanel?.rematch(); }, "method-card");
      card.setAttribute("role", "radio");
      card.setAttribute("aria-checked", String(chosen === key));
      const usable = !fit || fit.includes(key);
      card.disabled = !usable;
      card.append(element("strong", method.title), element("span", usable ? method.text : `Needs examples with ${method.needs}.`));
      if (fit && fit[0] === key) card.append(element("span", "Fits your examples", "badge pass"));
      return card;
    }));
  }

  let checking = 0;
  async function checkExamples() {
    const path = input("data").value.trim();
    const ticket = ++checking;
    state.examples = undefined;
    summary.dataset.state = "";
    if (!path) { summary.textContent = ""; paintMethods(); refreshReady(); return; }
    summary.textContent = "Reading the examples…";
    try {
      const found = await invoke("examples", { action: "check", request: { path: absolutePath(path) } });
      if (ticket !== checking) return;
      state.examples = found;
      const example = found.example.prompt && `“${found.example.prompt.replace(/\s+/g, " ").slice(0, 60)}” → “${found.example.reply.replace(/\s+/g, " ").slice(0, 40)}”`;
      summary.textContent = [`${found.count.toLocaleString()} example${found.count === 1 ? "" : "s"}`, example].filter(Boolean).join(" · ");
      // A method the examples cannot feed gives way to one they can.
      if (found.methods.length && !found.methods.includes(input("method").value)) set("method", found.methods[0]);
    } catch (error) {
      if (ticket !== checking) return;
      state.examples = { error: String(error), methods: [] };
      summary.textContent = String(error);
      summary.dataset.state = "error";
    }
    paintMethods();
    refreshReady();
  }
  input("data").addEventListener("change", checkExamples);

  rows["max-steps"].querySelector("label").textContent = "How long (steps)";
  // How long it should take, from this model's own last run, and whether it fits in memory.
  const estimate = element("p", "", "flow-summary flow-estimate");
  let fitting = 0;
  async function paintEstimate() {
    const model = input("checkpoint").value.trim(), steps = Number(input("max-steps").value) || 0;
    if (!model) { estimate.replaceChildren(); return; }
    const ticket = ++fitting;
    await loadRuns().catch(() => {});
    const path = absolutePath(model);
    const past = savedRuns.find(run => run.kind === "posttrain" && run.status === "Complete"
      && (run.details || []).some(([label, value]) => label === "Model" && absolutePath(value) === path)
      && (run.summary || []).some(([label]) => label === "Run time"));
    const made = trainingEstimate("posttrain", run => run === past, steps);
    const time = past && made && steps ? estimateWords(made, steps) + (made.rough ? "" : ", going by its last run")
      : "Its first run shows how long a step takes";
    if (ticket !== fitting) return;
    // The time follows the step count at once; whether it fits depends only on the model,
    // so that slower check is asked once per model and kept.
    const known = fitsFor.get(path);
    const paint = fit => estimate.replaceChildren(element("span", time), ...(fit ? [
      element("span", fit.words || "", "model-fit " + ({ qlora: "maybe" }[fit.fits] || fit.fits || ""))] : []));
    paint(known);
    if (known !== undefined) return;
    const fit = await invoke("examples", { action: "fits", request: { path } }).catch(() => null);
    fitsFor.set(path, fit);
    if (ticket === fitting) paint(fit);
  }
  const fitsFor = new Map();
  for (const key of ["checkpoint", "max-steps"]) input(key).addEventListener("change", paintEstimate);
  input("max-steps").addEventListener("input", paintEstimate);
  void paintEstimate();
  const more = buildOptionalSection("More", [rows.finetune, rows.hardware, rows.output],
    Boolean(state.fields.output || state.fields.finetune));
  paintMethods();
  void checkExamples();
  return [
    flowStep(1, "Start from", "A model you trained or downloaded. It stays as it is; the changes are saved separately.", rows.checkpoint),
    flowStep(2, "Teach it with", "Examples from your Library, a Hugging Face dataset, or written here.", rows.data, summary, sources, editor, hubBox),
    flowStep(3, "How it learns", "", cards, rows.method),
    flowStep(4, "How long", "", rows["max-steps"], estimate),
    more,
  ];
}

// The same prompts answered before and after training, from the "Sample before/after N" lines.
function comparisonBlock(lines) {
  const samples = new Map();
  for (const line of lines) {
    const match = line.match(/^Sample (before|after) (\d+): (\{.*\})$/);
    if (!match) continue;
    try {
      const { prompt, reply, wanted } = JSON.parse(match[3]);
      const entry = samples.get(match[2]) || { prompt, wanted };
      entry[match[1]] = reply;
      samples.set(match[2], entry);
    } catch { /* a cut-off line arrives whole on the next poll */ }
  }
  if (!samples.size) return null;
  const block = element("div", "", "comparison");
  block.append(element("strong", "Same prompts, before and after"));
  for (const entry of samples.values()) {
    const card = element("div", "", "comparison-card");
    card.append(element("p", entry.prompt.trim(), "comparison-prompt"));
    if (entry.wanted) card.append(element("p", `Wanted: ${entry.wanted}`, "comparison-wanted"));
    const pair = element("div", "", "comparison-pair");
    for (const [stage, label] of [["before", "Before"], ["after", "After"]]) {
      const side = element("div", "", "comparison-side");
      side.dataset.stage = stage;
      side.append(element("span", label, "badge"), element("pre", entry[stage] ?? (stage === "after" ? "Training…" : ""), entry[stage] === undefined ? "pending" : ""));
      pair.append(side);
    }
    card.append(pair);
    block.append(card);
  }
  return block;
}

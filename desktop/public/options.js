// "All options": every flag of the engine command that the form does not show, read from the
// command's own parser. Closed until asked for; a search finds one by name or by what it does.
const toolOptions = new Map();
const OPTION_TOOLS = new Set(["pretrain", "posttrain", "dataprep", "serve", "bench", "test"]);

function optionControl(item, state, changed) {
  const current = state.more?.[item.key];
  const store = value => {
    state.more ??= {};
    const fallback = item.default === null || item.default === undefined ? "" : String(item.default);
    if (value === "" || value === fallback) delete state.more[item.key];
    else state.more[item.key] = value;
    changed();
  };
  let control;
  if (item.kind === "switch" || item.kind === "toggle") {
    control = element("div", "", "device-options option-switch");
    control.setAttribute("role", "group");
    control.setAttribute("aria-label", item.label);
    const on = current !== undefined ? current === "true" : Boolean(item.default);
    for (const [value, label] of [["true", "On"], ["false", "Off"]]) {
      const option = button(label, () => store(value));
      option.setAttribute("aria-pressed", String(on === (value === "true")));
      control.append(option);
    }
    return control;
  }
  if (item.kind === "choice") {
    control = element("select");
    for (const choice of item.choices) {
      const option = element("option", choice);
      option.value = choice;
      option.selected = (current ?? String(item.default ?? "")) === choice;
      control.append(option);
    }
    control.addEventListener("change", () => store(control.value));
  } else {
    control = element("input");
    control.type = item.kind === "text" ? "text" : "number";
    if (item.kind === "float") control.step = "any";
    control.value = current ?? "";
    control.placeholder = item.default === null || item.default === undefined || item.default === "" ? "Not set" : String(item.default);
    control.spellcheck = false;
    control.addEventListener("change", () => store(control.value.trim()));
  }
  control.setAttribute("aria-label", item.label);
  return control;
}

function allOptionsSection(tool, state, own) {
  const details = element("details", "", "optional-fields all-options");
  const summary = element("summary", "More options");
  const count = element("span", "", "option-count");
  summary.append(count);
  const search = element("input");
  search.type = "search";
  search.placeholder = "Find any engine option, e.g. learning rate, LoRA, memory";
  search.setAttribute("aria-label", "Find an option");
  search.spellcheck = false;
  const body = element("div", "", "option-groups");
  details.append(summary);
  // The form's own optional fields come first, as they were; the engine's flags follow, searchable.
  if (own) {
    const first = element("section", "", "option-group own-options");
    const grid = own.querySelector(".optional-grid");
    first.append(grid);
    details.append(first);
  }
  details.append(search, body);
  const skip = desktopTools[tool].fields.map(spec => spec.key).join(",");
  const words = () => {
    const set = Object.keys(state.more || {}).length;
    count.textContent = set ? ` · ${set} changed` : "";
  };
  function paint() {
    const found = toolOptions.get(tool);
    if (!found) return;
    if (found.error) { body.replaceChildren(element("p", found.error, "empty-result")); return; }
    const query = search.value.trim().toLowerCase();
    const shown = found.filter(item => !query || [item.label, item.key, item.help].join(" ").toLowerCase().includes(query));
    const groups = new Map();
    for (const item of shown) groups.set(item.group, [...(groups.get(item.group) || []), item]);
    body.replaceChildren(...[...groups].map(([name, items]) => {
      const group = element("section", "", "option-group");
      group.append(element("h3", name));
      for (const item of items) {
        const row = element("div", "", "option-row");
        const set = state.more?.[item.key] !== undefined;
        row.classList.toggle("changed", set);
        const text = element("div", "", "option-text");
        text.append(element("strong", item.label));
        if (item.help) text.append(element("span", item.help, "option-help"));
        text.title = "--" + item.key;
        const reset = button("", () => { delete state.more[item.key]; words(); paint(); }, "option-reset");
        reset.setAttribute("aria-label", "Back to default: " + item.label);
        reset.append(uiIcon("x"));
        reset.hidden = !set;
        row.append(text, optionControl(item, state, () => { words(); paint(); }), reset);
        group.append(row);
      }
      return group;
    }));
    if (!shown.length) body.append(element("p", "No option matches. Try another word.", "empty-result"));
  }
  const load = () => {
    if (toolOptions.has(tool)) { paint(); return; }
    body.replaceChildren(element("p", "Reading the options…", "empty-result"));
    invoke("tool_options", { name: tool, skip })
      .then(found => toolOptions.set(tool, found))
      .catch(error => toolOptions.set(tool, { error: String(error) }))
      .finally(paint);
  };
  details.addEventListener("toggle", () => { if (details.open) { load(); search.focus(); } });
  search.addEventListener("input", paint);
  details.open = Boolean(Object.keys(state.more || {}).length) || Boolean(own?.open);
  if (details.open) load();
  words();
  return details;
}

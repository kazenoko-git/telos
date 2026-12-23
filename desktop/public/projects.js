// Capture a snapshot so subsequent edits cannot silently alter the job.
function selectProject(state, value, settings = {}) {
  if (state === runningTask?.state) return;
  const model = readGraph(value);
  const cfg = model.training || {};
  const adapter = settings.adapter || cfg.adapter || "auto";
  const fields = {
    source: JSON.stringify(model, null, 2), adapter, dataset: settings.dataset || "",
    steps: settings.updates || cfg.steps || 120, batch_size: settings.batch || cfg.batch_size || 8,
    lr: settings.lr || cfg.lr || 0.001, optimizer: settings.optimizer || cfg.optimizer || "adamw",
    accumulation: 1, device: "auto",
  };
  Object.assign(state, { fields, run: undefined, notice: undefined, startedAt: undefined });
  showTool("project");
}

function openProjectTraining(tab) {
  if (!$("code-view").hidden && (language === "python" || jsonEdited)) {
    status("Apply the graph in Blocks before transferring it to Training.", true);
    return;
  }
  openBrowserTab("Training");
  showTool("project");
  selectProject(currentTaskState(), tab.blueprint.graph, tab.blueprint.runSettings);
}

function projectLibrary(state) {
  const library = element("div", "", "project-library");
  const entries = [];
  for (const tab of browserTabs) {
    const snapshot = tab.blueprint;
    if (tab.view === "Blueprints" && snapshot?.graph && !(snapshot.code && (snapshot.language === "python" || snapshot.jsonEdited))) {
      entries.push([snapshot.graph, "Open · " + (tab.title || "Blueprints"), snapshot.runSettings]);
    }
  }
  const starters = [];
  for (const [key, model] of Object.entries(templates)) {
    if (key.startsWith("saved-")) entries.push([model, "Saved"]);
    else starters.push([model, datasets[model.training?.adapter] || "Example data"]);
  }
  function group(title, list) {
    if (!list.length) return;
    const grid = element("div", "", "project-grid");
    for (const [model, origin, settings] of list) {
      const item = button("", () => selectProject(state, model, settings));
      const name = model.name || "Untitled architecture";
      item.append(element("strong", name), element("span", origin + " · " + model.nodes.length + " blocks"));
      item.title = name;
      grid.append(item);
    }
    library.append(element("h3", title), grid);
  }
  group("Your projects", entries);
  group("Start from a template", starters);
  return library;
}

function projectFields(state) {
  const f = state.fields;
  desktopTools.project.fields = [];
  if (!f.source) return [projectLibrary(state)];
  const model = JSON.parse(f.source);
  const summary = element("div", "", "project-summary");
  const change = button("Change project", () => {
    if (runningTask?.state === state) return;
    Object.assign(state, {fields:{}, run:undefined, startedAt:undefined, notice:undefined});
    showTool("project");
  });
  summary.append(element("strong", model.name || "Untitled architecture"), change);
  function field(key, label, choices = [], kind = "number") {
    const spec = { key, label, choices, kind, required:true };
    desktopTools.project.fields.push(spec);
    return taskField(spec, state);
  }
  const data = element("div", "", "task-field full");
  const select = element("select");
  select.id = "project-data";
  const label = element("label", "Dataset");
  label.htmlFor = select.id;
  const paths = new Set([f.dataset, ...JSON.parse(localStorage.getItem("telos.datasets." + f.adapter) || "[]"),
    ...(workspaceDatasets[f.adapter] || [])]);
  select.add(new Option(datasets[f.adapter] || "Example data", ""));
  for (const path of paths) if (path) select.add(new Option(path.split("/").slice(-2).join("/"), path));
  select.value = f.dataset;
  select.onchange = () => { f.dataset = select.value; };
  data.append(label, select);
  if (["points","volume","image","text","tabular","sequence","audio","video","paired","auto"].includes(f.adapter)) {
    data.append(button("Browse…", async () => {
      try {
        const path = await invoke("pick_tool_path", {folder:f.adapter === "image"});
        if (!path || currentTaskState() !== state || state.fields !== f) return;
        f.dataset = path;
        showTool("project");
      } catch (error) { taskNotice(state, String(error)); }
    }));
  }
  data.classList.add("project-data");
  enhanceSelect(select);
  const lr = field("lr", "Learning rate");
  Object.assign(lr.querySelector("input"), {step:"any", min:"0.000000000001"});
  const tuning = [lr, field("optimizer","Optimizer",["adamw","adam","sgd"])];
  const items = [summary, data, field("steps","Training updates"),
    field("device","Local hardware",["auto","mps","cuda","cpu"])];
  if (f.adapter !== "graph") items.push(field("batch_size","Samples per batch"));
  if (f.adapter !== "adversarial") items.push(field("accumulation","Batches per update"));
  items.push(buildOptionalSection("Optimizer & learning rate", tuning));
  return items;
}

function projectResult(state) {
  const checkpoint = state.run.output?.match(/^Checkpoint: (.+)$/m)?.[1];
  if (!checkpoint) return [];
  const f = state.fields;

  const dataset = f.dataset;
  const open = withIcon(button("Open trained model in Blocks", () => {
    openBrowserTab("Blueprints");
    setGraph(JSON.parse(f.source));
    queueMicrotask(() => {
      $("blueprint-adapter").value = f.adapter;
      refreshSelect($("blueprint-adapter"));
      syncAdapterUI();
      populateDatasets(dataset, false);
      $("blueprint-checkpoint").value = checkpoint;
      updateRunButtons();
    });
  }), "external", true);
  return [open];
}

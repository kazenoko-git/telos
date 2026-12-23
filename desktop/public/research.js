// Keep imported research data in the side panel, outside persisted workspace metadata.
function readTrial(text) {
  let rows;
  try {
    const data = JSON.parse(text);
    rows = Array.isArray(data) ? data : data?.results ?? [data];
  } catch {
    rows = text.trim().split(/\r?\n/).filter(line => line.trim()).map(line => JSON.parse(line));
  }
  if (!Array.isArray(rows) || !rows.length || rows.some(row => !row || typeof row !== "object"))
    throw Error("Choose a JSON record, array of records or JSONL training log.");
  const series = key => rows.map(row => row[key]).filter(Number.isFinite);
  const speeds = series("tokens_per_second").filter(n => n > 0).sort((a, b) => a - b);
  const mid = Math.floor(speeds.length / 2);
  const speed = speeds.length ? (speeds[mid] + speeds[Math.floor((speeds.length - 1) / 2)]) / 2 : null;
  const losses = series("loss");
  const loss = losses.at(-1);
  const zero = series("zero_advantage_fraction").at(-1);
  const score = series("accuracy").at(-1);
  if ([speed, loss, zero, score].every(n => n == null)) throw Error("No supported metrics found.");
  const notes = [];
  if (zero >= .5) notes.push(`${(100 * zero).toFixed(1)}% zero advantages. Check reward variation across each rollout group.`);
  if (losses.length >= 3 && loss > losses.at(-2) && losses.at(-2) > losses.at(-3))
    notes.push("Loss rose twice in succession. Inspect batch composition and learning rate before changing settings.");
  const conditions = {};
  for (const key of ["model", "tokenizer", "batch_size", "grad_accum", "seq_len", "hardware"]) {
    const values = new Set(rows.map(row => row[key]));
    if (values.size === 1 && rows[0][key] != null) conditions[key] = JSON.stringify(rows[0][key]);
  }
  return { speed, loss, score, zero, notes, conditions, count: rows.length };
}

function buildResearch() {
  const root = $("research-view");
  const header = element("div", "", "research-heading");
  const close = button("×", toggleResearch);
  close.setAttribute("aria-label", "Close research assistant");
  header.append(element("h2", "Research"), close);
  const context = element("div");
  context.id = "research-context";
  root.append(header);
  const controls = element("nav", "", "research-nav");
  const compare = element("section");
  compare.append(element("p", "Compare local JSON or JSONL snapshots. Imports stay in this panel."));
  const panels = { Ask: assistantPanel(), Live: livePanel(), Hardware: hardwarePanel(), Compare: compare, Budget: budgetPanel() };
  root.append(controls, context, ...Object.values(panels));
  for (const [title, panel] of Object.entries(panels)) {
    const choice = button(title, () => {
      for (const other of Object.values(panels)) other.hidden = other !== panel;
      for (const item of controls.children) item.setAttribute("aria-pressed", String(item === choice));
      if (!root.hidden) panel.refresh?.();
    });
    controls.append(choice);
  }
  controls.firstChild.click();
  const grid = element("section", "", "trials");
  const report = element("section");
  report.setAttribute("aria-live", "polite");
  const trials = [];
  const budget = element("section", "", "research-budget");
  budget.append(element("h2", "Plan an A → B → B → A comparison"));
  const fields = ["Tokens per trial", "USD per hour", "Total budget (USD)"].map(name => {
    const label = element("label", name);
    const input = element("input");
    input.type = "number";
    input.min = 0;
    input.step = "any";
    input.oninput = update;
    label.append(input);
    budget.append(label);
    return input;
  });
  const estimate = element("p");
  budget.append(estimate);
  function update() {
    const [a, b] = trials;
    budget.hidden = !(a?.speed && b?.speed);
    report.replaceChildren();
    estimate.textContent = "Load two throughput samples and enter positive values to estimate four runs. No jobs will start.";
    if (!a || !b) return;
    const unknown = ["model", "tokenizer", "batch_size", "grad_accum", "seq_len", "hardware"]
      .filter(key => !a.conditions[key] || a.conditions[key] !== b.conditions[key]);
    report.append(element("p", unknown.length ? "Different, variable or missing settings — " + unknown.join(", ") :
      "Recorded settings match. Check warmup, power mode and evaluation data separately."));
    if (a.score != null && b.score != null)
      report.append(element("p", "Accuracy change (B − A)  " + (b.score - a.score).toFixed(4)));
    if (!a.speed || !b.speed) return;
    report.append(element("p", "Observed throughput B / A  " + (b.speed / a.speed).toFixed(3) + "×. This ratio alone does not establish a win."));
    const [tokens, rate, cap] = fields.map(input => input.valueAsNumber);
    if (![tokens, rate, cap].every(n => n > 0)) return;
    const hours = 2 * tokens * (1 / a.speed + 1 / b.speed) / 3600;
    const cost = hours * rate;
    estimate.textContent = `Estimated ${(60 * hours).toFixed(1)} min · $${cost.toFixed(3)} · ${cost > cap ? "Over budget" : "Within budget"} before startup, retries and billing minimums. Budget is advisory.`;
  }
  for (const [i, title] of ["A · Baseline", "B · Candidate"].entries()) {
    const card = element("article");
    const file = element("input");
    file.type = "file";
    file.accept = ".json,.jsonl";
    file.setAttribute("aria-label", title);
    file.hidden = true;
    const choose = button("Import…", () => file.click());
    choose.setAttribute("aria-label", "Import " + title);
    const output = element("div");
    file.onchange = async () => {
      const selected = file.files[0];
      trials[i] = null;
      update();
      file.disabled = true;
      try {
        if (!selected || selected.size > 8 * 1024 * 1024) throw Error("Choose a file up to 8 MiB.");
        const trial = trials[i] = readTrial(await selected.text());
        output.replaceChildren(element("p", selected.name + " · " + trial.count + " records"));
        for (const [label, value] of [["Median tok/s", trial.speed], ["Latest loss", trial.loss],
          ["Latest accuracy", trial.score], ["Zero advantage fraction", trial.zero]]) {
          if (value != null) output.append(element("p", label + "   " + Number(value.toPrecision(6))));
        }
        for (const note of trial.notes) output.append(element("strong", note));
      } catch (error) { output.textContent = error.message; }
      finally { file.disabled = false; file.value = ""; update(); }
    };
    card.append(element("h2", title), choose, file, output);
    grid.append(card);
  }
  compare.append(grid, report, budget);
  update();
}

function researchField(parent, name, initial, type = "number") {
  const label = element("label", name);
  const input = element("input");
  input.type = type;
  input.value = initial;
  label.append(input);
  parent.append(label);
  return input;
}

function hardwarePanel() {
  const panel = element("section", "", "research-budget");
  panel.append(element("h2", "Memory estimate"));
  const size = researchField(panel, "Target parameters", "50M", "text");
  const context = researchField(panel, "Context tokens", 512);
  const batch = researchField(panel, "Effective batch", 16);
  const vocab = researchField(panel, "Vocabulary", 8192);
  const result = element("p");
  result.setAttribute("role", "status");
  const gib = bytes => (bytes / 2 ** 30).toFixed(1);
  const plan = button("Estimate hardware", async () => {
    plan.disabled = true;
    for (const field of [size, context, batch, vocab]) field.disabled = true;
    result.textContent = "Checking local capacity…";
    try {
      const r = await invoke("hardware_advice", {
        request: {
          size: size.value, context: context.valueAsNumber,
          batch: batch.valueAsNumber, vocab: vocab.valueAsNumber
        }
      });
      result.textContent = `Detected ${r.device} · ${gib(r.memory)} GiB. ${r.params.toLocaleString()} parameters.\n` +
        (r.choice ? `Recommended: ${r.choice} · microbatch ${r.batch_size} × ${r.grad_accum} accumulation = ${r.effective_batch}. Checkpointing ${r.checkpointing ? "on" : "off"}.\nEstimated peak ${gib(r.estimated_peak_bytes)} GiB of ${gib(r.allocation_budget_bytes)} GiB allocation budget.`
          : "No tested single device fits through 512 GiB. Reduce context or model size.");
    } catch (error) { result.textContent = String(error); }
    finally {
      plan.disabled = false;
      for (const field of [size, context, batch, vocab]) field.disabled = false;
    }
  }, "accent");
  panel.oninput = () => { result.textContent = ""; };
  const useSize = button("Use benchmark size", () => {
    size.value = $("task-input-params").value;
    result.textContent = "";
  });
  useSize.id = "research-use-size";
  const dense = [...panel.children];
  const caveat = element("p", "Estimate only (MLX 60% memory ceiling + 1 GiB reserve). Not a live benchmark.");
  // researchContext() owns the "Use benchmark size" button's visibility.
  dense.push(plan, result, caveat);
  const measured = element("div", "", "measured-memory");
  panel.append(useSize, plan, result, caveat, measured);
  // Follow the open training form until the user types their own value.
  const follows = [[size, "params"], [context, "seq-len"], [batch, "effective-batch"]];
  for (const [field] of follows) field.addEventListener("input", () => { field.dataset.edited = "true"; });
  panel.refresh = () => {
    const blueprint = activeView === "Blueprints";
    for (const node of dense) node.hidden = blueprint;
    measured.hidden = !blueprint;
    if (blueprint) return renderMeasuredMemory(measured);
    for (const [field, key] of follows) {
      const value = $("task-input-" + key)?.value.trim();
      if (value && !field.dataset.edited && field.value !== value && !field.disabled) {
        field.value = value;
        result.textContent = "";
      }
    }
  };
  return panel;
}

function formatBytes(bytes) {
  const units = ["B", "KiB", "MiB", "GiB"];
  let value = bytes, unit = 0;
  while (value >= 1024 && unit < units.length - 1) { value /= 1024; unit++; }
  return (unit ? value.toFixed(1) : String(value)) + " " + units[unit];
}

// The dense-transformer estimator cannot model a custom graph, so Blueprints show what Train measured.
function renderMeasuredMemory(root) {
  const run = blueprintRun?.memory ? blueprintRun : null;
  const current = run && graph && run.source === visibleSource().source;
  const signature = JSON.stringify([current, run?.startedAt, graph?.name]);
  if (root.dataset.signature === signature) return;
  root.dataset.signature = signature;
  const heading = element("h2", "Training memory");
  if (!current) {
    const changed = run && run.name === (graph?.name || "Blueprint") + " training";
    root.replaceChildren(heading,
      element("p", changed ? "The graph changed since the last measurement. Train again to measure this version."
        : "Train this blueprint to measure the memory it needs. Télos records it during the real run."),
      button("Train and measure", () => $("blueprint-train").click(), "accent"));
    return;
  }
  const m = run.memory;
  const rows = [
    ["Weights", m.weights], ["Gradients", m.gradients],
    ["Optimizer state", m.optimizer], ["Activations", m.activations],
  ];
  const list = element("dl", "", "run-metrics");
  for (const [label, bytes] of rows) list.append(element("dt", label), element("dd", formatBytes(bytes)));
  const total = element("dl", "", "run-metrics measured-total");
  total.append(element("dt", "Peak tensor memory"), element("dd", formatBytes(m.total)));
  if (Number.isFinite(m.allocator_peak))
    total.append(element("dt", "CUDA allocator peak"), element("dd", formatBytes(m.allocator_peak)));
  root.replaceChildren(heading, list, total,
    element("p", `Measured on ${m.device.toUpperCase()} during the last Train · ${run.trainable.toLocaleString()} trainable weights. ` +
      "Activations are from the largest update. Excludes Python and framework overhead."));
}

function budgetPanel() {
  const panel = element("section", "", "research-budget");
  panel.append(element("h2", "Local job limit"));
  const rate = researchField(panel, "USD per hour", "");
  const limit = researchField(panel, "Total USD", "");
  const meter = element("p");
  const message = element("p");
  message.setAttribute("role", "status");
  async function change(action) {
    try {
      const data = await invoke("research_budget", { action, rate: rate.valueAsNumber || null, limit: limit.valueAsNumber || null });
      meter.textContent = budgetSummary(data);
      refreshTaskBudget();
      message.textContent = action === "set" ? "New local job limit active." : "Limit removed.";
    } catch (error) { message.textContent = String(error); }
  }
  panel.refresh = async () => {
    try { meter.textContent = budgetSummary(await invoke("research_budget", { action: "status" })); }
    catch (error) { meter.textContent = String(error); }
  };
  panel.append(button("Set local job limit", () => change("set"), "accent"), meter,
    element("p", "Applies only to local Desktop jobs until you quit; jobs stop immediately at the cutoff. Assistant provider billing and hosted endpoints are billed separately."),
    button("Remove limit", () => change("clear")), message);
  return panel;
}

function budgetSummary(data) {
  return data ? `$${(data.rate * data.seconds / 3600).toFixed(4)} left of $${data.limit} at $${data.rate}/h · ${Math.floor(data.seconds)} s remaining` : "No local job limit";
}

function liveRows(text) {
  const rows = [];
  for (const line of text.split(/[\r\n]+/)) {
    if (line.trimStart().startsWith("{")) {
      try { rows.push(JSON.parse(line)); } catch { /* partial record */ }
      continue;
    }
    const row = {};
    for (const [key, pattern] of Object.entries({
      step: /\bstep\s*[:=]?\s*(\d+)/i, loss: /\bloss\s*[:=]\s*([-+.\deE]+)/i,
      tokens_per_second: /([\d,.]+)\s*tok\/s/i, zero_advantage_fraction: /zero_advantage_fraction\s*[:=]\s*([.\d]+)/i
    })) {
      const match = line.match(pattern);
      if (match) row[key] = Number(match[1].replaceAll(",", ""));
    }
    if (Object.keys(row).length) rows.push(row);
  }
  return rows;
}

function livePanel() {
  const panel = element("section", "", "live-panel");
  const heading = element("h2");
  const meter = element("p");
  const metrics = element("div", "", "live-metrics");
  const notes = element("p");
  const tail = element("pre");
  const error = element("p");
  const actions = element("div", "", "research-nav");
  const back = button("Follow Desktop", () => refresh("close"));
  actions.append(button("Follow log…", () => refresh("open")), back);
  panel.append(heading, meter, metrics, notes, actions, error, tail);
  let revision = 0;
  async function refresh(action = "status") {
    const version = ++revision;
    try {
      const watched = await invoke("research_log", { action });
      if (action === "open" && !watched) return;
      const tool = watched ? null : await invoke("tool_status", { knownLength: null });
      const run = watched || (blueprintRun && (!tool || blueprintRun.startedAt > lastToolStartedAt) ? blueprintRun : tool);
      const budget = await invoke("research_budget", { action: "status" });
      if (version !== revision) return;
      error.textContent = "";
      meter.textContent = budgetSummary(budget);
      back.hidden = !watched;
      heading.textContent = run ? run.name + " · " + run.status : "Waiting for a run";
      tail.classList.toggle("waiting", !run);
      tail.textContent = run ? run.output.slice(-1800) : "Start a job in any tab or follow a JSONL or text log to see live metrics.";
      tail.scrollTop = tail.scrollHeight;
      const rows = liveRows(run?.output || "");
      metrics.replaceChildren();
      notes.textContent = "";
      for (const [key, label] of [["step", "Step"], ["loss", "Loss"], ["tokens_per_second", "Tokens / s"], ["zero_advantage_fraction", "Zero advantage"]]) {
        const values = rows.map(row => row[key]).filter(Number.isFinite).slice(-48);
        if (!values.length) continue;
        const box = element("div", label);
        box.append(element("strong", String(values.at(-1))));
        const min = Math.min(...values), span = Math.max(...values) - min || 1;
        const bars = element("div", "", "live-bars");
        for (const value of values) {
          const bar = element("i");
          bar.style.height = (10 + 90 * (value - min) / span) + "%";
          bar.title = String(value);
          bars.append(bar);
        }
        box.append(bars);
        metrics.append(box);
      }
      if (rows.some(row => Number.isFinite(row.loss) || Number.isFinite(row.zero_advantage_fraction)))
        notes.textContent = readTrial(JSON.stringify(rows)).notes.join(" ");
      if (/\bloss\s*[:=]\s*[-+]?(nan|inf)|out of memory/i.test(run?.output || ""))
        notes.textContent += " Check the log for non-finite loss or exhausted memory.";
    } catch (e) { error.textContent = String(e); }
  }
  panel.refresh = refresh;
  return panel;
}

function researchContext() {
  $("research-chat").refresh();
  const root = $("research-context");
  const tab = browserTabs.find(t => t.id === currentTab);
  const view = activeView;
  const tool = view && !$("task-view").hidden ? desktopTools[activeTool] : null;
  const size = $("task-input-params");
  $("research-use-size").hidden = !(tool && activeTool === "bench" && size);
  let detail = "Select a workspace to get started.";
  let action;
  if (tool) {
    const missing = tool.fields.find(field => $("task-input-" + field.key)?.required && !$("task-input-" + field.key).value.trim());
    const state = currentTaskState();
    const compute = state?.compute?.provider;
    const selected = tool.fields.filter(field => {
      const input = $("task-input-" + field.key);
      return input && !input.disabled && !(compute && field.key === "hardware") &&
        (field.choices.length || (field.kind === "number" && input.value));
    })
      .map(field => field.label + " " + $("task-input-" + field.key)?.value);
    const label = tool.label === (tab?.title || view) ? null : tool.label;
    detail = [label, compute ? compute + " · CUDA" : state?.run?.status, ...selected].filter(Boolean).join(" · ") || tool.label;
    if (missing) action = button("Set " + missing.label, () => $("task-input-" + missing.key)?.focus());
    else if (!compute && state === runningTask?.state) action = button("View results", () => $("task-result").scrollIntoView());
  } else if (view === "Blueprints") {
    const count = graph?.nodes?.length || 0;
    const trained = graph && trainedCheckpoints.has(visibleSource().source);
    detail = [graph?.name, count + (count === 1 ? " block" : " blocks"),
      trained ? "Trained" : null,
      lastReport?.parameters != null ? lastReport.parameters.toLocaleString() + " params" : null].filter(Boolean).join(" · ");
    action = button("Test forward pass", () => $("preview").click());
  } else if (view === "Accounts" || view === "Endpoints") {
    detail = hostingAuthBusy ? "Signing in…" : hostingSession ? "Connected" : "Signed out";
    action = button("Refresh " + view, () => $("hosting-refresh").click());
  }
  const signature = JSON.stringify([currentTab, view, activeTool, detail, action?.textContent]);
  if (root.dataset.signature === signature) return;
  root.dataset.signature = signature;
  root.replaceChildren(element("div", detail, "context-detail"));
  if (action) {
    action.title = action.textContent;
    action.setAttribute("aria-label", action.title);
    action.replaceChildren(uiIcon("arrow"));
    root.append(action);
  }
}

function refreshResearch() {
  const root = $("research-view");
  if (root.hidden) return;
  researchContext();
  root.querySelector(":scope > section:not([hidden])")?.refresh?.();
}

function toggleResearch() {
  const root = $("research-view");
  const toggle = $("research-toggle");
  if (!root.firstChild) buildResearch();
  root.hidden = !root.hidden;
  toggle.setAttribute("aria-expanded", String(!root.hidden));
  if (typeof syncBlueprintPanels === "function") {
    syncBlueprintPanels();
    renderGraph(false);
  }
  if (root.hidden) toggle.focus();
  else refreshResearch();
}

$("research-toggle").onclick = toggleResearch;
$("research-view").addEventListener("keydown", event => {
  if (event.key === "Escape" && !event.defaultPrevented) toggleResearch();
});
setInterval(refreshResearch, 1200);

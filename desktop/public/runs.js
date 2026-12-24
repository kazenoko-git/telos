// Saved runs: every training, evaluation and benchmark job from any tab gets a record,
// kept in the workspace and shown in the Runs tab.
const RUN_KINDS = {
  pretrain: "Pretraining", posttrain: "Fine-tuning", project: "Blueprint project",
  blueprint: "Blueprint training", eval: "Evaluation", document_replay: "Offline replay",
  bench: "Benchmark", test: "Verification", dataprep: "Data preparation",
};
// Checkpoints these commands write can be opened in Generate and Evaluation.
const NATIVE_CHECKPOINT_KINDS = new Set(["pretrain", "posttrain"]);
const ACTIVE_STATUSES = new Set(["Starting", "Running", "Stopping"]);
let savedRuns = [];
let runsLoaded = false;
let selectedRunId;
let runRowShown;
const liveRuns = new Map();

function runId() {
  return "run-" + Date.now() + "-" + Math.random().toString(36).slice(2, 8);
}

function downsampleRows(rows, limit = 200) {
  if (rows.length <= limit) return rows;
  const stride = (rows.length - 1) / (limit - 1);
  return Array.from({ length: limit }, (_, i) => rows[Math.round(i * stride)]);
}

// Keep only the numeric series the run page plots, numbered by step.
function metricRows(rows) {
  // Logs such as autotune trials print throughput without a step; chart only stepped lines when there are any.
  const stepped = rows.some(row => Number.isFinite(row.step));
  const kept = rows.filter(row => (!stepped || Number.isFinite(row.step)) &&
      (Number.isFinite(row.loss) || Number.isFinite(row.tokens_per_second)))
    .map((row, i) => ({
      step: Number.isFinite(row.step) ? row.step : i + 1,
      ...(Number.isFinite(row.loss) && { loss: row.loss }),
      ...(Number.isFinite(row.tokens_per_second) && { tokens_per_second: row.tokens_per_second }),
    }));
  return downsampleRows(kept);
}

// The first line of a run names any output the app chose for a blank field.
function savedTo(output = "", what = "") {
  return output.match(new RegExp(`^Saving ${what ? what + " " : ""}to (.+)$`, "m"))?.[1]?.trim() || "";
}

function checkpointFrom(output = "") {
  const patterns = [/^Checkpoint: (.+)$/gm, /Saved (?:MLX |XLA )?post-trained (?:checkpoint|adapter): (.+)$/gm,
    /[Ss]aved (?:checkpoint )?weights to (\S+)/g,
    // Pretraining on PyTorch and MLX ends with the folder of the standalone model.
    /Saved standalone model artifact to (\S+?)\/?$/gm];
  let found, at = -1;
  for (const pattern of patterns) {
    for (const match of output.matchAll(pattern)) {
      if (match.index > at) {
        at = match.index;
        found = match[1].trim().replace(/\.{3}$/, "");
      }
    }
  }
  return found;
}

async function persistRun(record) {
  const index = savedRuns.findIndex(run => run.id === record.id);
  if (index >= 0) savedRuns[index] = record;
  else savedRuns.unshift(record);
  try { await invoke("save_run", { record }); }
  catch (error) { record.saveError = String(error); }
  if (activeView === "Runs") renderRuns();
}

function startRunRecord(kind, title, view, details) {
  const record = {
    id: runId(), kind, title, view, status: "Running", started: Date.now(),
    details, summary: [], metrics: [], outputs: {},
  };
  liveRuns.set(record.id, record);
  selectedRunId = record.id;
  void persistRun(record);
  return record;
}

function finishRunRecord(record, updates) {
  libraryScanned = 0;
  Object.assign(record, updates, { ended: Date.now() });
  liveRuns.delete(record.id);
  void persistRun(record);
}

// ---- Workflow jobs (tools.js) ----

function toolRunTitle(name, fields) {
  if (name === "project") {
    try { return JSON.parse(fields.source).name || "Blueprint project"; } catch { return "Blueprint project"; }
  }
  const tool = desktopTools[name];
  if (name === "eval" && fields.contenders) {
    // "ar vs sft-ar · 2 tests"
    const names = readContenders({ fields }).map(contenderName);
    const ids = (fields.suites || "").split(",").filter(Boolean);
    const texts = ids.filter(isText).length, tests = ids.length - texts;
    const what = [tests ? `${tests} test${tests === 1 ? "" : "s"}` : "", texts ? `${texts} text${texts === 1 ? "" : "s"}` : ""].filter(Boolean);
    return (names.join(" vs ") || "Comparison") + " · " + (what.join(", ") || "0 tests");
  }
  const size = fields.params ? " · " + fields.params : "";
  // A practice run tests the pipeline on random tokens; its name says so wherever it is listed.
  if (name === "pretrain" && fields.source === "synthetic") return "Practice run" + size;
  return (tool?.label || RUN_KINDS[name]) + size;
}

function toolRunDetails(name, fields) {
  const specs = desktopTools[name]?.fields || [];
  // A comparison names its tests, and a Blueprint one says how many examples each model got.
  const contenders = name === "eval" && fields.contenders ? readContenders({ fields }) : [];
  const blueprint = contenders.find(item => item.kind === "blueprint");
  const words = blueprint && FAMILY[familyOf(blueprint)];
  const said = spec => {
    const value = String(fields[spec.key]);
    if (spec.key === "contenders") return contenders.map(contenderName).join(", ");
    if (contenders.length && spec.key === "suites") return value.split(",").filter(Boolean).map(suiteTitle).join(", ");
    if (words && spec.key === "max-tasks") return String(((words.counts || EXAMPLE_COUNTS)[value] ?? value).toLocaleString());
    return value.slice(0, 240);
  };
  const label = spec => words && spec.key === "max-tasks" ? (words.made ? "Made by each" : `${words.unit[0].toUpperCase()}${words.unit.slice(1)} each`)
    : spec.key === "suites" && words ? "Shown" : spec.label;
  const rows = specs.filter(spec => spec.key !== "source" && String(fields[spec.key] ?? "").trim())
    .map(spec => [label(spec), said(spec)]);
  // Options changed under All options are settings too, named as the panel names them.
  let more = {};
  try { more = JSON.parse(fields.more || "{}"); } catch {}
  const known = toolOptions.get(name);
  for (const [key, value] of Object.entries(more)) {
    const label = Array.isArray(known) ? known.find(item => item.key === key)?.label : undefined;
    rows.push([label || key, value === "true" ? "On" : value === "false" ? "Off" : String(value)]);
  }
  return rows;
}

// Comparisons saved before model names were recorded kept the list of models as JSON.
function readableDetails(record) {
  return (record.details || []).map(([label, value]) => {
    // A comparison's tests by name, not by id: "Team email, Grade-school maths".
    if (record.kind === "eval" && label === "Tests") return [label, String(value).split(",").filter(Boolean).map(suiteTitle).join(", ")];
    if (!String(value).startsWith("[{")) return [label, value];
    try { return [label, JSON.parse(value).map(contenderName).join(", ")]; } catch { return [label, value]; }
  });
}

function startToolRun(task, submitted) {
  if (!RUN_KINDS[task.name]) return;
  // The form sends only edited fields; the job fills in the rest from the tool's defaults.
  const defaults = Object.fromEntries((desktopTools[task.name]?.fields || []).map(spec => [spec.key, spec.default]));
  const fields = { ...defaults, ...submitted };
  task.record = startRunRecord(task.name, toolRunTitle(task.name, fields), activeView, toolRunDetails(task.name, fields));
  task.record.fields = fields;
}

function toolRunOutcome(task, run) {
  const output = run.output || "";
  const metrics = metricRows(liveRows(output));
  const losses = metrics.map(row => row.loss).filter(Number.isFinite);
  const speeds = metrics.map(row => row.tokens_per_second).filter(Number.isFinite);
  const seconds = (task.state.finishedAt - task.state.startedAt) / 1000;
  const summary = [
    losses.length && ["Final loss", losses.at(-1).toFixed(4)],
    losses.length && ["Best loss", Math.min(...losses).toFixed(4)],
    metrics.length && ["Last step", metrics.at(-1).step.toLocaleString()],
    speeds.length && ["Throughput", Math.round(speeds.at(-1)).toLocaleString() + " tok/s"],
    Number.isFinite(seconds) && ["Run time", formatDuration(seconds)],
  ].filter(Boolean);
  const fields = task.record.fields || {};
  const outputs = { log: run.log, checkpoint: checkpointFrom(output) };
  const output_ = fields.output || savedTo(output);
  if (["eval", "document_replay"].includes(task.name) && output_) outputs.results = output_;
  if (task.name === "dataprep" && output_) outputs.tokens = output_;
  if (task.name === "posttrain" && !outputs.checkpoint && output_) outputs.checkpoint = output_;
  if (task.name === "pretrain" && !outputs.checkpoint) outputs.checkpoint = fields["checkpoint-dir"] || savedTo(output, "model");
  delete task.record.fields;
  // How long starting took and how long a step takes, kept apart, so the next estimate counts startup once.
  const { firstStepAt, startedAt, finishedAt } = task.state;
  const span = metrics.length ? metrics.at(-1).step - metrics[0].step : 0;
  const timing = firstStepAt && Number.isFinite(finishedAt) ? {
    startup: (firstStepAt - startedAt) / 1000,
    perStep: span > 0 ? (finishedAt - firstStepAt) / 1000 / span : null,
  } : undefined;
  // The most memory the trainer reported using, in GB.
  const peaks = [...output.matchAll(/Peak: ([\d.]+)GB/g)].map(match => Number(match[1]));
  const memory = peaks.length ? Math.max(...peaks) : undefined;
  return { status: run.status, metrics, summary, outputs, timing, memory, tail: output.slice(-4000) };
}

function finishToolRun(task, run) {
  if (task.record && !ACTIVE_STATUSES.has(run.status)) {
    finishRunRecord(task.record, toolRunOutcome(task, run));
    task.record = undefined;
  }
}

// ---- Blueprint training (blueprint-runner.js) ----

function startBlueprintRun(name) {
  return startRunRecord("blueprint", name, "Blueprints", [
    ["Dataset", $("blueprint-dataset").selectedOptions?.[0]?.textContent || $("blueprint-dataset").value || "Sample"],
    ["Updates", String($("blueprint-updates").valueAsNumber || "")],
    ["Optimizer", $("blueprint-optimizer").value],
    ["Learning rate", $("blueprint-lr").value || "0.001"],
    ["Batch size", $("blueprint-batch").value || "8"],
  ].filter(([, value]) => value));
}

function finishBlueprintRun(record, result) {
  const points = result.loss_history || [];
  const span = Math.max(1, points.length - 1);
  finishRunRecord(record, {
    status: "Complete",
    metrics: points.map((loss, i) => ({ step: Math.round(1 + i * (result.steps - 1) / span), loss })),
    summary: [
      ["Final loss", result.last_loss.toFixed(4)],
      ["Best loss", result.best_loss.toFixed(4) + " · step " + result.best_step],
      ["Updates", result.steps.toLocaleString()],
      ["Examples", result.samples.toLocaleString()],
      ["Run time", formatDuration(result.elapsed_seconds)],
      ["Throughput", result.updates_per_second.toFixed(1) + " steps/s"],
      ["Trainable weights", result.trainable.toLocaleString()],
    ],
    memory: result.memory,
    rate: result.updates_per_second,
    experts: result.routing_utilization,
    ownership: result.param_ownership &&
      Object.entries(result.param_ownership).map(([group, names]) => [group, names.length + " tensors"]),
    outputs: { checkpoint: result.checkpoint },
  });
}

// ---- Runs tab ----

function formatDuration(seconds) {
  if (!Number.isFinite(seconds)) return "";
  if (seconds < 60) return seconds.toFixed(seconds < 10 ? 2 : 0) + " s";
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return minutes + " min " + Math.round(seconds % 60) + " s";
  return Math.floor(minutes / 60) + " h " + (minutes % 60) + " min";
}

// "23 s", "1 min 53 s", "2 h 5 min" back to seconds.
function parseDuration(text) {
  if (!text) return NaN;
  const part = unit => Number(String(text).match(new RegExp("([\\d.]+) " + unit + "\\b"))?.[1] || 0);
  const seconds = part("h") * 3600 + part("min") * 60 + part("s");
  return seconds > 0 ? seconds : NaN;
}

// How long a run of this many steps should take, from finished runs that match. A run that kept its timing
// gives startup and a step's time apart; two older runs of different lengths give them by difference;
// one older run gives only its average step, startup included.
function trainingEstimate(kind, matches, steps) {
  const past = savedRuns.filter(run => run.kind === kind && runStatus(run) === "Complete" && matches(run));
  const said = (run, label) => (run.summary || []).find(([key]) => key === label)?.[1];
  const memory = past.find(run => run.memory)?.memory;
  const timed = past.find(run => run.timing?.perStep > 0);
  if (timed) return { seconds: timed.timing.startup + steps * timed.timing.perStep, ...timed.timing, memory };
  const points = past.map(run => [parseInt(String(said(run, "Last step") || "").replace(/,/g, ""), 10), parseDuration(said(run, "Run time"))])
    .filter(([done, seconds]) => done > 0 && seconds > 0);
  const other = points.find(([done]) => points[0] && done !== points[0][0]);
  if (points[0] && other) {
    const [[s1, t1], [s2, t2]] = [points[0], other];
    const perStep = (t2 - t1) / (s2 - s1), startup = t1 - s1 * perStep;
    if (perStep > 0 && startup >= 0) return { seconds: startup + steps * perStep, startup, perStep, memory };
  }
  if (points[0]) return { seconds: points[0][1] / points[0][0] * steps, rough: points[0], memory };
  return null;
}

// The estimate in words.
function estimateWords(estimate, steps) {
  if (!estimate || !steps) return "";
  if (estimate.rough) {
    const [done, seconds] = estimate.rough;
    return `About ${formatDuration(estimate.seconds)}, going by its last run (${done.toLocaleString()} steps in ${formatDuration(seconds)})`;
  }
  return `About ${formatDuration(estimate.seconds)}: ${formatDuration(estimate.startup)} to start, then ${formatDuration(estimate.perStep)} a step`;
}

function runStatus(record) {
  // A record still marked Running that this session is not running was cut off by a quit or crash.
  return record.status === "Running" && !liveRuns.has(record.id) ? "Interrupted" : record.status;
}

function runWhen(record) {
  const date = new Date(record.started);
  const today = new Date().toDateString() === date.toDateString();
  return today ? date.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })
    : date.toLocaleDateString([], { month: "short", day: "numeric" }) + ", " + date.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
}

// The running workflow job keeps its live metrics in memory until it finishes.
function liveMetrics(record) {
  if (runningTask?.record !== record) return record.metrics;
  return metricRows(liveRows(runningTask.state.run?.output || ""));
}

// Runs started this session are already in memory; merge in what is on disk.
async function loadRuns() {
  if (runsLoaded) return;
  const stored = await invoke("list_runs");
  const known = new Set(savedRuns.map(run => run.id));
  savedRuns = [...savedRuns, ...stored.filter(run => !known.has(run.id))]
    .sort((a, b) => b.started - a.started);
  runsLoaded = true;
}

async function showRunsView(id) {
  if (id) selectedRunId = id;
  try { await loadRuns(); }
  catch (error) {
    $("run-page").replaceChildren(element("p", "Could not read saved runs. " + error, "empty-result"));
    return;
  }
  renderRuns();
  // Comparisons name their tests once the list of tests is read.
  if (!suiteNamesKnown() && savedRuns.some(run => run.kind === "eval")) void loadSuiteNames().then(renderRuns);
}

void loadRuns().catch(() => {});

function openRun(id) {
  const existing = browserTabs.find(tab => tab.view === "Runs");
  selectedRunId = id;
  if (existing) selectBrowserTab(existing.id, true, true);
  else openBrowserTab("Runs");
}

function renderRuns() {
  if ($("runs-view").hidden) return;
  if (!savedRuns.some(run => run.id === selectedRunId)) selectedRunId = savedRuns[0]?.id;
  const list = $("runs-list");
  if (!savedRuns.length) {
    list.replaceChildren();
    $("run-page").replaceChildren(emptyRuns());
    return;
  }
  list.replaceChildren(...savedRuns.map(record => {
    const status = runStatus(record);
    const item = button("", () => { selectedRunId = record.id; compareRunIds.clear(); renderRuns(); }, "run-item");
    item.setAttribute("aria-current", String(record.id === selectedRunId));
    const final = record.summary?.find(([label]) => label === "Final loss")?.[1];
    item.append(element("strong", record.title),
      element("span", [RUN_KINDS[record.kind] || record.kind, runWhen(record)].join(" · "), "run-item-meta"),
      element("span", final ? status + " · loss " + final : status, "run-badge run-" + status.toLowerCase().replace(/\s+/g, "-")));
    const row = element("div", "", "run-row");
    row.append(item, comparePick(record));
    return row;
  }));
  for (const id of compareRunIds) if (!savedRuns.some(run => run.id === id)) compareRunIds.delete(id);
  if (compareRunIds.size >= 2) renderRunComparison([...compareRunIds].map(id => savedRuns.find(run => run.id === id)));
  else {
    renderRunPage(savedRuns.find(run => run.id === selectedRunId));
    if (compareRunIds.size === 1) comparisonHint();
  }
  // In a row of cards the chosen run may be off to the side; bring it in.
  const current = list.querySelector('[aria-current="true"]')?.parentElement;
  // Only when the choice changes, so picking runs to compare leaves the row where it is.
  if (current && runRowShown !== selectedRunId && list.scrollWidth > list.clientWidth + 1) list.scrollLeft = current.offsetLeft - list.offsetLeft - 8;
  runRowShown = selectedRunId;
}

function emptyRuns() {
  const box = element("div", "", "runs-empty");
  box.append(element("h2", "No runs yet"),
    element("p", "Training, evaluation and benchmark runs from any tab appear here with their charts, settings and outputs."),
    button("Open Training", () => openBrowserTab("Training"), "accent"));
  return box;
}

function renderRunPage(record) {
  const page = $("run-page");
  const status = runStatus(record);
  const header = element("header", "", "run-header");
  const title = element("div");
  title.append(element("h2", record.title),
    // Results carry the measured run time; the wall clock also counts Python startup.
    element("p", [RUN_KINDS[record.kind] || record.kind, "From " + record.view, runWhen(record),
      record.ended && !record.summary?.some(([label]) => label === "Run time")
        ? formatDuration((record.ended - record.started) / 1000) : null].filter(Boolean).join(" · ")));
  const badge = element("span", status, "run-badge run-" + status.toLowerCase().replace(/\s+/g, "-"));
  header.append(title, badge);
  const parts = [header];
  const live = runningTask?.record === record ? runningTask.state.run?.status : null;
  if (live === "Running") parts.push(button("Stop run", () => stopRunningTask(), "run-stop"));
  if (live === "Stopping" && !runningTask.endingNow) parts.push(button("End it now", () => stopRunningTask(), "run-stop"));
  const metrics = liveMetrics(record);
  if (metrics.some(row => Number.isFinite(row.loss))) parts.push(metricChart(metrics, "loss", "Loss"));
  if (metrics.some(row => Number.isFinite(row.tokens_per_second))) parts.push(metricChart(metrics, "tokens_per_second", "Tokens per second"));
  if (record.summary?.length) parts.push(runSection("Results", runTable(record.summary)));
  if (record.memory) {
    const m = record.memory;
    parts.push(runSection("Training memory", runTable([
      ["Weights", formatBytes(m.weights)], ["Gradients", formatBytes(m.gradients)],
      ["Optimizer state", formatBytes(m.optimizer)], ["Activations", formatBytes(m.activations)],
      ["Peak tensor memory", formatBytes(m.total)],
    ])));
  }
  if (record.experts?.length) parts.push(runSection("Expert utilization",
    renderBarGroup("Share of routed tokens", record.experts.map((_, i) => `Expert ${i}`), record.experts)));
  if (record.ownership?.length) parts.push(runSection("Optimizer ownership", runTable(record.ownership)));
  if (record.details?.length) parts.push(runSection("Settings", runTable(readableDetails(record))));
  const outputs = runOutputs(record);
  if (outputs) parts.push(outputs);
  if (record.tail && status !== "Complete") {
    const log = element("details", "", "run-log");
    log.append(element("summary", "Last output"), element("pre", record.tail));
    parts.push(log);
  }
  if (record.saveError) parts.push(element("p", "This run could not be saved: " + record.saveError, "run-warning"));
  page.replaceChildren(...parts);
}

function runSection(heading, body) {
  const section = element("section", "", "run-section");
  section.append(element("h3", heading), body);
  return section;
}

function runTable(rows) {
  const list = element("dl", "", "run-metrics");
  for (const [label, value] of rows) list.append(element("dt", label), element("dd", value));
  return list;
}

function runOutputs(record) {
  const rows = [["Model", record.outputs?.checkpoint], ["Results", record.outputs?.results],
    ["Tokens", record.outputs?.tokens], ["Log", record.outputs?.log]].filter(([, path]) => path);
  if (!rows.length) return null;
  const list = element("div", "", "run-outputs");
  for (const [label, path] of rows) {
    const row = element("div", "", "run-output");
    const copy = button("Copy path", async () => {
      try { await navigator.clipboard.writeText(path); copy.textContent = "Copied"; }
      catch { copy.textContent = "Copy failed"; }
    });
    row.append(element("span", label), element("code", path), copy);
    list.append(row);
  }
  const checkpoint = record.outputs?.checkpoint;
  if (checkpoint && NATIVE_CHECKPOINT_KINDS.has(record.kind) && runStatus(record) === "Complete") {
    const actions = element("div", "", "run-actions");
    actions.append(
      button("Try it in the Playground", () => openPlayground(checkpoint), "accent"),
      button("Evaluate", () => openCheckpointIn("Evaluation", "eval", "model", checkpoint)));
    list.append(actions);
  }
  return runSection("Outputs", list);
}

function openCheckpointIn(view, tool, key, path) {
  openBrowserTab(view);
  const tab = browserTabs.find(item => item.id === currentTab);
  taskState(tab, tool).fields[key] = path;
  showTool(tool);
}

// A line chart with labelled axes, drawn in SVG so it follows the theme.
function metricChart(rows, key, label) {
  const points = rows.filter(row => Number.isFinite(row[key]));
  const ns = "http://www.w3.org/2000/svg";
  const width = 560, height = 180, left = 52, right = 12, top = 12, bottom = 28;
  const steps = points.map(row => row.step), values = points.map(row => row[key]);
  const x0 = Math.min(...steps), x1 = Math.max(...steps);
  let y0 = Math.min(...values), y1 = Math.max(...values);
  if (y0 === y1) { y0 -= 1; y1 += 1; }
  const x = step => left + (width - left - right) * (x1 === x0 ? .5 : (step - x0) / (x1 - x0));
  const y = value => top + (height - top - bottom) * (1 - (value - y0) / (y1 - y0));
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("class", "run-chart");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", `${label} from ${values[0]} at step ${steps[0]} to ${values.at(-1)} at step ${steps.at(-1)}`);
  const add = (tag, attrs, text) => {
    const node = document.createElementNS(ns, tag);
    for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, value);
    if (text !== undefined) node.textContent = text;
    svg.append(node);
    return node;
  };
  // One number of decimals for every tick, chosen from the plotted range.
  const decimals = Math.min(4, Math.max(0, 2 - Math.floor(Math.log10(y1 - y0))));
  const format = value => value.toLocaleString(undefined, { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
  for (const value of [y0, (y0 + y1) / 2, y1]) {
    add("line", { x1: left, x2: width - right, y1: y(value), y2: y(value), class: "grid" });
    add("text", { x: left - 6, y: y(value) + 4, "text-anchor": "end" }, format(value));
  }
  add("text", { x: left, y: height - 8, "text-anchor": "start" }, "step " + x0.toLocaleString());
  add("text", { x: width - right, y: height - 8, "text-anchor": "end" }, "step " + x1.toLocaleString());
  add("polyline", { points: points.map(row => `${x(row.step)},${y(row[key])}`).join(" "), class: "line" });
  const figure = element("figure", "", "run-figure");
  const caption = element("figcaption");
  caption.append(element("strong", label), element("span", format(values.at(-1)) + " at step " + steps.at(-1).toLocaleString()));
  figure.append(caption, svg);
  return figure;
}

// Keep a running job's page current without rebuilding the list on every tick.
setInterval(() => {
  if (activeView !== "Runs" || $("runs-view").hidden) return;
  const record = savedRuns.find(run => run.id === selectedRunId);
  if (compareRunIds.size >= 2) return;
  if (record && (liveRuns.has(record.id) || runningTask?.record === record)) renderRunPage(record);
}, 1000);

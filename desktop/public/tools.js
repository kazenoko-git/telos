const toolResults = new Map();
const forms = new Map();
const workspaces = ["Generate", "Serve", "Datasets", "Training", "Evaluation", "Benchmarks", "AFM", "Verification", "Blueprints"];
let desktopTools;
let activeView = "Generate";
let activeTool = "generate";
let runningTool;
let busy = false;

function metric(label, value) {
  const card = element("div", undefined, "metric");
  card.append(element("span", label), element("strong", value));
  return card;
}

function heading(text) {
  return element("h3", text);
}

function chart(rows) {
  const wrapper = element("div", undefined, "metric-chart");
  const values = rows.map(row => row.loss);
  const low = Math.min(...values), range = Math.max(...values) - low || 1;
  const canvas = element("canvas");
  canvas.width = 640;
  canvas.height = 110;
  canvas.setAttribute("aria-label", `Loss over ${rows.length} reported updates`);
  const plot = canvas.getContext("2d");
  plot.strokeStyle = "#2855ce";
  plot.lineWidth = 2;
  plot.beginPath();
  values.forEach((y, i) => {
    const x = 8 + i / Math.max(1, values.length - 1) * 624;
    const height = 100 - (y - low) / range * 90;
    if (i === 0) plot.moveTo(x, height); else plot.lineTo(x, height);
  });
  plot.stroke();
  wrapper.append(heading("Loss"), canvas, element("small", `Across ${rows.length} logged updates`));
  return wrapper;
}

function visualization(run) {
  const output = run.output.trim();
  const lines = output.split(/\r?\n|\r/).filter(Boolean);
  const view = desktopTools[run.name].view;
  if (run.name === "generate" || run.name === "afm_generate") {
    return output ? [element("div", output, "generated-answer")] : [];
  }
  if (view === "Training") {
    const rows = lines.flatMap(line => {
      const match = line.match(/step\s+(\d+)\s*\/\s*(\d+).*?loss\s*[:=]\s*(-?[\d.]+)/i);
      const speed = line.match(/([\d,]+) tok\/s/)?.[1];
      return match ? [{ step: Number(match[1]), total: Number(match[2]), loss: Number(match[3]), speed }] : [];
    });
    if (rows.length) {
      const latest = rows.at(-1);
      const progress = element("progress");
      progress.max = latest.total;
      progress.value = latest.step;
      progress.setAttribute("aria-label", "Training progress");
      const cards = element("div", undefined, "metrics");
      cards.append(metric("Steps", `${latest.step} / ${latest.total}`), metric("Loss", latest.loss.toFixed(4)));
      if (latest.speed) cards.append(metric("Training throughput", latest.speed + " tok/s"));
      const checkpoint = lines.findLast(line => /saved .*checkpoint|saved .*artifact/i.test(line));
      return [cards, progress, ...(rows.length > 1 ? [chart(rows)] : []), ...(checkpoint ? [element("p", checkpoint)] : [])];
    }
  }
  if (view === "Verification") {
    const checks = lines.flatMap(line => {
      const match = line.match(/^\s*\[\s*(PASS|FAIL|SKIP)\s*]\s*(.*)$/);
      return match ? [match.slice(1)] : [];
    });
    if (checks.length) {
      const list = element("ul", undefined, "result-list");
      for (const [state, name] of checks) {
        const row = element("li");
        row.append(element("span", name), element("strong", state, `badge ${state.toLowerCase()}`));
        list.append(row);
      }
      return [list];
    }
  }
  if (view === "Evaluation") {
    const scores = lines.map(line => line.match(/^(.+?)\s*\|\s*(.+?)\s*\|\s*(\d+)\/(\d+)\s*\|\s*coverage\s*(\d+)\/(\d+)/i)).filter(Boolean);
    if (scores.length) {
      const list = element("ul", undefined, "result-list");
      for (const [, model, track, passed, count, observed, total] of scores) {
        const row = element("li");
        const labels = element("div");
        labels.append(element("strong", model), element("small", `${track} · ${observed}/${total} coverage`));
        row.append(labels, element("strong", `${passed}/${count}`, "badge"));
        list.append(row);
      }
      return [list];
    }
    const table = element("table", undefined, "score-table");
    const rendered = table.createTBody();
    for (const line of lines) {
      if (!line.includes("|") || !/^(\s*model|.*?\|\s*(?:MLX|HF|Native|API|Torch|CPU|CUDA)\s*\|)/i.test(line)) continue;
      const row = rendered.insertRow();
      for (const value of line.split("|")) row.insertCell().textContent = value.trim();
    }
    if (rendered.rows.length) return [table];
  }
  if (view === "Datasets") {
    const result = output.match(/Total tokens:\s*([\d,]+)\s*\|\s*File size:\s*([\d.]+ MB)\s*\|\s*Path:\s*(.+)/);
    if (result) {
      const cards = element("div", undefined, "metrics");
      cards.append(metric("Tokens", result[1]), metric("File size", result[2]));
      return [cards, element("p", result[3], "path")];
    }
  }
  if (view === "Serve") {
    const listening = output.match(/Uvicorn running on (https?:\/\/[^\s]+)/);
    if (listening && run.status === "Running") {
      const base = listening[1] + "/v1";
      const card = element("div", undefined, "endpoint-result");
      card.append(heading("Listening"), element("code", base), button("Copy API base URL", async () => {
        await navigator.clipboard.writeText(base);
        $("task-state").textContent = "URL copied";
      }));
      return [card];
    }
  }
  if (view === "AFM" && run.name === "afm_status") {
    const facts = lines.map(line => line.match(/^\s+(.+?)\s{2,}(.+)$/)).filter(Boolean);
    if (facts.length) {
      const cards = element("div", undefined, "metrics");
      for (const [, title, value] of facts) cards.append(metric(title, value));
      return [cards];
    }
  }
  if (view === "Benchmarks") {
    const results = lines.map(line => line.match(/^\s*(?:\|\s*)?([^:|]*(?:latency|throughput|tokens\/s|steps\/s|memory|p95|p50)[^:|]*)\s*:\s*(.+?)\s*$/i)).filter(Boolean);
    if (results.length) {
      const cards = element("div", undefined, "metrics");
      for (const [, title, value] of results.slice(-12)) {
        if (/latency/i.test(title) && value.includes("|")) {
          for (const stat of value.split("|")) {
            const [label, number] = stat.trim().split(/:\s*/, 2);
            if (number) cards.append(metric(`${label} step latency`, number));
          }
        } else cards.append(metric(title.trim(), value.replaceAll("|", "·")));
      }
      return [cards];
    }
  }
  return [];
}

function taskResult() {
  const run = toolResults.get(activeTool);
  const result = $("task-result");
  const running = activeTool === runningTool;
  $("task-run").disabled = Boolean(runningTool) || busy;
  $("task-stop").hidden = !running;
  $("task-stop").disabled = run?.status === "Stopping";
  $("task-state").textContent = run?.status || "Ready";
  $("task-state").dataset.state = run?.status || "Ready";
  $("task-log-section").hidden = !run?.output;
  $("task-log").textContent = run?.output ?? "";
  $("task-log-path").textContent = run?.log ?? "";
  if (!run) {
    result.replaceChildren(element("p", "Run this tool to see its results here.", "empty-result"));
    return;
  }
  const blocks = visualization(run);
  const message = run.status === "Failed" ? "This run failed. Open Details for the error." :
    run.status === "Complete" ? "Finished. Open Details for the full output." :
    run.status === "Stopped" ? "This run was stopped." : "Waiting for the first result…";
  result.replaceChildren(...(blocks.length ? blocks : [element("p", message, "empty-result")]));
}

function taskField(tool, spec, values) {
  const row = element("div", undefined, `task-field ${spec.kind === "textarea" ? "full" : ""}`);
  const label = element("label", spec.label);
  const input = element(spec.choices.length ? "select" : spec.kind === "textarea" ? "textarea" : "input");
  input.id = "task-input-" + spec.key;
  label.htmlFor = input.id;
  input.name = spec.key;
  if (spec.choices.length) {
    for (const option of spec.choices) input.append(element("option", option));
  } else if (input.tagName === "INPUT") input.type = spec.kind === "number" ? "number" : "text";
  if (spec.kind === "number") { input.min = "1"; input.step = "1"; }
  input.required = spec.required;
  input.value = values[spec.key] ?? spec.default;
  input.addEventListener("input", () => { forms.get(tool)[spec.key] = input.value; });
  row.append(label, input);
  if (spec.kind === "path") {
    const browse = element("div", undefined, "browse");
    for (const [label, folder] of [["File…", false], ["Folder…", true]]) {
      browse.append(button(label, async () => {
        try {
          const path = await invoke("pick_tool_path", { folder });
          if (path) { input.value = path; forms.get(tool)[spec.key] = path; }
        } catch (error) { $("task-state").textContent = String(error); }
      }));
    }
    row.append(browse);
  }
  return row;
}

function showTool(name) {
  activeTool = name;
  const tool = desktopTools[name];
  if (!forms.has(name)) forms.set(name, {});
  $("task-description").textContent = tool.description;
  $("task-fields").replaceChildren(...tool.fields.map(spec => taskField(name, spec, forms.get(name))));
  $("task-form-title").textContent = tool.label;
  $("task-run").textContent = name === "generate" || name === "afm_generate" ? "Generate response" :
    name === "serve" ? "Start server" : name === "test" ? "Run checks" : tool.label;
  const options = Object.entries(desktopTools).filter(([, spec]) => spec.view === activeView);
  $("task-variants").replaceChildren(...(options.length > 1 ? options.map(([key, spec]) => {
    const item = button(spec.label, () => showTool(key), key === name ? "tab active" : "tab");
    item.setAttribute("aria-pressed", String(key === name));
    return item;
  }) : []));
  taskResult();
}

function showWorkspace(view) {
  activeView = view;
  const blueprint = view === "Blueprints";
  $("blueprints-view").hidden = !blueprint;
  $("task-view").hidden = blueprint;
  for (const item of $("workspace-tabs").children) {
    const current = item.textContent === view;
    item.classList.toggle("active", current);
    item.setAttribute("aria-current", current ? "page" : "false");
  }
  if (blueprint) { renderGraph(true); return; }
  $("task-heading").textContent = view;
  const candidates = Object.entries(desktopTools).filter(([, tool]) => tool.view === view);
  showTool(candidates.find(([key]) => key === activeTool)?.[0] ?? candidates[0][0]);
}

async function pollTool() {
  try {
    const run = await invoke("tool_status");
    if (!run) return;
    toolResults.set(run.name, run);
    runningTool = ["Running", "Stopping"].includes(run.status) ? run.name : undefined;
    if (activeView !== "Blueprints") taskResult();
    if (runningTool) setTimeout(pollTool, 400);
  } catch (error) {
    runningTool = undefined;
    $("task-state").textContent = String(error);
    $("task-run").disabled = false;
  }
}

function installDesktopTools(tools) {
  desktopTools = tools;
  $("workspace-tabs").replaceChildren(...workspaces.map(view => button(view, () => showWorkspace(view), "tab")));
  $("task-form").addEventListener("submit", async event => {
    event.preventDefault();
    if (busy || runningTool) return;
    const name = activeTool;
    busy = true;
    taskResult();
    try {
      await invoke("start_tool", { name, fields: forms.get(name) });
      runningTool = name;
      toolResults.set(name, { name, status: "Running", output: "" });
      void pollTool();
    } catch (error) {
      toolResults.set(name, { name, status: "Failed", output: String(error) });
    } finally {
      busy = false;
      if (activeView !== "Blueprints") taskResult();
    }
  });
  $("task-stop").onclick = async () => {
    try { await invoke("stop_tool"); }
    catch (error) { $("task-state").textContent = String(error); }
  };
  showWorkspace("Generate");
}

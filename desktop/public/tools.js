let desktopTools;
let activeView = "Generate";
let activeTool = "generate";
let runningTask;
let shownTaskState;

function taskState(tab, name) {
  tab.tasks ??= new Map();
  if (!tab.tasks.has(name)) tab.tasks.set(name, { fields: {} });
  return tab.tasks.get(name);
}

function currentTaskState() {
  const tab = browserTabs.find(item => item.id === currentTab);
  return !$("task-view").hidden && tab ? taskState(tab, activeTool) : undefined;
}

function taskNotice(state, message) {
  state.notice = message;
  if (state === currentTaskState()) taskResult(state);
}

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

function visualization(run, state) {
  const output = run.output.trim();
  const lines = output.split(/\r?\n|\r/).filter(Boolean);
  const view = desktopTools[run.name].view;
  if (run.name === "generate") {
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
        try {
          await navigator.clipboard.writeText(base);
          taskNotice(state, "URL copied.");
        } catch (error) { taskNotice(state, String(error)); }
      }));
      return [card];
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

function refreshTaskControls(state) {
  const current = Boolean(state && state === runningTask?.state);
  $("task-run").disabled = Boolean(runningTask);
  $("task-run").title = runningTask && !current
    ? `A task is running in ${runningTask.tab.title || runningTask.tab.view}.` : "";
  $("task-stop").hidden = !current || state.run.status === "Starting";
  $("task-stop").disabled = current && state.run.status === "Stopping";
}

function showElapsed(state) {
  const elapsed = $("elapsed");
  elapsed.hidden = state.startedAt === undefined;
  if (elapsed.hidden) return;
  const seconds = Math.floor(((state.finishedAt ?? performance.now()) - state.startedAt) / 1000);
  elapsed.textContent = Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2, "0");
}

function taskResult(state) {
  showElapsed(state);
  const run = state.run;
  const result = $("task-result");
  result.closest(".task-result").hidden = !run && !state.notice && !state.pollError;
  refreshTaskControls(state);
  $("task-state").textContent = run?.status || "Ready";
  $("task-state").dataset.state = run?.status || "Ready";
  const details = $("task-log-section");
  if (shownTaskState !== state) {
    if (shownTaskState) shownTaskState.details = details.open;
    shownTaskState = state;
    details.open = Boolean(state.details);
  }
  details.hidden = !run?.output && !run?.log;
  $("copy-log").hidden = !run?.output;
  $("copy-log").textContent = run?.truncated ? "Copy recent output" : "Copy output";
  $("task-log").textContent = run?.output ?? "";
  $("task-log-path").textContent = run?.log ?? "";
  const blocks = run ? visualization(run, state) : [];
  const message = !run ? "Run this tool to see its results here." :
    run.status === "Failed" ? "This run failed. Open Details for the error." :
    run.status === "Complete" ? "Finished. Open Details for the full output." :
    run.status === "Budget exhausted" ? "The session budget stopped this job. Check the last saved checkpoint." :
    run.status === "Stopped" ? "This run was stopped." :
    run.status === "Starting" ? "Starting the task…" : "Waiting for the first result…";
  if (!blocks.length) blocks.push(element("p", message, "empty-result"));
  const notices = [state.notice, state.pollError].filter(Boolean).map(message => {
    const status = element("p", message, "task-notice");
    status.setAttribute("role", "status");
    return status;
  });
  result.replaceChildren(...notices, ...blocks);
}

const optionLabels = {
  auto:"Automatic", telos_native:"Télos native", openai_api:"OpenAI API", huggingface:"Hugging Face",
  mlx_lm:"MLX LM", sft:"Supervised (SFT)", dpo:"Preference (DPO)", grpo:"Reward (GRPO)",
  distill:"Distillation", full:"All weights", lora:"LoRA", qlora:"QLoRA",
  document512:"Document 512", humaneval:"HumanEval", ar:"Autoregressive", corosred:"COROSred",
};

function taskField(spec, state) {
  const row = element("div", undefined, `task-field ${spec.kind === "textarea" ? "full" : ""}`);
  const label = element("label", spec.key === "mlx-log-every" ? "Log interval" : spec.label);
  if (spec.key === "mlx-log-every") label.title = spec.label;
  const input = element(spec.choices.length ? "select" : spec.kind === "textarea" ? "textarea" : "input");
  input.id = "task-input-" + spec.key;
  label.htmlFor = input.id;
  input.name = spec.key;
  if (spec.choices.length) {
    for (const value of spec.choices) {
      input.append(new Option(optionLabels[value] ?? value.toUpperCase(), value));
    }
  } else if (input.tagName === "INPUT") input.type = spec.kind === "number" ? "number" : "text";
  if (spec.kind === "number") { input.min = "1"; input.step = "1"; }
  input.required = spec.required;
  input.value = state.fields[spec.key] ?? spec.default;
  input.addEventListener("input", () => { state.fields[spec.key] = input.value; });
  if (spec.kind === "number") {
    input.placeholder = spec.key === "mlx-log-every" ? "Every 50 steps" : "From config";
  }
  const hints = {
    prompt:"Write a prompt…", dataset:"Organization / dataset", model:"Model ID or local path",
    "model-name":"Optional model alias", tunnel:"Optional tunnel name",
  };
  if (hints[spec.key]) input.placeholder = hints[spec.key];
  if (["output", "model"].includes(spec.key) && ["eval","dataprep"].includes(activeTool)
      || spec.key === "hardware" && activeTool === "posttrain") row.classList.add("full");
  row.append(label, input);
  if (spec.choices.includes("auto") && spec.choices.includes("mlx") && spec.choices.length <= 5) {
    const group = element("div", "", "device-options");
    group.setAttribute("role", "group");
    group.setAttribute("aria-label", spec.label);
    const names = {auto:"Auto", cpu:"CPU", mlx:"MLX", cuda:"CUDA", xla:"XLA"};
    for (const value of spec.choices) {
      const item = button(names[value] ?? value, () => {
        input.value = value;
        input.dispatchEvent(new Event("input", {bubbles:true}));
        input.dispatchEvent(new Event("change", {bubbles:true}));
      });
      item.type = "button";
      item.dataset.value = value;
      group.append(item);
    }
    const sync = () => {
      for (const item of group.children) item.setAttribute("aria-pressed", item.dataset.value === input.value);
    };
    input.addEventListener("input", sync);
    input.hidden = true;
    label.htmlFor = group.firstChild.id = input.id + "-first";
    row.append(group);
    sync();
  }
  if (spec.kind === "path") {
    row.classList.add("full","path-field");
    input.placeholder = spec.key === "config" ? "Choose a YAML file or paste its path" : "Choose or paste a path";
    const browse = element("div", undefined, "browse");
    for (const [label, folder] of [["File…", false], ["Folder…", true]]) {
      if (folder && spec.key === "config") continue;
      const picker = button("", async () => {
        try {
          const path = await invoke("pick_tool_path", { folder });
          if (!path) return;
          state.fields[spec.key] = path;
          if (state === currentTaskState()) $(input.id).value = path;
        } catch (error) { taskNotice(state, String(error)); }
      });
      picker.title = "Choose " + (folder ? "folder" : "file");
      picker.setAttribute("aria-label",picker.title + " for " + spec.label);
      picker.append(uiIcon(folder ? "folder" : "file"));
      if (spec.key === "config") picker.append("Browse");
      browse.append(picker);
    }
    row.append(browse);
  }
  return row;
}

function refreshTaskBudget() {
  const budget = $("task-budget");
  budget.hidden = true;
  invoke("research_budget", {action: "status"}).then(data => {
    if (!data) return;
    budget.textContent = "Session limit · " + budgetSummary(data) + ". Jobs stop immediately at the cutoff.";
    budget.hidden = false;
  }).catch(() => {
    budget.textContent = "Unable to read the session limit. Check Research assistant → Budget.";
    budget.hidden = false;
  });
}

function showTool(name) {
  refreshTaskBudget();
  activeTool = name;
  const tool = desktopTools[name];
  const tab = browserTabs.find(item => item.id === currentTab);
  if (tab.tool !== name) {
    tab.tool = name;
    persistTabs();
  }
  const state = taskState(tab, name);
  $("task-view").dataset.tool = name;
  $("task-description").textContent = ({
    pretrain:"Train from scratch with a YAML configuration.",
    dataprep:"Choose a local corpus or a Hugging Face dataset.",
    serve:"Serve a local model through an OpenAI-compatible API.",
    test:"Run the unified suite and review the results here.",
    bench:"Measure training throughput and latency.",
  })[name] ?? tool.description;
  $("task-fields").replaceChildren(...tool.fields.map(spec => taskField(spec, state)));
  if (name === "test") {
    const list = element("dl", "", "verification-plan");
    for (const [title, detail] of [
      ["Architecture", "Model contracts and parameter counts"],
      ["Attention", "Causality and directionality"],
      ["Loss", "PyTorch and MLX formulations"],
      ["Training", "Live updates across paradigms"],
      ["Sampling", "Iterative diffusion samplers"],
    ]) list.append(element("dt", title), element("dd", detail));
    $("task-fields").append(list);
  }
  $("task-form-title").textContent = tool.label;
  $("task-run").textContent = name === "generate" ? "Generate response" :
    name === "serve" ? "Start server" : name === "test" ? "Run checks" : tool.label;
  if (activeView === "Training") $("task-run").textContent = "Start training";
  $("task-run").prepend(uiIcon("play"));
  const options = Object.entries(desktopTools).filter(([, spec]) => spec.view === activeView);
  $("task-variants").replaceChildren(...(options.length > 1 ? options.map(([key, spec]) => {
    const item = button(({eval:"Model", document_replay:"Replay"})[key] ?? spec.label, () => showTool(key), key === name ? "tab active" : "tab");
    item.setAttribute("aria-pressed", String(key === name));
    return item;
  }) : []));
  taskResult(state);
}

function hideWorkspace() {
  activeView = undefined;
  for (const id of ["blueprints-view", "task-view", "hosting-view"]) $(id).hidden = true;
}

function showWorkspace(view) {
  activeView = view;
  const blueprint = view === "Blueprints";
  $("blueprints-view").hidden = !blueprint;
  if (activeView !== "Accounts") $("hosting-body").replaceChildren();
  const hosting = view === "Accounts" || view === "Endpoints";
  $("hosting-view").hidden = !hosting;
  $("task-view").hidden = blueprint || hosting;
  if (hosting) { void showHostingView(view); return; }
  if (blueprint) return;
  $("task-heading").textContent = view;
  const candidates = Object.entries(desktopTools).filter(([, tool]) => tool.view === view);
  const selectedTool = browserTabs.find(tab => tab.id === currentTab)?.tool;
  showTool(candidates.find(([key]) => key === selectedTool)?.[0] ?? candidates[0][0]);
}

function updateRunningTask(task, run) {
  const state = task.state;
  const previous = state.run;
  const changed = previous?.status !== run.status || previous?.output !== run.output ||
    previous?.log !== run.log || Boolean(state.pollError);
  state.pollError = undefined;
  state.run = run;
  task.tab.runStatus = run.status;
  if (!["Starting", "Running", "Stopping"].includes(run.status)) {
    state.finishedAt = performance.now();
    runningTask = undefined;
    refreshTaskBudget();
    state.notice = undefined;
  }
  refreshTabActivity(task.tab);
  if (state === currentTaskState() && changed) taskResult(state);
  else if (!$("task-view").hidden) refreshTaskControls(currentTaskState());
}

async function pollTool(task) {
  try {
    const run = await invoke("tool_status", { knownLength: task.state.run.length ?? null });
    if (runningTask !== task) return;
    if (!run || run.name !== task.name) {
      updateRunningTask(task, { name: task.name, status: "Failed", output: "The desktop task is no longer available." });
      return;
    }
    if (run.unchanged) {
      if (task.state.pollError) updateRunningTask(task, task.state.run);
    } else {
      if (task.stopRequested && run.status === "Running") run.status = "Stopping";
      updateRunningTask(task, run);
    }
    if (task.state === currentTaskState()) showElapsed(task.state);
  } catch (error) {
    if (runningTask !== task) return;
    const message = `Could not read task progress. Retrying… ${error}`;
    if (task.state.pollError !== message) {
      task.state.pollError = message;
      if (task.state === currentTaskState()) taskResult(task.state);
    }
  }
  if (runningTask === task) setTimeout(() => void pollTool(task), task.state.pollError ? 1000 : 400);
}

function installDesktopTools(tools) {
  desktopTools = tools;
  $("task-form").addEventListener("submit", async event => {
    event.preventDefault();
    if (runningTask) return;
    const name = activeTool;
    const tab = browserTabs.find(item => item.id === currentTab);
    const state = currentTaskState();
    const task = { tab, name, state };
    state.startedAt = performance.now();
    state.finishedAt = undefined;
    runningTask = task;
    state.notice = undefined;
    $("task-log-section").open = false;
    updateRunningTask(task, { name, status: "Starting", output: "" });
    try {
      await invoke("start_tool", { name, fields: { ...state.fields } });
      updateRunningTask(task, { name, status: "Running", output: "" });
      void pollTool(task);
    } catch (error) {
      updateRunningTask(task, { name, status: "Failed", output: String(error) });
    }
  });
  $("copy-log").onclick = async () => {
    const state = currentTaskState();
    if (!state?.run?.output) return;
    try {
      await navigator.clipboard.writeText(state.run.output);
      taskNotice(state, "Output copied.");
    } catch {
      taskNotice(state, "Select the output in Details and copy it manually.");
    }
  };
  $("task-stop").onclick = async () => {
    const task = runningTask;
    if (!task || task.state !== currentTaskState() || task.state.run.status !== "Running") return;
    task.stopRequested = true;
    updateRunningTask(task, { ...task.state.run, status: "Stopping" });
    try { await invoke("stop_tool"); }
    catch (error) {
      if (runningTask !== task) return;
      task.stopRequested = false;
      task.state.notice = String(error);
      updateRunningTask(task, { ...task.state.run, status: "Running" });
    }
  };
  installBrowserTabs();
}

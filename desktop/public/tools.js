let desktopTools;
let activeView = "Playground";
let activeTool = "generate";
let runningTask;
let lastToolStartedAt = -Infinity;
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

// Training loss over the logged steps, with its range on the left, its steps underneath, and the value
// under the pointer. It is loss on the training text, so the note under it says where a real test is.
function chart(rows) {
  const wrapper = element("div", undefined, "metric-chart");
  const values = rows.map(row => row.loss);
  const low = Math.min(...values), high = Math.max(...values), range = high - low || 1;
  const [W, H, left, right, top, bottom] = [640, 150, 52, 12, 10, 24];
  const x = i => left + i / Math.max(1, rows.length - 1) * (W - left - right);
  const y = v => top + (high - v) / range * (H - top - bottom);
  const svg = (tag, attrs = {}) => {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    return node;
  };
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", class: "loss-chart",
    "aria-label": `Training loss from ${values[0]} at step ${rows[0].step} to ${values.at(-1)} at step ${rows.at(-1).step}` });
  const fmt = v => Math.abs(v) < 0.001 && v !== 0 ? v.toExponential(2) : v.toFixed(Math.abs(v) >= 100 ? 0 : 3);
  for (const v of [high, (high + low) / 2, low]) {
    plot.append(svg("line", { x1: left, x2: W - right, y1: y(v), y2: y(v), class: "loss-grid" }));
    const label = svg("text", { x: left - 6, y: y(v) + 4, "text-anchor": "end", class: "loss-axis" });
    label.textContent = fmt(v);
    plot.append(label);
  }
  for (const [i, anchor] of [[0, "start"], [rows.length - 1, "end"]]) {
    const label = svg("text", { x: x(i), y: H - 6, "text-anchor": anchor, class: "loss-axis" });
    label.textContent = "step " + rows[i].step.toLocaleString();
    plot.append(label);
  }
  plot.append(svg("polyline", { points: values.map((v, i) => `${x(i)},${y(v)}`).join(" "), class: "loss-line" }));
  const dot = svg("circle", { r: 4, class: "loss-dot", visibility: "hidden" });
  plot.append(dot);
  const readout = element("small", "", "loss-readout");
  const said = `Across ${rows.length} logged steps. Hover to read a step.`;
  readout.textContent = said;
  plot.addEventListener("pointermove", event => {
    const box = plot.getBoundingClientRect();
    const at = (event.clientX - box.left) / box.width * W;
    const i = Math.max(0, Math.min(rows.length - 1, Math.round((at - left) / (W - left - right) * (rows.length - 1))));
    dot.setAttribute("cx", x(i)); dot.setAttribute("cy", y(values[i])); dot.setAttribute("visibility", "visible");
    readout.textContent = `Step ${rows[i].step.toLocaleString()}: loss ${fmt(values[i])}`;
  });
  plot.addEventListener("pointerleave", () => { dot.setAttribute("visibility", "hidden"); readout.textContent = said; });
  wrapper.append(heading("Training loss"), plot, readout,
    element("p", "Lower means it fits the text it trains on. A score on text it never saw comes from Evaluation.", "training-hint"));
  return wrapper;
}

// What each grading outcome means, for the sentence under the score.
const OUTCOME_WORDS = {
  correct: "right", incorrect: "wrong", wrong_answer: "wrong", malformed_response: "not in the form the test can read",
  refused: "refused", timeout: "too slow", error: "errors", empty_response: "empty",
};
// The question inside a test prompt, without the instructions and document around it.
function questionOf(prompt = "") {
  return prompt.match(/Question:\s*(.+)/)?.[1]?.trim() || prompt.trim().split("\n").filter(Boolean).at(-1) || "";
}

// An evaluation's scores, read from its results file once the run completes.
function scoreBlocks(state, path) {
  if (state.scores?.path !== path) {
    state.scores = { path, loading: true };
    invoke("read_results", { path }).then(found => { state.scores = { path, found }; })
      .catch(error => { state.scores = { path, error: String(error) }; })
      .finally(() => { if (state === currentTaskState()) taskResult(state); });
  }
  const { found, error, loading } = state.scores;
  if (loading) return [element("p", "Reading the scores…", "empty-result")];
  if (error) return [element("p", error, "empty-result")];
  if (found.schema === "telos.desktop.comparison.v1") return comparisonBlocks(found, state);
  const blocks = [];
  for (const [name, track] of Object.entries(found.tracks || {})) {
    const summary = track.summary || {};
    const attempted = summary.attempted ?? 0, correct = summary.correct ?? 0;
    const cards = element("div", "", "metrics");
    cards.append(metric("Correct", `${correct} / ${attempted}`),
      metric("Score", attempted ? Math.round(100 * correct / attempted) + "%" : "–"));
    if (Object.keys(found.tracks).length > 1) cards.prepend(metric("Track", name.replaceAll("_", " ")));
    blocks.push(cards);
    const outcomes = Object.entries(summary.outcomes || {}).filter(([kind]) => kind !== "correct");
    if (outcomes.length) {
      const words = outcomes.map(([kind, count]) => `${count} ${OUTCOME_WORDS[kind] || kind.replaceAll("_", " ")}`).join(", ");
      const unreadable = summary.outcomes?.malformed_response === attempted && attempted;
      blocks.push(element("p", unreadable
        ? "None of the answers were in the form the test reads, so none could be marked right. A model trained on plain text needs fine-tuning on question-and-answer examples first."
        : `Not right: ${words}.`, "score-note"));
    }
    const categories = Object.entries(summary.categories || {});
    if (categories.length > 1) {
      const bars = element("div", "", "score-bars");
      for (const [category, { attempted: tried = 0, correct: right = 0 }] of categories) {
        const bar = element("div", "", "score-bar");
        const fill = element("span", "", "score-fill");
        fill.style.width = tried ? (100 * right / tried) + "%" : "0";
        bar.append(element("span", category.replaceAll("_", " ")), fill, element("strong", `${right}/${tried}`));
        bars.append(bar);
      }
      blocks.push(bars);
    }
    if (track.records?.length) {
      const list = element("div", "", "score-answers");
      list.append(element("strong", "Some of its answers"));
      const seen = new Set();
      const distinct = track.records.filter(record => !seen.has(questionOf(record.prompt)) && seen.add(questionOf(record.prompt)));
      for (const record of distinct.slice(0, 4)) {
        const item = element("div", "", "score-answer");
        const head = element("div", "", "score-question");
        head.append(element("span", questionOf(record.prompt)), element("span", record.correct ? "Right" : "Not right", record.correct ? "badge pass" : "badge"));
        item.append(head, element("pre", (record.answer || "").trim() || "(no answer)"));
        list.append(item);
      }
      blocks.push(list);
    }
  }
  if (!blocks.length) {
    const numbers = Object.entries(found.values || {}).filter(([, value]) => typeof value === "number").slice(0, 6);
    if (numbers.length) {
      const cards = element("div", "", "metrics");
      for (const [key, value] of numbers) cards.append(metric(key.replaceAll("_", " "), Number.isInteger(value) ? value.toLocaleString() : value.toFixed(3)));
      blocks.push(cards);
    }
  }
  if (found.note) blocks.push(element("p", found.note, "path"));
  return blocks;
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
      cards.append(metric("Steps", `${latest.step} / ${latest.total}`), metric("Loss", latest.loss && Math.abs(latest.loss) < 0.0001 ? latest.loss.toExponential(2) : latest.loss.toFixed(4)));
      if (latest.speed) cards.append(metric("Throughput", latest.speed + " tok/s"));
      const checkpoint = lines.findLast(line => /saved .*checkpoint|saved .*artifact/i.test(line));
      const comparison = comparisonBlock(lines);
      return [cards, progress, ...(rows.length > 1 ? [chart(rows)] : []), ...(comparison ? [comparison] : []), ...(checkpoint ? [element("p", checkpoint, "path")] : [])];
    }
  }
  if (view === "Verification") {
    const checks = lines.flatMap(line => {
      const match = line.match(/^\s*\[\s*(PASS|FAIL|SKIP)\s*]\s*(.*)$/);
      return match ? [match.slice(1)] : [];
    });
    if (checks.length) {
      const counts = { PASS: 0, FAIL: 0, SKIP: 0 };
      for (const [s] of checks) counts[s] = (counts[s] || 0) + 1;
      const summary = element("div", undefined, "verify-summary");
      summary.append(
        element("span", `${counts.PASS} passed`, "badge pass"),
        element("span", `${counts.FAIL} failed`, counts.FAIL ? "badge fail" : "badge"),
        element("span", `${counts.SKIP} skipped`, "badge skip")
      );
      const list = element("ul", undefined, "result-list");
      for (const [st, name] of checks) {
        const row = element("li");
        row.append(element("span", name), element("strong", st, `badge ${st.toLowerCase()}`));
        list.append(row);
      }
      return [summary, list];
    }
  }
  if (view === "Evaluation" && state.fields.contenders) {
    // A comparison reads its own progress lines, then its results file.
    const reportPath = state.fields.output || savedTo(run.output);
    if (run.status === "Complete" && reportPath) return [...scoreBlocks(state, reportPath), element("p", reportPath, "path")];
    return comparisonProgress(lines);
  }
  if (view === "Evaluation") {
    const blocks = [];
    const scores = lines.map(line => line.match(/^(.+?)\s*\|\s*(.+?)\s*\|\s*(\d+)\/(\d+)\s*\|\s*coverage\s*(\d+)\/(\d+)/i)).filter(Boolean);
    if (scores.length) {
      const list = element("ul", undefined, "result-list");
      for (const [, model, track, passed, count, observed, total] of scores) {
        const row = element("li");
        const labels = element("div");
        labels.append(element("strong", model), element("small", `${track} · ${observed}/${total} coverage`));
        row.append(labels, element("strong", `${passed}/${count}`, Number(passed) === Number(count) ? "badge pass" : "badge"));
        list.append(row);
      }
      blocks.push(list);
    } else {
      const table = element("table", undefined, "score-table");
      const rendered = table.createTBody();
      for (const line of lines) {
        if (!line.includes("|") || !/^(\s*model|.*?\|\s*(?:MLX|HF|Native|API|Torch|CPU|CUDA)\s*\|)/i.test(line)) continue;
        const row = rendered.insertRow();
        for (const value of line.split("|")) row.insertCell().textContent = value.trim();
      }
      if (rendered.rows.length) blocks.push(table);
    }
    const reportPath = state.fields.output || savedTo(run.output);
    const htmlPath = state.fields["html-report"] || savedTo(run.output, "report");
    if (!blocks.length && run.status === "Complete" && reportPath) blocks.push(...scoreBlocks(state, reportPath));
    if (blocks.length && (reportPath || htmlPath)) {
      const loc = [reportPath && `JSON: ${reportPath}`, htmlPath && `HTML: ${htmlPath}`].filter(Boolean).join(" · ");
      blocks.push(element("p", loc, "path"));
    }
    return blocks;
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
    // Keep the address until the server has exited: while it stops, it still answers.
    if (listening && ["Running", "Stopping"].includes(run.status)) {
      const base = listening[1] + "/v1";
      const card = element("div", undefined, "endpoint-result");
      card.append(heading("Listening · OpenAI-compatible API"), element("code", base), button("Copy API base URL", async () => {
        try {
          await navigator.clipboard.writeText(base);
          taskNotice(state, "API base URL copied.");
        } catch (error) { taskNotice(state, String(error)); }
      }, "accent"));
      return [card];
    }
  }
  if (view === "Benchmarks") {
    const results = lines.map(line => line.match(/^\s*(?:\|\s*)?([^:|]*(?:latency|throughput|tokens\/s|steps\/s|memory|p95|p50)[^:|]*)\s*:\s*(.+?)\s*$/i)).filter(Boolean);
    if (results.length) {
      const contextBar = element("div", undefined, "bench-context");
      const hw = (state.fields.hardware || "auto").toUpperCase();
      const params = state.fields.params || "12M";
      const paradigm = optionLabels[state.fields.paradigm || "ar"] || "AR";
      contextBar.append(
        element("span", "Measured", "badge pass"),
        element("small", `${paradigm} · ${params} · ${hw}`)
      );
      const cards = element("div", undefined, "metrics");
      for (const [, title, value] of results.slice(-12)) {
        if (/latency/i.test(title) && value.includes("|")) {
          for (const stat of value.split("|")) {
            const [label, number] = stat.trim().split(/:\s*/, 2);
            if (number) cards.append(metric(`${label} step latency`, number));
          }
        } else cards.append(metric(title.trim(), value.replaceAll("|", "·")));
      }
      return [contextBar, cards];
    }
  }
  return [];
}

function refreshTaskControls(state) {
  const current = Boolean(state && state === runningTask?.state);
  $("task-run").hidden = activeTool === "project" && !state?.fields.source;
  $("task-run").disabled = Boolean(runningTask) || Boolean(state?.needs?.length);
  if (activeTool === "project") {
    for (const el of $("task-fields").querySelectorAll("button,input,select")) el.disabled = current;
  }
  $("task-run").title = runningTask && !current
    ? `A task is running in ${runningTask.tab.title || runningTask.tab.view}.` : "";
  $("task-stop").hidden = !current || state.run.status === "Starting";
  // While it stops, the same button ends it at once instead of waiting.
  const stopping = current && state.run.status === "Stopping";
  $("task-stop").textContent = stopping ? "End it now" : "Stop";
  $("task-stop").disabled = stopping && runningTask?.endingNow === true;
}

function showElapsed(state) {
  const elapsed = $("elapsed");
  elapsed.hidden = state.startedAt === undefined;
  if (elapsed.hidden) return;
  const seconds = Math.floor(((state.finishedAt ?? performance.now()) - state.startedAt) / 1000);
  elapsed.textContent = Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2, "0");
}

// A failed run's log, said in plain words. The traceback stays in Details for experts.
function explainFailure(output = "") {
  const text = output.slice(-20000);
  const file = text.match(/No such file or directory: '([^']+)'/)?.[1];
  const rules = [
    [/out of memory|OutOfMemoryError|Insufficient Memory|kIOGPUCommandBufferCallbackErrorOutOfMemory/i,
      "The model did not fit in memory. Choose a smaller model size, a shorter context or a smaller batch."],
    [/No module named '?mlx/i, "MLX is not installed in this Python. Choose Auto or CPU under Run on."],
    [/CUDA (is not available|unavailable)|no CUDA GPUs|Torch not compiled with CUDA/i, "This computer has no NVIDIA GPU that PyTorch can use. Choose Auto or CPU under Run on."],
    [/tokenizer[^\n]{0,80}(not found|missing|does not exist)|(no|missing) tokenizer/i, "This model has no tokenizer saved with it, so Télos cannot turn text into its tokens. Use a model trained on real text."],
    [/Address already in use|port .* in use/i, "That port is already taken by another program. Choose a different port."],
    [/\b(401|403)\b|gated repo|Unauthorized|access token (is )?(invalid|required)/i, "The model or dataset needs access you have not been given yet. Sign in under Accounts, or accept its terms on Hugging Face."],
    [/ConnectionError|Failed to resolve|Network is unreachable|timed out/i, "Télos could not reach the internet. Check the connection and try again."],
  ];
  if (file) return `Télos could not find ${file.split(/[\\/]/).pop()}. Choose it again, or check that it was not moved.`;
  for (const [pattern, words] of rules) {
    if (pattern.test(text)) return words;
  }
  // The last "SomethingError: message" line usually says it best; an engine refusal is already plain words.
  const lines = text.trim().split("\n").map(line => line.trim()).filter(Boolean);
  const raised = [...lines].reverse().find(line => /^[\w.]*(Error|Exception): /.test(line));
  const message = raised ? raised.replace(/^[\w.]*(Error|Exception): /, "") : lines.length === 1 ? lines[0] : "";
  if (message && message.length < 240 && !/Traceback|File "/.test(message)) return message.charAt(0).toUpperCase() + message.slice(1).replace(/([^.!?])$/, "$1.");
  return "The run stopped with an error. Details has the full log.";
}

function taskResult(state) {
  showElapsed(state);
  const run = state.run;
  const result = $("task-result");
  const plan = $("task-fields").querySelector(".verification-plan");
  if (plan) plan.hidden = Boolean(run);
  const idle = run ? [] : emptyTaskBlocks(activeTool);
  result.closest(".task-result").hidden = !run && !state.notice && !state.pollError && !idle.length;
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
  if (activeTool === "project" && run?.status === "Complete") blocks.push(...projectResult(state));
  const waiting = {
    generate: "Waiting for the first generated words…",
    pretrain: "Waiting for the first training step…",
    posttrain: "Waiting for the first training step…",
    dataprep: "Preparing the dataset…",
    bench: "Waiting for the first timing measurement…",
    eval: "Waiting for the first evaluation result…",
    serve: "Waiting for the server address…",
    test: "Waiting for the first check…",
  };
  const message = !run ? "" :
    run.status === "Running" && trainingStage(activeTool, run.output) ? trainingStage(activeTool, run.output) :
    run.status === "Failed" ? explainFailure(run.output) :
    run.status === "Complete" ? (details.hidden ? "Run complete." : "Finished. Open Details to inspect the output.") :
    run.status === "Budget exhausted" ? "The local job limit stopped this job. Check the last saved checkpoint." :
    run.status === "Stopped" ? "This run was stopped." :
    run.status === "Stopping" ? stoppingWords(run) :
    run.status === "Starting" ? "Starting the task…" : waiting[activeTool] || "Waiting for the first result…";
  if (!blocks.length && message) blocks.push(element("p", message, "empty-result"));
  const notices = [state.notice, state.pollError].filter(Boolean).map(message => {
    const status = element("p", message, "task-notice");
    status.setAttribute("role", "status");
    return status;
  });
  // A model that just finished training opens in the Playground, or in Evaluation for a score it earns
  // on examples it never saw.
  if (["pretrain", "posttrain"].includes(activeTool) && run?.status === "Complete") {
    const made = checkpointFrom(run.output) || (activeTool === "posttrain" ? savedTo(run.output) : savedTo(run.output, "model"));
    if (made) {
      const actions = element("div", "", "hub-actions");
      actions.append(withIcon(button("Try in Playground", () => openPlayground(made), "primary-action"), "external", true),
        withIcon(button("Evaluate", () => openInTool("Evaluation", "eval", { model: made })), "external", true));
      blocks.push(actions);
    }
  }
  if (activeTool === "dataprep" && run?.status === "Complete" && (state.tokenOutput || savedTo(run.output))) {
    const path = state.tokenOutput || savedTo(run.output);
    blocks.push(withIcon(button("Train with these tokens", () => openPreparedTokens(path)), "external", true));
  }
  result.replaceChildren(...notices, ...blocks, ...idle);
}

// What a trainer is doing before its first step, read from what it has printed so far. Starting can
// take longer than a short run itself, so each stage is named instead of "Waiting".
function trainingStage(tool, output = "") {
  if (tool === "pretrain") {
    if (/\bStep\s+\d+\//.test(output)) return null;
    const tried = (output.match(/\[Autotune\] BS=/g) || []).length;
    if (/\[Autotune\] Selected|Checkpoint Directory:/.test(output)) return "Compiling the model and running the first step…";
    if (tried) return `Trying batch sizes to find the fastest (${tried} tried so far)…`;
    if (/Loading pre-tokenized dataset/.test(output)) return "Loading the data…";
    if (/\[Memory\]/.test(output)) return "Planning how to fit it in memory…";
    if (/TÉLOS UNIFIED TRAINER/.test(output)) return "Starting the trainer…";
    return "Starting Python and loading the trainer…";
  }
  if (tool === "posttrain") {
    if (/\bstep \d+\//.test(output)) return null;
    if (/\[POSTTRAIN\]/.test(output)) return "Running the first step…";
    const asked = (output.match(/^Sample before \d+:/gm) || []).length;
    if (asked) return `Asking the model before training, to compare after (${asked} so far)…`;
    return "Loading the model…";
  }
  return null;
}

// The warmup the trainer picks when none is set (telos/configs/builder.py): 2% of the steps, 50 to 2,000,
// and never more than a tenth of the run. Only a warmup someone sets can outlast a run now.
const autoWarmup = steps => Math.min(Math.max(50, Math.min(2000, Math.floor(0.02 * steps))), Math.max(1, Math.floor(steps / 10)));

const optionLabels = {
  tokens: "My tokens", synthetic: "Practice with random tokens", yaml: "Import YAML",
  mdlm: "Masked diffusion", undlm: "UNDLM",
  auto: "Automatic", telos_native: "Télos native", openai_api: "OpenAI API", huggingface: "Hugging Face",
  mlx_lm: "MLX LM", sft: "Supervised (SFT)", dpo: "Preference (DPO)", grpo: "Reward (GRPO)",
  distill: "Distillation", full: "All weights", lora: "LoRA", qlora: "QLoRA",
  document512: "Document 512", humaneval: "HumanEval", ar: "Next token", mps:"Apple GPU", adamw:"AdamW", adam:"Adam",
};

function taskField(spec, state) {
  const row = element("div", undefined, `task-field ${spec.kind === "textarea" ? "full" : ""}`);
  row.dataset.fieldKey = spec.key;
  const label = element("label", spec.key === "mlx-log-every" ? "Log interval (steps)" : spec.label);
  // The engine's own name for the setting stays one hover away.
  label.title = "--" + spec.key;
  const input = element(spec.choices.length ? "select" : spec.kind === "textarea" ? "textarea" : "input");
  input.id = "task-input-" + spec.key;
  label.htmlFor = input.id;
  input.name = spec.key;
  if (spec.choices.length) {
    input.setAttribute("aria-label", spec.label);
    for (const value of spec.choices) {
      input.append(new Option(optionLabels[value] ?? value.toUpperCase(), value));
    }
  } else if (input.tagName === "INPUT") input.type = spec.kind === "number" ? "number" : "text";
  if (spec.kind === "number") { input.min = "1"; input.step = "1"; }
  input.required = spec.required;
  input.addEventListener("invalid", () => {
    const section = row.closest("details");
    if (section) section.open = true;
    let error = row.querySelector(".field-error");
    if (!error) {
      error = element("p", "", "field-error");
      error.id = input.id + "-error";
      error.setAttribute("role", "alert");
      row.append(error);
    }
    error.textContent = input.validity.valueMissing ? spec.label + " is required." : input.validationMessage;
    error.hidden = false;
    input.setAttribute("aria-errormessage", error.id);
    input.setAttribute("aria-invalid", "true");
  });
  input.value = state.fields[spec.key] ?? spec.default;
  input.addEventListener("input", () => {
    state.fields[spec.key] = input.value;
    const err = row.querySelector(".field-error");
    if (err) err.hidden = true;
    input.removeAttribute("aria-invalid");
  });
  if (spec.kind === "number") {
    input.placeholder = spec.key === "mlx-log-every" ? "Every 50 steps" : "From config";
  }
  const hints = {
    prompt: "Write a prompt…", dataset: "Organization / dataset (e.g. HuggingFaceFW/fineweb)",
    model: "Model ID or local path", "model-name": "Optional model alias", tunnel: "Optional reserved tunnel name",
  };
  if (hints[spec.key]) input.placeholder = hints[spec.key];
  // Blank outputs get a new name each run, so nothing earlier is replaced.
  if (["output", "html-report", "checkpoint-dir"].includes(spec.key) && !spec.default) input.placeholder = "Automatic · a new name each run";
  if ((spec.key === "output" && ["eval", "dataprep"].includes(activeTool))
      || (spec.key === "hardware" && activeTool === "posttrain")
      || (spec.key === "dataset" && activeTool === "dataprep")) row.classList.add("full");
  row.append(label, input);
  if (spec.choices.includes("auto") && spec.choices.includes("mlx") && spec.choices.length <= 5) {
    const group = element("div", "", "device-options");
    group.setAttribute("role", "group");
    group.setAttribute("aria-label", spec.label);
    const names = { auto: "Auto", cpu: "CPU", mlx: "MLX", cuda: "CUDA", tpu: "TPU" };
    for (const value of spec.choices) {
      const deviceHelp = {
        auto: "Let Télos choose an available device.",
        cpu: "Run on the processor without GPU acceleration.",
        mlx: "Use MLX on Apple silicon.",
        cuda: "Use a compatible NVIDIA GPU.",
        tpu: "Use TorchTPU on a Google Cloud TPU host.",
      };
      const item = button(names[value] ?? value, () => {
        input.value = value;
        input.dispatchEvent(new Event("input", { bubbles: true }));
        input.dispatchEvent(new Event("change", { bubbles: true }));
      });
      item.type = "button";
      item.dataset.value = value;
      if (deviceHelp[value]) item.title = deviceHelp[value];
      group.append(item);
    }
    const sync = () => {
      for (const item of group.children) item.setAttribute("aria-pressed", String(item.dataset.value === input.value));
    };
    input.addEventListener("input", sync);
    input.hidden = true;
    label.htmlFor = group.firstChild.id = input.id + "-first";
    row.append(group);
    sync();
  } else if (spec.choices.length && typeof enhanceSelect === "function") {
    enhanceSelect(input);
  }
  if (spec.kind === "path") {
    row.classList.add("full", "path-field");
    input.placeholder = ({
      config: "Choose a YAML file or paste its path",
      checkpoint: "Choose saved model weights or paste their path",
      output: "Enter a destination path",
      dataset: "Choose training data or paste its path",
    })[spec.key] || "Choose a file or folder, or paste its path";
    const browse = element("div", undefined, "browse");
    for (const [, folder] of [["File…", false], ["Folder…", true]]) {
      if (folder && ["config","data"].includes(spec.key)) continue;
      if (!folder && spec.key === "checkpoint-dir") continue;
      const picker = button("", async () => {
        try {
          const path = await invoke("pick_tool_path", { folder });
          if (!path) return;
          state.fields[spec.key] = path;
          if (state === currentTaskState()) {
            const el = $(input.id);
            if (el) {
              el.value = path;
              el.dispatchEvent(new Event("input", { bubbles: true }));
            }
          }
        } catch (error) { taskNotice(state, String(error)); }
      });
      picker.title = "Choose " + (folder ? "folder" : "file");
      picker.setAttribute("aria-label", picker.title + " for " + spec.label);
      picker.append(uiIcon(folder ? "folder" : "file"));
      if (["config","data","checkpoint-dir"].includes(spec.key)) picker.append("Browse");
      browse.append(picker);
    }
    // The buttons sit inside the input, so they share a box that the Recent row stays outside of.
    const box = element("div", undefined, "path-input");
    input.before(box);
    box.append(input, browse);
  }
  const picks = libraryPicks(activeTool, spec, input, state);
  if (picks) {
    row.classList.add("full");
    (input.closest(".path-input") || input).before(picks);
  }
  return row;
}

function refreshTaskBudget() {
  const budget = $("task-budget");
  budget.hidden = true;
  invoke("research_budget", { action: "status" }).then(data => {
    if (!data) return;
    budget.textContent = "Local job limit · " + budgetSummary(data) + ". Jobs stop immediately at the cutoff.";
    budget.hidden = false;
  }).catch(() => {
    budget.textContent = "Unable to read the local job limit. Check Research → Budget.";
    budget.hidden = false;
  });
}

function buildOptionalSection(title, fieldNodes, openByDefault = false) {
  const details = element("details", undefined, "optional-fields");
  details.open = openByDefault;
  const summary = element("summary", title);
  const grid = element("div", undefined, "optional-grid");
  grid.append(...fieldNodes);
  details.append(summary, grid);
  return details;
}

function renderPretrainFields(tool, state) {
  const rows = Object.fromEntries(tool.fields.map(spec => [spec.key, taskField(spec, state)]));
  const field = key => rows[key].querySelector("#task-input-" + key);
  const hint = element("p", "", "training-hint");
  const remote = !!state.compute?.provider;
  const source = field("source");
  const data = field("data");
  data.placeholder = "Choose a tokenized .bin file";
  field("checkpoint-dir").placeholder = remote ? "/work/checkpoints" : "Automatic · a new name each run";
  for (const key of ["effective-batch","warmup-steps"]) field(key).placeholder = "Automatic";
  rows.source.classList.add("full");
  rows.source.append(hint);
  if (!remote) {
    // Workspace token files are offered by the Recent row under the field.
    const actions = element("div", "", "dataset-shortcuts");
    actions.append(withIcon(button("Prepare raw text", () => openBrowserTab("Datasets")), "external", true));
    actions.classList.add("full"); rows.shortcuts = actions;
  }
  function sync() {
    const mode = source.value;
    if (rows.shortcuts) rows.shortcuts.hidden = mode !== "tokens";
    for (const [key, visible] of Object.entries({data:mode==="tokens",config:mode==="yaml",
      paradigm:mode!=="yaml",params:mode!=="yaml","seq-len":mode!=="yaml","effective-batch":mode!=="yaml"})) {
      rows[key].hidden = !visible;
      field(key).disabled = !visible;
      field(key).required = visible && ["data","config"].includes(key);
    }
    field("max-steps").placeholder = mode==="synthetic" ? "5 steps" : mode==="tokens" ? "5,000 steps" : "From file";
    hint.textContent = mode==="synthetic" ? "Random tokens test the training pipeline. They won’t teach the model language." :
      mode==="tokens" ? "Use prepared tokens. Télos reads matching dataset metadata when available." : "Use an existing configuration and override individual settings below.";
    state.fields.source = mode;
  }
  source.addEventListener("change",sync);
  sync();
  const extras = ["seq-len","effective-batch","warmup-steps","mlx-log-every","checkpoint-dir"];
  return [rows.source, rows.data, ...(rows.shortcuts ? [rows.shortcuts] : []), rows.config, rows.paradigm, rows.params, rows.hardware, rows["max-steps"],
    buildOptionalSection("Optional training overrides",extras.map(k=>rows[k]),extras.some(k=>state.fields[k]))];
}

function trainingPlan(name, fields) {
  const pretrain = name === "pretrain";
  const input = fields.source || (fields.config ? "yaml" : "tokens");
  const auto = pretrain && input !== "yaml";
  const required = pretrain ? (input === "yaml" ? [["config","Choose YAML"]] :
    input === "tokens" ? [["data","Choose tokens"]] : []) :
    [["checkpoint", "Choose checkpoint"], ["data", "Choose training JSONL"]];
  const missing = required.filter(([key]) => !fields[key]?.trim());
  const steps = fields["max-steps"];
  const facts = [
    auto ? [input === "synthetic" ? "Practice" : "Auto setup", fields.paradigm?.toUpperCase(), fields.params].filter(Boolean).join(" · ") : pretrain ? "From scratch" : [fields.method, fields.finetune].filter(Boolean).join(" · ").toUpperCase(),
    steps ? steps + (Number(steps) === 1 ? " step" : " steps") : auto ? (input === "synthetic" ? "5 steps" : "5,000 steps") : pretrain ? "Steps from YAML" : "Default steps",
    fields.hardware === "auto" ? "Auto hardware" : fields.hardware?.toUpperCase(),
  ];
  if (auto && fields["seq-len"]) facts.push(fields["seq-len"] + " context");
  if (auto && fields["effective-batch"]) facts.push("Batch " + fields["effective-batch"]);
  if (pretrain && fields["warmup-steps"]) facts.push(fields["warmup-steps"] + " warmup steps");
  if (pretrain && fields["mlx-log-every"]) facts.push("Log every " + fields["mlx-log-every"] + " steps");
  return {missing, summary: facts.filter(Boolean).join(" · ")};
}

function refreshTrainingPreview() {
  const panel = $("training-preview");
  panel.hidden = !["pretrain", "posttrain"].includes(activeTool);
  if (panel.hidden) return;
  const fields = Object.fromEntries(desktopTools[activeTool].fields.map(({key}) => [key, $("task-input-" + key).value]));
  if (currentTaskState()?.compute?.provider) fields.hardware = "T4 · CUDA";
  const {missing, summary} = trainingPlan(activeTool, fields);
  const head = element("div", "", "plan-head");
  head.append(element("strong", "Run preview"));
  const lines = [element("div", summary)];
  if (activeTool === "pretrain" && fields.source !== "yaml") {
    if (!runsLoaded) void loadRuns().then(refreshTrainingPreview).catch(() => {});
    const steps = Number(fields["max-steps"]) || (fields.source === "synthetic" ? 5 : 5000);
    // Settings that undo each other: the learning rate climbs for the whole warmup, so a run shorter
    // than its warmup never trains at full strength.
    const warmup = Number(fields["warmup-steps"]) || autoWarmup(steps);
    if (warmup >= steps) lines.push(element("p", `Warmup is ${warmup.toLocaleString()} steps${fields["warmup-steps"] ? "" : " (automatic)"}, `
      + `as long as or longer than this ${steps.toLocaleString()}-step run, so the learning rate never reaches its full value. `
      + `Set fewer warmup steps under Optional training overrides, or train for longer.`, "plan-warning"));
    const estimate = trainingEstimate("pretrain", run => {
      const detail = label => (run.details || []).find(([key]) => key === label)?.[1];
      return detail("Model size") === fields.params && detail("Objective") === fields.paradigm
        && (detail("Run on") || "auto") === (fields.hardware || "auto")
        && (!fields["seq-len"] || !detail("Context length") || detail("Context length") === fields["seq-len"]);
    }, steps);
    const words = estimate ? estimateWords(estimate, steps) + `, going by your last ${fields.params} runs here`
      : "The first run of this size shows how long it takes. Starting alone takes a few seconds.";
    const memory = estimate?.memory ? ` · used ${estimate.memory.toFixed(1)} GB of memory at most` : "";
    lines.push(element("p", words + memory, "flow-estimate"));
  }
  panel.replaceChildren(head, ...lines);
}

// What each field is called in a "Needs: …" line.
const NEED_WORDS = {
  checkpoint: "a model", prompt: "a prompt", model: "a model", config: "a settings file",
  corpus: "text to learn from", dataset: "a dataset", "text-key": "the text column",
};
const needWord = (tool, key) => tool === "pretrain" && key === "data" ? "tokens"
  : tool === "posttrain" && key === "data" ? "training examples" : NEED_WORDS[key] || desktopTools[tool].fields.find(f => f.key === key)?.label.toLowerCase();
const looksLikePath = value => /^(\/|~|\.{1,2}\/|[A-Za-z]:[\\/])/.test(value) || /\.(pt|safetensors|bin|jsonl|txt|ya?ml)$/i.test(value) || /^(checkpoints|data|datasets|adapters)\//.test(value);

// What stops a run from starting, in plain words; [] means ready. Paths are checked on disk.
async function readiness(tool, state) {
  const needs = [];
  // A field counts when its row shows; a picker may hide the text box itself.
  const shown = key => {
    const input = $("task-input-" + key);
    return input && !input.disabled && !(input.closest(".path-input") || input).parentElement.closest("[hidden]");
  };
  const value = key => ($("task-input-" + key)?.value ?? state.fields[key] ?? "").trim();
  const specs = (desktopTools[tool]?.fields || []).filter(spec => shown(spec.key));
  for (const spec of specs) {
    const required = spec.required || $("task-input-" + spec.key).required;
    if (required && !value(spec.key)) needs.push({ key: spec.key, text: needWord(tool, spec.key) });
  }
  if (tool === "eval") {
    // These fields are drawn as cards, so their rows are hidden; they are checked here instead.
    if (!readContenders(state).length) needs.push({ key: "contenders", text: "a model" });
    if (!value("suites")) needs.push({ key: "suites", text: "a test" });
  }
  if (tool === "dataprep") {
    const key = (state.sourceMode || "local") === "local" ? "corpus" : "dataset";
    if (!value(key)) needs.push({ key, text: needWord(tool, key) });
    else if (key === "dataset" && !/^[\w.-]+\/[\w.-]+$/.test(value(key))) needs.push({ key, text: "a dataset name like org/name" });
    else if (key === "dataset" && state.hubNeedsAccess) needs.push({ key, text: "access to this dataset" });
    // Until its preview is read, the dataset is not known to be one Télos can prepare.
    else if (key === "dataset" && state.hubReading === value(key)) needs.push({ key, text: "the dataset to finish reading" });
    else if (key === "dataset" && state.hubUnreadable === value(key)) needs.push({ key, text: "a dataset with text to read" });
  }
  // Paths the user filled: something must be there, of the right kind.
  const paths = specs.filter(spec => (spec.kind === "path" || spec.key === "model") && !["checkpoint-dir"].includes(spec.key))
    .filter(spec => value(spec.key) && (spec.key !== "model" || looksLikePath(value(spec.key))));
  if (paths.length && !state.compute?.provider) {
    const kinds = await invoke("path_kinds", { paths: paths.map(spec => value(spec.key)) }).catch(() => []);
    paths.forEach((spec, index) => {
      const kind = kinds[index], name = value(spec.key).split(/[\\/]/).filter(Boolean).pop();
      if (kind === "missing") needs.push({ key: spec.key, text: `${needWord(tool, spec.key)} (nothing is saved at ${name})` });
      else if (["checkpoint", "model"].includes(spec.key) && kind === "folder") needs.push({ key: spec.key, text: `a model (${name} holds no saved weights)` });
    });
  }
  // A saved model that cannot do this job says why, instead of failing after it loads.
  const modelKey = ["checkpoint", "model"].find(key => specs.some(spec => spec.key === key));
  const chosen = modelKey && libraryItems.find(item => item.kind === "checkpoint" && item.path === absolutePath(checkpointFolder(value(modelKey))));
  if (chosen) {
    const accepts = LIBRARY_ACCEPTS[tool + "." + modelKey];
    if (chosen.practice && accepts && !accepts(chosen)) needs.push({ key: modelKey, text: `a model trained on real text (${chosen.name} is only a practice run)` });
    else if (accepts && !accepts(chosen)) needs.push({ key: modelKey, text: `a next-token model (${chosen.name} uses ${optionLabels[chosen.paradigm] || chosen.paradigm})` });
  }
  if (tool === "serve") {
    // Caught here, not by the server a second after Start.
    const text = value("port") || "8000";
    const port = Number(text);
    if (!/^\d+$/.test(text) || port < 1 || port > 65535) needs.push({ key: "port", text: "a port from 1 to 65535" });
    else if (await invoke("port_answers", { port }).catch(() => false))
      needs.push({ key: "port", text: `a free port (another program already answers on ${port})` });
  }
  if (tool === "posttrain" && value("data") && !/\.jsonl$/i.test(value("data"))) needs.push({ key: "data", text: "training examples as a .jsonl file" });
  else if (tool === "posttrain" && state.examples?.error) needs.push({ key: "data", text: "examples it can read" });
  else if (tool === "posttrain" && state.examples && !state.examples.methods.includes(value("method")))
    needs.push({ key: "data", text: state.examples.methods.length ? "examples that fit this way of learning" : "examples with a prompt and an answer" });
  return needs;
}

let readyCheck = 0;
async function refreshReady() {
  const line = $("task-ready");
  const tool = activeTool, state = currentTaskState();
  if (!tool || !state || tool === "project" || tool === "test") { line.replaceChildren(); line.hidden = true; return; }
  const ticket = ++readyCheck;
  const needs = await readiness(tool, state);
  if (ticket !== readyCheck || tool !== activeTool) return;
  line.hidden = false;
  line.dataset.ready = String(!needs.length);
  state.needs = needs;
  // Only one task runs at a time; say which one this waits for, not just a greyed-out button.
  const other = runningTask && runningTask.state !== state ? runningTask : null;
  if (!needs.length && other) line.replaceChildren(element("span",
    `Ready once ${other.tab.title || other.tab.view} finishes: one task runs at a time.`));
  else if (!needs.length) line.replaceChildren(uiIcon("check"), element("span", "Ready"));
  else {
    line.replaceChildren(element("span", "Needs"), ...needs.map(need => {
      const item = button(need.text, () => {
        const input = $("task-input-" + need.key);
        input?.closest("details")?.setAttribute("open", "");
        // A field the form fills for you (the dataset) jumps to what fills it.
        (input && !input.closest("[hidden]") ? input : $("hub-search"))?.focus();
      });
      item.type = "button";
      return item;
    }));
  }
  refreshTaskControls(state);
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
    generate: "Enter a prompt and choose a saved model to see how it responds.",
    posttrain: "Teach a model from a few examples, and see the same prompts answered before and after.",
    project: state.fields.source ? "Train a copy on this computer. Your original stays editable." : "Choose an open or saved Blueprint to train on this computer.",
    pretrain: "Choose your data, objective and model size. Télos builds the training configuration automatically.",
    dataprep: "Find text to learn from, see it before it downloads, and turn it into tokens.",
    serve: "Serve a local checkpoint through an OpenAI-compatible API.",
    test: "Run the unified verification suite across architecture, attention, loss, training and sampling.",
    bench: "Measure training throughput and latency on your selected hardware.",
    eval: "Ask several models the same questions and see who answers best, question by question.",
    document_replay: "Recompute grades offline from packaged document evaluation results.",
  })[name] ?? tool.description;

  let rendered;
  if (name === "project") rendered = projectFields(state);
  else if (name === "generate") {
    // Prioritize prompt first, then checkpoint + device + token controls
    const order = ["prompt", "checkpoint", "device", "max-new-tokens"];
    const specs = [...tool.fields].sort((a, b) => order.indexOf(a.key) - order.indexOf(b.key));
    rendered = specs.map(spec => taskField(spec, state));
  } else if (name === "serve") {
    const requiredKeys = new Set(["checkpoint", "device"]);
    const primary = tool.fields.filter(s => requiredKeys.has(s.key)).map(s => taskField(s, state));
    const optional = tool.fields.filter(s => !requiredKeys.has(s.key)).map(s => taskField(s, state));
    const hasOptional = Boolean(state.fields["model-name"] || state.fields.tunnel || (state.fields.port && state.fields.port !== "8000"));
    rendered = [...primary, buildOptionalSection("Hosting & tunnel options", optional, hasOptional)];
  } else if (name === "pretrain") {
    rendered = renderPretrainFields(tool, state);
  } else if (name === "dataprep") {
    rendered = renderDataprepFields(tool, state);
  } else if (name === "posttrain") {
    rendered = renderPosttrainFields(tool, state);
  } else if (name === "eval") {
    rendered = renderEvalFields(tool, state);
  } else {
    rendered = tool.fields.map(spec => taskField(spec, state));
  }

  if (OPTION_TOOLS.has(name) && !state.compute?.provider) {
    // A form's own optional section and the engine's flags are one "More options" panel.
    const last = rendered.at(-1);
    const own = last?.matches?.(".optional-fields") ? rendered.pop() : null;
    rendered.push(allOptionsSection(name, state, own));
  }
  $("task-fields").replaceChildren(...rendered);
  renderCompute(name, state);
  refreshTrainingPreview();
  state.needs = undefined;
  void loadLibrary().catch(() => {}).then(refreshReady);
  if (name === "test") {
    const list = element("dl", "", "verification-plan");
    for (const [title, detail] of [
      ["Architecture", "Model contracts and parameter counts"],
      ["Attention", "Causality and directionality"],
      ["Loss", "PyTorch and MLX formulations"],
      ["Training", "Live updates across paradigms"],
      ["Sampling", "Iterative diffusion samplers"],
    ]) {
      const dt = element("dt", title);
      const dd = element("dd");
      dd.append(element("span", detail), element("span", "Planned", "badge"));
      list.append(dt, dd);
    }
    $("task-fields").append(list);
  }
  $("task-form-title").textContent = tool.label;
  $("task-run").textContent = name === "generate" ? "Generate response" :
    name === "serve" ? "Start server" : name === "test" ? "Run checks" : tool.label;
  if (activeView === "Training") $("task-run").textContent = "Start training";
  if (state.compute?.provider) $("task-run").textContent = "Review in Terminal";
  $("task-run").prepend(uiIcon("play"));
  const options = Object.entries(desktopTools).filter(([, spec]) => spec.view === activeView);
  $("task-variants").replaceChildren(...(options.length > 1 ? options.map(([key, spec]) => {
    const item = button(({ pretrain:"Language model", posttrain:"Fine-tune", eval: "Compare models", document_replay: "Offline replay" })[key] ?? spec.label, () => showTool(key), key === name ? "tab active" : "tab");
    item.setAttribute("aria-pressed", String(key === name));
    return item;
  }) : []));
  taskResult(state);
}

function hideWorkspace() {
  activeView = undefined;
  for (const id of ["blueprints-view", "task-view", "hosting-view", "runs-view", "library-view", "playground-view"]) $(id).hidden = true;
}

function showWorkspace(view) {
  activeView = view;
  const blueprint = view === "Blueprints";
  $("blueprints-view").hidden = !blueprint;
  if (activeView !== "Accounts") $("hosting-body").replaceChildren();
  const hosting = view === "Accounts" || view === "Endpoints";
  $("hosting-view").hidden = !hosting;
  const runs = view === "Runs";
  $("runs-view").hidden = !runs;
  const library = view === "Library";
  $("library-view").hidden = !library;
  const playground = view === "Playground";
  $("playground-view").hidden = !playground;
  $("task-view").hidden = blueprint || hosting || runs || library || playground;
  if (playground) { showPlayground(); return; }
  if (hosting) { void showHostingView(view); return; }
  if (runs) { void showRunsView(); return; }
  if (library) { void showLibraryView(); return; }
  if (blueprint) return;
  $("task-heading").textContent = view;
  const candidates = Object.entries(desktopTools).filter(([, tool]) => tool.view === view);
  const selectedTool = browserTabs.find(tab => tab.id === currentTab)?.tool;
  showTool(candidates.find(([key]) => key === selectedTool)?.[0] ?? candidates[0][0]);
}

function openPreparedTokens(path) {
  openBrowserTab("Training");
  const tab = browserTabs.find(item => item.id === currentTab);
  Object.assign(taskState(tab, "pretrain").fields, {source:"tokens", data:path});
  showTool("pretrain");
}

function updateRunningTask(task, run) {
  if (task.name === "dataprep" && run.status === "Complete" && (task.state.tokenOutput || savedTo(run.output))) {
    const path = task.state.tokenOutput || savedTo(run.output);
    workspaceDatasets.tokens = [path, ...(workspaceDatasets.tokens || []).filter(item => item !== path)];
  }
  const state = task.state;
  if (task.name === "project" && run.status === "Complete") {
    const checkpoint = run.output?.match(/^Checkpoint: (.+)$/m)?.[1];
    if (checkpoint) trainedCheckpoints.set(state.fields.source, checkpoint);
  }
  // When the first step appears, for the run's timing: what came before it was starting up.
  if (!state.firstStepAt && ["pretrain", "posttrain"].includes(task.name) && run.output
    && trainingStage(task.name, run.output) === null) state.firstStepAt = performance.now();
  const previous = state.run;
  const changed = previous?.status !== run.status || previous?.output !== run.output ||
    previous?.endsIn !== run.endsIn ||
    previous?.log !== run.log || Boolean(state.pollError);
  state.pollError = undefined;
  state.run = run;
  task.tab.runStatus = run.status;
  if (!["Starting", "Running", "Stopping"].includes(run.status)) {
    state.finishedAt = performance.now();
    finishToolRun(task, run);
    runningTask = undefined;
    void refreshReady();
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
  desktopTools = {project:{label:"Projects", view:"Training", fields:[]}, ...tools};
  withIcon($("project-transfer"), "external", true);
  $("project-transfer").onclick = () => openProjectTraining(browserTabs.find(tab => tab.id === currentTab));
  $("task-fields").addEventListener("input", refreshTrainingPreview);
  $("task-fields").addEventListener("change", refreshTrainingPreview);
  let readyTimer;
  const ready = () => { clearTimeout(readyTimer); readyTimer = setTimeout(refreshReady, 200); };
  $("task-fields").addEventListener("input", ready);
  $("task-fields").addEventListener("change", ready);
  $("task-fields").addEventListener("input", persistSoon);
  $("task-fields").addEventListener("change", persistSoon);
  // Progress shows where the person is looking: if starting a job moved the Results card out of view
  // (the layout can narrow and stack it above the form), it scrolls back in.
  function showTaskProgress() {
    requestAnimationFrame(() => {
      const card = document.querySelector(".task-result");
      const panel = card?.closest("[id$='-view'], .workspace-panel") || document.documentElement;
      if (!card || card.closest("[hidden]")) return;
      const box = card.getBoundingClientRect(), frame = panel.getBoundingClientRect();
      const top = Math.max(frame.top, 0), bottom = Math.min(frame.bottom, innerHeight);
      if (box.top < top || box.top > bottom - 120) {
        const smooth = !matchMedia("(prefers-reduced-motion: reduce)").matches;
        card.scrollIntoView({ behavior: smooth ? "smooth" : "auto", block: "start" });
      }
    });
  }
  $("task-form").addEventListener("submit", async event => {
    event.preventDefault();
    if (runningTask) return;
    const name = activeTool;
    const tab = browserTabs.find(item => item.id === currentTab);
    const state = currentTaskState();
    const submitted = { ...state.fields };
    if (Object.keys(state.more || {}).length) submitted.more = JSON.stringify(state.more);
    if (name === "project" && !submitted.source) return;
    if (name === "pretrain") {
      for (const spec of desktopTools.pretrain.fields) {
        if ($("task-input-" + spec.key).disabled) delete submitted[spec.key];
      }
    }
    if (state.compute?.provider) { await reviewCloud(name, state, submitted); return; }
    if (name === "dataprep") {
      const mode = state.sourceMode || "local";
      const activeKey = mode === "local" ? "corpus" : "dataset";
      const inactiveKey = mode === "local" ? "dataset" : "corpus";
      submitted[inactiveKey] = "";
      if (!submitted[activeKey]?.trim()) {
        const err = $("dataprep-source-error");
        if (err) {
          err.textContent = mode === "local"
            ? "Choose or paste a local corpus path before preparing data."
            : "Enter a Hugging Face dataset ID (e.g. org/dataset) before preparing data.";
          err.hidden = false;
        }
        $("task-input-" + activeKey)?.focus();
        return;
      }
    }
    if (name === "dataprep") state.tokenOutput = $("task-input-output").value.trim();
    const task = { tab, name, state };
    state.startedAt = lastToolStartedAt = performance.now();
    state.finishedAt = undefined;
    state.firstStepAt = undefined;
    runningTask = task;
    startToolRun(task, submitted);
    state.notice = undefined;
    $("task-log-section").open = false;
    updateRunningTask(task, { name, status: "Starting", output: "" });
    showTaskProgress();
    try {
      await invoke("start_tool", { name, fields: submitted });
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
  $("task-stop").onclick = () => {
    if (runningTask?.state === currentTaskState()) void stopRunningTask();
  };
  installBrowserTabs();
}

// What a stopping task is waiting for. Stopped shows only once the process has exited.
function stoppingWords(run) {
  if (runningTask?.endingNow || run.endsIn === 0) return "Ending it…";
  if (run.endsIn == null) return "Stopping…";
  return `Stopping… If it has not finished in ${run.endsIn} s, it is ended.`;
}

// Shared by the task form and the Runs tab.
async function stopRunningTask() {
  const task = runningTask;
  if (task?.state.run.status === "Stopping" && !task.endingNow) {
    task.endingNow = true;
    updateRunningTask(task, { ...task.state.run, endsIn: 0 });
    try { await invoke("stop_tool", { now: true }); }
    catch (error) { task.endingNow = false; task.state.notice = String(error); }
    return;
  }
  if (!task || task.state.run.status !== "Running") return;
  task.stopRequested = true;
  updateRunningTask(task, { ...task.state.run, status: "Stopping" });
  try { await invoke("stop_tool"); }
  catch (error) {
    if (runningTask !== task) return;
    task.stopRequested = false;
    task.state.notice = String(error);
    updateRunningTask(task, { ...task.state.run, status: "Running" });
  }
}

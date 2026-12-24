const blueprintRunStatus = $("blueprint-run-status");
const trainedCheckpoints = new Map();
let runVersion = 0;
let blueprintBusy = false;
let generatedPath = "";
// Latest Blueprint training job, in the shape Research → Live reads from tool_status.
let blueprintRun = null;

function lossLog(result) {
  // loss_history is downsampled to at most 40 points spread across every update.
  const points = result.loss_history || [];
  const span = Math.max(1, points.length - 1);
  const lines = points.map((loss, i) => JSON.stringify({ step: Math.round(1 + i * (result.steps - 1) / span), loss }));
  lines.push(`Finished ${result.steps} updates in ${result.elapsed_seconds.toFixed(2)} s · ${result.trainable.toLocaleString()} trainable weights`);
  return lines.join("\n");
}

if (typeof enhanceSelect === "function") {
  enhanceSelect($("blueprint-dataset"), { compact: true });
  enhanceSelect($("blueprint-adapter"), { compact: true });
  enhanceSelect($("blueprint-optimizer"), { compact: true });
}

new ResizeObserver(([entry]) => {
  document.querySelector(".workbench").style.setProperty("--dock-height", entry.target.offsetHeight + "px");
}).observe($("blueprint-dock"));

function updateRunButtons() {
  const ready = Boolean($("blueprint-checkpoint").value.trim());
  $("blueprint-train").classList.toggle("accent", !ready);
  $("blueprint-sample").classList.toggle("accent", ready);
  $("blueprint-sample").title = ready ? "Test the trained model" : "Train first or load saved weights in Settings";
}
$("blueprint-checkpoint").addEventListener("input", updateRunButtons);

function toggleSettings(open) {
  $("run-settings").hidden = !open;
  $("blueprint-run-open").setAttribute("aria-expanded", String(open));
}
$("blueprint-run-open").onclick = () => toggleSettings($("run-settings").hidden);

let workspaceDatasets = {};
const datasets = {
  colors: "768 practice colors", color_names: "2,000 named colors", points: "Sphere clouds", volume: "Voxel spheres", image: "Shapes", image_classifier: "Shapes", sequence: "Time series", text: "Sample text",
  graph: "Graphs", sequence_classifier: "Sequences", tabular: "Sample table",
  multimodal: "Image + text", adversarial: "Synthetic", audio: "Sine wave", video: "Moving squares",
  paired: "Choose NPZ", auto: "Automatic",
};
$("dataset-refresh").onclick = async () => {
  const button = $("dataset-refresh");
  button.disabled = true;
  try {
    const schema = await invoke("studio");
    workspaceDatasets = schema.datasets || {};
    const adapter = $("blueprint-adapter").value;
    populateDatasets($("blueprint-dataset").value, false);
    status("Workspace datasets found for this format · " + (workspaceDatasets[adapter]?.length || 0));
  } catch (error) {
    status(String(error).split("\n").at(-1), true);
  } finally {
    button.disabled = false;
  }
};

function populateDatasets(path, remember = true) {
  const adapter = $("blueprint-adapter").value;
  const select = $("blueprint-dataset");
  const key = "telos.datasets." + adapter;
  let recent = JSON.parse(localStorage.getItem(key) || "[]");
  if (path && remember) {
    recent = [path, ...recent.filter(p => p !== path)].slice(0, 8);
    localStorage.setItem(key, JSON.stringify(recent));
  }
  select.replaceChildren(new Option(datasets[adapter] || "Example data", ""));
  for (const p of recent) select.add(new Option(p.split(/[\\/]/).slice(-2).join("/"), p));
  for (const p of workspaceDatasets[adapter] || []) {
    if (!recent.includes(p)) select.add(new Option("Workspace · " + p.split("/").slice(-2).join("/"), p));
  }
  if (path && ![...select.options].some(o => o.value === path)) select.add(new Option("Previous · " + path.split("/").at(-1), path));
  select.value = path || "";
  refreshSelect(select);
  $("blueprint-dataset-browse").hidden = !["points","volume","image","text","tabular","sequence","audio","video","paired"].includes(adapter);
  select.title = {points:"XYZ CSV · groups of 128",volume:"NPY · 16 × 16 × 16",audio:"16-bit PCM WAV",video:"Animated GIF",sequence:"Numeric CSV",paired:"NPZ with input and target_<output> arrays"}[adapter] || "Dataset";
  select.onchange = () => {
    const hint = $("dataset-hint");
    const types = {image:"PNG, JPEG or WebP folder",text:"Plain text file",tabular:"CSV with labels last"};
    hint.textContent = select.value ? select.value.split("/").at(-1) :
      types[adapter] || (select.title === "Dataset" ? "Built-in example" : select.title);
    hint.title = select.value;
    $("dataset-refresh").hidden = $("blueprint-dataset-browse").hidden;
  };
  select.onchange();
}

$("blueprint-image-copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText(generatedPath);
    blueprintRunStatus.textContent = "PNG path copied.";
  } catch {
    blueprintRunStatus.textContent = generatedPath;
  }
};

$("blueprint-color").oninput = () => {
  clearBlueprintPreview();
  blueprintRunStatus.textContent = "Press Run to test this color.";
};

function clearBlueprintPreview() {
  $("output-details").replaceChildren();
  if ($("blueprint-training-result").hidden) {
    $("training-details").replaceChildren();
    $("run-details").open = false;
    $("run-details").hidden = true;
  }
  $("blueprint-image-empty").hidden = false;
  $("blueprint-image").querySelector("canvas").hidden = true;
  $("blueprint-image").querySelector("figcaption").hidden = true;
  const out = $("blueprint-preview-output");
  if (out) {
    out.hidden = true;
    out.replaceChildren();
  }
}

function renderBarGroup(title, labels, values) {
  const wrap = element("div", "", "preview-bars");
  wrap.append(element("strong", title));
  values.forEach((val, idx) => {
    const row = element("div", "", "preview-bar-row");
    const track = element("div", "", "preview-bar-track");
    const fill = element("div", "", "preview-bar-fill");
    fill.style.width = `${Math.max(2, Math.min(100, Math.round(val * 100)))}%`;
    track.append(fill);
    row.append(element("span", labels[idx] ?? `Item ${idx}`), track, element("span", `${Math.round(val * 100)}%`));
    wrap.append(row);
  });
  return wrap;
}

function renderTensorsSummary(tensors) {
  if (!tensors || !Object.keys(tensors).length) return null;
  const lines = Object.entries(tensors).map(([k, v]) => {
    const shape = Array.isArray(v?.shape) ? `[${v.shape.join(" × ")}] ${v.dtype || ""}` : JSON.stringify(v);
    return `${k}: ${shape}`;
  });
  return element("pre", lines.join("\n"), "preview-tensors");
}

function syncAdapterUI() {
  const adapter = $("blueprint-adapter").value;
  populateDatasets();
  $("test-color").hidden = !["colors", "color_names"].includes(adapter);
  const isText = adapter === "text";
  $("blueprint-prompt-label").hidden = !isText;
  $("blueprint-prompt").hidden = !isText;
}
$("blueprint-adapter").addEventListener("change", syncAdapterUI);

const runFields = ["adapter", "optimizer", "updates", "lr", "batch", "dataset", "checkpoint", "prompt", "sampler", "color"];
function captureRunSettings() {
  return Object.fromEntries(runFields.map(key => [key, $("blueprint-" + key).value]));
}

function syncBlueprintRun(saved) {
  runVersion++;
  const blueprint = visibleSource();
  const graphSource = graph;
  const customNodes = graphSource.nodes.filter(node => node.op === "custom");
  const trainCfg = graphSource.training || {};
  $("blueprint-adapter").value = saved?.adapter || trainCfg.adapter || "auto";
  $("blueprint-optimizer").value = trainCfg.optimizer || "adamw";
  $("blueprint-updates").value = trainCfg.steps || 120;
  $("blueprint-lr").value = trainCfg.lr || 0.001;
  $("blueprint-batch").value = trainCfg.batch_size || 8;
  if (typeof refreshSelect === "function") {
    refreshSelect($("blueprint-adapter"));
    refreshSelect($("blueprint-optimizer"));
  }
  syncAdapterUI();

  $("blueprint-checkpoint").value = trainedCheckpoints.get(blueprint.source) ?? "";
  $("blueprint-sampler-label").hidden = blueprint.python || !customNodes.length;
  $("blueprint-sampler").hidden = blueprint.python || !customNodes.length;

  $("blueprint-run-options").open = false;
  $("blueprint-training-result").hidden = true;
  syncPredictions();
  $("blueprint-sampler").value = customNodes.length === 1 ? customNodes[0].id : "";
  if (saved) {
    populateDatasets(saved.dataset, false);
    for (const key of runFields) {
      if (saved[key] == null || (key === "checkpoint" && !saved.checkpoint)) continue;
      $("blueprint-" + key).value = saved[key];
    }
    refreshSelect($("blueprint-optimizer"));
    refreshSelect($("blueprint-dataset"));
    $("blueprint-dataset").onchange();
  } else {
    $("blueprint-prompt").value = "";
    $("blueprint-color").value = $("blueprint-color").defaultValue;
  }
  updateRunButtons();
  clearBlueprintPreview();
  blueprintRunStatus.textContent = "";
  toggleSettings(false);
  refreshRunPreview();
}

for (const [id, folder] of [["blueprint-dataset", true], ["blueprint-checkpoint", false]]) {
  $(id + "-browse").addEventListener("click", async () => {
    try {
      const version = runVersion;
      const path = await invoke("pick_tool_path", { folder: folder && $("blueprint-adapter").value === "image" });
      if (version !== runVersion) return;
      if (path && folder) return populateDatasets(path);
      if (path) { $(id).value = path; updateRunButtons(); }
    } catch (error) {
      blueprintRunStatus.textContent = String(error);
    }
  });
}

function metricTable(entries) {
  const table = element("dl", "", "run-metrics");
  for (const [label, value] of entries) table.append(element("dt",label), element("dd",value));
  return table;
}

// What Train will do, shown in the dock's single status row before the first run.
function blueprintRunPreview() {
  const updates = $("blueprint-updates").valueAsNumber;
  if (!graph || !Number.isFinite(updates)) return "";
  const dataset = $("blueprint-dataset");
  const optimizer = $("blueprint-optimizer");
  // Estimate from the latest finished run of this blueprint; startup time is not included.
  const last = savedRuns.find(run => run.kind === "blueprint" && run.title === graph.name && run.status === "Complete" && run.rate > 0);
  const seconds = last ? updates / last.rate : null;
  return "Train: " + [
    updates.toLocaleString() + " updates",
    dataset.selectedOptions?.[0]?.textContent || dataset.value,
    (optimizer.selectedOptions?.[0]?.textContent || optimizer.value) + ", learning rate " + ($("blueprint-lr").value || "0.001"),
    "batch " + ($("blueprint-batch").value || "8"),
    "CPU",
    seconds == null ? null : seconds < 1 ? "under a second" : "about " + formatDuration(seconds),
  ].filter(Boolean).join(" · ");
}

function refreshRunPreview() {
  if (activeView !== "Blueprints") return;
  const text = blueprintRunPreview();
  if ($("blueprint-run-preview").textContent !== text) $("blueprint-run-preview").textContent = text;
}
// Settings change it at once; the timer catches edits typed into the fields.
setInterval(refreshRunPreview, 800);

// The full chart and details live on the run page; the dock keeps one line so the canvas never jumps.
// What the trained model says about examples it never saw. It stays after an edit, dimmed,
// so a remix can be compared with the model it came from.
let shownPredictions = null;

function renderPredictions(predictions, source) {
  shownPredictions = predictions ? { source, name: graph.name } : null;
  const panel = $("blueprint-predictions");
  panel.hidden = !predictions;
  if (!predictions) return;
  const items = predictions.items;
  const scored = items.filter(item => "truth" in item);
  const right = scored.filter(item => item.guess === item.truth).length;
  const head = element("div", "", "predictions-head");
  head.append(element("strong", predictions.title));
  if (scored.length) head.append(element("span", `${right} of ${scored.length} right`, right === scored.length ? "predictions-score is-all" : "predictions-score"));
  const grid = element("div", "", "predictions-grid is-" + predictions.kind);
  for (const item of items) grid.append(predictionCard(item));
  panel.replaceChildren(head, grid, element("p", "", "predictions-stale"));
  syncPredictions();
}

function predictionCard(item) {
  if ("prompt" in item) {
    const line = element("p", "", "prediction-text");
    line.append(element("strong", item.prompt), document.createTextNode(item.text));
    return line;
  }
  const card = element("figure", "", "prediction" + (item.guess === item.truth ? "" : " is-wrong"));
  if (item.picture) {
    const { width, height, rgb } = item.picture;
    const canvas = element("canvas");
    canvas.width = width;
    canvas.height = height;
    const pixels = new ImageData(width, height);
    for (let i = 0, j = 0; i < rgb.length; i += 3, j += 4) pixels.data.set([rgb[i], rgb[i + 1], rgb[i + 2], 255], j);
    canvas.getContext("2d").putImageData(pixels, 0, 0);
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", "A " + item.truth);
    card.append(canvas);
  } else {
    const swatch = element("span", "", "prediction-swatch");
    swatch.style.background = item.color;
    swatch.title = item.color;
    card.append(swatch);
  }
  const caption = element("figcaption");
  caption.append(withIcon(element("span", item.guess), item.guess === item.truth ? "check" : "x"));
  if (item.guess !== item.truth) caption.append(element("small", "it was " + item.truth));
  caption.title = `Guessed ${item.guess}, ${Math.round(item.confidence * 100)}% sure`;
  card.append(caption);
  return card;
}

function syncPredictions() {
  const panel = $("blueprint-predictions");
  if (!shownPredictions || !graph) return;
  if (graph.name !== shownPredictions.name && panel.hidden === false) {
    // A different model was opened: its predictions would be someone else's.
    shownPredictions = null;
    panel.hidden = true;
    return;
  }
  const stale = visibleSource().source !== shownPredictions.source;
  panel.classList.toggle("is-stale", stale);
  const note = panel.querySelector(".predictions-stale");
  if (note) note.textContent = stale ? "You changed the model. Train to see what your remix learns." : "";
}

function renderTraining(result, record) {
  const summary = $("blueprint-training-result");
  const accuracy = result.metrics?.accuracy;
  const facts = [
    "loss " + result.loss_history[0].toFixed(4) + " → " + result.last_loss.toFixed(4),
    Number.isFinite(accuracy) ? (accuracy * 100).toFixed(1) + "% accuracy" : null,
    result.steps.toLocaleString() + " updates",
    formatDuration(result.elapsed_seconds),
  ].filter(Boolean);
  const line = element("span", facts.join(" · "), "last-run-facts");
  if (Number.isFinite(accuracy)) line.title = "Correct guesses on practice examples. Try new examples to see how well the model generalizes.";
  summary.replaceChildren(element("strong", "Last run"), line);
  if (record) summary.append(button("Open run", () => openRun(record.id), "last-run-open"));
  summary.hidden = false;
}

async function runBlueprintAction(action) {
  if (blueprintBusy) return;
  blueprintBusy = true;
  const buttons = [$("blueprint-train"), $("blueprint-sample")];
  for (const btn of buttons) btn.disabled = true;
  blueprintRunStatus.removeAttribute("title");
  const version = runVersion;
  try {
    const { source, python } = visibleSource();
    if (!python && graph.training?.adapter === "colors" && blocksMode && !jsonEdited) {
      if (!graph.nodes.length || !Object.keys(graph.outputs).length) {
        blueprintRunStatus.textContent = "Connect a block to Return before training.";
        return;
      }
      if (action === "sample" && !$("blueprint-checkpoint").value.trim()) {
        blueprintRunStatus.textContent = "Press Train first so your model can learn from the practice colors.";
        return;
      }
    }
    if (action === "train" && !$("blueprint-updates").reportValidity()) return;
    if (action === "sample" && !$("blueprint-checkpoint").value.trim()) {
      blueprintRunStatus.textContent = "Train a model or choose its checkpoint first.";
      toggleSettings(true);
      $("blueprint-run-options").open = true;
      $("blueprint-checkpoint").focus();
      return;
    }
    const needsPython = python || usesPython(JSON.parse(source));
    if (needsPython && !await invoke("confirm_python")) {
      blueprintRunStatus.textContent = "Python execution cancelled.";
      return;
    }
    if (version !== runVersion || source !== visibleSource().source) return;
    if (action === "train") $("blueprint-training-result").hidden = true;
    clearBlueprintPreview();
    $("blueprint-dock").setAttribute("aria-busy", "true");
    $("blueprint-color").disabled = true;
    blueprintRunStatus.textContent = action === "train" ? "Training from random weights…" : "Running inference from checkpoint…";
    if (action === "train") blueprintRun = {
      name: (graph?.name || "Blueprint") + " training", status: "Running",
      output: "", startedAt: performance.now(), source,
      record: startBlueprintRun(graph?.name || "Blueprint")
    };
    toggleSettings(false);
    const result = await invoke("run_blueprint", {
      request: {
        source,
        trusted_python: needsPython,
        action,
        adapter: $("blueprint-adapter").value,
        optimizer: $("blueprint-optimizer").value,
        lr: Number($("blueprint-lr").value) || 0.001,
        batch_size: Number($("blueprint-batch").value) || 8,
        dataset: $("blueprint-dataset").value.trim(),
        steps: $("blueprint-updates").valueAsNumber,
        checkpoint: $("blueprint-checkpoint").value.trim(),
        sampler_node: $("blueprint-sampler").value.trim(),
        prompt: $("blueprint-prompt").value,
        color: $("blueprint-color").value,
      },
    });

    if (action === "train") {
      trainedCheckpoints.set(source, result.checkpoint);
      if (blueprintRun) {
        Object.assign(blueprintRun, {
          status: "Complete", output: lossLog(result), memory: result.memory, trainable: result.trainable
        });
        finishBlueprintRun(blueprintRun.record, result);
      }
    }
    if (version !== runVersion) return;
    if (source !== visibleSource().source) {
      blueprintRunStatus.textContent = "Graph changed during execution. Results belong to the previous version.";
      return;
    }
    if (action === "train") {
      $("blueprint-checkpoint").value = result.checkpoint;
      renderTraining(result, blueprintRun?.record);
      renderPredictions(result.predictions, source);
      renderGraph();
      blueprintRunStatus.textContent = "";
      return;
    }

    const figure = $("blueprint-image");
    const out = $("blueprint-preview-output");
    $("blueprint-image-empty").hidden = true;

    if (result.kind === "image" || result.rgb) {
      const canvas = figure.querySelector("canvas");
      canvas.width = result.width;
      canvas.height = result.height;
      const context = canvas.getContext("2d");
      const image = context.createImageData(result.width, result.height);
      for (let i = 0; i < result.width * result.height; i++) {
        image.data.set(result.rgb.slice(3 * i, 3 * i + 3), 4 * i);
        image.data[4 * i + 3] = 255;
      }
      context.putImageData(image, 0, 0);
      generatedPath = result.image;
      $("blueprint-image-size").textContent = `${result.width} × ${result.height} · PNG`;
      canvas.hidden = false;
      figure.querySelector("figcaption").hidden = false;
      blueprintRunStatus.textContent = "Generated image saved as PNG.";
      return;
    }

    out.replaceChildren();
    if (result.kind === "color" && result.labels) {
      const names = result.labels.map(name => name[0].toUpperCase() + name.slice(1));
      out.append(renderBarGroup("Model guess · " + names[result.predicted_class], names, result.probabilities),
        element("span", "RGB · " + result.channels.join(" / ")));
    } else if (result.kind === "color") {
      const names = ["Red","Green","Blue"];
      const high = Math.max(...result.channels);
      const actual = names.filter((_,i) => result.channels[i] === high);
      out.append(renderBarGroup("Model guess · " + names[result.predicted_class], names, result.probabilities),
        element("span", "RGB · " + result.channels.join(" / ")),
        element("strong", (actual.length > 1 ? "Tie · " : "Strongest · ") + actual.join(" and ")));
    } else if (["points","volume"].includes(result.kind)) {
      renderGeometry(out, result);
    } else if (result.kind === "audio") {
      function play(samples) {
        const context = new AudioContext();
        const clip = context.createBuffer(1, result.samples.length, result.rate);
        clip.getChannelData(0).set(samples);
        const player = context.createBufferSource();
        player.buffer = clip;
        player.connect(context.destination);
        player.onended = () => context.close();
        player.start();
      };
      const wave = element("canvas");
      wave.width = 400;
      wave.height = 128;
      wave.setAttribute("aria-label", "Denoised waveform");
      const ctx = wave.getContext("2d");
      ctx.fillStyle = getComputedStyle(figure).getPropertyValue("--accent").trim();
      for (let i = 0; i < wave.width; i++) {
        const stride = result.samples.length / wave.width;
        const slice = result.samples.slice(Math.floor(i*stride), Math.ceil((i+1)*stride));
        const top = Math.max(...slice), bottom = Math.min(...slice);
        ctx.fillRect(i, 64 - top * 60, 1, Math.max(1, (top - bottom) * 60));
      }
      const controls = element("div", "", "audio-controls");
      controls.append(withIcon(button("Noisy", () => play(result.noisy)), "play"), withIcon(button("Denoised", () => play(result.samples)), "play"));
      out.append(element("strong", "Training example"), wave, controls);
      $("output-details").append(metricTable([
        ["Mean squared error", result.input_mse.toFixed(4) + " → " + result.output_mse.toFixed(4)],
        ["Clip", (1000 * result.samples.length / result.rate).toFixed(0) + " ms · " + result.rate/1000 + " kHz"],
      ]));
    } else if (result.kind === "text") {
      out.append(element("strong", "Generated text"), element("div", result.text, "preview-text"));
    } else if (result.kind === "probabilities") {
      const title = result.tested_nodes ? `Class probabilities (N=${result.tested_nodes} nodes)` : `Class probabilities (top: #${result.predicted_class})`;
      out.append(renderBarGroup(title, result.probabilities.map((_, i) => `Class ${i}`), result.probabilities));
    } else if (result.kind === "numeric") {
      const title = result.tested_length ? `Predicted values (length ${result.tested_length})` : "Predicted values";
      out.append(element("strong", title), element("div", result.values.join(", "), "preview-text"));
    }
    if (result.routing_utilization) {
      $("output-details").append(renderBarGroup("Expert utilization", result.routing_utilization.map((_, i) => `Expert ${i}`), result.routing_utilization));
    }
    const tensorSummary = renderTensorsSummary(result.tensors);
    if (tensorSummary) $("output-details").append(tensorSummary);
    if ($("output-details").childElementCount) $("run-details").hidden = false;
    out.hidden = !out.childElementCount;
    if (out.hidden) $("blueprint-image-empty").hidden = false;
    blueprintRunStatus.textContent = out.hidden ? "Output tensors available in Run details." : "";
  } catch (error) {
    if (action === "train" && blueprintRun?.status === "Running") {
      Object.assign(blueprintRun, { status: "Failed", output: String(error).trim() });
      finishRunRecord(blueprintRun.record, { status: "Failed", tail: String(error).trim().slice(-4000) });
    }
    if (version !== runVersion) return;
    const detail = String(error).trim();
    const reason = detail.split("\n").at(-1).replace(/^(ValueError|RuntimeError|TypeError):\s*/, "");
    blueprintRunStatus.textContent = reason.length > 220 ? reason.slice(0,217) + "…" : reason;
    if (detail.includes("\n") || reason.length > 220) {
      const trace = element("pre", detail, "preview-tensors");
      trace.style.userSelect = "text";
      $("output-details").replaceChildren(trace);
      $("run-details").hidden = false;
      $("run-details").open = false;
      blueprintRunStatus.textContent += " See Run details.";
    }
  } finally {
    $("blueprint-dock").removeAttribute("aria-busy");
    $("blueprint-color").disabled = false;
    updateRunButtons();
    blueprintBusy = false;
    for (const btn of buttons) btn.disabled = false;
  }
}

$("blueprint-train").onclick = () => runBlueprintAction("train");
$("blueprint-sample").onclick = () => runBlueprintAction("sample");

function renderGeometry(out, result) {
  const canvas = element("canvas");
  canvas.width = canvas.height = 320;
  const ctx = canvas.getContext("2d");
  const control = element("input");
  control.type = "range";
  control.min = 0;
  control.max = result.points ? 360 : result.slices.length - 1;
  control.value = result.points ? 0 : Math.floor(result.slices.length / 2);
  control.setAttribute("aria-label", result.points ? "Rotate point cloud" : "Volume slice");
  const title = element("strong");
  out.append(title, canvas, control);
  control.oninput = () => {
    const i = control.valueAsNumber;
    ctx.clearRect(0,0,320,320);
    if (result.points) {
      title.textContent = result.points.length + " points · " + i + "°";
      const angle = i * Math.PI / 180;
      ctx.fillStyle = getComputedStyle(out).getPropertyValue("--accent").trim();
      for (const [x,y,z] of result.points) {
        const px = x*Math.cos(angle) + z*Math.sin(angle);
        ctx.beginPath();
        ctx.arc(160+px*128,160-y*128,3,0,2*Math.PI);
        ctx.fill();
      }
    } else {
      title.textContent = "Slice " + (i+1) + " of " + result.slices.length;
      const slice = result.slices[i];
      const w = 320/slice[0].length, h = 320/slice.length;
      slice.forEach((row,y) => row.forEach((v,x) => {
        ctx.fillStyle = "rgb(" + [v,v,v].join(",") + ")";
        ctx.fillRect(x*w,y*h,w,h);
      }));
    }
  };
  control.oninput();
}

const $ = id => document.getElementById(id);
const invoke = (name, args) => window.__TAURI__.core.invoke(name, args);
const clone = value => structuredClone(value);
let catalog, templates, graph, selected, lastReport;
let zoom = 1;
let generation = 0;
let pickingSource;
const sizes = { width: 210, height: 75 };
const coordinates = [[35, 125], [35, 223], [35, 321], [278, 321], [278, 419]];
const pythonStarter = `import torch
from torch import nn

INPUTS = {"features": {"shape": [2, 64], "dtype": "float32"}}


class ResidualModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.expand = nn.Linear(64, 128)
        self.compress = nn.Linear(128, 64)
        self.head = nn.Linear(64, 10)

    def forward(self, features):
        hidden = features + self.compress(torch.nn.functional.gelu(self.expand(features)))
        return {"logits": self.head(hidden), "representation": hidden}


def build_model():
    return ResidualModel()
`;
const drafts = { json: "", python: pythonStarter };
let language = "json";

function element(tag, text, classes) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (classes) item.className = classes;
  return item;
}

function button(text, fn, classes) {
  const item = element("button", text, classes);
  item.type = "button";
  item.addEventListener("click", fn);
  return item;
}

function status(message, failed = false) {
  $("status").textContent = message;
  $("status").classList.toggle("failed", failed);
}

function positions() {
  graph.layout ??= {};
  const placements = {};
  Object.keys(graph.inputs).forEach((id, index) => {
    placements[id] = graph.layout[id] ?? [35 + index * 245, 27];
  });
  graph.nodes.forEach((node, index) => {
    placements[node.id] = graph.layout[node.id] ?? coordinates[index] ?? [278, 419 + (index - 4) * 98];
  });
  const bottom = Math.max(125, ...Object.values(placements).map(([, y]) => y)) + 98;
  placements["$outputs"] = graph.layout["$outputs"] ?? [278, bottom];
  return placements;
}

function formatTensor(value) {
  if (!value) return "";
  if (Array.isArray(value)) return value.map(formatTensor).join(" · ");
  return value.shape ? `[${value.shape.join(" × ")}]` : value.type || "";
}

function connections() {
  const internal = graph.nodes.flatMap(node => node.inputs.filter(Boolean).map(input => [input.split(":")[0], node.id]));
  return [...internal, ...Object.values(graph.outputs).filter(Boolean).map(ref => [ref.split(":")[0], "$outputs"])];
}

function drawWires(placements, bounds) {
  const canvas = $("wires");
  const resolution = window.devicePixelRatio || 1;
  canvas.width = bounds.width * resolution;
  canvas.height = bounds.height * resolution;
  canvas.style.width = `${bounds.width}px`;
  canvas.style.height = `${bounds.height}px`;
  const context = canvas.getContext("2d");
  context.scale(resolution, resolution);
  context.strokeStyle = "#7891c2";
  context.lineWidth = 1.5;
  context.fillStyle = "#7891c2";
  for (const [from, to] of connections()) {
    if (!placements[from] || !placements[to]) continue;
    const [xa, ya] = placements[from], [xb, yb] = placements[to];
    const side = xb > xa + sizes.width;
    const x1 = side ? xa + sizes.width : xa + sizes.width / 2;
    const y1 = side ? ya + sizes.height / 2 : ya + sizes.height;
    const x2 = side ? xb : xb + sizes.width / 2;
    const y2 = side ? yb + sizes.height / 2 : yb;
    context.beginPath();
    context.moveTo(x1, y1);
    if (side) {
      const mid = (x1 + x2) / 2;
      context.bezierCurveTo(mid, y1, mid, y2, x2, y2);
    } else {
      const mid = (y1 + y2) / 2;
      context.bezierCurveTo(x1, mid, x2, mid, x2, y2);
    }
    context.stroke();
    context.beginPath();
    context.arc(x1, y1, 3, 0, Math.PI * 2);
    context.arc(x2, y2, 3, 0, Math.PI * 2);
    context.fill();
  }
}

function renderGraph(fit = false) {
  if (!graph || $("graph-view").hidden) return;
  const placements = positions();
  const bounds = {
    width: Math.max(530, ...Object.values(placements).map(([x]) => x + sizes.width + 28)),
    height: Math.max(430, ...Object.values(placements).map(([, y]) => y + sizes.height + 26)),
  };
  if (fit) {
    zoom = Math.min(1, $("graph-view").clientWidth / bounds.width, $("graph-view").clientHeight / bounds.height);
  }
  const board = $("board");
  board.style.width = `${bounds.width}px`;
  board.style.height = `${bounds.height}px`;
  board.style.transform = `scale(${zoom || 1})`;
  const cards = [
    ...Object.entries(graph.inputs).map(([id, input]) => [id, "Input tensor", id, formatTensor(input)]),
    ...graph.nodes.map(node => [node.id, catalog[node.op]?.label || node.op, node.id, formatTensor(lastReport?.nodes[node.id])]),
    ["$outputs", "Outputs", "Model outputs", Object.keys(graph.outputs).join(" · ")],
  ];
  $("nodes").replaceChildren(...cards.map(([id, type, title, shape]) => {
    const item = button("", () => {
      if (pickingSource && id !== "$outputs") {
        pickingSource(id);
        pickingSource = undefined;
        $("graph-view").classList.remove("wiring");
        changed();
        renderInspector();
        status(`Connected ${id}`);
      } else select(id);
    }, `node ${selected === id ? "selected" : ""} ${graph.inputs[id] || id === "$outputs" ? "io" : ""}`);
    item.dataset.id = id;
    item.setAttribute("aria-label", `${type} ${title}`);
    item.append(element("span", type, "type"), element("strong", title), element("small", shape));
    const [x, y] = placements[id];
    item.style.left = `${x}px`;
    item.style.top = `${y}px`;
    item.addEventListener("pointerdown", event => {
      if (event.button !== 0 || pickingSource) return;
      let dragging = false;
      const [startX, startY] = [event.clientX, event.clientY];
      item.setPointerCapture(event.pointerId);
      item.onpointermove = move => {
        const [dx, dy] = [(move.clientX - startX) / zoom, (move.clientY - startY) / zoom];
        if (!dragging && Math.hypot(dx, dy) < 4) return;
        dragging = true;
        const next = [Math.max(8, x + dx), Math.max(8, y + dy)];
        graph.layout[id] = placements[id] = next;
        item.style.left = `${next[0]}px`;
        item.style.top = `${next[1]}px`;
        drawWires(placements, bounds);
      };
      item.onpointerup = () => {
        item.onpointermove = null;
        if (dragging) setTimeout(() => renderGraph(), 0);
      };
      item.onpointercancel = () => { item.onpointermove = null; };
    });
    return item;
  }));
  drawWires(placements, bounds);
}

function select(id) {
  selected = id;
  renderGraph();
  renderInspector();
}

function field(label, value, onChange, choices) {
  const row = element("label", label, "input-row");
  const input = element(choices ? "select" : "input");
  if (choices) for (const choice of choices) {
    const option = element("option", choice || "Select a source");
    option.value = choice;
    input.append(option);
  }
  input.value = value;
  input.addEventListener("change", () => {
    try {
      onChange(input.value);
      changed();
    } catch (error) { status(String(error), true); }
  });
  row.append(input);
  return row;
}

function pickSource(apply) {
  pickingSource = apply;
  $("graph-view").classList.add("wiring");
  status("Click a source tensor or operator to connect it. Esc cancels.");
}

function inputRefs(exclude) {
  return ["", ...Object.keys(graph.inputs), ...graph.nodes.filter(node => node.id !== exclude).flatMap(node =>
    node.op === "gru" ? [node.id, `${node.id}:0`, `${node.id}:1`] : [node.id])];
}

function renderInspector() {
  const body = $("inspector-body");
  body.replaceChildren();
  const node = graph?.nodes.find(node => node.id === selected);
  const input = graph?.inputs[selected];
  $("kind").textContent = node ? node.op : input ? "input" : selected === "$outputs" ? "output" : "";
  if (node) {
    const spec = catalog[node.op];
    body.append(element("h3", node.id), element("div", "Connections", "subhead"));
    node.inputs.forEach((ref, index) => {
      const choices = inputRefs(node.id);
      if (ref && !choices.includes(ref)) choices.push(ref);
      const connection = field(spec?.ports[index] ?? `Input ${index + 1}`, ref, value => { node.inputs[index] = value; }, choices);
      connection.append(button("Pick on graph", () => pickSource(id => { node.inputs[index] = id; }), "pick"));
      body.append(connection);
    });
    if (node.op === "custom") {
      body.append(button("+ Input port", () => { node.inputs.push(""); changed(); renderInspector(); }));
    }
    const params = { ...spec?.defaults, ...node.params };
    if (Object.keys(params).length) body.append(element("div", "Parameters", "subhead"));
    for (const [name, value] of Object.entries(params)) {
      body.append(field(name.replaceAll("_", " "), typeof value === "string" ? value : JSON.stringify(value), raw => {
        node.params[name] = typeof value === "string" ? raw : JSON.parse(raw);
      }));
    }
    if (node.op === "custom") {
      body.append(field("Extra parameters (JSON)", JSON.stringify(node.params), value => {
        const params = JSON.parse(value);
        if (!params || Array.isArray(params) || typeof params !== "object") throw Error("Use a JSON object.");
        node.params = params;
      }));
    }
    body.append(button("Remove operator", () => remove(selected), "danger"));
  } else if (input) {
    body.append(element("h3", selected),
      field("Shape", JSON.stringify(input.shape), value => { input.shape = JSON.parse(value); }),
      field("Dtype", input.dtype, value => { input.dtype = value; }, ["float32", "float64", "int64"]),
      button("Remove input", () => remove(selected), "danger"));
  } else if (selected === "$outputs") {
    body.append(element("h3", "Model outputs"));
    for (const [name, ref] of Object.entries(graph.outputs)) {
      const choices = inputRefs();
      if (ref && !choices.includes(ref)) choices.push(ref);
      body.append(field(name, ref, value => { graph.outputs[name] = value; }, choices));
      body.append(button(`Remove ${name}`, () => { delete graph.outputs[name]; changed(); renderInspector(); }, "danger"));
    }
    body.append(button("+ Output tensor", () => {
      const id = nextId("output", Object.keys(graph.outputs));
      graph.outputs[id] = inputRefs().at(-1) || "";
      changed();
      renderInspector();
    }));
  } else {
    body.append(element("p", "Select a tensor or operator to edit it."));
  }
}

function changed() {
  generation++;
  lastReport = undefined;
  $("results").hidden = true;
  const count = (length, noun) => `${length} ${noun}${length === 1 ? "" : "s"}`;
  $("meta").textContent = [
    count(graph.nodes.length, "operator"), count(Object.keys(graph.inputs).length, "input"),
    count(Object.keys(graph.outputs).length, "output"),
  ].join(" · ");
  renderGraph();
}

function nextId(prefix, occupied) {
  let candidate = prefix;
  let index = 2;
  while (occupied.includes(candidate)) candidate = `${prefix}_${index++}`;
  return candidate;
}

function createNode(op) {
  const id = nextId(op, [...Object.keys(graph.inputs), ...graph.nodes.map(node => node.id)]);
  const from = selected && selected !== "$outputs" ? selected : graph.nodes.at(-1)?.id || Object.keys(graph.inputs)[0] || "";
  graph.nodes.push({ id, op, inputs: catalog[op].ports.map((_, index) => index ? "" : from), params: clone(catalog[op].defaults) });
  selected = id;
  changed();
  renderInspector();
}

function remove(id) {
  graph.nodes = graph.nodes.filter(node => node.id !== id);
  delete graph.inputs[id];
  delete graph.layout[id];
  for (const node of graph.nodes) node.inputs = node.inputs.map(ref => ref.split(":")[0] === id ? "" : ref);
  for (const name of Object.keys(graph.outputs)) {
    if (graph.outputs[name].split(":")[0] === id) graph.outputs[name] = "";
  }
  selected = undefined;
  changed();
  renderInspector();
}

function renderLibrary() {
  const query = $("filter").value.toLowerCase();
  $("operators").replaceChildren(...Object.entries(catalog).filter(([key, spec]) =>
    `${key} ${spec.label}`.toLowerCase().includes(query)).map(([key, spec]) => {
    const item = button("", () => createNode(key), "operator");
    item.append(element("span", key.slice(0, 2)), element("strong", spec.label));
    return item;
  }));
}

function setGraph(value) {
  if (!value || value.version !== 1 || !value.inputs || !Array.isArray(value.nodes) || !value.outputs) {
    throw Error("This file is not a version 1 architecture graph.");
  }
  graph = clone(value);
  $("name").value = graph.name || "Untitled architecture";
  selected = graph.nodes[0]?.id || Object.keys(graph.inputs)[0];
  changed();
  renderInspector();
  renderGraph(true);
}

function showCode(show, clearJson = true) {
  if (show && clearJson) {
    drafts.json = JSON.stringify(graph, null, 2);
    if (language === "json") $("source").value = drafts.json;
  }
  $("graph-view").hidden = show;
  $("code-view").hidden = !show;
  $("fit").hidden = show;
  $("graph-tab").classList.toggle("active", !show);
  $("code-tab").classList.toggle("active", show);
  $("graph-tab").setAttribute("aria-pressed", String(!show));
  $("code-tab").setAttribute("aria-pressed", String(show));
  if (!show) renderGraph(true);
}

function showLanguage(value) {
  language = value;
  $("language").value = value;
  $("source").value = drafts[value];
  $("apply").hidden = value === "python";
}

function renderReport(report) {
  lastReport = report;
  $("results").hidden = false;
  const list = element("dl");
  list.append(element("dt", "Parameters"), element("dd", report.parameters.toLocaleString()));
  if (report.outputs.shape || Array.isArray(report.outputs)) {
    list.append(element("dt", "Output"), element("dd", formatTensor(report.outputs)));
  } else {
    for (const [name, value] of Object.entries(report.outputs)) {
      list.append(element("dt", name), element("dd", formatTensor(value)));
    }
  }
  $("result-body").replaceChildren(list);
  renderGraph();
}

function installHandlers() {
  $("template").addEventListener("change", event => setGraph(templates[event.target.value]));
  $("new").onclick = () => setGraph({ version: 1, name: "Untitled architecture", inputs: { features: { shape: [2, 64], dtype: "float32" } }, nodes: [], outputs: {} });
  $("filter").addEventListener("input", renderLibrary);
  $("add-input").onclick = () => {
    selected = nextId("input", [...Object.keys(graph.inputs), ...graph.nodes.map(node => node.id)]);
    graph.inputs[selected] = { shape: [2, 64], dtype: "float32" };
    changed();
    renderInspector();
  };
  $("name").addEventListener("input", event => { graph.name = event.target.value; });
  $("fit").onclick = () => renderGraph(true);
  $("code-tab").onclick = () => { if ($("code-view").hidden) showCode(true); };
  $("graph-tab").onclick = () => showCode(false);
  $("language").addEventListener("change", event => showLanguage(event.target.value));
  $("source").addEventListener("input", event => { drafts[language] = event.target.value; });
  $("apply").onclick = () => {
    try { setGraph(JSON.parse($("source").value)); showCode(false); status("Applied architecture graph"); }
    catch (error) { status(String(error), true); }
  };
  $("open").onclick = async () => {
    try {
      const file = await invoke("open_blueprint");
      if (!file) return;
      if (file.python) {
        drafts.python = file.source;
        showLanguage("python");
        showCode(true, false);
      } else {
        setGraph(JSON.parse(file.source));
        showCode(false);
      }
      status(`Opened ${file.name}`);
    } catch (error) { status(String(error), true); }
  };
  $("save").onclick = async () => {
    const code = !$("code-view").hidden;
    try {
      if (await invoke("save_blueprint", { source: code ? $("source").value : JSON.stringify(graph, null, 2), python: code && language === "python" })) {
        status("Architecture saved");
      }
    } catch (error) { status(String(error), true); }
  };
  $("preview").onclick = async () => {
    const code = !$("code-view").hidden;
    const source = code ? $("source").value : JSON.stringify(graph);
    const trusted = code && language === "python" || /"op"\s*:\s*"custom"/.test(source);
    if (trusted && !await invoke("confirm_python")) return;
    const request = generation;
    $("preview").disabled = true;
    status("Building operators and running example tensors…");
    try {
      const report = await invoke("inspect", { source, trusted });
      if (generation === request) {
        renderReport(report);
        status("Forward pass completed");
      }
    } catch (error) { status(String(error), true); }
    finally { $("preview").disabled = false; }
  };
  window.addEventListener("resize", () => renderGraph(true));
  window.addEventListener("keydown", event => {
    if (event.key === "Escape" && pickingSource) {
      pickingSource = undefined;
      $("graph-view").classList.remove("wiring");
      status("Connection cancelled");
    }
  });
}

async function init() {
  try {
    const schema = await invoke("studio");
    catalog = schema.operators;
    templates = schema.examples;
    for (const [key, blueprint] of Object.entries(templates)) {
      const option = element("option", blueprint.name);
      option.value = key;
      $("template").append(option);
    }
    installHandlers();
    renderLibrary();
    setGraph(templates.residual);
    installDesktopTools(schema.tools);
    status("Ready");
  } catch (error) { status(String(error), true); $("task-description").textContent = String(error); }
}

window.addEventListener("DOMContentLoaded", init, { once: true });

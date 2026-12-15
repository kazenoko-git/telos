const $ = id => document.getElementById(id);
const invoke = (name, args) => window.__TAURI__.core.invoke(name, args);
const clone = value => structuredClone(value);
let catalog, templates, graph, selected, lastReport;
let zoom = 1;
let generation = 0;
let pickingSource;
let pendingPreview;
let undoHistory = [];
let redoHistory = [];
let undoButton, redoButton, zoomReadout, historyControls;
let templateKey = "residual";
const historyLimit = 50;
const sizes = { width: 210, height: 75 };
const coordinates = [[35, 125], [35, 223], [35, 321], [278, 321], [278, 419]];
const opGlyphs = {
  linear: "Wx", gelu: "Φ", relu: "⌞", layer_norm: "σ", embedding: "E",
  conv2d: "⊛", max_pool2d: "⊞", flatten: "≡", reshape: "⤢", attention: "QK",
  gru: "↻", dropout: "⋯", add: "+", concat: "∥", custom: "{}",
};
const quickOpOrder = ["linear", "gelu", "layer_norm", "attention", "add", "concat"];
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
let jsonEdited = false;

// Panel disclosure state (preserved across tab switches and resizes)
let libraryOpen = false;
let libraryPinned = false;
let inspectorOpen = false;
let inspectorPinned = false;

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

function researchIsOpen() {
  const panel = $("research-view");
  return Boolean(panel && !panel.hidden);
}

function availableBlueprintWidth() {
  const view = $("blueprints-view");
  if (!view || view.hidden) return window.innerWidth - (researchIsOpen() ? 336 : 0);
  return view.clientWidth || (window.innerWidth - (researchIsOpen() ? 336 : 0));
}

function canPinLibrary() {
  // Keep canvas >= 50% of window width (at least 600px at 1200px)
  const minCanvas = Math.max(520, window.innerWidth * 0.5);
  const inspWidth = (inspectorOpen && inspectorPinned) ? 256 : 0;
  return availableBlueprintWidth() - 208 - inspWidth >= minCanvas;
}

function canPinInspector() {
  const minCanvas = Math.max(520, window.innerWidth * 0.5);
  const libWidth = (libraryOpen && libraryPinned) ? 208 : 50;
  return availableBlueprintWidth() - libWidth - 256 >= minCanvas;
}

function syncBlueprintPanels() {
  const root = $("blueprints-view");
  if (!root) return;
  const libDocked = libraryOpen && libraryPinned && canPinLibrary();
  const inspDocked = inspectorOpen && inspectorPinned && canPinInspector();

  const lib = $("operator-library");
  const insp = $("inspector-panel");
  if (lib) {
    lib.hidden = !libraryOpen;
    lib.classList.toggle("is-docked", libDocked);
    lib.classList.toggle("is-popover", libraryOpen && !libDocked);
  }
  if (insp) {
    insp.hidden = !inspectorOpen;
    insp.classList.toggle("is-docked", inspDocked);
    insp.classList.toggle("is-overlay", inspectorOpen && !inspDocked);
  }

  root.classList.toggle("has-docked-library", libDocked);
  root.classList.toggle("has-docked-inspector", inspDocked);

  $("operators-toggle")?.setAttribute("aria-expanded", String(libraryOpen));
  $("inspector-toggle")?.setAttribute("aria-expanded", String(inspectorOpen));

  for (const pinBtn of [$("library-pin"), $("library-pin-inline")]) {
    if (!pinBtn) continue;
    pinBtn.setAttribute("aria-pressed", String(libraryPinned));
    pinBtn.classList.toggle("is-pinned", libraryPinned);
    pinBtn.title = libraryPinned ? "Unpin operator library" : (canPinLibrary() ? "Pin operator library" : "Pin library (opens as overlay when space is tight)");
  }
  const inspPin = $("inspector-pin");
  if (inspPin) {
    inspPin.setAttribute("aria-pressed", String(inspectorPinned));
    inspPin.classList.toggle("is-pinned", inspectorPinned);
    inspPin.title = inspectorPinned ? "Unpin inspector" : (canPinInspector() ? "Pin inspector" : "Pin inspector (opens as overlay when space is tight)");
  }
  updateInspectorToggleLabel();
}

function updateInspectorToggleLabel() {
  const btn = $("inspector-toggle");
  if (!btn) return;
  const label = selected === "$outputs" ? "outputs" : selected;
  btn.textContent = label ? `Inspector · ${label}` : "Inspector";
  btn.classList.toggle("active", inspectorOpen);
}

function setLibraryOpen(open, { focusFilter = false } = {}) {
  libraryOpen = open;
  syncBlueprintPanels();
  if (open && focusFilter) {
    $("filter")?.focus();
    $("filter")?.select();
  }
}

function setInspectorOpen(open) {
  inspectorOpen = open;
  syncBlueprintPanels();
}

function toggleBlueprintMenu(force) {
  const menu = $("blueprint-menu");
  const btn = $("blueprint-menu-toggle");
  if (!menu || !btn) return;
  const next = force !== undefined ? force : menu.hidden;
  menu.hidden = !next;
  btn.setAttribute("aria-expanded", String(next));
  if (next) {
    const first = menu.querySelector("button:not([hidden]):not(:disabled)");
    first?.focus();
  }
}

function positions() {
  const place = (id, fallback) => Object.hasOwn(graph.layout, id) ? graph.layout[id] : fallback;
  const placements = Object.create(null);
  Object.keys(graph.inputs).forEach((id, index) => {
    placements[id] = place(id, [35 + index * 245, 27]);
  });
  graph.nodes.forEach((node, index) => {
    placements[node.id] = place(node.id, coordinates[index] ?? [278, 419 + (index - 4) * 98]);
  });
  const bottom = Math.max(125, ...Object.values(placements).map(([, y]) => y)) + 98;
  placements["$outputs"] = place("$outputs", [278, bottom]);
  return placements;
}

function formatTensor(value) {
  if (!value) return "";
  if (Array.isArray(value)) return value.map(formatTensor).join(" · ");
  return Array.isArray(value.shape) ? `[${value.shape.join(" × ")}]` : value.type || "";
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
  context.strokeStyle = getComputedStyle(canvas).color;
  context.lineWidth = 1.65;
  context.fillStyle = context.strokeStyle;
  for (const [from, to] of connections()) {
    if (!placements[from] || !placements[to]) continue;
    const [xa, ya] = placements[from], [xb, yb] = placements[to];
    const side = xb > xa + sizes.width + 8;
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
    context.arc(x1, y1, 3.2, 0, Math.PI * 2);
    context.arc(x2, y2, 3.2, 0, Math.PI * 2);
    context.fill();
  }
}

function updateZoomReadout() {
  if (zoomReadout) zoomReadout.textContent = `${Math.round((zoom || 1) * 100)}%`;
}

function setZoom(nextZoom) {
  const clamped = Math.max(0.45, Math.min(1.5, Number(nextZoom) || 1));
  zoom = Math.round(clamped * 100) / 100;
  renderGraph(false);
}

function renderGraph(fit = false) {
  const view = $("graph-view");
  if (!graph || view.hidden || $("blueprints-view").hidden) return;
  const placements = positions();
  const bounds = {
    width: Math.max(530, ...Object.values(placements).map(([x]) => x + sizes.width + 36)),
    height: Math.max(430, ...Object.values(placements).map(([, y]) => y + sizes.height + 64)),
  };
  if (fit) {
    const padX = 24, padY = 24;
    const availW = Math.max(200, view.clientWidth - padX);
    const availH = Math.max(200, view.clientHeight - padY);
    zoom = Math.max(0.5, Math.min(1, availW / bounds.width, availH / bounds.height)) || 1;
    view.scrollTo(0, 0);
  }
  updateZoomReadout();
  const board = $("board");
  board.style.width = `${bounds.width}px`;
  board.style.height = `${bounds.height}px`;
  board.style.transform = `scale(${zoom || 1})`;
  const cards = [
    ...Object.entries(graph.inputs).map(([id, input]) => [id, "Input tensor", id, formatTensor(input)]),
    ...graph.nodes.map(node => [node.id, catalog[node.op]?.label || node.op, node.id,
      formatTensor(Object.hasOwn(lastReport?.nodes || {}, node.id) ? lastReport.nodes[node.id] : undefined)]),
    ["$outputs", "Outputs", "Model outputs", Object.keys(graph.outputs).join(" · ")],
  ];
  const focused = document.activeElement?.classList.contains("node") && document.activeElement.dataset.id;
  const items = cards.map(([id, type, title, shape]) => {
    const item = button("", () => {
      if (pickingSource) {
        if (!pickingSource.choices.has(id)) {
          status(`${title} cannot connect to this port. Choose another source.`, true);
          return;
        }
        const { apply } = pickingSource;
        cancelSourcePick();
        editGraph(() => apply(id), true);
        status(`Connected ${id}`);
      } else {
        const wasSelected = selected === id;
        select(id);
        if (wasSelected && !inspectorOpen) setInspectorOpen(true);
      }
    }, `node ${selected === id ? "selected" : ""} ${Object.hasOwn(graph.inputs, id) || id === "$outputs" ? "io" : ""}`);
    item.dataset.id = id;
    item.setAttribute("aria-label", `${type} ${title}`);
    item.setAttribute("aria-pressed", String(selected === id));
    item.append(element("span", type, "type"), element("strong", title), element("small", shape));
    const [x, y] = placements[id];
    item.style.left = `${x}px`;
    item.style.top = `${y}px`;
    item.addEventListener("dblclick", () => {
      select(id);
      setInspectorOpen(true);
    });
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
        placements[id] = next;
        item.style.left = `${next[0]}px`;
        item.style.top = `${next[1]}px`;
        drawWires(placements, bounds);
      };
      item.onpointerup = () => {
        item.onpointermove = null;
        if (dragging) editGraph(() => { graph.layout = { ...graph.layout, [id]: placements[id] }; });
      };
      item.onpointercancel = () => {
        item.onpointermove = null;
        if (dragging) renderGraph();
      };
    });
    return item;
  });
  $("nodes").replaceChildren(...items);
  if (focused) items.find(item => item.dataset.id === focused)?.focus({ preventScroll: true });
  drawWires(placements, bounds);
}

function select(id) {
  selected = id;
  updateInspectorToggleLabel();
  renderGraph();
  renderInspector();
}

function field(label, value, onChange, choices) {
  const row = element("label", label, "input-row");
  const input = element(choices ? "select" : "input");
  if (choices) {
    input.setAttribute("aria-label", label);
    for (const choice of choices) {
      const option = element("option", choice || "Select a source");
      option.value = choice;
      input.append(option);
    }
  }
  input.value = value;
  let current = value;
  input.addEventListener("change", () => {
    try {
      editGraph(() => onChange(input.value));
      current = input.value;
    } catch (error) {
      input.value = current;
      if (choices) refreshSelect(input);
      status(String(error), true);
    }
  });
  row.append(input);
  if (choices && typeof enhanceSelect === "function") enhanceSelect(input, { compact: true });
  return row;
}

function pickSource(choices, apply) {
  pickingSource = { choices: new Set(choices), apply };
  $("graph-view").classList.add("wiring");
  status("Click a source tensor or operator to connect it. Esc cancels.");
}

function cancelSourcePick() {
  pickingSource = undefined;
  $("graph-view").classList.remove("wiring");
}

function inputRefs(exclude) {
  const dependents = new Map();
  for (const node of graph.nodes) {
    for (const ref of node.inputs) {
      const source = ref.split(":")[0];
      if (!dependents.has(source)) dependents.set(source, []);
      dependents.get(source).push(node.id);
    }
  }
  const blocked = new Set();
  const pending = exclude ? [exclude] : [];
  while (pending.length) {
    const id = pending.pop();
    if (blocked.has(id)) continue;
    blocked.add(id);
    pending.push(...(dependents.get(id) || []));
  }
  return ["", ...Object.keys(graph.inputs), ...graph.nodes.filter(node => !blocked.has(node.id)).flatMap(node =>
    [node.id, ...(node.op === "gru" ? ["0", "1"] : node.output_ports ?? [])
      .map(port => `${node.id}:${port}`)])];
}

function renderInspector() {
  const body = $("inspector-body");
  body.replaceChildren();
  const node = graph?.nodes.find(node => node.id === selected);
  const input = Object.hasOwn(graph?.inputs || {}, selected) ? graph.inputs[selected] : undefined;
  $("kind").textContent = node ? node.op : input ? "input" : selected === "$outputs" ? "output" : "";
  if (node) {
    const spec = Object.hasOwn(catalog, node.op) ? catalog[node.op] : undefined;
    body.append(element("h3", node.id), element("div", "Connections", "subhead"));
    node.inputs.forEach((ref, index) => {
      const choices = inputRefs(node.id);
      body.append(field(spec?.ports[index] ?? `Input ${index + 1}`, ref, value => {
        node.inputs[index] = value;
        renderInspector();
      }, ref && !choices.includes(ref) ? [...choices, ref] : choices));
      body.append(button("Pick on graph", () => pickSource(choices, id => { node.inputs[index] = id; }), "pick"));
    });
    if (node.op === "custom") {
      body.append(button("+ Input port", () => editGraph(() => { node.inputs.push(""); }, true)));
      if (node.inputs.length) {
        body.append(button("Remove last input", () => editGraph(() => { node.inputs.pop(); }, true)));
      }
      body.append(field("Output ports (JSON)", JSON.stringify(node.output_ports ?? []), raw => {
        const ports = JSON.parse(raw);
        if (!Array.isArray(ports) || !ports.every(port => typeof port === "string" &&
          /^(?:[a-zA-Z_]\w*|\d+)$/.test(port)) || new Set(ports).size !== ports.length) {
          throw Error('Enter unique output keys or indices, such as ["loss", "0"].');
        }
        node.output_ports = ports;
      }));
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
        renderInspector();
      }));
    }
    body.append(button("Remove operator", () => remove(selected), "danger"));
  } else if (input) {
    body.append(element("h3", selected),
      field("Shape", JSON.stringify(input.shape), value => {
        const shape = JSON.parse(value);
        if (!Array.isArray(shape) || !shape.length || !shape.every(size => Number.isInteger(size) && size > 0)) {
          throw Error("Use a list of positive dimensions, such as [2, 64].");
        }
        input.shape = shape;
      }),
      field("Dtype", input.dtype, value => { input.dtype = value; }, ["float32", "float64", "int64"]),
      button("Remove input", () => remove(selected), "danger"));
  } else if (selected === "$outputs") {
    body.append(element("h3", "Model outputs"));
    for (const [name, ref] of Object.entries(graph.outputs)) {
      const choices = inputRefs();
      if (ref && !choices.includes(ref)) choices.push(ref);
      body.append(field(name, ref, value => { graph.outputs[name] = value; }, choices));
      body.append(button("Pick on graph", () => pickSource(choices, id => { graph.outputs[name] = id; }), "pick"));
      body.append(button(`Remove ${name}`, () => editGraph(() => { delete graph.outputs[name]; }, true), "danger"));
    }
    body.append(button("+ Output tensor", () => editGraph(() => {
      const id = nextId("output", Object.keys(graph.outputs));
      graph.outputs[id] = inputRefs().at(-1) || "";
    }, true)));
  } else {
    body.append(element("p", "Select a tensor or operator on the canvas to inspect and edit it."));
  }
  updateInspectorToggleLabel();
}

function cancelPendingPreview() {
  generation++;
  if (!pendingPreview) return;
  pendingPreview = undefined;
  $("preview").disabled = false;
  status("Ready");
}

function clearPreview() {
  cancelPendingPreview();
  if (lastReport) status("Ready");
  lastReport = undefined;
  $("results").hidden = true;
}

function syncGraphDraft() {
  if (jsonEdited) return;
  drafts.json = JSON.stringify(graph, null, 2);
  if (language === "json") $("source").value = drafts.json;
  $("apply").textContent = "Apply graph";
}

function changed() {
  clearPreview();
  syncGraphDraft();
  const count = (length, noun) => `${length} ${noun}${length === 1 ? "" : "s"}`;
  $("meta").textContent = [
    count(graph.nodes.length, "operator"), count(Object.keys(graph.inputs).length, "input"),
    count(Object.keys(graph.outputs).length, "output"),
  ].join(" · ");
  renderGraph();
}

function graphSnapshot() {
  return { graph: clone(graph), selected, templateKey };
}

function editGraph(apply, refreshInspector = false) {
  const before = graphSnapshot();
  apply();
  if (JSON.stringify(graph) === JSON.stringify(before.graph)) {
    if (selected !== before.selected) renderGraph();
    if (refreshInspector) renderInspector();
    return;
  }
  undoHistory.push(before);
  if (undoHistory.length > historyLimit) undoHistory.shift();
  redoHistory.length = 0;
  cancelSourcePick();
  changed();
  updateHistoryControls();
  if (refreshInspector) renderInspector();
}

function updateHistoryControls() {
  undoButton.disabled = !undoHistory.length;
  redoButton.disabled = !redoHistory.length;
}

function moveHistory(from, to, message) {
  if (!from.length) return;
  to.push(graphSnapshot());
  const snapshot = from.pop();
  graph = snapshot.graph;
  selected = snapshot.selected;
  templateKey = snapshot.templateKey;
  cancelSourcePick();
  refreshGraph();
  status(message);
}

function refreshGraph() {
  $("name").value = graph.name ?? "Untitled architecture";
  $("template").value = templateKey;
  refreshSelect($("template"));
  changed();
  renderInspector();
  updateHistoryControls();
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
  editGraph(() => {
    graph.nodes.push({ id, op, inputs: catalog[op].ports.map((_, index) => index ? "" : from), params: clone(catalog[op].defaults) });
    selected = id;
  }, true);
  if (!libraryPinned) setLibraryOpen(false);
  setInspectorOpen(true);
}

function remove(id) {
  editGraph(() => {
    graph.nodes = graph.nodes.filter(node => node.id !== id);
    delete graph.inputs[id];
    delete graph.layout[id];
    for (const node of graph.nodes) node.inputs = node.inputs.map(ref => ref.split(":")[0] === id ? "" : ref);
    for (const name of Object.keys(graph.outputs)) {
      if (graph.outputs[name].split(":")[0] === id) graph.outputs[name] = "";
    }
    selected = undefined;
  }, true);
}

function renderRailQuickOps() {
  const rail = $("rail-quick-ops");
  if (!rail || !catalog) return;
  const keys = quickOpOrder.filter(key => Object.hasOwn(catalog, key));
  rail.replaceChildren(...keys.map(key => {
    const spec = catalog[key];
    const btn = button(opGlyphs[key] || "◇", () => createNode(key), "rail-btn rail-op");
    btn.title = `Add ${spec.label}`;
    btn.setAttribute("aria-label", `Add ${spec.label}`);
    return btn;
  }));
}

function renderLibrary() {
  const query = $("filter").value.toLowerCase();
  const matches = Object.entries(catalog).filter(([key, spec]) =>
    `${key} ${spec.label}`.toLowerCase().includes(query));
  if (!matches.length) {
    $("operators").replaceChildren(element("p", "No matching operators.", "library-empty"));
    return;
  }
  $("operators").replaceChildren(...matches.map(([key, spec]) => {
    const item = button("", () => createNode(key), "operator");
    const symbol = element("span", opGlyphs[key] || "◇");
    symbol.setAttribute("aria-hidden", "true");
    item.append(symbol, element("strong", spec.label));
    return item;
  }));
}

function readGraph(value) {
  const object = value => value && typeof value === "object" && !Array.isArray(value);
  if (!object(value) || value.version !== 1 || !object(value.inputs) || !Array.isArray(value.nodes) || !object(value.outputs)) {
    throw Error("Use a version 1 architecture graph with inputs, nodes, and outputs.");
  }
  const result = clone(value);
  const ids = new Set(Object.keys(result.inputs));
  if (ids.has("$outputs")) throw Error("$outputs is reserved for the graph's output card.");
  for (const [id, input] of Object.entries(result.inputs)) {
    if (!object(input) || !Array.isArray(input.shape)) throw Error(`${id} needs a tensor shape.`);
    input.dtype ??= "float32";
  }
  for (const node of result.nodes) {
    if (!object(node) || typeof node.id !== "string" || !node.id || node.id === "$outputs" || ids.has(node.id)) {
      throw Error("Operators need unique identifiers.");
    }
    if (typeof node.op !== "string" || !Array.isArray(node.inputs) || !node.inputs.every(input => typeof input === "string")) {
      throw Error(`${node.id} needs an operator and string input references.`);
    }
    node.params ??= {};
    if (!object(node.params)) throw Error(`${node.id} parameters need a JSON object.`);
    ids.add(node.id);
  }
  if (!Object.values(result.outputs).every(output => typeof output === "string")) {
    throw Error("Output references need to be strings.");
  }
  result.layout = Object.fromEntries(Object.entries(object(result.layout) ? result.layout : {}).filter(([, point]) =>
    Array.isArray(point) && point.length === 2 && point.every(value => Number.isFinite(value) && value >= 0)));
  return result;
}

function setGraph(value, template = "") {
  const next = readGraph(value);
  if (jsonEdited) clearPreview();
  jsonEdited = false;
  const load = () => {
    graph = next;
    selected = graph.nodes[0]?.id || Object.keys(graph.inputs)[0];
    templateKey = template;
  };
  if (graph) editGraph(load, true);
  else {
    load();
    refreshGraph();
  }
  $("name").value = graph.name ?? "Untitled architecture";
  $("template").value = templateKey;
  refreshSelect($("template"));
  syncGraphDraft();
  renderGraph(true);
}

function showCode(show) {
  const wasShowingCode = !$("code-view").hidden;
  if (show !== wasShowingCode) clearPreview();
  if (pickingSource) status("Ready");
  cancelSourcePick();
  $("graph-view").hidden = show;
  $("code-view").hidden = !show;
  $("fit").hidden = show;
  $("zoom-actual").hidden = show;
  historyControls.hidden = show;
  $("graph-tab").classList.toggle("active", !show);
  $("code-tab").classList.toggle("active", show);
  $("graph-tab").setAttribute("aria-pressed", String(!show));
  $("code-tab").setAttribute("aria-pressed", String(show));
  if (!show) renderGraph();
}

function showLanguage(value) {
  if (language !== value) clearPreview();
  language = value;
  $("language").value = value;
  refreshSelect($("language"));
  $("source").value = drafts[value];
  $("apply").hidden = value === "python";
  $("apply").textContent = jsonEdited ? "Apply edits" : "Apply graph";
}

function renderReport(report) {
  lastReport = report;
  $("results").hidden = false;
  const list = element("dl");
  list.append(element("dt", "Parameters"), element("dd", report.parameters.toLocaleString()));
  if (Array.isArray(report.outputs.shape) || Array.isArray(report.outputs) || typeof report.outputs.type === "string") {
    list.append(element("dt", "Output"), element("dd", formatTensor(report.outputs)));
  } else {
    for (const [name, value] of Object.entries(report.outputs)) {
      list.append(element("dt", name), element("dd", formatTensor(value)));
    }
  }
  $("result-body").replaceChildren(list);
  setInspectorOpen(true);
  renderGraph();
}

function captureBlueprintWorkspace() {
  if (!graph) return;
  commitGraphName();
  if (pickingSource) status("Ready");
  cancelSourcePick();
  cancelPendingPreview();
  const view = $("graph-view");
  return {
    graph, selected, zoom,
    scrollLeft: view?.scrollLeft ?? 0,
    scrollTop: view?.scrollTop ?? 0,
    libraryOpen, libraryPinned, inspectorOpen, inspectorPinned,
    report: lastReport, language, drafts: { ...drafts },
    jsonEdited,
    undoHistory, redoHistory, code: !$("code-view").hidden, templateKey,
    status: $("status").textContent, failed: $("status").classList.contains("failed"),
  };
}

function restoreBlueprintWorkspace(saved) {
  graph = saved?.graph ?? readGraph(templates.residual);
  selected = saved ? saved.selected : graph.nodes[0]?.id;
  zoom = saved?.zoom ?? 1;
  libraryOpen = saved?.libraryOpen ?? false;
  libraryPinned = saved?.libraryPinned ?? false;
  inspectorOpen = saved?.inspectorOpen ?? (!researchIsOpen() && availableBlueprintWidth() >= 960);
  inspectorPinned = saved?.inspectorPinned ?? (!researchIsOpen() && availableBlueprintWidth() >= 960);
  undoHistory = saved?.undoHistory ?? [];
  redoHistory = saved?.redoHistory ?? [];
  templateKey = saved?.templateKey ?? "residual";
  drafts.json = saved?.drafts.json ?? JSON.stringify(graph, null, 2);
  drafts.python = saved?.drafts.python ?? pythonStarter;
  jsonEdited = Boolean(saved?.jsonEdited);
  syncBlueprintPanels();
  refreshGraph();
  showLanguage(saved?.language ?? "json");
  showCode(Boolean(saved?.code));
  if (saved?.report) renderReport(saved.report);
  if (!saved) renderGraph(true);
  else {
    renderGraph(false);
    const view = $("graph-view");
    if (view) view.scrollTo(saved.scrollLeft ?? 0, saved.scrollTop ?? 0);
  }
  status(saved?.status ?? "Ready", saved?.failed);
}

function visibleSource() {
  const code = !$("code-view").hidden;
  return {
    source: code ? $("source").value : JSON.stringify(graph, null, 2),
    python: code && language === "python",
  };
}

function commitGraphName() {
  const name = $("name").value;
  if (name !== (graph.name ?? "Untitled architecture")) editGraph(() => { graph.name = name; });
}

async function testForwardPass() {
  if (pendingPreview) return;
  commitGraphName();
  const { source, python } = visibleSource();
  const request = { generation };
  const current = () => request === pendingPreview && request.generation === generation;
  pendingPreview = request;
  $("preview").disabled = true;
  try {
    const blueprint = python ? undefined : JSON.parse(source);
    const trusted = python || Array.isArray(blueprint?.nodes) && blueprint.nodes.some(node => node?.op === "custom");
    if (trusted) {
      status("Waiting for Python confirmation…");
      const approved = await invoke("confirm_python");
      if (!current()) return;
      if (!approved) { status("Forward pass cancelled"); return; }
    }
    status("Building operators and running example tensors…");
    const report = await invoke("inspect", { source, trusted });
    if (current()) {
      renderReport(report);
      status("Forward pass completed");
    }
  } catch (error) {
    if (current()) status(String(error), true);
  } finally {
    if (current()) {
      pendingPreview = undefined;
      $("preview").disabled = false;
    }
  }
}

function installHandlers() {
  historyControls = element("div", undefined, "graph-history");
  undoButton = button("Undo", () => moveHistory(undoHistory, redoHistory, "Undid graph edit"));
  redoButton = button("Redo", () => moveHistory(redoHistory, undoHistory, "Redid graph edit"));
  undoButton.title = "Undo graph edit (⌘Z or Ctrl+Z)";
  redoButton.title = "Redo graph edit (⌘⇧Z or Ctrl+Shift+Z)";
  const fitPill = button("Fit", () => renderGraph(true), "history-fit");
  fitPill.title = "Fit graph to view";
  const zoomOutBtn = button("−", () => setZoom(zoom - 0.1), "history-zoom");
  zoomOutBtn.setAttribute("aria-label", "Zoom out");
  zoomReadout = button("100%", () => setZoom(1), "history-zoom-readout");
  zoomReadout.title = "Reset zoom to 100%";
  const zoomInBtn = button("+", () => setZoom(zoom + 0.1), "history-zoom");
  zoomInBtn.setAttribute("aria-label", "Zoom in");
  historyControls.append(undoButton, redoButton, element("span", "", "history-sep"), fitPill, zoomOutBtn, zoomReadout, zoomInBtn);
  $("graph-view").after(historyControls);

  // Pin icons
  $("library-pin-inline")?.append(uiIcon("pin"));
  $("inspector-pin")?.append(uiIcon("pin"));

  // Rail & panel controls
  $("operators-toggle").onclick = () => setLibraryOpen(!libraryOpen, { focusFilter: !libraryOpen });
  $("library-close").onclick = () => { setLibraryOpen(false); $("operators-toggle").focus(); };
  const toggleLibPin = () => {
    libraryPinned = !libraryPinned;
    if (libraryPinned) libraryOpen = true;
    syncBlueprintPanels();
    renderGraph(false);
  };
  $("library-pin").onclick = toggleLibPin;
  $("library-pin-inline").onclick = toggleLibPin;

  $("inspector-toggle").onclick = () => setInspectorOpen(!inspectorOpen);
  $("inspector-close").onclick = () => { setInspectorOpen(false); $("inspector-toggle").focus(); };
  $("inspector-pin").onclick = () => {
    inspectorPinned = !inspectorPinned;
    if (inspectorPinned) inspectorOpen = true;
    syncBlueprintPanels();
    renderGraph(false);
  };

  // Blueprint overflow menu
  $("blueprint-menu-toggle").onclick = () => toggleBlueprintMenu();
  $("blueprint-menu").addEventListener("keydown", event => {
    const items = [...$("blueprint-menu").querySelectorAll("button:not([hidden]):not(:disabled)")];
    const index = items.indexOf(document.activeElement);
    if (event.key === "Escape") {
      event.preventDefault();
      toggleBlueprintMenu(false);
      $("blueprint-menu-toggle").focus();
    } else if (event.key === "ArrowDown") {
      event.preventDefault();
      items[(index + 1) % items.length]?.focus();
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      items[(index - 1 + items.length) % items.length]?.focus();
    }
  });
  window.addEventListener("pointerdown", event => {
    const menu = $("blueprint-menu");
    if (menu && !menu.hidden && !menu.contains(event.target) && !$("blueprint-menu-toggle").contains(event.target)) {
      toggleBlueprintMenu(false);
    }
    const lib = $("operator-library");
    if (lib && !lib.hidden && lib.classList.contains("is-popover") &&
        !lib.contains(event.target) && !$("operators-toggle").contains(event.target) &&
        !event.target.closest?.(".picker-menu")) {
      setLibraryOpen(false);
    }
  });

  $("template").addEventListener("change", event => {
    const key = event.target.value;
    setGraph(templates[key], key);
  });
  $("new").onclick = () => {
    setGraph({ version: 1, name: "Untitled architecture", inputs: { features: { shape: [2, 64], dtype: "float32" } }, nodes: [], outputs: {} });
    if (!libraryPinned) setLibraryOpen(false);
  };
  $("filter").addEventListener("input", renderLibrary);
  $("add-input").onclick = () => {
    editGraph(() => {
      selected = nextId("input", [...Object.keys(graph.inputs), ...graph.nodes.map(node => node.id)]);
      graph.inputs[selected] = { shape: [2, 64], dtype: "float32" };
    }, true);
    if (!libraryPinned) setLibraryOpen(false);
    setInspectorOpen(true);
  };
  $("name").addEventListener("change", commitGraphName);
  $("fit").onclick = () => { toggleBlueprintMenu(false); renderGraph(true); };
  $("zoom-actual").onclick = () => { toggleBlueprintMenu(false); setZoom(1); };
  $("code-tab").onclick = () => { if ($("code-view").hidden) showCode(true); };
  $("graph-tab").onclick = () => showCode(false);
  $("language").addEventListener("change", event => showLanguage(event.target.value));
  $("source").addEventListener("input", event => {
    drafts[language] = event.target.value;
    if (language === "json") {
      jsonEdited = drafts.json !== JSON.stringify(graph, null, 2);
      $("apply").textContent = jsonEdited ? "Apply edits" : "Apply graph";
    }
    clearPreview();
  });
  $("apply").onclick = () => {
    try { setGraph(JSON.parse($("source").value)); showCode(false); status("Applied architecture graph"); }
    catch (error) { status(String(error), true); }
  };
  $("open").onclick = async () => {
    toggleBlueprintMenu(false);
    const request = generation;
    try {
      const file = await invoke("open_blueprint");
      if (!file || request !== generation) return;
      if (file.python) {
        clearPreview();
        drafts.python = file.source;
        showLanguage("python");
        showCode(true);
      } else {
        setGraph(JSON.parse(file.source));
        showCode(false);
      }
      status(`Opened ${file.name}`);
    } catch (error) { if (request === generation) status(String(error), true); }
  };
  $("save").onclick = async () => {
    toggleBlueprintMenu(false);
    commitGraphName();
    const request = generation;
    try {
      if (await invoke("save_blueprint", visibleSource()) && request === generation) {
        status("Architecture saved");
      }
    } catch (error) { if (request === generation) status(String(error), true); }
  };
  $("preview").onclick = testForwardPass;

  // Observe graph container resize without destroying zoom/pan/selection
  if (typeof ResizeObserver === "function") {
    const observer = new ResizeObserver(() => {
      syncBlueprintPanels();
      renderGraph(false);
    });
    observer.observe($("blueprints-view"));
    observer.observe($("graph-view"));
  }
  window.addEventListener("resize", () => {
    syncBlueprintPanels();
    renderGraph(false);
  });

  window.addEventListener("keydown", event => {
    if ($("blueprints-view").hidden || event.defaultPrevented) return;
    if (event.key === "Escape") {
      if (pickingSource) {
        cancelSourcePick();
        status("Connection cancelled");
        return;
      }
      if (libraryOpen && !libraryPinned) {
        setLibraryOpen(false);
        $("operators-toggle").focus();
        return;
      }
      if (inspectorOpen && !inspectorPinned) {
        setInspectorOpen(false);
        $("inspector-toggle").focus();
        return;
      }
    }
    if ($("graph-view").hidden) return;
    if (event.target.closest?.("input, textarea, select, [contenteditable], dialog")) return;
    const key = event.key.toLowerCase();
    if (!event.metaKey && !event.ctrlKey && !event.altKey) {
      if (key === "a") {
        event.preventDefault();
        setLibraryOpen(!libraryOpen, { focusFilter: !libraryOpen });
        return;
      }
      if (key === "i") {
        event.preventDefault();
        setInspectorOpen(!inspectorOpen);
        return;
      }
      if (key === "0") {
        event.preventDefault();
        renderGraph(true);
        return;
      }
    }
    const target = event.target.matches?.("#nodes .node") ? event.target.dataset.id : selected;
    if (["delete", "backspace"].includes(key) && !event.metaKey && !event.ctrlKey && event.target.matches?.("#graph-view, #nodes .node") && target && target !== "$outputs") {
      event.preventDefault();
      remove(target);
      $("graph-view").focus({ preventScroll: true });
      return;
    }
    if (!(event.metaKey || event.ctrlKey) || event.altKey || !["z", "y"].includes(key)) return;
    event.preventDefault();
    if (event.shiftKey || key === "y") redoButton.click();
    else undoButton.click();
  });
}

async function init() {
  $("task-description").textContent = "Reading tool catalog…";
  try {
    const schema = await Promise.race([
      invoke("studio"),
      new Promise((_, reject) => setTimeout(() => reject(new Error("The local runtime took too long to respond.")), 8000)),
    ]);
    $("task-description").textContent = "Restoring workspaces…";
    catalog = schema.operators;
    templates = schema.examples;
    const placeholder = element("option", "Choose a template");
    placeholder.value = "";
    placeholder.disabled = true;
    $("template").append(placeholder);
    for (const [key, blueprint] of Object.entries(templates)) {
      const option = element("option", blueprint.name);
      option.value = key;
      $("template").append(option);
    }
    enhanceSelect($("template"), { compact: true });
    enhanceSelect($("language"), { compact: true });
    installHandlers();
    renderRailQuickOps();
    renderLibrary();
    setGraph(templates.residual, "residual");
    syncBlueprintPanels();
    installDesktopTools(schema.tools);
    status("Ready");
  } catch (error) {
    $("task-description").textContent = String(error);
    $("task-run").replaceWith(button("Retry", () => location.reload(), "accent"));
  }
}

window.addEventListener("load", init, { once: true });

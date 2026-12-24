const $ = id => document.getElementById(id);
const invoke = (name, args) => window.__TAURI__.core.invoke(name, args);
const clone = value => structuredClone(value);
let catalog, templates, graph, selected, lastReport;
// Set by every edit, cleared when the live check measures the edited graph: until then the
// measured shapes and weight count belong to the graph before the edit.
let reportStale = false;
// What a new Blueprints tab opens on instead of the default template, set just before it opens.
let pendingBlueprint = null;
let activeSubgraph = null;
let bodyTrail = [];
let errorNodeId = null;
let zoom = 1;
let blocksMode = true;
let generation = 0;
let pickingSource;
let pendingPreview;
let liveTimer, liveRequest = 0, liveError = null;
let undoHistory = [];
let redoHistory = [];
let undoButton, redoButton, zoomReadout, historyControls;
let templateKey = "residual";
const historyLimit = 50;
const USER_OPS_STORAGE = "telos.user_subgraphs.v1";
const sizes = { width: 210, height: 75 };

const categoryLabels = {
  layers: "Layers",
  norm: "Normalization",
  activations: "Activations",
  shape: "Shape & indexing",
  math: "Math & reductions",
  attention: "Attention",
  sequence: "Sequence & state",
  graph: "Graph neural nets",
  routing: "Routing & MoE",
  diffusion: "Diffusion",
  loss: "Losses",
  control: "Loops & conditions",
  extensions: "Functions",

};
const categoryOrder = Object.keys(categoryLabels);
const quickOpOrder = ["linear", "conv2d", "silu", "attention", "subgraph", "add"];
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

let libraryOpen = window.innerWidth >= 850;
let libraryPinned = true;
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

function activeGraph() {
  if (activeSubgraph && graph?.subgraphs && Object.hasOwn(graph.subgraphs, activeSubgraph)) {
    const sub = graph.subgraphs[activeSubgraph];
    sub.layout ??= {};
    return sub;
  }
  activeSubgraph = null;
  return graph;
}

function loadUserSubgraphs() {
  try {
    const raw = localStorage.getItem(USER_OPS_STORAGE);
    const parsed = raw ? JSON.parse(raw) : {};
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

function saveUserSubgraph(name, spec) {
  const saved = loadUserSubgraphs();
  saved[name] = clone(spec);
  try { localStorage.setItem(USER_OPS_STORAGE, JSON.stringify(saved)); } catch {}
}

function syncSubgraphBar() {
  const bar = $("subgraph-bar");
  if (!bar) return;
  if (activeSubgraph && graph?.subgraphs?.[activeSubgraph]) {
    bar.hidden = false;
    $("subgraph-crumb").textContent = activeSubgraph.replaceAll("_", " ");
    $("subgraph-back").textContent = bodyTrail.at(-1)?.parent ? "← Parent block" : "← Main graph";
  } else {
    bar.hidden = true;
    activeSubgraph = null;
  }
}

function openSubgraph(name) {
  if (!graph?.subgraphs || !Object.hasOwn(graph.subgraphs, name)) return;
  bodyTrail.push({parent: activeSubgraph, selected, scroll: $("graph-view").scrollTop});
  activeSubgraph = name;
  $("graph-view").scrollTop = 0;
  const sub = activeGraph();
  selected = sub.nodes[0]?.id || Object.keys(sub.inputs)[0];
  syncSubgraphBar();
  renderGraph(true);
  renderInspector();
  status(`Editing subgraph ${name}`);
}

function exitSubgraph() {
  if (!activeSubgraph) return;
  const previous = bodyTrail.pop();
  activeSubgraph = previous?.parent ?? null;
  const parent = activeGraph();
  selected = previous?.selected || parent.nodes[0]?.id || Object.keys(parent.inputs)[0];
  syncSubgraphBar();
  renderGraph(true);
  $("graph-view").scrollTop = previous?.scroll ?? 0;
  renderInspector();
  status(activeSubgraph ? "Returned to " + activeSubgraph : "Returned to main graph");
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

// Layered layout: each block sits one row below the deepest block that feeds it, blocks that share
// a row spread sideways under their sources, and a long chain continues in a new column instead of
// running off the bottom. The result is centred in the space the canvas has.
const ROW = 98, LANE = 244, COLUMN_GAP = 70;

function positions(targetGraph, space = { width: 900, height: 700 }) {
  const layout = targetGraph.layout || {};
  const ids = [...Object.keys(targetGraph.inputs), ...targetGraph.nodes.map(node => node.id), "$outputs"];
  const sources = new Map(targetGraph.nodes.map(node => [node.id, node.inputs.filter(Boolean).map(ref => ref.split(":")[0])]));
  sources.set("$outputs", Object.values(targetGraph.outputs).filter(Boolean).map(ref => ref.split(":")[0]));
  const depth = new Map(Object.keys(targetGraph.inputs).map(id => [id, 0]));
  for (const id of ids.slice(Object.keys(targetGraph.inputs).length)) {
    depth.set(id, Math.max(-1, ...(sources.get(id) || []).map(ref => depth.get(ref) ?? 0)) + 1);
  }
  const rows = [];
  for (const id of ids) (rows[depth.get(id)] ||= []).push(id);

  // Order each row by where its sources sit, so wires do not cross.
  const lane = new Map();
  for (const row of rows.filter(Boolean)) {
    const centre = id => {
      const from = (sources.get(id) || []).filter(ref => lane.has(ref));
      return from.length ? from.reduce((sum, ref) => sum + lane.get(ref), 0) / from.length : 0;
    };
    row.sort((a, b) => centre(a) - centre(b));
    row.forEach((id, index) => lane.set(id, index - (row.length - 1) / 2));
  }

  // Split the rows into the number of columns (1 to 4) that lets the whole graph show largest in
  // the canvas, judged at 100% so zooming never reshuffles the blocks. Ties keep fewer columns.
  const filled = rows.filter(Boolean);
  const split = count => {
    const perColumn = Math.ceil(filled.length / count);
    const columns = [];
    for (let start = 0; start < filled.length; start += perColumn) columns.push(filled.slice(start, start + perColumn));
    const widths = columns.map(column => Math.max(...column.map(row => row.length)) * LANE - (LANE - sizes.width));
    const width = widths.reduce((sum, value) => sum + value, 0) + COLUMN_GAP * (columns.length - 1) + 160;
    const scale = Math.min(1, (space.fitWidth || space.width) / width, space.height / (perColumn * ROW + 40));
    return { columns, widths, scale };
  };
  let best = split(1);
  for (let count = 2; count <= Math.min(4, filled.length); count++) {
    const next = split(count);
    if (next.scale > best.scale + 0.05) best = next;
  }
  const { columns, widths: columnWidth } = best;
  const total = columnWidth.reduce((sum, width) => sum + width, 0) + COLUMN_GAP * (columns.length - 1);
  let left = Math.max(35, (space.width - total) / 2);
  const placements = Object.create(null);
  columns.forEach((column, index) => {
    const middle = left + columnWidth[index] / 2;
    column.forEach((row, rowIndex) => row.forEach(id => {
      const automatic = [Math.round(middle - sizes.width / 2 + lane.get(id) * LANE), 27 + rowIndex * ROW];
      placements[id] = Object.hasOwn(layout, id) ? layout[id] : automatic;
    }));
    left += columnWidth[index] + COLUMN_GAP;
  });
  return placements;
}

function formatTensor(value) {
  if (!value) return "";
  if (Array.isArray(value)) return value.map(formatTensor).join(" · ");
  if (Array.isArray(value.shape)) return `[${value.shape.join(" × ")}]`;
  if (typeof value === "object" && !value.type) {
    return Object.entries(value).slice(0, 2).map(([k, v]) => `${k}:${formatTensor(v)}`).join(" ");
  }
  return value.type || "";
}

function connections(targetGraph) {
  const internal = targetGraph.nodes.flatMap(node => node.inputs.filter(Boolean).map(input => [input.split(":")[0], node.id]));
  return [...internal, ...Object.values(targetGraph.outputs).filter(Boolean).map(ref => [ref.split(":")[0], "$outputs"])];
}

function drawWires(targetGraph, placements, bounds) {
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
  for (const [from, to] of connections(targetGraph)) {
    if (!placements[from] || !placements[to]) continue;
    const [xa, ya] = placements[from], [xb, yb] = placements[to];
    const drop = yb - ya;
    const sameColumn = Math.abs(xb - xa) < LANE * 1.5;
    let start, end;
    context.beginPath();
    if (drop > 0 && drop <= ROW * 1.3) {
      // Next row: straight down, bending sideways if it changes lane.
      start = [xa + sizes.width / 2, ya + sizes.height];
      end = [xb + sizes.width / 2, yb];
      const mid = (start[1] + end[1]) / 2;
      context.moveTo(...start);
      context.bezierCurveTo(start[0], mid, end[0], mid, ...end);
    } else if (drop > 0 && sameColumn) {
      // A skip connection: loop out to the right of the blocks it passes.
      start = [xa + sizes.width, ya + sizes.height / 2];
      end = [xb + sizes.width, yb + sizes.height / 2];
      const reach = Math.min(70, 24 + drop / 12);
      context.moveTo(...start);
      context.bezierCurveTo(start[0] + reach, start[1], end[0] + reach, end[1], ...end);
    } else {
      // Into the next column: from the right side of one block to the left side of the other.
      const rightwards = xb > xa;
      start = [xa + (rightwards ? sizes.width : 0), ya + sizes.height / 2];
      end = [xb + (rightwards ? 0 : sizes.width), yb + sizes.height / 2];
      const mid = (start[0] + end[0]) / 2;
      context.moveTo(...start);
      context.bezierCurveTo(mid, start[1], mid, end[1], ...end);
    }
    context.stroke();
    context.beginPath();
    context.arc(...start, 3.2, 0, Math.PI * 2);
    context.arc(...end, 3.2, 0, Math.PI * 2);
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
  const current = activeGraph();
  if (!current || view.hidden || $("blueprints-view").hidden) return;
  syncSubgraphBar();
  $("board").hidden = blocksMode;
  $("block-stack").hidden = !blocksMode;
  if (blocksMode) return keepFocus($("block-stack"), () => renderStack(current));
  // Lay out for the space the canvas shows. Rows wrap by the unzoomed height; the width is what
  // the canvas shows at the current zoom, so the graph stays centred. Fit leaves the toolbar clear.
  const toolbar = 64;
  const space = zoomLevel => ({ width: view.clientWidth / zoomLevel, fitWidth: view.clientWidth - 24, height: view.clientHeight - toolbar });
  const measure = placements => ({
    width: Math.max(530, ...Object.values(placements).map(([x]) => x + sizes.width + 90)),
    height: Math.max(430, ...Object.values(placements).map(([, y]) => y + sizes.height + toolbar)),
  });
  let placements = positions(current, space(zoom || 1));
  if (fit) {
    // Measure the graph itself, not the margin that centres it.
    const xs = Object.values(positions(current, space(1))).map(([x]) => x);
    const first = { width: Math.max(...xs) - Math.min(...xs) + sizes.width + 160, height: measure(positions(current, space(1))).height };
    const available = { width: Math.max(200, view.clientWidth - 24), height: Math.max(200, view.clientHeight - 24) };
    zoom = Math.max(0.5, Math.min(1, available.width / first.width, available.height / first.height)) || 1;
    placements = positions(current, space(zoom));
    view.scrollTo(0, 0);
  }
  const bounds = measure(placements);
  updateZoomReadout();
  const board = $("board");
  board.style.width = `${bounds.width}px`;
  board.style.height = `${bounds.height}px`;
  board.style.transform = `scale(${zoom || 1})`;
  const cards = [
    ...Object.entries(current.inputs).map(([id, input]) => [id, `Input · ${input.type || "tensor"}`, id, formatTensor(input), false]),
    ...current.nodes.map(node => {
      const isSub = ["subgraph", "loop", "until", "scan"].includes(node.op) && node.params?.subgraph;
      const typeLabel = isSub ? `${node.op} · ${node.params.subgraph}` : (catalog[node.op]?.label || node.op);
      const shape = !activeSubgraph && Object.hasOwn(lastReport?.nodes || {}, node.id)
        ? formatTensor(lastReport.nodes[node.id])
        : (node.weight_group ? `shared: ${node.weight_group}` : "");
      return [node.id, typeLabel, node.id, shape, isSub];
    }),
    ["$outputs", "Outputs", activeSubgraph ? "Subgraph outputs" : "Model outputs", Object.keys(current.outputs).join(" · "), false],
  ];
  const focused = document.activeElement?.classList.contains("node") && document.activeElement.dataset.id;
  const items = cards.map(([id, type, title, shape, isSub]) => {
    const cls = [
      "node",
      selected === id ? "selected" : "",
      Object.hasOwn(current.inputs, id) || id === "$outputs" ? "io" : "",
      isSub ? "is-subgraph" : "",
      !activeSubgraph && errorNodeId === id ? "has-error" : "",
    ].filter(Boolean).join(" ");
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
    }, cls);
    item.dataset.id = id;
    item.setAttribute("aria-label", `${type} ${title}`);
    item.setAttribute("aria-pressed", String(selected === id));
    item.append(element("span", type, "type"), element("strong", title), element("small", shape));
    const block = current.nodes.find(n => n.id === id);
    item.dataset.category = block ? catalog[block.op]?.category : "io";
    if (block) inlineControls(item, block, isSub);
    const [x, y] = placements[id];
    item.style.left = `${x}px`;
    item.style.top = `${y}px`;
    item.addEventListener("dblclick", () => {
      const node = current.nodes.find(n => n.id === id);
      if (node && ["subgraph", "loop", "until", "scan"].includes(node.op) && node.params?.subgraph && graph.subgraphs?.[node.params.subgraph]) {
        openSubgraph(node.params.subgraph);
        return;
      }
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
        drawWires(current, placements, bounds);
      };
      item.onpointerup = () => {
        item.onpointermove = null;
        if (dragging) editGraph(() => { current.layout = { ...(current.layout || {}), [id]: placements[id] }; });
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
  drawWires(current, placements, bounds);
}

function select(id) {
  const moved = selected !== id;
  selected = id;
  updateInspectorToggleLabel();
  renderGraph();
  renderInspector();
  if (moved) renderLibrary();
}

function field(label, value, onChange, choices, typeBadge) {
  const row = element("label", "", "input-row");
  const titleSpan = element("span", label);
  if (typeBadge) titleSpan.append(element("span", typeBadge, "port-type-badge"));
  row.append(titleSpan);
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
  status("Click the block to take it from. Esc cancels.");
}

function cancelSourcePick() {
  pickingSource = undefined;
  $("graph-view").classList.remove("wiring");
  for (const piece of document.querySelectorAll(".stack-piece.can-feed")) piece.classList.remove("can-feed");
}

function nodeOutputPorts(node) {
  if (node.output_ports?.length) return node.output_ports;
  const spec = catalog[node.op];
  if (spec?.output_ports?.length) return spec.output_ports;
  if (node.op === "subgraph" && node.params?.subgraph && graph?.subgraphs?.[node.params.subgraph]) {
    return Object.keys(graph.subgraphs[node.params.subgraph].outputs || {});
  }
  return [];
}

function inputRefs(exclude) {
  const current = activeGraph();
  const dependents = new Map();
  for (const node of current.nodes) {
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
  return [
    "",
    ...Object.keys(current.inputs),
    ...current.nodes.filter(node => !blocked.has(node.id)).flatMap(node =>
      [node.id, ...nodeOutputPorts(node).map(port => `${node.id}:${port}`)]),
  ];
}

function renderInspector() {
  const body = $("inspector-body");
  body.replaceChildren();
  const current = activeGraph();
  const node = current?.nodes.find(node => node.id === selected);
  const input = Object.hasOwn(current?.inputs || {}, selected) ? current.inputs[selected] : undefined;
  $("kind").textContent = node ? node.op : input ? (input.type || "input") : selected === "$outputs" ? "output" : "";
  if (node) {
    const spec = Object.hasOwn(catalog, node.op) ? catalog[node.op] : undefined;
    body.append(element("h3", node.id));
    if (blockHelp[node.op]) body.append(element("p", blockHelp[node.op]));
    body.append(button("Ask Research", askAboutBlocks, "guide-ask"));
    if (["subgraph", "loop", "until", "scan"].includes(node.op) && node.params?.subgraph && graph.subgraphs?.[node.params.subgraph]) {
      body.append(button(`Open subgraph "${node.params.subgraph}" →`, () => openSubgraph(node.params.subgraph), "open-sub-btn"));
    }
    if (node.inputs.length) body.append(element("div", "Connections", "subhead"));
    const subSpec = node.op === "subgraph" && node.params?.subgraph ? graph.subgraphs?.[node.params.subgraph] : null;
    const portNames = subSpec ? Object.keys(subSpec.inputs || {}) : (spec?.ports || []);
    const portTypes = subSpec
      ? Object.values(subSpec.inputs || {}).map(v => v.type || "tensor")
      : (spec?.port_types || []);
    if (subSpec && node.inputs.length !== portNames.length) {
      node.inputs = portNames.map((_, idx) => node.inputs[idx] || "");
    }
    node.inputs.forEach((ref, index) => {
      const choices = inputRefs(node.id);
      const label = portNames[index] ?? `Input ${index + 1}`;
      body.append(field(label, ref, value => {
        node.inputs[index] = value;
        renderInspector();
      }, ref && !choices.includes(ref) ? [...choices, ref] : choices, portTypes[index] || "tensor"));
      body.append(button("Pick on graph", () => pickSource(choices, id => { node.inputs[index] = id; }), "pick"));
    });
    if (["custom","function"].includes(node.op)) {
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
    const params = node.op === "function" ? {} : { ...spec?.defaults, ...node.params };
    if (Object.keys(params).length) body.append(element("div", "Parameters", "subhead"));
    for (const [name, value] of Object.entries(params)) {
      if (name === "subgraph") {
        const subNames = ["", ...Object.keys(graph.subgraphs || {})];
        body.append(field("subgraph", String(value || ""), raw => {
          node.params.subgraph = raw;
          if (node.op === "subgraph" && graph.subgraphs?.[raw]) {
            const count = Object.keys(graph.subgraphs[raw].inputs || {}).length;
            node.inputs = Array.from({ length: count }, (_, idx) => node.inputs[idx] || "");
          }
          renderInspector();
        }, subNames));
      } else {
        body.append(field(name.replaceAll("_", " "), typeof value === "string" ? value : JSON.stringify(value), raw => {
          node.params[name] = typeof value === "string" ? raw : JSON.parse(raw);
        }));
      }
    }
    if (node.op === "custom") {
      body.append(field("Extra parameters (JSON)", JSON.stringify(node.params), value => {
        const parsed = JSON.parse(value);
        if (!parsed || Array.isArray(parsed) || typeof parsed !== "object") throw Error("Use a JSON object.");
        node.params = parsed;
        renderInspector();
      }));
    }
    const adv = element("details", "", "advanced-node-fields");
    adv.append(element("summary", "Weights, sharing & precision"));
    adv.append(
      field("Weight group", node.weight_group || "", raw => {
        if (raw.trim()) node.weight_group = raw.trim();
        else delete node.weight_group;
      }),
      field("Optimizer group", node.param_group || "", raw => {
        if (raw.trim()) node.param_group = raw.trim();
        else delete node.param_group;
      }),
      field("Initialization", node.init || "default", raw => {
        if (raw === "default") delete node.init;
        else node.init = raw;
      }, ["default", "xavier_uniform", "kaiming_normal", "orthogonal", "zeros"]),
      field("Precision", node.precision || "float32", raw => {
        if (raw === "float32") delete node.precision;
        else node.precision = raw;
      }, ["float32", "float16", "bfloat16", "float64"]),
    );
    const freezeRow = element("label", "", "check-row");
    const freezeBox = element("input");
    freezeBox.type = "checkbox";
    freezeBox.checked = Boolean(node.frozen);
    freezeBox.addEventListener("change", () => editGraph(() => {
      if (freezeBox.checked) node.frozen = true;
      else delete node.frozen;
    }));
    freezeRow.append(freezeBox, element("span", "Freeze parameters"));
    adv.append(freezeRow);
    body.append(adv);
    body.append(button("Remove operator", () => remove(selected), "danger"));
  } else if (input) {
    body.append(
      element("h3", selected),
      field("Port type", input.type || "tensor", value => { input.type = value; }, ["tensor", "scalar", "state", "condition", "dict", "tuple"]),
      field("Shape", JSON.stringify(input.shape || [2, 64]), value => {
        const shape = JSON.parse(value);
        if (!Array.isArray(shape) || !shape.length || !shape.every(size => (Number.isInteger(size) && size > 0) || (typeof size === "string" && /^[A-Za-z_]\w*$/.test(size)))) {
          throw Error('Use positive integers or symbolic axes, such as ["B", 3, 32, 32].');
        }
        input.shape = shape;
      }),
      field("Dtype", input.dtype || "float32", value => { input.dtype = value; }, ["float32", "float64", "float16", "bfloat16", "int64", "bool"]),
      button("Remove input", () => remove(selected), "danger"),
    );
  } else if (selected === "$outputs") {
    body.append(element("h3", activeSubgraph ? "Subgraph outputs" : "Model outputs"));
    for (const [name, ref] of Object.entries(current.outputs)) {
      const choices = inputRefs();
      if (ref && !choices.includes(ref)) choices.push(ref);
      body.append(field(name, ref, value => { current.outputs[name] = value; }, choices));
      body.append(button("Pick on graph", () => pickSource(choices, id => { current.outputs[name] = id; }), "pick"));
      body.append(button(`Remove ${name}`, () => editGraph(() => { delete current.outputs[name]; }, true), "danger"));
    }
    body.append(button("+ Output tensor", () => editGraph(() => {
      const id = nextId("output", Object.keys(current.outputs));
      current.outputs[id] = inputRefs().at(-1) || "";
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
  if (lastReport || errorNodeId) status("Ready");
  lastReport = undefined;
  errorNodeId = null;
  $("results").hidden = true;
  scheduleLiveCheck();
}

function syncGraphDraft() {
  if (jsonEdited) return;
  drafts.json = JSON.stringify(graph, null, 2);
  if (language === "json") $("source").value = drafts.json;
  $("apply").textContent = "Apply graph";
}

function changed() {
  // Shapes stay on screen, dimmed, until the next check replaces them, so nothing blinks.
  cancelPendingPreview();
  $("graph-view").classList.add("shapes-stale");
  reportStale = true;
  scheduleLiveCheck();
  persistSoon();
  syncPredictions();
  syncGraphDraft();
  const count = (length, noun) => `${length} ${noun}${length === 1 ? "" : "s"}`;
  const subCount = Object.keys(graph.subgraphs || {}).length;
  const parts = [
    count(graph.nodes.length, "operator"),
    count(Object.keys(graph.inputs).length, "input"),
    count(Object.keys(graph.outputs).length, "output"),
  ];
  if (subCount) parts.push(count(subCount, "subgraph"));
  if (lastReport?.parameters !== undefined) parts.push(weightsWords());
  $("meta").textContent = parts.join(" · ");
  renderGraph();
}

// Every edit builds the model on example tensors once typing pauses, so each block can show the
// shape it produces and its weights without a separate "check" step.
function scheduleLiveCheck() {
  clearTimeout(liveTimer);
  liveTimer = setTimeout(runLiveCheck, 350);
}

async function runLiveCheck() {
  if (!graph) return;
  // Python runs with your permissions, so it waits for "Check graph" and your approval.
  const needsApproval = !$("code-view").hidden && language === "python" || usesPython(graph);
  $("preview").hidden = !needsApproval;
  if (needsApproval) return;
  const source = JSON.stringify(graph);
  const request = ++liveRequest;
  try {
    const report = await invoke("inspect", { source, trusted: false });
    if (request !== liveRequest) return;
    lastReport = report;
    liveError = null;
    reportStale = false;
  } catch (error) {
    if (request !== liveRequest) return;
    reportStale = false;
    const message = String(error).replace(/^Architecture blueprint:\s*/, "");
    const match = message.match(/^([a-zA-Z_]\w*):\s*(.*)$/s);
    const node = match && graph.nodes.some(n => n.id === match[1]) ? match[1] : null;
    liveError = { node, message: node ? match[2] : message };
    explainLiveError(liveError);
  }
  errorNodeId = liveError?.node ?? null;
  // After an error the last good shapes stay, dimmed, so the stack does not jump.
  $("graph-view").classList.toggle("shapes-stale", Boolean(liveError));
  changedMetaOnly();
  renderGraph();
  renderLibrary(); // what fits next depends on the shapes just measured
}

// The weight count of the last measured graph; after an edit, marked as being recounted.
function weightsWords() {
  return `${compactCount(lastReport.parameters)} weights${reportStale ? " (updating…)" : ""}`;
}

function changedMetaOnly() {
  const meta = $("meta").textContent.replace(/ · [\d.]+[KMB]? weights( \(updating…\))?$/, "");
  $("meta").textContent = lastReport?.parameters !== undefined && !liveError ? `${meta} · ${weightsWords()}` : meta;
}

// Blocks that pass on the width they get, so a new block below them can be sized from the
// block above them before the live check has measured the edit.
const KEEPS_WIDTH = new Set(["gelu", "relu", "silu", "tanh", "sigmoid", "softmax", "dropout",
  "identity", "layer_norm", "rms_norm", "add"]);

function widthFromBlocks(current, id) {
  for (let node = current.nodes.find(n => n.id === id), hops = 0; node && hops < 64; hops++) {
    if (Number.isInteger(node.params?.out_features)) return node.params.out_features;
    if (!KEEPS_WIDTH.has(node.op)) return undefined;
    const source = String(node.inputs?.[0] || "").split(":")[0];
    if (current.inputs[source]) return current.inputs[source].shape?.at(-1);
    node = current.nodes.find(n => n.id === source);
  }
  return undefined;
}

// Engine errors name tensors and matrices; say what is wrong in the block's own terms, and offer
// the fix when there is only one.
function explainLiveError(error) {
  const node = graph.nodes.find(n => n.id === error.node);
  const sizes = error.message.match(/shapes cannot be multiplied \((\d+)x(\d+) and (\d+)x(\d+)\)/);
  if (node?.op === "linear" && sizes) {
    const [got, expected] = [Number(sizes[2]), Number(sizes[3])];
    error.message = `Gets ${got} numbers from ${node.inputs[0] || "its input"}, but in features is ${expected}.`;
    const shared = sharedName(node.params.in_features);
    error.fix = { label: `Use ${got}`, apply: () => {
      if (shared) graph.sizes[shared] = got;
      else node.params.in_features = got;
    } };
  }
  const pair = error.message.match(/size of tensor a \((\d+)\) must match the size of tensor b \((\d+)\)/);
  if (node && pair) {
    const [left, right] = catalog[node.op]?.ports || ["first input", "second input"];
    error.message = `${left} gives ${pair[1]} numbers and ${right} gives ${pair[2]}; they must be the same size.`;
  }
  if (node && /divisible by num_heads/.test(error.message)) {
    // Each head gets an equal share of the numbers, so the count must divide evenly.
    const width = sizeOf(node.params.embed_dim);
    const asked = sizeOf(node.params.num_heads);
    const fits = Array.from({ length: width }, (_, i) => i + 1).filter(heads => width % heads === 0);
    const nearest = fits.reduce((best, heads) => Math.abs(heads - asked) < Math.abs(best - asked) ? heads : best, 1);
    error.message = `${width} numbers cannot be shared equally between ${asked} heads.`;
    const shared = sharedName(node.params.num_heads);
    error.fix = { label: `Use ${nearest} heads`, apply: () => {
      if (shared) graph.sizes[shared] = nearest;
      else node.params.num_heads = nearest;
    } };
  }
}

function compactCount(value) {
  if (value < 1000) return String(value);
  const [divisor, unit] = value < 1e6 ? [1e3, "K"] : value < 1e9 ? [1e6, "M"] : [1e9, "B"];
  return `${(value / divisor).toFixed(value / divisor < 10 ? 1 : 0).replace(/\.0$/, "")}${unit}`;
}

function graphSnapshot() {
  return { graph: clone(graph), selected, templateKey, activeSubgraph, bodyTrail: clone(bodyTrail) };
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
  activeSubgraph = snapshot.activeSubgraph ?? null;
  bodyTrail = snapshot.bodyTrail || [];
  cancelSourcePick();
  refreshGraph();
  status(message);
}

function refreshGraph() {
  $("name").value = graph.name ?? "Untitled architecture";
  $("template").value = templateKey;
  refreshSelect($("template"));
  syncArchitectureActions();
  syncSubgraphBar();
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

function draggableBlock(button, op) {
  button.dataset.category = catalog[op].category;
  button.onpointerdown = start => {
    if (blocksMode) return stackDrag(start, catalog[op].label, target => {
      if (!target.dataset.socket || !catalog[op].ports.length) return createNode(op);
      createNode(op, { socket: target.dataset.socket, index: target.dataset.index });
    }, undefined, op);
    if (start.button !== 0) return;
    const ghost = element("div", catalog[op].label, "drag-block");
    let target;
    function move(e) {
      if (!ghost.isConnected && Math.hypot(e.clientX-start.clientX, e.clientY-start.clientY) < 5) return;
      if (!ghost.isConnected) document.body.append(ghost);
      ghost.style.left = e.clientX + 10 + "px";
      ghost.style.top = e.clientY + 10 + "px";
      target?.classList.remove("snap-target");
      target = document.elementFromPoint(e.clientX, e.clientY)?.closest(".node");
      if (target?.dataset.id === "$outputs") target = null;
      target?.classList.add("snap-target");
      ghost.textContent = target ? catalog[op].label + " after " + target.dataset.id : catalog[op].label;
    }
    function end(e) {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", end);
      window.removeEventListener("pointercancel", end);
      target?.classList.remove("snap-target");
      if (!ghost.isConnected) return;
      ghost.remove();
      if (e.type === "pointercancel") return;
      const swallow = click => click.stopImmediatePropagation();
      button.addEventListener("click", swallow, true);
      setTimeout(() => button.removeEventListener("click", swallow, true), 0);
      if (!document.elementFromPoint(e.clientX, e.clientY)?.closest("#graph-view")) return;
      const board = $("board").getBoundingClientRect();
      const point = [Math.max(8, (e.clientX-board.left)/zoom-105), Math.max(8, (e.clientY-board.top)/zoom-37)];
      createNode(op, target ? { from: target.dataset.id } : { point });
    }
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", end);
    window.addEventListener("pointercancel", end);
  };
}

function inlineControls(item, node, isSub) {
  const row = element("div", "", "block-slots");
  for (const event of ["pointerdown", "click", "dblclick", "keydown"]) {
    row.addEventListener(event, e => e.stopPropagation());
  }
  if (isSub) {
    row.append(button("Open " + node.params.subgraph + " →", () => openSubgraph(node.params.subgraph)));
  } else {
    const numeric = Object.entries(node.params).find(([k,v]) => typeof v === "number" && !k.startsWith("in_"));
    if (numeric) {
      const [key, value] = numeric;
      const field = element("input");
      field.type = "number";
      field.step = "any";
      field.value = value;
      field.setAttribute("aria-label", node.id + " " + key);
      field.onchange = () => {
        if (!Number.isFinite(field.valueAsNumber)) { field.value = value; return; }
        editGraph(() => { node.params[key] = field.valueAsNumber; }, true);
      };
      row.append(element("span", key.replaceAll("_", " ")), field);
    }
  }
  if (!row.childElementCount) return;
  item.querySelector("small").replaceWith(row);
}

function createNode(op, extra = {}) {
  rememberBlock(op);
  const current = activeGraph();
  const id = nextId(extra.idPrefix || op, [...Object.keys(current.inputs), ...current.nodes.map(node => node.id)]);
  const sourceRef = extra.socket ? blockSlot(current, extra.socket, extra.index).value : "";
  const origin = sourceRef.split(":")[0] || extra.from || (selected && selected !== "$outputs" ? selected : current.nodes.at(-1)?.id || Object.keys(current.inputs)[0] || "");
  const parent = current.nodes.find(n => n.id === origin);
  const port = parent && nodeOutputPorts(parent)[0];
  const from = sourceRef || (port ? origin + ":" + port : origin);
  editGraph(() => {
    const spec = catalog[op];
    const params = { ...clone(spec.defaults), ...(extra.params || {}) };
    let ports = extra.portCount ?? spec.ports.length;
    const shape = current.inputs[origin]?.shape;
    // The live check knows what actually arrives, so a new block is sized to fit it.
    const [liveId, livePort] = from.split(":");
    let arriving = activeSubgraph ? undefined : lastReport?.inputs?.[liveId] ?? lastReport?.nodes?.[liveId];
    if (livePort !== undefined) arriving = Array.isArray(arriving) ? arriving[Number(livePort)] : arriving?.[livePort];
    const live = Array.isArray(arriving?.shape) ? arriving.shape : undefined;
    // Right after an edit the measured shapes are the old ones, so the blocks decide.
    const width = reportStale
      ? widthFromBlocks(current, liveId) ?? shape?.at(-1) ?? live?.at(-1)
      : live?.at(-1) ?? parent?.params.out_features ?? shape?.at(-1);
    const channels = (live?.length >= 3 ? live[1] : undefined) ?? parent?.params.out_channels ?? shape?.[1];
    if (width && op === "linear" && !extra.params?.in_features) params.in_features = width;
    // Dropped between two blocks, it keeps the width so the block below still fits.
    if (width && op === "linear" && extra.socket && extra.socket !== "$outputs" && !extra.params?.out_features) params.out_features = width;
    if (channels && /^conv(_transpose)?[123]d$|^up3d$/.test(op)) params.in_channels = channels;
    if (width && Number.isInteger(width)) {
      const key = { layer_norm: "normalized_shape", rms_norm: "dim", attention: "embed_dim",
        cross_attention: "embed_dim", moe_dispatch: "embed_dim", positional_embedding: "embedding_dim" }[op];
      if (key && !extra.params?.[key]) params[key] = width;
      if (params.num_heads && width % params.num_heads) params.num_heads = 1;
    }
    if (channels && Number.isInteger(channels)) {
      const key = { batch_norm2d: "num_features", group_norm: "num_channels" }[op];
      if (key) params[key] = channels;
      if (op === "group_norm" && channels % params.num_groups) params.num_groups = 1;
    }
    if (["loop", "until", "scan"].includes(op)) {
      const dims = shape || Object.values(current.inputs)[0]?.shape || [2, 8];
      graph.subgraphs ??= {};
      params.subgraph = nextId(id + "_body", Object.keys(graph.subgraphs));
      graph.subgraphs[params.subgraph] = controlBody(op, dims);
      ports = 1;
      if (op === "scan") params.state_dim = dims[2] || 1;
      else Object.assign(params, {steps: op === "loop" ? 3 : 16, direction: "forward"});
    }
    if (["lstm", "gru", "rnn"].includes(op) && width) params.input_size = params.hidden_size = width;
    const block = { id, op, inputs: Array.from({ length: ports }, (_, i) => i ? "" : from), params };
    if (op === "branch") {
      graph.subgraphs ??= {};
      for (const key of ["then_body", "else_body"]) {
        const name = nextId(id + "_" + key, Object.keys(graph.subgraphs));
        params[key] = name;
        graph.subgraphs[name] = {
          inputs: {x: {shape:shape || [2, width || 8], dtype:"float32"}},
          nodes: [{id:"result", op:key === "then_body" ? "tanh" : "identity", inputs:["x"], params:{}}],
          outputs: {output:"result"},
        };
      }
      const test = nextId("test", [...Object.keys(current.inputs), ...current.nodes.map(n => n.id)]);
      const at = current.nodes.findIndex(n => n.id === extra.socket);
      current.nodes.splice(at < 0 ? current.nodes.length : at, 0,
        {id:test, op:"compare", inputs:[from], params:{relation:"above", threshold:0}});
      block.inputs[1] = test;
    }
    if (op === "cond" && from) {
      const test = nextId("positive", [...Object.keys(current.inputs), ...current.nodes.map(n => n.id)]);
      const fallback = nextId("otherwise", [...Object.keys(current.inputs), ...current.nodes.map(n => n.id)]);
      const at = current.nodes.findIndex(n => n.id === extra.socket);
      current.nodes.splice(at < 0 ? current.nodes.length : at, 0,
        {id:test, op:"compare", inputs:[from], params:{relation:"above", threshold:0}},
        {id:fallback, op:"scale_shift", inputs:[from], params:{scale:0, shift:0}});
      block.inputs = [test, from, fallback];
    }
    const output = nodeOutputPorts(block)[0];
    const ref = output ? id + ":" + output : id;
    if (extra.socket) {
      const condition = block.inputs[0];
      insertBlock(current, block, extra.socket, extra.index, ref);
      if (op === "cond") block.inputs[0] = condition;
      selected = id;
      return;
    }
    const insert = extra.from && ports === 1 && !output;
    if (insert) {
      for (const n of current.nodes) n.inputs = n.inputs.map(input => input === from ? ref : input);
    }
    if (!Object.keys(current.outputs).length) current.outputs.prediction = ref;
    else if (ports === 1 || op === "cond" || op === "branch") {
      for (const name of Object.keys(current.outputs)) {
        if (current.outputs[name] === from) current.outputs[name] = ref;
      }
    }
    current.nodes.splice(insert ? current.nodes.indexOf(parent)+1 : current.nodes.length, 0, block);
    if (extra.point) current.layout = { ...current.layout, [id]: extra.point };
    selected = id;
  }, true);
  if (!libraryPinned) setLibraryOpen(false);
  if (current.nodes.find(n => n.id === id).inputs.includes("")) setInspectorOpen(true);
  status("Added " + catalog[op].label + (from && catalog[op].ports.length ? " after " + from : ""));
}

function createSubgraph() {
  graph.subgraphs ??= {};
  const name = nextId("block", Object.keys(graph.subgraphs));
  editGraph(() => {
    graph.subgraphs[name] = {
      inputs: { x: { type: "tensor", shape: [2, 64], dtype: "float32" } },
      nodes: [{ id: "layer", op: "linear", inputs: ["x"], params: { in_features: 64, out_features: 64 } }],
      outputs: { out: "layer" },
    };
  });
  openSubgraph(name);
  renderLibrary();
  if (!libraryPinned) setLibraryOpen(false);
}

function insertSavedSubgraph(name, spec) {
  graph.subgraphs ??= {};
  editGraph(() => {
    if (!Object.hasOwn(graph.subgraphs, name)) graph.subgraphs[name] = clone(spec);
  });
  createNode("subgraph", {
    idPrefix: name,
    params: { subgraph: name },
    portCount: Object.keys(spec.inputs || {}).length || 1,
  });
}

function remove(id) {
  const current = activeGraph();
  editGraph(() => {
    current.nodes = current.nodes.filter(node => node.id !== id);
    delete current.inputs[id];
    if (current.layout) delete current.layout[id];
    for (const node of current.nodes) node.inputs = node.inputs.map(ref => ref.split(":")[0] === id ? "" : ref);
    for (const name of Object.keys(current.outputs)) {
      if (current.outputs[name].split(":")[0] === id) current.outputs[name] = "";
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
    const btn = button("", () => createNode(key), "rail-btn rail-op");
    btn.append(opIcon(key));
    draggableBlock(btn, key);
    btn.title = `Add ${spec.label}`;
    btn.setAttribute("aria-label", `Add ${spec.label}`);
    return btn;
  }));
}

function resetBlockFilters() {
  $("filter").value = "";
  $("block-category").value = "";
  refreshSelect($("block-category"));
  renderLibrary();
  $("filter").focus();
}

function renderLibrary() {
  const query = $("filter").value.trim().toLowerCase();
  const terms = query.split(/[\s_-]+/).filter(Boolean);
  const matches = text => {
    const index = text.toLowerCase();
    return terms.every(term => index.includes(term));
  };
  const nodes = [];
  const savedOps = loadUserSubgraphs();
  const savedMatches = Object.entries(savedOps).filter(([name]) => matches(name));
  if (savedMatches.length) {
    nodes.push(element("div", "My Operators", "op-category"));
    for (const [name, spec] of savedMatches) {
      const item = button("", () => insertSavedSubgraph(name, spec), "operator");
      const symbol = element("span", "", "op-symbol");
      symbol.append(uiIcon("star", "block-icon"));
      item.append(symbol, element("strong", name));
      nodes.push(item);
    }
  }
  // Blocks that can take what the chosen block gives come first; the rest are dimmed with the reason.
  const here = paletteSource();
  const fits = key => !here || !misfit(key, here);
  const suggested = query || $("block-category").value ? [] : suggestedBlocks(here);
  if (suggested.length) {
    nodes.push(element("div", "Fits here", "op-category"));
    for (const key of suggested) nodes.push(paletteItem(key, catalog[key], here));
  }
  const byCat = new Map();
  for (const [key, spec] of Object.entries(catalog)) {
    const cat = spec.category || "layers";
    if ($("block-category").value && cat !== $("block-category").value) continue;
    if (!matches(`${key} ${spec.label} ${cat} ${categoryLabels[cat] || ""} ${blockHelp[key] || ""}`)) continue;
    if (!byCat.has(cat)) byCat.set(cat, []);
    byCat.get(cat).push([key, spec]);
  }
  for (const cat of categoryOrder) {
    const group = byCat.get(cat);
    if (!group?.length) continue;
    nodes.push(element("div", categoryLabels[cat] || cat, "op-category"));
    group.sort(([a], [b]) => fits(b) - fits(a));
    for (const [key, spec] of group) nodes.push(paletteItem(key, spec, here));
  }
  if (!nodes.length) {
    const empty = element("div", "", "library-empty");
    const message = element("p", $("block-category").value
      ? "No matching blocks in this category."
      : "No matching blocks. Try a shorter phrase like “shrink image” or “repeat”.");
    message.setAttribute("role", "status");
    empty.append(message, button("Show all blocks", resetBlockFilters, "guide-ask"));
    $("operators").replaceChildren(empty);
    return;
  }
  $("operators").replaceChildren(...nodes);
}

function paletteItem(key, spec, here) {
  const item = button("", () => createNode(key), "operator");
  const refusal = here && misfit(key, here);
  item.title = refusal || blockHelp[key] || spec.label;
  item.classList.toggle("wont-fit", Boolean(refusal));
  draggableBlock(item, key);
  const symbol = element("span", "", "op-symbol");
  symbol.append(opIcon(key));
  item.append(symbol, element("strong", spec.label));
  return item;
}

// Where a new block would go: after the chosen block, or after the last one.
function paletteSource() {
  const current = activeGraph();
  if (!current || activeSubgraph) return null;
  if (selected && (Object.hasOwn(current.inputs, selected) || current.nodes.some(node => node.id === selected))) return selected;
  return current.nodes.at(-1)?.id || Object.keys(current.inputs)[0] || null;
}

const RECENT_BLOCKS = "telos.recent-blocks.v1";
function recentBlocks() {
  try { return JSON.parse(localStorage.getItem(RECENT_BLOCKS)) || []; } catch { return []; }
}
function rememberBlock(op) {
  localStorage.setItem(RECENT_BLOCKS, JSON.stringify([op, ...recentBlocks().filter(key => key !== op)].slice(0, 12)));
}

// Up to six blocks for "Fits here": made for this kind of data, used in this model, or used lately.
function suggestedBlocks(here) {
  const kind = here && kindOf(here);
  if (!kind) return [];
  const inModel = new Set(activeGraph().nodes.map(node => node.op));
  const recent = recentBlocks();
  const scored = Object.entries(catalog).map(([key, spec]) => {
    if (misfit(key, here) || ["control", "extensions", "loss"].includes(spec.category)) return [key, 0];
    const madeFor = (spec.accepts || []).includes(kind);
    if (!madeFor && kind === "tokens") return [key, 0];
    // What this model already uses says most about what it needs next.
    const score = (inModel.has(key) ? 3 : 0) + (madeFor ? 2 : 0) + (recent.includes(key) ? 1.5 - recent.indexOf(key) / 12 : 0);
    return [key, madeFor || inModel.has(key) || recent.includes(key) ? score : 0];
  });
  return scored.filter(([, score]) => score > 0).sort((a, b) => b[1] - a[1]).slice(0, 6).map(([key]) => key);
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
    if (!object(input) || (input.type !== "dict" && !Array.isArray(input.shape))) throw Error(`${id} needs a tensor shape.`);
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
  activeSubgraph = null;
  bodyTrail = [];
  const load = () => {
    graph = next;
    lastReport = undefined;
    liveError = null;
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
  syncArchitectureActions();
  syncSubgraphBar();
  queueMicrotask(syncBlueprintRun);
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
  $("blocks-tab").classList.toggle("active", !show && blocksMode);
  $("blocks-tab").setAttribute("aria-pressed", String(!show && blocksMode));
  $("graph-tab").classList.toggle("active", !show && !blocksMode);
  $("code-tab").classList.toggle("active", show);
  $("graph-tab").setAttribute("aria-pressed", String(!show && !blocksMode));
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
  errorNodeId = null;
  $("results").hidden = false;
  const list = element("dl");
  list.append(element("dt", "Parameters"), element("dd", `${report.parameters.toLocaleString()} (${report.trainable_parameters.toLocaleString()} trainable)`));
  if (report.shared_groups?.length) {
    list.append(element("dt", "Shared weights"), element("dd", report.shared_groups.join(", ")));
  }
  if (report.param_groups && Object.keys(report.param_groups).length > 1) {
    const summary = Object.entries(report.param_groups).map(([k, v]) => `${k}: ${v.toLocaleString()}`).join(" · ");
    list.append(element("dt", "Optimizer groups"), element("dd", summary));
  }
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
    graph, selected, activeSubgraph, bodyTrail, zoom, runSettings: captureRunSettings(),
    scrollLeft: view?.scrollLeft ?? 0,
    scrollTop: view?.scrollTop ?? 0,
    libraryOpen, libraryPinned, inspectorOpen, inspectorPinned, blocksMode,
    report: lastReport, language, drafts: { ...drafts },
    jsonEdited,
    undoHistory, redoHistory, code: !$("code-view").hidden, templateKey,
    status: $("status").textContent, failed: $("status").classList.contains("failed"),
  };
}

function restoreBlueprintWorkspace(saved) {
  const fresh = !saved && pendingBlueprint;
  pendingBlueprint = null;
  graph = saved?.graph ?? readGraph(fresh || templates.residual);
  // Weights are counted per model: another model's count is never shown while this one is measured.
  lastReport = saved?.report;
  liveError = null;
  activeSubgraph = saved?.activeSubgraph ?? null;
  bodyTrail = saved?.bodyTrail || [];
  selected = saved ? saved.selected : graph.nodes[0]?.id || Object.keys(graph.inputs)[0];
  zoom = saved?.zoom ?? 1;
  blocksMode = saved?.blocksMode ?? true;
  libraryOpen = saved?.libraryOpen ?? (availableBlueprintWidth() >= 850);
  libraryPinned = saved?.libraryPinned ?? true;
  inspectorOpen = saved?.inspectorOpen ?? false;
  inspectorPinned = saved?.inspectorPinned ?? false;
  undoHistory = saved?.undoHistory ?? [];
  redoHistory = saved?.redoHistory ?? [];
  templateKey = saved?.templateKey ?? (fresh ? "" : "residual");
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
  syncBlueprintRun(saved?.runSettings);
}

function usesPython(blueprint) {
  return [blueprint, ...Object.values(blueprint.subgraphs || {})].some(
    body => body.nodes?.some(node => ["function","custom"].includes(node.op)));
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
  errorNodeId = null;
  try {
    const blueprint = python ? undefined : JSON.parse(source);
    const trusted = python || usesPython(blueprint);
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
    if (current()) {
      const msg = String(error);
      const match = msg.match(/(?:Architecture blueprint:\s*)?([a-zA-Z_]\w*):/);
      if (match && graph.nodes.some(n => n.id === match[1])) {
        errorNodeId = match[1];
        select(errorNodeId);
        setInspectorOpen(true);
      }
      status(msg, true);
    }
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
  const zoomOutBtn = iconOnly(button("", () => setZoom(zoom - 0.1), "history-zoom"), "minus", "Zoom out");
  zoomOutBtn.setAttribute("aria-label", "Zoom out");
  zoomReadout = button("100%", () => setZoom(1), "history-zoom-readout");
  zoomReadout.title = "Reset zoom to 100%";
  const zoomInBtn = iconOnly(button("", () => setZoom(zoom + 0.1), "history-zoom"), "plus", "Zoom in");
  zoomInBtn.setAttribute("aria-label", "Zoom in");
  historyControls.append(undoButton, redoButton, element("span", "", "history-sep"), fitPill, zoomOutBtn, zoomReadout, zoomInBtn);
  $("graph-view").after(historyControls);

  iconOnly($("library-close"), "x", "Close operator library");
  iconOnly($("inspector-close"), "x", "Close inspector");
  withIcon($("blueprint-sample"), "play");
  $("library-pin-inline")?.append(uiIcon("pin"));
  $("inspector-pin")?.append(uiIcon("pin"));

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

  $("subgraph-back").onclick = exitSubgraph;
  $("subgraph-save-op").onclick = () => {
    if (!activeSubgraph || !graph?.subgraphs?.[activeSubgraph]) return;
    saveUserSubgraph(activeSubgraph, graph.subgraphs[activeSubgraph]);
    renderLibrary();
    status(`Saved "${activeSubgraph}" to My Operators`);
  };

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
  $("first-project").onclick = () => { openBrowserTab("Blueprints"); startColorLesson(); };
  $("new").onclick = () => {
    blocksMode = true;
    showCode(false);
    setGraph({ version: 1, name: "Untitled architecture", inputs: { features: { shape: [2, 64], dtype: "float32" } }, nodes: [], outputs: {} });
    if (!libraryPinned) setLibraryOpen(false);
  };
  for (const cat of categoryOrder) $("block-category").add(new Option(categoryLabels[cat], cat));
  $("block-category").onchange = renderLibrary;
  $("filter").addEventListener("keydown", event => {
    if (event.key !== "Escape" || (!$("filter").value && !$("block-category").value)) return;
    event.preventDefault();
    event.stopPropagation();
    resetBlockFilters();
  });
  enhanceSelect($("block-category"), { compact:true });
  $("filter").addEventListener("input", renderLibrary);
  $("add-input").onclick = () => {
    const current = activeGraph();
    editGraph(() => {
      selected = nextId("input", [...Object.keys(current.inputs), ...current.nodes.map(node => node.id)]);
      current.inputs[selected] = { type: "tensor", shape: [2, 64], dtype: "float32" };
    }, true);
    if (!libraryPinned) setLibraryOpen(false);
    setInspectorOpen(true);
  };
  $("add-subgraph").onclick = createSubgraph;
  $("name").addEventListener("change", commitGraphName);
  $("fit").onclick = () => { toggleBlueprintMenu(false); renderGraph(true); };
  $("zoom-actual").onclick = () => { toggleBlueprintMenu(false); setZoom(1); };
  $("code-tab").onclick = () => { if ($("code-view").hidden) showCode(true); };
  $("blocks-tab").onclick = () => { blocksMode = true; showCode(false); };
  $("graph-tab").onclick = () => { blocksMode = false; showCode(false); };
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
    if ($("blueprints-view").hidden || event.defaultPrevented || event.target.closest?.(".function-editor")) return;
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
    kindHelp = schema.kinds || {};
    starterModels = schema.starters || {};
    // Starters come first in the template menu: they train in about a second.
    templates = { ...Object.fromEntries(Object.entries(starterModels).map(([key, model]) => ["starter-" + key, model])), ...schema.examples };
    workspaceDatasets = schema.datasets || {};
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
    installArchitectures();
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

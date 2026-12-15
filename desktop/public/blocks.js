// One stack slot represents exactly one consumer edge, including a model output.
function blockSlot(g, id, index) {
  const container = id === "$outputs" ? g.outputs : g.nodes.find(n => n.id === id).inputs;
  return {
    get value() { return container[index]; },
    set value(ref) { container[index] = ref; },
  };
}

function unplugBlock(g, node) {
  const replacement = node.inputs[0];
  for (const consumer of g.nodes) {
    consumer.inputs = consumer.inputs.map(ref => ref === node.id ? replacement : ref);
  }
  for (const key of Object.keys(g.outputs)) {
    if (g.outputs[key] === node.id) g.outputs[key] = replacement;
  }
  g.nodes.splice(g.nodes.indexOf(node), 1);
  if (g.layout) delete g.layout[node.id];
}

function insertBlock(g, node, consumer, index, output) {
  const slot = blockSlot(g, consumer, index);
  node.inputs[0] = slot.value;
  slot.value = output;
  const at = consumer === "$outputs" ? g.nodes.length : g.nodes.findIndex(n => n.id === consumer);
  g.nodes.splice(at, 0, node);
}

function stackDrag(event, label, onDrop, moving) {
  if (event.button !== 0 || event.target.closest("input, select, .stack-action")) return;
  const ghost = element("div", label, "drag-block");
  let target;
  const view = $("graph-view");
  function move(e) {
    if (!ghost.isConnected && Math.hypot(e.clientX-event.clientX, e.clientY-event.clientY) < 5) return;
    if (!ghost.isConnected) document.body.append(ghost);
    ghost.style.left = e.clientX + 12 + "px";
    ghost.style.top = e.clientY + 12 + "px";
    const bounds = view.getBoundingClientRect();
    if (e.clientY > bounds.bottom - 40) view.scrollTop += 14;
    if (e.clientY < bounds.top + 40) view.scrollTop -= 14;
    const previous = target;
    const hit = document.elementFromPoint(e.clientX,e.clientY);
    target = hit?.closest("[data-socket]");
    const row = hit?.closest(".stack-piece");
    if (!target && row) target = row.querySelector("[data-socket]");
    if (!moving && !target && !Object.keys(activeGraph().outputs).length && hit?.closest("#graph-view")) {
      target = $("block-stack").lastElementChild;
    }
    if (target?.dataset.socket === moving?.id && moving) target = null;
    if (moving && hit?.closest("#operator-library")) target = $("operator-library");
    previous?.classList.remove("drop-here");
    target?.classList.add("drop-here");
    ghost.textContent = target === $("operator-library") ? "Remove " + label :
      target ? label + " → " + target.dataset.socket : "Drop on an input";
  }
  function finish(e) {
    window.removeEventListener("pointermove", move);
    window.removeEventListener("pointerup", finish);
    window.removeEventListener("pointercancel", finish);
    target?.classList.remove("drop-here");
    if (!ghost.isConnected) return;
    ghost.remove();
    if (e.type === "pointercancel") return;
    const stop = click => { if (click.isTrusted) click.stopImmediatePropagation(); };
    window.addEventListener("click", stop, true);
    setTimeout(() => window.removeEventListener("click", stop, true), 0);
    if (target) onDrop(target);
  }
  window.addEventListener("pointermove", move);
  window.addEventListener("pointerup", finish);
  window.addEventListener("pointercancel", finish);
}

function renderStack(g) {
  const stack = $("block-stack");
  stack.replaceChildren();
  function piece(id, category, label) {
    const row = element("section", "", "stack-piece");
    row.dataset.id = id;
    row.dataset.category = category;
    row.classList.toggle("chosen", selected === id);
    const head = element("div", "", "stack-head");
    const title = button(label, () => {
      if (pickingSource) {
        if (!pickingSource.choices.has(id)) return status("Choose a compatible source.", true);
        const { apply } = pickingSource;
        cancelSourcePick();
        editGraph(() => apply(id), true);
      } else select(id);
    }, "stack-title");
    head.append(title);
    if (label !== id && !g.inputs[id]) head.append(element("small", id === "$outputs" ? "" : id));
    head.append(button("···", () => { select(id); setInspectorOpen(true); }, "stack-action"));
    head.lastChild.setAttribute("aria-label", "Edit " + id);
    row.append(head);
    stack.append(row);
    return row;
  }

  function socket(row, id, index, label) {
    const slot = blockSlot(g, id, index);
    const wrap = element("label", label, "stack-socket");
    wrap.dataset.socket = id;
    wrap.dataset.index = index;
    const select = element("select");
    for (const ref of inputRefs(id)) {
      select.add(new Option(ref.replace(":", " › ") || "Connect…", ref));
    }
    select.value = slot.value;
    select.onchange = () => editGraph(() => { slot.value = select.value; }, true);
    wrap.append(select);
    row.append(wrap);
  }

  for (const [id, input] of Object.entries(g.inputs)) {
    const row = piece(id, "io", "Start with " + id);
    row.append(element("span", input.shape?.join(" × ") || input.type));
  }
  for (const node of g.nodes) {
    const spec = catalog[node.op];
    const sub = node.params.subgraph;
    const row = piece(node.id, spec.category, spec.label);
    const ports = node.op === "subgraph" && graph.subgraphs?.[sub]
      ? Object.keys(graph.subgraphs[sub].inputs) : spec.ports;
    node.inputs.forEach((_, i) => socket(row, node.id, i, ports[i] || "input"));
    for (const [key, value] of Object.entries(node.params)) {
      if (typeof value !== "number") continue;
      const label = element("label", key.replaceAll("_", " "));
      const field = element("input");
      field.type = "number";
      field.step = "any";
      field.value = value;
      field.onchange = () => {
        if (!Number.isFinite(field.valueAsNumber)) { field.value = value; return; }
        editGraph(() => {
          node.params[key] = field.valueAsNumber;
          if (key === "out_channels" || key === "out_features") {
            matchWidths(g, node.id, key.replace("out_", "in_"), value, field.valueAsNumber);
          }
        }, true);
      };
      label.append(field);
      row.append(label);
    }
    if (sub) row.append(button("Open " + sub + " →", () => openSubgraph(sub), "stack-action"));
    if (node.inputs.length === 1 && !nodeOutputPorts(node).length && node.inputs[0]) {
      row.classList.add("movable");
      row.onpointerdown = event => stackDrag(event, spec.label, target => {
        editGraph(() => {
          unplugBlock(g, node);
          if (target !== $("operator-library")) {
            insertBlock(g, node, target.dataset.socket, target.dataset.index, node.id);
          }
          selected = target === $("operator-library") ? node.inputs[0].split(":")[0] : node.id;
        }, true);
        status((target === $("operator-library") ? "Removed " : "Moved ") + spec.label);
      }, node);
    }
  }
  const outputs = piece("$outputs", "io", "Return");
  for (const name of Object.keys(g.outputs)) socket(outputs, "$outputs", name, name);
  if (!Object.keys(g.outputs).length) outputs.append(element("span", "Pick a block to start"));
}


// Propagate a width only across shape-preserving blocks and matching inputs.
function matchWidths(g, id, key, previous, width, seen = new Set()) {
  if (seen.has(id)) return;
  seen.add(id);
  for (const next of g.nodes) {
    if (next.inputs[0] !== id) continue;
    if (next.params[key] === previous) next.params[key] = width;
    else if (["relu", "gelu", "silu", "dropout", "identity", "sigmoid", "tanh"].includes(next.op)) {
      matchWidths(g, next.id, key, previous, width, seen);
    }
  }
}

const architectureStore = "telos.architectures.v1";
function installArchitectures() {
  const template = $("template");
  const saved = JSON.parse(localStorage.getItem(architectureStore) || "{}");
  function refresh() {
    for (const option of [...template.options]) {
      if (option.value.startsWith("saved-")) option.remove();
    }
    for (const [key, blueprint] of Object.entries(saved)) {
      templates[key] = blueprint;
      template.add(new Option("Saved · " + blueprint.name, key), 1);
    }
    template.value = templateKey;
    refreshSelect(template);
    syncArchitectureActions();
  }
  function persist(next) {
    try {
      localStorage.setItem(architectureStore, JSON.stringify(next));
      return true;
    } catch {
      status("Library storage full. Use Save blueprint to export a file.", true);
      return false;
    }
  }
  function save(copy) {
    if (!$("code-view").hidden) return status("Apply the graph and switch to Blocks before saving to the library.", true);
    commitGraphName();
    const key = copy || !saved[templateKey] ? "saved-" + crypto.randomUUID() : templateKey;
    const blueprint = clone(graph);
    blueprint.name = graph.name?.trim() || "Untitled architecture";
    if (key !== templateKey) {
      const names = new Set(Object.values(saved).map(g => g.name));
      let count = 2;
      const base = blueprint.name;
      while (names.has(blueprint.name)) blueprint.name = base + " " + count++;
    }
    if (!persist({...saved, [key]: blueprint})) return;
    if (graph.name !== blueprint.name) {
      $("name").value = blueprint.name;
      commitGraphName();
    }
    saved[key] = blueprint;
    templateKey = key;
    refresh();
    status("Saved “" + blueprint.name + "” on this device.");
  }
  $("archive-save").onclick = () => save(false);
  $("archive-copy").onclick = () => save(true);
  $("archive-delete").onclick = () => {
    if (!saved[templateKey]) return;
    $("archive-confirm").hidden = false;
    $("archive-question").textContent = "Delete “" + saved[templateKey].name + "” from this device?";
  };
  $("archive-cancel").onclick = syncArchitectureActions;
  $("archive-remove").onclick = () => {
    if (!saved[templateKey]) return;
    const next = {...saved};
    delete next[templateKey];
    if (!persist(next)) return;
    delete templates[templateKey];
    delete saved[templateKey];
    templateKey = "";
    refresh();
    status("Removed from the library. Your open graph is unchanged.");
  };
  refresh();
}

function syncArchitectureActions() {
  const saved = templateKey.startsWith("saved-") && Object.hasOwn(templates, templateKey);
  $("archive-copy").hidden = !saved;
  $("archive-delete").hidden = !saved;
  $("archive-confirm").hidden = true;
}

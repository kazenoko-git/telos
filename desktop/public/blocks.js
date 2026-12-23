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

// Dropping back on an existing connection must preserve every other branch.
function stackDestination(target, moving) {
  if (!target) return null;
  if (target === $("operator-library")) return moving ? "Remove" : null;
  const {socket, index} = target.dataset;
  if (!socket) return "Start a stack";
  if (moving && (socket === moving.id || blockSlot(activeGraph(), socket, index).value === moving.id)) return null;
  return socket === "$outputs" ? "Return " + index : socket;
}

function stackDrag(event, label, onDrop, moving) {
  if (event.button !== 0 || event.target.closest("input, select, textarea, summary, .stack-action, .stack-link")) return;
  const ghost = element("div", label, "drag-block");
  let target;
  const view = $("graph-view");
  function move(e) {
    if (e.pointerId !== event.pointerId) return;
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

    if (moving && hit?.closest("#operator-library")) target = $("operator-library");
    const destination = stackDestination(target, moving);
    if (!destination) target = null;
    previous?.classList.remove("drop-here");
    target?.classList.add("drop-here");
    ghost.textContent = target === $("operator-library") ? "Remove " + label :
      target ? label + " → " + destination : "Drop on an input";
  }
  function cancel(e) {
    if (e.type === "keydown") {
      if (e.key !== "Escape") return;
      e.preventDefault();
      e.stopImmediatePropagation();
    }
    // Releasing over a palette button after Escape would still fire its click.
    if (ghost.isConnected && e.type === "keydown") {
      const clear = () => {
        window.removeEventListener("click", suppress, true);
        window.removeEventListener("pointerdown", clear, true);
      };
      const suppress = click => {
        if (!click.detail) return;
        click.stopImmediatePropagation();
        clear();
      };
      window.addEventListener("click", suppress, true);
      window.addEventListener("pointerdown", clear, true);
    }
    finish({type: "pointercancel", pointerId: event.pointerId});
  }
  function finish(e) {
    if (e.pointerId !== event.pointerId) return;
    window.removeEventListener("keydown", cancel, true);
    window.removeEventListener("blur", cancel);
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
  window.addEventListener("keydown", cancel, true);
  window.addEventListener("blur", cancel);
  window.addEventListener("pointermove", move);
  window.addEventListener("pointerup", finish);
  window.addEventListener("pointercancel", finish);
}

const parameterHints = {
  in_features: "How many numbers arrive together from the previous block.",
  out_features: "How many numbers to produce. For a final classifier, use one per category.",
  in_channels: "How many signals come in together, like the three colors in an RGB image.",
  out_channels: "How many different patterns this block learns to detect.",
  kernel_size: "How much of the input to examine at once.",
  stride: "How far the filter moves between checks.",
  padding: "Extra space around the input so the filter can reach its edges.",
  p: "The fraction of values dropped during training.",
  steps: "The number of steps to perform.",
};

function renderStack(g) {
  const stack = $("block-stack");
  stack.replaceChildren();
  renderGuide(stack, g);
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
    // While choosing a source, the whole block is the target, not just its title.
    row.addEventListener("click", event => {
      if (pickingSource && !event.target.closest(".stack-title, .stack-link, input, select, textarea")) title.click();
    });
    if (label !== id && !g.inputs[id]) head.append(element("small", id === "$outputs" ? "" : id));
    head.append(button("···", () => { select(id); setInspectorOpen(true); }, "stack-action"));
    head.lastChild.setAttribute("aria-label", "Edit " + id);
    row.append(head);
    stack.append(row);
    return row;
  }

  // Stack order is the wiring: a block's first input is the block above it, so it needs no
  // control. Any other source (a skip connection, a second input) is a chip naming that block;
  // click it and then the new source, or drag from it onto a block.
  const above = new Map();
  const order = [...Object.keys(g.inputs), ...g.nodes.map(node => node.id)];
  g.nodes.forEach(node => above.set(node.id, order[order.indexOf(node.id) - 1]));
  above.set("$outputs", order.at(-1));

  function socket(row, id, index, label) {
    const slot = blockSlot(g, id, index);
    const wrap = element("div", "", "stack-socket");
    wrap.dataset.socket = id;
    wrap.dataset.index = index;
    const first = id === "$outputs" ? index === Object.keys(g.outputs)[0] : index === 0;
    if (first && slot.value && slot.value === above.get(id)) {
      wrap.classList.add("snapped");
      row.append(wrap);
      return;
    }
    const chip = button("", () => wireFrom(id, slot), "stack-link");
    chip.append(element("span", label, "stack-link-port"),
      element("span", slot.value ? "from " + slot.value.replace(":", " › ") : "Connect…", "stack-link-source"));
    chip.classList.toggle("is-empty", !slot.value);
    chip.title = slot.value ? `Click, then click the block ${label} should come from` : `Choose where ${label} comes from`;
    const source = () => $("block-stack").querySelector(`.stack-piece[data-id="${CSS.escape(slot.value.split(":")[0])}"]`);
    chip.onpointerenter = () => slot.value && source()?.classList.add("is-source");
    chip.onpointerleave = () => source()?.classList.remove("is-source");
    chip.onpointerdown = event => linkDrag(event, id, slot);
    wrap.append(chip);
    row.append(wrap);
  }

  function wireFrom(id, slot) {
    pickSource(inputRefs(id).filter(Boolean), ref => { slot.value = ref; });
    for (const piece of $("block-stack").querySelectorAll(".stack-piece")) {
      piece.classList.toggle("can-feed", pickingSource.choices.has(piece.dataset.id));
    }
  }

  for (const [id, input] of Object.entries(g.inputs)) {
    const row = piece(id, "io", "Start with " + id);
    const shape = input.shape?.join(" × ") || input.type;
    const description = element("span", g.training?.adapter === "colors" && id === "color"
      ? "Red · Green · Blue" : shape);
    description.title = shape;
    row.append(description);
  }
  for (const node of g.nodes) {
    const spec = catalog[node.op];
    const sub = node.params.subgraph;
    const row = piece(node.id, spec.category, spec.label);
    const heading = row.querySelector(".stack-title");
    if (blockHelp[node.op]) {
      heading.title = blockHelp[node.op];
      heading.setAttribute("aria-description", heading.title);
    }
    const outcome = blockOutcome(node.id);
    if (outcome.classList.contains("is-error")) row.append(outcome);
    else row.querySelector(".stack-head .stack-action").before(outcome);
    const ports = node.op === "subgraph" && graph.subgraphs?.[sub]
      ? Object.keys(graph.subgraphs[sub].inputs) : spec.ports;
    node.inputs.forEach((_, i) => socket(row, node.id, i, ports[i] || "input"));
    for (const [key, value] of Object.entries(node.params)) {
      if (typeof value === "boolean" || Array.isArray(value) && value.every(Number.isInteger)) {
        const label = element("label", key.replaceAll("_", " "));
        const field = element("input");
        if (typeof value === "boolean") {
          field.type = "checkbox";
          field.checked = value;
          field.onchange = () => editGraph(() => { node.params[key] = field.checked; }, true);
        } else {
          field.value = value.join(" × ");
          field.onchange = () => {
            const parts = field.value.trim().split(/[x×,\s]+/);
            if (parts.some(n => !/^-?\d+$/.test(n))) {
              field.value = value.join(" × ");
              return status("Enter whole numbers separated by spaces.", true);
            }
            editGraph(() => { node.params[key] = parts.map(Number); }, true);
          };
        }
        label.append(field);
        row.append(label);
        continue;
      }
      const choices = {match:["all","any"], direction:["forward","reverse"], relation:["above","below","equal"]}[key];
      if (choices) {
        const label = element("label", key);
        const field = element("select");
        for (const option of choices) field.add(new Option(option,option));
        field.value = value;
        field.onchange = () => editGraph(() => { node.params[key] = field.value; }, true);
        label.append(field);
        row.append(label);
        continue;
      }
      if (typeof value !== "number" || key === "max_steps") continue;
      const label = element("label", key.replaceAll("_", " "));
      const field = element("input");
      if (parameterHints[key]) {
        label.title = parameterHints[key];
        field.setAttribute("aria-description", label.title);
      }
      field.type = "number";
      field.step = "any";
      if (key === "steps" && node.params.max_steps) {
        field.min = 1;
        field.max = node.params.max_steps;
        field.step = 1;
      }
      field.value = value;
      field.onchange = () => {
        if (!field.reportValidity() || !Number.isFinite(field.valueAsNumber)) { field.value = value; return; }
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
    if (node.op === "branch") {
      for (const [text, name] of [["Then",node.params.then_body], ["Else",node.params.else_body]]) {
        row.append(button(text + " →", () => openSubgraph(name), "stack-action"));
      }
    }
    if (node.op === "function") {
      const editor = element("details", "", "function-editor");
      const code = element("textarea");
      code.setAttribute("aria-label", "Function source for " + node.id);
      code.spellcheck = false;
      code.value = node.params.source;
      let before;
      code.oninput = () => {
        if (!before) {
          before = graphSnapshot();
          undoHistory.push(before);
          if (undoHistory.length > historyLimit) undoHistory.shift();
          redoHistory.length = 0;
          updateHistoryControls();
        }
        node.params.source = code.value;
        clearPreview();
        syncGraphDraft();
      };
      code.onblur = () => { before = null; };
      editor.append(element("summary", "Edit Python"), code,
        element("small", "Define forward(x) or build() returning an nn.Module. Runs locally with your permissions."));
      row.append(editor);
    }
    if (sub) {
      const label = node.op === "subgraph" ? "Open " + sub : "Edit body";
      row.append(button(label + " →", () => openSubgraph(sub), "stack-action"));
      if (node.op === "until") row.append(element("small", "Stops when all conditions are true or the step limit is reached."));
    }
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
  if (!g.nodes.length && !Object.keys(g.outputs).length) return;
  const outputs = piece("$outputs", "io", "Return");
  for (const name of Object.keys(g.outputs)) socket(outputs, "$outputs", name, name);
  if (!Object.keys(g.outputs).length) outputs.append(element("span", "Pick a block to start"));
}


// Dragging from an input's chip onto a block wires that block in as the source.
function linkDrag(event, id, slot) {
  if (event.button !== 0) return;
  const choices = new Set(inputRefs(id).filter(Boolean));
  let line, over;
  const move = e => {
    if (!line && Math.hypot(e.clientX - event.clientX, e.clientY - event.clientY) < 5) return;
    if (!line) document.body.append(line = element("div", "", "link-ghost"));
    const [dx, dy] = [e.clientX - event.clientX, e.clientY - event.clientY];
    line.style.cssText = `left:${event.clientX}px;top:${event.clientY}px;width:${Math.hypot(dx, dy)}px;transform:rotate(${Math.atan2(dy, dx)}rad)`;
    over?.classList.remove("drop-here", "cannot-feed");
    over = document.elementFromPoint(e.clientX, e.clientY)?.closest(".stack-piece");
    if (over && over.dataset.id !== id) over.classList.add(choices.has(over.dataset.id) ? "drop-here" : "cannot-feed");
    else over = null;
  };
  const up = e => {
    window.removeEventListener("pointermove", move);
    window.removeEventListener("pointerup", up);
    over?.classList.remove("drop-here", "cannot-feed");
    if (!line) return;
    line.remove();
    const stop = click => click.stopImmediatePropagation();
    window.addEventListener("click", stop, { capture: true, once: true });
    setTimeout(() => window.removeEventListener("click", stop, true), 0);
    if (over && choices.has(over.dataset.id)) editGraph(() => { slot.value = over.dataset.id; }, true);
    else if (over) status(`${over.dataset.id} comes after this block, so it cannot feed it.`, true);
  };
  window.addEventListener("pointermove", move);
  window.addEventListener("pointerup", up);
}

// What a block gives the next one: its output shape and its own weights, or why it cannot run.
function blockOutcome(id) {
  const line = element("div", "", "stack-outcome");
  if (activeSubgraph) return line;
  if (liveError?.node === id) {
    line.classList.add("is-error");
    line.append(element("span", liveError.message));
    if (liveError.fix) line.append(button(liveError.fix.label, () => editGraph(liveError.fix.apply, true), "stack-fix"));
    return line;
  }
  const value = lastReport?.nodes?.[id];
  if (!value) return line;
  line.append(element("span", "→ " + formatTensor(value), "stack-shape"));
  const weights = lastReport.node_parameters?.[id];
  if (weights) line.append(element("span", compactCount(weights) + " weights", "stack-weights"));
  return line;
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

// Build ordinary, editable subgraphs. Their output names are the runtime contract.
function controlBody(op, shape) {
  const tensor = dims => ({shape: dims, dtype:"float32"});
  const node = (id, op, inputs, params = {}) => ({id, op, inputs, params});
  if (op === "scan") {
    const size = shape.slice(0,1).concat(shape.slice(2));
    return {
      inputs: {x:tensor(size), state:tensor(size)},
      nodes: [node("combine", "add", ["state","x"]), node("update", "tanh", ["combine"])],
      outputs: {state:"update", output:"update"},
    };
  }
  const body = {
    inputs: {state:tensor(shape), step:{shape:[shape[0]], dtype:"int64"}},
    nodes: [node("update", "scale_shift", ["state"], {scale:0.9, shift:0})],
    outputs: {state:"update"},
  };
  if (op === "until") {
    body.nodes.push(node("stop", "compare", ["step"], {relation:"above", threshold:1}));
    body.outputs.done = "stop";
  }
  return body;
}
